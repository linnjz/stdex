/*
 * Copyright (c) 2026 LinnJz
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// bench_sort.cpp
//
// Compares stdex::sort against std::sort for the same input data.
// Types: int32_t, double, std::string, and a 64-byte PodBigObject.
// Distributions: sorted, reverse sorted, partially sorted (50%, 90%, 99%
// elements kept in place), and random.
// Sizes: 10, 100, 1k, 10k, 100k, 1M.
//
// Fairness notes:
//   * Both algorithms consume the exact same cached input vector for a given
//     (type, size, distribution) combination, generated from a fixed seed.
//   * Both run through the same harness: an already-allocated working buffer,
//     the copy from the input included in the timed loop, and the same
//     DoNotOptimize/ClobberMemory barriers. std::string buffers are reserved
//     up front so copy-back does not allocate inside the timed loop.
//   * Data generation and correctness verification happen outside the timed
//     region.
//
// Run (Release):
//   bench_sort.exe [--benchmark_filter='Int32_Sorted_.*']
//
// Deterministic input files:
//   STDEX_BENCH_GENERATE_DATA=<dir> bench_sort.exe
//     writes one binary file per (type, distribution, size) combination and
//     exits. Set STDEX_BENCH_DATA_DIR=<dir> when running the benchmark to load
//     those files instead of regenerating data in-process; this keeps both
//     algorithms and every compiler on identical inputs.
#include <benchmark/benchmark.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include "sort.hpp"

namespace
{
constexpr std::uint64_t kSeed          = 42;
constexpr std::size_t kStringMinLength = 8;
constexpr std::size_t kStringMaxLength = 32;
enum class Distribution
{
  Sorted,
  Reverse,
  Partial50,
  Partial90,
  Partial99,
  Random,
};
enum class Algorithm
{
  StdSort,
  StdexSort,
};

struct alignas(64) PodBigObject
{
  std::uint64_t key = 0;
  std::array<std::uint64_t, 7> payload {};

  friend constexpr bool operator< (PodBigObject const &lhs, PodBigObject const &rhs) noexcept
  {
    return lhs.key < rhs.key;
  }
};

static_assert(sizeof(PodBigObject) == 64, "PodBigObject is intended to model a cache-line-sized element");

// GCC's early-inlining budget (--param early-inlining-insns=6) can afford to
// inline std::less through std::sort's short template chain but not through
// stdex::sort's deeper one. Force the comparator inline on both sides so the
// benchmark compares algorithms rather than inliner budgets.
struct LessCompare
{
#if !defined(DEBUG) && !defined(_DEBUG)
#  if defined(_MSC_VER) && !defined(__clang__)
  [[msvc::forceinline]]
#  elif defined(__GNUC__) || defined(__clang__)
  [[gnu::always_inline]]
#  endif
#endif
  constexpr bool operator()(const auto &lhs, const auto &rhs) const noexcept(noexcept(lhs < rhs))
  {
    return lhs < rhs;
  }
};

constexpr double orderedRatio(Distribution dist)
{
  switch (dist) {
  case Distribution::Partial50 :
    return 0.5;
  case Distribution::Partial90 :
    return 0.9;
  case Distribution::Partial99 :
    return 0.99;
  default :
    return 1.0;
  }
}

template <typename T>
std::vector<T> makeRandomData(std::size_t n)
{
  std::mt19937_64 rng { kSeed ^ (static_cast<std::uint64_t>(n) * 0x9E'37'79'B9'7F'4A'7C'15ULL) };
  std::vector<T> data(n);
  if constexpr (std::is_same_v<T, std::int32_t>) {
    std::uniform_int_distribution<std::int32_t> dist {
      std::numeric_limits<std::int32_t>::min(),
      std::numeric_limits<std::int32_t>::max(),
    };
    for (std::int32_t &value : data) value = dist(rng);
  } else if constexpr (std::is_same_v<T, double>) {
    std::uniform_real_distribution<double> dist { -1.0e9, 1.0e9 };
    for (double &value : data) value = dist(rng);
  } else if constexpr (std::is_same_v<T, std::string>) {
    constexpr std::string_view alphabet { "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" };
    std::uniform_int_distribution<std::size_t> length_dist { kStringMinLength, kStringMaxLength };
    std::uniform_int_distribution<std::size_t> char_dist { 0, alphabet.size() - 1 };
    for (std::string &value : data) {
      value.resize(length_dist(rng));
      for (char &ch : value) ch = alphabet[char_dist(rng)];
    }
  } else {
    static_assert(std::is_same_v<T, PodBigObject>, "unsupported benchmark type");
    for (PodBigObject &value : data) {
      value.key = rng();
      for (std::uint64_t &word : value.payload) word = rng();
    }
  }
  return data;
}

template <typename T>
std::vector<T> makeData(std::size_t n, Distribution dist)
{
  std::vector<T> data = makeRandomData<T>(n);
  switch (dist) {
  case Distribution::Sorted :
    std::sort(data.begin(), data.end());
    break;
  case Distribution::Reverse :
    std::sort(data.begin(), data.end());
    std::reverse(data.begin(), data.end());
    break;
  case Distribution::Partial50 :
  case Distribution::Partial90 :
  case Distribution::Partial99 : {
    std::sort(data.begin(), data.end());
    double const ratio          = orderedRatio(dist);
    auto const target           = static_cast<std::size_t>(static_cast<double>(n) * (1.0 - ratio) + 0.5);
    std::size_t const disturbed = std::min(n, std::max<std::size_t>(2, target));
    std::vector<std::size_t> positions(n);
    std::iota(positions.begin(), positions.end(), std::size_t { 0 });
    std::mt19937_64 rng { kSeed ^ (static_cast<std::uint64_t>(n) * 0xD1'B5'4A'32'D1'92'ED'03ULL) };
    // Select `disturbed` distinct positions, then shuffle only the values at
    // those positions so the remaining `n - disturbed` stay in sorted order.
    for (std::size_t i = 0; i < disturbed; ++i) {
      std::uniform_int_distribution<std::size_t> pick { i, n - 1 };
      std::swap(positions[i], positions[pick(rng)]);
    }
    for (std::size_t i = disturbed; i > 1; --i) {
      std::uniform_int_distribution<std::size_t> pick { 0, i - 1 };
      std::swap(data[positions[i - 1]], data[positions[pick(rng)]]);
    }
    break;
  }
  case Distribution::Random :
    break;
  }
  return data;
}

template <typename T>
char const *typeTag()
{
  if constexpr (std::is_same_v<T, std::int32_t>) {
    return "Int32";
  } else if constexpr (std::is_same_v<T, double>) {
    return "Double";
  } else if constexpr (std::is_same_v<T, std::string>) {
    return "String";
  } else {
    static_assert(std::is_same_v<T, PodBigObject>, "unsupported benchmark type");
    return "PodBigObject";
  }
}

constexpr char const *distTag(Distribution dist)
{
  switch (dist) {
  case Distribution::Sorted :
    return "Sorted";
  case Distribution::Reverse :
    return "Reverse";
  case Distribution::Partial50 :
    return "Partial50";
  case Distribution::Partial90 :
    return "Partial90";
  case Distribution::Partial99 :
    return "Partial99";
  case Distribution::Random :
    return "Random";
  }
  return "Unknown";
}

template <typename T>
std::string dataFilePath(std::string const &dir, std::size_t n, Distribution dist)
{
  return dir + "/" + typeTag<T>() + "_" + distTag(dist) + "_" + std::to_string(n) + ".bin";
}

template <typename T>
void writeDataFile(std::string const &path, std::vector<T> const &data)
{
  std::ofstream out { path, std::ios::binary | std::ios::trunc };
  if (!out) throw std::runtime_error("failed to open data file for writing: " + path);
  if constexpr (std::is_same_v<T, std::string>) {
    for (std::string const &value : data) {
      auto const length = static_cast<std::uint32_t>(value.size());
      out.write(reinterpret_cast<char const *>(&length), static_cast<std::streamsize>(sizeof(length)));
      if (length != 0) out.write(value.data(), static_cast<std::streamsize>(length));
    }
  } else {
    auto const bytes = static_cast<std::streamsize>(data.size() * sizeof(T));
    out.write(reinterpret_cast<char const *>(data.data()), bytes);
  }
  if (!out) throw std::runtime_error("failed to write data file: " + path);
}

template <typename T>
std::vector<T> readDataFile(std::string const &path, std::size_t n)
{
  std::ifstream in { path, std::ios::binary };
  if (!in) throw std::runtime_error("failed to open data file for reading: " + path);
  std::vector<T> data(n);
  if constexpr (std::is_same_v<T, std::string>) {
    for (std::string &value : data) {
      std::uint32_t length = 0;
      in.read(reinterpret_cast<char *>(&length), static_cast<std::streamsize>(sizeof(length)));
      if (!in) throw std::runtime_error("failed to read data file: " + path);
      value.resize(static_cast<std::size_t>(length));
      if (length != 0) {
        in.read(value.data(), static_cast<std::streamsize>(length));
        if (!in) throw std::runtime_error("failed to read data file: " + path);
      }
    }
  } else {
    auto const bytes = static_cast<std::streamsize>(n * sizeof(T));
    in.read(reinterpret_cast<char *>(data.data()), bytes);
    if (in.gcount() != bytes) throw std::runtime_error("failed to read data file: " + path);
  }
  return data;
}

template <typename T>
void generateTypeData(std::string const &dir)
{
  constexpr std::array<Distribution, 6> distributions {
    Distribution::Sorted,
    Distribution::Reverse,
    Distribution::Partial50,
    Distribution::Partial90,
    Distribution::Partial99,
    Distribution::Random,
  };
  constexpr std::array<std::size_t, 6> sizes { 10, 100, 1000, 10000, 100000, 1000000 };
  for (Distribution dist : distributions) {
    for (std::size_t n : sizes) {
      auto const data = makeData<T>(n, dist);
      writeDataFile<T>(dataFilePath<T>(dir, n, dist), data);
    }
  }
}

void generateAllDataFiles(std::string const &dir)
{
  std::filesystem::create_directories(dir);
  generateTypeData<std::int32_t>(dir);
  generateTypeData<double>(dir);
  generateTypeData<std::string>(dir);
  generateTypeData<PodBigObject>(dir);
}

// One-entry cache per element type keeps the shared input alive across the
// repeated calibration calls Google Benchmark makes for the same case while
// bounding memory to a single dataset per type.
template <typename T>
std::vector<T> const &getData(std::size_t n, Distribution dist)
{
  struct Cache
  {
    bool valid        = false;
    std::size_t n     = 0;
    Distribution dist = Distribution::Random;
    std::vector<T> data;
  };

  static Cache cache;
  if (!cache.valid || cache.n != n || cache.dist != dist) {
    char const *dataDir = std::getenv("STDEX_BENCH_DATA_DIR");
    if (dataDir != nullptr && dataDir[0] != '\0') {
      cache.data = readDataFile<T>(dataFilePath<T>(dataDir, n, dist), n);
    } else {
      cache.data = makeData<T>(n, dist);
    }
    cache.n     = n;
    cache.dist  = dist;
    cache.valid = true;
  }
  return cache.data;
}

template <typename T, Distribution Dist, Algorithm Algo>
void benchSort(benchmark::State &state)
{
  auto const n                = static_cast<std::size_t>(state.range(0));
  std::vector<T> const &input = getData<T>(n, Dist);
  std::vector<T> work(n);
  if constexpr (std::is_same_v<T, std::string>) {
    for (std::string &value : work) value.reserve(kStringMaxLength);
  }
  for (auto _ : state) {
    std::copy(input.begin(), input.end(), work.begin());
    if constexpr (Algo == Algorithm::StdSort) {
      std::sort(work.begin(), work.end(), LessCompare {});
    } else {
      stdex::sort(work.begin(), work.end(), LessCompare {});
    }
    benchmark::DoNotOptimize(work);
    benchmark::ClobberMemory();
  }
  if (!std::is_sorted(work.begin(), work.end())) {
    state.SkipWithError("sort result is not sorted");
    return;
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
} // namespace

// Google Benchmark's BENCHMARK macro uses __COUNTER__; Clang 22 diagnoses it
// as a C2y extension under -pedantic -Werror even in C++23 mode.
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wc2y-extensions"
#endif
#define STDEX_BENCH_SORT_SIZES \
  ->Arg(10)                    \
      ->Arg(100)               \
      ->Arg(1000)              \
      ->Arg(10000)             \
      ->Arg(100000)            \
      ->Arg(1000000)
#define STDEX_BENCH_SORT_CASE(TypeTag, T, DistTag, Dist)               \
  BENCHMARK(benchSort<T, Distribution::Dist, Algorithm::StdSort>)      \
      ->Name(#TypeTag "_" #DistTag "_StdSort") STDEX_BENCH_SORT_SIZES; \
  BENCHMARK(benchSort<T, Distribution::Dist, Algorithm::StdexSort>)    \
      ->Name(#TypeTag "_" #DistTag "_StdexSort") STDEX_BENCH_SORT_SIZES
#define STDEX_BENCH_SORT_TYPE(TypeTag, T)                  \
  STDEX_BENCH_SORT_CASE(TypeTag, T, Sorted, Sorted);       \
  STDEX_BENCH_SORT_CASE(TypeTag, T, Reverse, Reverse);     \
  STDEX_BENCH_SORT_CASE(TypeTag, T, Partial50, Partial50); \
  STDEX_BENCH_SORT_CASE(TypeTag, T, Partial90, Partial90); \
  STDEX_BENCH_SORT_CASE(TypeTag, T, Partial99, Partial99); \
  STDEX_BENCH_SORT_CASE(TypeTag, T, Random, Random)
STDEX_BENCH_SORT_TYPE(Int32, std::int32_t);
STDEX_BENCH_SORT_TYPE(Double, double);
STDEX_BENCH_SORT_TYPE(String, std::string);
STDEX_BENCH_SORT_TYPE(PodBigObject, PodBigObject);
#if defined(__clang__)
#  pragma clang diagnostic pop
#endif
int main(int argc, char **argv)
{
  if (char const *generateDir = std::getenv("STDEX_BENCH_GENERATE_DATA");
      generateDir != nullptr && generateDir[0] != '\0') {
    try {
      generateAllDataFiles(generateDir);
      std::cout << "Generated sort benchmark data in " << generateDir << '\n';
      return 0;
    } catch (std::exception const &error) {
      std::cerr << "data generation failed: " << error.what() << '\n';
      return 1;
    }
  }
  benchmark::Initialize(&argc, argv);
  if (benchmark::ReportUnrecognizedArguments(argc, argv)) return 1;
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
