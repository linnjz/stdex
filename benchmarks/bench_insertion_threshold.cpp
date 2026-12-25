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

// bench_insertion_threshold.cpp
//
// Threshold design matrix for insertion_sort_threshold:
//   types : 4, 8, 16, 24-byte trivial structs, a 64-byte movable object,
//           a 64-byte POD object (move == 64-byte copy).
//   sizes : 8, 16, 24, 32, 40, 48, 56, 64
//   dists : Sorted, Reverse, Random, Partial99..50 (random disturbed
//           positions), Gap99..50 (2-gap interleaved ordering), Random.
//
// The benchmark reports three timings per case:
//   Insertion -- stdex::insertion_sort alone;
//   StdSort   -- std::sort on the same input;
//   StdexSort -- stdex::sort on the same input.
// The break-even between Insertion and the surrounding sort is the data a
// threshold is chosen from.  The published threshold experiment is in
// docs/specs/insertion-sort-threshold-report.md.

#include <benchmark/benchmark.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "insertion_sort.hpp"
#include "sort.hpp"

namespace
{
constexpr std::uint64_t kSeed = 42;

struct UInt32
{
  std::uint32_t key;

  friend bool operator< (UInt32 const &a, UInt32 const &b) noexcept { return a.key < b.key; }
};

struct UInt64
{
  std::uint64_t key;

  friend bool operator< (UInt64 const &a, UInt64 const &b) noexcept { return a.key < b.key; }
};

struct Struct16
{
  std::uint64_t key;
  std::uint64_t payload[1];

  friend bool operator< (Struct16 const &a, Struct16 const &b) noexcept { return a.key < b.key; }
};

struct Struct24
{
  std::uint64_t key;
  std::uint64_t payload[2];

  friend bool operator< (Struct24 const &a, Struct24 const &b) noexcept { return a.key < b.key; }
};

// 64-byte object whose move only touches the key: models a heap-backed
// object (e.g. a large string) where moving is pointer-cheap.
struct alignas(64) BigMovable
{
  std::uint64_t key;
  std::uint64_t pad[6];
  std::unique_ptr<std::uint64_t[]> payload;

  BigMovable()
      : key(0)
      , pad {}
      , payload(nullptr)
  {
  }

  BigMovable(BigMovable &&other) noexcept
      : key(other.key)
      , pad {}
      , payload(std::move(other.payload))
  {
  }

  BigMovable &operator= (BigMovable &&other) noexcept
  {
    key     = other.key;
    payload = std::move(other.payload);
    return *this;
  }

  BigMovable(BigMovable const &)             = delete;
  BigMovable &operator= (BigMovable const &) = delete;

  friend bool operator< (BigMovable const &a, BigMovable const &b) noexcept { return a.key < b.key; }
};

// 64-byte POD object: its move is a 64-byte copy (like std::array).
struct alignas(64) BigPOD
{
  std::uint64_t key;
  std::uint64_t payload[7];

  friend bool operator< (BigPOD const &a, BigPOD const &b) noexcept { return a.key < b.key; }
};

static_assert(sizeof(UInt32) == 4 && sizeof(UInt64) == 8 && sizeof(Struct16) == 16 && sizeof(Struct24) == 24);
static_assert(sizeof(BigMovable) == 64 && sizeof(BigPOD) == 64);
static_assert(!std::is_trivially_copyable_v<BigMovable> && std::is_trivially_copyable_v<BigPOD>);

enum class Distribution
{
  Sorted,
  Reverse,
  Random,
  Partial99,
  Partial90,
  Partial80,
  Partial70,
  Partial60,
  Partial50,
  Gap99,
  Gap90,
  Gap80,
  Gap70,
  Gap60,
  Gap50,
};

constexpr double orderedRatio(Distribution dist)
{
  switch (dist) {
  case Distribution::Partial99 :
  case Distribution::Gap99 :
    return 0.99;
  case Distribution::Partial90 :
  case Distribution::Gap90 :
    return 0.90;
  case Distribution::Partial80 :
  case Distribution::Gap80 :
    return 0.80;
  case Distribution::Partial70 :
  case Distribution::Gap70 :
    return 0.70;
  case Distribution::Partial60 :
  case Distribution::Gap60 :
    return 0.60;
  case Distribution::Partial50 :
  case Distribution::Gap50 :
    return 0.50;
  default :
    return 1.0;
  }
}

bool isGapDistribution(Distribution dist)
{
  return dist == Distribution::Gap99 || dist == Distribution::Gap90 || dist == Distribution::Gap80 || dist == Distribution::Gap70 || dist == Distribution::Gap60 || dist == Distribution::Gap50;
}

[[maybe_unused]] constexpr char const *distTag(Distribution dist)
{
  switch (dist) {
  case Distribution::Sorted    : return "Sorted";
  case Distribution::Reverse   : return "Reverse";
  case Distribution::Random    : return "Random";
  case Distribution::Partial99 : return "Partial99";
  case Distribution::Partial90 : return "Partial90";
  case Distribution::Partial80 : return "Partial80";
  case Distribution::Partial70 : return "Partial70";
  case Distribution::Partial60 : return "Partial60";
  case Distribution::Partial50 : return "Partial50";
  case Distribution::Gap99     : return "Gap99";
  case Distribution::Gap90     : return "Gap90";
  case Distribution::Gap80     : return "Gap80";
  case Distribution::Gap70     : return "Gap70";
  case Distribution::Gap60     : return "Gap60";
  case Distribution::Gap50     : return "Gap50";
  }
  return "Unknown";
}

template <class T>
T makeValue(std::uint32_t rank);

template <>
UInt32 makeValue<UInt32>(std::uint32_t r)
{
  return { r };
}

template <>
UInt64 makeValue<UInt64>(std::uint32_t r)
{
  return { r };
}

template <>
Struct16 makeValue<Struct16>(std::uint32_t r)
{
  return { r, { r * 13u } };
}

template <>
Struct24 makeValue<Struct24>(std::uint32_t r)
{
  return {
    r,
    { r * 13u, r * 17u }
  };
}

template <>
BigMovable makeValue<BigMovable>(std::uint32_t r)
{
  BigMovable v;
  v.key = r;
  for (std::uint32_t i = 0; i < 6u; ++i) v.pad[i] = r * 3u + i;
  v.payload    = std::make_unique<std::uint64_t[]>(4);
  v.payload[0] = r;
  return v;
}

template <>
BigPOD makeValue<BigPOD>(std::uint32_t r)
{
  BigPOD v {};
  v.key = r;
  for (std::uint32_t i = 0; i < 7u; ++i) v.payload[i] = r * 3u + i;
  return v;
}

void disturb(std::vector<std::uint32_t> &v, double ratio, std::mt19937_64 &rng)
{
  std::size_t const m   = v.size();
  std::size_t disturbed = static_cast<std::size_t>(static_cast<double>(m) * (1.0 - ratio) + 0.5);
  if (disturbed < 2 && m >= 2) disturbed = 2;
  if (disturbed > m) disturbed = m;
  std::vector<std::size_t> pos(m);
  std::iota(pos.begin(), pos.end(), std::size_t { 0 });
  for (std::size_t i = 0; i < disturbed; ++i) {
    std::uniform_int_distribution<std::size_t> pick { i, m - 1 };
    std::swap(pos[i], pos[pick(rng)]);
  }
  for (std::size_t i = disturbed; i > 1; --i) {
    std::uniform_int_distribution<std::size_t> pick { 0, i - 1 };
    std::swap(v[pos[i - 1]], v[pos[pick(rng)]]);
  }
}

// Returns the desired relative order of ranks 0..n-1 for a distribution.
std::vector<std::uint32_t> makeOrder(std::size_t n, Distribution dist)
{
  std::vector<std::uint32_t> v(n);
  std::iota(v.begin(), v.end(), 0u);
  std::mt19937_64 rng { kSeed ^ (static_cast<std::uint64_t>(n) * 0x9E'37'79'B9'7F'4A'7C'15ULL) ^
                        static_cast<std::uint64_t>(dist) };
  if (dist == Distribution::Sorted) return v;
  if (dist == Distribution::Reverse) {
    std::reverse(v.begin(), v.end());
    return v;
  }
  if (dist == Distribution::Random) {
    std::shuffle(v.begin(), v.end(), rng);
    return v;
  }
  if (!isGapDistribution(dist)) {
    disturb(v, orderedRatio(dist), rng);
    return v;
  }
  std::vector<std::uint32_t> even, odd;
  for (std::size_t i = 0; i < n; ++i) (i % 2 == 0 ? even : odd).push_back(v[i]);
  disturb(even, orderedRatio(dist), rng);
  disturb(odd, orderedRatio(dist), rng);
  for (std::size_t i = 0; i < n; ++i) v[i] = (i % 2 == 0) ? even[i / 2] : odd[i / 2];
  return v;
}

template <class T>
std::vector<T> makeData(std::size_t n, Distribution dist)
{
  auto const order = makeOrder(n, dist);
  std::vector<T> v;
  v.reserve(n);
  for (auto rank : order) v.push_back(makeValue<T>(rank));
  return v;
}

template <class T>
void restore(std::vector<T> &work, std::vector<T> const &input)
{
  if constexpr (std::is_same_v<T, BigMovable>) {
    for (std::size_t i = 0; i < work.size(); ++i) {
      work[i].key        = input[i].key;
      work[i].payload    = std::make_unique<std::uint64_t[]>(4);
      work[i].payload[0] = input[i].payload[0];
    }
  } else {
    std::copy(input.begin(), input.end(), work.begin());
  }
}

enum class Algorithm
{
  Insertion,
  StdSort,
  StdexSort,
};

template <class T, Distribution Dist, Algorithm Algo>
void benchThreshold(benchmark::State &state)
{
  auto const n     = static_cast<std::size_t>(state.range(0));
  auto const input = makeData<T>(n, Dist);
  auto work        = makeData<T>(n, Dist);

  for (auto _ : state) {
    restore(work, input);
    if constexpr (Algo == Algorithm::Insertion) {
      stdex::insertion_sort(work.begin(), work.end(), std::less<T> {});
    } else if constexpr (Algo == Algorithm::StdSort) {
      std::sort(work.begin(), work.end(), std::less<T> {});
    } else {
      stdex::sort(work.begin(), work.end(), std::less<T> {});
    }
    benchmark::DoNotOptimize(work);
    benchmark::ClobberMemory();
  }

  if (!std::is_sorted(work.begin(), work.end(), std::less<T> {})) {
    state.SkipWithError("sort result is not sorted");
    return;
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}
} // namespace

#define STDEX_THRESHOLD_ARGS ->Arg(8)->Arg(16)->Arg(24)->Arg(32)->Arg(40)->Arg(48)->Arg(56)->Arg(64)

#define STDEX_THRESHOLD_CASE(Tag, T, Dist)                                        \
  BENCHMARK_TEMPLATE(benchThreshold, T, Distribution::Dist, Algorithm::Insertion) \
      ->Name(#Tag "_" #Dist "_Insertion") STDEX_THRESHOLD_ARGS;                   \
  BENCHMARK_TEMPLATE(benchThreshold, T, Distribution::Dist, Algorithm::StdSort)   \
      ->Name(#Tag "_" #Dist "_StdSort") STDEX_THRESHOLD_ARGS;                     \
  BENCHMARK_TEMPLATE(benchThreshold, T, Distribution::Dist, Algorithm::StdexSort) \
      ->Name(#Tag "_" #Dist "_StdexSort") STDEX_THRESHOLD_ARGS

#define STDEX_THRESHOLD_DISTS(Tag, T)      \
  STDEX_THRESHOLD_CASE(Tag, T, Sorted);    \
  STDEX_THRESHOLD_CASE(Tag, T, Reverse);   \
  STDEX_THRESHOLD_CASE(Tag, T, Random);    \
  STDEX_THRESHOLD_CASE(Tag, T, Partial99); \
  STDEX_THRESHOLD_CASE(Tag, T, Partial90); \
  STDEX_THRESHOLD_CASE(Tag, T, Partial80); \
  STDEX_THRESHOLD_CASE(Tag, T, Partial70); \
  STDEX_THRESHOLD_CASE(Tag, T, Partial60); \
  STDEX_THRESHOLD_CASE(Tag, T, Partial50); \
  STDEX_THRESHOLD_CASE(Tag, T, Gap99);     \
  STDEX_THRESHOLD_CASE(Tag, T, Gap90);     \
  STDEX_THRESHOLD_CASE(Tag, T, Gap80);     \
  STDEX_THRESHOLD_CASE(Tag, T, Gap70);     \
  STDEX_THRESHOLD_CASE(Tag, T, Gap60);     \
  STDEX_THRESHOLD_CASE(Tag, T, Gap50)

STDEX_THRESHOLD_DISTS(UInt32, UInt32);
STDEX_THRESHOLD_DISTS(UInt64, UInt64);
STDEX_THRESHOLD_DISTS(Struct16, Struct16);
STDEX_THRESHOLD_DISTS(Struct24, Struct24);
STDEX_THRESHOLD_DISTS(BigMovable, BigMovable);
STDEX_THRESHOLD_DISTS(BigPOD, BigPOD);

#undef STDEX_THRESHOLD_DISTS
#undef STDEX_THRESHOLD_CASE
#undef STDEX_THRESHOLD_ARGS

BENCHMARK_MAIN();
