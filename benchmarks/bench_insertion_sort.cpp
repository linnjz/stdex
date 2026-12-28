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

// bench_insertion_sort.cpp
//
// Compares a faithful copy of MSVC STL's _Insertion_sort_unchecked against
// stdex::insertion_sort, so the two are measured under identical inputs and
// identical harness overhead. This isolates the algorithmic gap from the
// inliner and from data movement.
//
// Types        : int, double, std::string, PodBigObject (64-byte POD).
// Sizes        : 16, 20, 24, 32.
// Distributions: Sorted, Reverse, Random, and 30/40/50/70/90/99% ordered.
//                The 40% ordered case has two shapes: a contiguous sorted
//                prefix (Ordered40Contiguous) and alternating random and
//                sorted segments (Ordered40Segmented).
// Algorithms   : Msvc  -- replica of _Insertion_sort_unchecked (bidirectional).
//                Stdex -- stdex::insertion_sort.
//                Plain -- the same loop with the descending-run fast path
//                         removed, to show what that fast path is worth.
//
// Run (Release):
//   bench_insertion_sort.exe [--benchmark_filter='Int_16_Sorted_.*']

#include <benchmark/benchmark.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "small_sort.hpp"

namespace
{
constexpr std::uint64_t kSeed = 12345;

enum class Distribution
{
  Sorted,
  Reverse,
  Random,
  Ordered30,           // disturbed positions, 70% of them swapped
  Ordered40Contiguous, // sorted prefix, random tail
  Ordered40Segmented,  // random / sorted / random / sorted / random
  Ordered50,
  Ordered70,
  Ordered90,
  Ordered99,
};

enum class Algorithm
{
  Msvc,
  Stdex,
  Plain,
};

// 64-byte POD object: a move is a full 64-byte copy, like std::array<T, 8>.
struct alignas(64) PodBigObject
{
  std::uint64_t key        = 0;
  std::uint64_t payload[7] = {};

  friend constexpr bool operator< (PodBigObject const &lhs, PodBigObject const &rhs) noexcept
  {
    return lhs.key < rhs.key;
  }
};

static_assert(sizeof(PodBigObject) == 64, "PodBigObject is intended to model a cache-line-sized element");
static_assert(std::is_trivially_copyable_v<PodBigObject>);

// Faithful replica of MSVC STL _Insertion_sort_unchecked for bidirectional
// iterators. Kept structurally identical to the STL source so the two bodies
// optimise the same way; only the surrounding harness differs.
template <class BidIt, class Compare>
BidIt msvcInsertionSort(BidIt first, BidIt last, Compare comp)
{
  if (first == last) return last;
  for (BidIt mid = first; ++mid != last;) {
    BidIt hole      = mid;
    using ValueType = typename std::iterator_traits<BidIt>::value_type;
    ValueType val(std::move(*mid));
    if (comp(val, *first)) {
      // _Move_backward_unchecked(first, mid, ++hole): shift [first, mid) to
      // [first + 1, mid + 1] before inserting val at the front.
      BidIt src = mid;
      BidIt dst = mid;
      ++dst;
      while (src != first) {
        --src;
        --dst;
        *dst = std::move(*src);
      }
      *first = std::move(val);
    } else {
      for (BidIt prev = hole; comp(val, *--prev); hole = prev) {
        *hole = std::move(*prev);
      }
      *hole = std::move(val);
    }
  }
  return last;
}

// The same loop as msvcInsertionSort with the descending-run fast path
// removed, so the benchmark can attribute cost to that fast path alone.
template <class BidIt, class Compare>
BidIt plainInsertionSort(BidIt first, BidIt last, Compare comp)
{
  if (first == last) return last;
  for (BidIt mid = first; ++mid != last;) {
    BidIt hole      = mid;
    using ValueType = typename std::iterator_traits<BidIt>::value_type;
    ValueType val(std::move(*mid));
    if (comp(val, *first)) {
      BidIt src = mid;
      BidIt dst = mid;
      ++dst;
      while (src != first) {
        --src;
        --dst;
        *dst = std::move(*src);
      }
      *first = std::move(val);
    } else {
      for (BidIt prev = hole; comp(val, *--prev); hole = prev) {
        *hole = std::move(*prev);
      }
      *hole = std::move(val);
    }
  }
  return last;
}

void disturb(std::vector<std::uint32_t> &v, double ratio, std::mt19937_64 &rng)
{
  std::size_t const m   = v.size();
  std::size_t disturbed = static_cast<std::size_t>(static_cast<double>(m) * (1.0 - ratio) + 0.5);
  if (disturbed < 2 && m >= 2) disturbed = 2;
  if (disturbed > m) disturbed = m;
  for (std::size_t i = 0; i < disturbed; ++i) {
    std::uniform_int_distribution<std::size_t> pick { i, disturbed - 1 };
    std::swap(v[i], v[pick(rng)]);
  }
}

// Returns the desired relative order of ranks 0..n-1 for a distribution.
std::vector<std::uint32_t> makeOrder(std::size_t n, Distribution dist, std::mt19937_64 &rng)
{
  std::vector<std::uint32_t> v(n);
  std::iota(v.begin(), v.end(), 0u);
  switch (dist) {
  case Distribution::Sorted :
    return v;
  case Distribution::Reverse :
    std::reverse(v.begin(), v.end());
    return v;
  case Distribution::Random :
    std::shuffle(v.begin(), v.end(), rng);
    return v;
  case Distribution::Ordered30 :
  case Distribution::Ordered50 :
  case Distribution::Ordered70 :
  case Distribution::Ordered90 :
  case Distribution::Ordered99 : {
    double ratio = 0.5;
    switch (dist) {
    case Distribution::Ordered30 :
      ratio = 0.30;
      break;
    case Distribution::Ordered50 :
      ratio = 0.50;
      break;
    case Distribution::Ordered70 :
      ratio = 0.70;
      break;
    case Distribution::Ordered90 :
      ratio = 0.90;
      break;
    case Distribution::Ordered99 :
      ratio = 0.99;
      break;
    default :
      break;
    }
    disturb(v, ratio, rng);
    return v;
  }
  case Distribution::Ordered40Contiguous : {
    // The first 40% stays sorted; only the tail is shuffled.
    std::size_t orderedCount = static_cast<std::size_t>(static_cast<double>(n) * 0.40 + 0.5);
    if (orderedCount < 1) orderedCount = 1;
    if (orderedCount > n) orderedCount = n;
    for (std::size_t i = orderedCount; i < n; ++i) {
      std::uniform_int_distribution<std::size_t> pick { orderedCount, n - 1 };
      std::swap(v[i], v[pick(rng)]);
    }
    return v;
  }
  case Distribution::Ordered40Segmented : {
    // Five equal segments: random / sorted / random / sorted / random; the
    // sorted segments keep the original rank order after the shuffles.
    std::size_t const seg = n / 5;
    std::uint32_t rank    = 0;
    for (std::size_t i = 0; i < n; ++i) v[i] = rank++;
    auto shuffleSeg = [&](std::size_t s, std::size_t e) {
      for (std::size_t i = s; i < e; ++i) {
        std::uniform_int_distribution<std::size_t> pick { s, e - 1 };
        std::swap(v[i], v[pick(rng)]);
      }
    };
    shuffleSeg(0, seg);
    shuffleSeg(2 * seg, 3 * seg);
    shuffleSeg(4 * seg, n);
    return v;
  }
  }
  return v;
}

template <class T>
T makeValue(std::uint32_t rank);

template <>
int makeValue<int>(std::uint32_t rank)
{
  return static_cast<int>(rank);
}

template <>
double makeValue<double>(std::uint32_t rank)
{
  return static_cast<double>(rank);
}

template <>
std::string makeValue<std::string>(std::uint32_t rank)
{
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "str%08u", rank);
  return std::string(buffer);
}

template <>
PodBigObject makeValue<PodBigObject>(std::uint32_t rank)
{
  PodBigObject value {};
  value.key = rank;
  for (std::uint32_t i = 0; i < 7u; ++i) value.payload[i] = static_cast<std::uint64_t>(rank) * 3u + i;
  return value;
}

template <class T>
std::vector<T> makeData(std::size_t n, Distribution dist)
{
  std::mt19937_64 rng { kSeed ^ (static_cast<std::uint64_t>(n) * 0x9E'37'79'B9'7F'4A'7C'15ULL) ^
                        static_cast<std::uint64_t>(dist) };
  auto const order = makeOrder(n, dist, rng);
  std::vector<T> v;
  v.reserve(n);
  for (auto rank : order) v.push_back(makeValue<T>(rank));
  return v;
}

template <class T>
void restore(std::vector<T> &work, std::vector<T> const &input)
{
  std::copy(input.begin(), input.end(), work.begin());
}

template <class T, Distribution Dist, Algorithm Algo>
void benchInsertion(benchmark::State &state)
{
  auto const n     = static_cast<std::size_t>(state.range(0));
  auto const input = makeData<T>(n, Dist);
  auto work        = makeData<T>(n, Dist);

  for (auto _ : state) {
    restore(work, input);
    if constexpr (Algo == Algorithm::Msvc) {
      msvcInsertionSort(work.begin(), work.end(), std::less<T> {});
    } else if constexpr (Algo == Algorithm::Plain) {
      plainInsertionSort(work.begin(), work.end(), std::less<T> {});
    } else {
      stdex::insertion_sort(work.begin(), work.end(), std::less<T> {});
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

// Google Benchmark's BENCHMARK macro uses __COUNTER__; Clang 22 diagnoses it
// as a C2y extension under -pedantic -Werror even in C++23 mode.
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wc2y-extensions"
#endif
#define STDEX_BENCH_INSERTION_CASE(TypeTag, T, DistTag, Dist, Size, AlgoTag, Algo) \
  BENCHMARK_TEMPLATE(benchInsertion, T, Distribution::Dist, Algorithm::Algo)       \
      ->Name(#TypeTag "_" #Size "_" #DistTag "_" #AlgoTag)                         \
      ->Arg(Size)
#define STDEX_BENCH_INSERTION_DISTS(TypeTag, T, Size)                                      \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Sorted, Sorted, Size, Msvc, Msvc);                \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Sorted, Sorted, Size, Stdex, Stdex);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Sorted, Sorted, Size, Plain, Plain);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Reverse, Reverse, Size, Msvc, Msvc);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Reverse, Reverse, Size, Stdex, Stdex);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Reverse, Reverse, Size, Plain, Plain);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Random, Random, Size, Msvc, Msvc);                \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Random, Random, Size, Stdex, Stdex);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Random, Random, Size, Plain, Plain);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord30, Ordered30, Size, Msvc, Msvc);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord30, Ordered30, Size, Stdex, Stdex);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord30, Ordered30, Size, Plain, Plain);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord40C, Ordered40Contiguous, Size, Msvc, Msvc);   \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord40C, Ordered40Contiguous, Size, Stdex, Stdex); \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord40C, Ordered40Contiguous, Size, Plain, Plain); \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord40S, Ordered40Segmented, Size, Msvc, Msvc);    \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord40S, Ordered40Segmented, Size, Stdex, Stdex);  \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord40S, Ordered40Segmented, Size, Plain, Plain);  \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord50, Ordered50, Size, Msvc, Msvc);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord50, Ordered50, Size, Stdex, Stdex);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord50, Ordered50, Size, Plain, Plain);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord70, Ordered70, Size, Msvc, Msvc);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord70, Ordered70, Size, Stdex, Stdex);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord70, Ordered70, Size, Plain, Plain);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord90, Ordered90, Size, Msvc, Msvc);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord90, Ordered90, Size, Stdex, Stdex);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord90, Ordered90, Size, Plain, Plain);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord99, Ordered99, Size, Msvc, Msvc);              \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord99, Ordered99, Size, Stdex, Stdex);            \
  STDEX_BENCH_INSERTION_CASE(TypeTag, T, Ord99, Ordered99, Size, Plain, Plain)
#define STDEX_BENCH_INSERTION_SIZES(TypeTag, T) \
  STDEX_BENCH_INSERTION_DISTS(TypeTag, T, 16);  \
  STDEX_BENCH_INSERTION_DISTS(TypeTag, T, 20);  \
  STDEX_BENCH_INSERTION_DISTS(TypeTag, T, 24);  \
  STDEX_BENCH_INSERTION_DISTS(TypeTag, T, 32)
STDEX_BENCH_INSERTION_SIZES(Int, int);
STDEX_BENCH_INSERTION_SIZES(Double, double);
STDEX_BENCH_INSERTION_SIZES(String, std::string);
STDEX_BENCH_INSERTION_SIZES(PodBigObject, PodBigObject);
#undef STDEX_BENCH_INSERTION_SIZES
#undef STDEX_BENCH_INSERTION_DISTS
#undef STDEX_BENCH_INSERTION_CASE
#if defined(__clang__)
#  pragma clang diagnostic pop
#endif

BENCHMARK_MAIN();
