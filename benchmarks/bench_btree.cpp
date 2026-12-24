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

// bench_btree.cpp
/// \file Ordered-container comparison: std vs Boost.Container vs Abseil vs
/// stdex B-tree/B+ tree/B* variants.
///
/// Every container receives the same shuffled unique integer keys and the same
/// shuffled hit/miss lookup keys (fixed seed). Insertion creates a fresh
/// container per iteration and excludes its destruction from timing; lookup
/// builds the container once outside the timed loop. Erase builds a fresh
/// container per iteration under PauseTiming and times only the erase pass.
/// Multi-key erasure uses fixed-seed repeated-key groups to exercise
/// `erase(key)` over large equivalence classes. The TopDown erase variants
/// select top-down underflow repair; insertion ignores `rebalance_direction`
/// and always uses the unified planned pass, so it is not duplicated by
/// direction.
///
/// Set STDEX_BENCH_BTREE_ERASE_ONLY=1 to compile only the erase suite while
/// tuning erasure; the pre-existing Insert/Find benchmarks are then skipped.
#ifndef STDEX_BENCH_BTREE_ERASE_ONLY
#define STDEX_BENCH_BTREE_ERASE_ONLY 0
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#if !STDEX_BENCH_BTREE_ERASE_ONLY
#include <map>
#include <set>
#endif
#include <string>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>

#include <absl/container/btree_map.h>
#include <absl/container/btree_set.h>
#if !STDEX_BENCH_BTREE_ERASE_ONLY
#include <boost/container/map.hpp>
#include <boost/container/set.hpp>
#endif

#include "bplus_tree_map.hpp"
#include "bplus_tree_set.hpp"
#include "bstar_tree_map.hpp"
#include "bstar_tree_set.hpp"
#include "bstarplus_tree_map.hpp"
#include "bstarplus_tree_set.hpp"
#include "btree_map.hpp"
#include "btree_set.hpp"

namespace
{
struct KeyData
{
  std::vector<int> keys;
  std::vector<int> lookup;
  std::vector<int> miss;
};

KeyData make_key_data(std::size_t n)
{
  auto shuffled = [](std::size_t first, std::size_t count, unsigned seed) {
    std::vector<int> values(count);
    std::iota(values.begin(), values.end(), static_cast<int>(first));
    std::shuffle(values.begin(), values.end(), std::mt19937 { seed });
    return values;
  };

  KeyData data;
  data.keys   = shuffled(0, n, 42);
  data.lookup = shuffled(0, n, 43);
  data.miss   = shuffled(n, n, 44);
  return data;
}

template <class Container, class = void>
struct has_mapped_type : std::false_type
{
};

template <class Container>
struct has_mapped_type<Container, std::void_t<typename Container::mapped_type>> : std::true_type
{
};

template <class Container, class = void>
struct has_stdex_map_traits : std::false_type
{
};

template <class Container>
struct has_stdex_map_traits<Container, std::void_t<typename Container::traits_type>>
    : std::bool_constant<Container::traits_type::is_map>
{
};

template <class Container>
constexpr bool is_map_container_v =
    has_mapped_type<Container>::value || has_stdex_map_traits<Container>::value;

template <class Container>
void insert_key(Container &container, int key)
{
  if constexpr (is_map_container_v<Container>) {
    container.emplace(key, key);
  } else {
    container.emplace(key);
  }
}

template <class Container>
std::int64_t lookup_value(typename Container::const_iterator it)
{
  if constexpr (is_map_container_v<Container>) {
    return static_cast<std::int64_t>(it->second);
  } else {
    return 1;
  }
}

#if !STDEX_BENCH_BTREE_ERASE_ONLY
template <class Container>
void BM_Insert(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  for (auto _ : state) {
    state.PauseTiming();
    std::optional<Container> container;
    container.emplace();
    state.ResumeTiming();

    for (int const key : data.keys) insert_key(*container, key);
    benchmark::DoNotOptimize(container->size());

    state.PauseTiming();
    container.reset();
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.keys.size()));
}

template <class Container>
void BM_FindHit(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  Container container;
  for (int const key : data.keys) insert_key(container, key);

  for (auto _ : state) {
    std::int64_t sum = 0;
    for (int const key : data.lookup) {
      auto const it = container.find(key);
      if (it != container.end()) sum += lookup_value<Container>(it);
    }
    benchmark::DoNotOptimize(sum);
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.lookup.size()));
}

template <class Container>
void BM_FindMiss(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  Container container;
  for (int const key : data.keys) insert_key(container, key);

  for (auto _ : state) {
    std::int64_t found = 0;
    for (int const key : data.miss) found += (container.find(key) != container.end());
    benchmark::DoNotOptimize(found);
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.miss.size()));
}

template <class Container>
void register_benchmarks(char const *prefix, char const *name)
{
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/Insert", &BM_Insert<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/FindHit", &BM_FindHit<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/FindMiss", &BM_FindMiss<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
}
#endif // !STDEX_BENCH_BTREE_ERASE_ONLY

// -----------------------------------------------------------------------------
// Erase benchmarks
// -----------------------------------------------------------------------------

template <class Container>
void BM_EraseKey(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  std::optional<Container> container;
  for (auto _ : state) {
    state.PauseTiming();
    container.emplace();
    for (int const key : data.keys) insert_key(*container, key);
    state.ResumeTiming();

    std::size_t removed = 0;
    for (int const key : data.keys) removed += container->erase(key);
    benchmark::DoNotOptimize(removed);
    benchmark::DoNotOptimize(container->size());

    state.PauseTiming();
    container.reset();
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.keys.size()));
}

template <class Container>
void BM_EraseIterator(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  std::optional<Container> container;
  for (auto _ : state) {
    state.PauseTiming();
    container.emplace();
    for (int const key : data.keys) insert_key(*container, key);
    state.ResumeTiming();

    for (auto it = container->begin(); it != container->end();) it = container->erase(it);
    benchmark::DoNotOptimize(container->size());

    state.PauseTiming();
    container.reset();
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.keys.size()));
}

template <class Container>
void BM_EraseRange(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  std::optional<Container> container;
  for (auto _ : state) {
    state.PauseTiming();
    container.emplace();
    for (int const key : data.keys) insert_key(*container, key);
    state.ResumeTiming();

    container->erase(container->begin(), container->end());
    benchmark::DoNotOptimize(container->size());

    state.PauseTiming();
    container.reset();
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.keys.size()));
}

template <class Container>
void BM_EraseRangeHalf(benchmark::State &state)
{
  KeyData const data = make_key_data(static_cast<std::size_t>(state.range(0)));
  std::optional<Container> container;
  for (auto _ : state) {
    state.PauseTiming();
    container.emplace();
    for (int const key : data.keys) insert_key(*container, key);
    auto first = container->begin();
    auto last  = first;
    std::advance(last, static_cast<std::ptrdiff_t>(data.keys.size() / 2));
    state.ResumeTiming();

    auto const next = container->erase(first, last);
    benchmark::DoNotOptimize(next);
    benchmark::DoNotOptimize(container->size());

    state.PauseTiming();
    container.reset();
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(data.keys.size() / 2));
}

struct MultiKeyData
{
  std::vector<int> elements; // Repeated keys, shuffled for insertion.
  std::vector<int> distinct; // Distinct keys, shuffled for erase(key) calls.
};

MultiKeyData make_multi_key_data(std::size_t n, std::size_t group)
{
  group = std::max<std::size_t>(1, group);
  std::size_t const distinct_count = (n + group - 1) / group;
  MultiKeyData data;
  data.elements.reserve(n);
  for (std::size_t key = 0; key < distinct_count; ++key) {
    std::size_t const count = std::min(group, n - data.elements.size());
    for (std::size_t r = 0; r < count; ++r) data.elements.push_back(static_cast<int>(key));
  }
  data.distinct.resize(distinct_count);
  std::iota(data.distinct.begin(), data.distinct.end(), 0);
  std::shuffle(data.elements.begin(), data.elements.end(), std::mt19937 { 45 });
  std::shuffle(data.distinct.begin(), data.distinct.end(), std::mt19937 { 46 });
  return data;
}

template <class Container>
void BM_MultiEraseKey(benchmark::State &state)
{
  std::size_t const n     = static_cast<std::size_t>(state.range(0));
  std::size_t const group = static_cast<std::size_t>(state.range(1));
  MultiKeyData const data = make_multi_key_data(n, group);
  std::optional<Container> container;
  for (auto _ : state) {
    state.PauseTiming();
    container.emplace();
    for (int const key : data.elements) insert_key(*container, key);
    state.ResumeTiming();

    std::size_t removed = 0;
    for (int const key : data.distinct) removed += container->erase(key);
    benchmark::DoNotOptimize(removed);
    benchmark::DoNotOptimize(container->size());

    state.PauseTiming();
    container.reset();
    state.ResumeTiming();
  }
  state.SetItemsProcessed(state.iterations() * static_cast<std::int64_t>(n));
}

template <class Container>
void register_erase_benchmarks(char const *prefix, char const *name)
{
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/EraseKey", &BM_EraseKey<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/EraseIterator", &BM_EraseIterator<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/EraseRange", &BM_EraseRange<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
  benchmark::RegisterBenchmark(std::string(prefix) + "/" + name + "/EraseRangeHalf", &BM_EraseRangeHalf<Container>)
      ->Arg(100000)
      ->Arg(1000000)
      ->Unit(benchmark::kMillisecond);
}

template <class Container>
void register_multi_erase_benchmarks(char const *name)
{
  benchmark::RegisterBenchmark(std::string("MultiMap/") + name + "/EraseKey", &BM_MultiEraseKey<Container>)
      ->Args({ 100000, 1 })
      ->Args({ 100000, 16 })
      ->Args({ 100000, 256 })
      ->Args({ 1000000, 1 })
      ->Args({ 1000000, 16 })
      ->Args({ 1000000, 256 })
      ->Args({ 1000000, 4096 })
      ->Unit(benchmark::kMillisecond);
}

template <class BaseTraits, stdex::btree_flavor Flavor,
          stdex::btree_insert_overflow_action Overflow,
          stdex::btree_rebalance_direction Direction>
struct bench_traits : BaseTraits
{
  static constexpr auto flavor                 = Flavor;
  static constexpr auto insert_overflow_action = Overflow;
  static constexpr auto rebalance_direction    = Direction;
};

template <stdex::btree_flavor Flavor,
          stdex::btree_insert_overflow_action Overflow,
          stdex::btree_rebalance_direction Direction>
using erase_direction_map = stdex::btree<
    bench_traits<stdex::btree_map_traits<int, int>, Flavor, Overflow, Direction>>;

template <stdex::btree_flavor Flavor,
          stdex::btree_insert_overflow_action Overflow,
          stdex::btree_rebalance_direction Direction>
using erase_direction_set = stdex::btree<
    bench_traits<stdex::btree_set_traits<int>, Flavor, Overflow, Direction>>;

struct Registrar
{
  Registrar()
  {
#if !STDEX_BENCH_BTREE_ERASE_ONLY
    register_benchmarks<std::map<int, int>>("Map", "Std");
    register_benchmarks<boost::container::map<int, int>>("Map", "BoostContainer");
    register_benchmarks<absl::btree_map<int, int>>("Map", "Absl");
    register_benchmarks<stdex::btree_map<int, int>>("Map", "StdexBTree");
    register_benchmarks<stdex::bplus_tree_map<int, int>>("Map", "StdexBPlus");
    register_benchmarks<stdex::bstar_tree_map<int, int>>("Map", "StdexBStar");
    register_benchmarks<stdex::bstarplus_tree_map<int, int>>("Map", "StdexBStarPlus");
    register_benchmarks<stdex::btree_map<int, int,
                                        stdex::btree_leaf_fanout<stdex::btree_map_traits<int, int>>>>("Map", "StdexBTreeLeaf");
    register_benchmarks<stdex::bplus_tree_map<int, int,
                                               stdex::btree_leaf_fanout<stdex::bplus_tree_map_traits<int, int>>>>("Map", "StdexBPlusLeaf");
    register_benchmarks<stdex::bstar_tree_map<int, int,
                                               stdex::btree_leaf_fanout<stdex::bstar_tree_map_traits<int, int>>>>("Map", "StdexBStarLeaf");
    register_benchmarks<stdex::bstarplus_tree_map<int, int,
                                                   stdex::btree_leaf_fanout<stdex::bstarplus_tree_map_traits<int, int>>>>("Map", "StdexBStarPlusLeaf");

    register_benchmarks<std::set<int>>("Set", "Std");
    register_benchmarks<absl::btree_set<int>>("Set", "Absl");
    register_benchmarks<stdex::btree_set<int>>("Set", "StdexBTree");
    register_benchmarks<stdex::bplus_tree_set<int>>("Set", "StdexBPlus");
    register_benchmarks<stdex::bstar_tree_set<int>>("Set", "StdexBStar");
    register_benchmarks<stdex::bstarplus_tree_set<int>>("Set", "StdexBStarPlus");
    register_benchmarks<stdex::btree_set<int,
                                        stdex::btree_leaf_fanout<stdex::btree_set_traits<int>>>>("Set", "StdexBTreeLeaf");
    register_benchmarks<stdex::bplus_tree_set<int,
                                               stdex::btree_leaf_fanout<stdex::bplus_tree_set_traits<int>>>>("Set", "StdexBPlusLeaf");
    register_benchmarks<stdex::bstar_tree_set<int,
                                               stdex::btree_leaf_fanout<stdex::bstar_tree_set_traits<int>>>>("Set", "StdexBStarLeaf");
    register_benchmarks<stdex::bstarplus_tree_set<int,
                                                   stdex::btree_leaf_fanout<stdex::bstarplus_tree_set_traits<int>>>>("Set", "StdexBStarPlusLeaf");
#endif // !STDEX_BENCH_BTREE_ERASE_ONLY

#if !STDEX_BENCH_BTREE_ERASE_ONLY
    register_erase_benchmarks<std::map<int, int>>("Map", "Std");
    register_erase_benchmarks<boost::container::map<int, int>>("Map", "BoostContainer");
#endif // !STDEX_BENCH_BTREE_ERASE_ONLY
    register_erase_benchmarks<absl::btree_map<int, int>>("Map", "Absl");
    register_erase_benchmarks<stdex::btree_map<int, int>>("Map", "StdexBTree");
    register_erase_benchmarks<stdex::bplus_tree_map<int, int>>("Map", "StdexBPlus");
    register_erase_benchmarks<stdex::bstar_tree_map<int, int>>("Map", "StdexBStar");
    register_erase_benchmarks<stdex::bstarplus_tree_map<int, int>>("Map", "StdexBStarPlus");
    using namespace stdex;
    register_erase_benchmarks<erase_direction_map<btree_flavor::b_tree,
                                                   btree_insert_overflow_action::median_split,
                                                   btree_rebalance_direction::top_down>>(
        "Map", "StdexBTreeEraseTopDown");
    register_erase_benchmarks<erase_direction_map<btree_flavor::b_plus_tree,
                                                   btree_insert_overflow_action::median_split,
                                                   btree_rebalance_direction::top_down>>(
        "Map", "StdexBPlusEraseTopDown");
    register_erase_benchmarks<erase_direction_map<btree_flavor::b_tree,
                                                   btree_insert_overflow_action::redistribute_then_split,
                                                   btree_rebalance_direction::top_down>>(
        "Map", "StdexBStarEraseTopDown");
    register_erase_benchmarks<erase_direction_map<btree_flavor::b_plus_tree,
                                                   btree_insert_overflow_action::redistribute_then_split,
                                                   btree_rebalance_direction::top_down>>(
        "Map", "StdexBStarPlusEraseTopDown");

#if !STDEX_BENCH_BTREE_ERASE_ONLY
    register_erase_benchmarks<std::set<int>>("Set", "Std");
    register_erase_benchmarks<boost::container::set<int>>("Set", "BoostContainer");
#endif // !STDEX_BENCH_BTREE_ERASE_ONLY
    register_erase_benchmarks<absl::btree_set<int>>("Set", "Absl");
    register_erase_benchmarks<stdex::btree_set<int>>("Set", "StdexBTree");
    register_erase_benchmarks<stdex::bplus_tree_set<int>>("Set", "StdexBPlus");
    register_erase_benchmarks<stdex::bstar_tree_set<int>>("Set", "StdexBStar");
    register_erase_benchmarks<stdex::bstarplus_tree_set<int>>("Set", "StdexBStarPlus");
    register_erase_benchmarks<erase_direction_set<btree_flavor::b_tree,
                                                   btree_insert_overflow_action::median_split,
                                                   btree_rebalance_direction::top_down>>(
        "Set", "StdexBTreeEraseTopDown");
    register_erase_benchmarks<erase_direction_set<btree_flavor::b_plus_tree,
                                                   btree_insert_overflow_action::median_split,
                                                   btree_rebalance_direction::top_down>>(
        "Set", "StdexBPlusEraseTopDown");
    register_erase_benchmarks<erase_direction_set<btree_flavor::b_tree,
                                                   btree_insert_overflow_action::redistribute_then_split,
                                                   btree_rebalance_direction::top_down>>(
        "Set", "StdexBStarEraseTopDown");
    register_erase_benchmarks<erase_direction_set<btree_flavor::b_plus_tree,
                                                   btree_insert_overflow_action::redistribute_then_split,
                                                   btree_rebalance_direction::top_down>>(
        "Set", "StdexBStarPlusEraseTopDown");

#if !STDEX_BENCH_BTREE_ERASE_ONLY
    register_multi_erase_benchmarks<std::multimap<int, int>>("Std");
    register_multi_erase_benchmarks<boost::container::multimap<int, int>>("BoostContainer");
#endif // !STDEX_BENCH_BTREE_ERASE_ONLY
    register_multi_erase_benchmarks<absl::btree_multimap<int, int>>("Absl");
    register_multi_erase_benchmarks<stdex::btree_multimap<int, int>>("StdexBTree");
    register_multi_erase_benchmarks<stdex::bplus_tree_multimap<int, int>>("StdexBPlus");
    register_multi_erase_benchmarks<stdex::bstar_tree_multimap<int, int>>("StdexBStar");
    register_multi_erase_benchmarks<stdex::bstarplus_tree_multimap<int, int>>("StdexBStarPlus");
  }
} g_registrar;
} // namespace
