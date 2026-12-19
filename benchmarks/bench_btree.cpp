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
/// builds the container once outside the timed loop. Erase is not registered
/// until btree::erase is implemented.
#include <algorithm>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include <benchmark/benchmark.h>

#include <absl/container/btree_map.h>
#include <absl/container/btree_set.h>
#include <boost/container/map.hpp>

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
using top_down_map = stdex::btree<
    bench_traits<stdex::btree_map_traits<int, int>, Flavor, Overflow, Direction>>;

template <stdex::btree_flavor Flavor,
          stdex::btree_insert_overflow_action Overflow,
          stdex::btree_rebalance_direction Direction>
using top_down_set = stdex::btree<
    bench_traits<stdex::btree_set_traits<int>, Flavor, Overflow, Direction>>;

struct Registrar
{
  Registrar()
  {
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

    using namespace stdex;
    register_benchmarks<top_down_map<btree_flavor::b_tree,
                                     btree_insert_overflow_action::median_split,
                                     btree_rebalance_direction::top_down>>("Map", "StdexBTreeTopDown");
    register_benchmarks<top_down_map<btree_flavor::b_plus_tree,
                                     btree_insert_overflow_action::median_split,
                                     btree_rebalance_direction::top_down>>("Map", "StdexBPlusTopDown");
    register_benchmarks<top_down_map<btree_flavor::b_tree,
                                     btree_insert_overflow_action::redistribute_then_split,
                                     btree_rebalance_direction::top_down>>("Map", "StdexBStarTopDown");
    register_benchmarks<top_down_map<btree_flavor::b_plus_tree,
                                     btree_insert_overflow_action::redistribute_then_split,
                                     btree_rebalance_direction::top_down>>("Map", "StdexBStarPlusTopDown");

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
    register_benchmarks<top_down_set<btree_flavor::b_tree,
                                     btree_insert_overflow_action::median_split,
                                     btree_rebalance_direction::top_down>>("Set", "StdexBTreeTopDown");
    register_benchmarks<top_down_set<btree_flavor::b_plus_tree,
                                     btree_insert_overflow_action::median_split,
                                     btree_rebalance_direction::top_down>>("Set", "StdexBPlusTopDown");
    register_benchmarks<top_down_set<btree_flavor::b_tree,
                                     btree_insert_overflow_action::redistribute_then_split,
                                     btree_rebalance_direction::top_down>>("Set", "StdexBStarTopDown");
    register_benchmarks<top_down_set<btree_flavor::b_plus_tree,
                                     btree_insert_overflow_action::redistribute_then_split,
                                     btree_rebalance_direction::top_down>>("Set", "StdexBStarPlusTopDown");
  }
} g_registrar;
} // namespace
