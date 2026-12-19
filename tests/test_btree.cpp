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

// test_btree.cpp
//
// Acceptance tests for the ordered B-tree family. This file covers the node
// layer, empty containers, the verify() invariant checker, iterator
// conformance, height(), the full lookup surface (find/count/contains, ordered
// bounds, equal_range, heterogeneous lookup, map at/lookup), and the insertion
// engine (fast path, hints, ranges, median/B* overflow handling in both
// directions, exception safety, and B+ separator maintenance).
//
// Erasure is deliberately not exercised here yet: its engine implementation is
// still being ported.

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <ranges>
#include <scoped_allocator>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "bplus_tree_map.hpp"
#include "bplus_tree_set.hpp"
#include "bstar_tree_map.hpp"
#include "bstar_tree_set.hpp"
#include "bstarplus_tree_map.hpp"
#include "bstarplus_tree_set.hpp"
#include "btree_map.hpp"
#include "btree_set.hpp"
#include "optional.hpp"
#if defined(_MSC_VER) && defined(_DEBUG)
#include "test_runtime.hpp"
#endif

namespace
{
using namespace stdex;

int g_pass = 0;
int g_fail = 0;

#define CHECK(...)                                                             \
  do {                                                                         \
    if (__VA_ARGS__) {                                                         \
      ++g_pass;                                                                \
    } else {                                                                   \
      ++g_fail;                                                                \
      std::fprintf(stderr, "  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    }                                                                          \
  } while (0)

#define CHECK_THROWS(...)                                                      \
  do {                                                                         \
    bool threw_ = false;                                                       \
    try {                                                                      \
      __VA_ARGS__;                                                             \
    } catch (...) {                                                            \
      threw_ = true;                                                           \
    }                                                                          \
    if (threw_) {                                                              \
      ++g_pass;                                                                \
    } else {                                                                   \
      ++g_fail;                                                                \
      std::fprintf(stderr, "  [FAIL] %s:%d  expected throw: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    }                                                                          \
  } while (0)

#define CHECK_NOTHROW(...)                                                     \
  do {                                                                         \
    try {                                                                      \
      __VA_ARGS__;                                                             \
      ++g_pass;                                                                \
    } catch (...) {                                                            \
      ++g_fail;                                                                \
      std::fprintf(stderr, "  [FAIL] %s:%d  unexpected throw: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    }                                                                          \
  } while (0)

#define SECTION(name) std::printf("\n=== %s ===\n", name)

// Engines with a small, even fanout so hand-built trees can satisfy the minimum
// occupancy rule (min values per node = (N-1)/2).
template <class Traits, std::size_t N = 4>
using engine = stdex::btree<Traits, N>;

using map_engine   = engine<btree_map_traits<int, int>>;
using set_engine   = engine<btree_set_traits<int>>;
using bpmap_engine = engine<bplus_tree_map_traits<int, int>>;
using bpset_engine = engine<bplus_tree_set_traits<int>>;

struct multi_set_traits : btree_set_traits<int>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};
using multi_set_engine = engine<multi_set_traits>;

using acc_map       = btree_detail::btree_access<map_engine>;
using acc_set       = btree_detail::btree_access<set_engine>;
using acc_bpmap     = btree_detail::btree_access<bpmap_engine>;
using acc_bpset     = btree_detail::btree_access<bpset_engine>;
using acc_multi_set = btree_detail::btree_access<multi_set_engine>;

using map_value = std::pair<int const, int>;

struct transparent_int_less
{
  using is_transparent = void;
  constexpr bool operator() (int lhs, int rhs) const noexcept { return lhs < rhs; }
  constexpr bool operator() (int lhs, long rhs) const noexcept { return lhs < rhs; }
  constexpr bool operator() (long lhs, int rhs) const noexcept { return lhs < rhs; }
};

template <class Container>
typename Container::value_type make_value(int key)
{
  if constexpr (Container::traits_type::is_map) return typename Container::value_type { key, key * 10 };
  else return key;
}

// Projects every element through `proj` and collects the result as ints.
template <class Range, class Proj>
std::vector<int> collect(Range const &r, Proj proj)
{
  std::vector<int> out;
  for (auto it = r.begin(); it != r.end(); ++it) out.push_back(static_cast<int>(proj(*it)));
  return out;
}

// Collects the key of every element through the map or set iterator.
template <class Tree>
std::vector<int> collect_keys(Tree const &t)
{
  std::vector<int> out;
  for (auto it = t.begin(); it != t.end(); ++it) {
    if constexpr (Tree::traits_type::is_map) out.push_back(static_cast<int>(it->first));
    else out.push_back(static_cast<int>(*it));
  }
  return out;
}

template <class Container, class It>
int key_at_iter(It const &it)
{
  if constexpr (Container::traits_type::is_map) return static_cast<int>(it->first);
  else return static_cast<int>(*it);
}

template <class Fn>
bool throws_out_of_range(Fn &&fn)
{
  try {
    fn();
  } catch (std::out_of_range const &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

template <class It>
concept has_pointer_member = requires { typename It::pointer; };

// `verify()` is white-box diagnostics on the engine, so a facade instance is
// mapped back to the engine type it inherits from. Every container exposes the
// four parameters needed to rebuild that type.
template <class Container>
using engine_of = btree<typename Container::traits_type, Container::fanout, typename Container::key_compare,
                        typename Container::allocator_type>;

template <class Container>
void verify_tree(Container const &c)
{
  btree_detail::btree_access<engine_of<Container>>::verify(c);
}

// -----------------------------------------------------------------------------
// Hand-built fixture helpers.
// -----------------------------------------------------------------------------

template <class Container>
void fill_node_values(Container &c, typename btree_detail::btree_access<engine_of<Container>>::node_base *node,
                      std::initializer_list<int> keys)
{
  using access = btree_detail::btree_access<engine_of<Container>>;
  std::size_t index = 0;
  for (int key : keys) {
    access::emplace_value(c, node, index, make_value<Container>(key));
    ++index;
  }
  access::set_count(node, index);
}

template <class Container>
void fill_node_keys(Container &c, typename btree_detail::btree_access<engine_of<Container>>::node_base *node,
                    std::initializer_list<int> keys)
{
  using access = btree_detail::btree_access<engine_of<Container>>;
  std::size_t index = 0;
  for (int key : keys) {
    access::emplace_key(c, node, index, key);
    ++index;
  }
  access::set_count(node, index);
}

template <class Container>
void set_children(Container &,
                  typename btree_detail::btree_access<engine_of<Container>>::node_base *parent,
                  std::initializer_list<typename btree_detail::btree_access<engine_of<Container>>::node_base *> children)
{
  using access = btree_detail::btree_access<engine_of<Container>>;
  auto *internal = static_cast<typename access::internal_node *>(parent);
  std::size_t index = 0;
  for (auto *child : children) access::set_child(internal, index++, child);
}

template <class Container>
std::vector<int> build_unique_fixture(Container &c)
{
  using access = btree_detail::btree_access<engine_of<Container>>;

  auto *root = access::make_internal_node(c, nullptr, 0);
  auto *l0   = access::make_leaf_node(c, root, 0);
  auto *l1   = access::make_leaf_node(c, root, 1);
  auto *l2   = access::make_leaf_node(c, root, 2);

  if constexpr (Container::flavor == btree_flavor::b_tree) {
    fill_node_values(c, l0, { 5, 10, 15 });
    fill_node_values(c, l1, { 25, 30, 35 });
    fill_node_values(c, l2, { 55, 60, 65 });
    fill_node_values(c, root, { 20, 50 });
    set_children(c, root, { l0, l1, l2 });
    access::set_tree(c, root, l0, l2, 11);
    return { 5, 10, 15, 20, 25, 30, 35, 50, 55, 60, 65 };
  } else {
    fill_node_values(c, l0, { 5, 10, 15 });
    fill_node_values(c, l1, { 20, 25, 30 });
    fill_node_values(c, l2, { 50, 55, 60 });
    fill_node_keys(c, root, { 20, 50 });
    set_children(c, root, { l0, l1, l2 });
    access::set_leaf_links(l0, nullptr, l1);
    access::set_leaf_links(l1, l0, l2);
    access::set_leaf_links(l2, l1, nullptr);
    access::set_tree(c, root, l0, l2, 9);
    return { 5, 10, 15, 20, 25, 30, 50, 55, 60 };
  }
}

template <class Container>
std::vector<int> build_multi_fixture(Container &c)
{
  using access = btree_detail::btree_access<engine_of<Container>>;

  auto *root = access::make_internal_node(c, nullptr, 0);
  auto *l0   = access::make_leaf_node(c, root, 0);
  auto *l1   = access::make_leaf_node(c, root, 1);
  auto *l2   = access::make_leaf_node(c, root, 2);
  auto *l3   = access::make_leaf_node(c, root, 3);

  if constexpr (Container::flavor == btree_flavor::b_tree) {
    fill_node_values(c, l0, { 10, 20 });
    fill_node_values(c, l1, { 20 });
    fill_node_values(c, l2, { 20, 25 });
    fill_node_values(c, l3, { 30, 35 });
    fill_node_values(c, root, { 20, 20, 30 });
    set_children(c, root, { l0, l1, l2, l3 });
    access::set_tree(c, root, l0, l3, 10);
    return { 10, 20, 20, 20, 20, 20, 25, 30, 30, 35 };
  } else {
    fill_node_values(c, l0, { 10, 20 });
    fill_node_values(c, l1, { 20, 20 });
    fill_node_values(c, l2, { 20, 25 });
    fill_node_values(c, l3, { 30, 30 });
    fill_node_keys(c, root, { 20, 20, 30 });
    set_children(c, root, { l0, l1, l2, l3 });
    access::set_leaf_links(l0, nullptr, l1);
    access::set_leaf_links(l1, l0, l2);
    access::set_leaf_links(l2, l1, l3);
    access::set_leaf_links(l3, l2, nullptr);
    access::set_tree(c, root, l0, l3, 8);
    return { 10, 20, 20, 20, 20, 25, 30, 30 };
  }
}

// -----------------------------------------------------------------------------
// Node-layer layout and lifetime.
// -----------------------------------------------------------------------------
void test_node_layout()
{
  SECTION("node layout");

  using bt_policy  = btree_detail::btree_node_policy<btree_flavor::b_tree, btree_map_traits<int, int>, 8>;
  using bpt_policy = btree_detail::btree_node_policy<btree_flavor::b_plus_tree, btree_map_traits<int, int>, 8>;

  static_assert(bt_policy::values_in_internal_nodes, "B-tree stores values in internal nodes");
  static_assert(!bpt_policy::values_in_internal_nodes, "B+ tree keeps values in leaves only");
  static_assert(!bt_policy::leaf_linked, "B-tree leaves are not chained");
  static_assert(bpt_policy::leaf_linked, "B+ tree leaves are chained");

  // A B-tree internal node is larger than a leaf by its child array.
  CHECK(sizeof(bt_policy::internal_node) > sizeof(bt_policy::leaf_node));

  // With a large mapped type the payoff of the B+ layout is provable: an internal
  // node stores only keys, so it is much smaller than a value-carrying B-tree
  // internal node, while the payload lives in the (larger) leaves.
  using big_traits = btree_map_traits<int, std::array<int, 16>>;
  using bt_big     = btree_detail::btree_node_policy<btree_flavor::b_tree, big_traits, 8>;
  using bpt_big    = btree_detail::btree_node_policy<btree_flavor::b_plus_tree, big_traits, 8>;
  static_assert(sizeof(bpt_big::internal_node) < sizeof(bt_big::internal_node),
                "B+ internal nodes must not carry mapped values");
  static_assert(sizeof(bpt_big::leaf_node) > sizeof(bpt_big::internal_node),
                "B+ payload lives in the larger leaves");

  // Pair slots are not trivially copyable because their assignment members are
  // restricted, yet raw relocation is valid when the underlying value is
  // trivially copyable and the slot's lifetime operations are trivial.
  using bt_map_tree = btree<btree_map_traits<int, int>, 4>;
  using flat_map_tree = btree<btree_map_traits<int, int, btree_map_value_type_kind::std_flat_map>, 4>;
  using bt_str_tree = btree<btree_set_traits<std::string>, 4>;
  static_assert(btree_detail::btree_access<bt_map_tree>::value_slot_byte_relocatable,
                "trivially copyable pair values should use byte relocation");
  static_assert(btree_detail::btree_access<flat_map_tree>::value_slot_byte_relocatable,
                "flat pair values should use byte relocation");
  static_assert(!btree_detail::btree_access<bt_str_tree>::value_slot_byte_relocatable,
                "non-trivially-copyable values must not be relocated by bytes");
  static_assert(!btree_detail::btree_access<bt_str_tree>::key_slot_byte_relocatable,
                "non-trivially-copyable keys must not be relocated by bytes");

  // Count type must hold the overflow value N (bottom-up reserves one extra slot).
  static_assert(std::is_same_v<btree_detail::btree_node_count_type<255>, std::uint8_t>);
  static_assert(std::is_same_v<btree_detail::btree_node_count_type<256>, std::uint16_t>);

  CHECK(true); // the static_asserts above are the real checks
}

void test_node_slot_lifetime()
{
  SECTION("node slot lifetime");

  using bt_policy = btree_detail::btree_node_policy<btree_flavor::b_tree, btree_set_traits<int>, 4>;
  static_assert(std::is_same_v<bt_policy::value_slot_type, untagged_union_storage<int>>,
                "node slots are untagged: the node count delimits the live prefix");
  static_assert(std::is_trivially_copyable_v<bt_policy::value_slot_type>);

  auto *leaf  = new bt_policy::leaf_node;
  leaf->leaf  = true;
  leaf->count = 2;

  // emplace_value / destroy_value are the whole lifecycle contract the engine
  // relies on; a slot must be dead before construction, so every relocation is
  // destroy-paired.
  std::allocator<int> alloc;
  (void) bt_policy::emplace_value(alloc, leaf, 0, 7);
  (void) bt_policy::emplace_value(alloc, leaf, 1, 9);
  CHECK(bt_policy::value_at(leaf, 0) == 7);
  CHECK(bt_policy::value_at(leaf, 1) == 9);
  CHECK(bt_policy::key_at(leaf, 1) == 9);
  CHECK(leaf->values[0].get() == 7);

  bt_policy::destroy_value(alloc, leaf, 0);
  bt_policy::destroy_value(alloc, leaf, 1);
  delete leaf;
}

// -----------------------------------------------------------------------------
// Empty containers: every facade (unique/multi, map/set, all four families).
// -----------------------------------------------------------------------------
template <class Container>
void check_empty_container()
{
  Container c;

  CHECK(c.empty());
  CHECK(c.size() == 0);
  CHECK(c.height() == 0);
  CHECK(c.begin() == c.end());
  CHECK(c.cbegin() == c.cend());
  CHECK(c.rbegin() == c.rend());
  CHECK(c.crbegin() == c.crend());
  CHECK(c.max_size() > 0);
  (void) c.get_allocator();
  CHECK_NOTHROW(verify_tree(c));

  c.clear();
  CHECK(c.empty());
  CHECK_NOTHROW(verify_tree(c));
  CHECK(c.height() == 0);
}

void test_empty_containers()
{
  SECTION("empty containers");

  check_empty_container<btree_map<int, int>>();
  check_empty_container<btree_multimap<int, int>>();
  check_empty_container<bplus_tree_map<int, int>>();
  check_empty_container<bplus_tree_multimap<int, int>>();
  check_empty_container<bstar_tree_map<int, int>>();
  check_empty_container<bstar_tree_multimap<int, int>>();
  check_empty_container<bstarplus_tree_map<int, int>>();
  check_empty_container<bstarplus_tree_multimap<int, int>>();

  check_empty_container<btree_set<int>>();
  check_empty_container<btree_multiset<int>>();
  check_empty_container<bplus_tree_set<int>>();
  check_empty_container<bplus_tree_multiset<int>>();
  check_empty_container<bstar_tree_set<int>>();
  check_empty_container<bstar_tree_multiset<int>>();
  check_empty_container<bstarplus_tree_set<int>>();
  check_empty_container<bstarplus_tree_multiset<int>>();
}

// -----------------------------------------------------------------------------
// B-tree verify: valid shapes pass, invalid shapes throw.
// -----------------------------------------------------------------------------
void test_btree_verify_valid_leaf()
{
  SECTION("b-tree verify: single leaf");

  map_engine t;
  auto *root = acc_map::make_leaf_node(t, nullptr, 0);
  acc_map::emplace_value(t, root, 0, map_value(1, 10));
  acc_map::emplace_value(t, root, 1, map_value(3, 30));
  acc_map::emplace_value(t, root, 2, map_value(5, 50));
  acc_map::set_count(root, 3);
  acc_map::set_tree(t, root, root, root, 3);

  CHECK(t.size() == 3);
  CHECK_NOTHROW(verify_tree(t));
  CHECK(t.height() == 1);

  int expected[] = { 1, 3, 5 };
  int i          = 0;
  for (auto it = t.begin(); it != t.end(); ++it) {
    CHECK(it->first == expected[i]);
    CHECK(it->second == expected[i] * 10);
    ++i;
  }
  CHECK(i == 3);
}

void test_btree_verify_two_level_and_iterate()
{
  SECTION("b-tree verify: two levels + iteration");

  map_engine t;
  auto *root = acc_map::make_internal_node(t, nullptr, 0);
  auto *l0   = acc_map::make_leaf_node(t, root, 0);
  auto *l1   = acc_map::make_leaf_node(t, root, 1);

  acc_map::emplace_value(t, l0, 0, map_value(0, 0));
  acc_map::emplace_value(t, l0, 1, map_value(1, 1));
  acc_map::set_count(l0, 2);
  acc_map::emplace_value(t, l1, 0, map_value(3, 3));
  acc_map::emplace_value(t, l1, 1, map_value(4, 4));
  acc_map::set_count(l1, 2);
  acc_map::emplace_value(t, root, 0, map_value(2, 2));
  acc_map::set_count(root, 1);
  acc_map::set_child(static_cast<acc_map::internal_node *>(root), 0, l0);
  acc_map::set_child(static_cast<acc_map::internal_node *>(root), 1, l1);
  acc_map::set_tree(t, root, l0, l1, 5);

  CHECK_NOTHROW(verify_tree(t));
  CHECK(t.height() == 2);

  int expected[] = { 0, 1, 2, 3, 4 };
  int i          = 0;
  for (auto it = t.begin(); it != t.end(); ++it) {
    CHECK(it->first == expected[i]);
    ++i;
  }
  CHECK(i == 5);

  int reversed[] = { 4, 3, 2, 1, 0 };
  i              = 0;
  for (auto it = t.end(); it != t.begin();) {
    --it;
    CHECK(it->first == reversed[i]);
    ++i;
  }
  CHECK(i == 5);
}

void test_btree_verify_rejects_invalid()
{
  SECTION("b-tree verify: rejection");

  {
    // Unsorted values must be rejected.
    map_engine t;
    auto      *root = acc_map::make_leaf_node(t, nullptr, 0);
    acc_map::emplace_value(t, root, 0, map_value(1, 0));
    acc_map::emplace_value(t, root, 1, map_value(3, 0));
    acc_map::emplace_value(t, root, 2, map_value(2, 0));
    acc_map::set_count(root, 3);
    acc_map::set_tree(t, root, root, root, 3);
    CHECK_THROWS(verify_tree(t));
  }
  {
    // Duplicate keys in a unique container must be rejected.
    map_engine t;
    auto      *root = acc_map::make_leaf_node(t, nullptr, 0);
    acc_map::emplace_value(t, root, 0, map_value(1, 0));
    acc_map::emplace_value(t, root, 1, map_value(2, 0));
    acc_map::emplace_value(t, root, 2, map_value(2, 0));
    acc_map::set_count(root, 3);
    acc_map::set_tree(t, root, root, root, 3);
    CHECK_THROWS(verify_tree(t));
  }
  {
    // Wrong cached size must be rejected.
    map_engine t;
    auto      *root = acc_map::make_leaf_node(t, nullptr, 0);
    acc_map::emplace_value(t, root, 0, map_value(1, 0));
    acc_map::set_count(root, 1);
    acc_map::set_tree(t, root, root, root, 99);
    CHECK_THROWS(verify_tree(t));
  }
  {
    // A non-null root with cached size zero is inconsistent.
    map_engine t;
    auto      *root = acc_map::make_leaf_node(t, nullptr, 0);
    acc_map::set_tree(t, root, root, root, 0);
    CHECK_THROWS(verify_tree(t));
  }
  {
    // A B+ leaf-chain cycle must be rejected instead of looping forever.
    bpset_engine t;
    auto        *root = acc_bpset::make_internal_node(t, nullptr, 0);
    auto        *l0   = acc_bpset::make_leaf_node(t, root, 0);
    auto        *l1   = acc_bpset::make_leaf_node(t, root, 1);
    acc_bpset::emplace_value(t, l0, 0, 1);
    acc_bpset::set_count(l0, 1);
    acc_bpset::emplace_value(t, l1, 0, 10);
    acc_bpset::set_count(l1, 1);
    acc_bpset::emplace_key(t, root, 0, 10);
    acc_bpset::set_count(root, 1);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(root), 0, l0);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(root), 1, l1);
    acc_bpset::set_leaf_links(l0, nullptr, l1);
    acc_bpset::set_leaf_links(l1, l0, l0); // cycle: l1 -> l0
    acc_bpset::set_tree(t, root, l0, l1, 2);
    CHECK_THROWS(verify_tree(t));
  }
  {
    // A malformed B+ internal node whose right child is an empty non-root leaf
    // must be rejected before verify reads that leaf's first slot.
    bpset_engine t;
    auto        *root = acc_bpset::make_internal_node(t, nullptr, 0);
    auto        *l0   = acc_bpset::make_leaf_node(t, root, 0);
    auto        *l1   = acc_bpset::make_leaf_node(t, root, 1);
    acc_bpset::emplace_value(t, l0, 0, 1);
    acc_bpset::set_count(l0, 1);
    // l1 intentionally stays count 0: non-root leaves must not be empty.
    acc_bpset::emplace_key(t, root, 0, 10);
    acc_bpset::set_count(root, 1);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(root), 0, l0);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(root), 1, l1);
    acc_bpset::set_leaf_links(l0, nullptr, l1);
    acc_bpset::set_leaf_links(l1, l0, nullptr);
    acc_bpset::set_tree(t, root, l0, l1, 1);
    CHECK_THROWS(verify_tree(t));
  }
  {
    // A stale parent back-pointer must be rejected.
    map_engine t;
    auto      *root = acc_map::make_internal_node(t, nullptr, 0);
    auto      *l0   = acc_map::make_leaf_node(t, root, 0);
    auto      *l1   = acc_map::make_leaf_node(t, root, 1);
    acc_map::emplace_value(t, l0, 0, map_value(0, 0));
    acc_map::set_count(l0, 1);
    acc_map::emplace_value(t, l1, 0, map_value(3, 3));
    acc_map::set_count(l1, 1);
    acc_map::emplace_value(t, root, 0, map_value(2, 2));
    acc_map::set_count(root, 1);
    acc_map::set_child(static_cast<acc_map::internal_node *>(root), 0, l0);
    acc_map::set_child(static_cast<acc_map::internal_node *>(root), 1, l1);
    acc_map::set_tree(t, root, l0, l1, 3);
    CHECK_NOTHROW(verify_tree(t));
    l1->parent = nullptr;
    CHECK_THROWS(verify_tree(t));
  }
  {
    // Multi leaves allow equivalent neighbours; the same relaxation applies to
    // ancestor bounds and cross-leaf links.
    multi_set_engine t;
    auto            *root = acc_multi_set::make_leaf_node(t, nullptr, 0);
    acc_multi_set::emplace_value(t, root, 0, 1);
    acc_multi_set::emplace_value(t, root, 1, 2);
    acc_multi_set::emplace_value(t, root, 2, 2);
    acc_multi_set::set_count(root, 3);
    acc_multi_set::set_tree(t, root, root, root, 3);
    CHECK_NOTHROW(verify_tree(t));
  }
  {
    // Descending keys remain invalid in a multi tree.
    multi_set_engine t;
    auto            *root = acc_multi_set::make_leaf_node(t, nullptr, 0);
    acc_multi_set::emplace_value(t, root, 0, 2);
    acc_multi_set::emplace_value(t, root, 1, 2);
    acc_multi_set::emplace_value(t, root, 2, 1);
    acc_multi_set::set_count(root, 3);
    acc_multi_set::set_tree(t, root, root, root, 3);
    CHECK_THROWS(verify_tree(t));
  }
}

// -----------------------------------------------------------------------------
// B+ tree verify: separator invariant and leaf chain.
// -----------------------------------------------------------------------------
void test_bplus_separator_and_chain()
{
  SECTION("b+ verify: separator == right-subtree first key + leaf chain");

  bpmap_engine t;
  auto        *root = acc_bpmap::make_internal_node(t, nullptr, 0);
  auto        *l0   = acc_bpmap::make_leaf_node(t, root, 0);
  auto        *l1   = acc_bpmap::make_leaf_node(t, root, 1);

  acc_bpmap::emplace_value(t, l0, 0, map_value(1, 1));
  acc_bpmap::emplace_value(t, l0, 1, map_value(2, 2));
  acc_bpmap::set_count(l0, 2);
  acc_bpmap::emplace_value(t, l1, 0, map_value(3, 3));
  acc_bpmap::emplace_value(t, l1, 1, map_value(4, 4));
  acc_bpmap::set_count(l1, 2);

  acc_bpmap::emplace_key(t, root, 0, 3); // min key of right subtree (l1)
  acc_bpmap::set_count(root, 1);
  acc_bpmap::set_child(static_cast<acc_bpmap::internal_node *>(root), 0, l0);
  acc_bpmap::set_child(static_cast<acc_bpmap::internal_node *>(root), 1, l1);
  acc_bpmap::set_leaf_links(l0, nullptr, l1);
  acc_bpmap::set_leaf_links(l1, l0, nullptr);
  acc_bpmap::set_tree(t, root, l0, l1, 4);

  CHECK_NOTHROW(verify_tree(t));

  int expected[] = { 1, 2, 3, 4 };
  int i          = 0;
  for (auto it = t.begin(); it != t.end(); ++it) {
    CHECK(it->first == expected[i]);
    ++i;
  }
  CHECK(i == 4);

  // Corrupting the separator so it no longer equals the right subtree's first key
  // must be caught. The separator slot is untagged, so it is destroyed first.
  acc_bpmap::destroy_key(t, root, 0);
  acc_bpmap::emplace_key(t, root, 0, 4);
  CHECK_THROWS(verify_tree(t));

  acc_bpmap::destroy_key(t, root, 0);
  acc_bpmap::emplace_key(t, root, 0, 3);
  CHECK_NOTHROW(verify_tree(t));

  // Breaking the leaf chain's back link must be caught as well.
  auto *leaf1      = static_cast<acc_bpmap::leaf_node *>(l1);
  leaf1->prev_leaf = nullptr;
  CHECK_THROWS(verify_tree(t));
}

// -----------------------------------------------------------------------------
// Constructor fanout sanity (compile-time).
// -----------------------------------------------------------------------------
template <btree_traits Traits, std::size_t N = 4>
consteval std::size_t largest_even_fanout_within_1024()
{
  if constexpr (N + 2 <= 254 &&
                btree_leaf_node_size<Traits, N + 2> <= 1024 &&
                btree_internal_node_size<Traits, N + 2> <= 1024) {
    return largest_even_fanout_within_1024<Traits, N + 2>();
  } else {
    return N;
  }
}

template <class Traits>
struct fixed_fanout
{
  static constexpr std::size_t value = 4;
};

template <class Traits>
struct leaf_fanout
{
  static constexpr std::size_t value = btree_leaf_fanout<Traits>;
};

void test_fanout_static()
{
  SECTION("fanout static asserts");
  static_assert(map_engine::fanout == 4, "fanout reflects N");
  static_assert(map_engine::max_values_per_node == 3, "max values = N-1");
  static_assert(map_engine::min_values_per_node == 1, "min values = (N-1)/2");
  static_assert(map_engine::min_children_per_node == 2, "min children = min values + 1");

  using map_traits = btree_map_traits<int, int>;
  constexpr std::size_t map_default = btree_default_fanout<map_traits>;
  static_assert(map_default >= 4 && map_default % 2 == 0);
  static_assert(btree_detail::btree_node_size<map_traits, map_default> <= 256,
                "default fanout keeps both node kinds within the budget");
  static_assert(btree_leaf_node_size<map_traits, map_default> <= 256);
  static_assert(btree_internal_node_size<map_traits, map_default> <= 256);

  using bp_traits = bplus_tree_map_traits<int, int>;
  constexpr std::size_t bp_default = btree_default_fanout<bp_traits>;
  static_assert(bp_default >= 4 && bp_default % 2 == 0);
  static_assert(btree_detail::btree_node_size<bp_traits, bp_default> <= 256,
                "B+ default fanout keeps both node kinds within the budget");
  static_assert(btree_leaf_node_size<bp_traits, bp_default> <= 256);
  static_assert(btree_internal_node_size<bp_traits, bp_default> <= 256);

  // Abseil-style strategy: leaves honor the 256-byte budget, internal nodes
  // are allowed to grow past it because the shared fanout is larger.
  constexpr std::size_t map_leaf = btree_leaf_fanout<map_traits>;
  static_assert(map_leaf >= map_default && map_leaf % 2 == 0);
  static_assert(btree_leaf_node_size<map_traits, map_leaf> <= 256);
  static_assert(btree_leaf_node_size<map_traits, map_leaf + 2> > 256,
                "leaf fanout is the largest even fanout fitting the leaf budget");
  static_assert(btree_internal_node_size<map_traits, map_leaf> > 256,
                "leaf-derived fanout intentionally lets internal nodes exceed 256 bytes");

  constexpr std::size_t bp_leaf = btree_leaf_fanout<bp_traits>;
  static_assert(bp_leaf >= bp_default && bp_leaf % 2 == 0);
  static_assert(btree_leaf_node_size<bp_traits, bp_leaf> <= 256);
  static_assert(btree_leaf_node_size<bp_traits, bp_leaf + 2> > 256);
  static_assert(btree_internal_node_size<bp_traits, bp_leaf> > 256);

  constexpr std::size_t set_leaf = btree_leaf_fanout<btree_set_traits<int>>;
  constexpr std::size_t bpset_leaf = btree_leaf_fanout<bplus_tree_set_traits<int>>;
  static_assert(btree_leaf_node_size<btree_set_traits<int>, set_leaf> <= 256);
  static_assert(btree_leaf_node_size<btree_set_traits<int>, set_leaf + 2> > 256);
  static_assert(btree_internal_node_size<btree_set_traits<int>, set_leaf> > 256);
  static_assert(btree_leaf_node_size<bplus_tree_set_traits<int>, bpset_leaf> <= 256);
  static_assert(btree_leaf_node_size<bplus_tree_set_traits<int>, bpset_leaf + 2> > 256);
  static_assert(btree_internal_node_size<bplus_tree_set_traits<int>, bpset_leaf> > 256);

  // Users can derive a custom even fanout from the public node-size queries.
  constexpr std::size_t custom_map_n = largest_even_fanout_within_1024<map_traits>();
  static_assert(custom_map_n >= map_leaf && custom_map_n % 2 == 0);
  static_assert(btree_leaf_node_size<map_traits, custom_map_n> <= 1024);
  static_assert(btree_internal_node_size<map_traits, custom_map_n> <= 1024);
  static_assert(btree_leaf_node_size<map_traits, custom_map_n + 2> > 1024 ||
                btree_internal_node_size<map_traits, custom_map_n + 2> > 1024);
  CHECK(true);
}

template <class Container>
void check_container_queries(Container &c, std::vector<int> const &keys);

template <class Container>
void run_leaf_fanout_case()
{
  Container c;
  std::mt19937 rng { 12345 };
  std::vector<int> keys(2000);
  std::iota(keys.begin(), keys.end(), 0);
  std::shuffle(keys.begin(), keys.end(), rng);

  for (int key : keys) {
    if constexpr (Container::traits_type::is_map) {
      CHECK(c.emplace(key, key * 10).second);
    } else {
      CHECK(c.emplace(key).second);
    }
  }
  CHECK(c.size() == keys.size());
  std::sort(keys.begin(), keys.end());
  CHECK_NOTHROW(verify_tree(c));
  check_container_queries(c, keys);
}

void test_leaf_fanout_runtime()
{
  SECTION("leaf-derived fanout strategy runtime");
  using map_traits = btree_map_traits<int, int>;
  constexpr std::size_t custom_n = largest_even_fanout_within_1024<map_traits>();
  static_assert(custom_n >= 4 && custom_n % 2 == 0);

  run_leaf_fanout_case<btree_map<int, int, btree_leaf_fanout<map_traits>>>();
  run_leaf_fanout_case<btree_set<int, btree_leaf_fanout<btree_set_traits<int>>>>();
  run_leaf_fanout_case<bplus_tree_map<int, int, btree_leaf_fanout<bplus_tree_map_traits<int, int>>>>();
  run_leaf_fanout_case<bplus_tree_set<int, btree_leaf_fanout<bplus_tree_set_traits<int>>>>();
  run_leaf_fanout_case<bstar_tree_map<int, int, btree_leaf_fanout<bstar_tree_map_traits<int, int>>>>();
  run_leaf_fanout_case<bstar_tree_set<int, btree_leaf_fanout<bstar_tree_set_traits<int>>>>();
  run_leaf_fanout_case<bstarplus_tree_map<int, int, btree_leaf_fanout<bstarplus_tree_map_traits<int, int>>>>();
  run_leaf_fanout_case<bstarplus_tree_set<int, btree_leaf_fanout<bstarplus_tree_set_traits<int>>>>();
  run_leaf_fanout_case<btree_map<int, int, custom_n>>();
}

// -----------------------------------------------------------------------------
// Iterator design and runtime behaviour.
// -----------------------------------------------------------------------------
void test_iterator_conformance()
{
  SECTION("iterator: concept conformance");

  using M  = btree_map<int, int>;
  using S  = btree_set<int>;
  using BM = bplus_tree_map<int, int>;
  using BS = bplus_tree_set<int>;

  static_assert(std::bidirectional_iterator<M::iterator>);
  static_assert(std::bidirectional_iterator<M::const_iterator>);
  static_assert(std::bidirectional_iterator<S::iterator>);
  static_assert(std::bidirectional_iterator<S::const_iterator>);
  static_assert(std::bidirectional_iterator<BM::iterator>);
  static_assert(std::bidirectional_iterator<BS::iterator>);

  static_assert(std::bidirectional_iterator<M::reverse_iterator>);
  static_assert(std::bidirectional_iterator<M::const_reverse_iterator>);

  // The iterator is exactly (node pointer, position) with no root snapshot.
  static_assert(sizeof(M::iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(M::const_iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(S::iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(S::const_iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(BM::iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(BM::const_iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(BS::iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));
  static_assert(sizeof(BS::const_iterator) == sizeof(void *) + sizeof(std::ptrdiff_t));

  // iterator -> const_iterator is always allowed; the reverse never is.
  static_assert(std::convertible_to<M::iterator, M::const_iterator>);
  static_assert(!std::convertible_to<M::const_iterator, M::iterator>);
  static_assert(std::convertible_to<S::iterator, S::const_iterator>);

  static_assert(std::ranges::bidirectional_range<M>);
  static_assert(std::ranges::bidirectional_range<BS>);

  // A set iterator exposes only const access (std::set parity); a map iterator is
  // mutable through `.second` while its key stays const.
  static_assert(std::is_same_v<std::iter_reference_t<S::iterator>, int const &>);
  static_assert(std::is_same_v<std::iter_reference_t<S::const_iterator>, int const &>);
  static_assert(std::is_same_v<std::iter_reference_t<M::iterator>, std::pair<int const, int> &>);
  static_assert(std::is_same_v<std::iter_reference_t<M::const_iterator>, std::pair<int const, int> const &>);

  // Real-reference iterators expose `pointer`; proxy-reference flat iterators
  // have no addressable element, so the member is absent (iterator_traits
  // still reports void).
  static_assert(std::is_same_v<M::iterator::pointer, std::pair<int const, int> *>);
  static_assert(std::is_same_v<M::const_iterator::pointer, std::pair<int const, int> const *>);
  static_assert(std::is_same_v<S::iterator::pointer, int const *>);
  static_assert(std::is_same_v<S::const_iterator::pointer, int const *>);

  using flat_traits = btree_map_traits<int, int, btree_map_value_type_kind::std_flat_map>;
  static_assert(std::is_same_v<flat_traits::value_type, std::pair<int, int>>);
  static_assert(std::is_same_v<flat_traits::reference, std::pair<int const &, int &>>);
  static_assert(std::is_same_v<flat_traits::const_reference, std::pair<int const &, int const &>>);
  using flat_map_engine = engine<flat_traits>;
  static_assert(!has_pointer_member<flat_map_engine::iterator>);
  static_assert(!has_pointer_member<flat_map_engine::const_iterator>);
  static_assert(std::is_same_v<std::iterator_traits<flat_map_engine::iterator>::pointer, void>);

  CHECK(true); // the static_asserts above are the real checks
}

void test_iterator_bidirectional_runtime()
{
  SECTION("iterator: bidirectional / reverse / edge cases");

  // Hand-built two-level B-tree: root value 2; leaves [0,1] and [3,4].
  map_engine t;
  auto      *root = acc_map::make_internal_node(t, nullptr, 0);
  auto      *l0   = acc_map::make_leaf_node(t, root, 0);
  auto      *l1   = acc_map::make_leaf_node(t, root, 1);
  acc_map::emplace_value(t, l0, 0, map_value(0, 0));
  acc_map::emplace_value(t, l0, 1, map_value(1, 1));
  acc_map::set_count(l0, 2);
  acc_map::emplace_value(t, l1, 0, map_value(3, 3));
  acc_map::emplace_value(t, l1, 1, map_value(4, 4));
  acc_map::set_count(l1, 2);
  acc_map::emplace_value(t, root, 0, map_value(2, 2)); // internal value is a real element
  acc_map::set_count(root, 1);
  acc_map::set_child(static_cast<acc_map::internal_node *>(root), 0, l0);
  acc_map::set_child(static_cast<acc_map::internal_node *>(root), 1, l1);
  acc_map::set_tree(t, root, l0, l1, 5);

  int fwd[] = { 0, 1, 2, 3, 4 };
  int i     = 0;
  for (auto it = t.begin(); it != t.end(); ++it) {
    CHECK(it->first == fwd[i]);
    ++i;
  }
  CHECK(i == 5);

  int rev[] = { 4, 3, 2, 1, 0 };
  i         = 0;
  for (auto it = t.rbegin(); it != t.rend(); ++it) {
    CHECK(it->first == rev[i]);
    ++i;
  }
  CHECK(i == 5);

  // --end() steps to the last element; ++last steps off the end.
  auto it = t.end();
  --it;
  CHECK(it->first == 4);
  --it;
  CHECK(it->first == 3);
  auto last = t.end();
  --last; // last element
  CHECK(last->first == 4);
  ++last;
  CHECK(last == t.end());

  // std::distance over both directions.
  CHECK(std::distance(t.begin(), t.end()) == 5);
  CHECK(std::distance(t.rbegin(), t.rend()) == 5);

  // mixed const/non-const comparison and iterator -> const_iterator conversion.
  auto                          nc = t.begin();
  map_engine::const_iterator ci   = nc;
  CHECK(ci == nc);
  CHECK(nc == ci);

  // post-increment / post-decrement return the old position.
  auto p = t.begin();
  auto q = p++;
  CHECK(q->first == 0);
  CHECK(p->first == 1);
  auto e = t.end();
  auto s = e--;
  CHECK(s == t.end());
  CHECK(e->first == 4);

  // default-constructed iterators compare equal.
  map_engine::iterator d0 {};
  map_engine::iterator d1 {};
  CHECK(d0 == d1);

  // set iterator::operator-> yields a pointer to the (const) key.
  set_engine ss;
  auto      *sroot = acc_set::make_leaf_node(ss, nullptr, 0);
  acc_set::emplace_value(ss, sroot, 0, 7);
  acc_set::emplace_value(ss, sroot, 1, 9);
  acc_set::set_count(sroot, 2);
  acc_set::set_tree(ss, sroot, sroot, sroot, 2);
  CHECK_NOTHROW(verify_tree(ss));
  auto sit = ss.begin();
  CHECK(*sit == 7);
  CHECK(*(sit.operator->()) == 7);

  // B+ tree reverse iteration walks the leaf chain backwards.
  bpmap_engine bt;
  auto        *broot = acc_bpmap::make_internal_node(bt, nullptr, 0);
  auto        *b0    = acc_bpmap::make_leaf_node(bt, broot, 0);
  auto        *b1    = acc_bpmap::make_leaf_node(bt, broot, 1);
  acc_bpmap::emplace_value(bt, b0, 0, map_value(1, 1));
  acc_bpmap::emplace_value(bt, b0, 1, map_value(2, 2));
  acc_bpmap::set_count(b0, 2);
  acc_bpmap::emplace_value(bt, b1, 0, map_value(3, 3));
  acc_bpmap::emplace_value(bt, b1, 1, map_value(4, 4));
  acc_bpmap::set_count(b1, 2);
  acc_bpmap::emplace_key(bt, broot, 0, 3);
  acc_bpmap::set_count(broot, 1);
  acc_bpmap::set_child(static_cast<acc_bpmap::internal_node *>(broot), 0, b0);
  acc_bpmap::set_child(static_cast<acc_bpmap::internal_node *>(broot), 1, b1);
  acc_bpmap::set_leaf_links(b0, nullptr, b1);
  acc_bpmap::set_leaf_links(b1, b0, nullptr);
  acc_bpmap::set_tree(bt, broot, b0, b1, 4);
  CHECK_NOTHROW(verify_tree(bt));

  int brev[] = { 4, 3, 2, 1 };
  i          = 0;
  for (auto rit = bt.rbegin(); rit != bt.rend(); ++rit) {
    CHECK(rit->first == brev[i]);
    ++i;
  }
  CHECK(i == 4);
  auto bit = bt.end();
  --bit;
  CHECK(bit->first == 4);
  --bit;
  CHECK(bit->first == 3);
  CHECK(std::distance(bt.begin(), bt.end()) == 4);
}

// -----------------------------------------------------------------------------
// height(): empty 0, and hand-built two/three-level trees.
// -----------------------------------------------------------------------------
void test_height()
{
  SECTION("height()");

  set_engine t;
  CHECK(t.height() == 0);

  // Two levels: root value 20, leaves [10,15] and [25,30].
  {
    set_engine bt;
    auto      *root = acc_set::make_internal_node(bt, nullptr, 0);
    auto      *l0   = acc_set::make_leaf_node(bt, root, 0);
    auto      *l1   = acc_set::make_leaf_node(bt, root, 1);
    acc_set::set_count(l0, 2);
    acc_set::emplace_value(bt, l0, 0, 10);
    acc_set::emplace_value(bt, l0, 1, 15);
    acc_set::set_count(l1, 2);
    acc_set::emplace_value(bt, l1, 0, 25);
    acc_set::emplace_value(bt, l1, 1, 30);
    acc_set::set_count(root, 1);
    acc_set::emplace_value(bt, root, 0, 20);
    acc_set::set_child(static_cast<acc_set::internal_node *>(root), 0, l0);
    acc_set::set_child(static_cast<acc_set::internal_node *>(root), 1, l1);
    acc_set::set_tree(bt, root, l0, l1, 5);
    CHECK(bt.height() == 2);
    CHECK_NOTHROW(verify_tree(bt));
  }

  // Three levels: root 50 -> {20 -> [10,15][30,40]} and {70 -> [60,65][80,90]}.
  // Every leaf must sit at the same depth, so both root children are internal.
  {
    set_engine bt;
    auto      *root  = acc_set::make_internal_node(bt, nullptr, 0);
    auto      *mid_a = acc_set::make_internal_node(bt, root, 0);
    auto      *mid_b = acc_set::make_internal_node(bt, root, 1);
    auto      *leaf0 = acc_set::make_leaf_node(bt, mid_a, 0);
    auto      *leaf1 = acc_set::make_leaf_node(bt, mid_a, 1);
    auto      *leaf2 = acc_set::make_leaf_node(bt, mid_b, 0);
    auto      *leaf3 = acc_set::make_leaf_node(bt, mid_b, 1);

    acc_set::set_count(leaf0, 2);
    acc_set::emplace_value(bt, leaf0, 0, 10);
    acc_set::emplace_value(bt, leaf0, 1, 15);
    acc_set::set_count(leaf1, 2);
    acc_set::emplace_value(bt, leaf1, 0, 30);
    acc_set::emplace_value(bt, leaf1, 1, 40);
    acc_set::set_count(mid_a, 1);
    acc_set::emplace_value(bt, mid_a, 0, 20);
    acc_set::set_child(static_cast<acc_set::internal_node *>(mid_a), 0, leaf0);
    acc_set::set_child(static_cast<acc_set::internal_node *>(mid_a), 1, leaf1);

    acc_set::set_count(leaf2, 2);
    acc_set::emplace_value(bt, leaf2, 0, 60);
    acc_set::emplace_value(bt, leaf2, 1, 65);
    acc_set::set_count(leaf3, 2);
    acc_set::emplace_value(bt, leaf3, 0, 80);
    acc_set::emplace_value(bt, leaf3, 1, 90);
    acc_set::set_count(mid_b, 1);
    acc_set::emplace_value(bt, mid_b, 0, 70);
    acc_set::set_child(static_cast<acc_set::internal_node *>(mid_b), 0, leaf2);
    acc_set::set_child(static_cast<acc_set::internal_node *>(mid_b), 1, leaf3);

    acc_set::set_count(root, 1);
    acc_set::emplace_value(bt, root, 0, 50);
    acc_set::set_child(static_cast<acc_set::internal_node *>(root), 0, mid_a);
    acc_set::set_child(static_cast<acc_set::internal_node *>(root), 1, mid_b);
    acc_set::set_tree(bt, root, leaf0, leaf3, 11);

    CHECK(bt.height() == 3);
    CHECK_NOTHROW(verify_tree(bt));
    CHECK(collect(bt, [](int v) { return v; })
          == (std::vector<int> { 10, 15, 20, 30, 40, 50, 60, 65, 70, 80, 90 }));
  }

  // B+ three levels: root sep 60 -> {30 -> [10,20][30,40]} and {70 -> [60,65][70,80]}.
  {
    bpset_engine bt;
    auto        *root  = acc_bpset::make_internal_node(bt, nullptr, 0);
    auto        *mid_a = acc_bpset::make_internal_node(bt, root, 0);
    auto        *mid_b = acc_bpset::make_internal_node(bt, root, 1);
    auto        *l0    = acc_bpset::make_leaf_node(bt, mid_a, 0);
    auto        *l1    = acc_bpset::make_leaf_node(bt, mid_a, 1);
    auto        *l2    = acc_bpset::make_leaf_node(bt, mid_b, 0);
    auto        *l3    = acc_bpset::make_leaf_node(bt, mid_b, 1);

    acc_bpset::set_count(l0, 2);
    acc_bpset::emplace_value(bt, l0, 0, 10);
    acc_bpset::emplace_value(bt, l0, 1, 20);
    acc_bpset::set_count(l1, 2);
    acc_bpset::emplace_value(bt, l1, 0, 30);
    acc_bpset::emplace_value(bt, l1, 1, 40);
    acc_bpset::set_count(l2, 2);
    acc_bpset::emplace_value(bt, l2, 0, 60);
    acc_bpset::emplace_value(bt, l2, 1, 65);
    acc_bpset::set_count(l3, 2);
    acc_bpset::emplace_value(bt, l3, 0, 70);
    acc_bpset::emplace_value(bt, l3, 1, 80);

    acc_bpset::emplace_key(bt, mid_a, 0, 30); // min of l1
    acc_bpset::set_count(mid_a, 1);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(mid_a), 0, l0);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(mid_a), 1, l1);

    acc_bpset::emplace_key(bt, mid_b, 0, 70); // min of l3
    acc_bpset::set_count(mid_b, 1);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(mid_b), 0, l2);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(mid_b), 1, l3);

    acc_bpset::emplace_key(bt, root, 0, 60); // min of the right internal subtree
    acc_bpset::set_count(root, 1);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(root), 0, mid_a);
    acc_bpset::set_child(static_cast<acc_bpset::internal_node *>(root), 1, mid_b);

    acc_bpset::set_leaf_links(l0, nullptr, l1);
    acc_bpset::set_leaf_links(l1, l0, l2);
    acc_bpset::set_leaf_links(l2, l1, l3);
    acc_bpset::set_leaf_links(l3, l2, nullptr);
    acc_bpset::set_tree(bt, root, l0, l3, 8);

    CHECK(bt.height() == 3);
    CHECK_NOTHROW(verify_tree(bt));
    CHECK(collect(bt, [](int v) { return v; }) == (std::vector<int> { 10, 20, 30, 40, 60, 65, 70, 80 }));
  }
}

// -----------------------------------------------------------------------------
// Lookup: generic oracle-driven assertions.
// -----------------------------------------------------------------------------

// Facade aliases with N = 4 so hand-built fixtures match the node shape, and a
// transparent comparator so both key_type and long heterogeneous probes compile.
using unique_btree_map          = btree_map<int, int, 4, transparent_int_less>;
using unique_bplus_tree_map     = bplus_tree_map<int, int, 4, transparent_int_less>;
using unique_bstar_tree_map     = bstar_tree_map<int, int, 4, transparent_int_less>;
using unique_bstarplus_tree_map = bstarplus_tree_map<int, int, 4, transparent_int_less>;
using multi_btree_map           = btree_multimap<int, int, 4, transparent_int_less>;
using multi_bplus_tree_map      = bplus_tree_multimap<int, int, 4, transparent_int_less>;
using multi_bstar_tree_map      = bstar_tree_multimap<int, int, 4, transparent_int_less>;
using multi_bstarplus_tree_map  = bstarplus_tree_multimap<int, int, 4, transparent_int_less>;

using unique_btree_set          = btree_set<int, 4, transparent_int_less>;
using unique_bplus_tree_set     = bplus_tree_set<int, 4, transparent_int_less>;
using unique_bstar_tree_set     = bstar_tree_set<int, 4, transparent_int_less>;
using unique_bstarplus_tree_set = bstarplus_tree_set<int, 4, transparent_int_less>;
using multi_btree_set           = btree_multiset<int, 4, transparent_int_less>;
using multi_bplus_tree_set      = bplus_tree_multiset<int, 4, transparent_int_less>;
using multi_bstar_tree_set      = bstar_tree_multiset<int, 4, transparent_int_less>;
using multi_bstarplus_tree_set  = bstarplus_tree_multiset<int, 4, transparent_int_less>;

std::vector<int> make_probes(std::vector<int> const &keys)
{
  std::vector<int> probes;
  probes.push_back(-1000);
  for (int key : keys) {
    probes.push_back(key - 1);
    probes.push_back(key);
    probes.push_back(key + 1);
  }
  probes.push_back(1000);
  return probes;
}

template <class Container, class K>
void check_lookup_probe(Container &c, std::vector<int> const &keys, K const &probe)
{
  Container const &cc = c;

  auto const lo        = std::lower_bound(keys.begin(), keys.end(), probe);
  auto const hi        = std::upper_bound(keys.begin(), keys.end(), probe);
  auto const lo_index  = static_cast<std::size_t>(lo - keys.begin());
  auto const hi_index  = static_cast<std::size_t>(hi - keys.begin());
  using size_type      = typename Container::size_type;
  size_type const expected_count = static_cast<size_type>(hi_index - lo_index);
  bool const present              = expected_count != 0;

  CHECK(c.count(probe) == expected_count);
  CHECK(cc.count(probe) == expected_count);
  CHECK(c.contains(probe) == present);
  CHECK(cc.contains(probe) == present);

  auto const fit  = c.find(probe);
  auto const cfit = cc.find(probe);
  if (present) {
    CHECK(fit != c.end());
    CHECK(cfit != cc.end());
    if (fit != c.end()) {
      CHECK(key_at_iter<Container>(fit) == probe);
      if constexpr (Container::traits_type::is_map) {
        CHECK(fit->second == key_at_iter<Container>(fit) * 10);
      }
    }
    if (cfit != cc.end()) {
      CHECK(key_at_iter<Container>(cfit) == probe);
      if constexpr (Container::traits_type::is_map) {
        CHECK(cfit->second == key_at_iter<Container>(cfit) * 10);
      }
    }
  } else {
    CHECK(fit == c.end());
    CHECK(cfit == cc.end());
  }

  auto const lb  = c.lower_bound(probe);
  auto const clb = cc.lower_bound(probe);
  if (lo == keys.end()) {
    CHECK(lb == c.end());
    CHECK(clb == cc.end());
  } else {
    CHECK(lb != c.end());
    CHECK(clb != cc.end());
    if (lb != c.end()) {
      CHECK(key_at_iter<Container>(lb) == *lo);
      if constexpr (Container::traits_type::is_map) {
        CHECK(lb->second == key_at_iter<Container>(lb) * 10);
      }
    }
    if (clb != cc.end()) {
      CHECK(key_at_iter<Container>(clb) == *lo);
      if constexpr (Container::traits_type::is_map) {
        CHECK(clb->second == key_at_iter<Container>(clb) * 10);
      }
    }
  }

  auto const ub  = c.upper_bound(probe);
  auto const cub = cc.upper_bound(probe);
  if (hi == keys.end()) {
    CHECK(ub == c.end());
    CHECK(cub == cc.end());
  } else {
    CHECK(ub != c.end());
    CHECK(cub != cc.end());
    if (ub != c.end()) {
      CHECK(key_at_iter<Container>(ub) == *hi);
      if constexpr (Container::traits_type::is_map) {
        CHECK(ub->second == key_at_iter<Container>(ub) * 10);
      }
    }
    if (cub != cc.end()) {
      CHECK(key_at_iter<Container>(cub) == *hi);
      if constexpr (Container::traits_type::is_map) {
        CHECK(cub->second == key_at_iter<Container>(cub) * 10);
      }
    }
  }

  auto const range  = c.equal_range(probe);
  auto const crange = cc.equal_range(probe);
  if (lo == keys.end()) {
    CHECK(range.first == c.end());
    CHECK(range.second == c.end());
    CHECK(crange.first == cc.end());
    CHECK(crange.second == cc.end());
  } else {
    CHECK(range.first != c.end());
    CHECK(crange.first != cc.end());
    if (range.first != c.end()) CHECK(key_at_iter<Container>(range.first) == *lo);
    if (crange.first != cc.end()) CHECK(key_at_iter<Container>(crange.first) == *lo);

    if (hi == keys.end()) {
      CHECK(range.second == c.end());
      CHECK(crange.second == cc.end());
    } else {
      CHECK(range.second != c.end());
      CHECK(crange.second != cc.end());
      if (range.second != c.end()) CHECK(key_at_iter<Container>(range.second) == *hi);
      if (crange.second != cc.end()) CHECK(key_at_iter<Container>(crange.second) == *hi);
    }

    size_type seen = 0;
    for (auto it = range.first; it != range.second; ++it) {
      CHECK(key_at_iter<Container>(it) == probe);
      if constexpr (Container::traits_type::is_map) {
        CHECK(it->second == key_at_iter<Container>(it) * 10);
      }
      ++seen;
    }
    CHECK(seen == expected_count);

    size_type cseen = 0;
    for (auto it = crange.first; it != crange.second; ++it) {
      CHECK(key_at_iter<Container>(it) == probe);
      if constexpr (Container::traits_type::is_map) {
        CHECK(it->second == key_at_iter<Container>(it) * 10);
      }
      ++cseen;
    }
    CHECK(cseen == expected_count);
  }
}

template <class Compare>
concept transparent_compare = requires { typename Compare::is_transparent; };

template <class Container>
void check_container_queries(Container &c, std::vector<int> const &keys)
{
  Container const &cc = c;
  CHECK(c.size() == keys.size());
  CHECK(collect_keys(c) == keys);
  CHECK(collect_keys(cc) == keys);

  for (int probe : make_probes(keys)) {
    check_lookup_probe(c, keys, probe);
    if constexpr (transparent_compare<typename Container::key_compare>) {
      check_lookup_probe(c, keys, static_cast<long>(probe));
    }
  }
}

template <class Container>
void check_empty_lookup(Container &c)
{
  Container const &cc = c;

  CHECK(c.find(1) == c.end());
  CHECK(cc.find(1) == cc.end());
  CHECK(c.count(1) == 0);
  CHECK(cc.count(1) == 0);
  CHECK(!c.contains(1));
  CHECK(!cc.contains(1));
  CHECK(c.lower_bound(1) == c.end());
  CHECK(cc.lower_bound(1) == cc.end());
  CHECK(c.upper_bound(1) == c.end());
  CHECK(cc.upper_bound(1) == cc.end());

  auto const range  = c.equal_range(1);
  auto const crange = cc.equal_range(1);
  CHECK(range.first == c.end() && range.second == c.end());
  CHECK(crange.first == cc.end() && crange.second == cc.end());

  if constexpr (transparent_compare<typename Container::key_compare>) {
    long const hetero = 1;
    CHECK(c.find(hetero) == c.end());
    CHECK(cc.find(hetero) == cc.end());
    CHECK(c.count(hetero) == 0);
    CHECK(cc.count(hetero) == 0);
    CHECK(!c.contains(hetero));
    CHECK(!cc.contains(hetero));
    CHECK(c.lower_bound(hetero) == c.end());
    CHECK(cc.lower_bound(hetero) == cc.end());
    CHECK(c.upper_bound(hetero) == c.end());
    CHECK(cc.upper_bound(hetero) == cc.end());
    auto const hrange  = c.equal_range(hetero);
    auto const chrange = cc.equal_range(hetero);
    CHECK(hrange.first == c.end() && hrange.second == c.end());
    CHECK(chrange.first == cc.end() && chrange.second == cc.end());
  }
}

template <class Map>
void check_empty_unique_map_lookup(Map &m)
{
  Map const &cm = m;

  CHECK(!m.lookup(1).has_value());
  CHECK(!cm.lookup(1).has_value());
  CHECK(throws_out_of_range([&] { (void) m.at(1); }));
  CHECK(throws_out_of_range([&] { (void) cm.at(1); }));

  if constexpr (transparent_compare<typename Map::key_compare>) {
    CHECK(!m.lookup(1L).has_value());
    CHECK(!cm.lookup(1L).has_value());
    CHECK(throws_out_of_range([&] { (void) m.at(1L); }));
    CHECK(throws_out_of_range([&] { (void) cm.at(1L); }));
  }
}

template <class Map>
void check_unique_map_extras(Map &m, std::vector<int> const &keys)
{
  using mapped_type = typename Map::mapped_type;
  using key_type    = typename Map::key_type;

  static_assert(std::is_same_v<decltype(std::declval<Map &>().at(std::declval<key_type const &>())),
                               mapped_type &>);
  static_assert(std::is_same_v<decltype(std::declval<Map const &>().at(std::declval<key_type const &>())),
                               mapped_type const &>);
  static_assert(std::is_same_v<decltype(std::declval<Map &>().lookup(std::declval<key_type const &>())),
                               stdex::optional<mapped_type &>>);
  static_assert(std::is_same_v<decltype(std::declval<Map const &>().lookup(std::declval<key_type const &>())),
                               stdex::optional<mapped_type const &>>);

  Map const &cm = m;

  for (int key : keys) {
    mapped_type &mut_ref = m.at(key);
    CHECK(mut_ref == key * 10);
    CHECK(&mut_ref == &m.find(key)->second);

    mapped_type const &const_ref = cm.at(key);
    CHECK(const_ref == key * 10);
    CHECK(&const_ref == &cm.find(key)->second);

    auto mut_opt = m.lookup(key);
    CHECK(mut_opt.has_value());
    if (mut_opt.has_value()) {
      CHECK(mut_opt.value() == key * 10);
      CHECK(&mut_opt.value() == &mut_ref);
    }

    auto const_opt = cm.lookup(key);
    CHECK(const_opt.has_value());
    if (const_opt.has_value()) {
      CHECK(const_opt.value() == key * 10);
      CHECK(&const_opt.value() == &const_ref);
    }

    if constexpr (transparent_compare<typename Map::key_compare>) {
      long const hkey = static_cast<long>(key);
      CHECK(m.at(hkey) == key * 10);
      CHECK(cm.at(hkey) == key * 10);

      auto hopt  = m.lookup(hkey);
      auto chopt = cm.lookup(hkey);
      CHECK(hopt.has_value() && hopt.value() == key * 10);
      CHECK(chopt.has_value() && chopt.value() == key * 10);
    }
  }

  if (!keys.empty()) {
    int const first_key = keys.front();
    int const original  = m.at(first_key);
    auto opt            = m.lookup(first_key);
    CHECK(opt.has_value());
    if (opt.has_value()) {
      opt.value() = original + 1;
      CHECK(m.at(first_key) == original + 1);
      opt.value() = original;
    }
  }

  int const missing = -4242;
  CHECK(!m.lookup(missing).has_value());
  CHECK(!cm.lookup(missing).has_value());
  CHECK(throws_out_of_range([&] { (void) m.at(missing); }));
  CHECK(throws_out_of_range([&] { (void) cm.at(missing); }));

  if constexpr (transparent_compare<typename Map::key_compare>) {
    long const hmissing = static_cast<long>(missing);
    CHECK(!m.lookup(hmissing).has_value());
    CHECK(!cm.lookup(hmissing).has_value());
    CHECK(throws_out_of_range([&] { (void) m.at(hmissing); }));
    CHECK(throws_out_of_range([&] { (void) cm.at(hmissing); }));
  }
}

// -----------------------------------------------------------------------------
// Lookup: empty facades.
// -----------------------------------------------------------------------------
void test_lookup_empty()
{
  SECTION("lookup: empty facades");

  {
    unique_btree_map m;
    check_empty_lookup(m);
    check_empty_unique_map_lookup(m);
  }
  {
    unique_bplus_tree_map m;
    check_empty_lookup(m);
    check_empty_unique_map_lookup(m);
  }
  {
    unique_bstar_tree_map m;
    check_empty_lookup(m);
    check_empty_unique_map_lookup(m);
  }
  {
    unique_bstarplus_tree_map m;
    check_empty_lookup(m);
    check_empty_unique_map_lookup(m);
  }

  {
    multi_btree_map m;
    check_empty_lookup(m);
  }
  {
    multi_bplus_tree_map m;
    check_empty_lookup(m);
  }
  {
    multi_bstar_tree_map m;
    check_empty_lookup(m);
  }
  {
    multi_bstarplus_tree_map m;
    check_empty_lookup(m);
  }

  {
    unique_btree_set s;
    check_empty_lookup(s);
  }
  {
    unique_bplus_tree_set s;
    check_empty_lookup(s);
  }
  {
    unique_bstar_tree_set s;
    check_empty_lookup(s);
  }
  {
    unique_bstarplus_tree_set s;
    check_empty_lookup(s);
  }

  {
    multi_btree_set s;
    check_empty_lookup(s);
  }
  {
    multi_bplus_tree_set s;
    check_empty_lookup(s);
  }
  {
    multi_bstar_tree_set s;
    check_empty_lookup(s);
  }
  {
    multi_bstarplus_tree_set s;
    check_empty_lookup(s);
  }
}

// -----------------------------------------------------------------------------
// Lookup: non-empty unique map/set facades.
// -----------------------------------------------------------------------------
void test_lookup_unique_maps()
{
  SECTION("lookup: unique map facades");

  {
    unique_btree_map m;
    auto keys = build_unique_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
    check_unique_map_extras(m, keys);
  }
  {
    unique_bplus_tree_map m;
    auto keys = build_unique_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
    check_unique_map_extras(m, keys);
  }
  {
    unique_bstar_tree_map m;
    auto keys = build_unique_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
    check_unique_map_extras(m, keys);
  }
  {
    unique_bstarplus_tree_map m;
    auto keys = build_unique_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
    check_unique_map_extras(m, keys);
  }
}

void test_lookup_unique_sets()
{
  SECTION("lookup: unique set facades");

  {
    unique_btree_set s;
    auto keys = build_unique_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
  {
    unique_bplus_tree_set s;
    auto keys = build_unique_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
  {
    unique_bstar_tree_set s;
    auto keys = build_unique_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
  {
    unique_bstarplus_tree_set s;
    auto keys = build_unique_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
}

// -----------------------------------------------------------------------------
// Lookup: non-empty multi map/set facades.
// -----------------------------------------------------------------------------
void test_lookup_multi_maps()
{
  SECTION("lookup: multi map facades");

  // verify() accepts equivalent keys in multi trees, so duplicate fixtures are
  // checked structurally as well as through lookup and ordering results.
  {
    multi_btree_map m;
    auto keys = build_multi_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
  }
  {
    multi_bplus_tree_map m;
    auto keys = build_multi_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
  }
  {
    multi_bstar_tree_map m;
    auto keys = build_multi_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
  }
  {
    multi_bstarplus_tree_map m;
    auto keys = build_multi_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
  }
}

void test_lookup_multi_sets()
{
  SECTION("lookup: multi set facades");

  {
    multi_btree_set s;
    auto keys = build_multi_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
  {
    multi_bplus_tree_set s;
    auto keys = build_multi_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
  {
    multi_bstar_tree_set s;
    auto keys = build_multi_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
  {
    multi_bstarplus_tree_set s;
    auto keys = build_multi_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
}

// -----------------------------------------------------------------------------
// Lookup: three-level unique trees (recursive descent + B+ leaf-chain hops).
// -----------------------------------------------------------------------------
void test_lookup_deep_trees()
{
  SECTION("lookup: three-level trees");

  {
    unique_btree_set s;
    using access        = btree_detail::btree_access<engine_of<unique_btree_set>>;

    auto *root  = access::make_internal_node(s, nullptr, 0);
    auto *mid_a = access::make_internal_node(s, root, 0);
    auto *mid_b = access::make_internal_node(s, root, 1);
    auto *leaf0 = access::make_leaf_node(s, mid_a, 0);
    auto *leaf1 = access::make_leaf_node(s, mid_a, 1);
    auto *leaf2 = access::make_leaf_node(s, mid_b, 0);
    auto *leaf3 = access::make_leaf_node(s, mid_b, 1);

    fill_node_values(s, leaf0, { 10, 15 });
    fill_node_values(s, leaf1, { 30, 40 });
    fill_node_values(s, leaf2, { 60, 65 });
    fill_node_values(s, leaf3, { 80, 90 });
    fill_node_values(s, mid_a, { 20 });
    fill_node_values(s, mid_b, { 70 });
    fill_node_values(s, root, { 50 });
    set_children(s, mid_a, { leaf0, leaf1 });
    set_children(s, mid_b, { leaf2, leaf3 });
    set_children(s, root, { mid_a, mid_b });
    access::set_tree(s, root, leaf0, leaf3, 11);

    CHECK(s.height() == 3);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, { 10, 15, 20, 30, 40, 50, 60, 65, 70, 80, 90 });
  }

  {
    unique_bplus_tree_set s;
    using access        = btree_detail::btree_access<engine_of<unique_bplus_tree_set>>;

    auto *root  = access::make_internal_node(s, nullptr, 0);
    auto *mid_a = access::make_internal_node(s, root, 0);
    auto *mid_b = access::make_internal_node(s, root, 1);
    auto *leaf0 = access::make_leaf_node(s, mid_a, 0);
    auto *leaf1 = access::make_leaf_node(s, mid_a, 1);
    auto *leaf2 = access::make_leaf_node(s, mid_b, 0);
    auto *leaf3 = access::make_leaf_node(s, mid_b, 1);

    fill_node_values(s, leaf0, { 10, 20 });
    fill_node_values(s, leaf1, { 30, 40 });
    fill_node_values(s, leaf2, { 60, 65 });
    fill_node_values(s, leaf3, { 70, 80 });
    fill_node_keys(s, mid_a, { 30 });
    fill_node_keys(s, mid_b, { 70 });
    fill_node_keys(s, root, { 60 });
    set_children(s, mid_a, { leaf0, leaf1 });
    set_children(s, mid_b, { leaf2, leaf3 });
    set_children(s, root, { mid_a, mid_b });
    access::set_leaf_links(leaf0, nullptr, leaf1);
    access::set_leaf_links(leaf1, leaf0, leaf2);
    access::set_leaf_links(leaf2, leaf1, leaf3);
    access::set_leaf_links(leaf3, leaf2, nullptr);
    access::set_tree(s, root, leaf0, leaf3, 8);

    CHECK(s.height() == 3);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, { 10, 20, 30, 40, 60, 65, 70, 80 });
  }
}

// -----------------------------------------------------------------------------
// Lookup: default std::less<int> comparator path.
// -----------------------------------------------------------------------------
void test_lookup_default_comparator()
{
  SECTION("lookup: default comparator");

  {
    btree_map<int, int, 4> m;
    auto keys = build_unique_fixture(m);
    CHECK_NOTHROW(verify_tree(m));
    check_container_queries(m, keys);
    check_unique_map_extras(m, keys);
  }
  {
    bplus_tree_set<int, 4> s;
    auto keys = build_unique_fixture(s);
    CHECK_NOTHROW(verify_tree(s));
    check_container_queries(s, keys);
  }
}

// -----------------------------------------------------------------------------
// Insertion tests.
// -----------------------------------------------------------------------------

template <class BaseTraits, btree_flavor Flavor, btree_insert_overflow_action Overflow,
          btree_rebalance_direction Direction, btree_key_multiplicity Multi = btree_key_multiplicity::unique>
struct insert_test_traits : BaseTraits
{
  static constexpr auto flavor                 = Flavor;
  static constexpr auto insert_overflow_action = Overflow;
  static constexpr auto rebalance_direction    = Direction;
  static constexpr auto key_multiplicity       = Multi;
};

template <class Value>
int insert_key_of(Value const &value)
{
  if constexpr (requires { value.first; }) return static_cast<int>(value.first);
  else if constexpr (requires { value.value; }) return static_cast<int>(value.value);
  else return static_cast<int>(value);
}

template <class Tree>
std::vector<int> collect_insert_keys(Tree const &tree)
{
  std::vector<int> out;
  for (auto const &value : tree) out.push_back(insert_key_of(value));
  return out;
}

template <class Traits, std::size_t N, bool Verify>
void run_insert_matrix_case(char const *name, int pattern, int count)
{
  using Tree = engine<Traits, N>;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;

  Tree t;
  std::multiset<int> ref;
  std::set<int> unique_ref;
  std::mt19937 rng(static_cast<unsigned>(pattern * 977 + count * 31 + static_cast<int>(N)));
  std::uniform_int_distribution<int> small_dist(0, 7);
  std::uniform_int_distribution<int> medium_dist(0, 90);
  std::uniform_int_distribution<int> sparse_dist(0, count * 4);

  for (int step = 0; step < count; ++step) {
    int key = 0;
    switch (pattern) {
    case 0: key = medium_dist(rng); break;
    case 1: key = step; break;
    case 2: key = count - 1 - step; break;
    case 3: key = sparse_dist(rng); break;
    case 4: key = (step % 2 == 0) ? step / 2 : count - 1 - step / 2; break;
    default: key = (step * 37 + 11) % 211; break;
    }

    bool inserted = true;
    if constexpr (Traits::is_map) {
      auto result = t.emplace(key, key * 10 + (step % 7));
      if constexpr (unique) {
        inserted = unique_ref.insert(key).second;
        CHECK(result.second == inserted);
      } else {
        (void) result;
      }
    } else {
      auto result = t.emplace(key);
      if constexpr (unique) {
        inserted = unique_ref.insert(key).second;
        CHECK(result.second == inserted);
      } else {
        (void) result;
      }
    }
    if (inserted) ref.insert(key);
    CHECK(t.size() == ref.size());
    if constexpr (Verify) btree_detail::btree_access<Tree>::verify(t);
    std::vector<int> const got      = collect_insert_keys(t);
    std::vector<int> const expected(ref.begin(), ref.end());
    CHECK(got == expected);
    (void) name;
  }
  if constexpr (Verify) btree_detail::btree_access<Tree>::verify(t);
}

template <class Traits, std::size_t N>
void run_unique_insert_matrix(char const *name)
{
  int const patterns[] = { 0, 1, 2, 4 };
  for (int pattern : patterns) run_insert_matrix_case<Traits, N, true>(name, pattern, 120);
}

template <class Traits, std::size_t N>
void run_multi_insert_matrix(char const *name)
{
  int const patterns[] = { 0, 1, 2, 3, 4, 5 };
  for (int pattern : patterns) run_insert_matrix_case<Traits, N, true>(name, pattern, 120);
}

void test_insert_fast_path_and_ranges()
{
  SECTION("insert: fast path, hints, ranges, initializer_list");

  {
    btree_map<int, int, 4> m;
    CHECK(m.empty());
    auto r1 = m.insert(map_value(2, 20));
    CHECK(r1.second && r1.first->first == 2 && r1.first->second == 20);
    auto r2 = m.emplace(1, 10);
    CHECK(r2.second);
    auto r3 = m.insert(map_value(3, 30));
    CHECK(r3.second);
    auto dup = m.insert(map_value(2, 999));
    CHECK(!dup.second && dup.first->second == 20);
    CHECK(m.size() == 3);
    CHECK_NOTHROW(verify_tree(m));

    auto h0 = m.emplace_hint(m.cbegin(), 0, 0);
    CHECK(h0->first == 0 && h0->second == 0);
    auto h4 = m.insert(m.cend(), map_value(4, 40));
    CHECK(h4->first == 4 && h4->second == 40);
    auto h5 = m.emplace_hint(h4, 5, 50);
    CHECK(h5->first == 5 && h5->second == 50);

    std::vector<map_value> range;
    range.emplace_back(6, 60);
    range.emplace_back(0, 999);
    range.emplace_back(7, 70);
    m.insert(range.begin(), range.end());
    m.insert({ map_value(8, 80), map_value(2, 222), map_value(-1, -10) });
    CHECK(collect_keys(m) == std::vector<int> { -1, 0, 1, 2, 3, 4, 5, 6, 7, 8 });
    CHECK(m.find(0)->second == 0 && m.find(2)->second == 20 && m.find(8)->second == 80);
    CHECK_NOTHROW(verify_tree(m));
  }

  {
    btree_set<int, 4> s;
    CHECK(s.empty());
    CHECK(s.insert(2).second);
    CHECK(!s.insert(2).second);
    CHECK(s.emplace(1).second);
    CHECK(s.insert(s.cend(), 3) != s.end());
    s.insert({ 5, 4, 2, 6 });
    std::vector<int> extra { 9, 8, 7, 5 };
    s.insert(extra.begin(), extra.end());
    CHECK(collect_keys(s) == std::vector<int> { 1, 2, 3, 4, 5, 6, 7, 8, 9 });
    CHECK_NOTHROW(verify_tree(s));
  }

  {
    btree_multiset<int, 4> ms;
    ms.insert(3);
    ms.insert(1);
    ms.emplace(2);
    ms.emplace_hint(ms.cbegin(), 1);
    ms.insert({ 4, 1, 3 });
    CHECK(collect_keys(ms) == std::vector<int> { 1, 1, 1, 2, 3, 3, 4 });
    CHECK_NOTHROW(verify_tree(ms));
  }

  {
    btree_multimap<int, int, 4> mm;
    mm.emplace(2, 20);
    mm.emplace(2, 21);
    mm.insert(map_value(2, 22));
    mm.emplace_hint(mm.cend(), 1, 10);
    mm.emplace(2, 23);
    std::vector<std::pair<int, int>> got;
    for (auto const &v : mm) got.emplace_back(v.first, v.second);
    std::vector<std::pair<int, int>> const expected { { 1, 10 }, { 2, 20 }, { 2, 21 }, { 2, 22 }, { 2, 23 } };
    CHECK(got == expected);
    CHECK_NOTHROW(verify_tree(mm));
  }
}

template <class Traits, std::size_t N>
void run_multi_map_order_case(char const *name)
{
  using Tree = engine<Traits, N>;
  Tree t;
  std::mt19937 rng(4242 + static_cast<unsigned>(N));
  std::uniform_int_distribution<int> key_dist(0, 9);
  std::vector<std::pair<int, int>> expected;
  int serial = 0;
  for (int step = 0; step < 180; ++step) {
    int const key  = key_dist(rng);
    int const seq  = serial++;
    auto r = t.emplace(key, seq * 100 + key);
    (void) r;
    auto const pos = std::upper_bound(expected.begin(), expected.end(), key,
                                      [](int k, std::pair<int, int> const &p) { return k < p.first; });
    expected.insert(pos, { key, seq * 100 + key });
  }
  std::vector<std::pair<int, int>> got;
  for (auto const &v : t) got.emplace_back(v.first, v.second);
  CHECK(got == expected);
  btree_detail::btree_access<Tree>::verify(t);
  (void) name;
}

template <class Traits, std::size_t N>
void run_multi_hint_order_case(char const *name)
{
  using Tree = engine<Traits, N>;
  Tree t;
  std::vector<std::pair<int, int>> expected;
  auto model_insert = [&expected](int key, int value) {
    auto const pos = std::upper_bound(expected.begin(), expected.end(), key,
                                      [](int k, std::pair<int, int> const &entry) { return k < entry.first; });
    expected.insert(pos, { key, value });
  };
  auto collect_pairs = [&t]() {
    std::vector<std::pair<int, int>> out;
    for (auto const &entry : t) out.emplace_back(entry.first, entry.second);
    return out;
  };

  std::mt19937 rng(8080 + static_cast<unsigned>(N));
  std::uniform_int_distribution<int> key_dist(0, 11);
  int serial = 0;
  for (int step = 0; step < 180; ++step) {
    int const key   = key_dist(rng);
    int const value = serial * 100 + key;
    ++serial;
    typename Tree::const_iterator hint = t.cend();
    switch (step % 5) {
    case 1:
      hint = t.cbegin();
      break;
    case 3: {
      auto it   = t.cbegin();
      int advance = (step * 7) % 19;
      while (advance-- > 0 && it != t.cend()) ++it;
      hint = it;
      break;
    }
    default:
      break;
    }
    auto it = t.emplace_hint(hint, key, value);
    model_insert(key, value);
    CHECK(it != t.end() && it->first == key && it->second == value);
  }
  CHECK(collect_pairs() == expected);
  btree_detail::btree_access<Tree>::verify(t);

  // Monotone range input exercises the rightmost append path while duplicates
  // span several leaves and internal nodes.
  std::vector<std::pair<int, int>> range;
  for (int i = 0; i < 180; ++i) {
    int const key   = 12 + i / 9;
    int const value = serial * 100 + key;
    ++serial;
    range.emplace_back(key, value);
    model_insert(key, value);
  }
  t.insert(range.begin(), range.end());
  CHECK(collect_pairs() == expected);

  std::initializer_list<typename Tree::value_type> init {
    { 4, 9001 }, { 12, 9002 }, { 4, 9003 }, { 0, 9004 }, { 31, 9005 }, { 12, 9006 }
  };
  for (auto const &entry : init) model_insert(entry.first, entry.second);
  t.insert(init);
  CHECK(collect_pairs() == expected);
  btree_detail::btree_access<Tree>::verify(t);
  (void) name;
}

void test_insert_multi_order()
{
  SECTION("insert: multi append semantics and equivalent-key order");

  run_multi_map_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bt med bu");
  run_multi_map_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bp med bu");
  run_multi_map_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bt bstar bu");
  run_multi_map_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bp bstar bu");

  run_multi_hint_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_tree,
                                               btree_insert_overflow_action::median_split,
                                               btree_rebalance_direction::bottom_up,
                                               btree_key_multiplicity::multi>, 4>("bt med bu hint");
  run_multi_hint_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                               btree_insert_overflow_action::median_split,
                                               btree_rebalance_direction::bottom_up,
                                               btree_key_multiplicity::multi>, 4>("bp med bu hint");
  run_multi_hint_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_tree,
                                               btree_insert_overflow_action::redistribute_then_split,
                                               btree_rebalance_direction::bottom_up,
                                               btree_key_multiplicity::multi>, 4>("bt bstar bu hint");
  run_multi_hint_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                               btree_insert_overflow_action::redistribute_then_split,
                                               btree_rebalance_direction::bottom_up,
                                               btree_key_multiplicity::multi>, 4>("bp bstar bu hint");
  run_multi_hint_order_case<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                               btree_insert_overflow_action::redistribute_then_split,
                                               btree_rebalance_direction::bottom_up,
                                               btree_key_multiplicity::multi>, 6>("bp bstar bu hint n6");
}

template <class Traits, template <class> class Fanout>
void run_insert_matrix_entry(char const *name)
{
  constexpr std::size_t N = Fanout<Traits>::value;
  static_assert(N >= 4 && N % 2 == 0);
  if constexpr (Traits::key_multiplicity == btree_key_multiplicity::multi) {
    run_multi_insert_matrix<Traits, N>(name);
  } else {
    run_unique_insert_matrix<Traits, N>(name);
  }
}

template <template <class> class Fanout>
void run_insert_policy_matrix()
{
  using set_traits = btree_set_traits<int>;
  using map_traits = btree_map_traits<int, int>;
  constexpr auto multi  = btree_key_multiplicity::multi;
  constexpr auto bt     = btree_flavor::b_tree;
  constexpr auto bp     = btree_flavor::b_plus_tree;
  constexpr auto med    = btree_insert_overflow_action::median_split;
  constexpr auto bstar  = btree_insert_overflow_action::redistribute_then_split;
  constexpr auto bu     = btree_rebalance_direction::bottom_up;
  constexpr auto td     = btree_rebalance_direction::top_down;

  run_insert_matrix_entry<insert_test_traits<set_traits, bt, med, bu>, Fanout>("bt med bu set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, med, bu>, Fanout>("bp med bu set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bt, bstar, bu>, Fanout>("bt bstar bu set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, bstar, bu>, Fanout>("bp bstar bu set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bt, med, td>, Fanout>("bt med td set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, med, td>, Fanout>("bp med td set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bt, bstar, td>, Fanout>("bt bstar td set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, bstar, td>, Fanout>("bp bstar td set");

  run_insert_matrix_entry<insert_test_traits<map_traits, bt, med, bu>, Fanout>("bt med bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, med, bu>, Fanout>("bp med bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, bstar, bu>, Fanout>("bt bstar bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, bstar, bu>, Fanout>("bp bstar bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, med, td>, Fanout>("bt med td map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, med, td>, Fanout>("bp med td map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, bstar, td>, Fanout>("bt bstar td map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, bstar, td>, Fanout>("bp bstar td map");

  run_insert_matrix_entry<insert_test_traits<set_traits, bt, med, bu, multi>, Fanout>("bt med bu multi set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, med, bu, multi>, Fanout>("bp med bu multi set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bt, bstar, bu, multi>, Fanout>("bt bstar bu multi set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, bstar, bu, multi>, Fanout>("bp bstar bu multi set");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, med, bu, multi>, Fanout>("bt med bu multi map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, med, bu, multi>, Fanout>("bp med bu multi map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, bstar, bu, multi>, Fanout>("bt bstar bu multi map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, bstar, bu, multi>, Fanout>("bp bstar bu multi map");
}

void test_insert_matrix()
{
  SECTION("insert: flavor x overflow x direction x multiplicity matrix");
  run_insert_policy_matrix<fixed_fanout>();
  run_insert_policy_matrix<leaf_fanout>();

  run_unique_insert_matrix<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 6>("bp bstar td set n6");
  run_unique_insert_matrix<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 6>("bp bstar td map n6");
}

template <class Traits, std::size_t N>
void run_insert_hint_case(char const *name)
{
  using Tree = engine<Traits, N>;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;
  Tree t;
  std::set<int> unique_ref;
  std::multiset<int> multi_ref;
  std::mt19937 rng(1234 + static_cast<unsigned>(N));
  std::uniform_int_distribution<int> dist(0, 70);

  auto make_hint = [&]() -> typename Tree::const_iterator {
    if (t.empty() || rng() % 5 == 0) return t.cend();
    if (rng() % 4 == 0) return t.cbegin();
    auto it = t.begin();
    std::size_t const advance = static_cast<std::size_t>(rng()) % (t.size() + 1);
    for (std::size_t i = 0; i < advance && it != t.end(); ++i) ++it;
    return it;
  };

  auto check_order = [&]() {
    std::vector<int> got = collect_insert_keys(t);
    std::vector<int> expected;
    if constexpr (unique) expected.assign(unique_ref.begin(), unique_ref.end());
    else expected.assign(multi_ref.begin(), multi_ref.end());
    if (got != expected) {
      CHECK(got == expected);
      return false;
    }
    return true;
  };

  for (int step = 0; step < 160; ++step) {
    int const key = dist(rng);
    bool const existed = unique && unique_ref.count(key) != 0;
    auto hint = make_hint();
    int const kind = step % 3;
    if (kind == 0) {
      auto it = t.emplace_hint(hint, key);
      CHECK(it != t.end() && *it == key);
    } else if (kind == 1) {
      auto it = t.insert(hint, key);
      CHECK(it != t.end() && *it == key);
    } else if constexpr (unique) {
      auto result = t.emplace(key);
      CHECK(result.second == !existed);
      CHECK(result.first != t.end() && *result.first == key);
    } else {
      auto it = t.emplace(key);
      CHECK(it != t.end() && *it == key);
    }
    if constexpr (unique) {
      if (!existed) unique_ref.insert(key);
    } else {
      multi_ref.insert(key);
    }
    btree_detail::btree_access<Tree>::verify(t);
    CHECK(t.size() == (unique ? unique_ref.size() : multi_ref.size()));
    if (step % 11 == 0 && !check_order()) return;
  }
  CHECK(check_order());
  btree_detail::btree_access<Tree>::verify(t);

  std::vector<int> range;
  for (int i = 0; i < 40; ++i) range.push_back(static_cast<int>(rng() % 50));
  for (int v : range) {
    if constexpr (unique) unique_ref.insert(v);
    else multi_ref.insert(v);
  }
  t.insert(range.begin(), range.end());
  CHECK(check_order());
  btree_detail::btree_access<Tree>::verify(t);

  t.insert({ 7, 3, 9, 1, 5, 3, 8, 2 });
  for (int v : { 7, 3, 9, 1, 5, 3, 8, 2 }) {
    if constexpr (unique) unique_ref.insert(v);
    else multi_ref.insert(v);
  }
  CHECK(check_order());
  btree_detail::btree_access<Tree>::verify(t);
  (void) name;
}

void test_insert_hints()
{
  SECTION("insert: hint validation and range fallbacks");

  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::bottom_up>, 4>("bt med bu");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::bottom_up>, 4>("bp med bu");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::bottom_up>, 4>("bt bstar bu");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::bottom_up>, 4>("bp bstar bu");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::top_down>, 4>("bt med td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::top_down>, 4>("bp med td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::top_down>, 4>("bt bstar td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::top_down>, 4>("bp bstar td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::top_down>, 6>("bp bstar td n6");

  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::bottom_up,
                                           btree_key_multiplicity::multi>, 4>("bt med bu multi");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::bottom_up,
                                           btree_key_multiplicity::multi>, 4>("bp med bu multi");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::bottom_up,
                                           btree_key_multiplicity::multi>, 4>("bt bstar bu multi");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::bottom_up,
                                           btree_key_multiplicity::multi>, 4>("bp bstar bu multi");
}

template <class Map>
void run_alias_map_case(char const *name)
{
  Map m;
  CHECK(m.emplace(10, std::string("aaaaaaaa")).second);
  CHECK(m.emplace(30, std::string("cccccccc")).second);
  CHECK(m.emplace(40, std::string("dddddddd")).second);
  auto it = m.find(30);
  CHECK(it != m.end());
  auto const alias_copy = it->second;
  auto r = m.emplace(20, it->second);
  CHECK(r.second);
  CHECK(m.find(20)->second == alias_copy);
  CHECK(m.find(30)->second == alias_copy);
  verify_tree(m);

  auto it2 = m.find(30);
  auto r2 = m.emplace(std::piecewise_construct, std::forward_as_tuple(25),
                      std::forward_as_tuple(it2->second));
  CHECK(r2.second);
  CHECK(m.find(25)->second == alias_copy);
  verify_tree(m);
  (void) name;
}

struct counted_mapped
{
  static inline int ctor_calls = 0;
  int value;
  explicit counted_mapped(int v)
      : value { v }
  {
    ++ctor_calls;
  }
  counted_mapped(counted_mapped const &) noexcept            = default;
  counted_mapped(counted_mapped &&) noexcept                 = default;
  counted_mapped &operator= (counted_mapped const &) noexcept = default;
  counted_mapped &operator= (counted_mapped &&) noexcept      = default;
};

struct move_only_key
{
  int value;
  explicit move_only_key(int v) noexcept
      : value { v }
  {
  }
  move_only_key(move_only_key const &)             = delete;
  move_only_key &operator= (move_only_key const &) = delete;
  move_only_key(move_only_key &&other) noexcept
      : value { other.value }
  {
  }
  move_only_key &operator= (move_only_key &&other) noexcept
  {
    value = other.value;
    return *this;
  }
  friend bool operator< (move_only_key const &a, move_only_key const &b) noexcept { return a.value < b.value; }
};

template <class Traits, std::size_t N>
void run_move_key_case(char const *name)
{
  using Tree = engine<Traits, N>;
  Tree t;
  int const keys[] = { 10, 3, 7, 1, 9, 2, 8, 4, 6, 5, 20, 15, 25, 0, 30 };
  for (int key : keys) {
    auto r = t.emplace(move_only_key(key), key * 10);
    CHECK(r.second);
  }
  auto it = t.emplace_hint(t.cbegin(), move_only_key(17), 170);
  CHECK(it != t.end() && it->first.value == 17);
  std::vector<int> got;
  for (auto const &value : t) got.push_back(value.first.value);
  std::vector<int> expected(std::begin(keys), std::end(keys));
  expected.push_back(17);
  std::sort(expected.begin(), expected.end());
  CHECK(got == expected);
  btree_detail::btree_access<Tree>::verify(t);
  (void) name;
}

void test_insert_alias_and_value_models()
{
  SECTION("insert: argument aliasing, construction counts, move-only flat keys");

  CHECK(true);
  run_alias_map_case<btree_map<int, std::string, 4>>("btree_map");
  run_alias_map_case<bplus_tree_map<int, std::string, 4>>("bplus_tree_map");
  run_alias_map_case<bstar_tree_map<int, std::string, 4>>("bstar_tree_map");
  run_alias_map_case<bstarplus_tree_map<int, std::string, 4>>("bstarplus_tree_map");

  {
    using traits = insert_test_traits<btree_map_traits<int, counted_mapped>, btree_flavor::b_tree,
                                      btree_insert_overflow_action::median_split,
                                      btree_rebalance_direction::bottom_up>;
    engine<traits, 4> t;
    auto r = t.emplace(1, 5);
    CHECK(r.second);
    int const before = counted_mapped::ctor_calls;
    auto dup = t.emplace(1, 99);
    CHECK(!dup.second);
    CHECK(counted_mapped::ctor_calls == before);
    CHECK(t.find(1)->second.value == 5);
    btree_detail::btree_access<decltype(t)>::verify(t);
  }

  using flat_traits = insert_test_traits<
      btree_map_traits<move_only_key, int, btree_map_value_type_kind::std_flat_map>,
      btree_flavor::b_tree, btree_insert_overflow_action::median_split,
      btree_rebalance_direction::bottom_up>;
  run_move_key_case<flat_traits, 4>("flat med bu");
  using flat_bstar_traits = insert_test_traits<
      btree_map_traits<move_only_key, int, btree_map_value_type_kind::std_flat_map>,
      btree_flavor::b_tree, btree_insert_overflow_action::redistribute_then_split,
      btree_rebalance_direction::bottom_up>;
  run_move_key_case<flat_bstar_traits, 4>("flat bstar bu");
}

struct throw_mapped
{
  static inline int countdown = -1;
  int value;
  throw_mapped(int v)
      : value { v }
  {
    if (countdown == 0) {
      countdown = -1;
      throw std::runtime_error("throw_mapped");
    }
    if (countdown > 0) --countdown;
  }
  throw_mapped(throw_mapped const &) noexcept            = default;
  throw_mapped(throw_mapped &&) noexcept                 = default;
  throw_mapped &operator= (throw_mapped const &) noexcept = default;
  throw_mapped &operator= (throw_mapped &&) noexcept      = default;
};

struct alloc_control
{
  static inline int countdown = -1;
  static inline int fail_at   = -1;
  static inline int calls     = 0;

  static void set(int value) noexcept { countdown = value; }
  static void script(int call) noexcept
  {
    fail_at = call;
    calls   = 0;
  }
  static void clear_script() noexcept
  {
    fail_at = -1;
    calls   = 0;
  }
};

template <class T>
struct throwing_allocator
{
  using value_type = T;
  throwing_allocator() noexcept = default;
  template <class U>
  throwing_allocator(throwing_allocator<U> const &) noexcept
  {
  }
  T *allocate(std::size_t n)
  {
    if (alloc_control::fail_at >= 0) {
      if (alloc_control::calls == alloc_control::fail_at) {
        alloc_control::fail_at = -1;
        throw std::bad_alloc();
      }
      ++alloc_control::calls;
    } else {
      if (alloc_control::countdown == 0) {
        alloc_control::countdown = -1;
        throw std::bad_alloc();
      }
      if (alloc_control::countdown > 0) --alloc_control::countdown;
    }
    return static_cast<T *>(::operator new(n * sizeof(T)));
  }
  void deallocate(T *p, std::size_t) noexcept { ::operator delete(p); }
  template <class U>
  [[maybe_unused]] bool operator== (throwing_allocator<U> const &) const noexcept
  {
    return true;
  }
};

// Tracks allocator custom-construct calls so failures can be injected at every
// construction point of an insertion, distinguishing element constructs from
// node-block constructs.
struct construct_control
{
  static inline int fail_at        = -1;
  static inline int calls          = 0;
  static inline int value_attempts = 0;
  static inline int constructed    = 0;
  static inline int destroyed      = 0;
  static inline int live_allocs    = 0;

  static void reset_all() noexcept
  {
    fail_at        = -1;
    calls          = 0;
    value_attempts = 0;
    constructed    = 0;
    destroyed      = 0;
    live_allocs    = 0;
  }
  static void script(int index) noexcept
  {
    fail_at        = index;
    calls          = 0;
    value_attempts = 0;
  }
  static void clear() noexcept { fail_at = -1; }
};

template <class T, bool TrackValue = true>
struct throwing_construct_allocator
{
  using value_type = T;

  // Rebound allocators construct node blocks, not elements; carrying the flag
  // out of the rebind keeps element attempts attributable to the user value.
  template <class U>
  struct rebind
  {
    using other = std::conditional_t<std::is_same_v<U, T>,
                                     throwing_construct_allocator<T, TrackValue>,
                                     throwing_construct_allocator<U, false>>;
  };

  throwing_construct_allocator() noexcept = default;
  template <class U, bool Track>
  throwing_construct_allocator(throwing_construct_allocator<U, Track> const &) noexcept
  {
  }

  T *allocate(std::size_t n)
  {
    ++construct_control::live_allocs;
    return static_cast<T *>(::operator new(n * sizeof(T)));
  }
  void deallocate(T *p, std::size_t) noexcept
  {
    --construct_control::live_allocs;
    ::operator delete(p);
  }
  template <class U, class... Args>
  void construct(U *p, Args &&...args)
  {
    if constexpr (TrackValue) ++construct_control::value_attempts;
    int const call = construct_control::calls++;
    if (construct_control::fail_at == call) {
      construct_control::fail_at = -1;
      throw std::runtime_error("construct");
    }
    std::construct_at(p, std::forward<Args>(args)...);
    ++construct_control::constructed;
  }
  template <class U>
  void destroy(U *p) noexcept
  {
    std::destroy_at(p);
    ++construct_control::destroyed;
  }
  template <class U, bool Track>
  bool operator== (throwing_construct_allocator<U, Track> const &) const noexcept
  {
    return true;
  }
};

struct allocator_aware_mapped
{
  static inline int alloc_ctor_calls  = 0;
  static inline int other_ctor_calls  = 0;

  using allocator_type = std::allocator<char>;
  int value;

  template <class Alloc>
  allocator_aware_mapped(std::allocator_arg_t, Alloc const &, int v)
      : value { v }
  {
    ++alloc_ctor_calls;
  }
  template <class Alloc>
  allocator_aware_mapped(std::allocator_arg_t, Alloc const &, allocator_aware_mapped const &other)
      : value { other.value }
  {
    ++other_ctor_calls;
  }
  template <class Alloc>
  allocator_aware_mapped(std::allocator_arg_t, Alloc const &, allocator_aware_mapped &&other)
      : value { other.value }
  {
    ++other_ctor_calls;
  }
  allocator_aware_mapped(int v)
      : value { v }
  {
    ++other_ctor_calls;
  }
  allocator_aware_mapped(allocator_aware_mapped const &) noexcept            = default;
  allocator_aware_mapped(allocator_aware_mapped &&) noexcept                 = default;
  allocator_aware_mapped &operator= (allocator_aware_mapped const &) noexcept = default;
  allocator_aware_mapped &operator= (allocator_aware_mapped &&) noexcept      = default;
};

struct throw_key
{
  static inline int copy_budget = -1;
  int value;
  explicit throw_key(int v) noexcept
      : value { v }
  {
  }
  throw_key(throw_key const &other)
      : value { other.value }
  {
    if (copy_budget == 0) {
      copy_budget = -1;
      throw std::runtime_error("throw_key copy");
    }
    if (copy_budget > 0) --copy_budget;
  }
  throw_key(throw_key &&other) noexcept
      : value { other.value }
  {
  }
  throw_key &operator= (throw_key const &) noexcept = default;
  throw_key &operator= (throw_key &&) noexcept      = default;
  friend bool operator< (throw_key const &a, throw_key const &b) noexcept { return a.value < b.value; }
};

template <class Tree>
void run_mapped_throw_case(int seed_count)
{
  Tree t;
  for (int k = 0; k < seed_count; ++k) (void) t.emplace(k * 2, k);
  std::vector<int> const before_keys = collect_insert_keys(t);
  std::size_t const before_size     = t.size();

  throw_mapped::countdown = 0;
  bool threw = false;
  try {
    (void) t.emplace(seed_count * 2 - 1, 77);
  } catch (std::runtime_error const &) {
    threw = true;
  }
  throw_mapped::countdown = -1;
  CHECK(threw);
  CHECK(t.size() == before_size);
  CHECK(collect_insert_keys(t) == before_keys);
  btree_detail::btree_access<Tree>::verify(t);

  (void) t.emplace(seed_count * 2 - 1, 77);
  CHECK(t.size() == before_size + 1);
  btree_detail::btree_access<Tree>::verify(t);
}

template <class Traits, std::size_t N>
void run_alloc_throw_case(char const *name)
{
  using Alloc = throwing_allocator<typename Traits::value_type>;
  using Tree  = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;
  alloc_control::set(-1);

  Tree t(Alloc {});
  alloc_control::set(0);
  bool threw = false;
  try {
    (void) t.emplace(1);
  } catch (std::bad_alloc const &) {
    threw = true;
  }
  alloc_control::set(-1);
  CHECK(threw);
  CHECK(t.empty());
  (void) t.emplace(1);
  CHECK(t.size() == 1);
  Access::verify(t);

  (void) t.emplace(2);
  (void) t.emplace(3);
  CHECK(t.size() == 3);
  std::vector<int> const before_keys = collect_insert_keys(t);
  alloc_control::set(1);
  threw = false;
  try {
    (void) t.emplace(0);
  } catch (std::bad_alloc const &) {
    threw = true;
  }
  alloc_control::set(-1);
  CHECK(threw);
  CHECK(t.size() == 3);
  CHECK(collect_insert_keys(t) == before_keys);
  Access::verify(t);
  (void) t.emplace(0);
  CHECK(t.size() == 4);
  Access::verify(t);
  (void) name;
}

template <class Traits, std::size_t N>
void run_alloc_script_case(int seed_count)
{
  using Alloc  = throwing_allocator<typename Traits::value_type>;
  using Tree   = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;

  alloc_control::set(-1);
  alloc_control::clear_script();
  Tree t(Alloc {});
  for (int key = 0; key < seed_count; ++key) {
    auto result = t.emplace(key);
    CHECK(result.second);
  }
  std::vector<int> const before = collect_insert_keys(t);

  for (int fail_at = 0; fail_at < 32; ++fail_at) {
    alloc_control::script(fail_at);
    bool threw = false;
    try {
      auto result = t.emplace(seed_count);
      CHECK(result.second);
    } catch (std::bad_alloc const &) {
      threw = true;
    }
    alloc_control::clear_script();
    if (threw) {
      CHECK(t.size() == before.size());
      CHECK(collect_insert_keys(t) == before);
      Access::verify(t);
      continue;
    }
    std::vector<int> expected = before;
    expected.push_back(seed_count);
    CHECK(t.size() == expected.size());
    CHECK(collect_insert_keys(t) == expected);
    Access::verify(t);
    return;
  }
  CHECK(false);
}

template <class Traits, std::size_t N>
constexpr bool insert_test_is_top_down()
{
  return Traits::rebalance_direction == btree_rebalance_direction::top_down;
}

template <class Traits, std::size_t N>
void run_key_copy_throw_case(char const *name)
{
  using Tree = engine<Traits, N>;
  bool const top_down = insert_test_is_top_down<Traits, N>();
  std::mt19937 rng(991 + static_cast<unsigned>(N));
  std::uniform_int_distribution<int> dist(0, 500);
  Tree t;
  std::set<int> ref;
  int throws_seen = 0;
  for (int step = 0; step < 180; ++step) {
    int const key = dist(rng);
    if (ref.count(key) != 0) continue;
    throw_key::copy_budget = top_down ? 1 : 0;
    bool threw = false;
    try {
      throw_key k(key);
      (void) t.emplace(std::move(k));
    } catch (std::runtime_error const &) {
      threw = true;
    }
    if (threw) {
      ++throws_seen;
      CHECK(t.size() == ref.size());
      btree_detail::btree_access<Tree>::verify(t);
      throw_key::copy_budget = -1;
      throw_key retry(key);
      (void) t.emplace(std::move(retry));
    }
    ref.insert(key);
    CHECK(t.size() == ref.size());
    if (step % 5 == 0) btree_detail::btree_access<Tree>::verify(t);
    if (step % 17 == 0) {
      std::vector<int> const got = collect_insert_keys(t);
      std::vector<int> const expected(ref.begin(), ref.end());
      CHECK(got == expected);
    }
  }
  throw_key::copy_budget = -1;
  btree_detail::btree_access<Tree>::verify(t);
  CHECK(throws_seen > 0);
  std::vector<int> const got = collect_insert_keys(t);
  std::vector<int> const expected(ref.begin(), ref.end());
  CHECK(got == expected);
  (void) name;
}

template <class Traits, std::size_t N>
void run_construct_throw_case(char const *name)
{
  using Alloc  = throwing_construct_allocator<typename Traits::value_type>;
  using Tree   = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;

  construct_control::reset_all();
  {
    Tree t;
    std::vector<int> expected;
    int const total = unique ? 64 : 72;
    for (int step = 0; step < total; ++step) {
      int const key = unique ? (step * 37 + 11) % 257 : (step * 13 + 5) % 17;
      std::vector<int> const before = collect_insert_keys(t);
      CHECK(before == expected);
      bool inserted = false;
      for (int fail_at = 0; fail_at < 128; ++fail_at) {
        construct_control::script(fail_at);
        int const live_before        = construct_control::live_allocs;
        int const alive_before       = construct_control::constructed - construct_control::destroyed;
        std::size_t const size_before = t.size();
        bool threw = false;
        try {
          if constexpr (Traits::is_map) {
            (void) t.emplace(key, key * 10);
          } else {
            (void) t.emplace(key);
          }
        } catch (std::runtime_error const &) {
          threw = true;
        }
        construct_control::clear();
        if (threw) {
          CHECK(t.size() == size_before);
          CHECK(collect_insert_keys(t) == before);
          CHECK(construct_control::live_allocs == live_before);
          CHECK(construct_control::constructed - construct_control::destroyed == alive_before);
          CHECK(construct_control::value_attempts <= 1);
          Access::verify(t);
          continue;
        }
        CHECK(construct_control::value_attempts == 1);
        Access::verify(t);
        auto const pos = std::upper_bound(expected.begin(), expected.end(), key);
        expected.insert(pos, key);
        inserted = true;
        break;
      }
      CHECK(inserted);
      if (!inserted) break;
    }
    CHECK(collect_insert_keys(t) == expected);
    Access::verify(t);
    (void) name;
  }
  CHECK(construct_control::live_allocs == 0);
  CHECK(construct_control::constructed == construct_control::destroyed);
}

template <class Traits, std::size_t N>
void run_scoped_allocator_case(char const *name)
{
  using Value  = typename Traits::value_type;
  using Alloc  = std::scoped_allocator_adaptor<std::allocator<Value>, std::allocator<char>>;
  using Tree   = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;

  allocator_aware_mapped::alloc_ctor_calls = 0;
  allocator_aware_mapped::other_ctor_calls = 0;
  Tree t;
  for (int key = 0; key < 80; ++key) {
    auto result = t.emplace(key, key * 10);
    CHECK(result.second);
  }
  for (int key = 0; key < 80; key += 7) {
    auto it = t.find(key);
    CHECK(it != t.end() && it->second.value == key * 10);
  }
  CHECK(allocator_aware_mapped::alloc_ctor_calls == 80);
  CHECK(allocator_aware_mapped::other_ctor_calls == 0);
  Access::verify(t);
  (void) name;
}

void test_insert_exception_safety()
{
  SECTION("insert: exception safety (mapped ctor, allocator, B+ key copies)");

  using map_traits = btree_map_traits<int, throw_mapped>;
  using int_map_traits = btree_map_traits<int, int>;
  using set_traits = btree_set_traits<int>;

  for (int seed_count : { 0, 3, 10 }) {
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_tree,
                                                      btree_insert_overflow_action::median_split,
                                                      btree_rebalance_direction::bottom_up>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_plus_tree,
                                                      btree_insert_overflow_action::median_split,
                                                      btree_rebalance_direction::bottom_up>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_tree,
                                                      btree_insert_overflow_action::redistribute_then_split,
                                                      btree_rebalance_direction::bottom_up>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_plus_tree,
                                                      btree_insert_overflow_action::redistribute_then_split,
                                                      btree_rebalance_direction::bottom_up>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_tree,
                                                      btree_insert_overflow_action::median_split,
                                                      btree_rebalance_direction::top_down>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_plus_tree,
                                                      btree_insert_overflow_action::median_split,
                                                      btree_rebalance_direction::top_down>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_tree,
                                                      btree_insert_overflow_action::redistribute_then_split,
                                                      btree_rebalance_direction::top_down>, 4>>(seed_count);
    run_mapped_throw_case<engine<insert_test_traits<map_traits, btree_flavor::b_plus_tree,
                                                      btree_insert_overflow_action::redistribute_then_split,
                                                      btree_rebalance_direction::top_down>, 4>>(seed_count);
  }

  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                          btree_insert_overflow_action::median_split,
                                          btree_rebalance_direction::bottom_up>, 4>("bt med bu");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                          btree_insert_overflow_action::median_split,
                                          btree_rebalance_direction::bottom_up>, 4>("bp med bu");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                          btree_insert_overflow_action::redistribute_then_split,
                                          btree_rebalance_direction::bottom_up>, 4>("bt bstar bu");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                          btree_insert_overflow_action::redistribute_then_split,
                                          btree_rebalance_direction::bottom_up>, 4>("bp bstar bu");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                          btree_insert_overflow_action::median_split,
                                          btree_rebalance_direction::top_down>, 4>("bt med td");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                          btree_insert_overflow_action::median_split,
                                          btree_rebalance_direction::top_down>, 4>("bp med td");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                          btree_insert_overflow_action::redistribute_then_split,
                                          btree_rebalance_direction::top_down>, 4>("bt bstar td");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                          btree_insert_overflow_action::redistribute_then_split,
                                          btree_rebalance_direction::top_down>, 4>("bp bstar td");

  int const alloc_seeds[] = { 0, 1, 2, 3, 4, 5, 7, 10, 13, 16, 21, 26, 31 };
  for (int seed_count : alloc_seeds) {
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>(seed_count);
    run_alloc_script_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>(seed_count);
  }

  using key_traits = btree_set_traits<throw_key>;
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bp med bu");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bp bstar bu");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4>("bp med td");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bp bstar td");

  // Allocator `construct` runs only at public insertion boundaries; structural
  // commit and slot relocation must stay raw and nothrow.
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bt med bu construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bp med bu construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bt bstar bu construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bp bstar bu construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4>("bt med td construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4>("bp med td construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bt bstar td construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bp bstar td construct");

  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bt med bu multi construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bp med bu multi construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bt bstar bu multi construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bp bstar bu multi construct");

  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bt med bu map construct");
  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4>("bp med bu map construct");
  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bt bstar td map construct");
  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bp bstar td map construct");
  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bt med bu multi map construct");
  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up,
                                              btree_key_multiplicity::multi>, 4>("bp bstar bu multi map construct");

  using aware_map_traits = btree_map_traits<int, allocator_aware_mapped>;
  run_scoped_allocator_case<insert_test_traits<aware_map_traits, btree_flavor::b_tree,
                                               btree_insert_overflow_action::median_split,
                                               btree_rebalance_direction::bottom_up>, 4>("bt med bu scoped");
  run_scoped_allocator_case<insert_test_traits<aware_map_traits, btree_flavor::b_plus_tree,
                                               btree_insert_overflow_action::median_split,
                                               btree_rebalance_direction::bottom_up>, 4>("bp med bu scoped");
  run_scoped_allocator_case<insert_test_traits<aware_map_traits, btree_flavor::b_tree,
                                               btree_insert_overflow_action::redistribute_then_split,
                                               btree_rebalance_direction::top_down>, 4>("bt bstar td scoped");
  run_scoped_allocator_case<insert_test_traits<aware_map_traits, btree_flavor::b_plus_tree,
                                               btree_insert_overflow_action::redistribute_then_split,
                                               btree_rebalance_direction::top_down>, 4>("bp bstar td scoped");
}

} // namespace

int main()
{
#if defined(_MSC_VER) && defined(_DEBUG)
  stdex::test::disable_interactive_dialogs();
#endif
  std::setvbuf(stdout, nullptr, _IONBF, 0);

  test_node_layout();
  test_node_slot_lifetime();
  test_empty_containers();
  test_btree_verify_valid_leaf();
  test_btree_verify_two_level_and_iterate();
  test_btree_verify_rejects_invalid();
  test_bplus_separator_and_chain();
  test_fanout_static();
  test_leaf_fanout_runtime();
  test_iterator_conformance();
  test_iterator_bidirectional_runtime();
  test_height();

  test_lookup_empty();
  test_lookup_unique_maps();
  test_lookup_unique_sets();
  test_lookup_multi_maps();
  test_lookup_multi_sets();
  test_lookup_deep_trees();
  test_lookup_default_comparator();

  test_insert_fast_path_and_ranges();
  test_insert_multi_order();
  test_insert_matrix();
  test_insert_hints();
  test_insert_alias_and_value_models();
  test_insert_exception_safety();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
