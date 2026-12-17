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
// Acceptance tests for the ordered B-tree family. This file currently covers
// the node layer, empty containers, the verify() invariant checker, iterator
// conformance, height(), and the full lookup surface (find/count/contains,
// ordered bounds, equal_range, heterogeneous lookup, map at/lookup).
//
// Insertion and erasure are deliberately not exercised here yet: their engine
// implementations are still being ported. Once they land, the corresponding
// sections from tests/test_btree_zh.cpp can be moved over directly.

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <ranges>
#include <stdexcept>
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

using acc_map   = btree_detail::btree_access<map_engine>;
using acc_set   = btree_detail::btree_access<set_engine>;
using acc_bpmap = btree_detail::btree_access<bpmap_engine>;
using acc_bpset = btree_detail::btree_access<bpset_engine>;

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

  using bp_traits = bplus_tree_map_traits<int, int>;
  constexpr std::size_t bp_default = btree_default_fanout<bp_traits>;
  static_assert(bp_default >= 4 && bp_default % 2 == 0);
  static_assert(btree_detail::btree_node_size<bp_traits, bp_default> <= 256,
                "B+ default fanout keeps both node kinds within the budget");
  CHECK(true);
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

  // verify() still enforces strict ordering, so duplicate fixtures are checked
  // through lookup/ordering results until the multi-verification relaxation lands.
  {
    multi_btree_map m;
    auto keys = build_multi_fixture(m);
    check_container_queries(m, keys);
  }
  {
    multi_bplus_tree_map m;
    auto keys = build_multi_fixture(m);
    check_container_queries(m, keys);
  }
  {
    multi_bstar_tree_map m;
    auto keys = build_multi_fixture(m);
    check_container_queries(m, keys);
  }
  {
    multi_bstarplus_tree_map m;
    auto keys = build_multi_fixture(m);
    check_container_queries(m, keys);
  }
}

void test_lookup_multi_sets()
{
  SECTION("lookup: multi set facades");

  {
    multi_btree_set s;
    auto keys = build_multi_fixture(s);
    check_container_queries(s, keys);
  }
  {
    multi_bplus_tree_set s;
    auto keys = build_multi_fixture(s);
    check_container_queries(s, keys);
  }
  {
    multi_bstar_tree_set s;
    auto keys = build_multi_fixture(s);
    check_container_queries(s, keys);
  }
  {
    multi_bstarplus_tree_set s;
    auto keys = build_multi_fixture(s);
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

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
