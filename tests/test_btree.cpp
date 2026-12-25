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
// bounds, equal_range, heterogeneous lookup, map at/lookup), the insertion
// engine (fast path, hints, ranges, median/B* overflow handling in both
// directions, exception safety, and B+ separator maintenance), and the erasure
// engine (successor handling, range/key erase, the flavor/underflow/direction/
// multiplicity matrix, allocator lifecycle, and B+ separator/leaf-chain
// maintenance).

#include <algorithm>
#include <array>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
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
#include <string_view>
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

namespace btree_compare_to_test
{
struct specialized_less_key
{
  int value;

  [[maybe_unused]] friend constexpr bool operator== (specialized_less_key const &,
                                                     specialized_less_key const &) = default;
  friend constexpr std::strong_ordering operator<=> (specialized_less_key const &lhs,
                                                     specialized_less_key const &rhs) noexcept
  {
    return lhs.value <=> rhs.value;
  }
};
} // namespace btree_compare_to_test

namespace std
{
template <>
struct less<btree_compare_to_test::specialized_less_key>
{
  constexpr bool operator() (btree_compare_to_test::specialized_less_key const &lhs,
                             btree_compare_to_test::specialized_less_key const &rhs) const noexcept
  {
    return lhs.value > rhs.value;
  }
};
} // namespace std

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

// Engines with a small fanout so hand-built trees can satisfy the minimum
// occupancy rule (min values per node = (N - 1) / 2).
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

  // Count type must represent `0..N` including the child index range `0..N`.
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

  // emplace_value / destroy_slot are the whole lifecycle contract the engine
  // relies on; a slot must be dead before construction, so every relocation is
  // destroy-paired.
  std::allocator<int> alloc;
  (void) bt_policy::emplace_value(alloc, leaf, 0, 7);
  (void) bt_policy::emplace_value(alloc, leaf, 1, 9);
  CHECK(bt_policy::value_at(leaf, 0) == 7);
  CHECK(bt_policy::value_at(leaf, 1) == 9);
  CHECK(bt_policy::key_at(leaf, 1) == 9);
  CHECK(leaf->values[0].get() == 7);

  bt_policy::destroy_slot(alloc, bt_policy::value_slots(leaf), 0);
  bt_policy::destroy_slot(alloc, bt_policy::value_slots(leaf), 1);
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
consteval std::size_t largest_fanout_within_1024()
{
  if constexpr (N + 1 <= 254 &&
                btree_leaf_node_size<Traits, N + 1> <= 1024 &&
                btree_internal_node_size<Traits, N + 1> <= 1024) {
    return largest_fanout_within_1024<Traits, N + 1>();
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
  static_assert(map_engine::max_values_per_node == 4, "max values = N");
  static_assert(map_engine::min_values_per_node == 1, "min values = (N-1)/2");
  static_assert(map_engine::min_children_per_node == 2, "min children = min values + 1");

  // Leaf-only budget: matching Abseil's node-slot calculation, internal nodes
  // share the leaf-derived fanout and may exceed the 256-byte leaf target.
  using map_traits = btree_map_traits<int, int>;
  constexpr std::size_t map_default = btree_default_fanout<map_traits>;
  static_assert(map_default >= 4);
  static_assert(btree_leaf_node_size<map_traits, map_default> <= 256);
  static_assert(btree_leaf_node_size<map_traits, map_default + 1> > 256,
                "default fanout is the largest leaf fanout fitting the leaf budget");
  static_assert(btree_internal_node_size<map_traits, map_default> > 256,
                "leaf-derived fanout intentionally lets internal nodes exceed 256 bytes");

  using bp_traits = bplus_tree_map_traits<int, int>;
  constexpr std::size_t bp_default = btree_default_fanout<bp_traits>;
  static_assert(bp_default >= 4);
  static_assert(btree_leaf_node_size<bp_traits, bp_default> <= 256);
  static_assert(btree_leaf_node_size<bp_traits, bp_default + 1> > 256);
  static_assert(btree_internal_node_size<bp_traits, bp_default> > 256);

  constexpr std::size_t map_leaf = btree_leaf_fanout<map_traits>;
  static_assert(map_leaf == map_default);
  static_assert(btree_leaf_node_size<map_traits, map_leaf> <= 256);
  static_assert(btree_leaf_node_size<map_traits, map_leaf + 1> > 256);
  static_assert(btree_internal_node_size<map_traits, map_leaf> > 256);

  constexpr std::size_t bp_leaf = btree_leaf_fanout<bp_traits>;
  static_assert(bp_leaf == bp_default);
  static_assert(btree_leaf_node_size<bp_traits, bp_leaf> <= 256);
  static_assert(btree_leaf_node_size<bp_traits, bp_leaf + 1> > 256);
  static_assert(btree_internal_node_size<bp_traits, bp_leaf> > 256);

  constexpr std::size_t set_leaf = btree_leaf_fanout<btree_set_traits<int>>;
  constexpr std::size_t bpset_leaf = btree_leaf_fanout<bplus_tree_set_traits<int>>;
  static_assert(btree_leaf_node_size<btree_set_traits<int>, set_leaf> <= 256);
  static_assert(btree_leaf_node_size<btree_set_traits<int>, set_leaf + 1> > 256);
  static_assert(btree_internal_node_size<btree_set_traits<int>, set_leaf> > 256);
  static_assert(btree_leaf_node_size<bplus_tree_set_traits<int>, bpset_leaf> <= 256);
  static_assert(btree_leaf_node_size<bplus_tree_set_traits<int>, bpset_leaf + 1> > 256);
  static_assert(btree_internal_node_size<bplus_tree_set_traits<int>, bpset_leaf> > 256);

  // Users can derive a custom fanout from the public node-size queries; odd
  // fanouts are valid.
  constexpr std::size_t custom_map_n = largest_fanout_within_1024<map_traits>();
  static_assert(custom_map_n >= map_leaf);
  static_assert(btree_leaf_node_size<map_traits, custom_map_n> <= 1024);
  static_assert(btree_internal_node_size<map_traits, custom_map_n> <= 1024);
  static_assert(btree_leaf_node_size<map_traits, custom_map_n + 1> > 1024 ||
                btree_internal_node_size<map_traits, custom_map_n + 1> > 1024);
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
  constexpr std::size_t custom_n = largest_fanout_within_1024<map_traits>();
  static_assert(custom_n >= 4);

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

// `Direction` selects erase underflow repair only; insertion always uses the
// unified planned pass, so matrix entries with `top_down` verify that the erase
// axis does not change insertion behavior.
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
  static_assert(N >= 4);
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
  run_insert_matrix_entry<insert_test_traits<set_traits, bt, med, td>, Fanout>("bt med erase-td set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, med, td>, Fanout>("bp med erase-td set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bt, bstar, td>, Fanout>("bt bstar erase-td set");
  run_insert_matrix_entry<insert_test_traits<set_traits, bp, bstar, td>, Fanout>("bp bstar erase-td set");

  run_insert_matrix_entry<insert_test_traits<map_traits, bt, med, bu>, Fanout>("bt med bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, med, bu>, Fanout>("bp med bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, bstar, bu>, Fanout>("bt bstar bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, bstar, bu>, Fanout>("bp bstar bu map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, med, td>, Fanout>("bt med erase-td map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, med, td>, Fanout>("bp med erase-td map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bt, bstar, td>, Fanout>("bt bstar erase-td map");
  run_insert_matrix_entry<insert_test_traits<map_traits, bp, bstar, td>, Fanout>("bp bstar erase-td map");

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
                                              btree_rebalance_direction::top_down>, 6>("bp bstar erase-td set n6");
  run_unique_insert_matrix<insert_test_traits<btree_map_traits<int, int>, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 6>("bp bstar erase-td map n6");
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
                                           btree_rebalance_direction::top_down>, 4>("bt med erase-td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::median_split,
                                           btree_rebalance_direction::top_down>, 4>("bp med erase-td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::top_down>, 4>("bt bstar erase-td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::top_down>, 4>("bp bstar erase-td");
  run_insert_hint_case<insert_test_traits<btree_set_traits<int>, btree_flavor::b_plus_tree,
                                           btree_insert_overflow_action::redistribute_then_split,
                                           btree_rebalance_direction::top_down>, 6>("bp bstar erase-td n6");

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
  constexpr std::size_t full_root_count = Tree::max_values_per_node;
  (void) t.emplace(1);
  CHECK(t.size() == 1);
  Access::verify(t);

  for (int key = 2; key <= static_cast<int>(full_root_count); ++key) (void) t.emplace(key);
  CHECK(t.size() == full_root_count);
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
  CHECK(t.size() == full_root_count);
  CHECK(collect_insert_keys(t) == before_keys);
  Access::verify(t);
  (void) t.emplace(0);
  CHECK(t.size() == full_root_count + 1);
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

template <class Traits, std::size_t N, int CopyBudget>
void run_key_copy_throw_case(char const *name)
{
  using Tree = engine<Traits, N>;
  std::mt19937 rng(991 + static_cast<unsigned>(N));
  std::uniform_int_distribution<int> dist(0, 500);
  Tree t;
  std::set<int> ref;
  int throws_seen = 0;
  for (int step = 0; step < 180; ++step) {
    int const key = dist(rng);
    if (ref.count(key) != 0) continue;
    throw_key::copy_budget = CopyBudget;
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
                                          btree_rebalance_direction::top_down>, 4>("bt med erase-td");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                          btree_insert_overflow_action::median_split,
                                          btree_rebalance_direction::top_down>, 4>("bp med erase-td");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                          btree_insert_overflow_action::redistribute_then_split,
                                          btree_rebalance_direction::top_down>, 4>("bt bstar erase-td");
  run_alloc_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                          btree_insert_overflow_action::redistribute_then_split,
                                          btree_rebalance_direction::top_down>, 4>("bp bstar erase-td");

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
                                              btree_rebalance_direction::bottom_up>, 4, 0>("bp med bu copy0");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::bottom_up>, 4, 1>("bp med bu copy1");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4, 0>("bp bstar bu copy0");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::bottom_up>, 4, 1>("bp bstar bu copy1");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4, 0>("bp med erase-td copy0");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4, 1>("bp med erase-td copy1");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4, 0>("bp bstar erase-td copy0");
  run_key_copy_throw_case<insert_test_traits<key_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4, 1>("bp bstar erase-td copy1");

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
                                              btree_rebalance_direction::top_down>, 4>("bt med erase-td construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::median_split,
                                              btree_rebalance_direction::top_down>, 4>("bp med erase-td construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bt bstar erase-td construct");
  run_construct_throw_case<insert_test_traits<set_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bp bstar erase-td construct");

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
                                              btree_rebalance_direction::top_down>, 4>("bt bstar erase-td map construct");
  run_construct_throw_case<insert_test_traits<int_map_traits, btree_flavor::b_plus_tree,
                                              btree_insert_overflow_action::redistribute_then_split,
                                              btree_rebalance_direction::top_down>, 4>("bp bstar erase-td map construct");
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
                                               btree_rebalance_direction::top_down>, 4>("bt bstar erase-td scoped");
  run_scoped_allocator_case<insert_test_traits<aware_map_traits, btree_flavor::b_plus_tree,
                                               btree_insert_overflow_action::redistribute_then_split,
                                               btree_rebalance_direction::top_down>, 4>("bp bstar erase-td scoped");
}

// -----------------------------------------------------------------------------
// Erasure.
// -----------------------------------------------------------------------------

template <class Base, btree_flavor Flavor, btree_erase_underflow_action Underflow,
          btree_rebalance_direction Direction, btree_key_multiplicity Multiplicity>
struct erase_test_traits : Base
{
  static constexpr auto flavor                 = Flavor;
  static constexpr auto erase_underflow_action = Underflow;
  static constexpr auto rebalance_direction    = Direction;
  static constexpr auto key_multiplicity       = Multiplicity;
};

template <class Tree, class It>
int erase_iter_key(It const &it)
{
  if constexpr (Tree::traits_type::is_map) return static_cast<int>((*it).first);
  else return static_cast<int>(*it);
}

template <class Tree, class It>
int erase_iter_mapped(It const &it)
{
  if constexpr (Tree::traits_type::is_map) return static_cast<int>((*it).second);
  else {
    (void) it;
    return 0;
  }
}

template <class Traits>
using erase_reference_type = std::conditional_t<
    Traits::is_map,
    std::conditional_t<Traits::key_multiplicity == btree_key_multiplicity::unique,
                       std::map<int, int>, std::multimap<int, int>>,
    std::conditional_t<Traits::key_multiplicity == btree_key_multiplicity::unique,
                       std::set<int>, std::multiset<int>>>;

template <class Tree, class Ref>
bool erase_matches_reference(Tree const &t, Ref const &ref)
{
  if (t.size() != ref.size()) return false;
  auto it  = t.begin();
  auto rit = ref.begin();
  while (it != t.end() && rit != ref.end()) {
    if constexpr (Tree::traits_type::is_map) {
      if (erase_iter_key<Tree>(it) != static_cast<int>(rit->first) ||
          erase_iter_mapped<Tree>(it) != static_cast<int>(rit->second)) {
        return false;
      }
    } else {
      if (erase_iter_key<Tree>(it) != static_cast<int>(*rit)) return false;
    }
    ++it;
    ++rit;
  }
  return it == t.end() && rit == ref.end();
}

template <class Traits, std::size_t N>
void run_erase_differential_case(char const *name, int seed, int steps)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  using Ref    = erase_reference_type<Traits>;
  constexpr bool is_map = Traits::is_map;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;

  Tree t;
  Ref ref;
  std::mt19937 rng(static_cast<unsigned>(seed * 104729 + 31));
  std::uniform_int_distribution<int> key_dist(0, 71);
  std::uniform_int_distribution<int> op_dist(0, 99);
  int seq = 0;

  for (int step = 0; step < steps; ++step) {
    int const op = op_dist(rng);
    if (op < 40) {
      int const key    = key_dist(rng);
      int const mapped = key * 100 + (seq++ % 97);
      if constexpr (is_map) {
        if constexpr (unique) {
          auto tr = t.emplace(key, mapped);
          auto rr = ref.emplace(key, mapped);
          CHECK(tr.second == rr.second);
        } else {
          auto tr = t.emplace(key, mapped);
          auto rr = ref.emplace(key, mapped);
          CHECK(tr != t.end() && erase_iter_key<Tree>(tr) == key);
          CHECK(rr != ref.end() && rr->first == key);
        }
      } else {
        if constexpr (unique) {
          auto tr = t.emplace(key);
          auto rr = ref.emplace(key);
          CHECK(tr.second == rr.second);
        } else {
          auto tr = t.emplace(key);
          auto rr = ref.emplace(key);
          CHECK(tr != t.end() && *tr == key);
          CHECK(rr != ref.end() && *rr == key);
        }
      }
    } else if (op < 55) {
      int const key = key_dist(rng);
      auto const expected = ref.erase(key);
      auto const got      = t.erase(key);
      CHECK(got == expected);
    } else if (op < 80) {
      if (t.empty()) {
        CHECK(t.erase(t.cend()) == t.end());
      } else {
        std::size_t const pos = static_cast<std::size_t>(rng()) % t.size();
        auto it = t.begin();
        std::advance(it, static_cast<std::ptrdiff_t>(pos));
        auto rit = ref.begin();
        std::advance(rit, static_cast<std::ptrdiff_t>(pos));
        auto next = it;
        ++next;
        bool const had_next   = next != t.end();
        int const next_key    = had_next ? erase_iter_key<Tree>(next) : -1;
        int const next_mapped = had_next ? erase_iter_mapped<Tree>(next) : 0;
        auto ret              = t.erase(it);
        ref.erase(rit);
        CHECK((ret == t.end()) == !had_next);
        if (had_next) {
          CHECK(ret != t.end() && erase_iter_key<Tree>(ret) == next_key &&
                erase_iter_mapped<Tree>(ret) == next_mapped);
        }
      }
    } else if (op < 92) {
      std::size_t const sz = t.size();
      std::size_t a        = sz == 0 ? 0 : static_cast<std::size_t>(rng()) % (sz + 1);
      std::size_t b        = sz == 0 ? 0 : static_cast<std::size_t>(rng()) % (sz + 1);
      if (a > b) std::swap(a, b);
      auto first = t.begin();
      std::advance(first, static_cast<std::ptrdiff_t>(a));
      auto last = t.begin();
      std::advance(last, static_cast<std::ptrdiff_t>(b));
      auto rfirst = ref.begin();
      std::advance(rfirst, static_cast<std::ptrdiff_t>(a));
      auto rlast = ref.begin();
      std::advance(rlast, static_cast<std::ptrdiff_t>(b));
      bool const had_next   = last != t.end();
      int const next_key    = had_next ? erase_iter_key<Tree>(last) : -1;
      int const next_mapped = had_next ? erase_iter_mapped<Tree>(last) : 0;
      auto ret              = t.erase(first, last);
      ref.erase(rfirst, rlast);
      CHECK((ret == t.end()) == !had_next);
      if (had_next) {
        CHECK(ret != t.end() && erase_iter_key<Tree>(ret) == next_key &&
              erase_iter_mapped<Tree>(ret) == next_mapped);
      }
    } else {
      int const missing = 1000 + static_cast<int>(rng()) % 17;
      CHECK(ref.erase(missing) == 0);
      CHECK(t.erase(missing) == 0);
      if (!t.empty()) {
        auto pos = t.begin();
        std::size_t const adv = static_cast<std::size_t>(rng()) % t.size();
        std::advance(pos, static_cast<std::ptrdiff_t>(adv));
        auto const same = t.erase(pos, pos);
        CHECK(same == pos);
      }
    }
    CHECK_NOTHROW(Access::verify(t));
    CHECK(erase_matches_reference(t, ref));
  }

  while (!t.empty()) {
    auto it  = t.begin();
    auto next = it;
    ++next;
    bool const had_next   = next != t.end();
    int const next_key    = had_next ? erase_iter_key<Tree>(next) : -1;
    int const next_mapped = had_next ? erase_iter_mapped<Tree>(next) : 0;
    auto ret              = t.erase(it);
    ref.erase(ref.begin());
    CHECK((ret == t.end()) == !had_next);
    if (had_next) {
      CHECK(ret != t.end() && erase_iter_key<Tree>(ret) == next_key &&
            erase_iter_mapped<Tree>(ret) == next_mapped);
    }
  }
  CHECK_NOTHROW(Access::verify(t));
  CHECK(erase_matches_reference(t, ref));
  (void) name;
}

template <class Base, std::size_t N>
void run_erase_axis_matrix(char const *name, int seed_base)
{
  constexpr auto bt  = btree_flavor::b_tree;
  constexpr auto bp  = btree_flavor::b_plus_tree;
  constexpr auto bm  = btree_erase_underflow_action::borrow_or_merge;
  constexpr auto rm  = btree_erase_underflow_action::redistribute_then_merge;
  constexpr auto bu  = btree_rebalance_direction::bottom_up;
  constexpr auto td  = btree_rebalance_direction::top_down;
  constexpr auto uq  = btree_key_multiplicity::unique;
  constexpr auto mu  = btree_key_multiplicity::multi;
  int const steps    = N == 4 ? 180 : 130;

#define RUN_ERASE_AXIS(F, U, D, M, I) \
  run_erase_differential_case<erase_test_traits<Base, F, U, D, M>, N>(name, seed_base + (I), steps)

  RUN_ERASE_AXIS(bt, bm, bu, uq, 1);
  RUN_ERASE_AXIS(bt, bm, bu, mu, 2);
  RUN_ERASE_AXIS(bt, bm, td, uq, 3);
  RUN_ERASE_AXIS(bt, bm, td, mu, 4);
  RUN_ERASE_AXIS(bt, rm, bu, uq, 5);
  RUN_ERASE_AXIS(bt, rm, bu, mu, 6);
  RUN_ERASE_AXIS(bt, rm, td, uq, 7);
  RUN_ERASE_AXIS(bt, rm, td, mu, 8);
  RUN_ERASE_AXIS(bp, bm, bu, uq, 9);
  RUN_ERASE_AXIS(bp, bm, bu, mu, 10);
  RUN_ERASE_AXIS(bp, bm, td, uq, 11);
  RUN_ERASE_AXIS(bp, bm, td, mu, 12);
  RUN_ERASE_AXIS(bp, rm, bu, uq, 13);
  RUN_ERASE_AXIS(bp, rm, bu, mu, 14);
  RUN_ERASE_AXIS(bp, rm, td, uq, 15);
  RUN_ERASE_AXIS(bp, rm, td, mu, 16);
#undef RUN_ERASE_AXIS
}

void test_erase_matrix()
{
  SECTION("erase: flavor x underflow x direction x multiplicity matrix");

  using set_traits = btree_set_traits<int>;
  using map_traits = btree_map_traits<int, int>;
  using flat_traits = btree_map_traits<int, int, btree_map_value_type_kind::std_flat_map>;

  run_erase_axis_matrix<set_traits, 4>("set n4", 100);
  run_erase_axis_matrix<set_traits, 6>("set n6", 200);
  run_erase_axis_matrix<map_traits, 4>("map n4", 300);
  run_erase_axis_matrix<map_traits, 6>("map n6", 400);
  run_erase_axis_matrix<flat_traits, 4>("flat map n4", 500);
  run_erase_axis_matrix<flat_traits, 6>("flat map n6", 600);
}

void test_erase_empty_and_api()
{
  SECTION("erase: empty/end overloads, facades, erase_if");

  {
    btree_map<int, int, 4> m;
    CHECK(m.erase(m.end()) == m.end());
    CHECK(m.erase(m.cend()) == m.end());
    CHECK(m.erase(m.begin()) == m.end());
    CHECK(m.erase(42) == 0);
    CHECK(m.erase(m.begin(), m.end()) == m.end());
    CHECK(m.erase(m.begin(), m.begin()) == m.end());
    CHECK_NOTHROW(verify_tree(m));

    for (int key = 0; key < 8; ++key) CHECK(m.emplace(key, key * 10).second);
    auto it = m.find(3);
    CHECK(it != m.end());
    auto ret = m.erase(it);
    CHECK(ret != m.end() && ret->first == 4);
    CHECK(m.erase(m.cbegin()) == m.begin());
    CHECK(m.size() == 6);
    CHECK_NOTHROW(verify_tree(m));
  }

  {
    bplus_tree_set<int, 4> s;
    CHECK(s.erase(s.end()) == s.end());
    CHECK(s.erase(s.begin()) == s.end());
    CHECK(s.erase(9) == 0);
    for (int key = 0; key < 12; ++key) CHECK(s.insert(key).second);
    auto ret = s.erase(s.begin(), s.end());
    CHECK(ret == s.end());
    CHECK(s.empty());
    CHECK_NOTHROW(verify_tree(s));
  }

  {
    btree_map<int, int, 4> m;
    for (int key = 0; key < 60; ++key) CHECK(m.emplace(key, key * 10).second);
    auto const removed = stdex::erase_if(m, [](auto const &value) { return value.first % 3 == 0; });
    CHECK(removed == 20);
    CHECK(m.size() == 40);
    for (auto const &value : m) CHECK(value.first % 3 != 0);
    CHECK_NOTHROW(verify_tree(m));
  }

  {
    bplus_tree_multimap<int, int, 4> mm;
    int const total = 85;
    int expected_even = 0;
    for (int i = 0; i < total; ++i) {
      int const key = i % 17;
      (void) mm.emplace(key, i);
      if (key % 2 == 0) ++expected_even;
    }
    auto const removed = stdex::erase_if(mm, [](auto const &value) { return value.first % 2 == 0; });
    CHECK(removed == static_cast<std::size_t>(expected_even));
    CHECK(mm.size() == static_cast<std::size_t>(total - expected_even));
    for (auto const &value : mm) CHECK(value.first % 2 != 0);
    CHECK_NOTHROW(verify_tree(mm));
  }
}

template <class Traits, std::size_t N>
void run_multi_key_erase_case(char const *name)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  Tree t;
  std::multimap<int, int> ref;
  for (int i = 0; i < 90; ++i) {
    int const key = (i * 13 + 7) % 11;
    (void) t.emplace(key, i);
    ref.emplace(key, i);
  }
  CHECK_NOTHROW(Access::verify(t));

  auto const expected = ref.erase(7);
  auto const got      = t.erase(7);
  CHECK(got == expected);
  CHECK(got > 1);
  CHECK(t.count(7) == 0);
  CHECK_NOTHROW(Access::verify(t));
  CHECK(erase_matches_reference(t, ref));

  auto first = t.begin();
  std::advance(first, 10);
  auto last = t.begin();
  std::advance(last, 38);
  auto rfirst = ref.begin();
  std::advance(rfirst, 10);
  auto rlast = ref.begin();
  std::advance(rlast, 38);
  bool const had_next   = last != t.end();
  int const next_key    = had_next ? erase_iter_key<Tree>(last) : -1;
  int const next_mapped = had_next ? erase_iter_mapped<Tree>(last) : 0;
  auto ret              = t.erase(first, last);
  ref.erase(rfirst, rlast);
  CHECK((ret == t.end()) == !had_next);
  if (had_next) {
    CHECK(ret != t.end() && erase_iter_key<Tree>(ret) == next_key &&
          erase_iter_mapped<Tree>(ret) == next_mapped);
  }
  CHECK(t.erase(999) == 0);
  CHECK_NOTHROW(Access::verify(t));
  CHECK(erase_matches_reference(t, ref));
  (void) name;
}

void test_erase_key_and_ranges()
{
  SECTION("erase: multi erase(key), range erase, successor cursor");

  using bt_map_traits = btree_map_traits<int, int>;
  using bp_map_traits = bplus_tree_map_traits<int, int>;
  constexpr auto bt = btree_flavor::b_tree;
  constexpr auto bp = btree_flavor::b_plus_tree;
  constexpr auto rm = btree_erase_underflow_action::redistribute_then_merge;
  constexpr auto td = btree_rebalance_direction::top_down;
  constexpr auto mu = btree_key_multiplicity::multi;

  run_multi_key_erase_case<erase_test_traits<bt_map_traits, bt, rm, td, mu>, 4>("bt bstar td multi");
  run_multi_key_erase_case<erase_test_traits<bp_map_traits, bp, rm, td, mu>, 4>("bp bstar td multi");

  bplus_tree_map<int, int, 4> m;
  std::map<int, int> ref;
  for (int key = 0; key < 45; ++key) {
    CHECK(m.emplace(key, key * 10).second);
    ref.emplace(key, key * 10);
  }

  auto prefix_end = m.find(10);
  int const prefix_key = prefix_end->first;
  auto ret = m.erase(m.begin(), prefix_end);
  ref.erase(ref.begin(), ref.find(10));
  CHECK(ret != m.end() && ret->first == prefix_key);
  CHECK(erase_matches_reference(m, ref));
  CHECK_NOTHROW(verify_tree(m));

  auto same = m.lower_bound(25);
  auto same_ret = m.erase(same, same);
  CHECK(same_ret == same);
  CHECK(erase_matches_reference(m, ref));

  auto suffix_begin = m.find(30);
  ret = m.erase(suffix_begin, m.end());
  ref.erase(ref.find(30), ref.end());
  CHECK(ret == m.end());
  CHECK(erase_matches_reference(m, ref));
  CHECK_NOTHROW(verify_tree(m));

  auto whole = m.erase(m.begin(), m.end());
  ref.clear();
  CHECK(whole == m.end());
  CHECK(m.empty());
  CHECK_NOTHROW(verify_tree(m));
}

void test_erase_structural_edges()
{
  SECTION("erase: B-tree internal reduction, B+ separators/chain, root shrink");

  {
    map_engine t;
    std::vector<int> expected = build_unique_fixture(t);
    CHECK(t.erase(20) == 1);
    expected.erase(std::find(expected.begin(), expected.end(), 20));
    CHECK_NOTHROW(verify_tree(t));
    CHECK(collect_insert_keys(t) == expected);
    auto const *root = static_cast<acc_map::internal_node const *>(acc_map::root(t));
    CHECK(root->count == 2 && acc_map::policy::key_at(root, 0) == 15 &&
          acc_map::policy::key_at(root, 1) == 50);

    CHECK(t.erase(50) == 1);
    expected.erase(std::find(expected.begin(), expected.end(), 50));
    CHECK_NOTHROW(verify_tree(t));
    CHECK(collect_insert_keys(t) == expected);
    root = static_cast<acc_map::internal_node const *>(acc_map::root(t));
    CHECK(root->count == 2 && acc_map::policy::key_at(root, 0) == 15 &&
          acc_map::policy::key_at(root, 1) == 35);

    CHECK(t.erase(15) == 1);
    expected.erase(std::find(expected.begin(), expected.end(), 15));
    CHECK_NOTHROW(verify_tree(t));
    CHECK(collect_insert_keys(t) == expected);
    root = static_cast<acc_map::internal_node const *>(acc_map::root(t));
    CHECK(root->count == 2 && acc_map::policy::key_at(root, 0) == 10 &&
          acc_map::policy::key_at(root, 1) == 35);
  }

  {
    bpmap_engine t;
    std::vector<int> expected = build_unique_fixture(t);
    auto root_keys = [&]() {
      std::vector<int> keys;
      auto const *root = acc_bpmap::root(t);
      if (root != nullptr && !root->is_leaf()) {
        auto const *in = static_cast<acc_bpmap::internal_node const *>(root);
        for (std::size_t i = 0; i < static_cast<std::size_t>(in->count); ++i) {
          keys.push_back(acc_bpmap::policy::key_at(in, i));
        }
      }
      return keys;
    };
    auto remove_expected = [&](int key) {
      auto const pos = std::find(expected.begin(), expected.end(), key);
      CHECK(pos != expected.end());
      if (pos != expected.end()) expected.erase(pos);
    };

    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys() == std::vector<int> { 20, 50 });

    CHECK(t.erase(20) == 1);
    remove_expected(20);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(collect_insert_keys(t) == expected);
    CHECK(root_keys() == std::vector<int> { 25, 50 });

    CHECK(t.erase(5) == 1);
    remove_expected(5);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys() == std::vector<int> { 25, 50 });

    CHECK(t.erase(50) == 1);
    remove_expected(50);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys() == std::vector<int> { 25, 55 });

    CHECK(t.erase(10) == 1);
    remove_expected(10);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys() == std::vector<int> { 25, 55 });

    CHECK(t.erase(15) == 1);
    remove_expected(15);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys() == std::vector<int> { 55 });

    CHECK(t.erase(25) == 1);
    remove_expected(25);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys() == std::vector<int> { 55 });

    CHECK(t.erase(30) == 1);
    remove_expected(30);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys().empty());
    CHECK(acc_bpmap::root(t) != nullptr && acc_bpmap::root(t)->is_leaf() &&
          acc_bpmap::root(t)->count == 2);

    CHECK(t.erase(55) == 1);
    remove_expected(55);
    CHECK_NOTHROW(verify_tree(t));
    CHECK(root_keys().empty());
    CHECK(acc_bpmap::root(t) != nullptr && acc_bpmap::root(t)->is_leaf() &&
          acc_bpmap::root(t)->count == 1);

    CHECK(t.erase(60) == 1);
    remove_expected(60);
    CHECK(t.empty());
    CHECK(expected.empty());
    CHECK_NOTHROW(verify_tree(t));
  }

  {
    bplus_tree_multimap<int, int, 4> t;
    std::vector<int> expected = build_multi_fixture(t);
    CHECK(t.erase(20) == 4);
    expected.erase(std::remove(expected.begin(), expected.end(), 20), expected.end());
    CHECK(collect_insert_keys(t) == expected);
    CHECK(collect_insert_keys(t) == std::vector<int> { 10, 25, 30, 30 });
    CHECK_NOTHROW(verify_tree(t));
    CHECK(t.erase(30) == 2);
    expected.erase(std::remove(expected.begin(), expected.end(), 30), expected.end());
    CHECK(collect_insert_keys(t) == expected);
    CHECK(collect_insert_keys(t) == std::vector<int> { 10, 25 });
    CHECK_NOTHROW(verify_tree(t));
    CHECK(t.erase(10) == 1);
    expected.erase(std::remove(expected.begin(), expected.end(), 10), expected.end());
    CHECK(collect_insert_keys(t) == expected);
    CHECK_NOTHROW(verify_tree(t));
  }

  {
    btree_multimap<int, int, 4> t;
    std::vector<int> expected = build_multi_fixture(t);
    CHECK(t.erase(20) == 5);
    expected.erase(std::remove(expected.begin(), expected.end(), 20), expected.end());
    CHECK(collect_insert_keys(t) == expected);
    CHECK(collect_insert_keys(t) == std::vector<int> { 10, 25, 30, 30, 35 });
    CHECK_NOTHROW(verify_tree(t));
    CHECK(t.erase(30) == 2);
    expected.erase(std::remove(expected.begin(), expected.end(), 30), expected.end());
    CHECK(collect_insert_keys(t) == expected);
    CHECK(collect_insert_keys(t) == std::vector<int> { 10, 25, 35 });
    CHECK_NOTHROW(verify_tree(t));
  }
}

struct erase_move_only_value
{
  int value;
  explicit erase_move_only_value(int v) noexcept
      : value { v }
  {
  }
  erase_move_only_value(erase_move_only_value const &)             = delete;
  erase_move_only_value &operator= (erase_move_only_value const &) = delete;
  erase_move_only_value(erase_move_only_value &&other) noexcept
      : value { other.value }
  {
  }
  erase_move_only_value &operator= (erase_move_only_value &&other) noexcept
  {
    value = other.value;
    return *this;
  }
};

template <class Traits, std::size_t N>
void run_move_only_value_case(char const *name)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  Tree t;
  std::set<int> expected;
  for (int i = 0; i < 42; ++i) {
    int const key = (i * 37 + 11) % 97;
    auto const result = t.emplace(key, erase_move_only_value(key * 10));
    CHECK(result.second == expected.insert(key).second);
  }
  CHECK_NOTHROW(Access::verify(t));

  int const removed_key = *std::next(expected.begin(), 9);
  expected.erase(removed_key);
  CHECK(t.erase(removed_key) == 1);
  CHECK(t.find(removed_key) == t.end());
  CHECK_NOTHROW(Access::verify(t));

  auto it = t.begin();
  std::advance(it, static_cast<std::ptrdiff_t>(t.size() / 2));
  int const erased_key = it->first;
  auto next = it;
  ++next;
  int const next_key = next != t.end() ? next->first : -1;
  auto ret = t.erase(it);
  expected.erase(erased_key);
  if (next_key != -1) CHECK(ret != t.end() && ret->first == next_key);
  else CHECK(ret == t.end());
  CHECK_NOTHROW(Access::verify(t));

  auto first = t.begin();
  auto last = first;
  for (int i = 0; i < 5 && last != t.end(); ++i) ++last;
  bool const had_next = last != t.end();
  int const next_key2 = had_next ? last->first : -1;
  auto removed_begin = first;
  for (int i = 0; i < 5 && removed_begin != t.end(); ++i) {
    expected.erase(removed_begin->first);
    ++removed_begin;
  }
  auto ret2 = t.erase(first, last);
  if (had_next) CHECK(ret2 != t.end() && ret2->first == next_key2);
  else CHECK(ret2 == t.end());
  CHECK_NOTHROW(Access::verify(t));

  std::vector<int> got_keys;
  std::vector<int> got_values;
  for (auto const &value : t) {
    got_keys.push_back(value.first);
    got_values.push_back(value.second.value);
  }
  std::vector<int> expected_keys(expected.begin(), expected.end());
  std::vector<int> expected_values;
  for (int key : expected) expected_values.push_back(key * 10);
  CHECK(got_keys == expected_keys);
  CHECK(got_values == expected_values);
  (void) name;
}

template <class Traits, std::size_t N>
void run_move_only_key_case(char const *name)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;
  using Ref = std::conditional_t<unique, std::map<int, int>, std::multimap<int, int>>;

  Tree t;
  Ref ref;
  for (int i = 0; i < 84; ++i) {
    int const key = (i * 13 + 5) % 19;
    (void) t.emplace(move_only_key(key), i);
    ref.emplace(key, i);
  }
  auto compare_all = [&]() {
    if (t.size() != ref.size()) return false;
    auto it  = t.begin();
    auto rit = ref.begin();
    while (it != t.end() && rit != ref.end()) {
      if ((*it).first.value != rit->first || (*it).second != rit->second) return false;
      ++it;
      ++rit;
    }
    return it == t.end() && rit == ref.end();
  };
  CHECK(compare_all());
  CHECK_NOTHROW(Access::verify(t));

  auto const expected = ref.erase(7);
  auto const got      = t.erase(move_only_key(7));
  CHECK(got == expected);
  CHECK_NOTHROW(Access::verify(t));
  CHECK(compare_all());

  if (!t.empty()) {
    std::size_t const pos = t.size() / 2;
    auto it = t.begin();
    std::advance(it, static_cast<std::ptrdiff_t>(pos));
    auto rit = ref.begin();
    std::advance(rit, static_cast<std::ptrdiff_t>(pos));
    auto next = it;
    ++next;
    bool const had_next   = next != t.end();
    int const next_key    = had_next ? (*next).first.value : -1;
    int const next_mapped = had_next ? (*next).second : -1;
    auto ret = t.erase(it);
    ref.erase(rit);
    CHECK((ret == t.end()) == !had_next);
    if (had_next) {
      CHECK(ret != t.end() && (*ret).first.value == next_key && (*ret).second == next_mapped);
    }
  }

  if (t.size() >= 14) {
    auto first = t.begin();
    std::advance(first, 4);
    auto last = first;
    std::advance(last, 9);
    auto rfirst = ref.begin();
    std::advance(rfirst, 4);
    auto rlast = ref.begin();
    std::advance(rlast, 13);
    bool const had_next   = last != t.end();
    int const next_key    = had_next ? (*last).first.value : -1;
    int const next_mapped = had_next ? (*last).second : -1;
    auto ret = t.erase(first, last);
    ref.erase(rfirst, rlast);
    CHECK((ret == t.end()) == !had_next);
    if (had_next) {
      CHECK(ret != t.end() && (*ret).first.value == next_key && (*ret).second == next_mapped);
    }
  }
  CHECK_NOTHROW(Access::verify(t));
  CHECK(compare_all());
  (void) name;
}

void test_erase_value_models()
{
  SECTION("erase: heterogeneous keys, move-only keys/values");

  {
    unique_bstar_tree_map m;
    for (int i = 0; i < 30; ++i) CHECK(m.emplace(i, i * 10).second);
    CHECK(m.erase(12L) == 1);
    CHECK(m.find(12) == m.end());
    CHECK(m.erase(12L) == 0);
    CHECK_NOTHROW(verify_tree(m));

    multi_bplus_tree_map mm;
    for (int i = 0; i < 20; ++i) {
      int const key = i % 8;
      (void) mm.emplace(key, i);
    }
    CHECK(mm.erase(7L) == 2);
    CHECK(mm.count(7) == 0);
    CHECK(mm.erase(7L) == 0);
    CHECK_NOTHROW(verify_tree(mm));
  }

  {
    using map_traits = btree_map_traits<int, erase_move_only_value>;
    constexpr auto bt = btree_flavor::b_tree;
    constexpr auto bp = btree_flavor::b_plus_tree;
    constexpr auto bm = btree_erase_underflow_action::borrow_or_merge;
    constexpr auto rm = btree_erase_underflow_action::redistribute_then_merge;
    constexpr auto bu = btree_rebalance_direction::bottom_up;
    constexpr auto td = btree_rebalance_direction::top_down;
    constexpr auto uq = btree_key_multiplicity::unique;
    run_move_only_value_case<erase_test_traits<map_traits, bt, bm, bu, uq>, 4>("bt move value");
    run_move_only_value_case<erase_test_traits<map_traits, bp, rm, td, uq>, 4>("bp move value");
  }

  {
    using flat_unique = btree_map_traits<move_only_key, int, btree_map_value_type_kind::std_flat_map>;
    using flat_multi  = btree_map_traits<move_only_key, int, btree_map_value_type_kind::std_flat_map>;
    constexpr auto bt = btree_flavor::b_tree;
    constexpr auto rm = btree_erase_underflow_action::redistribute_then_merge;
    constexpr auto bu = btree_rebalance_direction::bottom_up;
    constexpr auto uq = btree_key_multiplicity::unique;
    constexpr auto mu = btree_key_multiplicity::multi;
    run_move_only_key_case<erase_test_traits<flat_unique, bt, rm, bu, uq>, 4>("bt flat move key");
    run_move_only_key_case<erase_test_traits<flat_multi, bt, rm, bu, mu>, 4>("bt flat move key multi");
  }
}

struct erase_alloc_control
{
  static inline std::size_t value_constructs = 0;
  static inline std::size_t value_destroys   = 0;
  static inline std::size_t allocations      = 0;
  static inline std::size_t deallocations    = 0;

  static void reset() noexcept
  {
    value_constructs = 0;
    value_destroys   = 0;
    allocations      = 0;
    deallocations    = 0;
  }
};

template <class T, bool TrackValue = true>
struct erase_counting_allocator
{
  using value_type = T;

  template <class U>
  struct rebind
  {
    using other = erase_counting_allocator<U, TrackValue && std::is_same_v<U, T>>;
  };

  erase_counting_allocator() noexcept = default;
  template <class U, bool OtherTrack>
  erase_counting_allocator(erase_counting_allocator<U, OtherTrack> const &) noexcept
  {
  }

  T *allocate(std::size_t n)
  {
    ++erase_alloc_control::allocations;
    return static_cast<T *>(::operator new(n * sizeof(T)));
  }
  void deallocate(T *p, std::size_t) noexcept
  {
    ++erase_alloc_control::deallocations;
    ::operator delete(p);
  }
  template <class U, class... Args>
  void construct(U *p, Args &&...args)
  {
    if constexpr (TrackValue) ++erase_alloc_control::value_constructs;
    std::construct_at(p, std::forward<Args>(args)...);
  }
  template <class U>
  void destroy(U *p) noexcept
  {
    if constexpr (TrackValue) ++erase_alloc_control::value_destroys;
    std::destroy_at(p);
  }
  template <class U, bool OtherTrack>
  bool operator== (erase_counting_allocator<U, OtherTrack> const &) const noexcept
  {
    return true;
  }
};

template <class Traits, std::size_t N>
void run_erase_allocator_case(char const *name)
{
  using Value  = typename Traits::value_type;
  using Alloc  = erase_counting_allocator<Value>;
  using Tree   = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;
  constexpr bool is_map = Traits::is_map;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;

  erase_alloc_control::reset();
  {
    Tree t;
    std::vector<int> keys;
    int const total = unique ? 80 : 96;
    for (int i = 0; i < total; ++i) {
      int const key = unique ? (i * 37 + 11) % 997 : (i * 13 + 5) % 17;
      keys.push_back(key);
      if constexpr (is_map) (void) t.emplace(key, key * 10 + (i % 5));
      else (void) t.emplace(key);
    }
    CHECK(erase_alloc_control::value_constructs == static_cast<std::size_t>(total));
    CHECK(erase_alloc_control::value_destroys == 0);
    CHECK_NOTHROW(Access::verify(t));

    int const key_to_erase = keys[5];
    auto const expected_key_removed = t.count(key_to_erase);
    std::size_t const before_key = erase_alloc_control::value_destroys;
    auto const removed_key = t.erase(key_to_erase);
    CHECK(removed_key == expected_key_removed);
    CHECK(erase_alloc_control::value_destroys - before_key == removed_key);
    CHECK_NOTHROW(Access::verify(t));

    {
      auto it = t.begin();
      std::advance(it, static_cast<std::ptrdiff_t>(t.size() / 2));
      std::size_t const before_iter = erase_alloc_control::value_destroys;
      std::size_t const old_size    = t.size();
      auto ret = t.erase(it);
      (void) ret;
      CHECK(t.size() + 1 == old_size);
      CHECK(erase_alloc_control::value_destroys - before_iter == 1);
      CHECK_NOTHROW(Access::verify(t));
    }

    if (t.size() >= 7) {
      auto first = t.begin();
      std::advance(first, static_cast<std::ptrdiff_t>(t.size() / 4));
      auto last = first;
      std::advance(last, 5);
      std::size_t const before_range = erase_alloc_control::value_destroys;
      std::size_t const old_size     = t.size();
      auto ret = t.erase(first, last);
      (void) ret;
      CHECK(t.size() + 5 == old_size);
      CHECK(erase_alloc_control::value_destroys - before_range == 5);
      CHECK_NOTHROW(Access::verify(t));
    }

    std::size_t const before_clear = erase_alloc_control::value_destroys;
    std::size_t const remaining    = t.size();
    t.clear();
    CHECK(erase_alloc_control::value_destroys - before_clear == remaining);
    CHECK(t.empty());
    CHECK_NOTHROW(Access::verify(t));
  }
  CHECK(erase_alloc_control::value_constructs == erase_alloc_control::value_destroys);
  CHECK(erase_alloc_control::allocations == erase_alloc_control::deallocations);
  CHECK(erase_alloc_control::allocations > 0);
  (void) name;
}

template <class Traits, std::size_t N>
void run_erase_key_copy_throw_case(char const *name)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  Tree t;
  for (int i = 0; i < 26; ++i) {
    auto const result = t.emplace(throw_key(i));
    CHECK(result.second);
  }
  auto collect_values = [&]() {
    std::vector<int> values;
    for (auto it = t.begin(); it != t.end(); ++it) values.push_back((*it).value);
    return values;
  };
  std::vector<int> const before = collect_values();
  CHECK_NOTHROW(Access::verify(t));

  auto const *node = Access::root(t);
  while (node != nullptr && !node->is_leaf()) {
    node = Access::policy::child_at(static_cast<typename Access::internal_node const *>(node), 0);
  }
  auto const *leaf = static_cast<typename Access::leaf_node const *>(node);
  CHECK(leaf != nullptr && static_cast<std::size_t>(leaf->count) > 1);
  int const first_key = Access::policy::key_at(leaf, 0).value;

  throw_key::copy_budget = 0;
  bool threw = false;
  try {
    (void) t.erase(throw_key(first_key));
  } catch (std::runtime_error const &) {
    threw = true;
  }
  throw_key::copy_budget = -1;
  CHECK(threw);
  CHECK(t.size() == before.size());
  CHECK(collect_values() == before);
  CHECK_NOTHROW(Access::verify(t));

  CHECK(t.erase(throw_key(first_key)) == 1);
  CHECK(t.size() + 1 == before.size());
  CHECK(t.count(throw_key(first_key)) == 0);
  CHECK_NOTHROW(Access::verify(t));
  (void) name;
}

template <class Tree>
std::vector<int> collect_erase_throw_values(Tree const &t)
{
  std::vector<int> values;
  for (auto it = t.begin(); it != t.end(); ++it) values.push_back((*it).value);
  return values;
}

// Rebuilds a two-level B+ tree of throw_key leaves; used to target repair
// staging points that random insertion rarely reaches.
template <class Tree>
void build_erase_bplus_fixture(Tree &t, std::initializer_list<std::initializer_list<int>> leaves)
{
  using Access = btree_detail::btree_access<Tree>;
  using Leaf   = typename Access::leaf_node;
  using Internal = typename Access::internal_node;
  throw_key::copy_budget = -1;

  auto *const root = Access::make_internal_node(t, nullptr, 0);
  std::vector<typename Access::node_base *> nodes;
  std::vector<int> firsts;
  std::size_t leaf_index = 0;
  std::size_t total      = 0;
  for (auto const &keys : leaves) {
    auto *const leaf = static_cast<Leaf *>(Access::make_leaf_node(t, root, leaf_index));
    std::size_t index = 0;
    for (int key : keys) {
      Access::emplace_value(t, leaf, index++, throw_key(key));
      ++total;
    }
    Access::set_count(leaf, index);
    nodes.push_back(leaf);
    firsts.push_back(*keys.begin());
    ++leaf_index;
  }
  for (std::size_t i = 1; i < nodes.size(); ++i) Access::emplace_key(t, root, i - 1, throw_key(firsts[i]));
  Access::set_count(root, nodes.size() - 1);
  for (std::size_t i = 0; i < nodes.size(); ++i) Access::set_child(static_cast<Internal *>(root), i, nodes[i]);
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    Access::set_leaf_links(nodes[i], i == 0 ? nullptr : nodes[i - 1], i + 1 == nodes.size() ? nullptr : nodes[i + 1]);
  }
  Access::set_tree(t, root, nodes.front(), nodes.back(), total);
  CHECK_NOTHROW(Access::verify(t));
}

// Exhaustively injects key-copy failures for one target slot: every budget
// below the real copy count must leave the tree and target iterator untouched.
template <class Tree, class Build>
void run_erase_key_copy_budget_case(char const *name, Build build, std::size_t target_index, bool erase_by_key)
{
  using Access = btree_detail::btree_access<Tree>;
  auto const extract_values = [](Tree const &tree) { return collect_erase_throw_values(tree); };

  int needed = 0;
  {
    Tree t;
    build(t);
    auto const before = extract_values(t);
    CHECK(target_index < before.size());
    throw_key::copy_budget = 128;
    if (erase_by_key) {
      CHECK(t.erase(throw_key(before[target_index])) == 1);
    } else {
      auto it = t.begin();
      std::advance(it, static_cast<std::ptrdiff_t>(target_index));
      (void) t.erase(it);
    }
    CHECK(throw_key::copy_budget >= 0);
    needed = 128 - throw_key::copy_budget;
    throw_key::copy_budget = -1;
    auto expected = before;
    expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(target_index));
    CHECK(extract_values(t) == expected);
    CHECK_NOTHROW(Access::verify(t));
  }

  for (int budget = 0; budget <= needed; ++budget) {
    Tree t;
    build(t);
    auto const before = extract_values(t);
    int const target  = before[target_index];
    auto it           = t.begin();
    std::advance(it, static_cast<std::ptrdiff_t>(target_index));
    throw_key::copy_budget = budget;
    bool threw             = false;
    try {
      if (erase_by_key) CHECK(t.erase(throw_key(target)) == 1);
      else (void) t.erase(it);
    } catch (std::runtime_error const &) {
      threw = true;
    }
    bool const expect_throw = budget < needed;
    CHECK(threw == expect_throw);
    throw_key::copy_budget = -1;

    auto /*const*/ expected = before;
    expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(target_index));
    if (threw) {
      CHECK(t.size() == before.size());
      CHECK(extract_values(t) == before);
      CHECK_NOTHROW(Access::verify(t));
      if (!erase_by_key) {
        CHECK((*it).value == target);
        (void) t.erase(it);
      } else {
        CHECK(t.erase(throw_key(target)) == 1);
      }
    }
    CHECK(t.size() + 1 == before.size());
    CHECK(extract_values(t) == expected);
    CHECK_NOTHROW(Access::verify(t));
  }
  (void) name;
}

template <class Traits, std::size_t N>
void run_erase_bplus_copy_throw_matrix(char const *name)
{
  using Tree = engine<Traits, N>;
  constexpr bool is_multi = Traits::key_multiplicity == btree_key_multiplicity::multi;
  std::size_t const total = N == 4 ? 22 : 36;
  auto build = [](Tree &t) {
    throw_key::copy_budget = -1;
    for (std::size_t i = 0; i < total; ++i) {
      int const key = is_multi ? static_cast<int>(i / 2 + 1) : static_cast<int>(i + 1);
      (void) t.emplace(throw_key(key));
    }
  };

  if constexpr (N == 4) {
    for (std::size_t index = 0; index < total; ++index) {
      bool const by_key = !is_multi && (index % 5 == 0);
      run_erase_key_copy_budget_case<Tree>(name, build, index, by_key);
    }
  } else {
    std::size_t const indices[] = { 0, 1, 2, 5, total / 3, total / 2, total - 3, total - 2, total - 1 };
    for (std::size_t index : indices) {
      bool const by_key = !is_multi && (index % 2 == 0);
      run_erase_key_copy_budget_case<Tree>(name, build, index, by_key);
    }
  }
}

void test_erase_bplus_strong_exception_safety()
{
  SECTION("erase: B+ repair/prebalance key-copy throw keeps tree and iterators intact");
  constexpr auto bp = btree_flavor::b_plus_tree;
  constexpr auto bm = btree_erase_underflow_action::borrow_or_merge;
  constexpr auto rm = btree_erase_underflow_action::redistribute_then_merge;
  constexpr auto bu = btree_rebalance_direction::bottom_up;
  constexpr auto td = btree_rebalance_direction::top_down;
  constexpr auto uq = btree_key_multiplicity::unique;
  constexpr auto mu = btree_key_multiplicity::multi;

  using set_base = btree_set_traits<throw_key>;
  {
    using Tree = engine<erase_test_traits<set_base, bp, bm, bu, uq>, 4>;
    auto build = [](Tree &t) { build_erase_bplus_fixture(t, { { 1 }, { 2 }, { 3, 4 } }); };
    run_erase_key_copy_budget_case<Tree>("bp bm bu empty-right borrow", build, 1, false);
    run_erase_key_copy_budget_case<Tree>("bp bm bu empty-right borrow key", build, 1, true);
  }
  {
    using Tree = engine<erase_test_traits<set_base, bp, bm, bu, uq>, 4>;
    auto build = [](Tree &t) { build_erase_bplus_fixture(t, { { 1 }, { 2 } }); };
    run_erase_key_copy_budget_case<Tree>("bp bm bu empty-left merge", build, 0, false);
  }
  {
    using Tree = engine<erase_test_traits<set_base, bp, rm, td, uq>, 6>;
    auto build = [](Tree &t) { build_erase_bplus_fixture(t, { { 1, 2 }, { 3, 4 }, { 5, 6 } }); };
    run_erase_key_copy_budget_case<Tree>("bp rm td 3->2 balance", build, 2, false);
    run_erase_key_copy_budget_case<Tree>("bp rm td 3->2 balance key", build, 2, true);
  }
  {
    using Tree = engine<erase_test_traits<set_base, bp, rm, td, mu>, 12>;
    auto build = [](Tree &t) {
      build_erase_bplus_fixture(t, { { 1, 2, 3, 4, 5 }, { 6, 7, 8, 9, 10 }, { 11, 12, 13, 14, 15 } });
    };
    run_erase_key_copy_budget_case<Tree>("bp rm td repeated borrow", build, 5, false);
  }

#define RUN_BP_THROW_MATRIX(U, D, M, I) \
  run_erase_bplus_copy_throw_matrix<erase_test_traits<set_base, bp, U, D, M>, 4>("bp n4 " #U #D #M)
#define RUN_BP_THROW_MATRIX6(U, D, M, I) \
  run_erase_bplus_copy_throw_matrix<erase_test_traits<set_base, bp, U, D, M>, 6>("bp n6 " #U #D #M)

  RUN_BP_THROW_MATRIX(bm, bu, uq, 1);
  RUN_BP_THROW_MATRIX(bm, bu, mu, 2);
  RUN_BP_THROW_MATRIX(bm, td, uq, 3);
  RUN_BP_THROW_MATRIX(bm, td, mu, 4);
  RUN_BP_THROW_MATRIX(rm, bu, uq, 5);
  RUN_BP_THROW_MATRIX(rm, bu, mu, 6);
  RUN_BP_THROW_MATRIX(rm, td, uq, 7);
  RUN_BP_THROW_MATRIX(rm, td, mu, 8);
  RUN_BP_THROW_MATRIX6(bm, bu, uq, 9);
  RUN_BP_THROW_MATRIX6(bm, bu, mu, 10);
  RUN_BP_THROW_MATRIX6(bm, td, uq, 11);
  RUN_BP_THROW_MATRIX6(bm, td, mu, 12);
  RUN_BP_THROW_MATRIX6(rm, bu, uq, 13);
  RUN_BP_THROW_MATRIX6(rm, bu, mu, 14);
  RUN_BP_THROW_MATRIX6(rm, td, uq, 15);
  RUN_BP_THROW_MATRIX6(rm, td, mu, 16);
#undef RUN_BP_THROW_MATRIX
#undef RUN_BP_THROW_MATRIX6
}

struct erase_stateful_alloc_stats
{
  static inline int cross_type_copies = 0;
  static inline int allocations       = 0;
  static inline int deallocations     = 0;

  static void reset() noexcept { cross_type_copies = allocations = deallocations = 0; }
};

template <class T>
struct erase_stateful_allocator
{
  using value_type = T;
  int state        = 0;

  erase_stateful_allocator() noexcept = default;
  explicit erase_stateful_allocator(int s) noexcept
      : state { s }
  {
  }
  erase_stateful_allocator(erase_stateful_allocator const &) noexcept = default;
  template <class U>
  erase_stateful_allocator(erase_stateful_allocator<U> const &other) noexcept
      : state { other.state }
  {
    ++erase_stateful_alloc_stats::cross_type_copies;
  }

  T *allocate(std::size_t n)
  {
    ++erase_stateful_alloc_stats::allocations;
    return static_cast<T *>(::operator new(n * sizeof(T)));
  }
  void deallocate(T *p, std::size_t) noexcept
  {
    ++erase_stateful_alloc_stats::deallocations;
    ::operator delete(p);
  }
  template <class U>
  struct rebind
  {
    using other = erase_stateful_allocator<U>;
  };
  template <class U>
  friend bool operator== (erase_stateful_allocator const &a, erase_stateful_allocator<U> const &b) noexcept
  {
    return a.state == b.state;
  }
};

void run_stateful_allocator_erase_case()
{
  using Tree   = btree<btree_set_traits<int>, 4, std::less<int>, erase_stateful_allocator<int>>;
  using Access = btree_detail::btree_access<Tree>;

  erase_stateful_alloc_stats::reset();
  {
    Tree t { erase_stateful_allocator<int>(42) };
    CHECK(t.get_allocator().state == 42);
    CHECK(erase_stateful_alloc_stats::cross_type_copies == 0);
    for (int i = 0; i < 48; ++i) CHECK(t.emplace((i * 13 + 7) % 97).second);
    CHECK_NOTHROW(Access::verify(t));
    CHECK(t.get_allocator().state == 42);
    CHECK(erase_stateful_alloc_stats::cross_type_copies > 0);

    for (int i = 0; i < 48; i += 2) {
      int const key = (i * 13 + 7) % 97;
      CHECK(t.erase(key) == 1);
    }
    CHECK(t.size() == 24);
    CHECK_NOTHROW(Access::verify(t));
    CHECK(t.get_allocator().state == 42);

    while (!t.empty()) (void) t.erase(t.begin());
    CHECK_NOTHROW(Access::verify(t));
    CHECK(t.get_allocator().state == 42);
  }
  CHECK(erase_stateful_alloc_stats::allocations == erase_stateful_alloc_stats::deallocations);
  CHECK(erase_stateful_alloc_stats::allocations >= 2);
}

// A fancy pointer carrying a non-reconstructible allocation tag ensures erase
// deallocates through the exact pointer returned by allocate().
template <class T>
struct erase_fancy_ptr
{
  using element_type    = T;
  using difference_type = std::ptrdiff_t;
  template <class U>
  using rebind = erase_fancy_ptr<U>;

  static constexpr std::uintptr_t allocation_tag = 0x5A11u;

  T *pointer = nullptr;
  std::uintptr_t tag = 0;

  erase_fancy_ptr() noexcept = default;
  erase_fancy_ptr(T *p, std::uintptr_t t) noexcept
      : pointer { p }
      , tag { t }
  {
  }
  template <class U>
  erase_fancy_ptr(erase_fancy_ptr<U> const &other) noexcept
      : pointer { other.pointer }
      , tag { other.tag }
  {
  }

  T *operator-> () const noexcept { return pointer; }
  T &operator* () const noexcept { return *pointer; }
  static erase_fancy_ptr pointer_to(T &ref) noexcept { return erase_fancy_ptr { std::addressof(ref), 0 }; }

  friend bool operator== (erase_fancy_ptr const &a, erase_fancy_ptr const &b) noexcept
  {
    return a.pointer == b.pointer;
  }
};

struct erase_fancy_stats
{
  static inline int allocations     = 0;
  static inline int deallocations   = 0;
  static inline int bad_deallocations = 0;

  static void reset() noexcept { allocations = deallocations = bad_deallocations = 0; }
};

template <class T>
struct erase_fancy_allocator
{
  using value_type = T;
  using pointer    = erase_fancy_ptr<T>;

  erase_fancy_allocator() noexcept = default;
  template <class U>
  erase_fancy_allocator(erase_fancy_allocator<U> const &) noexcept
  {
  }

  pointer allocate(std::size_t n)
  {
    ++erase_fancy_stats::allocations;
    return pointer { static_cast<T *>(::operator new(n * sizeof(T))), pointer::allocation_tag };
  }
  void deallocate(pointer p, std::size_t) noexcept
  {
    ++erase_fancy_stats::deallocations;
    if (p.tag != pointer::allocation_tag) ++erase_fancy_stats::bad_deallocations;
    ::operator delete(p.pointer);
  }
  template <class U>
  struct rebind
  {
    using other = erase_fancy_allocator<U>;
  };
  template <class U>
  friend bool operator== (erase_fancy_allocator const &, erase_fancy_allocator<U> const &) noexcept
  {
    return true;
  }
};

void run_fancy_pointer_erase_case()
{
  using Tree   = btree<btree_set_traits<int>, 4, std::less<int>, erase_fancy_allocator<int>>;
  using Access = btree_detail::btree_access<Tree>;

  erase_fancy_stats::reset();
  {
    Tree t;
    auto *root = Access::make_internal_node(t, nullptr, 0);
    auto *l0   = Access::make_leaf_node(t, root, 0);
    auto *l1   = Access::make_leaf_node(t, root, 1);
    Access::emplace_value(t, l0, 0, 1);
    Access::set_count(l0, 1);
    Access::emplace_value(t, l1, 0, 10);
    Access::set_count(l1, 1);
    Access::emplace_value(t, root, 0, 5);
    Access::set_count(root, 1);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 0, l0);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 1, l1);
    Access::set_tree(t, root, l0, l1, 3);
    CHECK_NOTHROW(Access::verify(t));
    CHECK(erase_fancy_stats::allocations == 3);

    CHECK(t.erase(5) == 1);
    CHECK(t.size() == 2);
    CHECK(t.count(1) == 1 && t.count(10) == 1);
    CHECK_NOTHROW(Access::verify(t));
    CHECK(erase_fancy_stats::allocations == 3);
    CHECK(erase_fancy_stats::deallocations == 2);
    CHECK(erase_fancy_stats::bad_deallocations == 0);
  }
  CHECK(erase_fancy_stats::allocations == erase_fancy_stats::deallocations);
  CHECK(erase_fancy_stats::bad_deallocations == 0);
}

void test_erase_allocator_and_exceptions()
{
  SECTION("erase: allocator lifecycle, fancy/stateful allocators, key-copy throw boundary");

  using map_traits = btree_map_traits<int, int>;
  constexpr auto bt = btree_flavor::b_tree;
  constexpr auto bp = btree_flavor::b_plus_tree;
  constexpr auto bm = btree_erase_underflow_action::borrow_or_merge;
  constexpr auto rm = btree_erase_underflow_action::redistribute_then_merge;
  constexpr auto bu = btree_rebalance_direction::bottom_up;
  constexpr auto td = btree_rebalance_direction::top_down;
  constexpr auto uq = btree_key_multiplicity::unique;
  constexpr auto mu = btree_key_multiplicity::multi;

  run_erase_allocator_case<erase_test_traits<map_traits, bt, bm, bu, uq>, 4>("bt bm bu");
  run_erase_allocator_case<erase_test_traits<map_traits, bt, bm, td, uq>, 4>("bt bm td");
  run_erase_allocator_case<erase_test_traits<map_traits, bt, rm, bu, uq>, 4>("bt rm bu");
  run_erase_allocator_case<erase_test_traits<map_traits, bt, rm, td, uq>, 4>("bt rm td");
  run_erase_allocator_case<erase_test_traits<map_traits, bp, bm, bu, uq>, 4>("bp bm bu");
  run_erase_allocator_case<erase_test_traits<map_traits, bp, bm, td, uq>, 4>("bp bm td");
  run_erase_allocator_case<erase_test_traits<map_traits, bp, rm, bu, uq>, 4>("bp rm bu");
  run_erase_allocator_case<erase_test_traits<map_traits, bp, rm, td, uq>, 4>("bp rm td");
  run_erase_allocator_case<erase_test_traits<map_traits, bt, bm, td, mu>, 4>("bt bm td multi");
  run_erase_allocator_case<erase_test_traits<map_traits, bp, rm, td, mu>, 4>("bp rm td multi");

  run_stateful_allocator_erase_case();
  run_fancy_pointer_erase_case();

  using throw_traits = erase_test_traits<btree_set_traits<throw_key>, bp, bm, bu, uq>;
  run_erase_key_copy_throw_case<throw_traits, 4>("bp key-copy throw");
}

template <class Tree, class It>
constexpr int constexpr_erase_key(It const &it)
{
  if constexpr (Tree::traits_type::is_map) return it->first;
  else return *it;
}

template <btree_traits Traits>
consteval bool constexpr_erase_smoke()
{
  using Tree = btree<Traits, 4>;
  constexpr bool is_map = Traits::is_map;
  Tree t;
  for (int i = 0; i < 24; ++i) {
    int const key = (i * 7 + 3) % 13;
    if constexpr (is_map) (void) t.emplace(key, i);
    else (void) t.emplace(key);
  }

  auto const expected = t.count(5);
  if (t.erase(5) != expected || t.count(5) != 0) return false;

  if (t.size() >= 5) {
    auto first = t.begin();
    auto last  = first;
    for (int i = 0; i < 4; ++i) ++last;
    int const next_key = constexpr_erase_key<Tree>(last);
    auto ret           = t.erase(first, last);
    if (ret == t.end()) return false;
    if (constexpr_erase_key<Tree>(ret) != next_key) return false;
  }

  if (!t.empty()) {
    auto first = t.begin();
    auto next  = first;
    ++next;
    bool const had_next = next != t.end();
    int const next_key  = had_next ? constexpr_erase_key<Tree>(next) : -1;
    auto ret            = t.erase(first);
    if (had_next) {
      if (ret == t.end()) return false;
      if (constexpr_erase_key<Tree>(ret) != next_key) return false;
    } else if (ret != t.end()) {
      return false;
    }
  }

  while (!t.empty()) (void) t.erase(t.cbegin());
  return t.empty() && t.size() == 0 && t.begin() == t.cend();
}

static_assert(constexpr_erase_smoke<btree_set_traits<int>>());
static_assert(constexpr_erase_smoke<bplus_tree_set_traits<int>>());
static_assert(constexpr_erase_smoke<btree_multiset_traits<int>>());
static_assert(constexpr_erase_smoke<bplus_tree_multiset_traits<int>>());
static_assert(constexpr_erase_smoke<btree_map_traits<int, int>>());
static_assert(constexpr_erase_smoke<bplus_tree_map_traits<int, int>>());
static_assert(constexpr_erase_smoke<erase_test_traits<btree_map_traits<int, int>,
                                                      btree_flavor::b_tree,
                                                      btree_erase_underflow_action::redistribute_then_merge,
                                                      btree_rebalance_direction::top_down,
                                                      btree_key_multiplicity::multi>>());
static_assert(constexpr_erase_smoke<erase_test_traits<bplus_tree_map_traits<int, int>,
                                                      btree_flavor::b_plus_tree,
                                                      btree_erase_underflow_action::redistribute_then_merge,
                                                      btree_rebalance_direction::top_down,
                                                      btree_key_multiplicity::multi>>());

void test_erase_constexpr()
{
  SECTION("erase: constexpr");
  CHECK(true);
}

// -----------------------------------------------------------------------------
// Copy/move construction, assignment, swap, and allocator propagation.
// -----------------------------------------------------------------------------

struct copy_move_alloc_state
{
  static inline std::map<void const *, int> owners {};
  static inline int bad_deallocs = 0;
  static inline int live_blocks  = 0;

  static void reset() noexcept
  {
    owners.clear();
    bad_deallocs = 0;
    live_blocks  = 0;
  }
};

template <class T, bool Pocca, bool Pocma, bool Pocs, bool AlwaysEqual>
struct copy_move_test_allocator
{
  using value_type = T;
  using propagate_on_container_copy_assignment = std::bool_constant<Pocca>;
  using propagate_on_container_move_assignment = std::bool_constant<Pocma>;
  using propagate_on_container_swap            = std::bool_constant<Pocs>;
  using is_always_equal                        = std::bool_constant<AlwaysEqual>;

  int id = 0;

  copy_move_test_allocator() noexcept = default;
  explicit copy_move_test_allocator(int alloc_id) noexcept
      : id { alloc_id }
  {
  }
  template <class U>
  copy_move_test_allocator(copy_move_test_allocator<U, Pocca, Pocma, Pocs, AlwaysEqual> const &other) noexcept
      : id { other.id }
  {
  }

  template <class U>
  struct rebind
  {
    using other = copy_move_test_allocator<U, Pocca, Pocma, Pocs, AlwaysEqual>;
  };

  T *allocate(std::size_t n)
  {
    T *ptr = std::allocator<T> {}.allocate(n);
    copy_move_alloc_state::owners.emplace(static_cast<void const *>(ptr), id);
    ++copy_move_alloc_state::live_blocks;
    return ptr;
  }

  void deallocate(T *ptr, std::size_t n) noexcept
  {
    auto const it = copy_move_alloc_state::owners.find(static_cast<void const *>(ptr));
    if (it == copy_move_alloc_state::owners.end()) {
      ++copy_move_alloc_state::bad_deallocs;
    } else {
      if constexpr (!AlwaysEqual) {
        if (it->second != id) ++copy_move_alloc_state::bad_deallocs;
      }
      copy_move_alloc_state::owners.erase(it);
      --copy_move_alloc_state::live_blocks;
    }
    std::allocator<T> {}.deallocate(ptr, n);
  }

  bool operator== (copy_move_test_allocator const &other) const noexcept
  {
    if constexpr (AlwaysEqual) return true;
    return id == other.id;
  }
};

struct soccc_alloc_stats
{
  static inline int calls = 0;
  static void reset() noexcept { calls = 0; }
};

template <class T>
struct soccc_test_allocator
{
  using value_type = T;

  int id = 0;

  soccc_test_allocator() noexcept = default;
  explicit soccc_test_allocator(int alloc_id) noexcept
      : id { alloc_id }
  {
  }
  template <class U>
  soccc_test_allocator(soccc_test_allocator<U> const &other) noexcept
      : id { other.id }
  {
  }

  soccc_test_allocator select_on_container_copy_construction() const noexcept
  {
    ++soccc_alloc_stats::calls;
    return soccc_test_allocator { id + 100 };
  }

  template <class U>
  struct rebind
  {
    using other = soccc_test_allocator<U>;
  };

  T *allocate(std::size_t n) { return std::allocator<T> {}.allocate(n); }
  void deallocate(T *ptr, std::size_t n) noexcept { std::allocator<T> {}.deallocate(ptr, n); }

  bool operator== (soccc_test_allocator const &other) const noexcept { return id == other.id; }
};

struct throwing_move_less
{
  bool operator() (int lhs, int rhs) const noexcept { return lhs < rhs; }

  throwing_move_less() noexcept = default;
  throwing_move_less(throwing_move_less const &) noexcept = default;
  throwing_move_less(throwing_move_less &&) noexcept(false) {}
  throwing_move_less &operator= (throwing_move_less const &) noexcept = default;
  throwing_move_less &operator= (throwing_move_less &&) noexcept(false) { return *this; }
};

using noexcept_move_tree = btree<btree_set_traits<int>, 4, std::less<int>, std::allocator<int>>;
using stateful_copy_move_tree = btree<btree_set_traits<int>, 4, std::less<int>, soccc_test_allocator<int>>;
using throwing_compare_tree = btree<btree_set_traits<int>, 4, throwing_move_less, std::allocator<int>>;

static_assert(std::is_copy_constructible_v<noexcept_move_tree>);
static_assert(std::is_copy_assignable_v<noexcept_move_tree>);
static_assert(std::is_move_constructible_v<noexcept_move_tree>);
static_assert(std::is_move_assignable_v<noexcept_move_tree>);
static_assert(std::is_nothrow_move_constructible_v<noexcept_move_tree>);
static_assert(noexcept(std::declval<noexcept_move_tree &>() = std::declval<noexcept_move_tree &&>()));
static_assert(noexcept(std::declval<noexcept_move_tree &>().swap(std::declval<noexcept_move_tree &>())));
static_assert(!noexcept(std::declval<stateful_copy_move_tree &>() = std::declval<stateful_copy_move_tree &&>()));
static_assert(!noexcept(std::declval<stateful_copy_move_tree &>().swap(std::declval<stateful_copy_move_tree &>())));
static_assert(!std::is_nothrow_move_constructible_v<throwing_compare_tree>);
static_assert(!noexcept(std::declval<throwing_compare_tree &>() = std::declval<throwing_compare_tree &&>()));
static_assert(!noexcept(std::declval<throwing_compare_tree &>().swap(std::declval<throwing_compare_tree &>())));

template <class Container>
void check_ilist_assignment(std::initializer_list<typename Container::value_type> ilist, std::size_t expected_size)
{
  static_assert(std::is_same_v<decltype(std::declval<Container &>() =
                                        std::declval<std::initializer_list<typename Container::value_type>>()),
                               Container &>);
  Container c;
  c = ilist;
  CHECK(c.size() == expected_size);
  CHECK_NOTHROW(verify_tree(c));
  for (auto const &value : ilist) {
    if constexpr (Container::traits_type::is_map) CHECK(c.contains(value.first));
    else CHECK(c.contains(value));
  }
  c = std::initializer_list<typename Container::value_type> {};
  CHECK(c.empty());
  CHECK_NOTHROW(verify_tree(c));
  c = ilist;
  CHECK(c.size() == expected_size);
}

void test_copy_move_api_and_ilist()
{
  SECTION("copy/move: API, SOCCC, and initializer_list assignment");

  soccc_alloc_stats::reset();
  {
    using tree_t = btree<btree_set_traits<int>, 4, std::less<int>, soccc_test_allocator<int>>;
    tree_t a { soccc_test_allocator<int> { 10 } };
    (void) a.insert({ 1, 2, 3 });
    tree_t b { a };
    CHECK(soccc_alloc_stats::calls == 1);
    CHECK(b.get_allocator().id == 110);
    CHECK(collect_keys(b) == collect_keys(a));
    tree_t c { a, soccc_test_allocator<int> { 20 } };
    CHECK(soccc_alloc_stats::calls == 1);
    CHECK(c.get_allocator().id == 20);
    CHECK(collect_keys(c) == collect_keys(a));
    CHECK_NOTHROW(verify_tree(c));
  }

  // A facade copy constructor must also apply SOCCC exactly once.
  soccc_alloc_stats::reset();
  {
    using set_t = btree_set<int, 4, std::less<int>, soccc_test_allocator<int>>;
    set_t a { soccc_test_allocator<int> { 30 } };
    (void) a.insert({ 1, 2, 3 });
    set_t b { a };
    CHECK(soccc_alloc_stats::calls == 1);
    CHECK(b.get_allocator().id == 130);
    CHECK(collect_keys(b) == collect_keys(a));
  }

  // Base engine initializer_list assignment.
  {
    set_engine s;
    (void) s.insert(99);
    s = { 3, 1, 2, 3 };
    CHECK(collect_keys(s) == std::vector<int>({ 1, 2, 3 }));
    CHECK_NOTHROW(verify_tree(s));

    bpset_engine bs;
    (void) bs.insert(99);
    bs = { 4, 2, 5 };
    CHECK(collect_keys(bs) == std::vector<int>({ 2, 4, 5 }));

    map_engine m;
    (void) m.emplace(99, 990);
    m = { { 1, 10 }, { 2, 20 } };
    CHECK(m.size() == 2);
    CHECK(m.find(1) != m.end() && m.find(1)->second == 10);
    CHECK(m.find(2) != m.end() && m.find(2)->second == 20);
    CHECK_NOTHROW(verify_tree(m));
  }

  // Base initializer_list assignment preserves the existing allocator.
  {
    using alloc_t = copy_move_test_allocator<int, false, false, false, false>;
    using tree_t  = btree<btree_set_traits<int>, 4, std::less<int>, alloc_t>;
    copy_move_alloc_state::reset();
    {
      tree_t t { alloc_t { 7 } };
      (void) t.insert(99);
      t = { 4, 1, 3 };
      CHECK(t.get_allocator().id == 7);
      CHECK(collect_keys(t) == std::vector<int>({ 1, 3, 4 }));
      CHECK_NOTHROW(verify_tree(t));
    }
    CHECK(copy_move_alloc_state::bad_deallocs == 0);
    CHECK(copy_move_alloc_state::live_blocks == 0);
  }

  // Every facade exposes the standard initializer_list assignment surface.
  check_ilist_assignment<btree_set<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<btree_multiset<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<btree_map<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<btree_multimap<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<bplus_tree_set<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<bplus_tree_multiset<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<bplus_tree_map<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<bplus_tree_multimap<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<bstar_tree_set<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<bstar_tree_multiset<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<bstar_tree_map<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<bstar_tree_multimap<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<bstarplus_tree_set<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<bstarplus_tree_multiset<int, 4>>({ 3, 1, 2 }, 3);
  check_ilist_assignment<bstarplus_tree_map<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
  check_ilist_assignment<bstarplus_tree_multimap<int, int, 4>>({ { 1, 10 }, { 2, 20 } }, 2);
}

template <class Traits, bool Pocca, bool Pocma, bool Pocs, bool AlwaysEqual>
void run_copy_move_allocator_case()
{
  using alloc_t = copy_move_test_allocator<int, Pocca, Pocma, Pocs, AlwaysEqual>;
  using tree_t  = btree<Traits, 4, std::less<int>, alloc_t>;

  auto make_tree = [](int alloc_id, int count) {
    tree_t t { alloc_t { alloc_id } };
    for (int i = 0; i < count; ++i) t.insert((i * 37 + 11) % 101);
    return t;
  };

  copy_move_alloc_state::reset();
  {
    // Copy construct: SOCCC copies this allocator, so the id is preserved.
    {
      tree_t a = make_tree(10, 60);
      auto const expected = collect_keys(a);
      tree_t b { a };
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 10);
      CHECK(collect_keys(a) == expected);
      CHECK_NOTHROW(verify_tree(b));
      CHECK_NOTHROW(verify_tree(a));
    }
    // Copy construct with an explicit allocator.
    {
      tree_t a = make_tree(11, 60);
      auto const expected = collect_keys(a);
      tree_t b { a, alloc_t { 12 } };
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 12);
      CHECK_NOTHROW(verify_tree(b));
    }
    // Move construct: always steals nodes and moves the allocator.
    {
      tree_t a = make_tree(13, 60);
      auto const expected = collect_keys(a);
      tree_t b { std::move(a) };
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 13);
      CHECK(a.empty());
      CHECK_NOTHROW(verify_tree(b));
    }
    // Move construct with an equal allocator: steal path.
    {
      tree_t a = make_tree(14, 60);
      auto const expected = collect_keys(a);
      tree_t b { std::move(a), alloc_t { 14 } };
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 14);
      CHECK(a.empty());
      CHECK_NOTHROW(verify_tree(b));
    }
    // Move construct with an unequal allocator: element-wise move path.
    {
      tree_t a = make_tree(15, 60);
      auto const expected = collect_keys(a);
      tree_t b { std::move(a), alloc_t { 16 } };
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 16);
      CHECK(a.empty());
      CHECK_NOTHROW(verify_tree(b));
    }
    // Copy assign with equal allocators.
    {
      tree_t a = make_tree(20, 60);
      tree_t b = make_tree(20, 20);
      auto const expected = collect_keys(a);
      b = a;
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 20);
      CHECK_NOTHROW(verify_tree(b));
    }
    // Copy assign with unequal allocators: only POCCA replaces b's allocator.
    {
      tree_t a = make_tree(21, 60);
      tree_t b = make_tree(22, 20);
      auto const expected = collect_keys(a);
      b = a;
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == (Pocca ? 21 : 22));
      CHECK_NOTHROW(verify_tree(b));
    }
    // Self copy assign.
    {
      tree_t a = make_tree(23, 30);
      auto const expected = collect_keys(a);
      tree_t &alias = a;
      a = alias;
      CHECK(collect_keys(a) == expected);
      CHECK_NOTHROW(verify_tree(a));
    }
    // Move assign with equal allocators.
    {
      tree_t a = make_tree(30, 60);
      auto const expected = collect_keys(a);
      tree_t b = make_tree(30, 20);
      b = std::move(a);
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == 30);
      CHECK(a.empty());
      CHECK_NOTHROW(verify_tree(b));
      CHECK_NOTHROW(verify_tree(a));
    }
    // Move assign with unequal allocators: only POCMA replaces b's allocator.
    {
      tree_t a = make_tree(31, 60);
      auto const expected = collect_keys(a);
      tree_t b = make_tree(32, 20);
      b = std::move(a);
      CHECK(collect_keys(b) == expected);
      CHECK(b.get_allocator().id == (Pocma ? 31 : 32));
      CHECK(a.empty());
      CHECK_NOTHROW(verify_tree(b));
      CHECK_NOTHROW(verify_tree(a));
    }
    // Self move assign.
    {
      tree_t a = make_tree(33, 30);
      auto const expected = collect_keys(a);
      tree_t &alias = a;
      a = std::move(alias);
      CHECK(collect_keys(a) == expected);
      CHECK_NOTHROW(verify_tree(a));
    }
    // Swap: POPS false requires equal allocators, POPS true exchanges them.
    {
      tree_t a = make_tree(40, 60);
      tree_t b = make_tree(Pocs ? 41 : 40, 25);
      auto const expected_a = collect_keys(a);
      auto const expected_b = collect_keys(b);
      a.swap(b);
      CHECK(collect_keys(a) == expected_b);
      CHECK(collect_keys(b) == expected_a);
      CHECK(a.get_allocator().id == (Pocs ? 41 : 40));
      CHECK(b.get_allocator().id == 40);
      CHECK_NOTHROW(verify_tree(a));
      CHECK_NOTHROW(verify_tree(b));
      a.swap(a);
      CHECK(collect_keys(a) == expected_b);
    }
    // Empty containers.
    {
      tree_t a { alloc_t { 50 } };
      tree_t b { std::move(a) };
      CHECK(b.empty());
      tree_t c { std::move(a), alloc_t { 51 } };
      CHECK(c.empty());
      tree_t d { alloc_t { 52 } };
      (void) d.insert(1);
      d = std::move(c);
      CHECK(d.empty());
      CHECK(d.get_allocator().id == (Pocma ? 51 : 52));
      CHECK_NOTHROW(verify_tree(d));
    }
  }
  CHECK(copy_move_alloc_state::bad_deallocs == 0);
  CHECK(copy_move_alloc_state::live_blocks == 0);
}

void test_copy_move_allocator_propagation()
{
  SECTION("copy/move: allocator propagation matrix");

  using bt  = btree_set_traits<int>;
  using bpt = bplus_tree_set_traits<int>;

  run_copy_move_allocator_case<bt, false, false, false, false>();
  run_copy_move_allocator_case<bt, true, true, true, false>();
  run_copy_move_allocator_case<bt, false, true, false, false>();
  run_copy_move_allocator_case<bt, true, false, true, false>();
  run_copy_move_allocator_case<bt, false, false, false, true>();
  run_copy_move_allocator_case<bt, true, true, true, true>();

  run_copy_move_allocator_case<bpt, false, false, false, false>();
  run_copy_move_allocator_case<bpt, true, true, true, false>();
  run_copy_move_allocator_case<bpt, false, true, false, false>();
  run_copy_move_allocator_case<bpt, true, false, true, false>();
  run_copy_move_allocator_case<bpt, false, false, false, true>();
  run_copy_move_allocator_case<bpt, true, true, true, true>();
}

struct throw_value_stats
{
  static inline int live          = 0;
  static inline int copies        = 0;
  static inline int moves         = 0;
  static inline int throw_on_copy = -1;
  static inline int throw_on_move = -1;

  static void reset() noexcept
  {
    live = copies = moves = 0;
    throw_on_copy = throw_on_move = -1;
  }
};

struct copy_throw_value
{
  int value = 0;

  copy_throw_value() { ++throw_value_stats::live; }
  explicit copy_throw_value(int v)
      : value { v }
  {
    ++throw_value_stats::live;
  }

  copy_throw_value(copy_throw_value const &other)
      : value { other.value }
  {
    if (throw_value_stats::throw_on_copy >= 0 && throw_value_stats::copies == throw_value_stats::throw_on_copy) {
      ++throw_value_stats::copies;
      throw_value_stats::throw_on_copy = -1;
      throw std::runtime_error("copy_throw_value");
    }
    ++throw_value_stats::copies;
    ++throw_value_stats::live;
  }

  copy_throw_value(copy_throw_value &&other) noexcept
      : value { other.value }
  {
    ++throw_value_stats::live;
  }

  copy_throw_value &operator= (copy_throw_value const &) = default;
  copy_throw_value &operator= (copy_throw_value &&) = default;
  ~copy_throw_value() { --throw_value_stats::live; }

  friend bool operator< (copy_throw_value const &lhs, copy_throw_value const &rhs) noexcept
  {
    return lhs.value < rhs.value;
  }
};

struct move_throw_value
{
  int value = 0;

  move_throw_value() { ++throw_value_stats::live; }
  explicit move_throw_value(int v)
      : value { v }
  {
    ++throw_value_stats::live;
  }

  move_throw_value(move_throw_value const &other) noexcept
      : value { other.value }
  {
    ++throw_value_stats::live;
  }

  move_throw_value(move_throw_value &&other)
      : value { other.value }
  {
    if (throw_value_stats::throw_on_move >= 0 && throw_value_stats::moves == throw_value_stats::throw_on_move) {
      ++throw_value_stats::moves;
      throw_value_stats::throw_on_move = -1;
      throw std::runtime_error("move_throw_value");
    }
    ++throw_value_stats::moves;
    ++throw_value_stats::live;
  }

  move_throw_value &operator= (move_throw_value const &) = default;
  move_throw_value &operator= (move_throw_value &&) = default;
  ~move_throw_value() { --throw_value_stats::live; }

  friend bool operator< (move_throw_value const &lhs, move_throw_value const &rhs) noexcept
  {
    return lhs.value < rhs.value;
  }
};

template <class Traits, bool Pocca, bool Pocma, bool Pocs, bool AlwaysEqual>
void run_copy_throw_case()
{
  using alloc_t = copy_move_test_allocator<typename Traits::value_type, Pocca, Pocma, Pocs, AlwaysEqual>;
  using tree_t  = btree<Traits, 4, std::less<typename Traits::key_type>, alloc_t>;

  auto make_tree = [](int alloc_id, int count) {
    tree_t t { alloc_t { alloc_id } };
    for (int i = 0; i < count; ++i) (void) t.emplace(copy_throw_value { i * 3 + 1 });
    return t;
  };
  auto keys_of = [](tree_t const &t) {
    std::vector<int> keys;
    for (auto const &value : t) keys.push_back(value.value);
    return keys;
  };

  copy_move_alloc_state::reset();
  throw_value_stats::reset();

  // Copy construction failure leaves the source intact and cleans the partial copy.
  {
    tree_t source = make_tree(1, 48);
    auto const expected = keys_of(source);
    int const base_live = throw_value_stats::live;
    for (int k : { 0, 1, 5, 17, 40 }) {
      throw_value_stats::copies = 0;
      throw_value_stats::throw_on_copy = k;
      bool threw = false;
      try {
        tree_t copy { source };
        (void) copy;
      } catch (std::runtime_error const &) {
        threw = true;
      }
      throw_value_stats::throw_on_copy = -1;
      CHECK(threw);
      CHECK(throw_value_stats::live == base_live);
      CHECK(keys_of(source) == expected);
      CHECK_NOTHROW(verify_tree(source));
    }
    throw_value_stats::copies = 0;
    {
      tree_t copy { source };
      CHECK(keys_of(copy) == expected);
      CHECK_NOTHROW(verify_tree(copy));
    }
    CHECK(throw_value_stats::live == base_live);
  }
  CHECK(throw_value_stats::live == 0);

  // Copy assignment failure constructs the temporary first, so the destination is untouched.
  {
    tree_t source = make_tree(1, 48);
    tree_t dest   = make_tree(2, 20);
    auto const source_keys = keys_of(source);
    auto const dest_keys   = keys_of(dest);
    int const base_live = throw_value_stats::live;
    for (int k : { 0, 7, 25, 47 }) {
      throw_value_stats::copies = 0;
      throw_value_stats::throw_on_copy = k;
      bool threw = false;
      try {
        dest = source;
      } catch (std::runtime_error const &) {
        threw = true;
      }
      throw_value_stats::throw_on_copy = -1;
      CHECK(threw);
      CHECK(throw_value_stats::live == base_live);
      CHECK(keys_of(source) == source_keys);
      CHECK(keys_of(dest) == dest_keys);
      CHECK_NOTHROW(verify_tree(dest));
    }
    throw_value_stats::copies = 0;
    dest = source;
    CHECK(keys_of(dest) == source_keys);
    CHECK_NOTHROW(verify_tree(dest));
  }
  CHECK(throw_value_stats::live == 0);

  CHECK(copy_move_alloc_state::bad_deallocs == 0);
  CHECK(copy_move_alloc_state::live_blocks == 0);
}

template <class Traits>
void run_move_throw_case()
{
  using alloc_t = copy_move_test_allocator<typename Traits::value_type, false, false, false, false>;
  using tree_t  = btree<Traits, 4, std::less<typename Traits::key_type>, alloc_t>;

  auto make_tree = [](int alloc_id, int count) {
    tree_t t { alloc_t { alloc_id } };
    for (int i = 0; i < count; ++i) (void) t.emplace(move_throw_value { i * 3 + 1 });
    return t;
  };
  auto keys_of = [](tree_t const &t) {
    std::vector<int> keys;
    for (auto const &value : t) keys.push_back(value.value);
    return keys;
  };

  copy_move_alloc_state::reset();
  throw_value_stats::reset();

  // Move construction with an unequal allocator moves element-wise; a throwing
  // move cleans both the partial destination and the cleared source.
  for (int k : { 0, 1, 5, 17, 40 }) {
    tree_t source = make_tree(1, 48);
    throw_value_stats::moves = 0;
    throw_value_stats::throw_on_move = k;
    bool threw = false;
    try {
      tree_t dest { std::move(source), alloc_t { 2 } };
      (void) dest;
    } catch (std::runtime_error const &) {
      threw = true;
    }
    throw_value_stats::throw_on_move = -1;
    CHECK(threw);
    CHECK(throw_value_stats::live == 0);
    CHECK(source.empty());
    CHECK_NOTHROW(verify_tree(source));
  }
  {
    tree_t source = make_tree(1, 48);
    auto const expected = keys_of(source);
    tree_t dest { std::move(source), alloc_t { 2 } };
    CHECK(keys_of(dest) == expected);
    CHECK(source.empty());
    CHECK(dest.get_allocator().id == 2);
    CHECK_NOTHROW(verify_tree(dest));
  }
  CHECK(throw_value_stats::live == 0);

  // An equal allocator steals the node graph without invoking any element move.
  {
    tree_t source = make_tree(1, 48);
    auto const expected = keys_of(source);
    throw_value_stats::moves = 0;
    throw_value_stats::throw_on_move = 0;
    bool threw = false;
    try {
      tree_t dest { std::move(source), alloc_t { 1 } };
      CHECK(keys_of(dest) == expected);
      CHECK(source.empty());
      CHECK_NOTHROW(verify_tree(dest));
    } catch (...) {
      threw = true;
    }
    throw_value_stats::throw_on_move = -1;
    CHECK(!threw);
    CHECK(throw_value_stats::moves == 0);
  }
  CHECK(throw_value_stats::live == 0);

  // Move assignment with an unequal allocator: failure leaves the destination intact.
  for (int k : { 0, 1, 7, 23, 44 }) {
    tree_t source = make_tree(1, 48);
    int const source_live = throw_value_stats::live;
    tree_t dest = make_tree(2, 20);
    int const total_live = throw_value_stats::live;
    auto const dest_keys = keys_of(dest);
    throw_value_stats::moves = 0;
    throw_value_stats::throw_on_move = k;
    bool threw = false;
    try {
      dest = std::move(source);
    } catch (std::runtime_error const &) {
      threw = true;
    }
    throw_value_stats::throw_on_move = -1;
    CHECK(threw);
    CHECK(throw_value_stats::live == total_live - source_live);
    CHECK(source.empty());
    CHECK(keys_of(dest) == dest_keys);
    CHECK_NOTHROW(verify_tree(dest));
    CHECK_NOTHROW(verify_tree(source));
  }
  {
    tree_t source = make_tree(1, 48);
    tree_t dest   = make_tree(2, 20);
    auto const expected = keys_of(source);
    dest = std::move(source);
    CHECK(keys_of(dest) == expected);
    CHECK(source.empty());
    CHECK(dest.get_allocator().id == 2);
    CHECK_NOTHROW(verify_tree(dest));
  }
  CHECK(throw_value_stats::live == 0);

  CHECK(copy_move_alloc_state::bad_deallocs == 0);
  CHECK(copy_move_alloc_state::live_blocks == 0);
}

void test_copy_move_exception_safety()
{
  SECTION("copy/move: exception safety and allocator cleanup");

  run_copy_throw_case<btree_set_traits<copy_throw_value>, false, false, false, false>();
  run_copy_throw_case<btree_set_traits<copy_throw_value>, true, true, true, false>();
  run_copy_throw_case<bplus_tree_set_traits<copy_throw_value>, false, false, false, false>();

  run_move_throw_case<btree_set_traits<move_throw_value>>();
  run_move_throw_case<bplus_tree_set_traits<move_throw_value>>();

  // POCMA move assignment steals nodes without moving elements even with unequal ids.
  {
    using traits  = btree_set_traits<move_throw_value>;
    using alloc_t = copy_move_test_allocator<move_throw_value, false, true, false, false>;
    using tree_t  = btree<traits, 4, std::less<move_throw_value>, alloc_t>;
    copy_move_alloc_state::reset();
    throw_value_stats::reset();
    {
      tree_t source { alloc_t { 1 } };
      for (int i = 0; i < 30; ++i) (void) source.emplace(move_throw_value { i });
      tree_t dest { alloc_t { 2 } };
      (void) dest.emplace(move_throw_value { 100 });
      int const live_before = throw_value_stats::live;
      throw_value_stats::moves = 0;
      throw_value_stats::throw_on_move = 0;
      bool threw = false;
      try {
        dest = std::move(source);
        CHECK(dest.get_allocator().id == 1);
        CHECK(dest.size() == 30);
        CHECK(source.empty());
        CHECK_NOTHROW(verify_tree(dest));
      } catch (...) {
        threw = true;
      }
      throw_value_stats::throw_on_move = -1;
      CHECK(!threw);
      CHECK(throw_value_stats::moves == 0);
      CHECK(throw_value_stats::live == live_before - 1);
    }
    CHECK(throw_value_stats::live == 0);
    CHECK(copy_move_alloc_state::bad_deallocs == 0);
    CHECK(copy_move_alloc_state::live_blocks == 0);
  }
}

void test_copy_move_flat_move_only_key()
{
  SECTION("copy/move: flat map with move-only key and unequal allocator");

  using traits  = btree_map_traits<move_only_key, int, btree_map_value_type_kind::std_flat_map>;
  using alloc_t = copy_move_test_allocator<std::pair<move_only_key, int>, false, false, false, false>;
  using tree_t  = btree<traits, 4, std::less<move_only_key>, alloc_t>;

  copy_move_alloc_state::reset();
  {
    tree_t source { alloc_t { 1 } };
    for (int i = 0; i < 40; ++i) (void) source.emplace(move_only_key(i * 2), i);

    tree_t moved { std::move(source), alloc_t { 2 } };
    CHECK(source.empty());
    CHECK(moved.size() == 40);
    CHECK(moved.get_allocator().id == 2);
    int count = 0;
    int sum   = 0;
    for (auto entry : moved) {
      ++count;
      sum += entry.second;
    }
    CHECK(count == 40);
    CHECK(sum == 39 * 40 / 2);
    CHECK_NOTHROW(verify_tree(moved));

    tree_t assigned { alloc_t { 3 } };
    (void) assigned.emplace(move_only_key(100), 1);
    assigned = std::move(moved);
    CHECK(moved.empty());
    CHECK(assigned.size() == 40);
    CHECK(assigned.get_allocator().id == 3);
    CHECK_NOTHROW(verify_tree(assigned));
  }
  CHECK(copy_move_alloc_state::bad_deallocs == 0);
  CHECK(copy_move_alloc_state::live_blocks == 0);
}

template <class Container>
consteval bool facade_default_special_members_are_noexcept()
{
  static_assert(std::is_default_constructible_v<Container>);
  static_assert(std::is_copy_constructible_v<Container>);
  static_assert(std::is_copy_assignable_v<Container>);
  static_assert(std::is_move_constructible_v<Container>);
  static_assert(std::is_move_assignable_v<Container>);
  static_assert(std::is_nothrow_move_constructible_v<Container>);
  static_assert(std::is_nothrow_move_assignable_v<Container>);
  static_assert(noexcept(std::declval<Container &>().swap(std::declval<Container &>())));
  return true;
}

template <class Container>
void run_facade_inherited_constructor_case()
{
  using traits     = typename Container::traits_type;
  using alloc_type = typename Container::allocator_type;
  using value_type = typename Container::value_type;

  static_assert(std::is_constructible_v<Container, std::less<int>>);
  static_assert(!std::is_convertible_v<std::less<int>, Container>);
  static_assert(std::is_constructible_v<Container, alloc_type>);
  static_assert(!std::is_convertible_v<alloc_type, Container>);
  using value_iterator = typename std::vector<value_type>::iterator;
  static_assert(std::is_constructible_v<Container, Container const &, alloc_type const &>);
  static_assert(std::is_constructible_v<Container, Container &&, alloc_type const &>);
  static_assert(std::is_constructible_v<Container, value_iterator, value_iterator>);
  static_assert(std::is_constructible_v<Container, std::initializer_list<value_type>>);

  std::vector<value_type> source;
  for (int key : { 5, 1, 4, 2, 3 }) source.push_back(make_value<Container>(key));
  auto const expected = std::vector<int> { 1, 2, 3, 4, 5 };

  copy_move_alloc_state::reset();
  {
    Container a { alloc_type { 1 } };
    (void) a.insert(source.begin(), source.end());
    CHECK(collect_keys(a) == expected);
    CHECK(a.get_allocator().id == 1);
    CHECK_NOTHROW(verify_tree(a));

    Container b { a };
    CHECK(collect_keys(a) == expected);
    CHECK(collect_keys(b) == expected);
    CHECK(b.get_allocator().id == 1);
    CHECK_NOTHROW(verify_tree(a));
    CHECK_NOTHROW(verify_tree(b));

    Container c { a, alloc_type { 2 } };
    CHECK(collect_keys(c) == expected);
    CHECK(c.get_allocator().id == 2);
    CHECK_NOTHROW(verify_tree(c));

    Container d { std::move(c) };
    CHECK(collect_keys(d) == expected);
    CHECK(d.get_allocator().id == 2);
    CHECK(c.empty());
    CHECK_NOTHROW(verify_tree(d));
    CHECK_NOTHROW(verify_tree(c));

    Container e { std::move(d), alloc_type { 2 } };
    CHECK(collect_keys(e) == expected);
    CHECK(e.get_allocator().id == 2);
    CHECK(d.empty());
    CHECK_NOTHROW(verify_tree(e));

    Container f { std::move(e), alloc_type { 3 } };
    CHECK(collect_keys(f) == expected);
    CHECK(f.get_allocator().id == 3);
    CHECK(e.empty());
    CHECK_NOTHROW(verify_tree(f));
    CHECK_NOTHROW(verify_tree(e));

    Container g { std::less<int> {} };
    CHECK(g.empty());
    CHECK_NOTHROW(verify_tree(g));

    Container h { std::less<int> {}, alloc_type { 4 } };
    CHECK(h.empty());
    CHECK(h.get_allocator().id == 4);
    CHECK_NOTHROW(verify_tree(h));

    Container i { source.begin(), source.end(), alloc_type { 5 } };
    CHECK(collect_keys(i) == expected);
    CHECK(i.get_allocator().id == 5);
    CHECK_NOTHROW(verify_tree(i));

    Container j { source.begin(), source.end(), std::less<int> {}, alloc_type { 6 } };
    CHECK(collect_keys(j) == expected);
    CHECK(j.get_allocator().id == 6);
    CHECK_NOTHROW(verify_tree(j));

    if constexpr (traits::is_map) {
      Container l { { { 4, 40 }, { 2, 20 } }, alloc_type { 7 } };
      CHECK(collect_keys(l) == (std::vector<int> { 2, 4 }));
      CHECK(l.get_allocator().id == 7);
      CHECK_NOTHROW(verify_tree(l));
    } else {
      Container l { { 4, 2 }, alloc_type { 7 } };
      CHECK(collect_keys(l) == (std::vector<int> { 2, 4 }));
      CHECK(l.get_allocator().id == 7);
      CHECK_NOTHROW(verify_tree(l));
    }

#ifdef __cpp_lib_containers_ranges
    Container r { std::from_range, source, alloc_type { 8 } };
    CHECK(collect_keys(r) == expected);
    CHECK(r.get_allocator().id == 8);
    CHECK_NOTHROW(verify_tree(r));
#endif

    Container m { alloc_type { 9 } };
    (void) m.insert(make_value<Container>(99));
    m = a;
    CHECK(collect_keys(m) == expected);
    CHECK(m.get_allocator().id == 9);
    CHECK_NOTHROW(verify_tree(m));

    m = std::move(f);
    CHECK(collect_keys(m) == expected);
    CHECK(m.get_allocator().id == 9);
    CHECK(f.empty());
    CHECK_NOTHROW(verify_tree(m));
    CHECK_NOTHROW(verify_tree(f));

    if constexpr (traits::is_map) m = { { 3, 30 }, { 1, 10 } };
    else m = { 3, 1 };
    CHECK(m.get_allocator().id == 9);
    CHECK(collect_keys(m) == (std::vector<int> { 1, 3 }));
    CHECK_NOTHROW(verify_tree(m));

    Container s1 { alloc_type { 10 } };
    Container s2 { alloc_type { 10 } };
    (void) s1.insert(source.begin(), source.end());
    s1.swap(s2);
    CHECK(s1.empty());
    CHECK(collect_keys(s2) == expected);
    CHECK_NOTHROW(verify_tree(s1));
    CHECK_NOTHROW(verify_tree(s2));
  }
  CHECK(copy_move_alloc_state::bad_deallocs == 0);
  CHECK(copy_move_alloc_state::live_blocks == 0);
}

void test_facade_inherited_constructors()
{
  SECTION("facades: inherited constructors and implicit special members");

  static_assert(facade_default_special_members_are_noexcept<btree_set<int>>());
  static_assert(facade_default_special_members_are_noexcept<btree_multiset<int>>());
  static_assert(facade_default_special_members_are_noexcept<bplus_tree_set<int>>());
  static_assert(facade_default_special_members_are_noexcept<bplus_tree_multiset<int>>());
  static_assert(facade_default_special_members_are_noexcept<bstar_tree_set<int>>());
  static_assert(facade_default_special_members_are_noexcept<bstar_tree_multiset<int>>());
  static_assert(facade_default_special_members_are_noexcept<bstarplus_tree_set<int>>());
  static_assert(facade_default_special_members_are_noexcept<bstarplus_tree_multiset<int>>());
  static_assert(facade_default_special_members_are_noexcept<btree_map<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<btree_multimap<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<bplus_tree_map<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<bplus_tree_multimap<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<bstar_tree_map<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<bstar_tree_multimap<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<bstarplus_tree_map<int, int>>());
  static_assert(facade_default_special_members_are_noexcept<bstarplus_tree_multimap<int, int>>());

  using set_alloc = copy_move_test_allocator<int, false, false, false, false>;
  using map_alloc = copy_move_test_allocator<std::pair<int const, int>, false, false, false, false>;

  run_facade_inherited_constructor_case<btree_set<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<btree_multiset<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<bplus_tree_set<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<bplus_tree_multiset<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<bstar_tree_set<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<bstar_tree_multiset<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<bstarplus_tree_set<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<bstarplus_tree_multiset<int, 4, std::less<int>, set_alloc>>();
  run_facade_inherited_constructor_case<btree_map<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<btree_multimap<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<bplus_tree_map<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<bplus_tree_multimap<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<bstar_tree_map<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<bstar_tree_multimap<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<bstarplus_tree_map<int, int, 4, std::less<int>, map_alloc>>();
  run_facade_inherited_constructor_case<bstarplus_tree_multimap<int, int, 4, std::less<int>, map_alloc>>();
}

// -----------------------------------------------------------------------------
// Node handles, extraction, and merge.
// -----------------------------------------------------------------------------

// Destructive move plus throwable copy: exposes whether a failed handle insert
// merely kept a moved-from husk instead of the original element.
struct handle_probe_key
{
  static inline int copy_budget = -1;
  int value;

  explicit handle_probe_key(int v) noexcept
      : value { v }
  {
  }

  handle_probe_key(handle_probe_key const &other)
      : value { other.value }
  {
    if (copy_budget == 0) {
      copy_budget = -1;
      throw std::runtime_error("handle_probe_key copy");
    }
    if (copy_budget > 0) --copy_budget;
  }

  handle_probe_key(handle_probe_key &&other) noexcept
      : value { other.value }
  {
    other.value = -1;
  }

  handle_probe_key &operator= (handle_probe_key const &other) noexcept
  {
    value = other.value;
    return *this;
  }

  handle_probe_key &operator= (handle_probe_key &&other) noexcept
  {
    value       = other.value;
    other.value = -1;
    return *this;
  }

  friend bool operator< (handle_probe_key const &lhs, handle_probe_key const &rhs) noexcept
  {
    return lhs.value < rhs.value;
  }
};

template <class Tree>
std::vector<int> collect_handle_probe_keys(Tree const &tree)
{
  std::vector<int> keys;
  for (auto const &key : tree) keys.push_back(key.value);
  return keys;
}

template <class Map>
void run_unique_map_node_handle_case(char const *name)
{
  using node_type = typename Map::node_type;
  using insert_ret_type = decltype(std::declval<Map &>().insert(std::declval<node_type &&>()));
  static_assert(std::is_same_v<insert_ret_type, typename Map::insert_return_type>);
  static_assert(std::is_default_constructible_v<node_type>);
  static_assert(std::is_nothrow_move_constructible_v<node_type>);
  static_assert(std::is_nothrow_move_assignable_v<node_type>);
  static_assert(!std::is_copy_constructible_v<node_type>);
  static_assert(!std::is_copy_assignable_v<node_type>);

  Map m;
  for (int i = 0; i < 48; ++i) CHECK(m.emplace(i, i * 10).second);

  auto nh = m.extract(17);
  CHECK(!nh.empty() && static_cast<bool>(nh));
  CHECK(nh.key() == 17 && nh.mapped() == 170);
  CHECK(nh.value().first == 17 && nh.value().second == 170);
  CHECK(nh.get_allocator() == m.get_allocator());
  CHECK(m.size() == 47 && m.find(17) == m.end());
  CHECK(m.extract(17).empty());
  CHECK(m.extract(1000).empty());
  CHECK(m.extract(m.cend()).empty());

  node_type moved = std::move(nh);
  CHECK(nh.empty());
  CHECK(moved.key() == 17 && moved.mapped() == 170);
  moved.key()    = 200;
  moved.mapped() = 2000;
  auto ins       = m.insert(std::move(moved));
  CHECK(ins.inserted);
  CHECK(ins.position != m.end() && ins.position->first == 200 && ins.position->second == 2000);
  CHECK(ins.node.empty());
  CHECK(moved.empty());
  CHECK(m.size() == 48 && m.find(200)->second == 2000);

  Map other;
  CHECK(other.emplace(200, 999).second);
  auto dup = other.extract(200);
  CHECK(other.empty());
  auto failed = m.insert(std::move(dup));
  CHECK(!failed.inserted && failed.position->first == 200 && failed.position->second == 2000);
  CHECK(!failed.node.empty() && failed.node.key() == 200 && failed.node.mapped() == 999);

  auto hint_failed = m.insert(m.begin(), std::move(failed.node));
  CHECK(hint_failed != m.end() && hint_failed->first == 200 && hint_failed->second == 2000);
  CHECK(!failed.node.empty() && failed.node.key() == 200 && failed.node.mapped() == 999);

  node_type empty;
  auto empty_result = m.insert(std::move(empty));
  CHECK(!empty_result.inserted && empty_result.position == m.end() && empty_result.node.empty());

  auto hint_it = m.begin();
  std::advance(hint_it, 6);
  int const hint_key   = hint_it->first;
  int const hint_value = hint_it->second;
  auto hinted_node     = m.extract(hint_key);
  CHECK(hinted_node.mapped() == hint_value);
  hinted_node.key()    = 500;
  hinted_node.mapped() = 5000;
  auto inserted_hint   = m.insert(m.begin(), std::move(hinted_node));
  CHECK(hinted_node.empty());
  CHECK(inserted_hint != m.end() && inserted_hint->first == 500 && inserted_hint->second == 5000);

  auto it = m.begin();
  std::advance(it, 5);
  int const first_key   = it->first;
  int const first_value = it->second;
  auto next             = it;
  ++next;
  int const next_key       = next->first;
  std::size_t const before = m.size();
  auto got                 = m.extract_and_get_next(it);
  CHECK(got.node.key() == first_key && got.node.mapped() == first_value);
  CHECK(got.next != m.end() && got.next->first == next_key);
  CHECK(m.size() + 1 == before);
  CHECK(m.find(first_key) == m.end());

  auto last = m.end();
  --last;
  int const last_key       = last->first;
  int const last_value     = last->second;
  std::size_t const last_before = m.size();
  auto last_got            = m.extract_and_get_next(last);
  CHECK(last_got.node.key() == last_key && last_got.node.mapped() == last_value);
  CHECK(last_got.next == m.end());
  CHECK(m.size() + 1 == last_before);

  auto end_got = m.extract_and_get_next(m.cend());
  CHECK(end_got.node.empty() && end_got.next == m.end());
  CHECK_NOTHROW(verify_tree(m));
  (void) name;
}

template <class Set>
void run_unique_set_node_handle_case(char const *name)
{
  using node_type = typename Set::node_type;
  using insert_ret_type = decltype(std::declval<Set &>().insert(std::declval<node_type &&>()));
  static_assert(std::is_same_v<insert_ret_type, typename Set::insert_return_type>);
  static_assert(std::is_nothrow_move_constructible_v<node_type>);
  static_assert(!std::is_copy_constructible_v<node_type>);

  Set s;
  for (int i = 0; i < 40; ++i) CHECK(s.emplace(i).second);
  auto nh = s.extract(12);
  CHECK(!nh.empty() && nh.value() == 12);
  nh.value() = 300;
  auto res   = s.insert(std::move(nh));
  CHECK(res.inserted && *res.position == 300 && res.node.empty() && nh.empty());

  Set other;
  CHECK(other.emplace(300).second);
  auto dup = other.extract(300);
  auto failed = s.insert(std::move(dup));
  CHECK(!failed.inserted && *failed.position == 300 && failed.node.value() == 300);
  auto hint_failed = s.insert(s.begin(), std::move(failed.node));
  CHECK(hint_failed != s.end() && *hint_failed == 300);
  CHECK(!failed.node.empty() && failed.node.value() == 300);

  auto it = s.begin();
  ++it;
  int const key = *it;
  auto next     = it;
  ++next;
  int const next_key      = *next;
  std::size_t const before = s.size();
  auto got                 = s.extract_and_get_next(it);
  CHECK(got.node.value() == key && got.next != s.end() && *got.next == next_key);
  CHECK(s.size() + 1 == before);
  CHECK(s.find(key) == s.end());
  CHECK_NOTHROW(verify_tree(s));
  (void) name;
}

template <class Map>
void run_multi_map_node_handle_case(char const *name)
{
  using node_type = typename Map::node_type;
  using iterator  = typename Map::iterator;
  using insert_ret_type = decltype(std::declval<Map &>().insert(std::declval<node_type &&>()));
  static_assert(std::is_same_v<insert_ret_type, iterator>);

  Map m;
  for (int i = 0; i < 60; ++i) CHECK(m.emplace(i / 3, i) != m.end());
  CHECK(m.size() == 60);

  auto it = m.begin();
  std::advance(it, 7);
  int const key          = it->first;
  int const mapped       = it->second;
  std::size_t const before = m.size();
  auto nh                = m.extract(it);
  CHECK(nh.key() == key && nh.mapped() == mapped);
  CHECK(m.size() + 1 == before);
  CHECK(m.count(key) == 2);

  auto inserted_it = m.insert(std::move(nh));
  CHECK(nh.empty());
  CHECK(inserted_it != m.end() && inserted_it->first == key && inserted_it->second == mapped);
  auto after = inserted_it;
  ++after;
  CHECK(after == m.end() || after->first != key);
  CHECK(m.size() == before);

  auto one = m.extract(key);
  CHECK(!one.empty() && one.key() == key);
  CHECK(m.count(key) == 2);
  one.key()    = 555;
  one.mapped() = 5555;
  auto new_it  = m.insert(std::move(one));
  CHECK(one.empty());
  CHECK(new_it != m.end() && new_it->first == 555 && new_it->second == 5555);

  auto hint_source = m.extract(555);
  CHECK(!hint_source.empty() && hint_source.key() == 555);
  auto hint_it = m.insert(m.begin(), std::move(hint_source));
  CHECK(hint_source.empty() && hint_it != m.end() && hint_it->first == 555);

  node_type empty;
  CHECK(m.insert(std::move(empty)) == m.end());

  auto mid = m.begin();
  std::advance(mid, 10);
  int const mid_key  = mid->first;
  int const mid_val  = mid->second;
  auto mid_next      = mid;
  ++mid_next;
  int const next_key = mid_next->first;
  auto got           = m.extract_and_get_next(mid);
  CHECK(got.node.key() == mid_key && got.node.mapped() == mid_val);
  CHECK(got.next != m.end() && got.next->first == next_key);

  auto last = m.end();
  --last;
  int const last_key        = last->first;
  int const last_val        = last->second;
  std::size_t const last_before = m.size();
  auto last_got             = m.extract_and_get_next(last);
  CHECK(last_got.node.key() == last_key && last_got.node.mapped() == last_val);
  CHECK(last_got.next == m.end() && m.size() + 1 == last_before);
  CHECK_NOTHROW(verify_tree(m));
  (void) name;
}

template <class Set>
void run_multi_set_node_handle_case(char const *name)
{
  using node_type = typename Set::node_type;
  using insert_ret_type = decltype(std::declval<Set &>().insert(std::declval<node_type &&>()));
  static_assert(std::is_same_v<insert_ret_type, typename Set::iterator>);

  Set s;
  for (int i = 0; i < 48; ++i) CHECK(s.emplace(i / 4) != s.end());
  auto it = s.begin();
  std::advance(it, 6);
  int const key            = *it;
  std::size_t const before = s.size();
  auto nh                  = s.extract(it);
  CHECK(!nh.empty() && nh.value() == key && s.size() + 1 == before);
  auto ins = s.insert(std::move(nh));
  CHECK(nh.empty() && ins != s.end() && *ins == key);
  CHECK(s.size() == before);

  auto extracted = s.extract(key);
  CHECK(!extracted.empty() && extracted.value() == key);
  extracted.value() = 700;
  auto new_it       = s.insert(std::move(extracted));
  CHECK(extracted.empty() && new_it != s.end() && *new_it == 700);

  auto hint_source = s.extract(700);
  auto hint_it     = s.insert(s.begin(), std::move(hint_source));
  CHECK(hint_source.empty() && hint_it != s.end() && *hint_it == 700);

  node_type empty;
  CHECK(s.insert(std::move(empty)) == s.end());
  CHECK_NOTHROW(verify_tree(s));
  (void) name;
}

template <class Dst, class Src>
void run_unique_map_merge_case(char const *name)
{
  Dst dst;
  Src src;
  for (int i = 0; i < 30; ++i) CHECK(dst.emplace(i, i * 10).second);
  for (int i = 15; i < 45; ++i) CHECK(src.emplace(i, i * 100 + 7).second);
  dst.merge(src);
  CHECK(dst.size() == 45);
  CHECK(src.size() == 15);
  for (int i = 0; i < 30; ++i) CHECK(dst.find(i) != dst.end() && dst.find(i)->second == i * 10);
  for (int i = 30; i < 45; ++i)
    CHECK(dst.find(i) != dst.end() && dst.find(i)->second == i * 100 + 7);
  for (int i = 15; i < 30; ++i)
    CHECK(src.find(i) != src.end() && src.find(i)->second == i * 100 + 7);
  CHECK_NOTHROW(verify_tree(dst));
  CHECK_NOTHROW(verify_tree(src));

  Src src2;
  for (int i = 100; i < 110; ++i) CHECK(src2.emplace(i, i).second);
  dst.merge(std::move(src2));
  CHECK(src2.empty());
  for (int i = 100; i < 110; ++i) CHECK(dst.find(i) != dst.end() && dst.find(i)->second == i);
  std::size_t const before_self = dst.size();
  dst.merge(dst);
  CHECK(dst.size() == before_self);
  CHECK_NOTHROW(verify_tree(dst));
  (void) name;
}

template <class Dst, class Src>
void run_unique_set_merge_case(char const *name)
{
  Dst dst;
  Src src;
  for (int i = 0; i < 30; ++i) CHECK(dst.emplace(i).second);
  for (int i = 15; i < 45; ++i) CHECK(src.emplace(i).second);
  dst.merge(src);
  CHECK(dst.size() == 45 && src.size() == 15);
  for (int i = 0; i < 30; ++i) CHECK(dst.contains(i));
  for (int i = 30; i < 45; ++i) CHECK(dst.contains(i));
  for (int i = 15; i < 30; ++i) CHECK(src.contains(i));
  for (int i = 0; i < 15; ++i) CHECK(!src.contains(i));
  CHECK_NOTHROW(verify_tree(dst));
  CHECK_NOTHROW(verify_tree(src));

  Src src2;
  for (int i = 100; i < 110; ++i) CHECK(src2.emplace(i).second);
  dst.merge(std::move(src2));
  CHECK(src2.empty());
  for (int i = 100; i < 110; ++i) CHECK(dst.contains(i));
  std::size_t const before_self = dst.size();
  dst.merge(dst);
  CHECK(dst.size() == before_self);
  CHECK_NOTHROW(verify_tree(dst));
  (void) name;
}

template <class Dst, class Src>
void run_multi_map_merge_case(char const *name)
{
  Dst dst;
  Src src;
  std::map<int, std::vector<int>> expected;
  int total = 0;
  auto add  = [&](auto &container, int key, int value) {
    if constexpr (Dst::traits_type::is_map) (void) container.emplace(key, value);
    expected[key].push_back(value);
    ++total;
  };
  for (int i = 0; i < 20; ++i) add(dst, i % 7, 100 + i);
  for (int i = 0; i < 30; ++i) add(src, i % 9, 200 + i);
  dst.merge(src);
  CHECK(src.empty());
  CHECK(dst.size() == static_cast<std::size_t>(total));
  int last_key = -1;
  std::map<int, std::size_t> seen;
  for (auto it = dst.begin(); it != dst.end(); ++it) {
    CHECK(it->first >= last_key);
    last_key = it->first;
    auto const &values = expected[it->first];
    CHECK(seen[it->first] < values.size());
    if (seen[it->first] < values.size()) CHECK(it->second == values[seen[it->first]]);
    ++seen[it->first];
  }
  CHECK(seen.size() == expected.size());
  CHECK_NOTHROW(verify_tree(dst));
  (void) name;
}

template <class Dst, class Src>
void run_multi_set_merge_case(char const *name)
{
  Dst dst;
  Src src;
  std::vector<int> expected;
  for (int i = 0; i < 20; ++i) {
    int const key = i % 7;
    CHECK(dst.emplace(key) != dst.end());
    expected.push_back(key);
  }
  for (int i = 0; i < 30; ++i) {
    int const key = i % 9;
    CHECK(src.emplace(key) != src.end());
    expected.push_back(key);
  }
  std::sort(expected.begin(), expected.end());
  dst.merge(src);
  CHECK(src.empty());
  CHECK(collect_keys(dst) == expected);
  CHECK_NOTHROW(verify_tree(dst));
  (void) name;
}

template <class Base>
struct merge_top_down_traits : Base
{
  static constexpr auto rebalance_direction = btree_rebalance_direction::top_down;
};

template <class Tree>
void merge_add_one(Tree &tree, int key, int mapped)
{
  constexpr bool is_map = Tree::traits_type::is_map;
  constexpr bool unique = Tree::traits_type::key_multiplicity == btree_key_multiplicity::unique;
  if constexpr (is_map) {
    auto result = tree.emplace(key, mapped);
    if constexpr (unique) CHECK(result.second);
    else CHECK(result != tree.end());
  } else {
    if constexpr (std::is_same_v<typename Tree::value_type, int>) {
      auto result = tree.emplace(key);
      if constexpr (unique) CHECK(result.second);
      else CHECK(result != tree.end());
    } else {
      auto result = tree.emplace(typename Tree::value_type { key });
      if constexpr (unique) CHECK(result.second);
      else CHECK(result != tree.end());
    }
  }
}

template <class Tree>
std::vector<std::pair<int, int>> merge_collect_pairs(Tree const &tree)
{
  std::vector<std::pair<int, int>> out;
  for (auto const &value : tree) {
    if constexpr (Tree::traits_type::is_map)
      out.emplace_back(insert_key_of(value), static_cast<int>(value.second));
    else
      out.emplace_back(insert_key_of(value), 0);
  }
  std::sort(out.begin(), out.end());
  return out;
}

template <class Tree>
std::vector<std::pair<int, int>> merge_combined_pairs(Tree const &lhs, Tree const &rhs)
{
  std::vector<std::pair<int, int>> out = merge_collect_pairs(lhs);
  auto right                           = merge_collect_pairs(rhs);
  out.insert(out.end(), right.begin(), right.end());
  std::sort(out.begin(), out.end());
  return out;
}

template <class Traits, std::size_t N>
void run_merge_alloc_throw_case(char const *name)
{
  using Alloc  = throwing_allocator<typename Traits::value_type>;
  using Tree   = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;

  std::vector<int> dest_keys;
  std::vector<int> src_keys;
  if constexpr (unique) {
    for (int i = 0; i < 18; ++i) dest_keys.push_back(i * 2);
    for (int i = 0; i < 24; ++i) src_keys.push_back(i + 16);
  } else {
    for (int i = 0; i < 18; ++i) dest_keys.push_back(i % 7);
    for (int i = 0; i < 24; ++i) src_keys.push_back(i % 9);
  }

  int throws_seen = 0;
  bool completed  = false;
  for (int fail_at = 0; fail_at < 128; ++fail_at) {
    alloc_control::set(-1);
    alloc_control::clear_script();
    Tree dst(Alloc {});
    Tree src(Alloc {});
    int index = 0;
    for (int key : dest_keys) merge_add_one(dst, key, key * 100 + index++);
    index = 0;
    for (int key : src_keys) merge_add_one(src, key, key * 100 + 500 + index++);
    auto const original = merge_combined_pairs(dst, src);
    CHECK_NOTHROW(Access::verify(dst));
    CHECK_NOTHROW(Access::verify(src));

    alloc_control::script(fail_at);
    bool threw = false;
    try {
      dst.merge(src);
    } catch (std::bad_alloc const &) {
      threw = true;
    }
    alloc_control::clear_script();
    alloc_control::set(-1);

    if (threw) {
      ++throws_seen;
      CHECK(merge_combined_pairs(dst, src) == original);
      CHECK_NOTHROW(Access::verify(dst));
      CHECK_NOTHROW(Access::verify(src));

      // The containers must remain usable after rollback and finish the merge.
      CHECK_NOTHROW(dst.merge(src));
      CHECK(merge_combined_pairs(dst, src) == original);
      CHECK_NOTHROW(Access::verify(dst));
      CHECK_NOTHROW(Access::verify(src));
      continue;
    }

    completed = true;
    CHECK(merge_combined_pairs(dst, src) == original);
    CHECK_NOTHROW(Access::verify(dst));
    CHECK_NOTHROW(Access::verify(src));
    if constexpr (!unique) CHECK(src.empty());
    break;
  }
  CHECK(throws_seen > 0);
  CHECK(completed);
  (void) name;
}

template <class Traits, std::size_t N, class Key = throw_key>
void run_merge_key_copy_throw_case(char const *name)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  constexpr bool unique = Traits::key_multiplicity == btree_key_multiplicity::unique;

  std::vector<int> dest_keys;
  std::vector<int> src_keys;
  if constexpr (unique) {
    for (int i = 0; i < 20; ++i) dest_keys.push_back(i * 2);
    for (int i = 0; i < 25; ++i) src_keys.push_back(i + 15);
  } else {
    for (int i = 0; i < 20; ++i) dest_keys.push_back(i % 7);
    for (int i = 0; i < 26; ++i) src_keys.push_back(i % 9);
  }

  int throws_seen = 0;
  bool completed  = false;
  for (int budget = 0; budget < 512; ++budget) {
    Key::copy_budget = -1;
    Tree dst;
    Tree src;
    for (int key : dest_keys) merge_add_one(dst, key, 0);
    for (int key : src_keys) merge_add_one(src, key, 0);
    auto const original = merge_combined_pairs(dst, src);
    CHECK_NOTHROW(Access::verify(dst));
    CHECK_NOTHROW(Access::verify(src));

    Key::copy_budget = budget;
    bool threw        = false;
    try {
      dst.merge(src);
    } catch (std::runtime_error const &) {
      threw = true;
    }
    Key::copy_budget = -1;

    if (threw) {
      ++throws_seen;
      CHECK(merge_combined_pairs(dst, src) == original);
      CHECK_NOTHROW(Access::verify(dst));
      CHECK_NOTHROW(Access::verify(src));

      CHECK_NOTHROW(dst.merge(src));
      CHECK(merge_combined_pairs(dst, src) == original);
      CHECK_NOTHROW(Access::verify(dst));
      CHECK_NOTHROW(Access::verify(src));
      continue;
    }

    completed = true;
    CHECK(merge_combined_pairs(dst, src) == original);
    CHECK_NOTHROW(Access::verify(dst));
    CHECK_NOTHROW(Access::verify(src));
    if constexpr (!unique) CHECK(src.empty());
    break;
  }
  Key::copy_budget = -1;
  CHECK(throws_seen > 0);
  CHECK(completed);
  (void) name;
}

void test_merge_exception_safety()
{
  SECTION("merge: throwing allocator and B+ separator-copy failures preserve source");

  run_merge_alloc_throw_case<btree_set_traits<int>, 4>("bt set alloc");
  run_merge_alloc_throw_case<btree_set_traits<int>, 5>("bt set alloc n5");
  run_merge_alloc_throw_case<btree_multiset_traits<int>, 4>("bt multiset alloc");
  run_merge_alloc_throw_case<btree_map_traits<int, int>, 4>("bt map alloc");
  run_merge_alloc_throw_case<btree_multimap_traits<int, int>, 4>("bt multimap alloc");

  run_merge_alloc_throw_case<bplus_tree_set_traits<int>, 4>("bp set alloc");
  run_merge_alloc_throw_case<bplus_tree_set_traits<int>, 5>("bp set alloc n5");
  run_merge_alloc_throw_case<bplus_tree_multiset_traits<int>, 4>("bp multiset alloc");
  run_merge_alloc_throw_case<bplus_tree_map_traits<int, int>, 4>("bp map alloc");
  run_merge_alloc_throw_case<bplus_tree_multimap_traits<int, int>, 4>("bp multimap alloc");
  run_merge_alloc_throw_case<merge_top_down_traits<bplus_tree_set_traits<int>>, 4>("bp set alloc td");
  run_merge_alloc_throw_case<merge_top_down_traits<bplus_tree_multiset_traits<int>>, 4>(
      "bp multiset alloc td");

  run_merge_alloc_throw_case<bstar_tree_set_traits<int>, 4>("bstar set alloc");
  run_merge_alloc_throw_case<bstar_tree_multiset_traits<int>, 4>("bstar multiset alloc");
  run_merge_alloc_throw_case<bstarplus_tree_set_traits<int>, 4>("bstarplus set alloc");
  run_merge_alloc_throw_case<bstarplus_tree_multiset_traits<int>, 4>("bstarplus multiset alloc");
  run_merge_alloc_throw_case<merge_top_down_traits<bstarplus_tree_set_traits<int>>, 4>(
      "bstarplus set alloc td");

  using throw_set = bplus_tree_set_traits<throw_key>;
  using throw_multi_set = bplus_tree_multiset_traits<throw_key>;
  run_merge_key_copy_throw_case<throw_set, 4>("bp set key-copy");
  run_merge_key_copy_throw_case<throw_set, 5>("bp set key-copy n5");
  run_merge_key_copy_throw_case<throw_multi_set, 4>("bp multiset key-copy");
  run_merge_key_copy_throw_case<merge_top_down_traits<throw_set>, 4>("bp set key-copy td");
  run_merge_key_copy_throw_case<merge_top_down_traits<throw_multi_set>, 4>(
      "bp multiset key-copy td");
  run_merge_key_copy_throw_case<bstarplus_tree_set_traits<throw_key>, 4>("bstarplus set key-copy");
  run_merge_key_copy_throw_case<merge_top_down_traits<bstarplus_tree_set_traits<throw_key>>, 4>(
      "bstarplus set key-copy td");
  run_merge_key_copy_throw_case<bplus_tree_set_traits<handle_probe_key>, 4, handle_probe_key>(
      "bp set destructive-move key-copy");
  run_merge_key_copy_throw_case<merge_top_down_traits<bplus_tree_set_traits<handle_probe_key>>, 4,
                                handle_probe_key>("bp set td destructive-move key-copy");
}

void test_node_handles_extract_merge()
{
  SECTION("node handles: extract, insert, extract_and_get_next, merge");

  run_unique_map_node_handle_case<btree_map<int, int, 4>>("btree_map");
  run_unique_map_node_handle_case<btree_map<int, int, 5>>("btree_map n5");
  run_unique_map_node_handle_case<bplus_tree_map<int, int, 4>>("bplus_tree_map");
  run_unique_map_node_handle_case<bplus_tree_map<int, int, 5>>("bplus_tree_map n5");
  run_unique_map_node_handle_case<bstar_tree_map<int, int, 4>>("bstar_tree_map");
  run_unique_map_node_handle_case<bstar_tree_map<int, int, 5>>("bstar_tree_map n5");
  run_unique_map_node_handle_case<bstarplus_tree_map<int, int, 4>>("bstarplus_tree_map");
  run_unique_map_node_handle_case<bstarplus_tree_map<int, int, 5>>("bstarplus_tree_map n5");

  run_unique_set_node_handle_case<btree_set<int, 4>>("btree_set");
  run_unique_set_node_handle_case<btree_set<int, 5>>("btree_set n5");
  run_unique_set_node_handle_case<bplus_tree_set<int, 4>>("bplus_tree_set");
  run_unique_set_node_handle_case<bplus_tree_set<int, 5>>("bplus_tree_set n5");
  run_unique_set_node_handle_case<bstar_tree_set<int, 4>>("bstar_tree_set");
  run_unique_set_node_handle_case<bstar_tree_set<int, 5>>("bstar_tree_set n5");
  run_unique_set_node_handle_case<bstarplus_tree_set<int, 4>>("bstarplus_tree_set");
  run_unique_set_node_handle_case<bstarplus_tree_set<int, 5>>("bstarplus_tree_set n5");

  run_multi_map_node_handle_case<btree_multimap<int, int, 4>>("btree_multimap");
  run_multi_map_node_handle_case<btree_multimap<int, int, 5>>("btree_multimap n5");
  run_multi_map_node_handle_case<bplus_tree_multimap<int, int, 4>>("bplus_tree_multimap");
  run_multi_map_node_handle_case<bplus_tree_multimap<int, int, 5>>("bplus_tree_multimap n5");
  run_multi_map_node_handle_case<bstar_tree_multimap<int, int, 4>>("bstar_tree_multimap");
  run_multi_map_node_handle_case<bstar_tree_multimap<int, int, 5>>("bstar_tree_multimap n5");
  run_multi_map_node_handle_case<bstarplus_tree_multimap<int, int, 4>>("bstarplus_tree_multimap");
  run_multi_map_node_handle_case<bstarplus_tree_multimap<int, int, 5>>("bstarplus_tree_multimap n5");

  run_multi_set_node_handle_case<btree_multiset<int, 4>>("btree_multiset");
  run_multi_set_node_handle_case<btree_multiset<int, 5>>("btree_multiset n5");
  run_multi_set_node_handle_case<bplus_tree_multiset<int, 4>>("bplus_tree_multiset");
  run_multi_set_node_handle_case<bplus_tree_multiset<int, 5>>("bplus_tree_multiset n5");
  run_multi_set_node_handle_case<bstar_tree_multiset<int, 4>>("bstar_tree_multiset");
  run_multi_set_node_handle_case<bstar_tree_multiset<int, 5>>("bstar_tree_multiset n5");
  run_multi_set_node_handle_case<bstarplus_tree_multiset<int, 4>>("bstarplus_tree_multiset");
  run_multi_set_node_handle_case<bstarplus_tree_multiset<int, 5>>("bstarplus_tree_multiset n5");

  run_unique_map_merge_case<btree_map<int, int, 4>, btree_map<int, int, 5>>("btree_map merge");
  run_unique_map_merge_case<bplus_tree_map<int, int, 4>, bplus_tree_map<int, int, 5>>("bplus_tree_map merge");
  run_unique_map_merge_case<bstar_tree_map<int, int, 4>, bstar_tree_map<int, int, 5>>("bstar_tree_map merge");
  run_unique_map_merge_case<bstarplus_tree_map<int, int, 4>, bstarplus_tree_map<int, int, 5>>(
      "bstarplus_tree_map merge");

  run_unique_set_merge_case<btree_set<int, 4>, btree_set<int, 5>>("btree_set merge");
  run_unique_set_merge_case<bplus_tree_set<int, 4>, bplus_tree_set<int, 5>>("bplus_tree_set merge");
  run_unique_set_merge_case<bstar_tree_set<int, 4>, bstar_tree_set<int, 5>>("bstar_tree_set merge");
  run_unique_set_merge_case<bstarplus_tree_set<int, 4>, bstarplus_tree_set<int, 5>>(
      "bstarplus_tree_set merge");

  run_multi_map_merge_case<btree_multimap<int, int, 4>, btree_multimap<int, int, 5>>("btree_multimap merge");
  run_multi_map_merge_case<bplus_tree_multimap<int, int, 4>, bplus_tree_multimap<int, int, 5>>(
      "bplus_tree_multimap merge");
  run_multi_map_merge_case<bstar_tree_multimap<int, int, 4>, bstar_tree_multimap<int, int, 5>>(
      "bstar_tree_multimap merge");
  run_multi_map_merge_case<bstarplus_tree_multimap<int, int, 4>, bstarplus_tree_multimap<int, int, 5>>(
      "bstarplus_tree_multimap merge");

  run_multi_set_merge_case<btree_multiset<int, 4>, btree_multiset<int, 5>>("btree_multiset merge");
  run_multi_set_merge_case<bplus_tree_multiset<int, 4>, bplus_tree_multiset<int, 5>>(
      "bplus_tree_multiset merge");
  run_multi_set_merge_case<bstar_tree_multiset<int, 4>, bstar_tree_multiset<int, 5>>(
      "bstar_tree_multiset merge");
  run_multi_set_merge_case<bstarplus_tree_multiset<int, 4>, bstarplus_tree_multiset<int, 5>>(
      "bstarplus_tree_multiset merge");

  {
    using Traits = btree_set_traits<int>;
    using Alloc  = erase_counting_allocator<int>;
    using Tree   = btree<Traits, 4, std::less<int>, Alloc>;
    erase_alloc_control::reset();
    {
      Tree t;
      for (int i = 0; i < 32; ++i) CHECK(t.emplace(i).second);
      auto nh = t.extract(5);
      CHECK(!nh.empty());
      CHECK(erase_alloc_control::value_constructs - erase_alloc_control::value_destroys == 32);
      CHECK(nh.get_allocator() == t.get_allocator());
      auto moved = std::move(nh);
      CHECK(nh.empty() && moved.value() == 5);
      Tree other;
      auto ins = other.insert(std::move(moved));
      CHECK(ins.inserted && other.size() == 1);
      t.merge(other);
      CHECK(other.empty() && t.size() == 32);
      CHECK_NOTHROW(verify_tree(t));
    }
    CHECK(erase_alloc_control::value_constructs == erase_alloc_control::value_destroys);
    CHECK(erase_alloc_control::allocations == erase_alloc_control::deallocations);
  }

  {
    constexpr auto bp = btree_flavor::b_plus_tree;
    constexpr auto bm = btree_erase_underflow_action::borrow_or_merge;
    constexpr auto rm = btree_erase_underflow_action::redistribute_then_merge;
    constexpr auto bu = btree_rebalance_direction::bottom_up;
    constexpr auto td = btree_rebalance_direction::top_down;
    constexpr auto uq = btree_key_multiplicity::unique;
    using set_base    = btree_set_traits<throw_key>;

    {
      using Tree = engine<erase_test_traits<set_base, bp, bm, bu, uq>, 4>;
      Tree t;
      build_erase_bplus_fixture(t, { { 1 }, { 2 }, { 3, 4 } });
      auto const before = collect_erase_throw_values(t);
      throw_key::copy_budget = 0;
      bool threw             = false;
      try {
        auto nh = t.extract(t.begin());
        (void) nh;
      } catch (std::runtime_error const &) {
        threw = true;
      }
      throw_key::copy_budget = -1;
      CHECK(threw);
      CHECK(t.size() == before.size());
      CHECK(collect_erase_throw_values(t) == before);
      CHECK_NOTHROW(verify_tree(t));
      auto nh = t.extract(t.begin());
      CHECK(!nh.empty() && nh.value().value == before.front());
      CHECK(t.size() + 1 == before.size());
      CHECK_NOTHROW(verify_tree(t));
    }
    {
      using Tree = engine<erase_test_traits<set_base, bp, rm, td, uq>, 4>;
      Tree t;
      build_erase_bplus_fixture(t, { { 1 }, { 2 }, { 3, 4 } });
      auto const before = collect_erase_throw_values(t);
      throw_key::copy_budget = 0;
      bool threw             = false;
      try {
        auto nh = t.extract(t.begin());
        (void) nh;
      } catch (std::runtime_error const &) {
        threw = true;
      }
      throw_key::copy_budget = -1;
      CHECK(threw);
      CHECK(t.size() == before.size());
      CHECK(collect_erase_throw_values(t) == before);
      CHECK_NOTHROW(verify_tree(t));
      auto nh = t.extract(t.begin());
      CHECK(!nh.empty() && nh.value().value == before.front());
      CHECK(t.size() + 1 == before.size());
      CHECK_NOTHROW(verify_tree(t));
    }
  }
}

// Contract: a failed insert(node_type&&) leaves both the container and the
// handle unchanged. The handle stays non-empty and retains its original,
// usable value; leaving only a moved-from value is not acceptable.
template <class Traits, std::size_t N>
void run_handle_insert_alloc_failure_case(char const *name)
{
  using Alloc  = throwing_allocator<typename Traits::value_type>;
  using Tree   = btree<Traits, N, std::less<typename Traits::key_type>, Alloc>;
  using Access = btree_detail::btree_access<Tree>;

  alloc_control::set(-1);
  alloc_control::clear_script();
  handle_probe_key::copy_budget = -1;

  Tree dest;
  constexpr int full_count = static_cast<int>(Tree::max_values_per_node);
  for (int i = 0; i < full_count; ++i) {
    auto inserted = dest.emplace(handle_probe_key { i * 10 });
    if constexpr (Tree::is_multi) CHECK(inserted != dest.end());
    else CHECK(inserted.second);
  }
  CHECK_NOTHROW(Access::verify(dest));

  int const new_key = full_count * 10 + 5;
  Tree source;
  {
    auto inserted = source.emplace(handle_probe_key { new_key });
    if constexpr (Tree::is_multi) CHECK(inserted != source.end());
    else CHECK(inserted.second);
  }
  auto handle = source.extract(source.begin());
  CHECK(!handle.empty());
  CHECK(handle.value().value == new_key);
  CHECK(source.empty());

  std::vector<int> const before_keys = collect_handle_probe_keys(dest);
  std::size_t const before_size     = dest.size();
  std::size_t const before_height   = dest.height();
  auto *const before_root           = Access::root(dest);

  int throws_seen = 0;
  bool inserted   = false;
  for (int fail_at = 0; fail_at < 32; ++fail_at) {
    alloc_control::script(fail_at);
    bool threw = false;
    bool done  = false;
    try {
      if constexpr (Tree::is_multi) {
        done = dest.insert(std::move(handle)) != dest.end();
      } else {
        done = dest.insert(std::move(handle)).inserted;
      }
    } catch (std::bad_alloc const &) {
      threw = true;
    }
    alloc_control::clear_script();

    if (threw) {
      ++throws_seen;
      CHECK(dest.size() == before_size);
      CHECK(dest.height() == before_height);
      CHECK(collect_handle_probe_keys(dest) == before_keys);
      CHECK(Access::root(dest) == before_root);
      CHECK(!handle.empty());
      CHECK(handle.value().value == new_key);
      CHECK(handle.get_allocator() == dest.get_allocator());
      CHECK_NOTHROW(Access::verify(dest));
      continue;
    }
    CHECK(done);
    inserted = done;
    break;
  }
  alloc_control::set(-1);
  CHECK(throws_seen > 0);
  CHECK(inserted);
  CHECK(handle.empty());
  CHECK(dest.size() == before_size + 1);
  CHECK(dest.contains(handle_probe_key { new_key }));
  std::vector<int> expected = before_keys;
  expected.push_back(new_key);
  std::sort(expected.begin(), expected.end());
  CHECK(collect_handle_probe_keys(dest) == expected);
  CHECK_NOTHROW(Access::verify(dest));
  (void) name;
}

template <class Tree, class Build>
void run_handle_insert_bplus_copy_failure_case(char const *name, int inserted_key, Build build)
{
  using Access = btree_detail::btree_access<Tree>;

  handle_probe_key::copy_budget = -1;
  Tree dest;
  build(dest);
  CHECK_NOTHROW(Access::verify(dest));

  Tree source;
  CHECK(source.emplace(handle_probe_key { inserted_key }).second);
  auto handle = source.extract(source.begin());
  CHECK(!handle.empty());
  CHECK(handle.value().value == inserted_key);
  CHECK(source.empty());

  std::vector<int> const before_keys = collect_handle_probe_keys(dest);
  std::size_t const before_size     = dest.size();
  std::size_t const before_height   = dest.height();
  auto *const before_root           = Access::root(dest);

  int throws_seen = 0;
  bool inserted   = false;
  for (int budget = 0; budget < 64; ++budget) {
    handle_probe_key::copy_budget = budget;
    bool threw                     = false;
    bool succeeded                 = false;
    try {
      auto result = dest.insert(std::move(handle));
      succeeded   = result.inserted;
    } catch (std::runtime_error const &) {
      threw = true;
    }
    handle_probe_key::copy_budget = -1;

    if (threw) {
      ++throws_seen;
      CHECK(dest.size() == before_size);
      CHECK(dest.height() == before_height);
      CHECK(collect_handle_probe_keys(dest) == before_keys);
      CHECK(Access::root(dest) == before_root);
      CHECK(!handle.empty());
      CHECK(handle.value().value == inserted_key);
      CHECK(handle.get_allocator() == dest.get_allocator());
      CHECK_NOTHROW(Access::verify(dest));
      continue;
    }
    CHECK(succeeded);
    inserted = succeeded;
    break;
  }
  handle_probe_key::copy_budget = -1;
  CHECK(throws_seen > 0);
  CHECK(inserted);
  CHECK(handle.empty());
  CHECK(dest.size() == before_size + 1);
  CHECK(dest.contains(handle_probe_key { inserted_key }));
  std::vector<int> expected = before_keys;
  expected.push_back(inserted_key);
  std::sort(expected.begin(), expected.end());
  CHECK(collect_handle_probe_keys(dest) == expected);
  CHECK_NOTHROW(Access::verify(dest));
  (void) name;
}

void test_node_handle_insert_exception_contract()
{
  SECTION("node handles: insert(node_type&&) exception contract after throws");

  run_handle_insert_alloc_failure_case<btree_set_traits<handle_probe_key>, 4>("btree arena");
  run_handle_insert_alloc_failure_case<bplus_tree_set_traits<handle_probe_key>, 4>("bplus arena");
  run_handle_insert_alloc_failure_case<bstar_tree_set_traits<handle_probe_key>, 4>("bstar arena");
  run_handle_insert_alloc_failure_case<bstarplus_tree_set_traits<handle_probe_key>, 4>("bstarplus arena");
  run_handle_insert_alloc_failure_case<bplus_tree_multiset_traits<handle_probe_key>, 4>("bplus multi arena");

  using bp_median = engine<bplus_tree_set_traits<handle_probe_key>, 4>;
  using bstarplus_bp = engine<bstarplus_tree_set_traits<handle_probe_key>, 4>;

  {
    bp_median source;
    CHECK(source.emplace(handle_probe_key { 7 }).second);
    auto handle = source.extract(source.begin());
    bp_median dest;
    auto const result = dest.insert(std::move(handle));
    CHECK(result.inserted && handle.empty());
    CHECK(dest.size() == 1 && dest.begin()->value == 7);
    CHECK_NOTHROW(btree_detail::btree_access<bp_median>::verify(dest));
  }
  {
    bp_median source;
    CHECK(source.emplace(handle_probe_key { 7 }).second);
    auto handle = source.extract(source.begin());
    bp_median dest;
    CHECK(dest.emplace(handle_probe_key { 1 }).second);
    auto const result = dest.insert(std::move(handle));
    CHECK(result.inserted && handle.empty());
    CHECK(dest.contains(handle_probe_key { 7 }));
    CHECK_NOTHROW(btree_detail::btree_access<bp_median>::verify(dest));
  }

  auto build_full_root_leaf = [](auto &tree) {
    for (int key : { 0, 10, 20, 30 }) CHECK(tree.emplace(handle_probe_key { key }).second);
  };
  run_handle_insert_bplus_copy_failure_case<bp_median>("bp median root separator", 40, build_full_root_leaf);
  run_handle_insert_bplus_copy_failure_case<bstarplus_bp>("bstarplus root separator", 40, build_full_root_leaf);

  auto build_direct_rotation = [](auto &tree) {
    using Tree   = std::remove_cvref_t<decltype(tree)>;
    using Access = btree_detail::btree_access<Tree>;
    auto *root   = Access::make_internal_node(tree, nullptr, 0);
    auto *left   = Access::make_leaf_node(tree, root, 0);
    auto *right  = Access::make_leaf_node(tree, root, 1);
    for (int i = 0; i < 4; ++i) Access::emplace_value(tree, left, static_cast<std::size_t>(i), handle_probe_key { i * 10 });
    Access::set_count(left, 4);
    Access::emplace_value(tree, right, 0, handle_probe_key { 100 });
    Access::set_count(right, 1);
    Access::emplace_key(tree, root, 0, handle_probe_key { 100 });
    Access::set_count(root, 1);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 0, left);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 1, right);
    Access::set_leaf_links(left, nullptr, right);
    Access::set_leaf_links(right, left, nullptr);
    Access::set_tree(tree, root, left, right, 5);
  };
  run_handle_insert_bplus_copy_failure_case<bp_median>("bp median direct rotation separator", 5,
                                                       build_direct_rotation);

  auto build_boundary_rotation = [](auto &tree) {
    using Tree   = std::remove_cvref_t<decltype(tree)>;
    using Access = btree_detail::btree_access<Tree>;
    auto *root   = Access::make_internal_node(tree, nullptr, 0);
    auto *l0     = Access::make_leaf_node(tree, root, 0);
    auto *l1     = Access::make_leaf_node(tree, root, 1);
    auto *l2     = Access::make_leaf_node(tree, root, 2);
    Access::emplace_value(tree, l0, 0, handle_probe_key { 0 });
    Access::set_count(l0, 1);
    for (int i = 0; i < 4; ++i) Access::emplace_value(tree, l1, static_cast<std::size_t>(i), handle_probe_key { 10 + i * 10 });
    Access::set_count(l1, 4);
    Access::emplace_value(tree, l2, 0, handle_probe_key { 50 });
    Access::set_count(l2, 1);
    Access::emplace_key(tree, root, 0, handle_probe_key { 10 });
    Access::emplace_key(tree, root, 1, handle_probe_key { 50 });
    Access::set_count(root, 2);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 0, l0);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 1, l1);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 2, l2);
    Access::set_leaf_links(l0, nullptr, l1);
    Access::set_leaf_links(l1, l0, l2);
    Access::set_leaf_links(l2, l1, nullptr);
    Access::set_tree(tree, root, l0, l2, 6);
  };
  run_handle_insert_bplus_copy_failure_case<bp_median>(
      "bp median direct rotation boundary separator", 15, build_boundary_rotation);

  auto build_direct_split = [](auto &tree) {
    using Tree   = std::remove_cvref_t<decltype(tree)>;
    using Access = btree_detail::btree_access<Tree>;
    auto *root   = Access::make_internal_node(tree, nullptr, 0);
    auto *left   = Access::make_leaf_node(tree, root, 0);
    auto *right  = Access::make_leaf_node(tree, root, 1);
    for (int i = 0; i < 4; ++i) Access::emplace_value(tree, left, static_cast<std::size_t>(i), handle_probe_key { i * 10 });
    Access::set_count(left, 4);
    for (int i = 0; i < 4; ++i) Access::emplace_value(tree, right, static_cast<std::size_t>(i), handle_probe_key { 100 + i * 10 });
    Access::set_count(right, 4);
    Access::emplace_key(tree, root, 0, handle_probe_key { 100 });
    Access::set_count(root, 1);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 0, left);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 1, right);
    Access::set_leaf_links(left, nullptr, right);
    Access::set_leaf_links(right, left, nullptr);
    Access::set_tree(tree, root, left, right, 8);
  };
  run_handle_insert_bplus_copy_failure_case<bp_median>("bp median direct split separator", 5,
                                                       build_direct_split);
}

// -----------------------------------------------------------------------------
// Compare-to comparators, default string comparators, and odd fanout stress.
// -----------------------------------------------------------------------------

struct compare_to_key
{
  int value;

  [[maybe_unused]] friend constexpr bool operator== (compare_to_key const &, compare_to_key const &) = default;
};

struct compare_to_less
{
  using is_transparent = void;
  constexpr std::weak_ordering operator() (compare_to_key const &lhs, compare_to_key const &rhs) const noexcept
  {
    return lhs.value <=> rhs.value;
  }
  constexpr std::weak_ordering operator() (compare_to_key const &lhs, int rhs) const noexcept
  {
    return lhs.value <=> rhs;
  }
  constexpr std::weak_ordering operator() (int lhs, compare_to_key const &rhs) const noexcept
  {
    return lhs <=> rhs.value;
  }
};

struct compare_to_linear_less : compare_to_less
{
  using is_linear_search_preferred = std::true_type;
};

struct partial_order_key
{
  int value;

  [[maybe_unused]] friend constexpr bool operator== (partial_order_key const &, partial_order_key const &) = default;
  [[maybe_unused]] friend constexpr std::partial_ordering operator<=> (partial_order_key const &lhs,
                                                                       partial_order_key const &rhs) noexcept
  {
    return lhs.value <=> rhs.value;
  }
  [[maybe_unused]] friend constexpr bool operator< (partial_order_key const &lhs,
                                                    partial_order_key const &rhs) noexcept
  {
    return lhs.value < rhs.value;
  }
};

// Deliberately inconsistent `<` (ascending) and `<=>` (descending), while both
// remain valid strict orderings; a std::less rewrite must not silently use `<=>`.
struct inconsistent_order_key
{
  int value;

  [[maybe_unused]] friend constexpr bool operator== (inconsistent_order_key const &,
                                                     inconsistent_order_key const &) = default;
  friend constexpr bool operator< (inconsistent_order_key const &lhs,
                                   inconsistent_order_key const &rhs) noexcept
  {
    return lhs.value < rhs.value;
  }
  [[maybe_unused]] friend constexpr std::weak_ordering operator<=> (inconsistent_order_key const &lhs,
                                                                   inconsistent_order_key const &rhs) noexcept
  {
    return rhs.value <=> lhs.value;
  }
};

struct bool_key_less
{
  using is_transparent = void;
  constexpr bool operator() (compare_to_key const &lhs, compare_to_key const &rhs) const noexcept
  {
    return lhs.value < rhs.value;
  }
  constexpr bool operator() (compare_to_key const &lhs, int rhs) const noexcept
  {
    return lhs.value < rhs;
  }
  constexpr bool operator() (int lhs, compare_to_key const &rhs) const noexcept
  {
    return lhs < rhs.value;
  }
};

template <class Container>
int compare_key_value(typename Container::const_iterator const &it)
{
  if constexpr (Container::traits_type::is_map) return it->first.value;
  else return it->value;
}

template <class Container>
std::vector<int> collect_compare_key_values(Container const &c)
{
  std::vector<int> out;
  for (auto it = c.begin(); it != c.end(); ++it) out.push_back(compare_key_value<Container>(it));
  return out;
}

template <class Container>
void check_compare_to_container(Container &c, std::vector<int> const &keys, bool multi)
{
  std::vector<int> sorted = keys;
  std::sort(sorted.begin(), sorted.end());
  CHECK(collect_compare_key_values(c) == sorted);
  CHECK(c.size() == keys.size());
  CHECK_NOTHROW(verify_tree(c));

  for (int probe = -2; probe <= 42; ++probe) {
    auto const begin = sorted.begin();
    auto const end   = sorted.end();
    auto const lo_it = std::lower_bound(begin, end, probe);
    auto const hi_it = std::upper_bound(begin, end, probe);
    std::size_t const expected_count = static_cast<std::size_t>(hi_it - lo_it);

    auto const find_key = c.find(compare_to_key { probe });
    auto const find_het = c.find(probe);
    CHECK((find_key == c.end()) == (expected_count == 0));
    CHECK((find_het == c.end()) == (expected_count == 0));
    if (expected_count != 0) {
      CHECK(compare_key_value<Container>(find_key) == probe);
      CHECK(compare_key_value<Container>(find_het) == probe);
      CHECK(c.contains(compare_to_key { probe }));
      CHECK(c.contains(probe));
    } else {
      CHECK(!c.contains(compare_to_key { probe }));
      CHECK(!c.contains(probe));
    }
    CHECK(c.count(compare_to_key { probe }) == expected_count);
    CHECK(c.count(probe) == expected_count);

    auto const lb_key = c.lower_bound(compare_to_key { probe });
    auto const lb_het = c.lower_bound(probe);
    auto const ub_key = c.upper_bound(compare_to_key { probe });
    auto const ub_het = c.upper_bound(probe);
    CHECK((lb_key == c.end()) == (lo_it == end));
    CHECK((lb_het == c.end()) == (lo_it == end));
    CHECK((ub_key == c.end()) == (hi_it == end));
    CHECK((ub_het == c.end()) == (hi_it == end));
    if (lo_it != end) CHECK(compare_key_value<Container>(lb_key) == *lo_it);
    if (hi_it != end) CHECK(compare_key_value<Container>(ub_key) == *hi_it);

    auto const range = c.equal_range(compare_to_key { probe });
    auto const hrange = c.equal_range(probe);
    std::size_t seen  = 0;
    for (auto it = range.first; it != range.second; ++it) {
      CHECK(compare_key_value<Container>(it) == probe);
      ++seen;
    }
    CHECK(seen == expected_count);
    std::size_t hseen = 0;
    for (auto it = hrange.first; it != hrange.second; ++it) ++hseen;
    CHECK(hseen == expected_count);
  }
  (void) multi;
}

template <class Container>
void run_compare_to_case(bool multi)
{
  constexpr bool is_multi = Container::traits_type::key_multiplicity == btree_key_multiplicity::multi;
  constexpr bool is_map   = Container::traits_type::is_map;
  Container c;
  std::vector<int> keys;
  if constexpr (is_multi) {
    for (int i = 0; i < 80; ++i) {
      int const key = (i * 11 + 3) % 23;
      keys.push_back(key);
      if constexpr (is_map) (void) c.emplace(compare_to_key { key }, i);
      else (void) c.emplace(compare_to_key { key });
    }
  } else {
    for (int i = 0; i < 40; ++i) {
      int const key = (i * 13 + 5) % 41;
      keys.push_back(key);
      if constexpr (is_map) {
        auto r = c.emplace(compare_to_key { key }, i);
        CHECK(r.second);
      } else {
        auto r = c.emplace(compare_to_key { key });
        CHECK(r.second);
      }
    }
  }
  check_compare_to_container(c, keys, multi);
}

template <class Set>
void check_string_set_case(std::vector<typename Set::key_type> const &keys)
{
  Set s;
  for (auto const &key : keys) CHECK(s.emplace(key).second);
  using Ref = std::set<typename Set::key_type, typename Set::key_compare>;
  Ref ref(keys.begin(), keys.end());
  CHECK(s.size() == ref.size());
  auto sit = s.begin();
  auto rit = ref.begin();
  while (sit != s.end() && rit != ref.end()) {
    CHECK(*sit == *rit);
    ++sit;
    ++rit;
  }
  CHECK(sit == s.end() && rit == ref.end());

  std::vector<typename Set::key_type> probes = keys;
  probes.emplace_back("a");
  probes.emplace_back("m");
  probes.emplace_back("zzzz");
  for (auto const &probe : probes) {
    auto const &sp = probe;
    for (int mode = 0; mode < 2; ++mode) {
      auto const rfind = ref.find(sp);
      auto const sfind = s.find(sp);
      CHECK((sfind == s.end()) == (rfind == ref.end()));
      if (sfind != s.end()) CHECK(*sfind == *rfind);

      auto const rlb = ref.lower_bound(sp);
      auto const slb = s.lower_bound(sp);
      CHECK((slb == s.end()) == (rlb == ref.end()));
      if (slb != s.end()) CHECK(*slb == *rlb);

      auto const rub = ref.upper_bound(sp);
      auto const sub = s.upper_bound(sp);
      CHECK((sub == s.end()) == (rub == ref.end()));
      if (sub != s.end()) CHECK(*sub == *rub);

      auto const rrange = ref.equal_range(sp);
      auto const srange = s.equal_range(sp);
      CHECK((srange.first == s.end()) == (rrange.first == ref.end()));
      if (srange.first != s.end()) CHECK(*srange.first == *rrange.first);
      CHECK((srange.second == s.end()) == (rrange.second == ref.end()));
      if (srange.second != s.end()) CHECK(*srange.second == *rrange.second);
    }
  }
  CHECK_NOTHROW(verify_tree(s));
}

void test_compare_to_and_string_orderings()
{
  SECTION("lookup: compare-to comparators and default string orderings");

  static_assert(btree_detail::btree_is_key_compare_to_v<compare_to_less, compare_to_key>);
  static_assert(btree_detail::btree_is_key_compare_to<compare_to_linear_less, compare_to_key>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<bool_key_less, compare_to_key>);
  static_assert(btree_detail::btree_is_key_compare_to_v<std::less<std::string>, std::string>);
  static_assert(btree_detail::btree_is_key_compare_to_v<std::greater<std::string>, std::string>);
  static_assert(btree_detail::btree_is_key_compare_to_v<std::less<std::string_view>, std::string_view>);
  static_assert(btree_detail::btree_is_key_compare_to_v<std::greater<std::string_view>, std::string_view>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<std::less<std::pair<int, int>>, std::pair<int, int>>);
  static_assert(btree_detail::btree_is_key_compare_to_v<std::compare_three_way, std::pair<int, int>>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<std::less<int>, int>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<std::less<int *>, int *>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<std::less<partial_order_key>, partial_order_key>);
  static_assert(std::three_way_comparable<inconsistent_order_key>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<std::less<inconsistent_order_key>, inconsistent_order_key>);
  static_assert(std::three_way_comparable<btree_compare_to_test::specialized_less_key>);
  static_assert(!btree_detail::btree_is_key_compare_to_v<
                std::less<btree_compare_to_test::specialized_less_key>,
                btree_compare_to_test::specialized_less_key>);

  run_compare_to_case<btree_set<compare_to_key, 4, compare_to_less>>(false);
  run_compare_to_case<bplus_tree_set<compare_to_key, 5, compare_to_linear_less>>(false);
  run_compare_to_case<bstar_tree_set<compare_to_key, 5, compare_to_less>>(false);
  run_compare_to_case<btree_multiset<compare_to_key, 4, compare_to_less>>(true);
  run_compare_to_case<bplus_tree_multiset<compare_to_key, 5, compare_to_linear_less>>(true);
  run_compare_to_case<btree_map<compare_to_key, int, 4, compare_to_less>>(false);
  run_compare_to_case<bplus_tree_map<compare_to_key, int, 5, compare_to_linear_less>>(false);
  run_compare_to_case<btree_multimap<compare_to_key, int, 4, compare_to_less>>(true);
  run_compare_to_case<bplus_tree_multimap<compare_to_key, int, 5, compare_to_linear_less>>(true);

  static_assert(btree_detail::btree_is_key_compare_to_v<bool_key_less, compare_to_key> == false);
  {
    btree_set<compare_to_key, 4, bool_key_less> s;
    for (int i = 0; i < 30; ++i) CHECK(s.emplace(compare_to_key { (i * 7) % 31 }).second);
    CHECK(s.contains(compare_to_key { 5 }));
    CHECK(s.find(compare_to_key { 5 }) != s.end());
    CHECK_NOTHROW(verify_tree(s));
  }

  {
    btree_set<inconsistent_order_key, 4> s;
    for (int value : { 5, 1, 4, 2, 3, 0, 6 }) CHECK(s.emplace(inconsistent_order_key { value }).second);
    CHECK(!s.emplace(inconsistent_order_key { 4 }).second);
    std::vector<int> const expected { 0, 1, 2, 3, 4, 5, 6 };
    std::vector<int> seen;
    for (auto const &key : s) seen.push_back(key.value);
    CHECK(seen == expected);
    CHECK(s.find(inconsistent_order_key { 4 }) != s.end());
    CHECK_NOTHROW(verify_tree(s));
  }

  {
    using key_type = btree_compare_to_test::specialized_less_key;
    btree_set<key_type, 4> s;
    for (int value : { 5, 1, 4, 2, 3 }) CHECK(s.emplace(key_type { value }).second);
    std::vector<int> const expected { 5, 4, 3, 2, 1 };
    std::vector<int> seen;
    for (auto const &key : s) seen.push_back(key.value);
    CHECK(seen == expected);
    CHECK(s.find(key_type { 4 }) != s.end());
    CHECK_NOTHROW(verify_tree(s));
  }

  std::vector<std::string> strings { "delta", "alpha", "charlie", "bravo", "echo", "foxtrot", "golf" };
  check_string_set_case<btree_set<std::string, 4>>(strings);
  check_string_set_case<btree_set<std::string, 5, std::greater<std::string>>>(strings);
  check_string_set_case<bplus_tree_set<std::string, 4>>(strings);
  check_string_set_case<bplus_tree_set<std::string, 5, std::greater<std::string>>>(strings);

  std::vector<std::string_view> views { "delta", "alpha", "charlie", "bravo", "echo", "foxtrot", "golf" };
  check_string_set_case<btree_set<std::string_view, 4>>(views);
  check_string_set_case<btree_set<std::string_view, 5, std::greater<std::string_view>>>(views);
  check_string_set_case<bplus_tree_set<std::string_view, 4>>(views);
  check_string_set_case<bplus_tree_set<std::string_view, 5, std::greater<std::string_view>>>(views);

  {
    using flat_map_traits = btree_map_traits<std::string, int, btree_map_value_type_kind::std_flat_map>;
    engine<flat_map_traits, 4> m;
    for (int i = 0; i < 60; ++i) {
      std::string key = "key-" + std::to_string(i);
      CHECK(m.emplace(key, i).second);
    }
    for (int i = 0; i < 60; ++i) {
      std::string key = "key-" + std::to_string(i);
      auto it         = m.find(key);
      CHECK(it != m.end() && it->second == i);
    }
    CHECK_NOTHROW(verify_tree(m));
  }
}

template <class Container>
void run_odd_fanout_multi_case()
{
  Container c;
  int const total = 420;
  std::vector<int> keys;
  keys.reserve(total);
  for (int i = 0; i < total; ++i) {
    int const key = (i * 37 + 11) % 61;
    keys.push_back(key);
    if constexpr (Container::traits_type::is_map) CHECK(c.emplace(key, i) != c.end());
    else CHECK(c.emplace(key) != c.end());
  }
  CHECK(c.size() == static_cast<std::size_t>(total));
  CHECK_NOTHROW(verify_tree(c));
  std::sort(keys.begin(), keys.end());
  CHECK(collect_keys(c) == keys);

  int const target      = 17;
  std::size_t const old = c.count(target);
  CHECK(old > 0);
  CHECK(c.erase(target) == old);
  CHECK(c.count(target) == 0);
  CHECK(c.size() == static_cast<std::size_t>(total - static_cast<int>(old)));
  CHECK_NOTHROW(verify_tree(c));

  auto first = c.begin();
  std::advance(first, 20);
  auto last = first;
  std::advance(last, 35);
  int const kept    = last == c.end() ? -1 : key_at_iter<Container>(last);
  auto ret          = c.erase(first, last);
  CHECK((ret == c.end() && kept == -1) || (ret != c.end() && key_at_iter<Container>(ret) == kept));
  CHECK_NOTHROW(verify_tree(c));
  for (auto it = c.begin(); it != c.end(); ++it) {
    auto next = it;
    ++next;
    if (next != c.end()) CHECK(key_at_iter<Container>(it) <= key_at_iter<Container>(next));
  }
}

template <class Container>
void run_odd_fanout_unique_case()
{
  run_leaf_fanout_case<Container>();
}

void test_odd_fanout_stress()
{
  SECTION("odd fanout: 5-way B-tree/B+/B*/B*+ set/map/multi coverage");

  run_odd_fanout_unique_case<btree_map<int, int, 5>>();
  run_odd_fanout_unique_case<btree_set<int, 5>>();
  run_odd_fanout_unique_case<bplus_tree_map<int, int, 5>>();
  run_odd_fanout_unique_case<bplus_tree_set<int, 5>>();
  run_odd_fanout_unique_case<bstar_tree_map<int, int, 5>>();
  run_odd_fanout_unique_case<bstar_tree_set<int, 5>>();
  run_odd_fanout_unique_case<bstarplus_tree_map<int, int, 5>>();
  run_odd_fanout_unique_case<bstarplus_tree_set<int, 5>>();

  run_odd_fanout_multi_case<btree_multimap<int, int, 5>>();
  run_odd_fanout_multi_case<btree_multiset<int, 5>>();
  run_odd_fanout_multi_case<bplus_tree_multimap<int, int, 5>>();
  run_odd_fanout_multi_case<bplus_tree_multiset<int, 5>>();
  run_odd_fanout_multi_case<bstar_tree_multimap<int, int, 5>>();
  run_odd_fanout_multi_case<bstar_tree_multiset<int, 5>>();
  run_odd_fanout_multi_case<bstarplus_tree_multimap<int, int, 5>>();
  run_odd_fanout_multi_case<bstarplus_tree_multiset<int, 5>>();

  run_odd_fanout_multi_case<btree_multiset<int, 7>>();
  run_odd_fanout_multi_case<bstarplus_tree_multimap<int, int, 7>>();
}

template <class Tree>
void check_bstar_root_children(std::vector<int> const &keys, std::size_t left_count, std::size_t right_count)
{
  using Access = btree_detail::btree_access<Tree>;
  Tree t;
  for (int key : keys) CHECK(t.emplace(key).second);
  auto *root = Access::root(t);
  CHECK(root != nullptr && !root->is_leaf());
  if (root == nullptr || root->is_leaf()) return;
  auto *internal = static_cast<typename Access::internal_node *>(root);
  CHECK(static_cast<std::size_t>(root->count) == 1);
  CHECK(static_cast<std::size_t>(internal->children[0]->count) == left_count);
  CHECK(static_cast<std::size_t>(internal->children[1]->count) == right_count);
  CHECK_NOTHROW(Access::verify(t));
}

template <bool BPlus>
void run_bstar_batched_rotation_case()
{
  using Traits = std::conditional_t<BPlus, bstarplus_tree_set_traits<int>, bstar_tree_set_traits<int>>;
  using Tree   = engine<Traits, 8>;
  using Access = btree_detail::btree_access<Tree>;

  {
    Tree t;
    auto *root  = Access::make_internal_node(t, nullptr, 0);
    auto *left  = Access::make_leaf_node(t, root, 0);
    auto *right = Access::make_leaf_node(t, root, 1);
    for (int i = 0; i < 4; ++i) Access::emplace_value(t, left, static_cast<std::size_t>(i), i);
    Access::set_count(left, 4);
    if constexpr (BPlus) {
      Access::emplace_key(t, root, 0, 5);
    } else {
      Access::emplace_value(t, root, 0, 4);
    }
    for (int i = 0; i < 8; ++i) Access::emplace_value(t, right, static_cast<std::size_t>(i), 5 + i);
    Access::set_count(right, 8);
    Access::set_count(root, 1);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 0, left);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 1, right);
    if constexpr (BPlus) {
      Access::set_leaf_links(left, nullptr, right);
      Access::set_leaf_links(right, left, nullptr);
    }
    Access::set_tree(t, root, left, right, BPlus ? 12 : 13);
    CHECK_NOTHROW(Access::verify(t));

    CHECK(t.emplace(13).second);
    CHECK_NOTHROW(Access::verify(t));
    CHECK(static_cast<std::size_t>(left->count) == 8);
    CHECK(static_cast<std::size_t>(right->count) == 5);
  }

  {
    Tree t;
    auto *root  = Access::make_internal_node(t, nullptr, 0);
    auto *left  = Access::make_leaf_node(t, root, 0);
    auto *right = Access::make_leaf_node(t, root, 1);
    for (int i = 0; i < 8; ++i) Access::emplace_value(t, left, static_cast<std::size_t>(i), i);
    Access::set_count(left, 8);
    if constexpr (BPlus) {
      Access::emplace_key(t, root, 0, 8);
      for (int i = 0; i < 4; ++i) Access::emplace_value(t, right, static_cast<std::size_t>(i), 8 + i);
      Access::set_count(right, 4);
    } else {
      Access::emplace_value(t, root, 0, 8);
      for (int i = 0; i < 4; ++i) Access::emplace_value(t, right, static_cast<std::size_t>(i), 9 + i);
      Access::set_count(right, 4);
    }
    Access::set_count(root, 1);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 0, left);
    Access::set_child(static_cast<typename Access::internal_node *>(root), 1, right);
    if constexpr (BPlus) {
      Access::set_leaf_links(left, nullptr, right);
      Access::set_leaf_links(right, left, nullptr);
    }
    Access::set_tree(t, root, left, right, BPlus ? 12 : 13);
    CHECK_NOTHROW(Access::verify(t));

    CHECK(t.emplace(-1).second);
    CHECK_NOTHROW(Access::verify(t));
    CHECK(static_cast<std::size_t>(left->count) == 5);
    CHECK(static_cast<std::size_t>(right->count) == 8);
  }
}

template <class Traits, std::size_t N>
void run_bplus_insert_copy_budget_stress(std::vector<int> const &keys)
{
  using Tree   = engine<Traits, N>;
  using Access = btree_detail::btree_access<Tree>;
  Tree t;
  std::vector<int> expected;
  for (int key : keys) {
    std::vector<int> const before = collect_insert_keys(t);
    std::size_t const before_size = t.size();
    bool inserted                 = false;
    for (int budget = 0; budget < 64; ++budget) {
      throw_key::copy_budget = budget;
      bool threw             = false;
      try {
        throw_key k(key);
        (void) t.emplace(std::move(k));
      } catch (std::runtime_error const &) {
        threw = true;
      }
      throw_key::copy_budget = -1;
      if (threw) {
        CHECK(t.size() == before_size);
        CHECK(collect_insert_keys(t) == before);
        CHECK_NOTHROW(Access::verify(t));
        continue;
      }
      inserted = true;
      break;
    }
    CHECK(inserted);
    expected.push_back(key);
    std::sort(expected.begin(), expected.end());
    CHECK(collect_insert_keys(t) == expected);
    CHECK_NOTHROW(Access::verify(t));
  }
  throw_key::copy_budget = -1;
}

void test_bstar_split_rotation_and_staging()
{
  SECTION("insert: B* biased root split, batched rotation, B+ separator staging");

  std::vector<int> ascending(61);
  std::vector<int> descending(61);
  std::iota(ascending.begin(), ascending.end(), 0);
  for (std::size_t i = 0; i < descending.size(); ++i) descending[i] = 60 - static_cast<int>(i);

  using bt_bstar = engine<bstar_tree_set_traits<int>, 60>;
  using bp_bstar = engine<bstarplus_tree_set_traits<int>, 60>;
  check_bstar_root_children<bt_bstar>(ascending, 31, 29);
  check_bstar_root_children<bt_bstar>(descending, 29, 31);
  check_bstar_root_children<bp_bstar>(ascending, 32, 29);
  check_bstar_root_children<bp_bstar>(descending, 29, 32);

  run_bstar_batched_rotation_case<false>();
  run_bstar_batched_rotation_case<true>();

  std::vector<int> ascending_keys(96);
  std::vector<int> descending_keys(96);
  std::iota(ascending_keys.begin(), ascending_keys.end(), 0);
  for (std::size_t i = 0; i < descending_keys.size(); ++i) {
    descending_keys[i] = 95 - static_cast<int>(i);
  }
  std::vector<int> random_keys(160);
  std::iota(random_keys.begin(), random_keys.end(), 0);
  std::shuffle(random_keys.begin(), random_keys.end(), std::mt19937 { 2026 });
  std::vector<int> multi_keys(120);
  std::mt19937 multi_rng { 777 };
  std::uniform_int_distribution<int> multi_dist(0, 13);
  for (int &key : multi_keys) key = multi_dist(multi_rng);

  run_bplus_insert_copy_budget_stress<bstarplus_tree_set_traits<throw_key>, 4>(ascending_keys);
  run_bplus_insert_copy_budget_stress<bstarplus_tree_set_traits<throw_key>, 5>(descending_keys);
  run_bplus_insert_copy_budget_stress<bstarplus_tree_set_traits<throw_key>, 5>(random_keys);
  run_bplus_insert_copy_budget_stress<bstarplus_tree_multiset_traits<throw_key>, 5>(multi_keys);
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

  test_erase_empty_and_api();
  test_erase_key_and_ranges();
  test_erase_structural_edges();
  test_erase_value_models();
  test_erase_allocator_and_exceptions();
  test_erase_bplus_strong_exception_safety();
  test_erase_matrix();
  test_erase_constexpr();

  test_copy_move_api_and_ilist();
  test_copy_move_allocator_propagation();
  test_copy_move_exception_safety();
  test_copy_move_flat_move_only_key();
  test_facade_inherited_constructors();
  test_node_handles_extract_merge();
  test_merge_exception_safety();
  test_node_handle_insert_exception_contract();
  test_compare_to_and_string_orderings();
  test_odd_fanout_stress();
  test_bstar_split_rotation_and_staging();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
