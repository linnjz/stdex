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

#pragma once

#include <algorithm>   // std::lexicographical_compare_three_way
#include <cassert>     // assert
#include <concepts>    // std::convertible_to, std::copy_constructible, std::predicate
#include <cstddef>     // std::size_t, std::ptrdiff_t
#include <cstdint>     // std::uint8_t
#include <functional>  // std::less
#include <initializer_list>
#include <iterator>    // std::bidirectional_iterator_tag, std::input_iterator
#include <memory>      // std::addressof
#include <stdexcept>   // std::logic_error
#include <type_traits> // std::conditional_t, std::is_same_v
#include <utility>     // std::declval, std::forward

#include "containers_detail/arrow_proxy.hpp"
#include "containers_detail/container_compatible_range.hpp"
#include "containers_detail/reference_pointer_traits.hpp"
#include "containers_detail/synth_three_way.hpp"
#include "containers_detail/try_key_extraction.hpp"
#include "union_storage.hpp"

namespace stdex
{
// ---------------------------------------------------------------------------
// Shared enums and the traits contract
// ---------------------------------------------------------------------------

/**
 * @brief Selects the node layout and algorithms used by the ordered B-tree
 *        family.
 *
 * @details
 * The flavor is a compile-time property of a traits type. It never appears as a
 * runtime discriminator, so the engine pays nothing for supporting both layouts
 * in one translation unit.
 */
enum class btree_flavor : std::uint8_t
{
  b_tree,     ///< Internal nodes store values next to separators.
  b_plus_tree ///< Internal nodes store separator keys only; leaves form a chain.
};

/**
 * @brief Strategy applied when a node would exceed its legal element count.
 */
enum class btree_insert_overflow_action : std::uint8_t
{
  median_split,           ///< Split an overflowing node at its median (1 node -> 2), cascading upward.
  redistribute_then_split ///< Redistribute with siblings first; if they are full, split 2 nodes -> 3 (B*).
};

/**
 * @brief Strategy applied when a node falls below its minimum element count.
 */
enum class btree_erase_underflow_action : std::uint8_t
{
  borrow_or_merge,        ///< Borrow one element from a sibling when possible, otherwise merge 1 + 1 -> 1.
  redistribute_then_merge ///< Redistribute with siblings and the parent key first, otherwise merge 3 nodes -> 2 (B*).
};

/**
 * @brief Direction in which a rebalancing pass walks the tree.
 *
 * `bottom_up` descends first and repairs underflow/overflow while unwinding.
 * `top_down` rebalances preemptively before descending into a child, so the
 * child is guaranteed to have headroom when the mutation lands.
 */
enum class btree_rebalance_direction : std::uint8_t
{
  bottom_up, ///< Post-descent / unwind rebalancing.
  top_down   ///< Preemptive rebalancing on the way down.
};

/**
 * @brief Selects whether equivalent keys may repeat in a container.
 *
 * @details
 * `unique` keeps at most one element per key and reports duplicate insertions
 * without modifying the tree. `multi` always inserts a new element and appends
 * it after every existing equivalent key, following the `std::multimap` /
 * `std::multiset` model.
 */
enum class btree_key_multiplicity : std::uint8_t
{
  unique, ///< At most one element per equivalent key.
  multi   ///< Any number of elements per equivalent key.
};

/**
 * @brief Selects the stored value model of a map trait.
 *
 * @details
 * `std_map` stores `std::pair<KeyType const, MappedType>` directly, exactly like
 * `std::map::value_type`: `reference` is a true `value_type &`, the key cannot
 * be modified in place, and relocating a value copies its key.
 *
 * `std_flat_map` stores `std::pair<KeyType, MappedType>` with a non-const key
 * and exposes `std::pair<KeyType const &, MappedType &>` as `reference`,
 * mirroring the proxy reference of `std::flat_map::value_type`. The mutable
 * stored key lets the engine relocate values by move, so a flat B-tree map
 * accepts a move-only key. A flat B+ tree map still requires a
 * copy-constructible key because internal separators are key copies.
 *
 * The kind is a compile-time property of the traits; it never becomes a runtime
 * discriminator in nodes, iterators, or algorithms.
 */
enum class btree_map_value_type_kind : std::uint8_t
{
  std_map,     ///< `pair<const K, V>`, like `std::map::value_type`.
  std_flat_map ///< `pair<K, V>` storage with a `pair<K const&, V&>` proxy reference.
};

template <class Traits>
concept btree_traits =
    requires {
      typename Traits::key_type;
      typename Traits::value_type;
      typename Traits::reference;
      typename Traits::const_reference;
      { Traits::is_map } -> std::convertible_to<bool>;
      { Traits::flavor } -> std::convertible_to<btree_flavor>;
      { Traits::insert_overflow_action } -> std::convertible_to<btree_insert_overflow_action>;
      { Traits::erase_underflow_action } -> std::convertible_to<btree_erase_underflow_action>;
      { Traits::rebalance_direction } -> std::convertible_to<btree_rebalance_direction>;
      { Traits::key_multiplicity } -> std::convertible_to<btree_key_multiplicity>;
      {
        Traits::key_of(std::declval<typename Traits::value_type const &>())
      } -> std::convertible_to<typename Traits::key_type const &>;
      {
        Traits::to_reference(std::declval<typename Traits::value_type &>())
      } -> std::convertible_to<typename Traits::reference>;
      {
        Traits::to_const_reference(std::declval<typename Traits::value_type const &>())
      } -> std::convertible_to<typename Traits::const_reference>;
    } &&
    (Traits::is_map == false || requires { typename Traits::mapped_type; }) &&
    (Traits::insert_overflow_action == btree_insert_overflow_action::median_split ||
     Traits::insert_overflow_action == btree_insert_overflow_action::redistribute_then_split) &&
    (Traits::erase_underflow_action == btree_erase_underflow_action::borrow_or_merge ||
     Traits::erase_underflow_action == btree_erase_underflow_action::redistribute_then_merge) &&
    (Traits::rebalance_direction == btree_rebalance_direction::bottom_up ||
     Traits::rebalance_direction == btree_rebalance_direction::top_down) &&
    (Traits::key_multiplicity == btree_key_multiplicity::unique ||
     Traits::key_multiplicity == btree_key_multiplicity::multi);

template <btree_traits Traits, std::size_t N, class Compare, class Allocator>
class btree;

// ---------------------------------------------------------------------------
// Concrete value models (map/set, B-tree/B+tree, B*-tree/B*+tree)
// ---------------------------------------------------------------------------

/**
 * @brief Value model shared by the ordered-map flavors.
 *
 * @details
 * `value_type` is the stored element type: the container publishes it and the
 * allocator must allocate it. Its definition depends on @p MapValueTypeKind:
 * `std_map` uses `std::pair<KeyType const, MappedType>` and publishes a true
 * reference; `std_flat_map` stores `std::pair<KeyType, MappedType>` and publishes a
 * `std::pair<KeyType const &, MappedType &>` proxy. `to_reference` and
 * `to_const_reference` hide that difference from the engine, which only ever
 * handles stored `value_type` objects.
 *
 * The remaining constants are the policy axes consumed by the engine. `flavor`
 * selects the node layout (B-tree or B+ tree); `insert_overflow_action`,
 * `erase_underflow_action`, and `rebalance_direction` select the balancing
 * algorithms, and `key_multiplicity` selects whether equivalent keys may
 * repeat. The `bstar_*` and `bplus_*` traits below inherit this value model
 * and override only those axes.
 *
 * `key_of` is the single definition of where the key lives inside a value, so
 * the node layer never assumes a member name. For a set the key is the value
 * itself; for a map it is the first pair element.
 *
 * @tparam KeyType          Key type.
 * @tparam MappedType       Mapped type.
 * @tparam MapValueTypeKind Stored/exposed value model; see
 *                          @ref btree_map_value_type_kind.
 */
template <class KeyType, class MappedType,
          btree_map_value_type_kind MapValueTypeKind = btree_map_value_type_kind::std_map>
struct btree_map_traits
{
  using key_type    = KeyType;
  using mapped_type = MappedType;

  using value_type  = std::conditional_t<
      MapValueTypeKind == btree_map_value_type_kind::std_map,
      std::pair<KeyType const, MappedType>,
      std::pair<KeyType, MappedType>>;
  using reference = std::conditional_t<
      MapValueTypeKind == btree_map_value_type_kind::std_map,
      value_type &,
      std::pair<KeyType const &, MappedType &>>;
  using const_reference = std::conditional_t<
      MapValueTypeKind == btree_map_value_type_kind::std_map,
      value_type const &,
      std::pair<KeyType const &, MappedType const &>>;

  static constexpr bool is_map = true;
  static constexpr auto flavor = btree_flavor::b_tree;

  // Classic in-memory policies: median split on overflow, borrow-or-merge on
  // underflow. The mutation layer selects its algorithm from these constants.
  static constexpr auto insert_overflow_action = btree_insert_overflow_action::median_split;
  static constexpr auto erase_underflow_action = btree_erase_underflow_action::borrow_or_merge;
  static constexpr auto rebalance_direction    = btree_rebalance_direction::bottom_up;
  static constexpr auto key_multiplicity       = btree_key_multiplicity::unique;

  [[nodiscard]] static constexpr reference to_reference(value_type &value) noexcept
  {
    if constexpr (MapValueTypeKind == btree_map_value_type_kind::std_map) {
      return value;
    } else {
      return reference { value.first, value.second };
    }
  }
  [[nodiscard]] static constexpr const_reference to_const_reference(value_type const &value) noexcept
  {
    if constexpr (MapValueTypeKind == btree_map_value_type_kind::std_map) {
      return value;
    } else {
      return const_reference { value.first, value.second };
    }
  }
  [[nodiscard]] static constexpr KeyType const &key_of(value_type const &value) noexcept
  {
    return value.first;
  }
};

template <class KeyType, class MappedType>
struct bstar_tree_map_traits : btree_map_traits<KeyType, MappedType>
{
  static constexpr auto insert_overflow_action = btree_insert_overflow_action::redistribute_then_split;
  static constexpr auto erase_underflow_action = btree_erase_underflow_action::redistribute_then_merge;
};

template <class KeyType, class MappedType>
struct bplus_tree_map_traits : btree_map_traits<KeyType, MappedType>
{
  static constexpr btree_flavor flavor = btree_flavor::b_plus_tree;
};

template <class KeyType, class MappedType>
struct bstarplus_tree_map_traits : btree_map_traits<KeyType, MappedType>
{
  static constexpr btree_flavor flavor = btree_flavor::b_plus_tree;
  static constexpr auto insert_overflow_action = btree_insert_overflow_action::redistribute_then_split;
  static constexpr auto erase_underflow_action = btree_erase_underflow_action::redistribute_then_merge;
};

// Multi-key counterparts share the map value models and balancing axes above,
// overriding only the key multiplicity.
template <class KeyType, class MappedType,
          btree_map_value_type_kind MapValueTypeKind = btree_map_value_type_kind::std_map>
struct btree_multimap_traits : btree_map_traits<KeyType, MappedType, MapValueTypeKind>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

template <class KeyType, class MappedType>
struct bstar_tree_multimap_traits : bstar_tree_map_traits<KeyType, MappedType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

template <class KeyType, class MappedType>
struct bplus_tree_multimap_traits : bplus_tree_map_traits<KeyType, MappedType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

template <class KeyType, class MappedType>
struct bstarplus_tree_multimap_traits : bstarplus_tree_map_traits<KeyType, MappedType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

/**
 * @brief Value model shared by the ordered-set flavors.
 *
 * @details
 * A set stores the key itself as `value_type`, so `key_of` is the identity and
 * `to_reference` / `to_const_reference` are identity conversions. The remaining
 * constants have the same meaning as in @ref btree_map_traits: `flavor` selects
 * the node layout and the overflow/underflow/rebalance axes select the
 * balancing algorithms, and `key_multiplicity` selects unique versus repeated
 * keys. The `bstar_*` and `bplus_*` traits below override only those axes.
 *
 * @tparam KeyType Element type, which is also the lookup key type.
 */
template <class KeyType>
struct btree_set_traits
{
  using key_type   = KeyType;
  using value_type = KeyType;

  using reference       = value_type &;
  using const_reference = value_type const &;
  using pointer         = value_type *;
  using const_pointer   = value_type const *;

  static constexpr bool is_map = false;
  static constexpr auto flavor = btree_flavor::b_tree;

  static constexpr auto insert_overflow_action = btree_insert_overflow_action::median_split;
  static constexpr auto erase_underflow_action = btree_erase_underflow_action::borrow_or_merge;
  static constexpr auto rebalance_direction    = btree_rebalance_direction::bottom_up;
  static constexpr auto key_multiplicity       = btree_key_multiplicity::unique;

  [[nodiscard]] static constexpr reference to_reference(value_type &value) noexcept { return value; }
  [[nodiscard]] static constexpr const_reference to_const_reference(value_type const &value) noexcept { return value; }
  [[nodiscard]] static constexpr KeyType const &key_of(value_type const &value) noexcept { return value; }
};

template <class KeyType>
struct bstar_tree_set_traits : btree_set_traits<KeyType>
{
  static constexpr auto insert_overflow_action = btree_insert_overflow_action::redistribute_then_split;
  static constexpr auto erase_underflow_action = btree_erase_underflow_action::redistribute_then_merge;
};

template <class KeyType>
struct bplus_tree_set_traits : btree_set_traits<KeyType>
{
  static constexpr btree_flavor flavor = btree_flavor::b_plus_tree;
};

template <class KeyType>
struct bstarplus_tree_set_traits : btree_set_traits<KeyType>
{
  static constexpr btree_flavor flavor = btree_flavor::b_plus_tree;
  static constexpr auto insert_overflow_action = btree_insert_overflow_action::redistribute_then_split;
  static constexpr auto erase_underflow_action = btree_erase_underflow_action::redistribute_then_merge;
};

// Multi-key counterparts share the set value model and balancing axes above,
// overriding only the key multiplicity.
template <class KeyType>
struct btree_multiset_traits : btree_set_traits<KeyType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

template <class KeyType>
struct bstar_tree_multiset_traits : bstar_tree_set_traits<KeyType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

template <class KeyType>
struct bplus_tree_multiset_traits : bplus_tree_set_traits<KeyType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

template <class KeyType>
struct bstarplus_tree_multiset_traits : bstarplus_tree_set_traits<KeyType>
{
  static constexpr auto key_multiplicity = btree_key_multiplicity::multi;
};

namespace btree_detail
{
// ---------------------------------------------------------------------------
// Shared helper types
// ---------------------------------------------------------------------------

template <class>
inline constexpr bool dependent_false_v = false;

template <class T, std::size_t I>
concept tuple_gettable = requires (T const &value) { std::get<I>(value); };

/// @brief Smallest unsigned type able to hold a node's count/position.
///
/// A node legally stores at most `N - 1` values and `N` child indices, but
/// bottom-up insertion needs one *overflow* slot, so the transient count/position
/// can reach `N`. The count type must therefore represent `0..N` (not `0..N-1`),
/// which is why the `uint8_t` cut is `N <= 255` rather than `N <= 256`.
template <std::size_t N>
using btree_node_count_type = std::conditional_t<
    (N <= 255),
    std::uint8_t,
    std::conditional_t<(N <= 65535), std::uint16_t, std::conditional_t<(N <= 4294967295ULL), std::uint32_t, std::size_t>>>;

template <class K, class Compare, class Key, class Iter, class ConstIter>
concept heterogeneous_key = requires { typename Compare::is_transparent; } &&
                            std::predicate<Compare const &, K const &, Key const &> &&
                            std::predicate<Compare const &, Key const &, K const &> &&
                            (!std::convertible_to<K, Iter>) &&
                            (!std::convertible_to<K, ConstIter>);

/// @brief Adapts a key comparator into a value comparator for maps.
///
/// `std::map::value_compare` compares two `value_type` objects through their
/// keys; the engine only needs the call operator.
template <class Compare, class ValueType>
class map_value_compare
{
public:
  constexpr explicit map_value_compare(Compare const &comp) noexcept(std::is_nothrow_copy_constructible_v<Compare>)
      : comp_ { comp }
  {
  }

  constexpr bool operator() (ValueType const &lhs, ValueType const &rhs) const
  {
    return comp_(lhs.first, rhs.first);
  }

private:
  [[no_unique_address]] Compare comp_;
};

// ---------------------------------------------------------------------------
// Node layout and slot access
// ---------------------------------------------------------------------------

/// @brief Common prefix of every node, independent of flavor.
///
/// Keeping the header in one place means both flavors share the
/// parent/position/count/leaf bookkeeping and its constructor instead of
/// duplicating it per layout specialization.
///
/// @tparam NodePointer Pointer type stored in `parent`; it is the flavor's
///                     `node_base *`, which is still incomplete here.
/// @tparam CountType   Node-local count/position type.
template <class NodePointer, class CountType>
struct btree_node_header
{
  NodePointer parent;        ///< Owning internal node; null for the root.
  CountType position;        ///< Index of this node in `parent->children`.
  CountType count;           ///< Live value slots, or separator keys.
  bool leaf;                 ///< Whether the dynamic type is `leaf_node`.

  constexpr btree_node_header(NodePointer parent_ = nullptr, CountType position_ = 0, CountType count_ = 0,
                              bool leaf_ = false) noexcept
      : parent { parent_ }
      , position { position_ }
      , count { count_ }
      , leaf { leaf_ }
  {
  }

  [[nodiscard]] constexpr bool is_leaf() const noexcept { return leaf; }
};

/// @brief Data layout of a node family: node types and their static shape.
///
/// @details
/// A layout owns data only; slot access lives in `btree_node_access`. The two
/// specializations differ exactly where the flavor requires it:
///
/// - `b_tree`: `node_base` carries the value array, so leaves and internal
///   nodes address values at the same offset. `leaf_node` adds nothing and
///   `internal_node` adds only the child array.
/// - `b_plus_tree`: `node_base` is a header only; `leaf_node` adds the value
///   array plus the leaf chain, and `internal_node` adds separator keys plus the
///   child array.
///
/// Both node kinds still carry the runtime `leaf` flag because the engine holds
/// `node_base *` for parents and children and must distinguish the kinds while
/// descending. The flag is per node, never per element.
///
/// @par B+ separator invariant
/// For `b_plus_tree`, `internal_node::keys[i]` is defined as **the minimum key of
/// the subtree rooted at `children[i + 1]`**. Routing therefore uses
/// `upper_bound` over the separators to pick the child. The mutation layer
/// maintains "every separator equals the first key of its right subtree" on
/// every split, rotation, redistribution, and merge.
template <btree_flavor Flavor, btree_traits Traits, std::size_t N>
struct btree_node_layout;

template <btree_traits Traits, std::size_t N>
struct btree_node_layout<btree_flavor::b_tree, Traits, N>
{
  using traits_type     = Traits;
  using key_type        = typename Traits::key_type;
  using value_type      = typename Traits::value_type;
  using size_type       = std::size_t;
  using node_count_type = btree_node_count_type<N>;
  using value_slot_type = untagged_union_storage<value_type>;
  using key_slot_type   = untagged_union_storage<key_type>;

  struct node_base;
  using header_type = btree_node_header<node_base *, node_count_type>;

  /// @brief B-tree node prefix; both node kinds share the value array.
  struct node_base : header_type
  {
    // `N` slots, not `N - 1`: the extra slot is the insertion overflow that
    // bottom-up splitting consumes before restoring the legal maximum.
    value_slot_type values[N];

    constexpr node_base(node_base *parent_ = nullptr, node_count_type position_ = 0, bool leaf_ = false) noexcept
        : header_type { parent_, position_, 0, leaf_ }
    {
    }
  };

  /// @brief Terminal node; the layout is the shared prefix, so no members.
  struct leaf_node : node_base
  {
    constexpr leaf_node(node_base *parent_ = nullptr, node_count_type position_ = 0) noexcept
        : node_base { parent_, position_, true }
    {
    }
  };

  /// @brief Branch node; values are interleaved with the children they separate.
  struct internal_node : node_base
  {
    node_base *children[N + 1]; ///< one extra child for the transient overflow

    constexpr internal_node(node_base *parent_ = nullptr, node_count_type position_ = 0) noexcept
        : node_base { parent_, position_, false }
    {
      children[0] = nullptr;
    }
  };

  static constexpr bool values_in_internal_nodes = true;  ///< Internal values are real elements.
  static constexpr bool leaf_linked              = false; ///< B-tree leaves are not chained.
};

template <btree_traits Traits, std::size_t N>
struct btree_node_layout<btree_flavor::b_plus_tree, Traits, N>
{
  using traits_type     = Traits;
  using key_type        = typename Traits::key_type;
  using value_type      = typename Traits::value_type;
  using size_type       = std::size_t;
  using node_count_type = btree_node_count_type<N>;
  using value_slot_type = untagged_union_storage<value_type>;
  using key_slot_type   = untagged_union_storage<key_type>;

  struct node_base;
  using header_type = btree_node_header<node_base *, node_count_type>;

  /// @brief B+ tree node prefix; payload lives only in the concrete node.
  struct node_base : header_type
  {
    constexpr node_base(node_base *parent_ = nullptr, node_count_type position_ = 0, bool leaf_ = false) noexcept
        : header_type { parent_, position_, 0, leaf_ }
    {
    }
  };

  /// @brief Terminal node; values plus the sibling links that form the chain.
  struct leaf_node : node_base
  {
    // `N` slots: see the B-tree leaf comment (one overflow slot for bottom-up split).
    value_slot_type values[N];
    leaf_node *next_leaf = nullptr;
    leaf_node *prev_leaf = nullptr;

    constexpr leaf_node(node_base *parent_ = nullptr, node_count_type position_ = 0) noexcept
        : node_base { parent_, position_, true }
    {
    }
  };

  /// @brief Branch node; separator keys plus child pointers, no values.
  struct internal_node : node_base
  {
    key_slot_type keys[N];
    node_base *children[N + 1]; ///< one extra child for the transient overflow

    constexpr internal_node(node_base *parent_ = nullptr, node_count_type position_ = 0) noexcept
        : node_base { parent_, position_, false }
    {
      children[0] = nullptr;
    }
  };

  static constexpr bool values_in_internal_nodes = false; ///< Internal slots hold separators, not elements.
  static constexpr bool leaf_linked              = true;  ///< Leaves form a doubly-linked chain.
};

/// @brief Flavor-independent slot access over a concrete layout.
///
/// @details
/// The node pointer type is the static kind tag: overload and template
/// resolution select leaf versus internal access at compile time, so hot paths
/// never test `is_leaf()` per probe and no `_as<IsLeaf>` mirror of every
/// accessor is needed.
///
/// For `b_tree`, `value_slots` / `value_at` / `emplace_value` / `destroy_value`
/// accept `node_base *` directly: values live in the shared prefix, so both
/// node kinds use the same offset with no downcast and no branch. For
/// `b_plus_tree` the same functions downcast `node_base *` to `leaf_node *`;
/// the flavor invariant that value positions only ever name leaves makes that
/// a static cast. A debug assertion documents the invariant, and release
/// builds pay nothing.
///
/// `key_at` is the one accessor that is genuinely node-kind dependent for
/// `b_plus_tree` (leaf values versus internal separators), so it is a function
/// template over the concrete node type. Passing an internal node for a B+ tree
/// resolves to the separator branch; the value branch statically rejects it.
template <class Layout>
struct btree_node_access : Layout
{
  using layout = Layout;

  using typename layout::traits_type;
  using typename layout::key_type;
  using typename layout::value_type;
  using typename layout::size_type;
  using typename layout::node_count_type;
  using typename layout::value_slot_type;
  using typename layout::key_slot_type;
  using typename layout::node_base;
  using typename layout::leaf_node;
  using typename layout::internal_node;

  using layout::values_in_internal_nodes;
  using layout::leaf_linked;

  /// @brief Base of the contiguous value-slot array of a value-bearing node.
  ///
  /// For a B-tree that is any node; for a B+ tree it must be a leaf. Exposing
  /// the raw slot array lets the engine relocate a whole run with one memmove
  /// for trivially copyable slots instead of destroy+construct per element.
  [[nodiscard]] static constexpr value_slot_type *value_slots(node_base *node) noexcept
  {
    if constexpr (values_in_internal_nodes) {
      return node->values;
    } else {
      assert(node->is_leaf() && "b_plus_tree stores values only in leaves");
      return static_cast<leaf_node *>(node)->values;
    }
  }

  [[nodiscard]] static constexpr value_slot_type const *value_slots(node_base const *node) noexcept
  {
    if constexpr (values_in_internal_nodes) {
      return node->values;
    } else {
      assert(node->is_leaf() && "b_plus_tree stores values only in leaves");
      return static_cast<leaf_node const *>(node)->values;
    }
  }

  [[nodiscard]] static constexpr value_type &value_at(node_base *node, size_type index) noexcept
  {
    return value_slots(node)[index].get();
  }

  [[nodiscard]] static constexpr value_type const &value_at(node_base const *node, size_type index) noexcept
  {
    return value_slots(node)[index].get();
  }

  /// @brief Key view of a value slot or of a B+ separator slot.
  ///
  /// `Node` is deduced from the caller's pointer and therefore acts as the
  /// compile-time kind tag. For `b_plus_tree` an internal node selects the
  /// separator branch, and a bare `node_base` is rejected: the caller must
  /// resolve the runtime kind once and pass a concrete pointer.
  ///
  /// @note Callers holding a `node_base *` whose kind is only known at runtime
  ///       must branch on `is_leaf()` once and pass the concrete pointer. The
  ///       accessors never re-check the kind per element.
  template <class Node>
  [[nodiscard]] static constexpr key_type const &key_at(Node const *node, size_type index) noexcept
  {
    if constexpr (!values_in_internal_nodes && std::is_same_v<Node, internal_node>) {
      return node->keys[index].get();
    } else {
      static_assert(values_in_internal_nodes || !std::is_same_v<Node, node_base>,
                    "b_plus_tree key access requires a concrete leaf_node or internal_node pointer");
      return traits_type::key_of(value_at(static_cast<node_base const *>(node), index));
    }
  }

  template <class Alloc, class... Args>
  [[nodiscard]] static constexpr value_type &emplace_value(Alloc &alloc, node_base *node, size_type index, Args &&...args)
  {
    return value_slots(node)[index].construct_with_allocator(alloc, std::forward<Args>(args)...);
  }

  template <class Alloc>
  static constexpr void destroy_value(Alloc &alloc, node_base *node, size_type index) noexcept
  {
    value_slots(node)[index].destroy_with_allocator(alloc);
  }

  template <class Alloc, class... Args>
  [[nodiscard]] static constexpr value_type &emplace_slot(Alloc &alloc, value_slot_type *slots, size_type index, Args &&...args)
  {
    return slots[index].construct_with_allocator(alloc, std::forward<Args>(args)...);
  }

  template <class Alloc>
  static constexpr void destroy_slot(Alloc &alloc, value_slot_type *slots, size_type index) noexcept
  {
    slots[index].destroy_with_allocator(alloc);
  }

  /// @brief Base of the contiguous separator-key array (B+ tree only).
  ///
  /// Accepts `node_base *` as well as `internal_node *` because the engine's
  /// cold-path key helpers are written against the generic node pointer; the
  /// debug assertion still rejects a leaf. Key access in hot search paths goes
  /// through `key_at`, which is statically typed.
  template <class Node>
  [[nodiscard]] static constexpr key_slot_type *key_slots(Node *node) noexcept
  requires (!values_in_internal_nodes && std::is_convertible_v<Node *, node_base *> &&
            !std::is_same_v<Node, leaf_node>)
  {
    assert(!node->is_leaf() && "b_plus_tree separators live only in internal nodes");
    return static_cast<internal_node *>(node)->keys;
  }

  template <class Node, class Alloc, class... Args>
  [[nodiscard]] static constexpr key_type &emplace_key(Alloc &alloc, Node *node, size_type index, Args &&...args)
  requires (!values_in_internal_nodes && std::is_convertible_v<Node *, node_base *> &&
            !std::is_same_v<Node, leaf_node>)
  {
    assert(!node->is_leaf() && "b_plus_tree separators live only in internal nodes");
    return static_cast<internal_node *>(node)->keys[index].construct_with_allocator(alloc, std::forward<Args>(args)...);
  }

  template <class Node, class Alloc>
  static constexpr void destroy_key(Alloc &alloc, Node *node, size_type index) noexcept
  requires (!values_in_internal_nodes && std::is_convertible_v<Node *, node_base *> &&
            !std::is_same_v<Node, leaf_node>)
  {
    assert(!node->is_leaf() && "b_plus_tree separators live only in internal nodes");
    static_cast<internal_node *>(node)->keys[index].destroy_with_allocator(alloc);
  }

  /// @brief Child pointer at `index` in `[0, count]`.
  [[nodiscard]] static constexpr node_base *child_at(internal_node *node, size_type index) noexcept
  {
    return node->children[index];
  }

  [[nodiscard]] static constexpr node_base const *child_at(internal_node const *node, size_type index) noexcept
  {
    return node->children[index];
  }

  template <class Leaf>
  [[nodiscard]] static constexpr Leaf *next_leaf_node(Leaf *node) noexcept
  requires (leaf_linked && std::is_same_v<std::remove_const_t<Leaf>, leaf_node>)
  {
    return node->next_leaf;
  }

  template <class Leaf>
  [[nodiscard]] static constexpr Leaf *prev_leaf_node(Leaf *node) noexcept
  requires (leaf_linked && std::is_same_v<std::remove_const_t<Leaf>, leaf_node>)
  {
    return node->prev_leaf;
  }

  /// @brief First leaf reached by always taking child 0.
  [[nodiscard]] static constexpr node_base *subtree_leftmost(node_base *node) noexcept
  {
    while (!node->is_leaf()) node = child_at(static_cast<internal_node *>(node), 0);
    return node;
  }

  [[nodiscard]] static constexpr node_base const *subtree_leftmost(node_base const *node) noexcept
  {
    while (!node->is_leaf()) node = child_at(static_cast<internal_node const *>(node), 0);
    return node;
  }

  /// @brief Last leaf reached by always taking child `count`.
  [[nodiscard]] static constexpr node_base *subtree_rightmost(node_base *node) noexcept
  {
    while (!node->is_leaf()) node = child_at(static_cast<internal_node *>(node), node->count);
    return node;
  }

  [[nodiscard]] static constexpr node_base const *subtree_rightmost(node_base const *node) noexcept
  {
    while (!node->is_leaf()) node = child_at(static_cast<internal_node const *>(node), node->count);
    return node;
  }
};

/// @brief Compile-time node policy: layout plus flavor-independent access.
///
/// The policy is an alias rather than a third class hierarchy: the layout
/// specialization owns the data, and `btree_node_access` adds the accessors
/// exactly once for both flavors. Engine code keeps naming
/// `btree_node_policy<Flavor, Traits, N>`.
template <btree_flavor Flavor, btree_traits Traits, std::size_t N>
using btree_node_policy = btree_node_access<btree_node_layout<Flavor, Traits, N>>;

// ---------------------------------------------------------------------------
// Bidirectional iterator
// ---------------------------------------------------------------------------

template <btree_traits Traits, bool Const>
using iterator_reference_t = std::conditional_t<Const || (!Traits::is_map), typename Traits::const_reference, typename Traits::reference>;

/// @brief Bidirectional iterator shared by every ordered container flavor.
///
/// @details
/// The iterator stores only `(node, position)`. `end()` is anchored at the
/// rightmost leaf with `position == -1`, so `operator--` on `end()` is O(1) and
/// the iterator stays two words wide; `operator++` on the last element writes
/// that same marker. An empty container represents `end()` as `(nullptr, 0)`.
///
/// @warning Packed node slots mean insertion and erasure may invalidate
///          iterators and references to the elements they relocate (the shifted
///          suffix of the target node, nodes participating in a split/merge, and
///          `end()` when the rightmost leaf is replaced or merged away); all
///          other iterators and references stay valid.
///
/// For `b_tree` a position addresses a value inside either a leaf or an internal
/// node; advancing therefore walks the in-order sequence via parent pointers. For
/// `b_plus_tree` every position is in a leaf and advancing hops the leaf chain.
/// The two behaviors are selected at compile time from the node policy, never at
/// runtime.
///
/// This is a *bidirectional* iterator: it deliberately exposes no `+=`, `-=`,
/// `iterator - iterator`, or ordering comparison, exactly like `std::map`. Such
/// operations would imply random access that a tree cannot provide.
///
/// @tparam Traits Container traits (value model + flavor).
/// @tparam N      Fanout; selects the node layout.
/// @tparam Const  Whether this is a const iterator.
template <btree_traits Traits, std::size_t N, bool Const>
class btree_iterator : public containers_detail::reference_pointer_traits<iterator_reference_t<Traits, Const>>
{
  // The engine builds iterators from private node/position data; the mutable
  // and const instantiations also exchange state in the converting constructor.
  template <btree_traits, std::size_t, class, class>
  friend class ::stdex::btree;
  template <btree_traits, std::size_t, bool>
  friend class btree_iterator;

  using policy        = btree_node_policy<Traits::flavor, Traits, N>;
  using node_base     = typename policy::node_base;
  using leaf_node     = typename policy::leaf_node;
  using internal_node = typename policy::internal_node;

public:
  using iterator_category = std::bidirectional_iterator_tag;
  using iterator_concept  = std::bidirectional_iterator_tag;
  using value_type        = typename Traits::value_type;
  using difference_type   = std::ptrdiff_t;

  using reference = iterator_reference_t<Traits, Const>;
  using arrow_proxy = containers_detail::arrow_proxy<btree_iterator<Traits, N, Const>, reference>;

  constexpr btree_iterator() noexcept
      : node_ { nullptr }
      , position_ { 0 }
  {
  }

  template <bool OtherConst>
  requires (Const && (!OtherConst))
  constexpr btree_iterator(btree_iterator<Traits, N, OtherConst> const &other) noexcept
      : node_ { other.node_ }
      , position_ { other.position_ }
  {
  }

  [[nodiscard]] constexpr reference operator* () const noexcept
  {
    assert(node_ != nullptr && position_ >= 0 && position_ < static_cast<difference_type>(node_->count) &&
           "dereference of end() iterator");
    if constexpr (Const) {
      return Traits::to_const_reference(policy::value_at(node_, static_cast<std::size_t>(position_)));
    } else {
      return Traits::to_reference(policy::value_at(node_, static_cast<std::size_t>(position_)));
    }
  }

  [[nodiscard]] constexpr auto operator->() const noexcept
  {
    if constexpr (std::is_reference_v<reference>) {
      return std::addressof(operator* ());
    } else {
      return arrow_proxy { operator* () };
    }
  }

  constexpr btree_iterator &operator++ () noexcept
  {
    increment_();
    return *this;
  }

  constexpr btree_iterator operator++ (int) noexcept
  {
    auto tmp = *this;
    increment_();
    return tmp;
  }

  constexpr btree_iterator &operator-- () noexcept
  {
    decrement_();
    return *this;
  }

  constexpr btree_iterator operator-- (int) noexcept
  {
    auto tmp = *this;
    decrement_();
    return tmp;
  }

  // Same-type comparison only, matching the unordered_flat iterators.
  // A const_iterator carries no state that an iterator lacks, so the mixed
  // forms come from the implicit iterator -> const_iterator conversion.
  // Templating the operator over `C2` (btree_iterator<Traits, N, C2>) instead
  // makes the friend declared in the `Const == false` specialization read the
  // `Const == true` one's private state, which MSVC rejects: a hidden friend
  // is not a member, so the mutual `friend class btree_iterator` grants do
  // not reach it.
  friend constexpr bool operator== (btree_iterator const &lhs, btree_iterator const &rhs) noexcept
  {
    return lhs.node_ == rhs.node_ && lhs.position_ == rhs.position_;
  }

  friend constexpr bool operator!= (btree_iterator const &lhs, btree_iterator const &rhs) noexcept
  {
    return !(lhs == rhs);
  }

private:
  constexpr void increment_() noexcept
  {
    if (node_ == nullptr || position_ < 0) return; // ++end() is undefined; keep it a no-op

    if constexpr (policy::leaf_linked) {
      if (position_ + 1 < static_cast<difference_type>(node_->count)) {
        ++position_;
        return;
      }
      auto *const leaf = static_cast<leaf_node *>(node_);
      if (leaf->next_leaf != nullptr) {
        node_     = leaf->next_leaf;
        position_ = 0;
      } else {
        position_ = -1; // Keep node_ at the rightmost leaf as the end anchor.
      }
    } else {
      if (!node_->is_leaf()) {
        node_     = policy::subtree_leftmost(policy::child_at(static_cast<internal_node *>(node_), static_cast<std::size_t>(position_) + 1));
        position_ = 0;
        return;
      }
      if (position_ + 1 < static_cast<difference_type>(node_->count)) {
        ++position_;
        return;
      }
      // Leaf exhausted: climb until some ancestor has a value past the child we came from.
      for (node_base *n = node_; n->parent != nullptr; n = n->parent) {
        auto *const parent = static_cast<internal_node *>(n->parent);
        auto const index   = static_cast<difference_type>(n->position);
        if (index < static_cast<difference_type>(parent->count)) {
          node_     = parent;
          position_ = index;
          return;
        }
      }
      position_ = -1; // node_ is the rightmost leaf of the tree.
    }
  }

  constexpr void decrement_() noexcept
  {
    if (node_ == nullptr) return; // --end() on an empty tree is undefined

    if (position_ < 0) {
      assert(node_->count > 0 && "empty node cannot anchor end()");
      position_ = static_cast<difference_type>(node_->count) - 1;
      return;
    }

    if constexpr (policy::leaf_linked) {
      if (position_ > 0) {
        --position_;
        return;
      }
      auto *const leaf = static_cast<leaf_node *>(node_);
      if (leaf->prev_leaf != nullptr) {
        node_     = leaf->prev_leaf;
        position_ = static_cast<difference_type>(node_->count) - 1;
      }
    } else {
      if (!node_->is_leaf()) {
        node_     = policy::subtree_rightmost(policy::child_at(static_cast<internal_node *>(node_), static_cast<std::size_t>(position_)));
        position_ = static_cast<difference_type>(node_->count) - 1;
        return;
      }
      if (position_ > 0) {
        --position_;
        return;
      }
      // Climb until some ancestor has a value before the child we came from.
      for (node_base *n = node_; n->parent != nullptr; n = n->parent) {
        auto *const parent = static_cast<internal_node *>(n->parent);
        auto const index   = static_cast<difference_type>(n->position);
        if (index > 0) {
          node_     = parent;
          position_ = index - 1;
          return;
        }
      }
      // --begin() is undefined; leave the iterator untouched.
    }
  }

private:
  constexpr btree_iterator(node_base *node, difference_type position) noexcept
      : node_ { node }
      , position_ { position }
  {
  }

  node_base *node_;          ///< Current node; null only for an empty tree's end().
  difference_type position_; ///< Element index; -1 is the non-empty end() marker.
};

// ---------------------------------------------------------------------------
// Default fanout
// ---------------------------------------------------------------------------

/// @brief `sizeof` the leaf node of `Traits` with fanout `N`.
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_leaf_node_size = sizeof(typename btree_node_policy<Traits::flavor, Traits, N>::leaf_node);

/// @brief `sizeof` the internal node of `Traits` with fanout `N`.
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_internal_node_size = sizeof(typename btree_node_policy<Traits::flavor, Traits, N>::internal_node);

/// @brief Larger of the two node footprints; the fanout budget must cover both.
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_node_size = (btree_leaf_node_size<Traits, N> > btree_internal_node_size<Traits, N>)
                                                  ? btree_leaf_node_size<Traits, N>
                                                  : btree_internal_node_size<Traits, N>;

/// @brief Binary search for the largest even fanout index `k` in `[Low, High]`
///        whose `N = 4 + 2 * k` fits the 256-byte node budget.
///
/// Both node kinds must fit: otherwise a B-tree's internal nodes (value slots
/// plus child pointers) silently overshoot the cache-line target even when the
/// leaves fit.
template <btree_traits Traits, std::size_t Low, std::size_t High>
consteval std::size_t find_btree_fanout_in_range()
{
  if constexpr (Low == High) {
    return 4 + 2 * Low;
  } else {
    constexpr std::size_t mid = Low + (High - Low + 1) / 2;
    if constexpr (btree_node_size<Traits, 4 + 2 * mid> <= 256) {
      return find_btree_fanout_in_range<Traits, mid, High>();
    } else {
      return find_btree_fanout_in_range<Traits, Low, mid - 1>();
    }
  }
}

/// @brief Largest even fanout whose leaf and internal nodes fit the budget
///        (at least four).
///
/// Only even fanouts are considered because the median split needs an even
/// overflow count. If even `N = 4` does not fit (very large value type), 4 is
/// still returned; the engine's `static_assert` then documents the minimum
/// legal fanout instead of the search silently clamping to something
/// arithmetically valid but semantically unusable. With a 256-byte budget,
/// even fanouts above 254 cannot fit, so the binary search needs only a handful
/// of policy instantiations instead of a linear scan.
template <btree_traits Traits>
consteval std::size_t find_btree_fanout()
{
  constexpr std::size_t max_even_below_count_limit = 254;
  constexpr std::size_t max_k = (max_even_below_count_limit - 4) / 2;
  if constexpr (btree_node_size<Traits, 4> <= 256) {
    return find_btree_fanout_in_range<Traits, 0, max_k>();
  } else {
    return 4;
  }
}
} // namespace btree_detail

// ---------------------------------------------------------------------------
// Default fanout
// ---------------------------------------------------------------------------

/**
 * @brief Default fanout derived from the larger of the leaf/internal node byte
 *        footprints (4 × 64B cache lines).
 */
template <btree_traits Traits>
inline constexpr std::size_t btree_default_fanout = btree_detail::find_btree_fanout<Traits>();

namespace btree_detail
{
// ---------------------------------------------------------------------------
// Test-only access (white-box node construction)
// ---------------------------------------------------------------------------

/// @brief Grants tests supervised access to the engine's node layer.
///
/// The tests use it to build leaves and internal nodes directly, inspect the
/// node graph, and run the structural invariant checker (`verify`). Keeping
/// these white-box operations here leaves the container's public surface free
/// of diagnostics that depend on node internals. It is not part of the public
/// API.
template <class Tree>
struct btree_access
{
  using tree_type       = Tree;
  using policy          = typename Tree::node_policy;
  using node_base       = typename Tree::node_base;
  using leaf_node       = typename Tree::leaf_node;
  using internal_node   = typename Tree::internal_node;
  using node_count_type = typename Tree::node_count_type;
  using key_type        = typename Tree::key_type;
  using value_type      = typename Tree::value_type;
  using size_type       = typename Tree::size_type;

  /// @brief Root node of `tree` (may be null).
  static node_base *root(Tree const &tree) { return tree.root_; }

  /// @brief Allocates and initializes a leaf owned by `tree`.
  static node_base *make_leaf_node(Tree &tree, node_base *parent, std::size_t position)
  {
    return tree.make_leaf_node_(parent, static_cast<node_count_type>(position));
  }

  /// @brief Allocates and initializes an internal node owned by `tree`.
  static node_base *make_internal_node(Tree &tree, node_base *parent, std::size_t position)
  {
    return tree.make_internal_node_(parent, static_cast<node_count_type>(position));
  }

  /// @brief Installs root/leftmost/rightmost/size bookkeeping directly.
  static void set_tree(Tree &tree, node_base *root, node_base *leftmost, node_base *rightmost, std::size_t size)
  {
    tree.root_      = root;
    tree.leftmost_  = leftmost;
    tree.rightmost_ = rightmost;
    tree.size_      = size;
  }

  /// @brief Sets the B+ leaf chain; a no-op for a plain B-tree.
  static void set_leaf_links(node_base *leaf, node_base *prev, node_base *next)
  {
    if constexpr (policy::leaf_linked) {
      auto *self      = static_cast<leaf_node *>(leaf);
      self->prev_leaf = static_cast<leaf_node *>(prev);
      self->next_leaf = static_cast<leaf_node *>(next);
    } else {
      (void) leaf;
      (void) prev;
      (void) next;
    }
  }

  /// @brief Writes a child pointer (parent/position bookkeeping is not updated).
  static void set_child(internal_node *node, std::size_t index, node_base *child) { node->children[index] = child; }

  /// @brief Writes the node's live prefix length.
  static void set_count(node_base *node, std::size_t count) { node->count = static_cast<node_count_type>(count); }

  /// @brief Constructs a value slot through the node policy using the tree's allocator.
  template <class... Args>
  static value_type &emplace_value(Tree &tree, node_base *node, std::size_t index, Args &&...args)
  {
    return policy::emplace_value(tree.alloc_, node, index, std::forward<Args>(args)...);
  }

  /// @brief Constructs a B+ separator slot through the node policy using the tree's allocator.
  template <class... Args>
  static typename Tree::key_type &emplace_key(Tree &tree, node_base *node, std::size_t index, Args &&...args)
  {
    return policy::emplace_key(tree.alloc_, node, index, std::forward<Args>(args)...);
  }

  /// @brief Destroys a value slot through the node policy using the tree's allocator.
  static void destroy_value(Tree &tree, node_base *node, std::size_t index) noexcept
  {
    policy::destroy_value(tree.alloc_, node, index);
  }

  /// @brief Destroys a B+ separator slot through the node policy using the tree's allocator.
  static void destroy_key(Tree &tree, node_base *node, std::size_t index) noexcept
  {
    policy::destroy_key(tree.alloc_, node, index);
  }

  /// @brief Destroys a whole subtree using the tree's allocator.
  static void destroy_subtree(Tree &tree, node_base *node) { tree.destroy_subtree_(node); }

  /// @brief Throws `std::logic_error` if any structural invariant is violated.
  ///
  /// Checked: node occupancy bounds, key ordering and ancestor bounds, uniform
  /// leaf depth, child/parent/position back-pointers, `size_` agreement, cached
  /// leftmost/rightmost agreement, and (for B+) the separator == first-key-of-
  /// right-subtree invariant plus leaf-chain consistency.
  ///
  /// This lives here rather than on the engine because it is white-box
  /// diagnostic machinery: it walks node internals and is not part of the
  /// container's public surface.
  static void verify(Tree const &tree)
  {
    if (tree.root_ == nullptr) {
      if (tree.size_ != 0) {
        throw std::logic_error("btree::verify: empty tree with non-zero size");
      }
      if (tree.leftmost_ != nullptr || tree.rightmost_ != nullptr) {
        throw std::logic_error("btree::verify: empty tree with non-null cached leaves");
      }
      return;
    }
    if (tree.size_ == 0) {
      throw std::logic_error("btree::verify: empty tree with non-null root");
    }
    if (tree.leftmost_ == nullptr || tree.rightmost_ == nullptr) {
      throw std::logic_error("btree::verify: non-empty tree without cached leaves");
    }

    size_type counted    = 0;
    size_type leaf_depth = 0;
    bool have_leaf       = false;
    if (!verify_node_(tree, tree.root_, nullptr, nullptr, 0, leaf_depth, have_leaf, counted)) {
      throw std::logic_error("btree::verify: node invariant violated");
    }
    if (counted != tree.size_) {
      throw std::logic_error("btree::verify: cached size does not match element count");
    }
    if (policy::subtree_leftmost(tree.root_) != tree.leftmost_) {
      throw std::logic_error("btree::verify: stale leftmost cache");
    }
    if (policy::subtree_rightmost(tree.root_) != tree.rightmost_) {
      throw std::logic_error("btree::verify: stale rightmost cache");
    }

    if constexpr (policy::leaf_linked) verify_leaf_chain_(tree);
  }

private:
  /// @brief Recursively checks the subtree rooted at `node`.
  ///
  /// `lower`/`upper` are the bounds inherited from ancestors. A B-tree value is
  /// strictly inside them; a B+ leaf's first key may equal `lower` because
  /// separators are the minimum of the subtree they name.
  [[nodiscard]] static bool verify_node_(Tree const &tree, node_base const *node, key_type const *lower,
                                         key_type const *upper, size_type depth, size_type &leaf_depth,
                                         bool &have_leaf_depth, size_type &counted)
  {
    if (node == nullptr) return false;
    if (static_cast<size_type>(node->count) > Tree::max_values_per_node) return false;
    if (node != tree.root_ && static_cast<size_type>(node->count) < Tree::min_values_per_node) return false;

    if (node->is_leaf()) {
      if (!have_leaf_depth) {
        leaf_depth      = depth;
        have_leaf_depth = true;
      } else if (leaf_depth != depth) {
        return false;
      }
      auto const *const leaf = static_cast<leaf_node const *>(node);
      for (size_type i = 0; i < static_cast<size_type>(node->count); ++i) {
        key_type const &key = policy::key_at(leaf, i);
        bool const lower_ok = (lower == nullptr) || (policy::leaf_linked ? !tree.comp_(key, *lower) : tree.comp_(*lower, key));
        bool const upper_ok = (upper == nullptr) || tree.comp_(key, *upper);
        if (!lower_ok || !upper_ok) return false;
        if (i > 0 && !tree.comp_(policy::key_at(leaf, i - 1), key)) return false;
        ++counted;
      }
      return true;
    }

    internal_node const *in = static_cast<internal_node const *>(node);
    // An internal node always owns at least one child; with `count == 0` the
    // back-pointer loop below would accept an uninitialised child array.
    if (node->count == 0) return false;
    for (size_type j = 0; j <= static_cast<size_type>(node->count); ++j) {
      node_base const *child = policy::child_at(in, j);
      if (child == nullptr) return false;
      if (child->parent != node) return false;
      if (static_cast<size_type>(child->position) != j) return false;
    }

    if constexpr (policy::values_in_internal_nodes) {
      key_type const *running_lower = lower;
      for (size_type j = 0; j <= static_cast<size_type>(node->count); ++j) {
        key_type const *child_upper = (j < static_cast<size_type>(node->count)) ? &policy::key_at(in, j) : upper;
        if (!verify_node_(tree, policy::child_at(in, j), running_lower, child_upper, depth + 1, leaf_depth, have_leaf_depth, counted)) {
          return false;
        }
        if (j < static_cast<size_type>(node->count)) {
          key_type const &key = policy::key_at(in, j);
          if (running_lower != nullptr && !tree.comp_(*running_lower, key)) return false;
          if (upper != nullptr && !tree.comp_(key, *upper)) return false;
          running_lower = &policy::key_at(in, j);
          ++counted;
        }
      }
    } else {
      // B+ internal node: keys are separators, keys[j] == min of subtree j+1.
      // Validate separator ordering/bounds first, but defer reading a child's
      // first key until that child has passed verify_node_ so a malformed
      // empty leaf is rejected instead of reading a dead slot.
      for (size_type j = 0; j < static_cast<size_type>(node->count); ++j) {
        key_type const &key = policy::key_at(in, j);
        if (j > 0 && !tree.comp_(policy::key_at(in, j - 1), key)) return false;
        if (lower != nullptr && !tree.comp_(*lower, key)) return false;
        if (upper != nullptr && !tree.comp_(key, *upper)) return false;
      }
      for (size_type j = 0; j <= static_cast<size_type>(node->count); ++j) {
        key_type const *child_lower = (j == 0) ? lower : &policy::key_at(in, j - 1);
        key_type const *child_upper = (j < static_cast<size_type>(node->count)) ? &policy::key_at(in, j) : upper;
        if (!verify_node_(tree, policy::child_at(in, j), child_lower, child_upper, depth + 1, leaf_depth, have_leaf_depth, counted)) {
          return false;
        }
        if (j > 0) {
          auto const *const right = static_cast<leaf_node const *>(policy::subtree_leftmost(policy::child_at(in, j)));
          key_type const &first   = policy::key_at(right, 0);
          key_type const &key     = policy::key_at(in, j - 1);
          if (tree.comp_(first, key) || tree.comp_(key, first)) return false;
        }
      }
    }
    return true;
  }

  /// @brief Checks the B+ leaf links and cross-leaf ordering.
  ///
  /// Only reachable through `verify`'s `if constexpr (leaf_linked)` branch, so
  /// this body is never instantiated for the unlinked B-tree leaf layout.
  static void verify_leaf_chain_(Tree const &tree)
  {
    leaf_node const *leaf = static_cast<leaf_node const *>(tree.leftmost_);
    leaf_node const *prev = nullptr;
    size_type visited     = 0;
    while (leaf != nullptr) {
      // Every valid leaf holds at least one element, so more leaves than
      // elements means the chain cycles instead of reaching rightmost_.
      if (++visited > static_cast<size_type>(tree.size_)) {
        throw std::logic_error("btree::verify: B+ leaf chain contains a cycle");
      }
      if (leaf->prev_leaf != prev) throw std::logic_error("btree::verify: broken B+ leaf prev link");
      if (prev != nullptr && prev->count > 0 && leaf->count > 0) {
        key_type const &prev_last = policy::key_at(prev, static_cast<size_type>(prev->count) - 1);
        key_type const &first     = policy::key_at(leaf, 0);
        if (!tree.comp_(prev_last, first)) throw std::logic_error("btree::verify: B+ leaf chain not strictly ordered");
      }
      prev = leaf;
      leaf = leaf->next_leaf;
    }
    if (prev != tree.rightmost_) throw std::logic_error("btree::verify: B+ leaf chain does not end at rightmost cache");
  }
};
} // namespace btree_detail

// ---------------------------------------------------------------------------
// Node handle
// ---------------------------------------------------------------------------

/**
 * @brief Detached node handle for the ordered associative containers.
 *
 * The third parameter selects the map or set interface without requiring an
 * exact match against a concrete traits template; this keeps the engine usable
 * with custom traits.
 *
 * @tparam Traits    Value model and flavor.
 * @tparam Allocator Allocator that owns the detached element.
 * @tparam IsMap     Whether the handle exposes the map interface.
 */
template <btree_traits Traits, class Allocator, bool IsMap = Traits::is_map>
class node_handle;

template <btree_traits Traits, class Allocator>
class node_handle<Traits, Allocator, false>
{
  template <btree_traits, std::size_t, class, class>
  friend class btree;

public:
  using key_type       = typename Traits::key_type;
  using value_type     = typename Traits::value_type;
  using allocator_type = Allocator;

  constexpr node_handle() = default;
  constexpr node_handle(node_handle &&other) noexcept;
  constexpr ~node_handle() = default;
  constexpr node_handle &operator= (node_handle &&other) noexcept;

  [[nodiscard]] constexpr bool empty() const noexcept;
  explicit constexpr operator bool() const noexcept;

  [[nodiscard]] constexpr allocator_type get_allocator() const;

  [[nodiscard]] constexpr value_type &value() const;

private:
  template <class... Args>
  constexpr void construct_(allocator_type const &alloc, Args &&...args);

private:
  mutable union_storage<value_type> value_;
  [[no_unique_address]] allocator_type alloc_;
};

template <btree_traits Traits, class Allocator>
class node_handle<Traits, Allocator, true>
{
  template <btree_traits, std::size_t, class, class>
  friend class btree;

public:
  using key_type       = typename Traits::key_type;
  using mapped_type    = typename Traits::mapped_type;
  using value_type     = typename Traits::value_type;
  using allocator_type = Allocator;

  constexpr node_handle() = default;
  constexpr node_handle(node_handle &&other) noexcept;
  constexpr ~node_handle() = default;
  constexpr node_handle &operator= (node_handle &&other) noexcept;

  [[nodiscard]] constexpr bool empty() const noexcept;
  explicit constexpr operator bool() const noexcept;

  [[nodiscard]] constexpr allocator_type get_allocator() const;

  [[nodiscard]] constexpr key_type &key() const;
  [[nodiscard]] constexpr mapped_type &mapped() const;
  [[nodiscard]] constexpr value_type &value() const;

private:
  template <class... Args>
  constexpr void construct_(allocator_type const &alloc, Args &&...args);

private:
  mutable union_storage<value_type> value_;
  [[no_unique_address]] allocator_type alloc_;
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------
template <btree_traits Traits, std::size_t N = btree_default_fanout<Traits>,
          class Compare = std::less<typename Traits::key_type>, class Allocator = std::allocator<typename Traits::value_type>>
class btree
{
  static_assert(std::is_object_v<typename Traits::key_type>,
                "containers require object key types ([container.requirements])");
  static_assert(std::is_object_v<typename Traits::value_type>,
                "containers require object value types ([container.requirements])");
  static_assert(std::is_same_v<typename std::allocator_traits<Allocator>::value_type, typename Traits::value_type>,
                "allocator value_type must match the container value_type");

  static_assert(N >= 4 && N % 2 == 0, "fanout N must be even and at least 4 for a median-split B-tree");

  // The strong exception guarantee for a middle-of-node insert needs at
  // least one nothrow relocation primitive. When neither exists the combination
  // is rejected at compile time instead of leaving an undocumented dead slot.
  static_assert(std::is_nothrow_move_constructible_v<typename Traits::value_type> ||
                std::is_nothrow_copy_constructible_v<typename Traits::value_type>,
                "btree: value_type must be nothrow move-constructible or nothrow copy-constructible; "
                "use a flat map trait for a move-only/throwing const-key map value model");

  // B+ separator refresh copies a leaf key before replacing the separator; at
  // least one nothrow construction primitive is needed to commit the replace
  // without leaving a dead separator slot.
  static_assert(Traits::flavor != btree_flavor::b_plus_tree ||
                std::is_nothrow_move_constructible_v<typename Traits::key_type> ||
                std::is_nothrow_copy_constructible_v<typename Traits::key_type>,
                "b+ tree: key_type must be nothrow move-constructible or nothrow copy-constructible");

  // B+ separators are copies of leaf keys; without a copy-constructible key
  // the internal node cannot be built at all.
  static_assert(Traits::flavor != btree_flavor::b_plus_tree ||
                std::copy_constructible<typename Traits::key_type>,
                "b+ tree: key_type must be copy-constructible");

  // Top-down rebalancing copies the parent separator key before descending so
  // the child is guaranteed headroom when the mutation lands.
  static_assert(Traits::rebalance_direction != btree_rebalance_direction::top_down ||
                std::copy_constructible<typename Traits::key_type>,
                "top-down rebalancing: key_type must be copy-constructible");

  // Top-down erasure locates its target by re-descending on the copied key,
  // which cannot distinguish a specific occurrence among equivalent keys.
  static_assert(Traits::key_multiplicity != btree_key_multiplicity::multi ||
                Traits::rebalance_direction != btree_rebalance_direction::top_down,
                "multi containers require bottom-up rebalancing");

  template <class>
  friend struct btree_detail::btree_access;

public:
  using traits_type      = Traits;
  using allocator_type   = Allocator;
  using allocator_traits = std::allocator_traits<allocator_type>;
  using pointer          = typename allocator_traits::pointer;
  using const_pointer    = typename allocator_traits::const_pointer;
  using reference        = typename traits_type::reference;
  using const_reference  = typename traits_type::const_reference;
  using key_type         = typename traits_type::key_type;
  using value_type       = typename traits_type::value_type;
  using size_type        = typename allocator_traits::size_type;
  using difference_type  = typename allocator_traits::difference_type;
  using key_compare      = Compare;
  using value_compare    = std::conditional_t<
      traits_type::is_map,
      btree_detail::map_value_compare<key_compare, value_type>,
      key_compare>;
  
  using iterator = std::conditional_t<
      traits_type::is_map,
      btree_detail::btree_iterator<traits_type, N, false>,
      btree_detail::btree_iterator<traits_type, N, true>>;
  using const_iterator         = btree_detail::btree_iterator<traits_type, N, true>;
  using reverse_iterator       = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  using node_type = node_handle<traits_type, Allocator>;
  struct insert_return_type
  {
    iterator position; ///< Existing element when `inserted == false`, new one otherwise.
    bool inserted;     ///< Whether the handle was consumed.
    node_type node;    ///< The unconsumed handle when `inserted == false`.
  };

  using insert_result_type = std::conditional_t<
      traits_type::key_multiplicity == btree_key_multiplicity::multi,
      iterator,
      std::pair<iterator, bool>>;
  using node_insert_result_type = std::conditional_t<
      traits_type::key_multiplicity == btree_key_multiplicity::multi,
      iterator,
      insert_return_type>;

  struct extract_and_get_next_return_type
  {
    node_type node; ///< The detached element; empty when `next` came from `end()`.
    iterator next;  ///< Successor of the detached position.
  };

  static constexpr btree_flavor flavor               = traits_type::flavor;
  static constexpr auto insert_overflow_action       = traits_type::insert_overflow_action;
  static constexpr auto erase_underflow_action       = traits_type::erase_underflow_action;
  static constexpr auto rebalance_direction          = traits_type::rebalance_direction;
  static constexpr auto key_multiplicity             = traits_type::key_multiplicity;
  static constexpr bool is_multi                     = key_multiplicity == btree_key_multiplicity::multi;
  static constexpr std::size_t fanout                = N;
  static constexpr std::size_t max_values_per_node   = fanout - 1;
  static constexpr std::size_t min_values_per_node   = max_values_per_node / 2;
  static constexpr std::size_t min_children_per_node = min_values_per_node + 1;

private:
  ///< Nodes are allocated as blocks derived from the public node layout. Keeping
  ///< the allocator's fancy pointer in the block preserves the exact allocation
  ///< pointer without charging raw-pointer allocators for an extra pointer per
  ///< node and without changing node_policy's layout or size.
  struct leaf_node_block;
  struct internal_node_block;
  using leaf_block_allocator_type       = typename allocator_traits::template rebind_alloc<leaf_node_block>;
  using leaf_block_allocator_traits     = std::allocator_traits<leaf_block_allocator_type>;
  using leaf_block_pointer              = typename leaf_block_allocator_traits::pointer;
  using internal_block_allocator_type   = typename allocator_traits::template rebind_alloc<internal_node_block>;
  using internal_block_allocator_traits = std::allocator_traits<internal_block_allocator_type>;
  using internal_block_pointer          = typename internal_block_allocator_traits::pointer;

  using node_policy     = btree_detail::btree_node_policy<traits_type::flavor, traits_type, N>;
  using node_base       = typename node_policy::node_base;
  using leaf_node       = typename node_policy::leaf_node;
  using internal_node   = typename node_policy::internal_node;
  using node_count_type = typename node_policy::node_count_type;
  using value_slot_type = typename node_policy::value_slot_type;

  ///< Linear search beats binary search only while a node is small.
  static constexpr std::size_t linear_search_max_values = 8;
  ///< Use linear search when a node holds no more than this many values.
  static constexpr bool use_linear_search = max_values_per_node <= linear_search_max_values;

  static constexpr bool is_pocca_v        = allocator_traits::propagate_on_container_copy_assignment::value;
  static constexpr bool is_pocma_v        = allocator_traits::propagate_on_container_move_assignment::value;
  static constexpr bool is_pocs_v         = allocator_traits::propagate_on_container_swap::value;
  static constexpr bool is_always_equal_v = allocator_traits::is_always_equal::value;

  ///< Sufficient condition for the split fast path: every value
  ///< relocation is nothrow, and for B+ trees separator keys are both
  ///< nothrow-movable and nothrow-copyable (a leaf split promotes a copy).
  ///< Single-element insert does not read this; insert_slot_at_ selects its
  ///< move/copy branch from the sharper `is_nothrow_*` traits directly.
  static constexpr bool relocation_all_nothrow =
      std::is_nothrow_move_constructible_v<value_type> &&
      (node_policy::values_in_internal_nodes ||
       (std::is_nothrow_move_constructible_v<key_type> && std::is_nothrow_copy_constructible_v<key_type>));

  [[nodiscard]] static constexpr bool allocators_equal_(allocator_type const &lhs, allocator_type const &rhs) noexcept
  {
    if constexpr (is_always_equal_v) {
      return true;
    } else {
      return lhs == rhs;
    }
  }

  // Stores the allocator's original pointer only when it is not a raw pointer;
  // a raw pointer is reconstructed from the block address for free.
  template <class Pointer, bool = std::is_pointer_v<Pointer>>
  struct stored_node_pointer
  {
    Pointer pointer_;

    constexpr explicit stored_node_pointer(Pointer pointer) noexcept(std::is_nothrow_copy_constructible_v<Pointer>)
        : pointer_ { pointer }
    {
    }

    [[nodiscard]] constexpr Pointer const &get() const noexcept { return pointer_; }
  };

  template <class Pointer>
  struct stored_node_pointer<Pointer, true>
  {
    constexpr explicit stored_node_pointer(Pointer) noexcept { }
  };

  struct leaf_node_block : leaf_node, stored_node_pointer<leaf_block_pointer>
  {
    constexpr leaf_node_block(leaf_block_pointer allocation, node_base *parent, node_count_type position)
        : leaf_node { parent, position }
        , stored_node_pointer<leaf_block_pointer> { allocation }
    {
    }

    [[nodiscard]] constexpr leaf_block_pointer allocation_pointer() const noexcept
    {
      if constexpr (std::is_pointer_v<leaf_block_pointer>) {
        return const_cast<leaf_node_block *>(this);
      } else {
        return static_cast<stored_node_pointer<leaf_block_pointer> const *>(this)->get();
      }
    }
  };

  struct internal_node_block : internal_node, stored_node_pointer<internal_block_pointer>
  {
    constexpr internal_node_block(internal_block_pointer allocation, node_base *parent, node_count_type position)
        : internal_node { parent, position }
        , stored_node_pointer<internal_block_pointer> { allocation }
    {
    }

    [[nodiscard]] constexpr internal_block_pointer allocation_pointer() const noexcept
    {
      if constexpr (std::is_pointer_v<internal_block_pointer>) {
        return const_cast<internal_node_block *>(this);
      } else {
        return static_cast<stored_node_pointer<internal_block_pointer> const *>(this)->get();
      }
    }
  };

  /** Deallocates a node allocation unless ownership is transferred. */
  template <class Node>
  struct node_allocation_guard
  {
    using node_allocator_type   = typename allocator_traits::template rebind_alloc<Node>;
    using node_allocator_traits = std::allocator_traits<node_allocator_type>;
    using pointer               = typename node_allocator_traits::pointer;

    pointer pointer_;
    node_allocator_type &alloc_;
    bool active_ = true;

    node_allocation_guard(node_allocation_guard const &)             = delete;
    node_allocation_guard(node_allocation_guard &&)                  = delete;
    node_allocation_guard &operator= (node_allocation_guard const &) = delete;
    node_allocation_guard &operator= (node_allocation_guard &&)      = delete;

    constexpr node_allocation_guard(pointer ptr, node_allocator_type &alloc) noexcept
        : pointer_ { ptr }
        , alloc_ { alloc }
    {
    }

    constexpr ~node_allocation_guard() noexcept
    {
      if (active_) node_allocator_traits::deallocate(alloc_, pointer_, 1);
    }

    constexpr void dismiss() noexcept { active_ = false; }
  };

  /** @brief Allocates a leaf node, registers `parent`/`position`, and empties it. */
  [[nodiscard]] constexpr leaf_node *make_leaf_node_(node_base *parent, node_count_type position)
  {
    leaf_block_allocator_type leaf_alloc { alloc_ };
    leaf_block_pointer raw = leaf_block_allocator_traits::allocate(leaf_alloc, 1);
    node_allocation_guard<leaf_node_block> guard { raw, leaf_alloc };
    leaf_node_block *block = std::to_address(raw);
    leaf_block_allocator_traits::construct(leaf_alloc, block, raw, parent, position);
    guard.dismiss();
    return block;
  }

  /** @brief Allocates an internal node, registers `parent`/`position`, and empties it. */
  [[nodiscard]] constexpr internal_node *make_internal_node_(node_base *parent, node_count_type position)
  {
    internal_block_allocator_type internal_alloc { alloc_ };
    internal_block_pointer raw = internal_block_allocator_traits::allocate(internal_alloc, 1);
    node_allocation_guard<internal_node_block> guard { raw, internal_alloc };
    internal_node_block *block = std::to_address(raw);
    internal_block_allocator_traits::construct(internal_alloc, block, raw, parent, position);
    guard.dismiss();
    return block;
  }

  [[nodiscard]] constexpr iterator make_end_iter_() noexcept
  {
    return rightmost_ != nullptr ? iterator { rightmost_, -1 } : iterator {};
  }

  [[nodiscard]] constexpr const_iterator make_const_end_iter_() const noexcept
  {
    return rightmost_ != nullptr ? const_iterator { rightmost_, -1 } : const_iterator {};
  }

  /**
   * @brief Result of a descent: where a key belongs, and whether it was found.
   *
   * `node == nullptr` means the search ran off the end. A B-tree may report a
   * value held by an internal node; a B+ tree always reports a leaf.
   */
  struct location
  {
    node_base *node;
    node_count_type position;
    bool found;
  };

  [[nodiscard]] constexpr iterator make_iter_(location const &loc) noexcept
  {
    return loc.node != nullptr ? iterator { loc.node, static_cast<difference_type>(loc.position) } : make_end_iter_();
  }

  [[nodiscard]] constexpr const_iterator make_const_iter_(location const &loc) const noexcept
  {
    return loc.node != nullptr ? const_iterator { loc.node, static_cast<difference_type>(loc.position) }
                               : make_const_end_iter_();
  }

public:
  // ---------------------------------------------------------------------------
  // Construction / Destruction
  // ---------------------------------------------------------------------------

  constexpr btree() = default;
  constexpr explicit btree(allocator_type const &alloc) : alloc_ { alloc } {}
  constexpr explicit btree(key_compare const &comp, allocator_type const &alloc = {}) : comp_ { comp } , alloc_ { alloc } {}
  constexpr ~btree() { clear(); }

  // Declarations only for now: definitions arrive with the copy/move
  // implementation. They suppress the implicit shallow copy that would
  // double-free the node graph, but the type traits still report copy/move
  // constructible until the definitions exist.
  constexpr btree(btree const &other);
  constexpr btree(btree const &other, std::type_identity_t<allocator_type> const &alloc);
  constexpr btree(btree &&other) noexcept(std::is_nothrow_move_constructible_v<key_compare> && std::is_nothrow_move_constructible_v<allocator_type>);
  constexpr btree(btree &&other, std::type_identity_t<allocator_type> const &alloc);

  constexpr btree &operator= (btree const &other);
  constexpr btree &operator= (btree &&other) noexcept(allocator_traits::is_always_equal::value && std::is_nothrow_move_assignable_v<key_compare>);

  // ---------------------------------------------------------------------------
  // Iterators
  // ---------------------------------------------------------------------------

  // `begin()` reads the cached leftmost leaf; `end()` anchors the -1 marker at
  // the rightmost leaf so decrementing it never needs to descend from the root.
  constexpr iterator begin() noexcept { return iterator { leftmost_, 0 }; }
  constexpr const_iterator begin() const noexcept { return const_iterator { leftmost_, 0 }; }
  constexpr const_iterator cbegin() const noexcept { return const_iterator { leftmost_, 0 }; }
  constexpr iterator end() noexcept { return make_end_iter_(); }
  constexpr const_iterator end() const noexcept { return make_const_end_iter_(); }
  constexpr const_iterator cend() const noexcept { return make_const_end_iter_(); }

  constexpr reverse_iterator rbegin() noexcept { return reverse_iterator { end() }; }
  constexpr const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator { end() }; }
  constexpr const_reverse_iterator crbegin() const noexcept { return const_reverse_iterator { cend() }; }
  constexpr reverse_iterator rend() noexcept { return reverse_iterator { begin() }; }
  constexpr const_reverse_iterator rend() const noexcept { return const_reverse_iterator { begin() }; }
  constexpr const_reverse_iterator crend() const noexcept { return const_reverse_iterator { cbegin() }; }
  
  // ---------------------------------------------------------------------------
  // Observers / Capacity
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr key_compare key_comp() const noexcept(std::is_nothrow_copy_constructible_v<key_compare>)
  {
    return comp_;
  }

  [[nodiscard]] constexpr value_compare value_comp() const noexcept(std::is_nothrow_constructible_v<value_compare, key_compare const &>)
  {
    return value_compare { comp_ };
  }

  [[nodiscard]] constexpr allocator_type get_allocator() const noexcept(std::is_nothrow_copy_constructible_v<allocator_type>)
  {
    return alloc_;
  }

  [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] constexpr size_type size() const noexcept { return size_; }
  [[nodiscard]] constexpr size_type max_size() const noexcept { return allocator_traits::max_size(alloc_); }

  [[nodiscard]] constexpr size_type height() const noexcept
  {
    size_type levels = 0;
    for (node_base const *node = root_; node != nullptr;) {
      ++levels;
      if (node->is_leaf()) break;
      node = node_policy::child_at(static_cast<internal_node const *>(node), 0);
    }
    return levels;
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  constexpr void clear() noexcept
  {
    destroy_subtree_(root_);
    root_      = nullptr;
    leftmost_  = nullptr;
    rightmost_ = nullptr;
    size_      = 0;
  }

  // ---------------------------------------------------------------------------
  // Insertion
  // ---------------------------------------------------------------------------

  template <class... Args>
  constexpr insert_result_type emplace(Args &&...args);

  template <class... Args>
  constexpr iterator emplace_hint(const_iterator hint, Args &&...args);

  constexpr insert_result_type insert(value_type const &value);
  constexpr insert_result_type insert(value_type &&value);
  constexpr iterator insert(const_iterator hint, value_type const &value);
  constexpr iterator insert(const_iterator hint, value_type &&value);

  template <std::input_iterator InputIt>
  constexpr void insert(InputIt first, InputIt last);

  constexpr void insert(std::initializer_list<value_type> ilist);

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr void insert_range(Rng &&rng);
#endif

  // ---------------------------------------------------------------------------
  // Erasure
  // ---------------------------------------------------------------------------

  constexpr iterator erase(const_iterator position);

  constexpr size_type erase(key_type const &key);

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr size_type erase(K &&key);

  constexpr iterator erase(const_iterator first, const_iterator last);

  // ---------------------------------------------------------------------------
  // Lookup
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr size_type count(key_type const &key) const { return count_key_(key); }
  [[nodiscard]] constexpr bool contains(key_type const &key) const { return contains_key_(key); }
  constexpr iterator find(key_type const &key) { return make_iter_(find_loc_(key)); }
  constexpr const_iterator find(key_type const &key) const { return make_const_iter_(find_loc_(key)); }
  constexpr iterator lower_bound(key_type const &key) { return make_iter_(lower_bound_loc_(key)); }
  constexpr const_iterator lower_bound(key_type const &key) const { return make_const_iter_(lower_bound_loc_(key)); }
  constexpr iterator upper_bound(key_type const &key) { return make_iter_(upper_bound_loc_(key)); }
  constexpr const_iterator upper_bound(key_type const &key) const { return make_const_iter_(upper_bound_loc_(key)); }

  constexpr std::pair<iterator, iterator> equal_range(key_type const &key)
  {
    auto const range = equal_range_loc_(key);
    return { make_iter_(range.first), make_iter_(range.second) };
  }

  constexpr std::pair<const_iterator, const_iterator> equal_range(key_type const &key) const
  {
    auto const range = equal_range_loc_(key);
    return { make_const_iter_(range.first), make_const_iter_(range.second) };
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  [[nodiscard]] constexpr size_type count(K const &key) const
  {
    return count_key_(key);
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  [[nodiscard]] constexpr bool contains(K const &key) const
  {
    return contains_key_(key);
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr iterator find(K const &key)
  {
    return make_iter_(find_loc_(key));
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr const_iterator find(K const &key) const
  {
    return make_const_iter_(find_loc_(key));
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr iterator lower_bound(K const &key)
  {
    return make_iter_(lower_bound_loc_(key));
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr const_iterator lower_bound(K const &key) const
  {
    return make_const_iter_(lower_bound_loc_(key));
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr iterator upper_bound(K const &key)
  {
    return make_iter_(upper_bound_loc_(key));
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr const_iterator upper_bound(K const &key) const
  {
    return make_const_iter_(upper_bound_loc_(key));
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr std::pair<iterator, iterator> equal_range(K const &key)
  {
    auto const range = equal_range_loc_(key);
    return { make_iter_(range.first), make_iter_(range.second) };
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr std::pair<const_iterator, const_iterator> equal_range(K const &key) const
  {
    auto const range = equal_range_loc_(key);
    return { make_const_iter_(range.first), make_const_iter_(range.second) };
  }

  // ---------------------------------------------------------------------------
  // Node handles / merge
  // ---------------------------------------------------------------------------

  constexpr node_type extract(const_iterator position);
  constexpr node_type extract(key_type const &key);

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr node_type extract(K &&key);

  constexpr extract_and_get_next_return_type extract_and_get_next(const_iterator position);

  constexpr node_insert_result_type insert(node_type &&node);
  constexpr iterator insert(const_iterator hint, node_type &&node);

  template <std::size_t OtherN, class OtherCompare>
  constexpr void merge(btree<Traits, OtherN, OtherCompare, allocator_type> &source);

  template <std::size_t OtherN, class OtherCompare>
  constexpr void merge(btree<Traits, OtherN, OtherCompare, allocator_type> &&source);

  // ---------------------------------------------------------------------------
  // Swap
  // ---------------------------------------------------------------------------

  constexpr void swap(btree &other) noexcept(std::is_nothrow_swappable_v<key_compare>);

protected:
  /**
   * @brief Converts a const iterator to a mutable iterator for container internals.
   * 
   * Kept protected so a `const_iterator` obtained from a const container does
   * not gain a public const-to-mutable conversion.
   */
  [[nodiscard]] static constexpr iterator to_mutable_iterator(const_iterator pos) noexcept
  {
    return iterator { pos.node_, pos.position_ };
  }

private:
  /**
   * @brief Destroys `node`, its live prefix, and every descendant.
   * 
   * Values are destroyed before the node object because the slot type
   * deliberately never destroys what it holds.
   */
  constexpr void destroy_subtree_(node_base *node) noexcept
  {
    if (node == nullptr) return;

    if (node->is_leaf()) {
      auto *leaf = static_cast<leaf_node *>(node);
      value_slot_type *const slots = node_policy::value_slots(leaf);
      for (size_type i = 0; i < static_cast<size_type>(leaf->count); ++i) {
        node_policy::destroy_slot(alloc_, slots, i);
      }
      auto *block = static_cast<leaf_node_block *>(leaf);
      auto const allocation = block->allocation_pointer();
      leaf_block_allocator_type leaf_alloc { alloc_ };
      leaf_block_allocator_traits::destroy(leaf_alloc, block);
      leaf_block_allocator_traits::deallocate(leaf_alloc, allocation, 1);
      return;
    }

    auto *internal = static_cast<internal_node *>(node);
    for (size_type i = 0; i <= static_cast<size_type>(internal->count); ++i) {
      destroy_subtree_(node_policy::child_at(internal, i));
    }

    if constexpr (node_policy::values_in_internal_nodes) {
      value_slot_type *const slots = node_policy::value_slots(internal);
      for (size_type i = 0; i < static_cast<size_type>(internal->count); ++i) {
        node_policy::destroy_slot(alloc_, slots, i);
      }
    } else {
      for (size_type i = 0; i < static_cast<size_type>(internal->count); ++i) {
        node_policy::destroy_key(alloc_, internal, i);
      }
    }
    auto *block           = static_cast<internal_node_block *>(internal);
    auto const allocation = block->allocation_pointer();
    internal_block_allocator_type internal_alloc { alloc_ };
    internal_block_allocator_traits::destroy(internal_alloc, block);
    internal_block_allocator_traits::deallocate(internal_alloc, allocation, 1);
  }

  // ---------------------------------------------------------------------------
  // Lookup details
  // ---------------------------------------------------------------------------

  /**
   * @brief Key at `index` of a node whose kind is fixed by `IsLeaf`.
   *
   * The concrete pointer type is the node policy's static kind tag: B+ trees
   * have no bare `node_base` key access because leaves hold values and
   * internal nodes hold separators.
   */
  template <bool IsLeaf>
  [[nodiscard]] static constexpr key_type const &node_key_at_(node_base const *node, size_type index) noexcept
  {
    if constexpr (IsLeaf) {
      return node_policy::key_at(static_cast<leaf_node const *>(node), index);
    } else {
      return node_policy::key_at(static_cast<internal_node const *>(node), index);
    }
  }

  /** @brief First index `i` in `[0, count]` with `key_at(i) >= key`; node kind is known. */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr size_type node_lower_bound_(node_base const *node, K const &key) const noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    if constexpr (use_linear_search) {
      size_type pos = 0;
      while (pos < count && comp_(node_key_at_<IsLeaf>(node, pos), key)) ++pos;
      return pos;
    } else {
      size_type lo = 0;
      size_type hi = count;
      while (lo < hi) {
        size_type const mid = lo + (hi - lo) / 2;
        if (comp_(node_key_at_<IsLeaf>(node, mid), key)) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      return lo;
    }
  }

  /** @brief First index `i` in `[0, count]` with `key_at(i) > key`; node kind is known. */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr size_type node_upper_bound_(node_base const *node, K const &key) const noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    if constexpr (use_linear_search) {
      size_type pos = 0;
      while (pos < count && !comp_(key, node_key_at_<IsLeaf>(node, pos))) ++pos;
      return pos;
    } else {
      size_type lo = 0;
      size_type hi = count;
      while (lo < hi) {
        size_type const mid = lo + (hi - lo) / 2;
        if (!comp_(key, node_key_at_<IsLeaf>(node, mid))) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      return lo;
    }
  }

  /**
   * @brief A lower_bound position already proves `!(key_at(pos) < key)`; only the
   *        opposite comparison is still needed to distinguish equality.
   */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr bool key_equals_at_lower_bound_(node_base const *node, size_type pos, K const &key) const noexcept
  {
    return !comp_(key, node_key_at_<IsLeaf>(node, pos));
  }

  /**
   * @brief First element not less than `key` in a B-tree subtree.
   *
   * Unlike the unique-only shortcut, the descent enters `child[pos]` before
   * accepting an equal internal value so the leftmost equivalent element in a
   * multi container is still found. For unique containers the strict internal
   * shortcut avoids that extra descent.
   */
  template <class K>
  [[nodiscard]] constexpr location lower_bound_subtree_(node_base const *node, K const &key) const
  {
    static_assert(node_policy::values_in_internal_nodes, "subtree search is a B-tree helper; B+ trees use leaf_lower_bound_");
    if (node == nullptr) return { nullptr, 0, false };
    if (node->is_leaf()) {
      size_type const pos = node_lower_bound_<true>(node, key);
      if (pos < static_cast<size_type>(node->count)) {
        return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), key_equals_at_lower_bound_<true>(node, pos, key) };
      }
      return { nullptr, 0, false };
    }

    auto const *const internal = static_cast<internal_node const *>(node);
    size_type const pos        = node_lower_bound_<false>(node, key);
    if constexpr (!is_multi) {
      if (pos < static_cast<size_type>(node->count) && key_equals_at_lower_bound_<false>(node, pos, key)) {
        return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), true };
      }
    }
    location sub = lower_bound_subtree_(node_policy::child_at(internal, pos), key);
    if (sub.node != nullptr) return sub;
    if (pos < static_cast<size_type>(node->count)) {
      return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), key_equals_at_lower_bound_<false>(node, pos, key) };
    }
    return { nullptr, 0, false };
  }

  template <class K>
  [[nodiscard]] constexpr location upper_bound_subtree_(node_base const *node, K const &key) const
  {
    static_assert(node_policy::values_in_internal_nodes, "subtree search is a B-tree helper; B+ trees use leaf_upper_bound_");
    if (node == nullptr) return { nullptr, 0, false };
    if (node->is_leaf()) {
      size_type const pos = node_upper_bound_<true>(node, key);
      if (pos < static_cast<size_type>(node->count)) {
        return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), false };
      }
      return { nullptr, 0, false };
    }

    auto const *const internal = static_cast<internal_node const *>(node);
    size_type const pos        = node_upper_bound_<false>(node, key);
    location sub               = upper_bound_subtree_(node_policy::child_at(internal, pos), key);
    if (sub.node != nullptr) return sub;
    if (pos < static_cast<size_type>(node->count)) {
      return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), false };
    }
    return { nullptr, 0, false };
  }

  /**
   * @brief First element not less than `key` in a B+ tree.
   *
   * Internal separators are the minimum of their right subtree. Multi
   * containers route with the first separator `>= key` so equivalent keys
   * spanning several children start at the leftmost candidate leaf. Unique
   * containers have strictly increasing separators, so routing with `> key`
   * lands directly on the child whose minimum is `key` instead of descending
   * left and walking one extra leaf hop. The leaf chain covers the rest.
   */
  template <class K>
  [[nodiscard]] constexpr location leaf_lower_bound_(node_base const *root, K const &key) const
  {
    static_assert(node_policy::leaf_linked, "leaf-chain search is a B+ tree helper; B-trees use lower_bound_subtree_");
    if (root == nullptr) return { nullptr, 0, false };
    node_base const *node = root;
    while (!node->is_leaf()) {
      auto const *const internal = static_cast<internal_node const *>(node);
      size_type child_index      = 0;
      if constexpr (is_multi) {
        child_index = node_lower_bound_<false>(node, key);
      } else {
        child_index = node_upper_bound_<false>(node, key);
      }
      node = node_policy::child_at(internal, child_index);
    }
    while (true) {
      size_type const pos = node_lower_bound_<true>(node, key);
      if (pos < static_cast<size_type>(node->count)) {
        return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), key_equals_at_lower_bound_<true>(node, pos, key) };
      }
      auto const *const leaf = static_cast<leaf_node const *>(node);
      if (leaf->next_leaf == nullptr) return { nullptr, 0, false };
      node = leaf->next_leaf;
    }
  }

  template <class K>
  [[nodiscard]] constexpr location leaf_upper_bound_(node_base const *root, K const &key) const
  {
    static_assert(node_policy::leaf_linked, "leaf-chain search is a B+ tree helper; B-trees use upper_bound_subtree_");
    if (root == nullptr) return { nullptr, 0, false };
    node_base const *node = root;
    while (!node->is_leaf()) {
      auto const *const internal  = static_cast<internal_node const *>(node);
      size_type const child_index = node_upper_bound_<false>(node, key);
      node                        = node_policy::child_at(internal, child_index);
    }
    while (true) {
      size_type const pos = node_upper_bound_<true>(node, key);
      if (pos < static_cast<size_type>(node->count)) {
        return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), false };
      }
      auto const *const leaf = static_cast<leaf_node const *>(node);
      if (leaf->next_leaf == nullptr) return { nullptr, 0, false };
      node = leaf->next_leaf;
    }
  }

  template <class K>
  [[nodiscard]] constexpr location lower_bound_loc_(K const &key) const
  {
    if constexpr (node_policy::values_in_internal_nodes) {
      return lower_bound_subtree_(root_, key);
    } else {
      return leaf_lower_bound_(root_, key);
    }
  }

  template <class K>
  [[nodiscard]] constexpr location upper_bound_loc_(K const &key) const
  {
    if constexpr (node_policy::values_in_internal_nodes) {
      return upper_bound_subtree_(root_, key);
    } else {
      return leaf_upper_bound_(root_, key);
    }
  }

  template <class K>
  [[nodiscard]] constexpr location find_loc_(K const &key) const
  {
    location const loc = lower_bound_loc_(key);
    if (loc.node == nullptr || !loc.found) return { nullptr, 0, false };
    return loc;
  }

  template <class K>
  [[nodiscard]] constexpr bool contains_key_(K const &key) const
  {
    location const loc = lower_bound_loc_(key);
    return loc.node != nullptr && loc.found;
  }

  template <class K>
  [[nodiscard]] constexpr size_type count_key_(K const &key) const
  {
    if constexpr (!is_multi) {
      return contains_key_(key) ? size_type { 1 } : size_type { 0 };
    } else {
      location const lo = lower_bound_loc_(key);
      if (lo.node == nullptr || !lo.found) return 0;
      const_iterator first = make_const_iter_(lo);
      const_iterator last  = make_const_iter_(upper_bound_loc_(key));
      size_type result     = 0;
      for (; first != last; ++first) ++result;
      return result;
    }
  }

  template <class K>
  [[nodiscard]] constexpr std::pair<location, location> equal_range_loc_(K const &key) const
  {
    location const lo = lower_bound_loc_(key);
    if (lo.node == nullptr || !lo.found) return { lo, lo };
    return { lo, upper_bound_loc_(key) };
  }

  // ---------------------------------------------------------------------------
  // Insert details
  // ---------------------------------------------------------------------------

  // ---------------------------------------------------------------------------
  // Erasure details
  // ---------------------------------------------------------------------------

private:
  node_base *root_ { nullptr };                   ///< Root node, or null when empty.
  node_base *leftmost_ { nullptr };               ///< Cached first leaf; null when empty.
  node_base *rightmost_ { nullptr };              ///< Cached last leaf; null when empty.
  size_type size_ { 0 };                          ///< Number of elements.
  [[no_unique_address]] key_compare comp_ {};     ///< Key comparator.
  [[no_unique_address]] allocator_type alloc_ {}; ///< The container's only allocator; node types rebind on demand.
};

// ---------------------------------------------------------------------------
// Non-member functions: operators/swap/erase_if
// ---------------------------------------------------------------------------

template <class Traits, std::size_t N, class Compare, class Allocator>
requires std::equality_comparable<typename btree<Traits, N, Compare, Allocator>::value_type>
constexpr bool operator== (btree<Traits, N, Compare, Allocator> const &lhs, btree<Traits, N, Compare, Allocator> const &rhs)
{
  if (lhs.size() != rhs.size()) return false;
  auto const i_end = lhs.cend();
  for (auto i = lhs.begin(), j = rhs.begin(); i != i_end; ++i, ++j) {
    if (!(*i == *j)) return false;
  }
  return true;
}

template <class Traits, std::size_t N, class Compare, class Allocator>
constexpr containers_detail::synth_three_way_result<typename btree<Traits, N, Compare, Allocator>::value_type>
operator<=> (btree<Traits, N, Compare, Allocator> const &lhs, btree<Traits, N, Compare, Allocator> const &rhs)
{
  return std::lexicographical_compare_three_way(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), containers_detail::synth_three_way);
}

template <class Traits, std::size_t N, class Compare, class Allocator>
constexpr void swap(btree<Traits, N, Compare, Allocator> &lhs, btree<Traits, N, Compare, Allocator> &rhs) noexcept(noexcept(lhs.swap(rhs)))
{
  lhs.swap(rhs);
}

template <class Traits, std::size_t N, class Compare, class Allocator, class Pred>
typename btree<Traits, N, Compare, Allocator>::size_type erase_if(btree<Traits, N, Compare, Allocator> &container, Pred pred)
{
  typename btree<Traits, N, Compare, Allocator>::size_type removed = 0;
  for (auto it = container.begin(); it != container.end();) {
    if (pred(*it)) {
      it = container.erase(it);
      ++removed;
    } else {
      ++it;
    }
  }
  return removed;
}
} // namespace stdex
