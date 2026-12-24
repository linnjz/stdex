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
#include <array>       // std::array
#include <cassert>     // assert
#include <compare>     // std::compare_three_way, std::weak_ordering
#include <concepts>    // std::convertible_to, std::copy_constructible, std::predicate
#include <cstddef>     // std::size_t, std::ptrdiff_t
#include <cstdint>     // std::uint8_t, std::uintptr_t
#include <cstring>     // std::memmove
#include <functional>  // std::less, std::greater
#include <initializer_list>
#include <iterator>    // std::bidirectional_iterator_tag, std::input_iterator
#include <memory>      // std::addressof
#include <stdexcept>   // std::logic_error
#include <string>      // std::basic_string
#include <string_view> // std::basic_string_view
#include <tuple>       // std::apply, std::tuple_size_v
#include <type_traits> // std::conditional_t, std::is_same_v
#include <utility>     // std::declval, std::forward

#include "containers_detail/arrow_proxy.hpp"
#include "containers_detail/container_compatible_range.hpp"
#include "containers_detail/reference_pointer_traits.hpp"
#include "containers_detail/synth_three_way.hpp"
#include "containers_detail/try_key_extraction.hpp"
#include "union_storage.hpp"
#include "optional.hpp"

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
  median_split,           ///< Pre-insertion split (1 node -> 2), cascading upward; sibling rotation is tried first and split counts are biased toward the insertion side.
  redistribute_then_split ///< Redistribute with siblings first; if no sibling has headroom, redistribute a sibling pair into three nodes (B*).
};

/**
 * @brief Strategy applied when a node falls below its minimum element count.
 */
enum class btree_erase_underflow_action : std::uint8_t
{
  borrow_or_merge,        ///< Merge or redistribute with a sibling; bulk/deep underflow may borrow several elements at once.
  redistribute_then_merge ///< Redistribute with a sibling first (through the parent pivot in B-trees); otherwise merge, rebalancing 3 nodes -> 2 when possible (B*; bulk underflow may borrow several).
};

/**
 * @brief Direction in which erasure repairs underflow.
 *
 * Insertion always uses the unified planned pass regardless of this value:
 * overflow moves are planned before mutation so failures leave the tree
 * untouched. `rebalance_direction` therefore selects only the erase strategy.
 *
 * `bottom_up` erases first and repairs underflow while unwinding.
 * `top_down` rebalances preemptively before descending into a child, so the
 * child is guaranteed to have headroom when the erase lands.
 */
enum class btree_rebalance_direction : std::uint8_t
{
  bottom_up, ///< Erase first, then repair underflow while unwinding.
  top_down   ///< Preemptively repair underflow on the erasure descent path.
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
 * selects the node layout (B-tree or B+ tree); `insert_overflow_action`
 * selects the overflow strategy used by the unified planned insertion pass;
 * `erase_underflow_action` and `rebalance_direction` select erase repair
 * (direction has no effect on insertion), and `key_multiplicity` selects
 * whether equivalent keys may repeat. The `bstar_*` and `bplus_*` traits below
 * inherit this value model and override only those axes.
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

  // Classic in-memory policies: pre-insertion split on overflow (the
  // median_split policy name is historical; split counts are biased toward the
  // insertion side) and merge-or-redistribute on underflow. Insertion ignores
  // rebalance_direction; it selects erase repair.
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
 * constants have the same meaning as in @ref btree_map_traits. In particular,
 * `rebalance_direction` selects only the erase repair direction; insertion
 * always uses the unified planned pass. `bstar_*` and `bplus_*` traits below
 * override only these axes.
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
/// A node stores at most `N` values and `N + 1` child pointers, so the count
/// type must represent `0..N`. The count also holds child positions `0..N`,
/// which is why the `uint8_t` cut is `N <= 255` rather than `N <= 256`.
template <std::size_t N>
using btree_node_count_type = std::conditional_t<
    (N <= 255),
    std::uint8_t,
    std::conditional_t<(N <= 65535), std::uint16_t, std::conditional_t<(N <= 4294967295ULL), std::uint32_t, std::size_t>>>;

/// @brief Whether `T` is a three-way comparison result usable as a strict weak
///        ordering (bool comparators are deliberately excluded).
template <class T>
inline constexpr bool btree_ordering_result_v =
    std::is_convertible_v<T, std::weak_ordering> || std::is_convertible_v<T, std::strong_ordering>;

template <class Compare, class A, class B>
concept btree_key_compare_invocable =
    std::invocable<Compare const &, A const &, B const &> &&
    (std::predicate<Compare const &, A const &, B const &> ||
     btree_ordering_result_v<std::invoke_result_t<Compare const &, A const &, B const &>>);

template <class K, class Compare, class Key, class Iter, class ConstIter>
concept heterogeneous_key = requires { typename Compare::is_transparent; } &&
                            btree_key_compare_invocable<Compare, K, Key> &&
                            btree_key_compare_invocable<Compare, Key, K> &&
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
    auto const result = comp_(lhs.first, rhs.first);
    if constexpr (btree_ordering_result_v<decltype(result)>) {
      return result < 0;
    } else {
      return static_cast<bool>(result);
    }
  }

private:
  [[no_unique_address]] Compare comp_;
};

// ---------------------------------------------------------------------------
// Compare-to detection
// ---------------------------------------------------------------------------

template <class T>
struct btree_is_std_basic_string : std::false_type
{
};
template <class Char, class Traits, class Alloc>
struct btree_is_std_basic_string<std::basic_string<Char, Traits, Alloc>> : std::true_type
{
};
template <class Char, class Traits>
struct btree_is_std_basic_string<std::basic_string_view<Char, Traits>> : std::true_type
{
};

/// @brief Whether `Compare` supplies a compare-to (three-way) result for `Key`.
///
/// A comparator returning `std::weak_ordering` / `std::strong_ordering` uses
/// its result directly. `std::less` / `std::greater` over the standard string
/// types are also treated as compare-to through `std::compare_three_way`,
/// because that is where the extra comparison on every unique lookup would
/// otherwise come from. All other bool comparators keep the predicate path.
template <class Compare, class Key>
inline constexpr bool btree_is_key_compare_to_v =
    btree_ordering_result_v<std::invoke_result_t<Compare const &, Key const &, Key const &>> ||
    ((std::is_same_v<Compare, std::less<Key>> || std::is_same_v<Compare, std::greater<Key>>) &&
     btree_is_std_basic_string<Key>::value);

/// @brief Public protocol query mirroring Abseil's `btree_is_key_compare_to`.
template <class Compare, class Key>
inline constexpr bool btree_is_key_compare_to = btree_is_key_compare_to_v<Compare, Key>;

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
    node_base *children[N + 1]; ///< `N + 1` children for up to `N` values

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
    node_base *children[N + 1]; ///< `N + 1` children for up to `N` values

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

  template <class Alloc>
  static constexpr void destroy_slot(Alloc &alloc, value_slot_type *slots, size_type index) noexcept
  {
    slots[index].destroy_with_allocator(alloc);
  }

  /// @brief Relocates a value slot without invoking allocator construct/destroy hooks.
  ///
  /// Commit-phase moves must not depend on user-supplied allocator hooks,
  /// whose exceptions are unrelated to the element constructor. The raw
  /// operation remains conditionally noexcept on the selected element
  /// constructor; callers pair it with a statically nothrow move or
  /// const-lvalue copy branch so the surrounding commit cannot throw. The
  /// inserted element keeps its single allocator-aware construct/destroy pair
  /// at its public lifetime boundaries.
  template <class... Args>
  [[nodiscard]] static constexpr value_type &emplace_slot_raw(value_slot_type *slots, size_type index, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<value_type, Args...>)
  {
    return slots[index].construct(std::forward<Args>(args)...);
  }

  static constexpr void destroy_slot_raw(value_slot_type *slots, size_type index) noexcept
  {
    slots[index].destroy();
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

  /// @brief Raw separator-key construction/destruction for the engine's internals.
  ///
  /// B+ separators are engine-derived copies, not user-facing element inserts,
  /// so their commit-phase moves follow the key's nothrow constructor without
  /// routing through a possibly throwing allocator `construct` hook.
  template <class Node, class... Args>
  [[nodiscard]] static constexpr key_type &emplace_key_raw(Node *node, size_type index, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<key_type, Args...>)
  requires (!values_in_internal_nodes && std::is_convertible_v<Node *, node_base *> &&
            !std::is_same_v<Node, leaf_node>)
  {
    assert(!node->is_leaf() && "b_plus_tree separators live only in internal nodes");
    return static_cast<internal_node *>(node)->keys[index].construct(std::forward<Args>(args)...);
  }

  template <class Node>
  static constexpr void destroy_key_raw(Node *node, size_type index) noexcept
  requires (!values_in_internal_nodes && std::is_convertible_v<Node *, node_base *> &&
            !std::is_same_v<Node, leaf_node>)
  {
    assert(!node->is_leaf() && "b_plus_tree separators live only in internal nodes");
    static_cast<internal_node *>(node)->keys[index].destroy();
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
///          suffix of the target node, nodes participating in a split, merge,
///          rotation, or redistribution, and `end()` when the rightmost leaf is
///          replaced or merged away); all other iterators and references stay
///          valid.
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
    if (node_ == nullptr || position_ < 0) [[unlikely]] return; // ++end() is undefined; keep it a no-op

    if constexpr (policy::leaf_linked) {
      if (position_ + 1 < static_cast<difference_type>(node_->count)) [[likely]] {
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
      if (position_ + 1 < static_cast<difference_type>(node_->count)) [[likely]] {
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
    if (node_ == nullptr) [[unlikely]] return; // --end() on an empty tree is undefined

    if (position_ < 0) {
      assert(node_->count > 0 && "empty node cannot anchor end()");
      position_ = static_cast<difference_type>(node_->count) - 1;
      return;
    }

    if constexpr (policy::leaf_linked) {
      if (position_ > 0) [[likely]] {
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
      if (position_ > 0) [[likely]] {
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
// Fanout
// ---------------------------------------------------------------------------

/// @brief `sizeof` the leaf node of `Traits` with fanout `N`.
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_leaf_node_size = sizeof(typename btree_node_policy<Traits::flavor, Traits, N>::leaf_node);

/// @brief `sizeof` the internal node of `Traits` with fanout `N`.
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_internal_node_size = sizeof(typename btree_node_policy<Traits::flavor, Traits, N>::internal_node);

/// @brief Larger of the two node footprints; useful for callers imposing a joint budget.
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_node_size = (btree_leaf_node_size<Traits, N> > btree_internal_node_size<Traits, N>)
                                                  ? btree_leaf_node_size<Traits, N>
                                                  : btree_internal_node_size<Traits, N>;

/// @brief Binary search for the largest fanout `N` in `[Low, High]` whose leaf
///        node fits the 256-byte node budget.
template <btree_traits Traits, std::size_t Low, std::size_t High>
consteval std::size_t find_btree_leaf_fanout_in_range()
{
  if constexpr (Low == High) {
    return Low;
  } else {
    constexpr std::size_t mid = Low + (High - Low + 1) / 2;
    if constexpr (btree_leaf_node_size<Traits, mid> <= 256) {
      return find_btree_leaf_fanout_in_range<Traits, mid, High>();
    } else {
      return find_btree_leaf_fanout_in_range<Traits, Low, mid - 1>();
    }
  }
}

/// @brief Largest fanout whose leaf node fits the 256-byte budget (at least 4).
///
/// Like Abseil's `kNodeSlots`, the leaf layout alone governs the default
/// fanout: internal nodes use the same slot count and are allowed to exceed
/// the leaf target. Odd fanouts are legal because both pre-insertion splitting
/// and the minimum-occupancy bound are defined for arbitrary `N >= 4`.
template <btree_traits Traits>
consteval std::size_t find_btree_leaf_fanout()
{
  constexpr std::size_t max_fanout = 255;
  if constexpr (btree_leaf_node_size<Traits, 4> <= 256) {
    return find_btree_leaf_fanout_in_range<Traits, 4, max_fanout>();
  } else {
    return 4;
  }
}

/// @brief Default fanout: leaf-budgeted, matching the leaf-only strategy.
template <btree_traits Traits>
consteval std::size_t find_btree_fanout()
{
  return find_btree_leaf_fanout<Traits>();
}
} // namespace btree_detail

// ---------------------------------------------------------------------------
// Fanout calculation helper
// ---------------------------------------------------------------------------

/**
 * @brief Public node-size queries for custom fanout calculations.
 */
template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_leaf_node_size = btree_detail::btree_leaf_node_size<Traits, N>;

template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_internal_node_size = btree_detail::btree_internal_node_size<Traits, N>;

template <btree_traits Traits, std::size_t N>
inline constexpr std::size_t btree_node_size = btree_detail::btree_node_size<Traits, N>;

// ---------------------------------------------------------------------------
// Fanout strategies
// ---------------------------------------------------------------------------

/**
 * @brief Default fanout derived from the leaf node footprint (4 × 64B cache lines).
 *
 * Matches @ref btree_leaf_fanout: the leaf node must fit 256 bytes; internal
 * nodes use the same slot count and may exceed that budget.
 */
template <btree_traits Traits>
inline constexpr std::size_t btree_default_fanout = btree_detail::find_btree_fanout<Traits>();

/**
 * @brief Abseil-style fanout derived from the leaf node footprint alone.
 *
 * The leaf node must fit 256 bytes; internal nodes use the same fanout and may
 * therefore exceed 256 bytes. This is the default policy; users can still pass
 * an explicit odd or custom `N`, or define their own consteval calculation with
 * the public `btree_*_node_size` queries.
 */
template <btree_traits Traits>
inline constexpr std::size_t btree_leaf_fanout = btree_detail::find_btree_leaf_fanout<Traits>();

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

  static constexpr bool value_slot_byte_relocatable = Tree::value_slot_byte_relocatable;
  static constexpr bool key_slot_byte_relocatable   = Tree::key_slot_byte_relocatable;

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
  /// right-subtree invariant plus leaf-chain consistency. Ordering is strict for
  /// unique trees and non-decreasing for multi trees, where equivalent keys may
  /// share a node or straddle separator boundaries.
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
  /// `lower`/`upper` are the bounds inherited from ancestors. In a unique tree a
  /// B-tree value is strictly inside them; a multi tree allows equality at the
  /// bounds. A B+ leaf's first key may equal `lower` because separators are the
  /// minimum of the subtree they name.
  [[nodiscard]] static bool verify_node_(Tree const &tree, node_base const *node, key_type const *lower,
                                         key_type const *upper, size_type depth, size_type &leaf_depth,
                                         bool &have_leaf_depth, size_type &counted)
  {
    if (node == nullptr) return false;
    if (static_cast<size_type>(node->count) > Tree::max_values_per_node) return false;
    if (node != tree.root_ && static_cast<size_type>(node->count) < Tree::min_values_per_node) return false;
    bool const allow_equiv = Tree::key_multiplicity == btree_key_multiplicity::multi;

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
        bool const lower_ok = (lower == nullptr) ||
                              ((policy::leaf_linked || allow_equiv) ? !tree.key_less_(key, *lower)
                                                                    : tree.key_less_(*lower, key));
        bool const upper_ok = (upper == nullptr) ||
                              (allow_equiv ? !tree.key_less_(*upper, key) : tree.key_less_(key, *upper));
        if (!lower_ok || !upper_ok) return false;
        if (i > 0) {
          key_type const &prev = policy::key_at(leaf, i - 1);
          bool const ordered   = allow_equiv ? !tree.key_less_(key, prev) : tree.key_less_(prev, key);
          if (!ordered) return false;
        }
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
          bool const lower_ok = (running_lower == nullptr) ||
                                (allow_equiv ? !tree.key_less_(key, *running_lower)
                                             : tree.key_less_(*running_lower, key));
          bool const upper_ok = (upper == nullptr) ||
                                (allow_equiv ? !tree.key_less_(*upper, key) : tree.key_less_(key, *upper));
          if (!lower_ok || !upper_ok) return false;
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
        if (j > 0) {
          key_type const &prev = policy::key_at(in, j - 1);
          bool const ordered   = allow_equiv ? !tree.key_less_(key, prev) : tree.key_less_(prev, key);
          if (!ordered) return false;
        }
        bool const lower_ok = (lower == nullptr) ||
                              (allow_equiv ? !tree.key_less_(key, *lower) : tree.key_less_(*lower, key));
        bool const upper_ok = (upper == nullptr) ||
                              (allow_equiv ? !tree.key_less_(*upper, key) : tree.key_less_(key, *upper));
        if (!lower_ok || !upper_ok) return false;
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
          if (!tree.key_equal_(first, key)) return false;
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
        bool const ordered        = Tree::key_multiplicity == btree_key_multiplicity::multi
                                      ? !tree.key_less_(first, prev_last)
                                      : tree.key_less_(prev_last, first);
        if (!ordered) throw std::logic_error("btree::verify: B+ leaf chain not ordered");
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

  constexpr node_handle(node_handle &&other) noexcept
      : alloc_ { other.alloc_ }
  {
    take_from_(other);
  }

  constexpr ~node_handle() noexcept
  {
    clear_();
  }

  constexpr node_handle &operator= (node_handle &&other) noexcept
  {
    if (this == std::addressof(other)) return *this;
    clear_();
    alloc_ = other.alloc_;
    take_from_(other);
    return *this;
  }

  node_handle(node_handle const &)             = delete;
  node_handle &operator= (node_handle const &) = delete;

  [[nodiscard]] constexpr bool empty() const noexcept
  {
    return !value_.has_value();
  }

  explicit constexpr operator bool() const noexcept
  {
    return !empty();
  }

  [[nodiscard]] constexpr allocator_type get_allocator() const
  {
    return alloc_;
  }

  [[nodiscard]] constexpr value_type &value() const
  {
    assert(value_.has_value());
    return value_.template get<0>();
  }

private:
  constexpr explicit node_handle(allocator_type const &alloc) noexcept(std::is_nothrow_copy_constructible_v<allocator_type>)
      : alloc_ { alloc }
  {
  }

  template <class... Args>
  constexpr value_type &construct_value_(Args &&...args)
  {
    assert(empty());
    return value_.template emplace_with_allocator<0>(alloc_, std::forward<Args>(args)...);
  }

  constexpr void clear_() noexcept
  {
    if (value_.has_value()) value_.template destroy_with_allocator<0>(alloc_);
  }

  constexpr void take_from_(node_handle &other) noexcept
  {
    if (!other.value_.has_value()) return;
    if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
      (void) value_.template emplace_with_allocator<0>(alloc_, std::move(other.value_.template get<0>()));
    } else {
      (void) value_.template emplace_with_allocator<0>(alloc_, std::as_const(other.value_.template get<0>()));
    }
    other.value_.template destroy_with_allocator<0>(other.alloc_);
  }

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

  constexpr node_handle(node_handle &&other) noexcept
      : alloc_ { other.alloc_ }
  {
    take_from_(other);
  }

  constexpr ~node_handle() noexcept
  {
    clear_();
  }

  constexpr node_handle &operator= (node_handle &&other) noexcept
  {
    if (this == std::addressof(other)) return *this;
    clear_();
    alloc_ = other.alloc_;
    take_from_(other);
    return *this;
  }

  node_handle(node_handle const &)             = delete;
  node_handle &operator= (node_handle const &) = delete;

  [[nodiscard]] constexpr bool empty() const noexcept
  {
    return !value_.has_value();
  }

  explicit constexpr operator bool() const noexcept
  {
    return !empty();
  }

  [[nodiscard]] constexpr allocator_type get_allocator() const
  {
    return alloc_;
  }

  [[nodiscard]] constexpr key_type &key() const
  {
    assert(!empty());
    return const_cast<key_type &>(value_.template get<0>().first);
  }

  [[nodiscard]] constexpr mapped_type &mapped() const
  {
    assert(!empty());
    return value_.template get<0>().second;
  }

  [[nodiscard]] constexpr value_type &value() const
  {
    assert(!empty());
    return value_.template get<0>();
  }

private:
  constexpr explicit node_handle(allocator_type const &alloc) noexcept(std::is_nothrow_copy_constructible_v<allocator_type>)
      : alloc_ { alloc }
  {
  }

  template <class... Args>
  constexpr value_type &construct_value_(Args &&...args)
  {
    assert(empty());
    return value_.template emplace_with_allocator<0>(alloc_, std::forward<Args>(args)...);
  }

  constexpr void clear_() noexcept
  {
    if (value_.has_value()) value_.template destroy_with_allocator<0>(alloc_);
  }

  constexpr void take_from_(node_handle &other) noexcept
  {
    if (!other.value_.has_value()) return;
    if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
      (void) value_.template emplace_with_allocator<0>(alloc_, std::move(other.value_.template get<0>()));
    } else {
      (void) value_.template emplace_with_allocator<0>(alloc_, std::as_const(other.value_.template get<0>()));
    }
    other.value_.template destroy_with_allocator<0>(other.alloc_);
  }

  mutable union_storage<value_type> value_;
  [[no_unique_address]] allocator_type alloc_;
};

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/**
 * @brief Shared ordered B-tree engine and common container surface.
 *
 * @details
 * This class contains only the operations shared by `*_map` / `*_set`.
 *
 * `Traits::flavor` selects the node policy at compile time. The engine is a
 * single skeleton: the iterator, node lifetime, and every flavor-sensitive
 * helper branch on the policy's static flags with `if constexpr`, so neither
 * flavor exists as dead code in the other. Splitting, rotation, redistribution,
 * borrow/merge, and B+ separator maintenance follow the same policy-driven
 * pattern.
 *
 * @tparam Traits    Traits type; fixes the value model and tree flavor.
 * @tparam N         Maximum fanout; must be >= 4. Defaults to the
 *                   leaf-budgeted computation in `btree_detail`.
 * @tparam Compare   Key comparator.
 * @tparam Allocator Allocator; its `value_type` must be `Traits::value_type`.
 */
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

  static_assert(N >= 4, "fanout N must be at least 4");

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

  // Top-down erasure prebalances along the descent path; separator rewrites
  // copy keys, so this erase axis requires a copy-constructible key.
  static_assert(Traits::rebalance_direction != btree_rebalance_direction::top_down ||
                std::copy_constructible<typename Traits::key_type>,
                "top-down erase: key_type must be copy-constructible");

  template <class>
  friend struct btree_detail::btree_access;

  template <btree_traits, std::size_t, class, class>
  friend class btree;

  template <class Traits_, std::size_t N_, class Compare_, class Allocator_, class Pred_>
  friend typename btree<Traits_, N_, Compare_, Allocator_>::size_type
  erase_if(btree<Traits_, N_, Compare_, Allocator_> &container, Pred_ pred);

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
    node_type node; ///< The detached element; empty when the input `position` is `end()`.
    iterator next;  ///< Successor of the detached position.
  };

  static constexpr btree_flavor flavor               = traits_type::flavor;
  static constexpr auto insert_overflow_action       = traits_type::insert_overflow_action;
  static constexpr auto erase_underflow_action       = traits_type::erase_underflow_action;
  static constexpr auto rebalance_direction          = traits_type::rebalance_direction;
  static constexpr auto key_multiplicity             = traits_type::key_multiplicity;
  static constexpr bool is_multi                     = key_multiplicity == btree_key_multiplicity::multi;
  static constexpr std::size_t fanout                = N;
  static constexpr std::size_t max_values_per_node   = fanout;
  static constexpr std::size_t min_values_per_node   = (max_values_per_node - 1) / 2;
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
  using prep_stage_type = std::uint8_t;
  using value_slot_type = typename node_policy::value_slot_type;
  using key_slot_type   = typename node_policy::key_slot_type;

  static constexpr size_type insertion_height_capacity = static_cast<size_type>(sizeof(size_type) * 8 + 4);
  ///< At most one spare per full node on a root-to-leaf path plus a new root.
  static constexpr size_type insertion_node_capacity   = insertion_height_capacity + 4;
  static constexpr size_type insertion_op_capacity     = 2 * insertion_height_capacity + 8;
  ///< A leaf-level rotate stages one key and a following 2->3 pair stages two
  ///< more; a root leaf split is terminal and stages one. No path stages more.
  static constexpr size_type staged_key_capacity       = 3;
  static constexpr size_type staged_array_capacity     = node_policy::values_in_internal_nodes ? 1 : staged_key_capacity;
  static constexpr prep_stage_type no_prep_stage       = static_cast<prep_stage_type>(-1);
  static_assert(staged_key_capacity < static_cast<size_type>(no_prep_stage),
                "btree: staged key capacity must leave room for the sentinel");

  ///< Byte relocation is valid when the value and its union slot have trivial
  ///< copy/move construction and destruction, and the slot adds no storage;
  ///< assignment triviality is irrelevant because slots are never assigned.
  template <class Slot, class T>
  [[nodiscard]] static consteval bool slot_byte_relocatable_() noexcept
  {
    return std::is_trivially_copy_constructible_v<T> &&
           std::is_trivially_move_constructible_v<T> &&
           std::is_trivially_destructible_v<T> &&
           std::is_trivially_copy_constructible_v<Slot> &&
           std::is_trivially_move_constructible_v<Slot> &&
           std::is_trivially_destructible_v<Slot> &&
           sizeof(Slot) == sizeof(T) &&
           alignof(Slot) == alignof(T);
  }
  static constexpr bool value_slot_byte_relocatable = slot_byte_relocatable_<value_slot_type, value_type>();
  static constexpr bool key_slot_byte_relocatable   = slot_byte_relocatable_<key_slot_type, key_type>();

  ///< A comparator or key may opt in/out of linear search through either the
  ///< local `is_linear_search_preferred` protocol or Abseil's
  ///< `absl_btree_prefer_linear_node_search`; the nested type's boolean value
  ///< is honoured so `std::false_type` can explicitly opt out.
  template <class T, class = void>
  struct has_linear_search_preference : std::false_type
  {
  };
  template <class T>
  struct has_linear_search_preference<T, std::void_t<typename T::is_linear_search_preferred>> : std::true_type
  {
  };

  template <class T, class = void>
  struct has_absl_linear_search_preference : std::false_type
  {
  };
  template <class T>
  struct has_absl_linear_search_preference<T, std::void_t<typename T::absl_btree_prefer_linear_node_search>> : std::true_type
  {
  };

  template <class T, class = void>
  struct prefers_linear_search : std::false_type
  {
  };
  template <class T, class = void>
  struct linear_search_preference_value : std::true_type
  {
  };
  template <class T>
  struct linear_search_preference_value<T, std::void_t<decltype(T::is_linear_search_preferred::value)>>
      : std::bool_constant<static_cast<bool>(T::is_linear_search_preferred::value)>
  {
  };
  template <class T>
  struct prefers_linear_search<T, std::void_t<typename T::is_linear_search_preferred>>
      : linear_search_preference_value<T>
  {
  };

  template <class T, class = void>
  struct prefers_absl_linear_search : std::false_type
  {
  };
  template <class T>
  struct prefers_absl_linear_search<T, std::void_t<typename T::absl_btree_prefer_linear_node_search>>
      : T::absl_btree_prefer_linear_node_search
  {
  };

  template <class T>
  static constexpr bool has_linear_search_preference_v =
      has_linear_search_preference<T>::value || has_absl_linear_search_preference<T>::value;

  template <class T>
  static constexpr bool prefers_linear_search_v =
      has_linear_search_preference<T>::value
          ? prefers_linear_search<T>::value
          : (has_absl_linear_search_preference<T>::value ? prefers_absl_linear_search<T>::value : false);

  ///< Comparator/key preferences win; otherwise arithmetic keys paired with
  ///< `std::less`/`std::greater` always use linear search, matching Abseil's
  ///< rule instead of switching algorithms at an arbitrary node size.
  static constexpr bool use_linear_search =
      has_linear_search_preference_v<key_compare>
          ? prefers_linear_search_v<key_compare>
          : (has_linear_search_preference_v<key_type>
                 ? prefers_linear_search_v<key_type>
                 : (std::is_arithmetic_v<key_type> &&
                    (std::is_same_v<std::less<key_type>, key_compare> ||
                     std::is_same_v<std::greater<key_type>, key_compare>)));

  ///< A compare-to comparator exposes equality in one three-way result, so
  ///< unique searches can stop at an equal internal value and skip the reverse
  ///< equality confirmation that a bool predicate needs.
  static constexpr bool use_compare_to =
      btree_detail::btree_is_key_compare_to_v<key_compare, key_type>;
  static constexpr bool use_std_string_compare_to =
      (std::is_same_v<key_compare, std::less<key_type>> ||
       std::is_same_v<key_compare, std::greater<key_type>>) &&
      btree_detail::btree_is_std_basic_string<key_type>::value;

  template <class A, class B>
  [[nodiscard]] constexpr auto compare_three_(A const &lhs, B const &rhs) const
  {
    if constexpr (use_std_string_compare_to) {
      auto result = std::compare_three_way {}(lhs, rhs);
      if constexpr (std::is_same_v<key_compare, std::greater<key_type>>) {
        return 0 <=> result;
      } else {
        return result;
      }
    } else {
      return comp_(lhs, rhs);
    }
  }

  template <class A, class B>
  [[nodiscard]] constexpr bool key_less_(A const &lhs, B const &rhs) const
  {
    if constexpr (use_compare_to) {
      auto const result = compare_three_(lhs, rhs);
      if constexpr (btree_detail::btree_ordering_result_v<decltype(result)>) {
        return result < 0;
      } else {
        return static_cast<bool>(result);
      }
    } else {
      auto const result = comp_(lhs, rhs);
      if constexpr (btree_detail::btree_ordering_result_v<decltype(result)>) {
        return result < 0;
      } else {
        return static_cast<bool>(result);
      }
    }
  }

  template <class A, class B>
  [[nodiscard]] constexpr bool key_less_equal_(A const &lhs, B const &rhs) const
  {
    if constexpr (use_compare_to) {
      auto const result = compare_three_(lhs, rhs);
      if constexpr (btree_detail::btree_ordering_result_v<decltype(result)>) {
        return result <= 0;
      } else {
        return !comp_(rhs, lhs);
      }
    } else {
      auto const result = comp_(lhs, rhs);
      if constexpr (btree_detail::btree_ordering_result_v<decltype(result)>) {
        return result <= 0;
      } else {
        return !comp_(rhs, lhs);
      }
    }
  }

  template <class A, class B>
  [[nodiscard]] constexpr bool key_equal_(A const &lhs, B const &rhs) const
  {
    if constexpr (use_compare_to) {
      auto const result = compare_three_(lhs, rhs);
      if constexpr (btree_detail::btree_ordering_result_v<decltype(result)>) {
        return result == 0;
      } else {
        return !comp_(lhs, rhs) && !comp_(rhs, lhs);
      }
    } else {
      auto const result = comp_(lhs, rhs);
      if constexpr (btree_detail::btree_ordering_result_v<decltype(result)>) {
        return result == 0;
      } else {
        return !comp_(lhs, rhs) && !comp_(rhs, lhs);
      }
    }
  }

  template <class K>
  [[nodiscard]] static consteval bool compare_to_for_key_() noexcept
  {
    if constexpr (std::is_same_v<std::remove_cvref_t<K>, key_type>) {
      return use_compare_to;
    } else if constexpr (std::invocable<key_compare const &, key_type const &, K const &>) {
      return btree_detail::btree_ordering_result_v<
          std::invoke_result_t<key_compare const &, key_type const &, K const &>>;
    } else {
      return false;
    }
  }

  static constexpr bool is_pocca_v        = allocator_traits::propagate_on_container_copy_assignment::value;
  static constexpr bool is_pocma_v        = allocator_traits::propagate_on_container_move_assignment::value;
  static constexpr bool is_pocs_v         = allocator_traits::propagate_on_container_swap::value;
  static constexpr bool is_always_equal_v = allocator_traits::is_always_equal::value;

  template <class Alloc>
  [[nodiscard]] static consteval bool allocator_equality_is_nothrow_() noexcept
  {
    if constexpr (std::allocator_traits<Alloc>::is_always_equal::value) {
      return true;
    } else {
      return noexcept(std::declval<Alloc const &>() == std::declval<Alloc const &>());
    }
  }

  [[nodiscard]] static constexpr bool allocators_equal_(allocator_type const &lhs, allocator_type const &rhs)
      noexcept(allocator_equality_is_nothrow_<allocator_type>())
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
      if (active_) [[unlikely]] node_allocator_traits::deallocate(alloc_, pointer_, 1);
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

  constexpr btree(btree const &other)
      : comp_ { other.comp_ }
      , alloc_ { allocator_traits::select_on_container_copy_construction(other.alloc_) }
  {
    copy_construct_from_(other);
  }

  constexpr btree(btree const &other, std::type_identity_t<allocator_type> const &alloc)
      : comp_ { other.comp_ }
      , alloc_ { alloc }
  {
    copy_construct_from_(other);
  }

  constexpr btree(btree &&other) noexcept(std::is_nothrow_move_constructible_v<key_compare> && std::is_nothrow_move_constructible_v<allocator_type>)
      : comp_ { std::move(other.comp_) }
      , alloc_ { std::move(other.alloc_) }
  {
    steal_nodes_from_(other);
  }

  constexpr btree(btree &&other, std::type_identity_t<allocator_type> const &alloc)
      : comp_ { std::move(other.comp_) }
      , alloc_ { alloc }
  {
    if (allocators_equal_(alloc_, other.alloc_)) {
      steal_nodes_from_(other);
    } else {
      move_construct_from_(other);
    }
  }

  template <std::input_iterator InputIt>
  constexpr btree(InputIt first, InputIt last)
      : comp_ {}
      , alloc_ {}
  {
    construct_range_(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr btree(InputIt first, InputIt last, key_compare const &comp)
      : comp_ { comp }
      , alloc_ {}
  {
    construct_range_(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr btree(InputIt first, InputIt last, allocator_type const &alloc)
      : comp_ {}
      , alloc_ { alloc }
  {
    construct_range_(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr btree(InputIt first, InputIt last, key_compare const &comp, allocator_type const &alloc)
      : comp_ { comp }
      , alloc_ { alloc }
  {
    construct_range_(first, last);
  }

  constexpr btree(std::initializer_list<value_type> ilist)
      : comp_ {}
      , alloc_ {}
  {
    construct_range_(ilist.begin(), ilist.end());
  }

  constexpr btree(std::initializer_list<value_type> ilist, key_compare const &comp)
      : comp_ { comp }
      , alloc_ {}
  {
    construct_range_(ilist.begin(), ilist.end());
  }

  constexpr btree(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : comp_ {}
      , alloc_ { alloc }
  {
    construct_range_(ilist.begin(), ilist.end());
  }

  constexpr btree(std::initializer_list<value_type> ilist, key_compare const &comp, allocator_type const &alloc)
      : comp_ { comp }
      , alloc_ { alloc }
  {
    construct_range_(ilist.begin(), ilist.end());
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr btree(std::from_range_t, Rng &&rng)
      : comp_ {}
      , alloc_ {}
  {
    construct_range_(std::from_range, std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr btree(std::from_range_t, Rng &&rng, key_compare const &comp)
      : comp_ { comp }
      , alloc_ {}
  {
    construct_range_(std::from_range, std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr btree(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : comp_ {}
      , alloc_ { alloc }
  {
    construct_range_(std::from_range, std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr btree(std::from_range_t, Rng &&rng, key_compare const &comp, allocator_type const &alloc)
      : comp_ { comp }
      , alloc_ { alloc }
  {
    construct_range_(std::from_range, std::forward<Rng>(rng));
  }
#endif

  constexpr btree &operator= (btree const &other)
  {
    if (this == std::addressof(other)) [[unlikely]]
      return *this;
    if constexpr (is_pocca_v) {
      btree tmp(other, other.alloc_);
      clear();
      comp_  = tmp.comp_;
      alloc_ = tmp.alloc_;
      steal_nodes_from_(tmp);
    } else {
      btree tmp(other, alloc_);
      clear();
      comp_ = tmp.comp_;
      steal_nodes_from_(tmp);
    }
    return *this;
  }

  constexpr btree &operator= (btree &&other) noexcept(is_always_equal_v && std::is_nothrow_move_assignable_v<key_compare>)
  {
    if (this == std::addressof(other)) [[unlikely]]
      return *this;
    if constexpr (is_pocma_v) {
      clear();
      comp_  = std::move(other.comp_);
      alloc_ = std::move(other.alloc_);
      steal_nodes_from_(other);
    } else if constexpr (is_always_equal_v) {
      clear();
      comp_ = std::move(other.comp_);
      steal_nodes_from_(other);
    } else if (allocators_equal_(alloc_, other.alloc_)) {
      clear();
      comp_ = std::move(other.comp_);
      steal_nodes_from_(other);
    } else {
      btree tmp(std::move(other), alloc_);
      clear();
      comp_ = std::move(tmp.comp_);
      steal_nodes_from_(tmp);
    }
    return *this;
  }

  constexpr btree &operator= (std::initializer_list<value_type> ilist)
  {
    clear();
    insert(ilist.begin(), ilist.end());
    return *this;
  }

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
  constexpr insert_result_type emplace(Args &&...args)
  {
    return emplace_impl_(std::forward<Args>(args)...);
  }

  template <class... Args>
  constexpr iterator emplace_hint(const_iterator hint, Args &&...args)
  {
    return emplace_hint_impl_(hint, std::forward<Args>(args)...);
  }

  constexpr insert_result_type insert(value_type const &value)
  {
    return insert_with_key_(traits_type::key_of(value), value);
  }

  constexpr insert_result_type insert(value_type &&value)
  {
    key_type const &key = traits_type::key_of(value);
    return insert_with_key_(key, std::move(value));
  }

  constexpr iterator insert(const_iterator hint, value_type const &value)
  {
    return insert_with_key_hint_(hint, traits_type::key_of(value), value);
  }

  constexpr iterator insert(const_iterator hint, value_type &&value)
  {
    key_type const &key = traits_type::key_of(value);
    return insert_with_key_hint_(hint, key, std::move(value));
  }

  template <std::input_iterator InputIt>
  constexpr void insert(InputIt first, InputIt last)
  {
    iterator hint = end();
    for (; first != last; ++first) hint = emplace_hint(hint, *first);
  }

  constexpr void insert(std::initializer_list<value_type> ilist)
  {
    iterator hint = end();
    for (value_type const &value : ilist) hint = insert(hint, value);
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr void insert_range(Rng &&rng)
  {
    iterator hint = end();
    for (auto &&value : rng) hint = emplace_hint(hint, std::forward<decltype(value)>(value));
  }
#endif

  // ---------------------------------------------------------------------------
  // Erasure
  // ---------------------------------------------------------------------------

  constexpr iterator erase(const_iterator position)
  {
    if (position.node_ == nullptr || position.position_ < 0) [[unlikely]] return end();
    return make_iter_(erase_at_<true>(position.node_, static_cast<size_type>(position.position_)));
  }

  constexpr size_type erase(key_type const &key)
  {
    return erase_key_(key);
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr size_type erase(K &&key)
  {
    return erase_key_(key);
  }

  constexpr iterator erase(const_iterator first, const_iterator last)
  {
    if (first.node_ == nullptr || first.position_ < 0) [[unlikely]] return end();
    if (first == last) {
      return make_iter_(location { first.node_, static_cast<node_count_type>(first.position_), false });
    }
    if (first == cbegin() && last == cend()) {
      clear();
      return end();
    }
    location const first_loc { first.node_, static_cast<node_count_type>(first.position_), false };
    node_base const *const last_node { last.position_ < 0 ? nullptr : last.node_ };
    size_type const count = range_distance_(first_loc, last_node, last.position_ < 0 ? 0 : static_cast<size_type>(last.position_));
    // Bulk erasure batches whole leaves/subtrees and repairs once per chunk,
    // independent of the single-element balancing direction.
    location const cur = erase_range_bottom_up_(first_loc, count, last_node);
    return make_iter_(cur);
  }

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

  constexpr node_type extract(const_iterator position)
  {
    if (position.node_ == nullptr || position.position_ < 0) [[unlikely]] return node_type {};
    auto result = extract_at_<false>(position.node_, static_cast<size_type>(position.position_));
    return std::move(result.node);
  }

  constexpr node_type extract(key_type const &key)
  {
    return extract_key_(key);
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, key_compare, key_type, iterator, const_iterator>
  constexpr node_type extract(K &&key)
  {
    return extract_key_(key);
  }

  constexpr extract_and_get_next_return_type extract_and_get_next(const_iterator position)
  {
    if (position.node_ == nullptr || position.position_ < 0) [[unlikely]] {
      return { node_type {}, end() };
    }
    auto result = extract_at_<true>(position.node_, static_cast<size_type>(position.position_));
    return { std::move(result.node), make_iter_(result.next) };
  }

  /**
   * @brief Inserts the element owned by `node`.
   *
   * If insertion throws, the tree has no effect and `node` retains its element
   * unchanged (never merely a moved-from value); `node` is emptied only after
   * insertion succeeds.
   */
  constexpr node_insert_result_type insert(node_type &&node)
  {
    if (node.empty()) {
      if constexpr (is_multi) {
        return end();
      } else {
        return { end(), false, std::move(node) };
      }
    }
    return insert_node_(std::move(node));
  }

  constexpr iterator insert(const_iterator hint, node_type &&node)
  {
    if (node.empty()) return end();
    assert(allocators_equal_(alloc_, node.alloc_));
    key_type const &key = traits_type::key_of(node.value());
    if constexpr (is_multi) {
      iterator const inserted = insert_with_key_hint_(hint, key, node_value_source { node.value() });
      node.clear_();
      return inserted;
    } else {
      if (root_ == nullptr) {
        auto inserted = insert_with_key_(key, node_value_source { node.value() });
        node.clear_();
        return inserted.first;
      }
      location const loc = locate_with_hint_(hint, key);
      if (loc.found) return make_iter_(loc);
      auto inserted = insert_at_location_(loc, node_value_source { node.value() });
      node.clear_();
      return inserted.first;
    }
  }

  /**
   * @brief Merges the elements of `source` that are not already present.
   *
   * Unique-key trees leave equivalent source keys in `source`; multi-key trees
   * transfer every element. Unlike node-splicing standard maps, allocation,
   * comparator calls, element construction, and B+ separator-key copies can
   * throw here. If they do, the current element stays intact in `source`,
   * while elements already transferred remain here.
   */
  template <std::size_t OtherN, class OtherCompare>
  constexpr void merge(btree<Traits, OtherN, OtherCompare, allocator_type> &source)
  {
    using source_type = btree<Traits, OtherN, OtherCompare, allocator_type>;
    if constexpr (std::is_same_v<btree, source_type>) {
      if (this == std::addressof(source)) return;
    }
    assert(allocators_equal_(alloc_, source.alloc_));

    auto it = source.begin();
    while (it != source.end()) {
      auto *const source_node = it.node_;
      size_type const source_pos   = static_cast<size_type>(it.position_);
      value_type &source_value     = source.iterator_value_at_(it);
      key_type const &key          = traits_type::key_of(source_value);
      if constexpr (!is_multi) {
        if (contains_key_(key)) {
          ++it;
          continue;
        }
      }

      // Stage source-erase key copies before touching either container. The
      // destination insertion borrows `source_value`, so an insertion throw
      // leaves the element in place and merge cannot lose it.
      typename source_type::erase_key_pool pool;
      source.plan_merge_source_erase_(source_node, source_pos, pool);

      if constexpr (is_multi) {
        (void) insert_with_key_(key, node_value_source { source_value });
        auto const next = source.template erase_merge_source_commit_<true>(source_node, source_pos, pool);
        pool.assert_consumed();
        it = source.make_iter_(next);
      } else {
        auto const inserted = insert_with_key_(key, node_value_source { source_value });
        if (!inserted.second) {
          ++it;
          continue;
        }
        auto const next = source.template erase_merge_source_commit_<true>(source_node, source_pos, pool);
        pool.assert_consumed();
        it = source.make_iter_(next);
      }
    }
  }

  template <std::size_t OtherN, class OtherCompare>
  constexpr void merge(btree<Traits, OtherN, OtherCompare, allocator_type> &&source)
  {
    merge(source);
  }

  // ---------------------------------------------------------------------------
  // Swap
  // ---------------------------------------------------------------------------

  constexpr void swap(btree &other) noexcept(is_always_equal_v && std::is_nothrow_swappable_v<key_compare>)
  {
    if (this == std::addressof(other)) [[unlikely]] return;
    if constexpr (!is_pocs_v) {
      assert(allocators_equal_(alloc_, other.alloc_) &&
             "[container.requirements.general]/8: swapping containers with unequal allocators is undefined behavior "
             "when propagate_on_container_swap is false.");
    }
    if constexpr (is_pocs_v) std::ranges::swap(alloc_, other.alloc_);
    std::ranges::swap(root_, other.root_);
    std::ranges::swap(leftmost_, other.leftmost_);
    std::ranges::swap(rightmost_, other.rightmost_);
    std::ranges::swap(size_, other.size_);
    std::ranges::swap(comp_, other.comp_);
  }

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
  /** @brief Clears the guarded tree on scope exit unless dismissed.
   *
   *  Covers a partially built destination on exception, and also the partially
   *  moved source in `move_construct_from_` until the explicit clear commits.
   */
  struct scope_clear_guard
  {
    btree &tree_;
    bool active_ = true;

    constexpr explicit scope_clear_guard(btree &tree) noexcept
        : tree_ { tree }
    {
    }

    scope_clear_guard(scope_clear_guard const &)             = delete;
    scope_clear_guard(scope_clear_guard &&)                  = delete;
    scope_clear_guard &operator= (scope_clear_guard const &) = delete;
    scope_clear_guard &operator= (scope_clear_guard &&)      = delete;

    constexpr ~scope_clear_guard() noexcept
    {
      if (active_) [[unlikely]] tree_.clear();
    }

    constexpr void dismiss() noexcept { active_ = false; }
  };

  /** @brief Transfers an existing node graph into an empty destination. */
  constexpr void steal_nodes_from_(btree &other) noexcept
  {
    assert(root_ == nullptr && "btree: node ownership can only be transferred into an empty tree");
    root_            = other.root_;
    leftmost_        = other.leftmost_;
    rightmost_       = other.rightmost_;
    size_            = other.size_;
    other.root_      = nullptr;
    other.leftmost_  = nullptr;
    other.rightmost_ = nullptr;
    other.size_      = 0;
  }

  /** @brief Deep-copies `other`'s elements into this empty tree. */
  constexpr void copy_construct_from_(btree const &other)
  {
    assert(root_ == nullptr && "btree: copy construction requires an empty destination");
    if (other.empty()) [[unlikely]] return;

    scope_clear_guard guard { *this };
    iterator hint = end();
    for (const_iterator it = other.cbegin(), last = other.cend(); it != last; ++it) {
      node_base const *const node = it.node_;
      size_type const position    = static_cast<size_type>(it.position_);
      hint                        = emplace_hint(hint, node_policy::value_at(node, position));
    }
    guard.dismiss();
  }

  /** @brief Moves `other`'s stored elements into this empty tree with unequal allocators. */
  constexpr void move_construct_from_(btree &other)
  {
    assert(root_ == nullptr && "btree: move construction requires an empty destination");
    if (other.empty()) [[unlikely]] return;

    scope_clear_guard guard { *this };
    scope_clear_guard source_guard { other };
    iterator hint = end();
    for (iterator it = other.begin(), last = other.end(); it != last; ++it) {
      // Read the stored slot rather than the facade reference: a flat-map
      // iterator exposes a const key proxy, while the stored key is movable.
      node_base *const node    = it.node_;
      size_type const position = static_cast<size_type>(it.position_);
      hint                     = emplace_hint(hint, std::move(node_policy::value_at(node, position)));
    }
    guard.dismiss();
    // The source elements have been moved out one by one; clearing the source
    // eagerly leaves it deterministically empty instead of holding moved-from
    // values. source_guard stays armed only to cover an exception in the loop.
    other.clear();
    source_guard.dismiss();
  }

  template <std::input_iterator InputIt>
  constexpr void construct_range_(InputIt first, InputIt last)
  {
    scope_clear_guard guard { *this };
    insert(first, last);
    guard.dismiss();
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr void construct_range_(std::from_range_t, Rng &&rng)
  {
    scope_clear_guard guard { *this };
    insert_range(std::forward<Rng>(rng));
    guard.dismiss();
  }
#endif

  /** @brief Releases a leaf block through the exact allocation it was made from. */
  constexpr void release_leaf_block_(leaf_node *leaf) noexcept
  {
    auto *const block     = static_cast<leaf_node_block *>(leaf);
    auto const allocation = block->allocation_pointer();
    leaf_block_allocator_type leaf_alloc { alloc_ };
    leaf_block_allocator_traits::destroy(leaf_alloc, block);
    leaf_block_allocator_traits::deallocate(leaf_alloc, allocation, 1);
  }

  /** @brief Releases an internal block through the exact allocation it was made from. */
  constexpr void release_internal_block_(internal_node *internal) noexcept
  {
    auto *const block     = static_cast<internal_node_block *>(internal);
    auto const allocation = block->allocation_pointer();
    internal_block_allocator_type internal_alloc { alloc_ };
    internal_block_allocator_traits::destroy(internal_alloc, block);
    internal_block_allocator_traits::deallocate(internal_alloc, allocation, 1);
  }

  /** @brief Destroys `node`, its live prefix, and every descendant.
   *
   * `CountValues` lets `clear()` skip the per-node arithmetic and return-value
   * plumbing that only the range-excision helpers need. Values are destroyed
   * before the node object because the slot type deliberately never destroys
   * what it holds.
   */
  template <bool CountValues>
  [[nodiscard]] constexpr size_type destroy_subtree_impl_(node_base *node) noexcept
  {
    if (node == nullptr) return 0;

    if (node->is_leaf()) {
      auto *leaf            = static_cast<leaf_node *>(node);
      size_type const count = static_cast<size_type>(leaf->count);

      value_slot_type *const slots = node_policy::value_slots(leaf);
      for (size_type i = 0; i < count; ++i) {
        node_policy::destroy_slot(alloc_, slots, i);
      }
      release_leaf_block_(leaf);
      if constexpr (CountValues) {
        return count;
      } else {
        return 0;
      }
    }

    auto *internal  = static_cast<internal_node *>(node);
    size_type total = 0;
    for (size_type i = 0; i <= static_cast<size_type>(internal->count); ++i) {
      if constexpr (CountValues) {
        total += destroy_subtree_impl_<true>(node_policy::child_at(internal, i));
      } else {
        (void) destroy_subtree_impl_<false>(node_policy::child_at(internal, i));
      }
    }

    if constexpr (node_policy::values_in_internal_nodes) {
      size_type const count        = static_cast<size_type>(internal->count);
      value_slot_type *const slots = node_policy::value_slots(internal);
      for (size_type i = 0; i < count; ++i) {
        node_policy::destroy_slot(alloc_, slots, i);
      }
      if constexpr (CountValues) total += count;
    } else {
      for (size_type i = 0; i < static_cast<size_type>(internal->count); ++i) {
        node_policy::destroy_key_raw(internal, i);
      }
    }
    release_internal_block_(internal);
    return total;
  }

  /** @brief Destroys `node` and its descendants, returning the value count. */
  [[nodiscard]] constexpr size_type destroy_subtree_count_(node_base *node) noexcept
  {
    return destroy_subtree_impl_<true>(node);
  }

  constexpr void destroy_subtree_(node_base *node) noexcept
  {
    (void) destroy_subtree_impl_<false>(node);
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

  enum class bound_search_kind
  {
    lower,
    upper
  };

  /**
   * @brief First index in `[0, count]` where the bound predicate fails.
   *
   * `lower` scans past keys `< key`; `upper` scans past keys `<= key`
   * (`!key_less_(key, element)`). Linear scan is used on configured short nodes,
   * binary search otherwise.
   */
  template <bound_search_kind Kind, class K, class KeyAt>
  [[nodiscard]] constexpr size_type bound_index_(size_type count, K const &key, KeyAt &&key_at) const noexcept
  {
    auto const passes = [&](size_type i) constexpr -> bool {
      key_type const &element = key_at(i);
      if constexpr (Kind == bound_search_kind::lower) {
        return key_less_(element, key);
      } else {
        return key_less_equal_(element, key);
      }
    };
    if constexpr (use_linear_search) {
      if (count != 0) {
        // Sequential and reverse-sequential insertion probes the same end of
        // every node; checking it first keeps that case O(1) instead of
        // scanning the whole node.
        if constexpr (Kind == bound_search_kind::lower) {
          if (key_less_(key_at(count - 1), key)) return count;
          if (!key_less_(key_at(0), key)) return 0;
        } else {
          if (key_less_equal_(key_at(count - 1), key)) return count;
          if (key_less_(key, key_at(0))) return 0;
        }
      }
      size_type pos = 0;
      while (pos < count && passes(pos)) ++pos;
      return pos;
    } else {
      size_type lo = 0;
      size_type hi = count;
      while (lo < hi) {
        size_type const mid = lo + (hi - lo) / 2;
        if (passes(mid)) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      return lo;
    }
  }

  /** @brief First index `i` in `[0, count]` with `key_at(i) >= key`; node kind is known. */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr size_type node_lower_bound_(node_base const *node, K const &key) const noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    return bound_index_<bound_search_kind::lower>(count, key, [&](size_type i) -> key_type const & {
      return node_key_at_<IsLeaf>(node, i);
    });
  }

  /** @brief First index `i` in `[0, count]` with `key_at(i) > key`; node kind is known. */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr size_type node_upper_bound_(node_base const *node, K const &key) const noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    return bound_index_<bound_search_kind::upper>(count, key, [&](size_type i) -> key_type const & {
      return node_key_at_<IsLeaf>(node, i);
    });
  }

  /**
   * @brief Lower-bound position plus an equality flag from the same comparison.
   *
   * A compare-to comparator yields the equality flag directly. A bool
   * comparator cannot, so it falls back to `key_equal_`, which tests both
   * orderings.
   */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr std::pair<size_type, bool> node_lower_bound_equal_(node_base const *node, K const &key) const
  {
    size_type const count = static_cast<size_type>(node->count);
    if constexpr (!compare_to_for_key_<K>()) {
      size_type const pos = node_lower_bound_<IsLeaf>(node, key);
      return { pos, pos < count && key_equal_(key, node_key_at_<IsLeaf>(node, pos)) };
    } else {
      auto const compare_at = [&](size_type i) constexpr {
        return compare_three_(node_key_at_<IsLeaf>(node, i), key);
      };
      if constexpr (use_linear_search) {
        if (count != 0) {
          if (compare_at(count - 1) < 0) return { count, false };
          if (auto const first = compare_at(0); first >= 0) return { 0, first == 0 };
        }
        for (size_type pos = 0; pos < count; ++pos) {
          auto const result = compare_at(pos);
          if (result >= 0) return { pos, result == 0 };
        }
        return { count, false };
      } else {
        size_type lo = 0;
        size_type hi = count;
        bool found   = false;
        while (lo < hi) {
          size_type const mid = lo + (hi - lo) / 2;
          auto const result   = compare_at(mid);
          if (result < 0) {
            lo = mid + 1;
          } else {
            hi = mid;
            if (result == 0) {
              if constexpr (is_multi) {
                found = true;
              } else {
                return { mid, true };
              }
            }
          }
        }
        return { lo, found };
      }
    }
  }

  /**
   * @brief Tests equality at a lower_bound position.
   *
   * Callers guarantee `!(key_at(pos) < key)`; this helper still delegates to
   * `key_equal_`, which performs the full equality test for the selected
   * comparator path.
   */
  template <bool IsLeaf, class K>
  [[nodiscard]] constexpr bool key_equals_at_lower_bound_(node_base const *node, size_type pos, K const &key) const noexcept
  {
    return key_equal_(key, node_key_at_<IsLeaf>(node, pos));
  }

  /**
   * @brief First element not less than `key` in a B-tree subtree.
   *
   * Multi containers descend first and accept an internal ancestor only after
   * the left subtree has no candidate, preserving the leftmost equivalent
   * element. Unique containers stop at the first equal internal value while
   * descending and otherwise locate the in-order successor from the leaf's
   * parent chain without unwinding the search path.
   */
  template <class K>
  [[nodiscard]] constexpr location lower_bound_subtree_(node_base const *node, K const &key) const
  {
    static_assert(node_policy::values_in_internal_nodes, "subtree search is a B-tree helper; B+ trees use leaf_lower_bound_");
    if (node == nullptr) return { nullptr, 0, false };
    if constexpr (!is_multi) {
      if constexpr (compare_to_for_key_<K>()) {
        // The three-way result identifies an equal internal value during the
        // descent; if the leaf scan passes the end, the parent chain supplies
        // the successor candidate (the equality check there is defensive).
        node_base const *cur = node;
        for (;;) {
        if (cur->is_leaf()) {
          auto const [pos, found] = node_lower_bound_equal_<true>(cur, key);
          if (pos < static_cast<size_type>(cur->count) || found) {
            return { const_cast<node_base *>(cur), static_cast<node_count_type>(pos), found };
          }
          node_base const *child = cur;
          for (;;) {
            node_base const *const parent = child->parent;
            if (parent == nullptr) return { nullptr, 0, false };
            size_type const child_index = static_cast<size_type>(child->position);
            if (child_index < static_cast<size_type>(parent->count)) {
              return { const_cast<node_base *>(parent), static_cast<node_count_type>(child_index),
                       key_equals_at_lower_bound_<false>(parent, child_index, key) };
            }
            child = parent;
          }
        }
        auto const *const internal = static_cast<internal_node const *>(cur);
        auto const [pos, found]    = node_lower_bound_equal_<false>(cur, key);
        if (found) {
          return { const_cast<node_base *>(cur), static_cast<node_count_type>(pos), true };
        }
        cur = node_policy::child_at(internal, pos);
        }
      } else {
        node_base const *cur = node;
        for (;;) {
          if (cur->is_leaf()) {
            size_type const pos = node_lower_bound_<true>(cur, key);
            if (pos < static_cast<size_type>(cur->count)) {
              return { const_cast<node_base *>(cur), static_cast<node_count_type>(pos),
                       key_equals_at_lower_bound_<true>(cur, pos, key) };
            }
            node_base const *child = cur;
            for (;;) {
              node_base const *const parent = child->parent;
              if (parent == nullptr) return { nullptr, 0, false };
              size_type const child_index = static_cast<size_type>(child->position);
              if (child_index < static_cast<size_type>(parent->count)) {
                return { const_cast<node_base *>(parent), static_cast<node_count_type>(child_index),
                         key_equals_at_lower_bound_<false>(parent, child_index, key) };
              }
              child = parent;
            }
          }

          auto const *const internal = static_cast<internal_node const *>(cur);
          size_type const pos        = node_lower_bound_<false>(cur, key);
          if (pos < static_cast<size_type>(cur->count) && key_equals_at_lower_bound_<false>(cur, pos, key)) {
            return { const_cast<node_base *>(cur), static_cast<node_count_type>(pos), true };
          }
          cur = node_policy::child_at(internal, pos);
        }
      }
    } else {
      // Multi containers descend into `child[pos]` before considering the
      // node's own value, so the deepest pending value is the lower bound.
      // Iterative descent keeps this usable during MSVC constexpr evaluation.
      node_base const *cur = node;
      node_base const *fallback_node = nullptr;
      size_type fallback_pos = 0;
      for (;;) {
        if (cur->is_leaf()) {
          size_type const pos = node_lower_bound_<true>(cur, key);
          if (pos < static_cast<size_type>(cur->count)) {
            return { const_cast<node_base *>(cur), static_cast<node_count_type>(pos),
                     key_equals_at_lower_bound_<true>(cur, pos, key) };
          }
          if (fallback_node != nullptr) {
            return { const_cast<node_base *>(fallback_node), static_cast<node_count_type>(fallback_pos),
                     key_equals_at_lower_bound_<false>(fallback_node, fallback_pos, key) };
          }
          return { nullptr, 0, false };
        }

        auto const *const internal = static_cast<internal_node const *>(cur);
        size_type const pos        = node_lower_bound_<false>(cur, key);
        if (pos < static_cast<size_type>(cur->count)) {
          fallback_node = cur;
          fallback_pos  = pos;
        }
        cur = node_policy::child_at(internal, pos);
      }
    }
  }

  template <class K>
  [[nodiscard]] constexpr location upper_bound_subtree_(node_base const *node, K const &key) const
  {
    static_assert(node_policy::values_in_internal_nodes, "subtree search is a B-tree helper; B+ trees use leaf_upper_bound_");
    if (node == nullptr) return { nullptr, 0, false };
    // Iterative descent keeps this usable during MSVC constexpr evaluation.
    node_base const *cur           = node;
    node_base const *fallback_node = nullptr;
    size_type fallback_pos         = 0;
    for (;;) {
      if (cur->is_leaf()) {
        size_type const pos = node_upper_bound_<true>(cur, key);
        if (pos < static_cast<size_type>(cur->count)) {
          return { const_cast<node_base *>(cur), static_cast<node_count_type>(pos), false };
        }
        if (fallback_node != nullptr) {
          return { const_cast<node_base *>(fallback_node), static_cast<node_count_type>(fallback_pos), false };
        }
        return { nullptr, 0, false };
      }

      auto const *const internal = static_cast<internal_node const *>(cur);
      size_type const pos        = node_upper_bound_<false>(cur, key);
      if (pos < static_cast<size_type>(cur->count)) {
        fallback_node = cur;
        fallback_pos  = pos;
      }
      cur = node_policy::child_at(internal, pos);
    }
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
      auto const [pos, found] = node_lower_bound_equal_<true>(node, key);
      if (pos < static_cast<size_type>(node->count)) {
        return { const_cast<node_base *>(node), static_cast<node_count_type>(pos), found };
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
  // Insertion details
  // ---------------------------------------------------------------------------

  /** @brief Mutable position of a just-inserted element during split repairs. */
  struct insert_cursor
  {
    node_base *node;
    size_type position;
  };

  /** @brief Closes a value hole if the pending construction throws. */
  struct value_hole_guard
  {
    btree &tree_;
    node_base *node_;
    size_type hole_;
    size_type count_;
    bool dismissed_ = false;

    constexpr value_hole_guard(btree &tree, node_base *node, size_type hole, size_type count) noexcept
        : tree_ { tree }
        , node_ { node }
        , hole_ { hole }
        , count_ { count }
    {
    }

    value_hole_guard(value_hole_guard const &)             = delete;
    value_hole_guard(value_hole_guard &&)                  = delete;
    value_hole_guard &operator= (value_hole_guard const &) = delete;
    value_hole_guard &operator= (value_hole_guard &&)      = delete;

    constexpr ~value_hole_guard() noexcept
    {
      if (!dismissed_ && hole_ < count_) [[unlikely]] tree_.close_value_hole_(node_, hole_, count_);
    }

    constexpr void dismiss() noexcept { dismissed_ = true; }
  };

  /** @brief Borrows a caller-owned value until a throwing insertion commits.
   *
   * The planned paths keep the value (a node handle's element or a merge
   * source element) in its owner and only move or copy it into the leaf after
   * every allocation and B+ separator copy has succeeded. On any exception the
   * owner therefore still holds its original element rather than a moved-from
   * shell.
   */
  struct node_value_source
  {
    value_type &value;

    constexpr operator value_type const &() const noexcept
        requires std::is_nothrow_copy_constructible_v<value_type>
    {
      return value;
    }

    constexpr operator value_type &&() noexcept
        requires (!std::is_nothrow_copy_constructible_v<value_type> &&
                  std::is_nothrow_move_constructible_v<value_type>)
    {
      return std::move(value);
    }
  };

  /** @brief Allocator-aware temporary value for planned slow commits.
   *
   * Constructing the value before any structural mutation lets a throwing
   * allocator `construct` fail with the tree untouched. Once the nothrow raw
   * move reaches the leaf slot, `release` makes destruction raw; the leaf's
   * normal destruction carries the matching allocator-aware destroy. A
   * `node_value_source` instead borrows the externally owned value until
   * commit.
   */
  struct staged_value_slot
  {
    btree &tree_;
    value_slot_type slot_;
    value_type *external_ = nullptr;
    bool owns_slot_       = true;
    bool transferred_     = false;

    template <class... Args>
    requires (sizeof...(Args) != 1 ||
              (!std::is_same_v<std::remove_cvref_t<Args>, node_value_source> && ...))
    constexpr explicit staged_value_slot(btree &tree, Args &&...args)
        : tree_ { tree }
    {
      (void) slot_.construct_with_allocator(tree_.alloc_, std::forward<Args>(args)...);
    }

    constexpr explicit staged_value_slot(btree &tree, node_value_source source) noexcept
        : tree_ { tree }
        , external_ { std::addressof(source.value) }
        , owns_slot_ { false }
    {
    }

    staged_value_slot(staged_value_slot const &)             = delete;
    staged_value_slot(staged_value_slot &&)                  = delete;
    staged_value_slot &operator= (staged_value_slot const &) = delete;
    staged_value_slot &operator= (staged_value_slot &&)      = delete;

    constexpr ~staged_value_slot() noexcept
    {
      if (!owns_slot_) return;
      if (transferred_) {
        slot_.destroy();
      } else {
        slot_.destroy_with_allocator(tree_.alloc_);
      }
    }

    [[nodiscard]] constexpr value_type &get() noexcept
    {
      if (external_ != nullptr) return *external_;
      return slot_.get();
    }
    [[nodiscard]] constexpr value_type const &get() const noexcept
    {
      if (external_ != nullptr) return *external_;
      return slot_.get();
    }
    constexpr void release() noexcept
    {
      if (!owns_slot_) {
        external_ = nullptr;
        return;
      }
      transferred_ = true;
    }
  };

  /** @brief Destroys a preallocated, not-yet-linked node if setup throws. */
  struct node_ownership_guard
  {
    btree &tree_;
    node_base *node_;

    constexpr node_ownership_guard(btree &tree, node_base *node) noexcept
        : tree_ { tree }
        , node_ { node }
    {
    }

    node_ownership_guard(node_ownership_guard const &)             = delete;
    node_ownership_guard(node_ownership_guard &&)                  = delete;
    node_ownership_guard &operator= (node_ownership_guard const &) = delete;
    node_ownership_guard &operator= (node_ownership_guard &&)      = delete;

    constexpr ~node_ownership_guard() noexcept
    {
      if (node_ != nullptr) tree_.destroy_subtree_(node_);
    }

    constexpr void dismiss() noexcept { node_ = nullptr; }
  };

  /** @brief Rolls back an already-inserted leaf element if staging throws. */
  struct value_rollback_guard
  {
    btree &tree_;
    node_base *node_;
    size_type index_;
    bool active_ = true;

    constexpr value_rollback_guard(btree &tree, node_base *node, size_type index) noexcept
        : tree_ { tree }
        , node_ { node }
        , index_ { index }
    {
    }

    value_rollback_guard(value_rollback_guard const &)             = delete;
    value_rollback_guard(value_rollback_guard &&)                  = delete;
    value_rollback_guard &operator= (value_rollback_guard const &) = delete;
    value_rollback_guard &operator= (value_rollback_guard &&)      = delete;

    constexpr ~value_rollback_guard() noexcept
    {
      if (active_) [[unlikely]] tree_.remove_value_at_(node_, index_);
    }

    constexpr void dismiss() noexcept { active_ = false; }
  };

  /** @brief Fixed-capacity stack arena for split/redistribution nodes.
   *
   * @details
   * All nodes are allocated before the first structural mutation; on an
   * exception before ownership transfers, the destructor destroys every
   * still-empty spare. Plan drivers reserve only the nodes they will consume.
   */
  struct insert_arena
  {
    btree &tree_;
    std::array<node_base *, insertion_node_capacity> nodes_;
    size_type count_ = 0;
    size_type used_  = 0;
    bool dismissed_  = false;

    explicit constexpr insert_arena(btree &tree) noexcept
        : tree_ { tree }
    {
    }

    insert_arena(insert_arena const &)             = delete;
    insert_arena(insert_arena &&)                  = delete;
    insert_arena &operator= (insert_arena const &) = delete;
    insert_arena &operator= (insert_arena &&)      = delete;

    constexpr ~insert_arena() noexcept
    {
      if (!dismissed_) [[unlikely]] {
        for (size_type i = count_; i > 0; --i) tree_.destroy_subtree_(nodes_[i - 1]);
      }
    }

    [[nodiscard]] constexpr leaf_node *reserve_leaf(node_base *parent, node_count_type position)
    {
      assert(count_ < insertion_node_capacity);
      leaf_node *node  = tree_.make_leaf_node_(parent, position);
      nodes_[count_++] = node;
      return node;
    }

    [[nodiscard]] constexpr internal_node *reserve_internal(node_base *parent, node_count_type position)
    {
      assert(count_ < insertion_node_capacity);
      internal_node *node = tree_.make_internal_node_(parent, position);
      nodes_[count_++]    = node;
      return node;
    }

    [[nodiscard]] constexpr node_base *reserve_like(node_base const *model)
    {
      return model->is_leaf() ? static_cast<node_base *>(reserve_leaf(nullptr, 0))
                              : static_cast<node_base *>(reserve_internal(nullptr, 0));
    }

    [[nodiscard]] constexpr node_base *take() noexcept
    {
      assert(used_ < count_);
      return nodes_[used_++];
    }

    /** @brief Reserves `model`-kind node and marks it as already consumed by the plan. */
    [[nodiscard]] constexpr node_base *allocate_like(node_base const *model)
    {
      node_base *const node     = reserve_like(model);
      node_base *const consumed = take();
      assert(consumed == node);
      (void) consumed;
      return node;
    }

    /** @brief Reserves an internal node and marks it as already consumed by the plan. */
    [[nodiscard]] constexpr internal_node *allocate_internal()
    {
      internal_node *const node = reserve_internal(nullptr, 0);
      node_base *const consumed = take();
      assert(static_cast<node_base *>(node) == consumed);
      (void) consumed;
      return node;
    }

    /** @brief Marks every reserved node as transferred into the tree. */
    constexpr void dismiss() noexcept
    {
      for (size_type i = count_; i > used_; --i) tree_.destroy_subtree_(nodes_[i - 1]);
      count_ = used_;
      dismissed_ = true;
    }
  };

  // ---- Slot relocation ------------------------------------------------------

  /** @brief Moves live slots as raw bytes; only called when the slot trait holds. */
  template <class Slot>
  static constexpr void byte_move_slots_(Slot *dst, Slot const *src, size_type count) noexcept
  {
    if (count != 0) {
      // The wrapper's copy assignment may be deleted even when its copy/move
      // constructors and destructor are trivial; memmove recreates the
      // implicit-lifetime slot objects without invoking that assignment.
      std::memmove(static_cast<void *>(dst), static_cast<void const *>(src), count * sizeof(Slot));
    }
  }

  /** @brief Relocates one value slot without allocator construct/destroy hooks.
   *
   * Relocation choice follows the value model's nothrow constructor, not the
   * argument category: `pair<const K, V>` must never be moved through a
   * throwing operation while a nothrow copy exists.
   */
  constexpr void relocate_value_slots_(value_slot_type *dst_slots, size_type dst_index, value_slot_type *src_slots, size_type src_index) noexcept
  {
    if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
      (void) node_policy::emplace_slot_raw(dst_slots, dst_index, std::move(src_slots[src_index].get()));
    } else {
      (void) node_policy::emplace_slot_raw(dst_slots, dst_index, std::as_const(src_slots[src_index].get()));
    }
    node_policy::destroy_slot_raw(src_slots, src_index);
  }

  constexpr void relocate_value_(node_base *dst, size_type dst_index, node_base *src, size_type src_index)
  {
    relocate_value_slots_(node_policy::value_slots(dst), dst_index, node_policy::value_slots(src), src_index);
  }

  /** @brief Destroys `node[index]` and shifts the following values left. */
  constexpr void remove_value_at_(node_base *node, size_type index) noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    assert(index < count);
    value_slot_type *const slots = node_policy::value_slots(node);
    node_policy::destroy_slot(alloc_, slots, index);
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        if (index + 1 < count) {
          byte_move_slots_(slots + index, slots + index + 1, count - index - 1);
        }
        node->count = static_cast<node_count_type>(count - 1);
        return;
      }
    }
    for (size_type i = index; i + 1 < count; ++i) relocate_value_slots_(slots, i, slots, i + 1);
    node->count = static_cast<node_count_type>(count - 1);
  }

  /** @brief Shifts `[index, count)` right, leaving slot `index` destroyed. */
  constexpr void open_value_gap_raw_(node_base *node, size_type index, size_type count)
  {
    value_slot_type *const slots = node_policy::value_slots(node);
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        if (count > index) {
          byte_move_slots_(slots + index + 1, slots + index, count - index);
        }
        return;
      }
    }
    for (size_type i = count; i > index; --i) relocate_value_slots_(slots, i, slots, i - 1);
  }

  /** @brief Opens a `gap`-slot hole at `index` by shifting `[index, count)` right. */
  constexpr void open_value_gap_n_raw_(node_base *node, size_type index, size_type count, size_type gap) noexcept
  {
    if (gap == 0 || count == index) return;
    value_slot_type *const slots = node_policy::value_slots(node);
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        byte_move_slots_(slots + index + gap, slots + index, count - index);
        return;
      }
    }
    for (size_type i = count; i > index; --i) {
      relocate_value_slots_(slots, i + gap - 1, slots, i - 1);
    }
  }

  /** @brief Closes a `gap`-slot hole at `index` by shifting `[index + gap, count)` left. */
  constexpr void close_value_gap_n_raw_(node_base *node, size_type index, size_type count, size_type gap) noexcept
  {
    if (gap == 0 || index + gap >= count) return;
    value_slot_type *const slots = node_policy::value_slots(node);
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        byte_move_slots_(slots + index, slots + index + gap, count - index - gap);
        return;
      }
    }
    for (size_type i = index; i + gap < count; ++i) {
      relocate_value_slots_(slots, i, slots, i + gap);
    }
  }

  /** @brief Shifts `[hole + 1, count]` left into `hole`, destroying the tail. */
  constexpr void close_value_hole_(node_base *node, size_type hole, size_type count) noexcept
  {
    value_slot_type *const slots = node_policy::value_slots(node);
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        if (count > hole) {
          byte_move_slots_(slots + hole, slots + hole + 1, count - hole);
        }
        return;
      }
    }
    for (size_type i = hole; i < count; ++i) relocate_value_slots_(slots, i, slots, i + 1);
  }

  /** @brief Opens a hole while advancing the guard so rollback sees each step. */
  constexpr void open_value_hole_(node_base *node, size_type index, size_type count, value_hole_guard &guard)
  {
    value_slot_type *const slots = node_policy::value_slots(node);
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        if (count > index) {
          byte_move_slots_(slots + index + 1, slots + index, count - index);
          guard.hole_ = index;
        }
        return;
      }
    }
    for (size_type i = count; i > index; --i) {
      relocate_value_slots_(slots, i, slots, i - 1);
      guard.hole_ = i - 1;
    }
  }

  // ---- B+ separator-key slot relocation -------------------------------------

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  [[nodiscard]] constexpr key_slot_type *key_slots_(internal_node *node) noexcept
  {
    return node_policy::key_slots(node);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void relocate_key_slots_(internal_node *dst, size_type dst_index, internal_node *src, size_type src_index) noexcept
  {
    key_slot_type *const src_slots = key_slots_(src);
    if constexpr (std::is_nothrow_move_constructible_v<key_type>) {
      (void) node_policy::emplace_key_raw(dst, dst_index, std::move(src_slots[src_index].get()));
    } else {
      (void) node_policy::emplace_key_raw(dst, dst_index, std::as_const(src_slots[src_index].get()));
    }
    node_policy::destroy_key_raw(src, src_index);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void open_key_gap_raw_(internal_node *node, size_type index, size_type count)
  {
    key_slot_type *const slots = key_slots_(node);
    if constexpr (key_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        if (count > index) {
          byte_move_slots_(slots + index + 1, slots + index, count - index);
        }
        return;
      }
    }
    for (size_type i = count; i > index; --i) relocate_key_slots_(node, i, node, i - 1);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void close_key_hole_(internal_node *node, size_type hole, size_type count) noexcept
  {
    key_slot_type *const slots = key_slots_(node);
    if constexpr (key_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        if (count > hole) {
          byte_move_slots_(slots + hole, slots + hole + 1, count - hole);
        }
        return;
      }
    }
    for (size_type i = hole; i < count; ++i) relocate_key_slots_(node, i, node, i + 1);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void open_key_gap_n_raw_(internal_node *node, size_type index, size_type count, size_type gap) noexcept
  {
    if (gap == 0 || count == index) return;
    key_slot_type *const slots = key_slots_(node);
    if constexpr (key_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        byte_move_slots_(slots + index + gap, slots + index, count - index);
        return;
      }
    }
    for (size_type i = count; i > index; --i) {
      relocate_key_slots_(node, i + gap - 1, node, i - 1);
    }
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void close_key_gap_n_raw_(internal_node *node, size_type index, size_type count, size_type gap) noexcept
  {
    if (gap == 0 || index + gap >= count) return;
    key_slot_type *const slots = key_slots_(node);
    if constexpr (key_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        byte_move_slots_(slots + index, slots + index + gap, count - index - gap);
        return;
      }
    }
    for (size_type i = index; i + gap < count; ++i) {
      relocate_key_slots_(node, i, node, i + gap);
    }
  }

  /** @brief Constructs a B+ separator from a pre-staged local key. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void emplace_staged_key_(internal_node *parent, size_type index, key_type &staged) noexcept
  {
    if constexpr (std::is_nothrow_move_constructible_v<key_type>) {
      (void) node_policy::emplace_key_raw(parent, index, std::move(staged));
    } else {
      (void) node_policy::emplace_key_raw(parent, index, std::as_const(staged));
    }
  }

  /** @brief Replaces an occupied B+ separator with a pre-staged key. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void replace_staged_key_(internal_node *parent, size_type index, key_type &staged) noexcept
  {
    node_policy::destroy_key_raw(parent, index);
    emplace_staged_key_(parent, index, staged);
  }

  // ---- Child-pointer maintenance --------------------------------------------

  /** @brief Inserts `child` at `index`, shifting old children right. */
  constexpr void insert_child_(internal_node *parent, size_type index, node_base *child, size_type old_child_count) noexcept
  {
    assert(index <= old_child_count);
    for (size_type j = old_child_count; j > index; --j) parent->children[j] = parent->children[j - 1];
    parent->children[index] = child;
    for (size_type j = index; j <= old_child_count; ++j) {
      assert(parent->children[j] != nullptr);
      parent->children[j]->parent   = parent;
      parent->children[j]->position = static_cast<node_count_type>(j);
    }
  }

  // ---- Argument aliasing and value insertion --------------------------------

  template <class T, std::size_t... I>
  [[nodiscard]] static consteval bool tuple_protocol_at_(std::index_sequence<I...>)
  {
    return (btree_detail::tuple_gettable<T, I> && ...);
  }

  template <class T>
  [[nodiscard]] static consteval bool has_tuple_protocol_()
  {
    if constexpr (requires { std::tuple_size<T>::value; }) {
      return tuple_protocol_at_<T>(std::make_index_sequence<std::tuple_size<T>::value> {});
    } else {
      return false;
    }
  }

  /** @brief Whether an argument refers to storage inside `node`'s value slots. */
  template <class Arg>
  [[nodiscard]] static constexpr bool argument_aliases_node_(node_base const *node, Arg const &arg) noexcept
  {
    using arg_type = std::remove_cvref_t<Arg>;
    if constexpr (has_tuple_protocol_<arg_type>()) {
      return std::apply([node](auto const &...elements) constexpr { return (argument_aliases_node_(node, elements) || ...); }, arg);
    } else {
      if (std::is_constant_evaluated()) return true;
      auto const address = reinterpret_cast<std::uintptr_t>(std::addressof(arg));
      auto const first   = reinterpret_cast<std::uintptr_t>(node_policy::value_slots(const_cast<node_base *>(node)));
      return address >= first && address < first + static_cast<std::uintptr_t>(sizeof(value_slot_type)) * fanout;
    }
  }

  template <class... Args>
  constexpr void insert_value_at_no_alias_(node_base *node, size_type index, size_type count, Args &&...args)
  {
    value_hole_guard guard { *this, node, count, count };
    open_value_hole_(node, index, count, guard);
    (void) node_policy::emplace_value(alloc_, node, index, std::forward<Args>(args)...);
    guard.dismiss();
  }

  template <class... Args>
  constexpr void insert_value_at_(node_base *node, size_type index, size_type count, Args &&...args)
  {
    // A mapped argument may refer to a slot the shift below destroys; keep it
    // in a local before opening the hole. Appends never move existing slots.
    if constexpr (sizeof...(Args) != 0) {
      if (index < count && (argument_aliases_node_(node, args) || ...)) [[unlikely]] {
        value_type tmp(std::forward<Args>(args)...);
        if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
          insert_value_at_no_alias_(node, index, count, std::move(tmp));
        } else {
          insert_value_at_no_alias_(node, index, count, tmp);
        }
        return;
      }
    }
    insert_value_at_no_alias_(node, index, count, std::forward<Args>(args)...);
  }

  // ---- Result helpers -------------------------------------------------------

  [[nodiscard]] constexpr insert_result_type inserted_result_(insert_cursor const &cursor) const noexcept
  {
    iterator it { cursor.node, static_cast<difference_type>(cursor.position) };
    if constexpr (is_multi) {
      return it;
    } else {
      return { it, true };
    }
  }

  [[nodiscard]] constexpr insert_result_type existing_result_(location const &loc) noexcept
  {
    iterator it = make_iter_(loc);
    if constexpr (is_multi) {
      return it;
    } else {
      return { it, false };
    }
  }

  // ---- Insertion descent and hints ------------------------------------------

  /** @brief Locates the leaf insertion slot and detects unique duplicates.
   *
   * Unique B-trees stop at an equal internal value; multi containers route
   * with `upper_bound` everywhere so a new equivalent key is appended after
   * every existing one.
   */
  template <class K>
  [[nodiscard]] constexpr location descend_insert_(K const &key) const
  {
    if (root_ == nullptr) [[unlikely]] return { nullptr, 0, false };
    node_base *node = root_;
    if constexpr (node_policy::values_in_internal_nodes) {
      if constexpr (is_multi) {
        while (!node->is_leaf()) {
          size_type const pos = node_upper_bound_<false>(node, key);
          node                = node_policy::child_at(static_cast<internal_node *>(node), pos);
        }
        size_type const pos = node_upper_bound_<true>(node, key);
        return { node, static_cast<node_count_type>(pos), false };
      } else if constexpr (compare_to_for_key_<K>()) {
        while (!node->is_leaf()) {
          auto const [pos, found] = node_lower_bound_equal_<false>(node, key);
          if (found) return { node, static_cast<node_count_type>(pos), true };
          node = node_policy::child_at(static_cast<internal_node *>(node), pos);
        }
        auto const [pos, found] = node_lower_bound_equal_<true>(node, key);
        return { node, static_cast<node_count_type>(pos), found };
      } else {
        while (!node->is_leaf()) {
          size_type const pos = node_lower_bound_<false>(node, key);
          node                = node_policy::child_at(static_cast<internal_node *>(node), pos);
        }
        size_type const pos = node_lower_bound_<true>(node, key);
        if (pos < static_cast<size_type>(node->count)) {
          return { node, static_cast<node_count_type>(pos), key_equals_at_lower_bound_<true>(node, pos, key) };
        }
        node_base *child = node;
        for (;;) {
          node_base *const parent = child->parent;
          if (parent == nullptr) return { node, static_cast<node_count_type>(pos), false };
          size_type const child_index = static_cast<size_type>(child->position);
          if (child_index < static_cast<size_type>(parent->count)) {
            if (key_equals_at_lower_bound_<false>(parent, child_index, key)) {
              return { parent, static_cast<node_count_type>(child_index), true };
            }
            return { node, static_cast<node_count_type>(pos), false };
          }
          child = parent;
        }
      }
    } else {
      while (!node->is_leaf()) {
        size_type const pos = node_upper_bound_<false>(node, key);
        node                = node_policy::child_at(static_cast<internal_node *>(node), pos);
      }
      if constexpr (is_multi) {
        size_type const pos = node_upper_bound_<true>(node, key);
        return { node, static_cast<node_count_type>(pos), false };
      } else {
        auto const [pos, found] = node_lower_bound_equal_<true>(node, key);
        return { node, static_cast<node_count_type>(pos), found };
      }
    }
  }

  [[nodiscard]] constexpr key_type const &iterator_key_at_(const_iterator const &it) const noexcept
  {
    size_type const pos = static_cast<size_type>(it.position_);
    if (it.node_->is_leaf()) return node_policy::key_at(static_cast<leaf_node const *>(it.node_), pos);
    return node_policy::key_at(static_cast<internal_node const *>(it.node_), pos);
  }

  [[nodiscard]] constexpr value_type &iterator_value_at_(const_iterator const &it) noexcept
  {
    return node_policy::value_at(it.node_, static_cast<size_type>(it.position_));
  }

  /** @brief Validates a unique-key hint against its immediate neighbours. */
  template <class K>
  [[nodiscard]] constexpr location locate_with_hint_(const_iterator hint, K const &key) const
  {
    assert(root_ != nullptr && "locate_with_hint_ requires a non-empty tree");

    auto const accept = [](location loc) constexpr -> location { return loc; };

    if (hint.node_ == nullptr || hint.position_ < 0) {
      assert(rightmost_ != nullptr && rightmost_->is_leaf() && rightmost_->count > 0);
      size_type const last_pos = static_cast<size_type>(rightmost_->count) - 1;
      if (key_less_(node_key_at_<true>(rightmost_, last_pos), key)) {
        return accept(location { rightmost_, rightmost_->count, false });
      }
      return descend_insert_(key);
    }

    if (!hint.node_->is_leaf() || static_cast<size_type>(hint.position_) >= static_cast<size_type>(hint.node_->count)) {
      return descend_insert_(key);
    }

    size_type const pos      = static_cast<size_type>(hint.position_);
    key_type const &hint_key = node_key_at_<true>(hint.node_, pos);

    if (key_less_(key, hint_key)) {
      if (hint.node_ == leftmost_ && pos == 0) {
        return accept(location { hint.node_, static_cast<node_count_type>(0), false });
      }
      const_iterator previous = hint;
      --previous;
      if (previous.node_ != nullptr && previous.position_ >= 0) {
        size_type const previous_pos = static_cast<size_type>(previous.position_);
        key_type const &previous_key = iterator_key_at_(previous);
        if (!key_less_(key, previous_key)) {
          if (!key_less_(previous_key, key)) {
            return accept(location { previous.node_, static_cast<node_count_type>(previous_pos), true });
          }
          if (previous.node_ == hint.node_) {
            return accept(location { hint.node_, static_cast<node_count_type>(pos), false });
          }
          if (previous.node_->is_leaf()) {
            if constexpr (node_policy::leaf_linked) {
              return accept(location { previous.node_, static_cast<node_count_type>(previous_pos + 1), false });
            } else {
              return accept(location { hint.node_, static_cast<node_count_type>(pos), false });
            }
          }
          return accept(location { hint.node_, static_cast<node_count_type>(pos), false });
        }
      }
      return descend_insert_(key);
    }

    if (!key_less_(hint_key, key)) {
      return accept(location { hint.node_, static_cast<node_count_type>(pos), true });
    }

    if (hint.node_ == rightmost_ && pos + 1 == static_cast<size_type>(hint.node_->count)) {
      return accept(location { hint.node_, static_cast<node_count_type>(pos + 1), false });
    }
    const_iterator next = hint;
    ++next;
    if (next.node_ == nullptr || next.position_ < 0) {
      return accept(location { hint.node_, static_cast<node_count_type>(pos + 1), false });
    }
    size_type const next_pos = static_cast<size_type>(next.position_);
    key_type const &next_key = iterator_key_at_(next);
    if (!key_less_(next_key, key)) {
      if (!key_less_(key, next_key)) {
        return accept(location { next.node_, static_cast<node_count_type>(next_pos), true });
      }
      return accept(location { hint.node_, static_cast<node_count_type>(pos + 1), false });
    }
    return descend_insert_(key);
  }

  // ---- Insertion paths ------------------------------------------------------

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_empty_(Args &&...args)
  {
    leaf_node *leaf = make_leaf_node_(nullptr, 0);
    node_ownership_guard guard { *this, leaf };
    (void) node_policy::emplace_value(alloc_, leaf, 0, std::forward<Args>(args)...);
    leaf->count = 1;
    root_       = leaf;
    leftmost_   = leaf;
    rightmost_  = leaf;
    size_       = 1;
    guard.dismiss();
    return inserted_result_(insert_cursor { leaf, 0 });
  }

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_leaf_fast_(location const &loc, Args &&...args)
  {
    size_type const count = static_cast<size_type>(loc.node->count);
    assert(count < max_values_per_node);
    size_type const index = static_cast<size_type>(loc.position);
    insert_value_at_(loc.node, index, count, std::forward<Args>(args)...);
    loc.node->count = static_cast<node_count_type>(count + 1);
    ++size_;
    return inserted_result_(insert_cursor { loc.node, index });
  }

  // ---- Split and root-link primitives ---------------------------------------

  /** @brief Moves the right portion of a B-tree node into an empty `right` node.
   *
   * The pivot value stays constructed in `node[left_count]` until the parent
   * promotion relocates it; only the right portion is moved here.
   */
  constexpr void split_btree_node_(node_base *node, node_base *right, size_type left_count, size_type right_count)
  {
    auto const count = static_cast<size_type>(node->count);
    assert(count == left_count + 1 + right_count);
    assert(right->count == 0);
    (void) count;
    for (size_type j = 0; j < right_count; ++j) {
      relocate_value_(right, j, node, left_count + 1 + j);
    }
    if (!node->is_leaf()) {
      auto *const left_internal  = static_cast<internal_node *>(node);
      auto *const right_internal = static_cast<internal_node *>(right);
      for (size_type j = 0; j <= right_count; ++j) {
        node_base *const child = left_internal->children[left_count + 1 + j];
        assert(child != nullptr);
        right_internal->children[j]                 = child;
        child->parent                               = right;
        child->position                             = static_cast<node_count_type>(j);
        left_internal->children[left_count + 1 + j] = nullptr;
      }
    }
    node->count  = static_cast<node_count_type>(left_count);
    right->count = static_cast<node_count_type>(right_count);
    if (node->is_leaf() && rightmost_ == node) rightmost_ = right;
  }

  /** @brief Moves the right portion of a B+ leaf into `right` and links the chain. */
  constexpr void split_bplus_leaf_(node_base *node, node_base *right, size_type left_count, size_type right_count)
  {
    auto const count = static_cast<size_type>(node->count);
    assert(count == left_count + right_count);
    assert(right->count == 0);
    (void) count;
    auto *const left    = static_cast<leaf_node *>(node);
    auto *const right_l = static_cast<leaf_node *>(right);
    for (size_type j = 0; j < right_count; ++j) {
      relocate_value_(right, j, node, left_count + j);
    }
    left->count        = static_cast<node_count_type>(left_count);
    right_l->count     = static_cast<node_count_type>(right_count);
    right_l->prev_leaf = left;
    right_l->next_leaf = left->next_leaf;
    if (left->next_leaf != nullptr) left->next_leaf->prev_leaf = right_l;
    left->next_leaf = right_l;
    if (rightmost_ == node) rightmost_ = right_l;
  }

  /** @brief Moves right-side separator keys and children into `right`. */
  constexpr void split_bplus_internal_(node_base *node, node_base *right, size_type left_count, size_type right_count)
  {
    auto const count = static_cast<size_type>(node->count);
    assert(count == left_count + 1 + right_count);
    assert(right->count == 0);
    (void) count;
    auto *const left_internal  = static_cast<internal_node *>(node);
    auto *const right_internal = static_cast<internal_node *>(right);
    for (size_type j = 0; j < right_count; ++j) {
      relocate_key_slots_(right_internal, j, left_internal, left_count + 1 + j);
    }
    for (size_type j = 0; j <= right_count; ++j) {
      node_base *const child = left_internal->children[left_count + 1 + j];
      assert(child != nullptr);
      right_internal->children[j]                 = child;
      child->parent                               = right;
      child->position                             = static_cast<node_count_type>(j);
      left_internal->children[left_count + 1 + j] = nullptr;
    }
    left_internal->count  = static_cast<node_count_type>(left_count);
    right_internal->count = static_cast<node_count_type>(right_count);
  }

  constexpr void split_node_(node_base *node, node_base *right, size_type left_count, size_type right_count)
  {
    if constexpr (node_policy::values_in_internal_nodes) {
      split_btree_node_(node, right, left_count, right_count);
    } else if (node->is_leaf()) {
      split_bplus_leaf_(node, right, left_count, right_count);
    } else {
      split_bplus_internal_(node, right, left_count, right_count);
    }
  }

  /** @brief Promotes a split pivot into `parent` and links `right` as a child. */
  constexpr void promote_split_into_parent_(internal_node *parent, size_type child_index, node_base *node,
                                            node_base *right, size_type left_count, stdex::optional<key_type> &staged_separator)
  {
    size_type const parent_count = static_cast<size_type>(parent->count);
    if constexpr (node_policy::values_in_internal_nodes) {
      open_value_gap_raw_(parent, child_index, parent_count);
      relocate_value_(parent, child_index, node, left_count);
    } else if (node->is_leaf()) {
      assert(staged_separator.has_value());
      open_key_gap_raw_(parent, child_index, parent_count);
      emplace_staged_key_(parent, child_index, *staged_separator);
    } else {
      open_key_gap_raw_(parent, child_index, parent_count);
      relocate_key_slots_(parent, child_index, static_cast<internal_node *>(node), left_count);
    }
    insert_child_(parent, child_index + 1, right, parent_count + 1);
    parent->count = static_cast<node_count_type>(parent_count + 1);
  }

  /** @brief Links two halves under a freshly allocated root. */
  constexpr void link_split_root_(node_base *node, node_base *right, size_type left_count,
                                  internal_node *new_root, stdex::optional<key_type> &staged_separator)
  {
    if constexpr (node_policy::values_in_internal_nodes) {
      relocate_value_(new_root, 0, node, left_count);
    } else if (node->is_leaf()) {
      assert(staged_separator.has_value());
      emplace_staged_key_(new_root, 0, *staged_separator);
    } else {
      relocate_key_slots_(new_root, 0, static_cast<internal_node *>(node), left_count);
    }
    new_root->children[0] = node;
    node->parent          = new_root;
    node->position        = 0;
    new_root->children[1] = right;
    right->parent         = new_root;
    right->position       = 1;
    new_root->count       = 1;
    new_root->parent      = nullptr;
    new_root->position    = 0;
    root_                 = new_root;
  }

  // ---- Cursor repair across splits ------------------------------------------

  constexpr void adjust_cursor_after_nonroot_split_(insert_cursor &cursor, node_base *node, node_base *right,
                                                    size_type left_count, internal_node *parent, size_type child_index) const noexcept
  {
    if (cursor.node != node) return;
    if constexpr (node_policy::values_in_internal_nodes) {
      size_type const pos = cursor.position;
      if (pos < left_count) return;
      if (pos == left_count) {
        cursor.node     = parent;
        cursor.position = child_index;
        return;
      }
      cursor.node     = right;
      cursor.position = pos - left_count - 1;
    } else if (node->is_leaf()) {
      if (cursor.position >= left_count) {
        cursor.node = right;
        cursor.position -= left_count;
      }
    }
  }

  constexpr void adjust_cursor_after_root_split_(insert_cursor &cursor, node_base *node, node_base *right,
                                                 size_type left_count, internal_node *new_root) const noexcept
  {
    if (cursor.node != node) return;
    if constexpr (node_policy::values_in_internal_nodes) {
      size_type const pos = cursor.position;
      if (pos < left_count) return;
      if (pos == left_count) {
        cursor.node     = new_root;
        cursor.position = 0;
        return;
      }
      cursor.node     = right;
      cursor.position = pos - left_count - 1;
    } else if (node->is_leaf()) {
      if (cursor.position >= left_count) {
        cursor.node = right;
        cursor.position -= left_count;
      }
    }
  }

  // ---- B* redistribution primitives -----------------------------------------

  enum class neighbor_side : std::uint8_t
  {
    none,
    left,
    right
  };

  /** @brief Moves `to_move` values from `node` into its left sibling through the parent. */
  constexpr void rotate_btree_left_(internal_node *parent, size_type child_index, size_type to_move,
                                    insert_cursor *cursor)
  {
    assert(child_index > 0 && child_index <= static_cast<size_type>(parent->count));
    assert(to_move >= 1);
    node_base *const node  = parent->children[child_index];
    node_base *const left  = parent->children[child_index - 1];

    size_type const left_count   = static_cast<size_type>(left->count);
    size_type const node_count   = static_cast<size_type>(node->count);
    size_type const parent_index = child_index - 1;
    assert(left_count + to_move <= max_values_per_node);
    assert(to_move <= node_count);
    assert(node_count - to_move >= min_values_per_node);

    if (cursor != nullptr && cursor->node == node) {
      size_type const p = cursor->position;
      if (p < to_move) {
        if (p + 1 == to_move) {
          cursor->node     = parent;
          cursor->position = parent_index;
        } else {
          cursor->node     = left;
          cursor->position = left_count + 1 + p;
        }
      } else {
        cursor->position = p - to_move;
      }
    }

    relocate_value_(left, left_count, parent, parent_index);
    for (size_type j = 0; j + 1 < to_move; ++j) {
      relocate_value_(left, left_count + 1 + j, node, j);
    }
    relocate_value_(parent, parent_index, node, to_move - 1);
    close_value_gap_n_raw_(node, 0, node_count, to_move);
    left->count = static_cast<node_count_type>(left_count + to_move);
    node->count = static_cast<node_count_type>(node_count - to_move);

    if (!node->is_leaf()) {
      auto *const left_internal = static_cast<internal_node *>(left);
      auto *const node_internal = static_cast<internal_node *>(node);
      for (size_type j = 0; j < to_move; ++j) {
        node_base *const moved                      = node_internal->children[j];
        left_internal->children[left_count + 1 + j] = moved;
        moved->parent                               = left;
        moved->position                             = static_cast<node_count_type>(left_count + 1 + j);
      }
      size_type const new_node_count = node_count - to_move;
      for (size_type j = 0; j <= new_node_count; ++j) {
        node_base *const child     = node_internal->children[j + to_move];
        node_internal->children[j] = child;
        assert(child != nullptr);
        child->parent   = node;
        child->position = static_cast<node_count_type>(j);
      }
      for (size_type j = new_node_count + 1; j <= node_count; ++j) node_internal->children[j] = nullptr;
    }
  }

  /** @brief Moves `to_move` values from `node` into its right sibling through the parent. */
  constexpr void rotate_btree_right_(internal_node *parent, size_type child_index, size_type to_move,
                                     insert_cursor *cursor)
  {
    assert(child_index < static_cast<size_type>(parent->count));
    assert(to_move >= 1);
    node_base *const node  = parent->children[child_index];
    node_base *const right = parent->children[child_index + 1];

    size_type const node_count  = static_cast<size_type>(node->count);
    size_type const right_count = static_cast<size_type>(right->count);
    assert(right_count + to_move <= max_values_per_node);
    assert(to_move <= node_count);
    assert(node_count - to_move >= min_values_per_node);

    if (cursor != nullptr && cursor->node == node) {
      size_type const p = cursor->position;
      if (p >= node_count - to_move) {
        if (p == node_count - to_move) {
          cursor->node     = parent;
          cursor->position = child_index;
        } else {
          cursor->node     = right;
          cursor->position = p - (node_count - to_move) - 1;
        }
      }
    }

    open_value_gap_n_raw_(right, 0, right_count, to_move);
    relocate_value_(right, to_move - 1, parent, child_index);
    for (size_type j = 0; j + 1 < to_move; ++j) {
      relocate_value_(right, j, node, node_count - to_move + 1 + j);
    }
    relocate_value_(parent, child_index, node, node_count - to_move);
    right->count = static_cast<node_count_type>(right_count + to_move);
    node->count  = static_cast<node_count_type>(node_count - to_move);

    if (!node->is_leaf()) {
      auto *const node_internal  = static_cast<internal_node *>(node);
      auto *const right_internal = static_cast<internal_node *>(right);
      for (size_type j = right_count + 1; j > 0; --j) {
        right_internal->children[j - 1 + to_move] = right_internal->children[j - 1];
      }
      for (size_type j = 0; j < to_move; ++j) {
        node_base *const moved      = node_internal->children[node_count - to_move + 1 + j];
        right_internal->children[j] = moved;
        moved->parent               = right;
        moved->position             = static_cast<node_count_type>(j);
      }
      for (size_type j = 0; j <= right_count + to_move; ++j) {
        node_base *const child = right_internal->children[j];
        assert(child != nullptr);
        child->parent   = right;
        child->position = static_cast<node_count_type>(j);
      }
      for (size_type j = node_count - to_move + 1; j <= node_count; ++j) node_internal->children[j] = nullptr;
      for (size_type j = 0; j <= node_count - to_move; ++j) {
        node_base *const child = node_internal->children[j];
        assert(child != nullptr);
        child->parent   = node;
        child->position = static_cast<node_count_type>(j);
      }
    }
  }

  /** @brief Moves the first `to_move` values of a B+ leaf into its left sibling. */
  constexpr void rotate_bplus_leaf_left_(internal_node *parent, size_type child_index, size_type to_move,
                                         stdex::optional<key_type> &staged_separator, insert_cursor *cursor)
  {
    assert(!node_policy::values_in_internal_nodes);
    assert(child_index > 0 && child_index <= static_cast<size_type>(parent->count));
    assert(to_move >= 1);
    node_base *const node = parent->children[child_index];
    node_base *const left = parent->children[child_index - 1];

    size_type const left_count = static_cast<size_type>(left->count);
    size_type const node_count = static_cast<size_type>(node->count);
    assert(left_count + to_move <= max_values_per_node);
    assert(to_move <= node_count);
    assert(node_count - to_move >= min_values_per_node);

    if (cursor != nullptr && cursor->node == node) {
      size_type const p = cursor->position;
      if (p < to_move) {
        cursor->node     = left;
        cursor->position = left_count + p;
      } else {
        cursor->position = p - to_move;
      }
    }

    for (size_type j = 0; j < to_move; ++j) {
      relocate_value_(left, left_count + j, node, j);
    }
    close_value_gap_n_raw_(node, 0, node_count, to_move);
    left->count = static_cast<node_count_type>(left_count + to_move);
    node->count = static_cast<node_count_type>(node_count - to_move);
    assert(staged_separator.has_value());
    replace_staged_key_(parent, child_index - 1, *staged_separator);
  }

  /** @brief Moves the last `to_move` values of a B+ leaf into its right sibling. */
  constexpr void rotate_bplus_leaf_right_(internal_node *parent, size_type child_index, size_type to_move,
                                          stdex::optional<key_type> &staged_separator, insert_cursor *cursor)
  {
    assert(!node_policy::values_in_internal_nodes);
    assert(child_index < static_cast<size_type>(parent->count));
    assert(to_move >= 1);
    node_base *const node  = parent->children[child_index];
    node_base *const right = parent->children[child_index + 1];

    size_type const node_count  = static_cast<size_type>(node->count);
    size_type const right_count = static_cast<size_type>(right->count);
    assert(right_count + to_move <= max_values_per_node);
    assert(to_move <= node_count);
    assert(node_count - to_move >= min_values_per_node);

    if (cursor != nullptr && cursor->node == node && cursor->position >= node_count - to_move) {
      cursor->node     = right;
      cursor->position = cursor->position - (node_count - to_move);
    }

    open_value_gap_n_raw_(right, 0, right_count, to_move);
    for (size_type j = 0; j < to_move; ++j) {
      relocate_value_(right, j, node, node_count - to_move + j);
    }
    right->count = static_cast<node_count_type>(right_count + to_move);
    node->count  = static_cast<node_count_type>(node_count - to_move);
    assert(staged_separator.has_value());
    replace_staged_key_(parent, child_index, *staged_separator);
  }

  /** @brief Moves `to_move` separator keys from a B+ internal child into its left sibling. */
  constexpr void rotate_bplus_internal_left_(internal_node *parent, size_type child_index, size_type to_move)
  {
    assert(!node_policy::values_in_internal_nodes);
    assert(child_index > 0 && child_index <= static_cast<size_type>(parent->count));
    assert(to_move >= 1);
    auto *const node = static_cast<internal_node *>(parent->children[child_index]);
    auto *const left = static_cast<internal_node *>(parent->children[child_index - 1]);

    size_type const left_count   = static_cast<size_type>(left->count);
    size_type const node_count   = static_cast<size_type>(node->count);
    size_type const parent_index = child_index - 1;
    assert(left_count + to_move <= max_values_per_node);
    assert(to_move <= node_count);
    assert(node_count - to_move >= min_values_per_node);

    relocate_key_slots_(left, left_count, parent, parent_index);
    for (size_type j = 0; j + 1 < to_move; ++j) {
      relocate_key_slots_(left, left_count + 1 + j, node, j);
    }
    relocate_key_slots_(parent, parent_index, node, to_move - 1);
    close_key_gap_n_raw_(node, 0, node_count, to_move);
    left->count = static_cast<node_count_type>(left_count + to_move);
    node->count = static_cast<node_count_type>(node_count - to_move);

    for (size_type j = 0; j < to_move; ++j) {
      node_base *const moved             = node->children[j];
      left->children[left_count + 1 + j] = moved;
      moved->parent                      = left;
      moved->position                    = static_cast<node_count_type>(left_count + 1 + j);
    }
    size_type const new_node_count = node_count - to_move;
    for (size_type j = 0; j <= new_node_count; ++j) {
      node_base *const child = node->children[j + to_move];
      node->children[j]      = child;
      assert(child != nullptr);
      child->parent   = node;
      child->position = static_cast<node_count_type>(j);
    }
    for (size_type j = new_node_count + 1; j <= node_count; ++j) node->children[j] = nullptr;
  }

  /** @brief Moves `to_move` separator keys from a B+ internal child into its right sibling. */
  constexpr void rotate_bplus_internal_right_(internal_node *parent, size_type child_index, size_type to_move)
  {
    assert(!node_policy::values_in_internal_nodes);
    assert(child_index < static_cast<size_type>(parent->count));
    assert(to_move >= 1);
    auto *const node  = static_cast<internal_node *>(parent->children[child_index]);
    auto *const right = static_cast<internal_node *>(parent->children[child_index + 1]);

    size_type const node_count  = static_cast<size_type>(node->count);
    size_type const right_count = static_cast<size_type>(right->count);
    assert(right_count + to_move <= max_values_per_node);
    assert(to_move <= node_count);
    assert(node_count - to_move >= min_values_per_node);

    open_key_gap_n_raw_(right, 0, right_count, to_move);
    relocate_key_slots_(right, to_move - 1, parent, child_index);
    for (size_type j = 0; j + 1 < to_move; ++j) {
      relocate_key_slots_(right, j, node, node_count - to_move + 1 + j);
    }
    relocate_key_slots_(parent, child_index, node, node_count - to_move);
    right->count = static_cast<node_count_type>(right_count + to_move);
    node->count  = static_cast<node_count_type>(node_count - to_move);

    for (size_type j = right_count + 1; j > 0; --j) {
      right->children[j - 1 + to_move] = right->children[j - 1];
    }
    for (size_type j = 0; j < to_move; ++j) {
      node_base *const moved = node->children[node_count - to_move + 1 + j];
      right->children[j]     = moved;
      moved->parent          = right;
      moved->position        = static_cast<node_count_type>(j);
    }
    for (size_type j = 0; j <= right_count + to_move; ++j) {
      node_base *const child = right->children[j];
      assert(child != nullptr);
      child->parent   = right;
      child->position = static_cast<node_count_type>(j);
    }
    for (size_type j = node_count - to_move + 1; j <= node_count; ++j) node->children[j] = nullptr;
    for (size_type j = 0; j <= node_count - to_move; ++j) {
      node_base *const child = node->children[j];
      assert(child != nullptr);
      child->parent   = node;
      child->position = static_cast<node_count_type>(j);
    }
  }

  constexpr void rotate_node_(internal_node *parent, size_type child_index, neighbor_side side, size_type to_move,
                              stdex::optional<key_type> &staged_separator, insert_cursor *cursor)
  {
    bool const sibling_on_left = side == neighbor_side::left;
    if constexpr (node_policy::values_in_internal_nodes) {
      if (sibling_on_left) rotate_btree_left_(parent, child_index, to_move, cursor);
      else rotate_btree_right_(parent, child_index, to_move, cursor);
    } else if (parent->children[child_index]->is_leaf()) {
      if (sibling_on_left) rotate_bplus_leaf_left_(parent, child_index, to_move, staged_separator, cursor);
      else rotate_bplus_leaf_right_(parent, child_index, to_move, staged_separator, cursor);
    } else {
      if (sibling_on_left) rotate_bplus_internal_left_(parent, child_index, to_move);
      else rotate_bplus_internal_right_(parent, child_index, to_move);
    }
  }

  // ---- Slot-position permutation for 2->3 redistribution --------------------

  struct slot_position
  {
    node_base *node;
    size_type index;
  };

  constexpr void move_value_slot_position_(slot_position const &dst, slot_position const &src)
  {
    relocate_value_slots_(node_policy::value_slots(dst.node), dst.index, node_policy::value_slots(src.node), src.index);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void move_key_slot_position_(slot_position const &dst, slot_position const &src)
  {
    relocate_key_slots_(static_cast<internal_node *>(dst.node), dst.index,
                        static_cast<internal_node *>(src.node), src.index);
  }

  /** @brief Permutes live slots `cur[p] -> tgt[p]` using one empty scratch slot. */
  template <bool KeySlots>
  constexpr void permute_slot_positions_(slot_position const *cur, slot_position const *tgt,
                                         size_type count, slot_position scratch)
  {
    constexpr size_type max_count = 2 * fanout + 2;
    constexpr size_type max_slots = 4 * fanout + 6;
    assert(count <= max_count);
    std::array<slot_position, max_slots> unique;
    std::array<size_type, max_count> cur_id;
    std::array<size_type, max_count> tgt_id;
    std::array<bool, max_slots> occupied {};
    std::array<bool, max_count> moved;
    size_type unique_count = 0;
    auto get_id = [&](slot_position addr) constexpr -> size_type {
      for (size_type i = 0; i < unique_count; ++i) {
        if (unique[i].node == addr.node && unique[i].index == addr.index) return i;
      }
      assert(unique_count < max_slots);
      unique[unique_count] = addr;
      return unique_count++;
    };
    auto move_slot = [&](slot_position dst, slot_position src) constexpr {
      if constexpr (KeySlots) move_key_slot_position_(dst, src);
      else move_value_slot_position_(dst, src);
    };

    for (size_type p = 0; p < count; ++p) {
      cur_id[p] = get_id(cur[p]);
      tgt_id[p] = get_id(tgt[p]);
    }
    for (size_type p = 0; p < count; ++p) occupied[cur_id[p]] = true;
    size_type remaining = 0;
    for (size_type p = 0; p < count; ++p) {
      moved[p] = cur_id[p] == tgt_id[p];
      if (!moved[p]) ++remaining;
    }
    if (remaining == 0) return;

    size_type const scratch_id = get_id(scratch);
    assert(!occupied[scratch_id]);
    while (remaining > 0) {
      bool progressed = false;
      for (size_type p = 0; p < count; ++p) {
        if (moved[p] || occupied[tgt_id[p]]) continue;
        move_slot(tgt[p], cur[p]);
        occupied[cur_id[p]] = false;
        occupied[tgt_id[p]] = true;
        moved[p]            = true;
        --remaining;
        progressed = true;
      }
      if (progressed) continue;

      size_type p0 = 0;
      while (p0 < count && moved[p0]) ++p0;
      assert(p0 < count);
      assert(!occupied[scratch_id]);
      move_slot(scratch, cur[p0]);
      occupied[cur_id[p0]] = false;
      occupied[scratch_id] = true;
      size_type dead_id    = cur_id[p0];
      while (true) {
        size_type q = count;
        for (size_type i = 0; i < count; ++i) {
          if (!moved[i] && tgt_id[i] == dead_id) {
            q = i;
            break;
          }
        }
        assert(q < count);
        if (q == p0) {
          move_slot(tgt[p0], scratch);
          occupied[scratch_id] = false;
          occupied[tgt_id[p0]] = true;
          moved[p0]            = true;
          --remaining;
          break;
        }
        move_slot(unique[dead_id], cur[q]);
        occupied[cur_id[q]] = false;
        occupied[dead_id]   = true;
        moved[q]            = true;
        --remaining;
        dead_id = cur_id[q];
      }
    }
  }

  // ---- Pair redistribution (2 nodes + parent pivot -> 3 nodes) --------------

  /** @brief Adjusts the inserted-element cursor across a B-tree value pair. */
  constexpr void adjust_cursor_after_btree_pair_(insert_cursor &cursor, node_base *left, node_base *right,
                                                 node_base *middle, internal_node *parent, size_type left_index,
                                                 size_type a, size_type s0, size_type s1) const noexcept
  {
    size_type p;
    if (cursor.node == left) {
      p = cursor.position;
    } else if (cursor.node == right) {
      p = a + 1 + cursor.position;
    } else {
      return;
    }
    if (p < s0) {
      cursor.node     = left;
      cursor.position = p;
    } else if (p == s0) {
      cursor.node     = parent;
      cursor.position = left_index;
    } else if (p <= s0 + s1) {
      cursor.node     = middle;
      cursor.position = p - s0 - 1;
    } else if (p == s0 + s1 + 1) {
      cursor.node     = parent;
      cursor.position = left_index + 1;
    } else {
      cursor.node     = right;
      cursor.position = p - s0 - s1 - 2;
    }
  }

  /** @brief B-tree/B+ internal 2->3 redistribution through the parent pivot. */
  template <bool KeySlots>
  constexpr void pair_redistribute_values_(internal_node *parent, size_type left_index, node_base *middle,
                                           insert_cursor *cursor)
  {
    node_base *const left  = parent->children[left_index];
    node_base *const right = parent->children[left_index + 1];
    size_type const a  = static_cast<size_type>(left->count);
    size_type const b  = static_cast<size_type>(right->count);
    size_type const pc = static_cast<size_type>(parent->count);
    size_type const total_values = a + b + 1;
    size_type const nonprom      = total_values - 2;
    size_type const base         = nonprom / 3;
    size_type const rem          = nonprom % 3;
    size_type const s0           = base + (rem > 0 ? 1 : 0);
    size_type const s1           = base + (rem > 1 ? 1 : 0);
    size_type const s2           = base;
    assert(s0 + s1 + s2 + 2 == total_values);
    assert(s0 <= fanout && s1 < fanout && s2 <= fanout);
    assert(pc < fanout);

    std::array<node_base *, 2 * fanout + 2> child_seq;
    size_type child_seq_count = 0;
    if (!left->is_leaf()) {
      auto *const left_internal  = static_cast<internal_node *>(left);
      auto *const right_internal = static_cast<internal_node *>(right);
      for (size_type j = 0; j <= a; ++j) child_seq[child_seq_count++] = left_internal->children[j];
      for (size_type j = 0; j <= b; ++j) child_seq[child_seq_count++] = right_internal->children[j];
      assert(child_seq_count == a + b + 2);
    }

    if constexpr (KeySlots) {
      for (size_type i = pc; i > left_index + 1; --i) {
        relocate_key_slots_(parent, i, parent, i - 1);
      }
    } else {
      for (size_type i = pc; i > left_index + 1; --i) {
        relocate_value_(parent, i, parent, i - 1);
      }
    }

    std::array<slot_position, 2 * fanout + 2> cur_slots;
    std::array<slot_position, 2 * fanout + 2> tgt_slots;
    for (size_type p = 0; p < total_values; ++p) {
      if (p < a) {
        cur_slots[p] = slot_position { left, p };
      } else if (p == a) {
        cur_slots[p] = slot_position { parent, left_index };
      } else {
        cur_slots[p] = slot_position { right, p - a - 1 };
      }
      if (p < s0) {
        tgt_slots[p] = slot_position { left, p };
      } else if (p == s0) {
        tgt_slots[p] = slot_position { parent, left_index };
      } else if (p <= s0 + s1) {
        tgt_slots[p] = slot_position { middle, p - s0 - 1 };
      } else if (p == s0 + s1 + 1) {
        tgt_slots[p] = slot_position { parent, left_index + 1 };
      } else {
        tgt_slots[p] = slot_position { right, p - s0 - s1 - 2 };
      }
    }
    permute_slot_positions_<KeySlots>(cur_slots.data(), tgt_slots.data(), total_values, slot_position { middle, fanout - 1 });

    if (!left->is_leaf()) {
      auto *const left_internal   = static_cast<internal_node *>(left);
      auto *const middle_internal = static_cast<internal_node *>(middle);
      auto *const right_internal  = static_cast<internal_node *>(right);
      size_type idx = 0;
      for (size_type j = 0; j <= s0; ++j) {
        node_base *const child = child_seq[idx++];
        left_internal->children[j] = child;
        child->parent              = left;
        child->position            = static_cast<node_count_type>(j);
      }
      for (size_type j = 0; j <= s1; ++j) {
        node_base *const child = child_seq[idx++];
        middle_internal->children[j] = child;
        child->parent                = middle;
        child->position              = static_cast<node_count_type>(j);
      }
      for (size_type j = 0; j <= s2; ++j) {
        node_base *const child = child_seq[idx++];
        right_internal->children[j] = child;
        child->parent               = right;
        child->position             = static_cast<node_count_type>(j);
      }
      assert(idx == a + b + 2);
      for (size_type j = s0 + 1; j <= fanout; ++j) left_internal->children[j] = nullptr;
      for (size_type j = s1 + 1; j <= fanout; ++j) middle_internal->children[j] = nullptr;
      for (size_type j = s2 + 1; j <= fanout; ++j) right_internal->children[j] = nullptr;
    }
    insert_child_(parent, left_index + 1, middle, pc + 1);

    left->count   = static_cast<node_count_type>(s0);
    middle->count = static_cast<node_count_type>(s1);
    right->count  = static_cast<node_count_type>(s2);
    parent->count = static_cast<node_count_type>(pc + 1);
    if (cursor != nullptr && !KeySlots) {
      adjust_cursor_after_btree_pair_(*cursor, left, right, middle, parent, left_index, a, s0, s1);
    }
  }

  /** @brief Adjusts the inserted-element cursor across a B+ leaf value pair. */
  constexpr void adjust_cursor_after_bplus_leaf_pair_(insert_cursor &cursor, node_base *left, node_base *right,
                                                      node_base *middle, size_type a, size_type s0,
                                                      size_type s1) const noexcept
  {
    size_type p;
    if (cursor.node == left) {
      p = cursor.position;
    } else if (cursor.node == right) {
      p = a + cursor.position;
    } else {
      return;
    }
    if (p < s0) {
      cursor.node     = left;
      cursor.position = p;
    } else if (p < s0 + s1) {
      cursor.node     = middle;
      cursor.position = p - s0;
    } else {
      cursor.node     = right;
      cursor.position = p - s0 - s1;
    }
  }

  /** @brief Redistributes two B+ leaves into three leaves with two new separators. */
  constexpr void pair_redistribute_bplus_leaves_(internal_node *parent, size_type left_index, leaf_node *middle,
                                                 stdex::optional<key_type> &sep_middle,
                                                 stdex::optional<key_type> &sep_right, insert_cursor *cursor)
  {
    assert(!node_policy::values_in_internal_nodes);
    auto *const left  = static_cast<leaf_node *>(parent->children[left_index]);
    auto *const right = static_cast<leaf_node *>(parent->children[left_index + 1]);
    size_type const a  = static_cast<size_type>(left->count);
    size_type const b  = static_cast<size_type>(right->count);
    size_type const pc = static_cast<size_type>(parent->count);
    size_type const total = a + b;
    size_type const base  = total / 3;
    size_type const rem   = total % 3;
    size_type const s0    = base + (rem > 0 ? 1 : 0);
    size_type const s1    = base + (rem > 1 ? 1 : 0);
    size_type const s2    = base;
    assert(s0 + s1 + s2 == total);
    assert(s0 <= a && s2 <= b);
    assert(s1 < fanout);
    assert(pc < fanout);

    for (size_type i = pc; i > left_index + 1; --i) {
      relocate_key_slots_(parent, i, parent, i - 1);
    }
    node_policy::destroy_key_raw(parent, left_index);

    std::array<slot_position, 2 * fanout + 2> cur_slots;
    std::array<slot_position, 2 * fanout + 2> tgt_slots;
    for (size_type p = 0; p < total; ++p) {
      cur_slots[p] = p < a ? slot_position { left, p } : slot_position { right, p - a };
      if (p < s0) {
        tgt_slots[p] = slot_position { left, p };
      } else if (p < s0 + s1) {
        tgt_slots[p] = slot_position { middle, p - s0 };
      } else {
        tgt_slots[p] = slot_position { right, p - s0 - s1 };
      }
    }
    permute_slot_positions_<false>(cur_slots.data(), tgt_slots.data(), total,
                                   slot_position { middle, fanout - 1 });

    assert(sep_middle.has_value() && sep_right.has_value());
    emplace_staged_key_(parent, left_index, *sep_middle);
    emplace_staged_key_(parent, left_index + 1, *sep_right);

    insert_child_(parent, left_index + 1, middle, pc + 1);
    left->count   = static_cast<node_count_type>(s0);
    middle->count = static_cast<node_count_type>(s1);
    right->count  = static_cast<node_count_type>(s2);
    parent->count = static_cast<node_count_type>(pc + 1);
    left->next_leaf   = middle;
    middle->prev_leaf = left;
    middle->next_leaf = right;
    right->prev_leaf  = middle;
    if (cursor != nullptr) {
      adjust_cursor_after_bplus_leaf_pair_(*cursor, left, right, middle, a, s0, s1);
    }
  }

  /** @brief Dispatches a pair redistribution for any B-tree or B+ node kind. */
  constexpr void pair_redistribute_node_(internal_node *parent, size_type left_index, node_base *middle,
                                         stdex::optional<key_type> &sep_middle,
                                         stdex::optional<key_type> &sep_right, insert_cursor *cursor)
  {
    node_base *const left = parent->children[left_index];
    if constexpr (node_policy::values_in_internal_nodes) {
      pair_redistribute_values_<false>(parent, left_index, middle, cursor);
    } else if (left->is_leaf()) {
      pair_redistribute_bplus_leaves_(parent, left_index, static_cast<leaf_node *>(middle),
                                      sep_middle, sep_right, cursor);
    } else {
      pair_redistribute_values_<true>(parent, left_index, middle, nullptr);
    }
  }

  // ---- B* planned insertion --------------------------------------------------

  enum class prep_op_kind : std::uint8_t
  {
    root_split,
    child_split,
    rotate,
    pair
  };

  ///< Pointers precede narrow fields so the plan record packs without padding.
  struct prep_op_record
  {
    node_base *parent;
    node_base *node;
    node_base *middle;
    node_base *right;
    internal_node *new_root;
    node_count_type index;
    node_count_type left_count;
    node_count_type right_count;
    node_count_type move_count;
    prep_stage_type stage1;
    prep_stage_type stage2;
    prep_op_kind kind;
    neighbor_side side;
  };

  /** @brief Mutable virtual view of one node used to plan B* moves.
   *
   * Keys are non-owning pointers into the unmodified tree (or the input key),
   * so planning every rotation/2->3 before structural commit needs neither
   * key copies nor tree mutation.
   */
  struct sim_node
  {
    node_base *real = nullptr;
    size_type count = 0;
    std::array<key_type const *, fanout> keys;
    std::array<node_base *, fanout + 1> children;
  };

  constexpr void sim_snapshot_(sim_node &model, node_base const *node) const noexcept
  {
    model.real  = const_cast<node_base *>(node);
    model.count = static_cast<size_type>(node->count);
    if (node->is_leaf()) {
      auto const *const leaf = static_cast<leaf_node const *>(node);
      for (size_type i = 0; i < model.count; ++i) {
        model.keys[i] = std::addressof(node_policy::key_at(leaf, i));
      }
    } else {
      auto const *const internal = static_cast<internal_node const *>(node);
      for (size_type i = 0; i < model.count; ++i) {
        model.keys[i] = std::addressof(node_policy::key_at(internal, i));
      }
      for (size_type i = 0; i <= model.count; ++i) {
        model.children[i] = const_cast<node_base *>(node_policy::child_at(internal, i));
      }
    }
  }

  constexpr void sim_copy_(sim_node &dst, sim_node const &src) const noexcept
  {
    if (&dst == &src) return;
    dst.real  = src.real;
    dst.count = src.count;
    for (size_type i = 0; i < src.count; ++i) dst.keys[i] = src.keys[i];
    if (!src.real->is_leaf()) {
      for (size_type i = 0; i <= src.count; ++i) dst.children[i] = src.children[i];
    }
  }

  /** @brief Routes through a planned internal node exactly like the live helpers. */
  [[nodiscard]] constexpr size_type sim_route_(sim_node const &node, key_type const &key) const noexcept
  {
    auto const key_at = [&](size_type i) constexpr -> key_type const & { return *node.keys[i]; };
    if constexpr (node_policy::values_in_internal_nodes && !is_multi) {
      return bound_index_<bound_search_kind::lower>(node.count, key, key_at);
    } else {
      // Multi insertion appends after equivalent internal values; B+ separators
      // are minimum of the right subtree, so routing uses upper_bound.
      return bound_index_<bound_search_kind::upper>(node.count, key, key_at);
    }
  }

  /** @brief Mirrors a 2->3 redistribution on the virtual node views. */
  constexpr void sim_apply_pair_(sim_node &parent, size_type left_index, sim_node &left, sim_node &right,
                                 sim_node &middle) const noexcept
  {
    size_type const a  = left.count;
    size_type const b  = right.count;
    size_type const pc = parent.count;
    bool const bplus_leaf = !node_policy::values_in_internal_nodes && left.real->is_leaf();

    std::array<key_type const *, 2 * fanout + 2> seq;
    size_type total;
    size_type s0;
    size_type s1;
    size_type s2;
    if (bplus_leaf) {
      total = a + b;
      size_type const base = total / 3;
      size_type const rem  = total % 3;
      s0                   = base + (rem > 0 ? 1 : 0);
      s1                   = base + (rem > 1 ? 1 : 0);
      s2                   = base;
      for (size_type i = 0; i < a; ++i) seq[i] = left.keys[i];
      for (size_type i = 0; i < b; ++i) seq[a + i] = right.keys[i];
      assert(s0 + s1 + s2 == total);
    } else {
      total                   = a + b + 1;
      size_type const nonprom = total - 2;
      size_type const base    = nonprom / 3;
      size_type const rem     = nonprom % 3;
      s0                      = base + (rem > 0 ? 1 : 0);
      s1                      = base + (rem > 1 ? 1 : 0);
      s2                      = base;
      for (size_type i = 0; i < a; ++i) seq[i] = left.keys[i];
      seq[a] = parent.keys[left_index];
      for (size_type i = 0; i < b; ++i) seq[a + 1 + i] = right.keys[i];
      assert(s0 + s1 + s2 + 2 == total);
    }

    if (!left.real->is_leaf()) {
      std::array<node_base *, 2 * fanout + 2> child_seq;
      size_type child_pos = 0;
      for (size_type i = 0; i <= a; ++i) child_seq[child_pos++] = left.children[i];
      for (size_type i = 0; i <= b; ++i) child_seq[child_pos++] = right.children[i];
      assert(child_pos == a + b + 2);

      size_type idx = 0;
      for (size_type i = 0; i <= s0; ++i) left.children[i] = child_seq[idx++];
      for (size_type i = 0; i <= s1; ++i) middle.children[i] = child_seq[idx++];
      for (size_type i = 0; i <= s2; ++i) right.children[i] = child_seq[idx++];
      assert(idx == child_pos);
    }

    for (size_type i = pc; i > left_index + 1; --i) parent.keys[i] = parent.keys[i - 1];
    if (bplus_leaf) {
      for (size_type i = 0; i < s0; ++i) left.keys[i] = seq[i];
      for (size_type i = 0; i < s1; ++i) middle.keys[i] = seq[s0 + i];
      for (size_type i = 0; i < s2; ++i) right.keys[i] = seq[s0 + s1 + i];
      parent.keys[left_index]     = seq[s0];
      parent.keys[left_index + 1] = seq[s0 + s1];
    } else {
      for (size_type i = 0; i < s0; ++i) left.keys[i] = seq[i];
      for (size_type i = 0; i < s1; ++i) middle.keys[i] = seq[s0 + 1 + i];
      for (size_type i = 0; i < s2; ++i) right.keys[i] = seq[s0 + s1 + 2 + i];
      parent.keys[left_index]     = seq[s0];
      parent.keys[left_index + 1] = seq[s0 + s1 + 1];
    }
    left.count   = s0;
    middle.count = s1;
    right.count  = s2;
    parent.count = pc + 1;

    for (size_type i = pc + 1; i > left_index + 1; --i) parent.children[i] = parent.children[i - 1];
    parent.children[left_index + 1] = middle.real;
  }

  /** @brief Mirrors a batched `to_move` rotation on virtual node views. */
  constexpr void sim_apply_rotation_n_(sim_node &parent, size_type child_index, neighbor_side side,
                                       size_type to_move, sim_node &target, sim_node &sibling) const noexcept
  {
    assert(to_move >= 1);
    size_type const target_count = target.count;
    assert(to_move <= target_count);
    bool const sibling_on_left = side == neighbor_side::left;

    if constexpr (!node_policy::values_in_internal_nodes) {
      if (target.real->is_leaf()) {
        if (sibling_on_left) {
          size_type const sibling_count = sibling.count;
          for (size_type j = 0; j < to_move; ++j) sibling.keys[sibling_count + j] = target.keys[j];
          sibling.count                = sibling_count + to_move;
          parent.keys[child_index - 1] = target.keys[to_move];
          for (size_type j = 0; j + to_move < target_count; ++j) target.keys[j] = target.keys[j + to_move];
          target.count = target_count - to_move;
        } else {
          size_type const sibling_count = sibling.count;
          for (size_type j = sibling_count; j > 0; --j) {
            sibling.keys[j - 1 + to_move] = sibling.keys[j - 1];
          }
          for (size_type j = 0; j < to_move; ++j) {
            sibling.keys[j] = target.keys[target_count - to_move + j];
          }
          sibling.count            = sibling_count + to_move;
          parent.keys[child_index] = target.keys[target_count - to_move];
          target.count             = target_count - to_move;
        }
        return;
      }
    }

    if (sibling_on_left) {
      size_type const sibling_count = sibling.count;
      size_type const parent_index  = child_index - 1;
      sibling.keys[sibling_count]   = parent.keys[parent_index];
      for (size_type j = 0; j + 1 < to_move; ++j) sibling.keys[sibling_count + 1 + j] = target.keys[j];
      parent.keys[parent_index] = target.keys[to_move - 1];
      for (size_type j = 0; j + to_move < target_count; ++j) target.keys[j] = target.keys[j + to_move];
      if (!target.real->is_leaf()) {
        for (size_type j = 0; j < to_move; ++j) sibling.children[sibling_count + 1 + j] = target.children[j];
        size_type const new_count = target_count - to_move;
        for (size_type j = 0; j <= new_count; ++j) target.children[j] = target.children[j + to_move];
      }
      sibling.count = sibling_count + to_move;
      target.count  = target_count - to_move;
    } else {
      size_type const sibling_count = sibling.count;
      for (size_type j = sibling_count; j > 0; --j) sibling.keys[j - 1 + to_move] = sibling.keys[j - 1];
      sibling.keys[to_move - 1] = parent.keys[child_index];
      for (size_type j = 0; j + 1 < to_move; ++j) {
        sibling.keys[j] = target.keys[target_count - to_move + 1 + j];
      }
      parent.keys[child_index] = target.keys[target_count - to_move];
      if (!target.real->is_leaf()) {
        for (size_type j = sibling_count + 1; j > 0; --j) {
          sibling.children[j - 1 + to_move] = sibling.children[j - 1];
        }
        for (size_type j = 0; j < to_move; ++j) {
          sibling.children[j] = target.children[target_count - to_move + 1 + j];
        }
      }
      sibling.count = sibling_count + to_move;
      target.count  = target_count - to_move;
    }
  }

  /** @brief Builds virtual left/right models for a pre-insertion split of `src`. */
  constexpr void sim_make_split_(sim_node const &src, size_type left_count, size_type right_count,
                                 node_base *right_real, sim_node &left, sim_node &right) const noexcept
  {
    left.real   = src.real;
    left.count  = left_count;
    right.real  = right_real;
    right.count = right_count;

    bool const bplus_leaf = !node_policy::values_in_internal_nodes && src.real->is_leaf();
    if (bplus_leaf) {
      assert(left_count + right_count == max_values_per_node);
      for (size_type i = 0; i < left_count; ++i) left.keys[i] = src.keys[i];
      for (size_type i = 0; i < right_count; ++i) right.keys[i] = src.keys[left_count + i];
      return;
    }
    assert(left_count + 1 + right_count == max_values_per_node);
    for (size_type i = 0; i < left_count; ++i) left.keys[i] = src.keys[i];
    for (size_type i = 0; i < right_count; ++i) right.keys[i] = src.keys[left_count + 1 + i];
    if (!src.real->is_leaf()) {
      for (size_type i = 0; i <= left_count; ++i) left.children[i] = src.children[i];
      for (size_type i = 0; i <= right_count; ++i) right.children[i] = src.children[left_count + 1 + i];
    }
  }

  /** @brief Chooses virtual split counts for a full node and the pending insert position. */
  constexpr void choose_pre_split_counts_(sim_node const &node, size_type insert_index,
                                          size_type &left_count, size_type &right_count) const noexcept
  {
    assert(node.count == max_values_per_node);
    size_type const max_values = max_values_per_node;
    size_type const min_values = min_values_per_node;
    if (node.real->is_leaf()) {
      if constexpr (node_policy::values_in_internal_nodes) {
        if (insert_index == 0) {
          left_count = min_values - 1;
        } else if (insert_index >= max_values) {
          left_count = max_values - min_values;
        } else {
          left_count = fanout / 2;
          if (left_count < min_values - 1) left_count = min_values - 1;
          if (left_count > max_values - min_values) left_count = max_values - min_values;
        }
        right_count = max_values - 1 - left_count;
      } else {
        size_type max_left = max_values - min_values + 1;
        if (max_left >= max_values) max_left = max_values - 1;
        if (insert_index == 0) {
          left_count = min_values - 1;
        } else if (insert_index >= max_values) {
          left_count = max_left;
        } else {
          left_count = fanout / 2;
          if (left_count < min_values - 1) left_count = min_values - 1;
          if (left_count > max_left) left_count = max_left;
        }
        right_count = max_values - left_count;
      }
      return;
    }

    size_type const low  = min_values;
    size_type const high = max_values - 1 - min_values;
    if (insert_index == 0) {
      left_count = low;
    } else if (insert_index >= max_values) {
      left_count = high;
    } else {
      left_count = fanout / 2;
      if (left_count < low) left_count = low;
      if (left_count > high) left_count = high;
    }
    right_count = max_values - 1 - left_count;
  }

  /** @brief Chooses a directional sibling rotation that leaves pending insertion in `target`. */
  template <class SiblingCountAt>
  constexpr void choose_pre_rotation_impl_(size_type parent_count, size_type child_index, size_type insert_index,
                                           SiblingCountAt &&sibling_count_at, neighbor_side &chosen_side,
                                           size_type &chosen_move) const noexcept
  {
    chosen_side         = neighbor_side::none;
    chosen_move         = 0;
    size_type best_free = 0;

    auto consider = [&](neighbor_side side) constexpr {
      if (side == neighbor_side::left) {
        if (child_index == 0) return;
      } else if (child_index >= parent_count) {
        return;
      }
      size_type const sibling_index = side == neighbor_side::left ? child_index - 1 : child_index + 1;
      size_type const sibling_count = sibling_count_at(sibling_index);
      if (sibling_count >= max_values_per_node) return;
      size_type const free   = max_values_per_node - sibling_count;
      bool const directional = side == neighbor_side::left ? insert_index >= max_values_per_node
                                                           : insert_index == 0;
      size_type to_move      = directional ? free : free / 2;
      if (to_move == 0) to_move = 1;
      if (to_move > free) to_move = free;
      if (side == neighbor_side::left) {
        if (insert_index == 0) return;
        if (to_move > insert_index) to_move = insert_index;
      } else {
        if (insert_index >= max_values_per_node) return;
        size_type const remaining = max_values_per_node - insert_index;
        if (to_move > remaining) to_move = remaining;
      }
      if (to_move == 0) return;
      if (chosen_side == neighbor_side::none || free > best_free) {
        chosen_side = side;
        chosen_move = to_move;
        best_free   = free;
      }
    };
    consider(neighbor_side::left);
    consider(neighbor_side::right);
  }

  constexpr void choose_pre_rotation_(sim_node const &parent, size_type child_index, size_type insert_index,
                                      neighbor_side &chosen_side, size_type &chosen_move) const noexcept
  {
    choose_pre_rotation_impl_(
        parent.count, child_index, insert_index,
        [&](size_type index) constexpr { return static_cast<size_type>(parent.children[index]->count); },
        chosen_side, chosen_move);
  }

  /** @brief Inserts a split pivot and new right child into a virtual parent. */
  constexpr void sim_insert_parent_split_(sim_node &parent, size_type child_index, key_type const *pivot,
                                          node_base *right_real) const noexcept
  {
    size_type const count = parent.count;
    for (size_type i = count; i > child_index; --i) parent.keys[i] = parent.keys[i - 1];
    parent.keys[child_index] = pivot;
    for (size_type i = count + 1; i > child_index + 1; --i) parent.children[i] = parent.children[i - 1];
    parent.children[child_index + 1] = right_real;
    parent.count                     = count + 1;
  }

  /** @brief Plans and commits a pre-insertion split/rotation insertion under the median_split policy. */
  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_median_planned_(location const &loc, Args &&...args)
  {
    staged_value_slot staged_value { *this, std::forward<Args>(args)... };
    key_type const &insert_key = traits_type::key_of(staged_value.get());

    auto finish_leaf_insert = [&](node_base *leaf, size_type index, stdex::optional<key_type> *boundary) constexpr -> insert_result_type {
      size_type const count = static_cast<size_type>(leaf->count);
      assert(count < max_values_per_node);
      assert(index <= count);
      (void) boundary;
      value_hole_guard guard { *this, leaf, count, count };
      open_value_hole_(leaf, index, count, guard);
      if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
        (void) node_policy::emplace_slot_raw(node_policy::value_slots(leaf), index, std::move(staged_value.get()));
      } else {
        (void) node_policy::emplace_slot_raw(node_policy::value_slots(leaf), index, std::as_const(staged_value.get()));
      }
      staged_value.release();
      guard.dismiss();
      leaf->count = static_cast<node_count_type>(count + 1);
      if constexpr (!node_policy::values_in_internal_nodes) {
        if (boundary != nullptr) refresh_bplus_boundary_staged_(leaf, **boundary);
      }
      ++size_;
      return inserted_result_(insert_cursor { leaf, index });
    };

    node_base *const leaf   = loc.node;
    size_type leaf_index    = static_cast<size_type>(loc.position);
    assert(leaf != nullptr && leaf->is_leaf());
    assert(static_cast<size_type>(leaf->count) == max_values_per_node);

    // The overwhelmingly common overflow case is a full leaf whose parent
    // still has room. Handle rotation/split directly and keep the virtual
    // planner for full ancestors and root splits.
    if (internal_node *const parent = leaf->parent == nullptr ? nullptr : static_cast<internal_node *>(leaf->parent);
        parent != nullptr && static_cast<size_type>(parent->count) < max_values_per_node) {
      size_type const child_index = static_cast<size_type>(leaf->position);
      neighbor_side side          = neighbor_side::none;
      size_type move_count        = 0;
      choose_pre_rotation_impl_(
          static_cast<size_type>(parent->count), child_index, leaf_index,
          [&](size_type index) constexpr { return static_cast<size_type>(node_policy::child_at(parent, index)->count); },
          side, move_count);
      if (side != neighbor_side::none) {
        size_type const final_leaf_index = side == neighbor_side::left ? leaf_index - move_count : leaf_index;
        stdex::optional<key_type> separator;
        stdex::optional<key_type> boundary;
        if constexpr (!node_policy::values_in_internal_nodes) {
          // In a B+ tree the separator naming this leaf's minimum must move
          // with the first key when a rotation or slot-0 insertion changes it.
          // Stage both copies before rotating so a throwing copy leaves the
          // tree untouched.
          if (final_leaf_index == 0) boundary.emplace(insert_key);
          auto const *const leaf_view = static_cast<leaf_node const *>(leaf);
          size_type const count       = static_cast<size_type>(leaf->count);
          key_type const &separator_source { side == neighbor_side::left ? node_policy::key_at(leaf_view, move_count)
                                                                         : node_policy::key_at(leaf_view, count - move_count) };
          separator.emplace(separator_source);
        }
        rotate_node_(parent, child_index, side, move_count, separator, nullptr);
        leaf_index = final_leaf_index;
        return finish_leaf_insert(leaf, leaf_index, boundary.has_value() ? &boundary : nullptr);
      }

      sim_node count_model;
      count_model.real  = leaf;
      count_model.count = max_values_per_node;

      size_type left_count  = 0;
      size_type right_count = 0;
      choose_pre_split_counts_(count_model, leaf_index, left_count, right_count);

      stdex::optional<key_type> separator;
      stdex::optional<key_type> boundary;
      if constexpr (!node_policy::values_in_internal_nodes) {
        if (leaf_index == 0) boundary.emplace(insert_key);
        auto const *const leaf_view = static_cast<leaf_node const *>(leaf);
        separator.emplace(node_policy::key_at(leaf_view, left_count));
      }
      insert_arena arena { *this };
      node_base *const right = arena.allocate_like(leaf);
      split_node_(leaf, right, left_count, right_count);
      promote_split_into_parent_(parent, child_index, leaf, right, left_count, separator);
      arena.dismiss();
      if constexpr (node_policy::values_in_internal_nodes) {
        if (leaf_index <= left_count) return finish_leaf_insert(leaf, leaf_index, nullptr);
        return finish_leaf_insert(right, leaf_index - left_count - 1, nullptr);
      } else {
        if (leaf_index <= left_count) {
          return finish_leaf_insert(leaf, leaf_index, boundary.has_value() ? &boundary : nullptr);
        }
        return finish_leaf_insert(right, leaf_index - left_count, nullptr);
      }
    }

    insert_arena arena { *this };
    std::array<prep_op_record, insertion_op_capacity> ops;
    size_type op_count = 0;
    std::array<key_type const *, staged_key_capacity> stage_ptrs;
    size_type stage_count = 0;
    std::array<node_base *, insertion_height_capacity> path;
    size_type path_size = 0;
    for (node_base *probe = loc.node; probe != nullptr; probe = probe->parent) {
      assert(path_size < insertion_height_capacity);
      path[path_size++] = probe;
    }

    auto add_op = [&]() constexpr -> prep_op_record & {
      assert(op_count < insertion_op_capacity);
      ops[op_count] = prep_op_record {};
      return ops[op_count++];
    };

    auto add_stage = [&](key_type const *staged_key) constexpr -> prep_stage_type {
      assert(stage_count < staged_key_capacity);
      stage_ptrs[stage_count] = staged_key;
      return static_cast<prep_stage_type>(stage_count++);
    };

    node_base *target_leaf = loc.node;
    sim_node current;

    size_type child_path_pos = 0;
    size_type target_index   = 0;
    bool descended           = false;

    // Rebuild only the full suffix of the descent path. Above the shallowest
    // full node the routing positions are unchanged, so copying those levels
    // into virtual models would only add work without affecting the plan.
    size_type full_path_index = 0;
    node_base *full_top       = loc.node;
    assert(static_cast<size_type>(full_top->count) == max_values_per_node);
    while (full_top->parent != nullptr && static_cast<size_type>(full_top->parent->count) == max_values_per_node) {
      full_top = full_top->parent;
      ++full_path_index;
    }
    bool const full_root = full_top == root_;
    if (full_root) {
      sim_snapshot_(current, root_);
    } else {
      node_base *const start_parent = full_top->parent;
      assert(start_parent != nullptr && static_cast<size_type>(start_parent->count) < max_values_per_node);
      sim_snapshot_(current, start_parent);
      child_path_pos = full_path_index;
      target_index   = full_top->position;
    }

    if (full_root) {
      bool const root_leaf  = current.real->is_leaf();
      size_type const inner = root_leaf ? leaf_index : static_cast<size_type>(path[path_size - 2]->position);
      size_type left_count  = 0;
      size_type right_count = 0;
      choose_pre_split_counts_(current, inner, left_count, right_count);
      node_base *const right_real   = arena.allocate_like(current.real);
      internal_node *const new_root = arena.allocate_internal();
      sim_node left;
      sim_node right;
      sim_make_split_(current, left_count, right_count, right_real, left, right);
      prep_stage_type stage = no_prep_stage;
      if constexpr (!node_policy::values_in_internal_nodes) {
        if (root_leaf) stage = add_stage(current.keys[left_count]);
      }
      prep_op_record &op = add_op();
      op.parent          = current.real;
      op.right           = right_real;
      op.new_root        = new_root;
      op.index           = static_cast<node_count_type>(left_count);
      op.left_count      = static_cast<node_count_type>(left_count);
      op.right_count     = static_cast<node_count_type>(right_count);
      op.stage1          = stage;
      op.kind            = prep_op_kind::root_split;

      if (root_leaf) {
        if constexpr (node_policy::values_in_internal_nodes) {
          if (leaf_index <= left_count) {
            target_leaf = left.real;
          } else {
            target_leaf = right.real;
            leaf_index -= left_count + 1;
          }
        } else {
          if (leaf_index <= left_count) {
            target_leaf = left.real;
          } else {
            target_leaf = right.real;
            leaf_index -= left_count;
          }
        }
        descended = true;
      } else {
        if (inner <= left_count) {
          sim_copy_(current, left);
          target_index = inner;
        } else {
          sim_copy_(current, right);
          target_index = inner - left_count - 1;
        }
        child_path_pos = path_size - 2;
      }
    } else {
      assert(!current.real->is_leaf());
      assert(child_path_pos < path_size);
      assert(current.children[target_index] == path[child_path_pos]);
    }

    while (!descended && !current.real->is_leaf()) {
      assert(child_path_pos < path_size);
      assert(target_index <= current.count);
      assert(current.children[target_index] == path[child_path_pos]);
      node_base *const child_real = current.children[target_index];
      size_type const child_count = static_cast<size_type>(child_real->count);

      size_type inner = 0;
      if (child_real->is_leaf()) {
        inner = leaf_index;
      } else {
        assert(child_path_pos > 0);
        node_base *const lower           = path[child_path_pos - 1];
        auto const *const child_internal = static_cast<internal_node const *>(child_real);
        size_type found                  = static_cast<size_type>(-1);
        for (size_type i = 0; i <= static_cast<size_type>(child_internal->count); ++i) {
          if (node_policy::child_at(child_internal, i) == lower) {
            found = i;
            break;
          }
        }
        assert(found != static_cast<size_type>(-1));
        inner = found;
      }

      if (child_count < max_values_per_node) {
        if (child_real->is_leaf()) {
          target_leaf = child_real;
          descended   = true;
          break;
        }
        sim_snapshot_(current, child_real);
        --child_path_pos;
        target_index = inner;
        continue;
      }

      assert(child_count == max_values_per_node);
      sim_node child;
      sim_snapshot_(child, child_real);
      neighbor_side side = neighbor_side::none;
      size_type to_move  = 0;
      choose_pre_rotation_(current, target_index, inner, side, to_move);
      if (side != neighbor_side::none) {
        size_type const sibling_index = side == neighbor_side::left ? target_index - 1 : target_index + 1;
        sim_node sibling;
        sim_snapshot_(sibling, current.children[sibling_index]);
        prep_stage_type stage = no_prep_stage;
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (child_real->is_leaf()) {
            key_type const *const moved_separator =
                side == neighbor_side::left ? child.keys[to_move] : child.keys[child.count - to_move];
            stage = add_stage(moved_separator);
          }
        }
        sim_apply_rotation_n_(current, target_index, side, to_move, child, sibling);
        prep_op_record &op = add_op();
        op.parent          = current.real;
        op.index           = static_cast<node_count_type>(target_index);
        op.move_count      = static_cast<node_count_type>(to_move);
        op.stage1          = stage;
        op.kind            = prep_op_kind::rotate;
        op.side            = side;
        if (side == neighbor_side::left) inner -= to_move;
        if (child_real->is_leaf()) {
          leaf_index  = inner;
          target_leaf = child_real;
          descended   = true;
          break;
        }
        current = child;
        --child_path_pos;
        target_index = inner;
        continue;
      }

      size_type left_count  = 0;
      size_type right_count = 0;
      choose_pre_split_counts_(child, inner, left_count, right_count);
      node_base *const right_real = arena.allocate_like(child_real);
      sim_node left;
      sim_node right;
      sim_make_split_(child, left_count, right_count, right_real, left, right);
      prep_stage_type stage = no_prep_stage;
      if constexpr (!node_policy::values_in_internal_nodes) {
        if (child_real->is_leaf()) stage = add_stage(child.keys[left_count]);
      }
      prep_op_record &op = add_op();
      op.parent          = current.real;
      op.node            = child_real;
      op.right           = right_real;
      op.index           = static_cast<node_count_type>(target_index);
      op.left_count      = static_cast<node_count_type>(left_count);
      op.right_count     = static_cast<node_count_type>(right_count);
      op.stage1          = stage;
      op.kind            = prep_op_kind::child_split;
      sim_insert_parent_split_(current, target_index, child.keys[left_count], right_real);

      if (child_real->is_leaf()) {
        if constexpr (node_policy::values_in_internal_nodes) {
          if (inner <= left_count) {
            target_leaf = left.real;
          } else {
            target_leaf = right.real;
            leaf_index -= left_count + 1;
          }
        } else {
          if (inner <= left_count) {
            target_leaf = left.real;
          } else {
            target_leaf = right.real;
            leaf_index -= left_count;
          }
        }
        descended = true;
        break;
      }
      if (inner <= left_count) {
        sim_copy_(current, left);
        target_index = inner;
      } else {
        sim_copy_(current, right);
        target_index = inner - left_count - 1;
      }
      --child_path_pos;
    }

    assert(descended);
    assert(target_leaf != nullptr);

    prep_stage_type boundary_stage = no_prep_stage;
    if constexpr (!node_policy::values_in_internal_nodes) {
      // A rotation can free room by moving the target's prefix away, leaving
      // the pending insert at slot 0 with a key below the old separator.
      if (leaf_index == 0) boundary_stage = add_stage(std::addressof(insert_key));
    }

    std::array<stdex::optional<key_type>, staged_array_capacity> staged;
    if constexpr (!node_policy::values_in_internal_nodes) {
      for (size_type i = 0; i < stage_count; ++i) staged[i].emplace(*stage_ptrs[i]);
    }

    stdex::optional<key_type> dummy;
    for (size_type i = 0; i < op_count; ++i) {
      prep_op_record const &op = ops[i];
      switch (op.kind) {
      case prep_op_kind::root_split : {
        split_node_(op.parent, op.right, op.left_count, op.right_count);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (op.parent->is_leaf()) {
            assert(op.stage1 != no_prep_stage);
            link_split_root_(op.parent, op.right, op.left_count, op.new_root, staged[op.stage1]);
            break;
          }
        }
        link_split_root_(op.parent, op.right, op.left_count, op.new_root, dummy);
        break;
      }
      case prep_op_kind::child_split : {
        auto *const parent     = static_cast<internal_node *>(op.parent);
        node_base *const child = op.node;
        split_node_(child, op.right, op.left_count, op.right_count);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (child->is_leaf()) {
            assert(op.stage1 != no_prep_stage);
            promote_split_into_parent_(parent, op.index, child, op.right, op.left_count, staged[op.stage1]);
            break;
          }
        }
        promote_split_into_parent_(parent, op.index, child, op.right, op.left_count, dummy);
        break;
      }
      case prep_op_kind::rotate : {
        auto *const parent = static_cast<internal_node *>(op.parent);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (parent->children[op.index]->is_leaf()) {
            assert(op.stage1 != no_prep_stage);
            rotate_node_(parent, op.index, op.side, op.move_count, staged[op.stage1], nullptr);
            break;
          }
        }
        rotate_node_(parent, op.index, op.side, op.move_count, dummy, nullptr);
        break;
      }
      case prep_op_kind::pair : {
        assert(false && "median insertion plan cannot contain a pair operation");
        break;
      }
      }
    }
    arena.dismiss();

    size_type const count = static_cast<size_type>(target_leaf->count);
    assert(count < max_values_per_node);
    assert(leaf_index <= count);
    value_hole_guard guard { *this, target_leaf, count, count };
    open_value_hole_(target_leaf, leaf_index, count, guard);
    if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
      (void) node_policy::emplace_slot_raw(node_policy::value_slots(target_leaf), leaf_index, std::move(staged_value.get()));
    } else {
      (void) node_policy::emplace_slot_raw(node_policy::value_slots(target_leaf), leaf_index, std::as_const(staged_value.get()));
    }
    staged_value.release();
    guard.dismiss();
    target_leaf->count = static_cast<node_count_type>(count + 1);
    if constexpr (!node_policy::values_in_internal_nodes) {
      if (boundary_stage != no_prep_stage) {
        refresh_bplus_boundary_staged_(target_leaf, *staged[boundary_stage]);
      }
    }
    ++size_;
    return inserted_result_(insert_cursor { target_leaf, leaf_index });
  }

  /** @brief Plans every B* structural move without mutating the tree.
   *
   * Returns the leaf node that receives the new element, allocates all spare
   * nodes in `arena`, and records staged-key pointers in `stage_ptrs`.
   */
  [[nodiscard]] constexpr node_base *plan_bstar_insert_(key_type const &key, prep_op_record *ops,
                                                        size_type &op_count, key_type const **stage_ptrs,
                                                        size_type &stage_count, insert_arena &arena,
                                                        node_base *const *path, size_type path_size)
  {
    auto add_op = [&]() constexpr -> prep_op_record & {
      assert(op_count < insertion_op_capacity);
      if (op_count >= insertion_op_capacity) [[unlikely]] {
        throw std::logic_error("btree: insertion plan capacity exceeded");
      }
      ops[op_count] = prep_op_record {};
      return ops[op_count++];
    };

    auto add_stage = [&](key_type const *staged_key) constexpr -> prep_stage_type {
      assert(stage_count < staged_key_capacity);
      if (stage_count >= staged_key_capacity) [[unlikely]] {
        throw std::logic_error("btree: staged separator capacity exceeded");
      }
      stage_ptrs[stage_count] = staged_key;
      return static_cast<prep_stage_type>(stage_count++);
    };

    sim_node current;
    size_type prefetched_child_index = 0;
    bool has_prefetched_child_index  = false;
    if (static_cast<size_type>(root_->count) == max_values_per_node) {
      node_base *const old_root  = root_;
      sim_node old_model;
      sim_snapshot_(old_model, old_root);
      size_type const root_inner = sim_route_(old_model, key);
      size_type lc = 0;
      size_type rc = 0;
      choose_pre_split_counts_(old_model, root_inner, lc, rc);
      node_base *const right        = arena.allocate_like(old_root);
      internal_node *const new_root = arena.allocate_internal();
      sim_node left;
      sim_node right_model;
      sim_make_split_(old_model, lc, rc, right, left, right_model);

      key_type const *const pivot = old_model.keys[lc];
      prep_stage_type root_stage  = no_prep_stage;
      if constexpr (!node_policy::values_in_internal_nodes) {
        if (old_root->is_leaf()) root_stage = add_stage(pivot);
      }

      prep_op_record &op = add_op();
      op.parent          = old_root;
      op.right           = right;
      op.new_root        = new_root;
      op.index           = static_cast<node_count_type>(lc);
      op.left_count      = static_cast<node_count_type>(lc);
      op.right_count     = static_cast<node_count_type>(rc);
      op.stage1          = root_stage;
      op.kind            = prep_op_kind::root_split;

      // A freshly split root is never full and both halves have room, so the
      // descent immediately enters one half without an operation at this level.
      bool go_right;
      if constexpr (!node_policy::values_in_internal_nodes || is_multi) {
        go_right = !key_less_(key, *pivot);
      } else {
        go_right = key_less_(*pivot, key);
      }
      sim_copy_(current, go_right ? right_model : left);
    } else {
      // Until the first structural move, the original descent's child
      // positions still route exactly the same keys; only snapshot the node
      // where a rotation or pair is actually needed.
      assert(path_size > 1 && path[path_size - 1] == root_);
      for (size_type level = path_size - 1; level > 0; --level) {
        node_base *const real = path[level];
        node_base *const child = path[level - 1];
        size_type const idx    = static_cast<size_type>(child->position);
        assert(node_policy::child_at(static_cast<internal_node *>(real), idx) == child);
        if (static_cast<size_type>(child->count) == max_values_per_node) {
          sim_snapshot_(current, real);
          prefetched_child_index     = idx;
          has_prefetched_child_index = true;
          break;
        }
        if (child->is_leaf()) return child;
      }
      assert(has_prefetched_child_index);
    }

    while (!current.real->is_leaf()) {
      size_type child_index;
      if (has_prefetched_child_index) {
        child_index                = prefetched_child_index;
        has_prefetched_child_index = false;
      } else {
        child_index = sim_route_(current, key);
      }
      node_base *const child_real = current.children[child_index];
      size_type const child_count = static_cast<size_type>(child_real->count);
      if (child_count < max_values_per_node) {
        if (child_real->is_leaf()) return child_real;
        sim_snapshot_(current, child_real);
        continue;
      }

      sim_node target;
      sim_snapshot_(target, child_real);
      size_type const insert_index = sim_route_(target, key);
      neighbor_side side           = neighbor_side::none;
      size_type to_move            = 0;
      choose_pre_rotation_impl_(
          current.count, child_index, insert_index,
          [&](size_type index) constexpr { return static_cast<size_type>(current.children[index]->count); },
          side, to_move);
      if (side != neighbor_side::none) {
        assert(to_move >= 1 && to_move < target.count);
        sim_node sibling;
        size_type const sibling_index = side == neighbor_side::left ? child_index - 1 : child_index + 1;
        sim_snapshot_(sibling, current.children[sibling_index]);

        prep_stage_type stage1 = no_prep_stage;
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (target.real->is_leaf()) {
            key_type const *const moved_separator { side == neighbor_side::left ? target.keys[to_move] : target.keys[target.count - to_move] };
            stage1 = add_stage(moved_separator);
          }
        }
        prep_op_record &op = add_op();
        op.parent          = current.real;
        op.index           = static_cast<node_count_type>(child_index);
        op.move_count      = static_cast<node_count_type>(to_move);
        op.stage1          = stage1;
        op.kind            = prep_op_kind::rotate;
        op.side            = side;
        sim_apply_rotation_n_(current, child_index, side, to_move, target, sibling);

        size_type rerouted;
        if (side == neighbor_side::left) {
          rerouted = key_less_(key, *current.keys[child_index - 1]) ? child_index - 1 : child_index;
        } else {
          rerouted = key_less_(key, *current.keys[child_index]) ? child_index : child_index + 1;
        }
        sim_node next;
        if (rerouted == child_index) {
          sim_copy_(next, target);
        } else if (rerouted == sibling_index) {
          sim_copy_(next, sibling);
        } else {
          sim_snapshot_(next, current.children[rerouted]);
        }

        if (next.count == max_values_per_node) {
          size_type const pair_index = rerouted < child_index ? rerouted : child_index;
          sim_node pair_left;
          sim_node pair_right;
          if (pair_index == sibling_index) {
            sim_copy_(pair_left, sibling);
            sim_copy_(pair_right, target);
          } else {
            sim_copy_(pair_left, target);
            sim_copy_(pair_right, sibling);
          }
          node_base *const middle_real = arena.allocate_like(pair_left.real);
          sim_node middle;
          middle.real  = middle_real;
          middle.count = 0;
          prep_stage_type sep1 = no_prep_stage;
          prep_stage_type sep2 = no_prep_stage;
          if constexpr (!node_policy::values_in_internal_nodes) {
            if (pair_left.real->is_leaf()) {
              size_type const a     = pair_left.count;
              size_type const b     = pair_right.count;
              size_type const total = a + b;
              size_type const base  = total / 3;
              size_type const rem   = total % 3;
              size_type const s0    = base + (rem > 0 ? 1 : 0);
              size_type const s1    = base + (rem > 1 ? 1 : 0);
              auto combined_at      = [&](size_type index) constexpr -> key_type const * {
                return index < a ? pair_left.keys[index] : pair_right.keys[index - a];
              };
              sep1 = add_stage(combined_at(s0));
              sep2 = add_stage(combined_at(s0 + s1));
            }
          }
          prep_op_record &pair_op = add_op();
          pair_op.parent          = current.real;
          pair_op.middle          = middle_real;
          pair_op.index           = static_cast<node_count_type>(pair_index);
          pair_op.stage1          = sep1;
          pair_op.stage2          = sep2;
          pair_op.kind            = prep_op_kind::pair;

          sim_apply_pair_(current, pair_index, pair_left, pair_right, middle);
          size_type final_index;
          if (key_less_(key, *current.keys[pair_index])) {
            final_index = pair_index;
          } else if (key_less_(key, *current.keys[pair_index + 1])) {
            final_index = pair_index + 1;
          } else {
            final_index = pair_index + 2;
          }
          sim_node final_model;
          if (final_index == pair_index) {
            sim_copy_(final_model, pair_left);
          } else if (final_index == pair_index + 1) {
            sim_copy_(final_model, middle);
          } else if (final_index == pair_index + 2) {
            sim_copy_(final_model, pair_right);
          } else {
            sim_snapshot_(final_model, current.children[final_index]);
          }
          if (final_model.real->is_leaf()) return final_model.real;
          sim_copy_(current, final_model);
          continue;
        }

        if (next.real->is_leaf()) return next.real;
        sim_copy_(current, next);
        continue;
      }

      size_type const pair_index = child_index > 0 ? child_index - 1 : child_index;
      sim_node pair_left;
      sim_node pair_right;
      sim_snapshot_(pair_left, current.children[pair_index]);
      sim_snapshot_(pair_right, current.children[pair_index + 1]);
      node_base *const middle_real = arena.allocate_like(pair_left.real);
      sim_node middle;
      middle.real  = middle_real;
      middle.count = 0;
      prep_stage_type sep1 = no_prep_stage;
      prep_stage_type sep2 = no_prep_stage;
      if constexpr (!node_policy::values_in_internal_nodes) {
        if (pair_left.real->is_leaf()) {
          size_type const a     = pair_left.count;
          size_type const b     = pair_right.count;
          size_type const total = a + b;
          size_type const base  = total / 3;
          size_type const rem   = total % 3;
          size_type const s0    = base + (rem > 0 ? 1 : 0);
          size_type const s1    = base + (rem > 1 ? 1 : 0);
          auto combined_at      = [&](size_type index) constexpr -> key_type const * {
            return index < a ? pair_left.keys[index] : pair_right.keys[index - a];
          };
          sep1 = add_stage(combined_at(s0));
          sep2 = add_stage(combined_at(s0 + s1));
        }
      }
      prep_op_record &pair_op = add_op();
      pair_op.parent          = current.real;
      pair_op.middle          = middle_real;
      pair_op.index           = static_cast<node_count_type>(pair_index);
      pair_op.stage1          = sep1;
      pair_op.stage2          = sep2;
      pair_op.kind            = prep_op_kind::pair;

      sim_apply_pair_(current, pair_index, pair_left, pair_right, middle);
      size_type final_index;
      if (key_less_(key, *current.keys[pair_index])) {
        final_index = pair_index;
      } else if (key_less_(key, *current.keys[pair_index + 1])) {
        final_index = pair_index + 1;
      } else {
        final_index = pair_index + 2;
      }
      sim_node final_model;
      if (final_index == pair_index) {
        sim_copy_(final_model, pair_left);
      } else if (final_index == pair_index + 1) {
        sim_copy_(final_model, middle);
      } else if (final_index == pair_index + 2) {
        sim_copy_(final_model, pair_right);
      } else {
        sim_snapshot_(final_model, current.children[final_index]);
      }
      if (final_model.real->is_leaf()) return final_model.real;
      sim_copy_(current, final_model);
    }

    return current.real;
  }

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_bstar_planned_(location const &loc, Args &&...args)
  {
    // Materialize the value before planning so a throwing construct leaves the
    // tree untouched; take the routing key from the staged copy because moving
    // the caller's value may have already invalidated the original key view.
    staged_value_slot staged_value { *this, std::forward<Args>(args)... };
    key_type const &routing_key = traits_type::key_of(staged_value.get());
    stdex::optional<key_type> boundary_key;
    if constexpr (!node_policy::values_in_internal_nodes) {
      boundary_key.emplace(routing_key);
    }

    insert_arena arena { *this };
    std::array<prep_op_record, insertion_op_capacity> ops;
    size_type op_count = 0;
    std::array<key_type const *, staged_key_capacity> stage_ptrs;
    size_type stage_count = 0;
    std::array<node_base *, insertion_height_capacity> path;
    size_type path_size = 0;
    for (node_base *probe = loc.node; probe != nullptr; probe = probe->parent) {
      assert(path_size < insertion_height_capacity);
      path[path_size++] = probe;
    }

    node_base *const leaf = plan_bstar_insert_(routing_key, ops.data(), op_count, stage_ptrs.data(),
                                               stage_count, arena, path.data(), path_size);

    std::array<stdex::optional<key_type>, staged_array_capacity> staged;
    if constexpr (!node_policy::values_in_internal_nodes) {
      for (size_type i = 0; i < stage_count; ++i) staged[i].emplace(*stage_ptrs[i]);
    }

    stdex::optional<key_type> dummy;
    for (size_type i = 0; i < op_count; ++i) {
      prep_op_record const &op = ops[i];
      switch (op.kind) {
      case prep_op_kind::root_split: {
        split_node_(op.parent, op.right, op.index, op.right_count);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (op.parent->is_leaf()) {
            assert(op.stage1 != no_prep_stage);
            link_split_root_(op.parent, op.right, op.index, op.new_root, staged[op.stage1]);
            break;
          }
        }
        link_split_root_(op.parent, op.right, op.index, op.new_root, dummy);
        break;
      }
      case prep_op_kind::child_split: {
        auto *const parent = static_cast<internal_node *>(op.parent);
        node_base *const child = op.node;
        split_node_(child, op.right, op.left_count, op.right_count);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (child->is_leaf()) {
            assert(op.stage1 != no_prep_stage);
            promote_split_into_parent_(parent, op.index, child, op.right, op.left_count, staged[op.stage1]);
            break;
          }
        }
        promote_split_into_parent_(parent, op.index, child, op.right, op.left_count, dummy);
        break;
      }
      case prep_op_kind::rotate: {
        auto *const parent = static_cast<internal_node *>(op.parent);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (parent->children[op.index]->is_leaf()) {
            assert(op.stage1 != no_prep_stage);
            rotate_node_(parent, op.index, op.side, op.move_count, staged[op.stage1], nullptr);
            break;
          }
        }
        rotate_node_(parent, op.index, op.side, op.move_count, dummy, nullptr);
        break;
      }
      case prep_op_kind::pair: {
        auto *const parent = static_cast<internal_node *>(op.parent);
        if constexpr (!node_policy::values_in_internal_nodes) {
          if (parent->children[op.index]->is_leaf()) {
            assert(op.stage1 != no_prep_stage && op.stage2 != no_prep_stage);
            pair_redistribute_node_(parent, op.index, op.middle, staged[op.stage1], staged[op.stage2], nullptr);
            break;
          }
        }
        pair_redistribute_node_(parent, op.index, op.middle, dummy, dummy, nullptr);
        break;
      }
      }
    }
    arena.dismiss();

    size_type const count = static_cast<size_type>(leaf->count);
    assert(count < max_values_per_node);
    size_type const pos = is_multi ? node_upper_bound_<true>(leaf, routing_key)
                                   : node_lower_bound_<true>(leaf, routing_key);
    value_hole_guard guard { *this, leaf, count, count };
    open_value_hole_(leaf, pos, count, guard);
    if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
      (void) node_policy::emplace_slot_raw(node_policy::value_slots(leaf), pos, std::move(staged_value.get()));
    } else {
      (void) node_policy::emplace_slot_raw(node_policy::value_slots(leaf), pos, std::as_const(staged_value.get()));
    }
    staged_value.release();
    guard.dismiss();
    leaf->count = static_cast<node_count_type>(count + 1);
    if constexpr (!node_policy::values_in_internal_nodes) {
      if (pos == 0) refresh_bplus_boundary_staged_(leaf, *boundary_key);
    }
    ++size_;
    return inserted_result_(insert_cursor { leaf, pos });
  }

  // ---- Shared entry dispatch ------------------------------------------------

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_at_location_(location const &loc, Args &&...args)
  {
    if (static_cast<size_type>(loc.node->count) < max_values_per_node) [[likely]] {
      return insert_leaf_fast_(loc, std::forward<Args>(args)...);
    }
    // Insertion always uses the planned pass; rebalance_direction is erase-only.
    if constexpr (insert_overflow_action == btree_insert_overflow_action::median_split) {
      return insert_median_planned_(loc, std::forward<Args>(args)...);
    } else {
      return insert_bstar_planned_(loc, std::forward<Args>(args)...);
    }
  }

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_with_key_(key_type const &key, Args &&...args)
  {
    if (root_ == nullptr) [[unlikely]] return insert_empty_(std::forward<Args>(args)...);

    location const loc = descend_insert_(key);
    if (loc.found) return existing_result_(loc);
    return insert_at_location_(loc, std::forward<Args>(args)...);
  }

  template <class... Args>
  [[nodiscard]] constexpr iterator insert_with_key_hint_(const_iterator hint, key_type const &key, Args &&...args)
  {
    if (root_ == nullptr) [[unlikely]] {
      auto result = insert_empty_(std::forward<Args>(args)...);
      if constexpr (is_multi) {
        return result;
      } else {
        return result.first;
      }
    }

    location loc { nullptr, 0, false };
    if constexpr (is_multi) {
      // A multi insert may use the hint when the new key belongs immediately
      // before or after it. Equivalent keys still need a full descent so the
      // new element lands after every existing equivalent.
      bool hinted = false;
      if (hint.node_ == nullptr || hint.position_ < 0) {
        assert(rightmost_ != nullptr && rightmost_->is_leaf() && rightmost_->count > 0);
        size_type const last_pos = static_cast<size_type>(rightmost_->count) - 1;
        if (!key_less_(key, node_key_at_<true>(rightmost_, last_pos))) {
          loc    = location { rightmost_, static_cast<node_count_type>(rightmost_->count), false };
          hinted = true;
        }
      } else if (hint.node_->is_leaf() && static_cast<size_type>(hint.position_) < static_cast<size_type>(hint.node_->count)) {
        size_type const pos      = static_cast<size_type>(hint.position_);
        key_type const &hint_key = node_key_at_<true>(hint.node_, pos);
        if (key_less_(key, hint_key)) {
          if (hint.node_ == leftmost_ && pos == 0) {
            loc    = location { hint.node_, 0, false };
            hinted = true;
          } else {
            const_iterator previous = hint;
            --previous;
            if (previous.node_ != nullptr && previous.position_ >= 0) {
              key_type const &previous_key = iterator_key_at_(previous);
              if (!key_less_(key, previous_key)) {
                if constexpr (node_policy::leaf_linked) {
                  if (previous.node_->is_leaf()) {
                    if (previous.node_ == hint.node_) {
                      loc = location { hint.node_, static_cast<node_count_type>(pos), false };
                    } else {
                      size_type const previous_pos = static_cast<size_type>(previous.position_);
                      loc = location { previous.node_, static_cast<node_count_type>(previous_pos + 1), false };
                    }
                    hinted = true;
                  }
                } else {
                  loc    = location { hint.node_, static_cast<node_count_type>(pos), false };
                  hinted = true;
                }
              }
            }
          }
        } else if (key_less_(hint_key, key)) {
          if (pos + 1 < static_cast<size_type>(hint.node_->count)) {
            key_type const &next_key = node_key_at_<true>(hint.node_, pos + 1);
            if (key_less_(key, next_key)) {
              loc    = location { hint.node_, static_cast<node_count_type>(pos + 1), false };
              hinted = true;
            }
          } else if (hint.node_ == rightmost_) {
            loc    = location { hint.node_, static_cast<node_count_type>(pos + 1), false };
            hinted = true;
          } else {
            const_iterator next = hint;
            ++next;
            if (next.node_ == nullptr || next.position_ < 0) {
              loc    = location { hint.node_, static_cast<node_count_type>(pos + 1), false };
              hinted = true;
            } else {
              key_type const &next_key = iterator_key_at_(next);
              if (key_less_(key, next_key)) {
                loc    = location { hint.node_, static_cast<node_count_type>(pos + 1), false };
                hinted = true;
              }
            }
          }
        }
      }
      if (!hinted) loc = descend_insert_(key);
    } else {
      loc = locate_with_hint_(hint, key);
      if (loc.found) return make_iter_(loc);
    }

    if constexpr (is_multi) {
      return insert_at_location_(loc, std::forward<Args>(args)...);
    } else {
      return insert_at_location_(loc, std::forward<Args>(args)...).first;
    }
  }

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type insert_value_(Args &&...args)
  {
    value_type value(std::forward<Args>(args)...);
    key_type const &key = traits_type::key_of(value);
    return insert_with_key_(key, std::move(value));
  }

  template <class... Args>
  [[nodiscard]] constexpr insert_result_type emplace_impl_(Args &&...args)
  {
    return containers_detail::try_key_extraction<key_type>(
        [this](key_type const &key, Args &&...rest) constexpr -> insert_result_type
        { return insert_with_key_(key, std::forward<Args>(rest)...); },
        [this](Args &&...rest) constexpr -> insert_result_type
        { return insert_value_(std::forward<Args>(rest)...); },
        std::forward<Args>(args)...);
  }

  template <class... Args>
  [[nodiscard]] constexpr iterator emplace_hint_impl_(const_iterator hint, Args &&...args)
  {
    return containers_detail::try_key_extraction<key_type>(
        [this, hint](key_type const &key, Args &&...rest) constexpr -> iterator
        { return insert_with_key_hint_(hint, key, std::forward<Args>(rest)...); },
        [this, hint](Args &&...rest) constexpr -> iterator
        {
          value_type tmp(std::forward<Args>(rest)...);
          key_type const &key = traits_type::key_of(tmp);
          return insert_with_key_hint_(hint, key, std::move(tmp));
        },
        std::forward<Args>(args)...);
  }

  // ---------------------------------------------------------------------------
  // Erasure details
  // ---------------------------------------------------------------------------

  struct erase_cursor
  {
    node_base *node = nullptr;
    size_type index = 0;
  };

  ///< One structural erase can stage at most a leaf-level borrow/merge plus a
  ///< bounded 3->2 redistribution; keep the bank fixed on the stack so erase
  ///< still never allocates.
  static constexpr size_type erase_staged_key_capacity = min_values_per_node / 2 + 4;

  /** @brief Fixed-capacity staging filled before any mutation of one erase. */
  struct erase_key_pool
  {
    std::array<stdex::optional<key_type>, erase_staged_key_capacity> keys {};
    size_type staged { 0 };
    size_type consumed { 0 };

    constexpr void stage(key_type const &key)
    {
      if (staged >= erase_staged_key_capacity) [[unlikely]] {
        throw std::logic_error("btree: erase staged key capacity exceeded");
      }
      keys[staged].emplace(key);
      ++staged;
    }

    [[nodiscard]] constexpr key_type &take() noexcept
    {
      assert(consumed < staged && "btree: erase key plan consumed an unstaged key");
      return *keys[consumed++];
    }

    constexpr void assert_consumed() const noexcept
    {
      assert(consumed == staged && "btree: erase key plan left staged keys unused");
    }
  };

  struct erase_plan_cursor
  {
    sim_node *node = nullptr;
    size_type index = 0;
  };

  enum class underflow_repair_kind : std::uint8_t
  {
    borrow_left,
    borrow_right,
    merge_left,
    merge_right,
    merge_balance
  };

  struct underflow_repair_plan
  {
    underflow_repair_kind kind;
    size_type amount;
  };

  /** @brief Chooses the shared underflow repair for both the tree and the erase planner. */
  [[nodiscard]] static constexpr underflow_repair_plan plan_underflow_repair_(
      size_type target_count, size_type left_count, size_type right_count, bool has_left, bool has_right,
      bool leaf_without_parent_key) noexcept
  {
    assert(has_left || has_right);
    if (target_count + 1 < min_values_per_node) {
      size_type const need    = min_values_per_node - target_count;
      bool const left_covers  = has_left && left_count >= min_values_per_node + need;
      bool const right_covers = has_right && right_count >= min_values_per_node + need;
      if (left_covers || right_covers) {
        bool const use_left = left_covers && (!right_covers || left_count >= right_count);
        return { use_left ? underflow_repair_kind::borrow_left : underflow_repair_kind::borrow_right, need };
      }
      return { has_left ? underflow_repair_kind::merge_left : underflow_repair_kind::merge_right, 0 };
    }

    if constexpr (erase_underflow_action == btree_erase_underflow_action::borrow_or_merge) {
      size_type const merge_extra = leaf_without_parent_key ? 0 : 1;
      if (has_left && left_count + merge_extra + target_count <= max_values_per_node) {
        return { underflow_repair_kind::merge_left, 0 };
      }
      if (has_right && target_count + merge_extra + right_count <= max_values_per_node) {
        return { underflow_repair_kind::merge_right, 0 };
      }
      bool const can_left  = has_left && left_count > min_values_per_node;
      bool const can_right = has_right && right_count > min_values_per_node;
      if (can_left || can_right) {
        bool const use_left = can_left && (!can_right || left_count >= right_count);
        size_type const sibling_count = use_left ? left_count : right_count;
        size_type amount              = (sibling_count - target_count) / 2;
        if (amount == 0) amount = 1;
        size_type const max_move = sibling_count - min_values_per_node;
        if (amount > max_move) amount = max_move;
        return { use_left ? underflow_repair_kind::borrow_left : underflow_repair_kind::borrow_right, amount };
      }
      return { has_left ? underflow_repair_kind::merge_left : underflow_repair_kind::merge_right, 0 };
    } else if constexpr (erase_underflow_action == btree_erase_underflow_action::redistribute_then_merge) {
      bool const can_left  = has_left && left_count > min_values_per_node;
      bool const can_right = has_right && right_count > min_values_per_node;
      if (can_left || can_right) {
        bool const use_left = can_left && (!can_right || left_count >= right_count);
        return { use_left ? underflow_repair_kind::borrow_left : underflow_repair_kind::borrow_right, 1 };
      }
      if (has_left && has_right) return { underflow_repair_kind::merge_balance, 0 };
      return { has_left ? underflow_repair_kind::merge_left : underflow_repair_kind::merge_right, 0 };
    } else {
      static_assert(btree_detail::dependent_false_v<Traits>, "btree: unknown erase_underflow_action");
      return { underflow_repair_kind::merge_left, 0 };
    }
  }

  // ---- B+ erase pre-planning ------------------------------------------------

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_stage_key_(erase_key_pool &pool, sim_node const &leaf, size_type index)
  {
    assert(leaf.keys[index] != nullptr);
    pool.stage(*leaf.keys[index]);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_remove_child_(sim_node &parent, size_type index) noexcept
  {
    assert(index <= parent.count);
    (void) index;
    --parent.count;
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_borrow_left_internal_(sim_node &target, sim_node &left) noexcept
  {
    size_type const target_count = target.count;
    size_type const left_count   = left.count;
    assert(left_count > min_values_per_node);
    assert(target_count < max_values_per_node);
    for (size_type j = target_count + 1; j > 0; --j) {
      target.children[j] = target.children[j - 1];
    }
    target.children[0]        = left.children[left_count];
    left.children[left_count] = nullptr;
    target.count              = target_count + 1;
    left.count                = left_count - 1;
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_borrow_right_internal_(sim_node &target, sim_node &right) noexcept
  {
    size_type const target_count = target.count;
    size_type const right_count  = right.count;
    assert(right_count > min_values_per_node);
    assert(target_count < max_values_per_node);
    target.children[target_count + 1] = right.children[0];
    for (size_type j = 0; j < right_count; ++j) right.children[j] = right.children[j + 1];
    right.children[right_count] = nullptr;
    target.count                = target_count + 1;
    right.count                 = right_count - 1;
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_merge_internal_(sim_node &parent, size_type left_index, sim_node &left, sim_node &right) noexcept
  {
    size_type const left_count  = left.count;
    size_type const right_count = right.count;
    assert(left_count + 1 + right_count <= max_values_per_node);
    for (size_type j = 0; j <= right_count; ++j) {
      left.children[left_count + 1 + j] = right.children[j];
      right.children[j]                 = nullptr;
    }
    left.count  = left_count + 1 + right_count;
    right.count = 0;
    erase_sim_remove_child_(parent, left_index + 1);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_borrow_left_leaf_(sim_node &target, sim_node &left, erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    size_type const target_count = target.count;
    size_type const left_count   = left.count;
    assert(left_count > min_values_per_node);
    assert(target_count < max_values_per_node);
    erase_sim_stage_key_(pool, left, left_count - 1);

    if (cursor != nullptr) {
      if (cursor->node == &target) {
        cursor->index += 1;
      } else if (cursor->node == &left) {
        size_type const x = cursor->index;
        if (x == left_count - 1) {
          cursor->node  = &target;
          cursor->index = 0;
        } else if (x == left_count) {
          cursor->node  = &target;
          cursor->index = 1;
        }
      }
    }

    key_type const *const moved = left.keys[left_count - 1];
    for (size_type j = target_count; j > 0; --j) {
      target.keys[j] = target.keys[j - 1];
    }
    target.keys[0]            = moved;
    left.keys[left_count - 1] = nullptr;
    target.count              = target_count + 1;
    left.count                = left_count - 1;
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_borrow_right_leaf_(sim_node &target, sim_node &right, erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    size_type const target_count = target.count;
    size_type const right_count  = right.count;
    assert(right_count > min_values_per_node);
    assert(target_count < max_values_per_node);
    erase_sim_stage_key_(pool, right, 1);
    if (target_count == 0) erase_sim_stage_key_(pool, right, 0);

    if (cursor != nullptr && cursor->node == &right) {
      size_type const x = cursor->index;
      if (x == 0) {
        cursor->node  = &target;
        cursor->index = target_count;
      } else {
        cursor->index = x - 1;
      }
    }

    key_type const *const moved = right.keys[0];
    for (size_type j = 0; j + 1 < right_count; ++j) {
      right.keys[j] = right.keys[j + 1];
    }
    right.keys[right_count - 1] = nullptr;
    target.keys[target_count]   = moved;
    target.count                = target_count + 1;
    right.count                 = right_count - 1;
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_merge_leaf_(sim_node &parent, size_type left_index, sim_node &left, sim_node &right,
                                       erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    size_type const left_count  = left.count;
    size_type const right_count = right.count;
    assert(left_count + right_count <= max_values_per_node);
    if (left_count == 0) {
      assert(right_count > 0);
      erase_sim_stage_key_(pool, right, 0);
    }
    if (cursor != nullptr && cursor->node == &right) {
      cursor->node  = &left;
      cursor->index = left_count + cursor->index;
    }
    for (size_type j = 0; j < right_count; ++j) {
      left.keys[left_count + j] = right.keys[j];
      right.keys[j]             = nullptr;
    }
    left.count  = left_count + right_count;
    right.count = 0;
    erase_sim_remove_child_(parent, left_index + 1);
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_balance_internal_(sim_node &left, sim_node &right) noexcept
  {
    for (;;) {
      if (left.count > right.count + 1) erase_sim_borrow_left_internal_(right, left);
      else if (right.count > left.count + 1) erase_sim_borrow_right_internal_(left, right);
      else return;
    }
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_balance_leaf_(sim_node &left, sim_node &right, erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    for (;;) {
      if (left.count > right.count + 1) erase_sim_borrow_left_leaf_(right, left, cursor, pool);
      else if (right.count > left.count + 1) erase_sim_borrow_right_leaf_(left, right, cursor, pool);
      else return;
    }
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_merge_(sim_node &parent, size_type left_index, sim_node &left, sim_node &right,
                                  bool leaf_level, erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    if (leaf_level) {
      erase_sim_merge_leaf_(parent, left_index, left, right, cursor, pool);
    } else {
      erase_sim_merge_internal_(parent, left_index, left, right);
    }
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_borrow_left_leaf_many_(sim_node &target, sim_node &left, size_type amount,
                                                  erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    size_type const target_count = target.count;
    size_type const left_count   = left.count;
    assert(amount > 0 && left_count >= min_values_per_node + amount);
    assert(target_count + amount <= max_values_per_node);
    size_type const source_first = left_count - amount;
    erase_sim_stage_key_(pool, left, source_first);

    if (cursor != nullptr) {
      if (cursor->node == &target) {
        cursor->index += amount;
      } else if (cursor->node == &left) {
        size_type const x = cursor->index;
        if (x >= source_first && x < left_count) {
          cursor->node  = &target;
          cursor->index = x - source_first;
        } else if (x >= left_count) {
          cursor->node  = &target;
          cursor->index = amount;
        }
      }
    }

    for (size_type j = target_count; j > 0; --j) target.keys[j + amount - 1] = target.keys[j - 1];
    for (size_type j = 0; j < amount; ++j) target.keys[j] = left.keys[source_first + j];
    for (size_type j = source_first; j < left_count; ++j) left.keys[j] = nullptr;
    target.count = target_count + amount;
    left.count   = source_first;
  }

  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void erase_sim_borrow_right_leaf_many_(sim_node &target, sim_node &right, size_type amount,
                                                   erase_plan_cursor *cursor, erase_key_pool &pool)
  {
    size_type const target_count = target.count;
    size_type const right_count  = right.count;
    assert(amount > 0 && right_count >= min_values_per_node + amount);
    assert(target_count + amount <= max_values_per_node);
    erase_sim_stage_key_(pool, right, amount);
    if (target_count == 0) erase_sim_stage_key_(pool, right, 0);

    if (cursor != nullptr && cursor->node == &right) {
      size_type const x = cursor->index;
      if (x < amount) {
        cursor->node  = &target;
        cursor->index = target_count + x;
      } else if (x < right_count) {
        cursor->index = x - amount;
      } else {
        cursor->index = right_count - amount;
      }
    }

    for (size_type j = 0; j < amount; ++j) target.keys[target_count + j] = right.keys[j];
    for (size_type j = amount; j < right_count; ++j) right.keys[j - amount] = right.keys[j];
    for (size_type j = right_count - amount; j < right_count; ++j) right.keys[j] = nullptr;
    target.count = target_count + amount;
    right.count  = right_count - amount;
  }

  /** @brief Mirrors `repair_underflow_` for one underflowing child, returning the model that keeps the target. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr sim_node *erase_sim_repair_(sim_node &parent, size_type child_index, sim_node &target, sim_node *left,
                                        sim_node *right, bool leaf_level, erase_plan_cursor *cursor,
                                        erase_key_pool &pool, node_base const *next_deeper = nullptr)
  {
    bool const has_left         = left != nullptr;
    bool const has_right        = right != nullptr;
    size_type const left_count  = has_left ? left->count : 0;
    size_type const right_count = has_right ? right->count : 0;

    underflow_repair_plan const plan = plan_underflow_repair_(target.count, left_count, right_count, has_left, has_right, leaf_level);

    auto borrow_left = [&](size_type amount) constexpr {
      if (leaf_level) {
        erase_sim_borrow_left_leaf_many_(target, *left, amount, cursor, pool);
      } else {
        for (size_type i = 0; i < amount; ++i) erase_sim_borrow_left_internal_(target, *left);
      }
    };
    auto borrow_right = [&](size_type amount) constexpr {
      if (leaf_level) {
        erase_sim_borrow_right_leaf_many_(target, *right, amount, cursor, pool);
      } else {
        for (size_type i = 0; i < amount; ++i) erase_sim_borrow_right_internal_(target, *right);
      }
    };

    switch (plan.kind) {
    case underflow_repair_kind::borrow_left : {
      assert(has_left);
      borrow_left(plan.amount);
      return &target;
    }
    case underflow_repair_kind::borrow_right : {
      assert(has_right);
      borrow_right(plan.amount);
      return &target;
    }
    case underflow_repair_kind::merge_left : {
      assert(has_left);
      erase_sim_merge_(parent, child_index - 1, *left, target, leaf_level, cursor, pool);
      return left;
    }
    case underflow_repair_kind::merge_right : {
      assert(has_right);
      erase_sim_merge_(parent, child_index, target, *right, leaf_level, cursor, pool);
      return &target;
    }
    case underflow_repair_kind::merge_balance : {
      assert(has_left && has_right);
      erase_sim_merge_(parent, child_index - 1, *left, target, leaf_level, cursor, pool);
      if (leaf_level) {
        erase_sim_balance_leaf_(*left, *right, cursor, pool);
        return cursor != nullptr && cursor->node != nullptr ? cursor->node : left;
      }
      erase_sim_balance_internal_(*left, *right);
      assert(next_deeper != nullptr);
      for (sim_node *candidate : { left, right }) {
        for (size_type j = 0; j <= candidate->count; ++j) {
          if (candidate->children[j] == next_deeper) return candidate;
        }
      }
      assert(false && "btree: erase plan lost its target subtree");
      return left;
    }
    }
    assert(false && "btree: unknown underflow repair plan");
    return &target;
  }

  /** @brief Stages every throwing B+ key copy needed by one bottom-up leaf erase. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void plan_bottom_up_bplus_single_(node_base *node, size_type position, erase_key_pool &pool)
  {
    auto *const leaf          = static_cast<leaf_node *>(node);
    size_type const old_count = static_cast<size_type>(leaf->count);
    assert(old_count > 0 && position < old_count);
    size_type const post_count = old_count - 1;
    if (position == 0 && post_count > 0) pool.stage(node_policy::key_at(leaf, 1));
    if (leaf == root_ || post_count >= min_values_per_node) return;

    sim_node target_model {};
    target_model.real  = leaf;
    target_model.count = post_count;
    for (size_type j = 0; j < post_count; ++j) {
      target_model.keys[j] = std::addressof(node_policy::key_at(leaf, j < position ? j : j + 1));
    }
    plan_bottom_up_bplus_repair_(leaf, post_count, target_model, pool);
  }

  /** @brief Stages every throwing B+ key copy needed by one bottom-up leaf repair. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void plan_bottom_up_bplus_repair_(node_base *node, size_type post_count, sim_node const &target_model,
                                              erase_key_pool &pool)
  {
    auto *const leaf = static_cast<leaf_node *>(node);
    if (leaf == root_ || post_count >= min_values_per_node) return;

    auto *const parent           = static_cast<internal_node *>(leaf->parent);
    size_type const parent_count = static_cast<size_type>(parent->count);
    size_type const child_index  = static_cast<size_type>(leaf->position);
    assert(parent_count > 0 && child_index <= parent_count);

    sim_node parent_model {};
    parent_model.real  = parent;
    parent_model.count = parent_count;
    sim_node target_model_copy = target_model;
    sim_node left_model {};
    sim_node right_model {};
    bool const has_left  = child_index > 0;
    bool const has_right = child_index < parent_count;
    if (has_left) sim_snapshot_(left_model, parent->children[child_index - 1]);
    if (has_right) sim_snapshot_(right_model, parent->children[child_index + 1]);
    (void) erase_sim_repair_(parent_model, child_index, target_model_copy,
                             has_left ? &left_model : nullptr, has_right ? &right_model : nullptr,
                             true, nullptr, pool);
  }

  /** @brief Stages every throwing B+ key copy needed by one bottom-up leaf batch erase. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void plan_bottom_up_bplus_batch_(node_base *node, size_type position, size_type erase_count, erase_key_pool &pool)
  {
    auto *const leaf           = static_cast<leaf_node *>(node);
    size_type const leaf_count = static_cast<size_type>(leaf->count);
    assert(leaf_count > 0 && erase_count > 0 && position + erase_count <= leaf_count);
    size_type const post_count = leaf_count - erase_count;
    if (position == 0 && post_count > 0) pool.stage(node_policy::key_at(leaf, erase_count));

    sim_node target_model {};
    target_model.real  = leaf;
    target_model.count = post_count;
    for (size_type j = 0; j < post_count; ++j) {
      target_model.keys[j] = std::addressof(node_policy::key_at(leaf, j < position ? j : j + erase_count));
    }
    plan_bottom_up_bplus_repair_(leaf, post_count, target_model, pool);
  }

  /** @brief Stages every throwing B+ key copy needed by one top-down leaf erase. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void plan_top_down_bplus_erase_(node_base *target, size_type target_index, erase_key_pool &pool)
  {
    auto *const target_leaf      = static_cast<leaf_node *>(target);
    size_type const target_count = static_cast<size_type>(target_leaf->count);
    assert(target_leaf->is_leaf() && target_count > 0 && target_index < target_count);

    if (target == root_) {
      if (target_index == 0 && target_count > 1) pool.stage(node_policy::key_at(target_leaf, 1));
      return;
    }
    // A non-minimal leaf is never repaired on the way down, and its separator
    // only changes when deleting slot 0. This common path needs no planning.
    if (target_count > min_values_per_node) {
      if (target_index == 0 && target_count > 1) pool.stage(node_policy::key_at(target_leaf, 1));
      return;
    }
    assert(target_count == min_values_per_node);

    std::array<node_base *, insertion_height_capacity> path;
    size_type path_size = 0;
    for (node_base *probe = target; probe != nullptr; probe = probe->parent) {
      assert(path_size < insertion_height_capacity);
      path[path_size++] = probe;
    }
    assert(path_size >= 2 && path[path_size - 1] == root_);

    sim_node cur_model {};
    sim_snapshot_(cur_model, root_);
    for (size_type level = 0; level + 1 < path_size; ++level) {
      bool const leaf_level           = (level + 2 == path_size);
      node_base *const expected_child = path[path_size - 2 - level];
      size_type child_index           = 0;
      while (child_index <= static_cast<size_type>(cur_model.count) &&
             cur_model.children[child_index] != expected_child) {
        ++child_index;
      }
      if (child_index > static_cast<size_type>(cur_model.count)) [[unlikely]] {
        throw std::logic_error("btree: erase plan lost its target child");
      }
      size_type const child_count = static_cast<size_type>(expected_child->count);
      assert(child_count >= min_values_per_node);
      if (child_count > min_values_per_node) {
        if (leaf_level) {
          auto *const leaf = static_cast<leaf_node *>(expected_child);
          if (target_index == 0 && child_count > 1) pool.stage(node_policy::key_at(leaf, 1));
          return;
        }
        sim_snapshot_(cur_model, expected_child);
        continue;
      }

      size_type const old_parent_count = static_cast<size_type>(cur_model.count);
      sim_node target_model {};
      sim_snapshot_(target_model, expected_child);
      sim_node left_model {};
      sim_node right_model {};
      bool const has_left  = child_index > 0;
      bool const has_right = child_index < old_parent_count;
      if (has_left) sim_snapshot_(left_model, cur_model.children[child_index - 1]);
      if (has_right) sim_snapshot_(right_model, cur_model.children[child_index + 1]);

      erase_plan_cursor leaf_cursor {};
      erase_plan_cursor *cursor_ptr = nullptr;
      if (leaf_level) {
        leaf_cursor.node  = &target_model;
        leaf_cursor.index = target_index;
        cursor_ptr        = &leaf_cursor;
      }

      sim_node *next_model =
          erase_sim_repair_(cur_model, child_index, target_model, has_left ? &left_model : nullptr,
                            has_right ? &right_model : nullptr, leaf_level, cursor_ptr, pool,
                            leaf_level ? nullptr : path[path_size - 3 - level]);

      if (leaf_level) {
        assert(cursor_ptr != nullptr && cursor_ptr->node != nullptr);
        sim_node const &leaf_model = *cursor_ptr->node;
        if (cursor_ptr->index == 0 && leaf_model.count > 1) erase_sim_stage_key_(pool, leaf_model, 1);
        return;
      }
      assert(next_model != nullptr);
      cur_model = *next_model;
    }
    assert(false && "btree: top-down erase plan did not reach the target leaf");
  }

  /** @brief Releases an emptied node through its block allocator. */
  constexpr void free_node_(node_base *node) noexcept
  {
    assert(node != nullptr && node->count == 0 && "free_node_ requires an emptied node");
    if (node->is_leaf()) release_leaf_block_(static_cast<leaf_node *>(node));
    else release_internal_block_(static_cast<internal_node *>(node));
  }

  /** @brief Frees an emptied root leaf or promotes the sole child of a zero-key root. */
  constexpr void shrink_root_if_needed_() noexcept
  {
    if (root_ == nullptr) [[unlikely]] return;
    if (root_->is_leaf()) {
      if (root_->count == 0) [[unlikely]] {
        free_node_(root_);
        root_      = nullptr;
        leftmost_  = nullptr;
        rightmost_ = nullptr;
        size_      = 0;
      }
      return;
    }
    auto *const root_internal = static_cast<internal_node *>(root_);
    if (root_internal->count == 0) [[unlikely]] {
      node_base *const new_root = root_internal->children[0];
      assert(new_root != nullptr);
      root_internal->children[0] = nullptr;
      new_root->parent           = nullptr;
      new_root->position         = 0;
      free_node_(root_internal);
      root_ = new_root;
    }
  }

  /** @brief Removes child `index`, shifts later children left, and re-registers positions. */
  constexpr void remove_child_slot_(internal_node *node, size_type index, size_type old_child_count) noexcept
  {
    assert(index < old_child_count);
    for (size_type j = index; j + 1 < old_child_count; ++j) {
      node->children[j] = node->children[j + 1];
    }
    node->children[old_child_count - 1] = nullptr;
    size_type const new_count           = old_child_count - 1;
    for (size_type j = index; j < new_count; ++j) {
      assert(node->children[j] != nullptr);
      node->children[j]->parent   = node;
      node->children[j]->position = static_cast<node_count_type>(j);
    }
  }

  /** @brief Rewrites the nearest ancestor B+ separator naming `node`'s subtree minimum. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr void refresh_bplus_boundary_staged_(node_base *node, key_type &new_min) noexcept
  {
    assert(node != nullptr);
    // The leftmost subtree has no ancestor separator naming its minimum; avoid
    // climbing the root path on every deletion from the global left edge.
    if (node == leftmost_) return;
    node_base *current = node;
    while (current->parent != nullptr) {
      auto *const parent  = static_cast<internal_node *>(current->parent);
      size_type const pos = static_cast<size_type>(current->position);
      if (pos != 0) {
        replace_staged_key_(parent, pos - 1, new_min);
        return;
      }
      current = parent;
    }
  }

  /** @brief Deletes one B-tree/B+ leaf value after the erase entry staged all throwing B+ copies. */
  constexpr void erase_leaf_slot_(leaf_node *leaf, size_type position, erase_key_pool *pool)
  {
    assert(leaf != nullptr && position < static_cast<size_type>(leaf->count));
    if constexpr (node_policy::leaf_linked) {
      size_type const old_count = static_cast<size_type>(leaf->count);
      key_type *staged_min      = nullptr;
      if (position == 0 && old_count > 1) {
        assert(pool != nullptr && "btree: B+ leaf erase requires staged keys");
        staged_min = &pool->take();
      }
      remove_value_at_(leaf, position);
      --size_;
      if (position == 0 && leaf->count > 0) {
        assert(staged_min != nullptr);
        refresh_bplus_boundary_staged_(leaf, *staged_min);
      }
    } else {
      remove_value_at_(leaf, position);
      --size_;
    }
  }

  /** @brief Destroys a contiguous leaf range once and compacts the surviving suffix with one shift. */
  constexpr void remove_leaf_values_range_(leaf_node *leaf, size_type position, size_type erase_count) noexcept
  {
    size_type const old_count = static_cast<size_type>(leaf->count);
    assert(position <= old_count && erase_count > 0 && erase_count <= old_count - position);
    value_slot_type *const slots = node_policy::value_slots(leaf);
    for (size_type i = 0; i < erase_count; ++i) {
      node_policy::destroy_slot(alloc_, slots, position + i);
    }
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        size_type const tail = old_count - position - erase_count;
        if (tail != 0) byte_move_slots_(slots + position, slots + position + erase_count, tail);
        leaf->count = static_cast<node_count_type>(old_count - erase_count);
        return;
      }
    }
    for (size_type i = position; i + erase_count < old_count; ++i) {
      relocate_value_slots_(slots, i, slots, i + erase_count);
    }
    leaf->count = static_cast<node_count_type>(old_count - erase_count);
  }

  /** @brief Deletes a leaf range in bulk, then performs the same one-shot bottom-up repair. */
  template <bool NeedSuccessor>
  constexpr location erase_bottom_up_leaf_range_(leaf_node *leaf, size_type position, size_type erase_count, erase_key_pool *pool)
  {
    size_type const old_count  = static_cast<size_type>(leaf->count);
    size_type const post_count = old_count - erase_count;
    erase_cursor cursor {};
    key_type *staged_min = nullptr;
    if constexpr (node_policy::leaf_linked) {
      if (position == 0 && post_count > 0) {
        assert(pool != nullptr && "btree: B+ leaf batch erase requires staged keys");
        staged_min = &pool->take();
      }
    }
    remove_leaf_values_range_(leaf, position, erase_count);
    size_ -= erase_count;
    if constexpr (node_policy::leaf_linked) {
      if (position == 0 && leaf->count > 0) {
        assert(staged_min != nullptr);
        refresh_bplus_boundary_staged_(leaf, *staged_min);
      }
    }
    if constexpr (NeedSuccessor) {
      cursor.node  = leaf;
      cursor.index = position;
    }
    return finish_bottom_up_repair_<NeedSuccessor>(leaf, cursor, pool);
  }

  // ---- Borrow primitives ----------------------------------------------------

  /** @brief Borrows one element from the left sibling into `parent->children[child_index]`. */
  constexpr void borrow_from_left_(internal_node *parent, size_type child_index, erase_cursor *cursor,
                                   erase_key_pool *pool = nullptr)
  {
    assert(child_index > 0 && child_index <= static_cast<size_type>(parent->count));
    node_base *const target = parent->children[child_index];
    node_base *const left   = parent->children[child_index - 1];

    size_type const left_count   = static_cast<size_type>(left->count);
    size_type const target_count = static_cast<size_type>(target->count);
    size_type const parent_index = child_index - 1;
    assert(left_count > min_values_per_node);
    assert(target_count < max_values_per_node);

    if constexpr (node_policy::values_in_internal_nodes) {
      if (cursor != nullptr) {
        if (cursor->node == target) {
          cursor->index += 1;
        } else if (cursor->node == left) {
          size_type const x = cursor->index;
          if (x == left_count - 1) {
            cursor->node  = parent;
            cursor->index = parent_index;
          } else if (x == left_count) {
            cursor->node  = target;
            cursor->index = 0;
          }
        } else if (cursor->node == parent && cursor->index == parent_index) {
          cursor->node  = target;
          cursor->index = 0;
        }
      }

      open_value_gap_raw_(target, 0, target_count);
      relocate_value_(target, 0, parent, parent_index);
      relocate_value_(parent, parent_index, left, left_count - 1);
      target->count = static_cast<node_count_type>(target_count + 1);
      left->count   = static_cast<node_count_type>(left_count - 1);

      if (!target->is_leaf()) {
        auto *const target_internal = static_cast<internal_node *>(target);
        auto *const left_internal   = static_cast<internal_node *>(left);
        node_base *const moved      = left_internal->children[left_count];
        for (size_type j = target_count + 1; j > 0; --j) {
          target_internal->children[j] = target_internal->children[j - 1];
        }
        target_internal->children[0] = moved;
        for (size_type j = 0; j <= target_count + 1; ++j) {
          node_base *const child = target_internal->children[j];
          assert(child != nullptr);
          child->parent   = target;
          child->position = static_cast<node_count_type>(j);
        }
        left_internal->children[left_count] = nullptr;
      }
    } else {
      assert(!target->is_leaf() == !left->is_leaf());
      if (target->is_leaf()) {
        assert(pool != nullptr && "btree: B+ leaf borrow requires staged keys");
        key_type &staged_moved = pool->take();

        if (cursor != nullptr) {
          if (cursor->node == target) {
            cursor->index += 1;
          } else if (cursor->node == left) {
            size_type const x = cursor->index;
            if (x == left_count - 1) {
              cursor->node  = target;
              cursor->index = 0;
            } else if (x == left_count) {
              cursor->node  = target;
              cursor->index = 1;
            }
          }
        }

        open_value_gap_raw_(target, 0, target_count);
        relocate_value_(target, 0, left, left_count - 1);
        target->count = static_cast<node_count_type>(target_count + 1);
        left->count   = static_cast<node_count_type>(left_count - 1);
        replace_staged_key_(parent, parent_index, staged_moved);
      } else {
        auto *const target_internal = static_cast<internal_node *>(target);
        auto *const left_internal   = static_cast<internal_node *>(left);
        open_key_gap_raw_(target_internal, 0, target_count);
        relocate_key_slots_(target_internal, 0, parent, parent_index);
        relocate_key_slots_(parent, parent_index, left_internal, left_count - 1);

        node_base *const moved = left_internal->children[left_count];
        for (size_type j = target_count + 1; j > 0; --j) {
          target_internal->children[j] = target_internal->children[j - 1];
        }
        target_internal->children[0] = moved;
        for (size_type j = 0; j <= target_count + 1; ++j) {
          node_base *const child = target_internal->children[j];
          assert(child != nullptr);
          child->parent   = target;
          child->position = static_cast<node_count_type>(j);
        }
        left_internal->children[left_count] = nullptr;

        target->count = static_cast<node_count_type>(target_count + 1);
        left->count   = static_cast<node_count_type>(left_count - 1);
      }
    }
  }

  /** @brief Borrows one element from the right sibling into `parent->children[child_index]`. */
  constexpr void borrow_from_right_(internal_node *parent, size_type child_index, erase_cursor *cursor,
                                    erase_key_pool *pool = nullptr)
  {
    assert(child_index < static_cast<size_type>(parent->count));
    node_base *const target = parent->children[child_index];
    node_base *const right  = parent->children[child_index + 1];

    size_type const target_count = static_cast<size_type>(target->count);
    size_type const right_count  = static_cast<size_type>(right->count);
    size_type const parent_index = child_index;
    assert(right_count > min_values_per_node);
    assert(target_count < max_values_per_node);

    if constexpr (node_policy::values_in_internal_nodes) {
      if (cursor != nullptr) {
        if (cursor->node == parent && cursor->index == parent_index) {
          cursor->node  = target;
          cursor->index = target_count;
        } else if (cursor->node == right) {
          size_type const x = cursor->index;
          if (x == 0) {
            cursor->node  = parent;
            cursor->index = parent_index;
          } else {
            cursor->index = x - 1;
          }
        }
      }

      relocate_value_(target, target_count, parent, parent_index);
      relocate_value_(parent, parent_index, right, 0);
      if (right_count > 1) close_value_hole_(right, 0, right_count - 1);
      target->count = static_cast<node_count_type>(target_count + 1);
      right->count  = static_cast<node_count_type>(right_count - 1);

      if (!target->is_leaf()) {
        auto *const target_internal = static_cast<internal_node *>(target);
        auto *const right_internal  = static_cast<internal_node *>(right);
        node_base *const moved      = right_internal->children[0];
        target_internal->children[target_count + 1] = moved;
        moved->parent   = target;
        moved->position = static_cast<node_count_type>(target_count + 1);
        for (size_type j = 0; j < right_count; ++j) {
          right_internal->children[j] = right_internal->children[j + 1];
        }
        right_internal->children[right_count] = nullptr;
        for (size_type j = 0; j < right_count; ++j) {
          node_base *const child = right_internal->children[j];
          assert(child != nullptr);
          child->parent   = right;
          child->position = static_cast<node_count_type>(j);
        }
      }
    } else {
      assert(!target->is_leaf() == !right->is_leaf());
      if (target->is_leaf()) {
        assert(right_count >= 2);
        assert(pool != nullptr && "btree: B+ leaf borrow requires staged keys");
        key_type &staged_separator  = pool->take();
        key_type *staged_target_min = nullptr;
        if (target_count == 0) staged_target_min = &pool->take();

        if (cursor != nullptr) {
          if (cursor->node == right) {
            size_type const x = cursor->index;
            if (x == 0) {
              cursor->node  = target;
              cursor->index = target_count;
            } else {
              cursor->index = x - 1;
            }
          }
        }

        relocate_value_(target, target_count, right, 0);
        if (right_count > 1) close_value_hole_(right, 0, right_count - 1);
        target->count = static_cast<node_count_type>(target_count + 1);
        right->count  = static_cast<node_count_type>(right_count - 1);
        replace_staged_key_(parent, parent_index, staged_separator);
        if (target_count == 0) refresh_bplus_boundary_staged_(target, *staged_target_min);
      } else {
        auto *const target_internal = static_cast<internal_node *>(target);
        auto *const right_internal  = static_cast<internal_node *>(right);
        relocate_key_slots_(target_internal, target_count, parent, parent_index);
        relocate_key_slots_(parent, parent_index, right_internal, 0);
        close_key_hole_(right_internal, 0, right_count - 1);

        node_base *const moved = right_internal->children[0];
        target_internal->children[target_count + 1] = moved;
        moved->parent   = target;
        moved->position = static_cast<node_count_type>(target_count + 1);
        for (size_type j = 0; j < right_count; ++j) {
          right_internal->children[j] = right_internal->children[j + 1];
        }
        right_internal->children[right_count] = nullptr;
        for (size_type j = 0; j < right_count; ++j) {
          node_base *const child = right_internal->children[j];
          assert(child != nullptr);
          child->parent   = right;
          child->position = static_cast<node_count_type>(j);
        }

        target->count = static_cast<node_count_type>(target_count + 1);
        right->count  = static_cast<node_count_type>(right_count - 1);
      }
    }
  }

  // ---- Bulk leaf borrow primitives -------------------------------------------

  /** @brief Moves `amount` values from the left leaf into an underfull leaf. */
  constexpr void borrow_leaf_many_from_left_(internal_node *parent, size_type child_index, size_type amount,
                                             erase_cursor *cursor, erase_key_pool *pool = nullptr)
  {
    assert(child_index > 0 && child_index <= static_cast<size_type>(parent->count));
    node_base *const target = parent->children[child_index];
    node_base *const left   = parent->children[child_index - 1];
    assert(target->is_leaf() && left->is_leaf() && amount > 0);
    size_type const target_count = static_cast<size_type>(target->count);
    size_type const left_count   = static_cast<size_type>(left->count);
    size_type const source_first = left_count - amount;
    assert(source_first >= min_values_per_node);
    assert(target_count + amount <= max_values_per_node);
    size_type const parent_index = child_index - 1;

    if constexpr (node_policy::values_in_internal_nodes) {
      if (cursor != nullptr) {
        if (cursor->node == target) {
          cursor->index += amount;
        } else if (cursor->node == parent && cursor->index == parent_index) {
          cursor->node  = target;
          cursor->index = amount - 1;
        } else if (cursor->node == left) {
          size_type const x = cursor->index;
          if (x == source_first) {
            cursor->node  = parent;
            cursor->index = parent_index;
          } else if (x > source_first && x < left_count) {
            cursor->node  = target;
            cursor->index = x - source_first - 1;
          } else if (x >= left_count) {
            cursor->node  = target;
            cursor->index = amount - 1;
          }
        }
      }

      open_value_gap_n_raw_(target, 0, target_count, amount);
      for (size_type j = 0; j + 1 < amount; ++j) {
        relocate_value_(target, j, left, source_first + 1 + j);
      }
      relocate_value_(target, amount - 1, parent, parent_index);
      relocate_value_(parent, parent_index, left, source_first);
      target->count = static_cast<node_count_type>(target_count + amount);
      left->count   = static_cast<node_count_type>(left_count - amount);
    } else {
      assert(target->is_leaf() && left->is_leaf());
      assert(pool != nullptr && "btree: B+ leaf borrow requires staged keys");
      key_type &staged_moved = pool->take();

      if (cursor != nullptr) {
        if (cursor->node == target) {
          cursor->index += amount;
        } else if (cursor->node == left) {
          size_type const x = cursor->index;
          if (x >= source_first && x < left_count) {
            cursor->node  = target;
            cursor->index = x - source_first;
          } else if (x >= left_count) {
            cursor->node  = target;
            cursor->index = amount;
          }
        }
      }

      open_value_gap_n_raw_(target, 0, target_count, amount);
      for (size_type j = 0; j < amount; ++j) {
        relocate_value_(target, j, left, source_first + j);
      }
      target->count = static_cast<node_count_type>(target_count + amount);
      left->count   = static_cast<node_count_type>(left_count - amount);
      replace_staged_key_(parent, parent_index, staged_moved);
    }
  }

  /** @brief Moves `amount` values from the right leaf into an underfull leaf. */
  constexpr void borrow_leaf_many_from_right_(internal_node *parent, size_type child_index, size_type amount,
                                              erase_cursor *cursor, erase_key_pool *pool = nullptr)
  {
    assert(child_index < static_cast<size_type>(parent->count));
    node_base *const target = parent->children[child_index];
    node_base *const right  = parent->children[child_index + 1];
    assert(target->is_leaf() && right->is_leaf() && amount > 0);
    size_type const target_count = static_cast<size_type>(target->count);
    size_type const right_count  = static_cast<size_type>(right->count);
    assert(right_count - amount >= min_values_per_node);
    assert(target_count + amount <= max_values_per_node);
    size_type const parent_index = child_index;

    if constexpr (node_policy::values_in_internal_nodes) {
      if (cursor != nullptr) {
        if (cursor->node == parent && cursor->index == parent_index) {
          cursor->node  = target;
          cursor->index = target_count;
        } else if (cursor->node == right) {
          size_type const x = cursor->index;
          if (x + 1 < amount) {
            cursor->node  = target;
            cursor->index = target_count + 1 + x;
          } else if (x + 1 == amount) {
            cursor->node  = parent;
            cursor->index = parent_index;
          } else if (x < right_count) {
            cursor->index = x - amount;
          } else {
            cursor->index = right_count - amount;
          }
        }
      }

      relocate_value_(target, target_count, parent, parent_index);
      for (size_type j = 0; j + 1 < amount; ++j) {
        relocate_value_(target, target_count + 1 + j, right, j);
      }
      relocate_value_(parent, parent_index, right, amount - 1);
      close_value_gap_n_raw_(right, 0, right_count, amount);
      target->count = static_cast<node_count_type>(target_count + amount);
      right->count  = static_cast<node_count_type>(right_count - amount);
    } else {
      assert(pool != nullptr && "btree: B+ leaf borrow requires staged keys");
      key_type &staged_separator  = pool->take();
      key_type *staged_target_min = nullptr;
      if (target_count == 0) staged_target_min = &pool->take();

      if (cursor != nullptr && cursor->node == right) {
        size_type const x = cursor->index;
        if (x < amount) {
          cursor->node  = target;
          cursor->index = target_count + x;
        } else if (x < right_count) {
          cursor->index = x - amount;
        } else {
          cursor->index = right_count - amount;
        }
      }

      for (size_type j = 0; j < amount; ++j) {
        relocate_value_(target, target_count + j, right, j);
      }
      close_value_gap_n_raw_(right, 0, right_count, amount);
      target->count = static_cast<node_count_type>(target_count + amount);
      right->count  = static_cast<node_count_type>(right_count - amount);
      replace_staged_key_(parent, parent_index, staged_separator);
      if (target_count == 0) refresh_bplus_boundary_staged_(target, *staged_target_min);
    }
  }

  // ---- Merge primitive ------------------------------------------------------

  /** @brief Merges children `left_index` and `left_index + 1` through the parent slot into the left child. */
  constexpr void merge_children_(internal_node *parent, size_type left_index, erase_cursor *cursor,
                                 erase_key_pool *pool = nullptr)
  {
    assert(left_index < static_cast<size_type>(parent->count));
    node_base *const left  = parent->children[left_index];
    node_base *const right = parent->children[left_index + 1];

    size_type const left_count   = static_cast<size_type>(left->count);
    size_type const right_count  = static_cast<size_type>(right->count);
    size_type const parent_count = static_cast<size_type>(parent->count);

    if constexpr (node_policy::values_in_internal_nodes) {
      assert(left_count + 1 + right_count <= max_values_per_node);
      if (cursor != nullptr) {
        if (cursor->node == left) {
          // Unchanged: old left slots keep their indices; a gap at left_count
          // now names the folded parent pivot.
        } else if (cursor->node == right) {
          cursor->node  = left;
          cursor->index = left_count + 1 + cursor->index;
        } else if (cursor->node == parent) {
          size_type const x = cursor->index;
          if (x == left_index) {
            cursor->node  = left;
            cursor->index = left_count;
          } else if (x > left_index) {
            cursor->index = x - 1;
          }
        }
      }

      relocate_value_(left, left_count, parent, left_index);
      for (size_type j = 0; j < right_count; ++j) {
        relocate_value_(left, left_count + 1 + j, right, j);
      }
      left->count  = static_cast<node_count_type>(left_count + 1 + right_count);
      right->count = 0;

      if (!left->is_leaf()) {
        auto *const left_internal  = static_cast<internal_node *>(left);
        auto *const right_internal = static_cast<internal_node *>(right);
        for (size_type j = 0; j <= right_count; ++j) {
          node_base *const moved = right_internal->children[j];
          size_type const target = left_count + 1 + j;
          left_internal->children[target] = moved;
          moved->parent                   = left;
          moved->position                 = static_cast<node_count_type>(target);
          right_internal->children[j]     = nullptr;
        }
      } else if (right == rightmost_) {
        rightmost_ = left;
      }

      close_value_hole_(parent, left_index, parent_count - 1);
      remove_child_slot_(parent, left_index + 1, parent_count + 1);
      parent->count = static_cast<node_count_type>(parent_count - 1);
      free_node_(right);
    } else if (left->is_leaf()) {
      assert(right->is_leaf());
      assert(left_count + right_count <= max_values_per_node);
      key_type *staged_new_min = nullptr;
      if (left_count == 0) {
        assert(right_count > 0);
        assert(pool != nullptr && "btree: B+ leaf merge requires staged keys");
        staged_new_min = &pool->take();
      }

      if (cursor != nullptr && cursor->node == right) {
        cursor->node  = left;
        cursor->index = left_count + cursor->index;
      }

      for (size_type j = 0; j < right_count; ++j) {
        relocate_value_(left, left_count + j, right, j);
      }
      left->count  = static_cast<node_count_type>(left_count + right_count);
      right->count = 0;

      auto *const left_leaf  = static_cast<leaf_node *>(left);
      auto *const right_leaf = static_cast<leaf_node *>(right);
      left_leaf->next_leaf   = right_leaf->next_leaf;
      if (right_leaf->next_leaf != nullptr) right_leaf->next_leaf->prev_leaf = left_leaf;
      if (right == rightmost_) rightmost_ = left;
      right_leaf->prev_leaf = nullptr;
      right_leaf->next_leaf = nullptr;

      node_policy::destroy_key_raw(parent, left_index);
      close_key_hole_(parent, left_index, parent_count - 1);
      remove_child_slot_(parent, left_index + 1, parent_count + 1);
      parent->count = static_cast<node_count_type>(parent_count - 1);

      if (left_count == 0) refresh_bplus_boundary_staged_(left, *staged_new_min);

      free_node_(right);
    } else {
      assert(!left->is_leaf() && !right->is_leaf());
      assert(left_count + 1 + right_count <= max_values_per_node);
      auto *const left_internal  = static_cast<internal_node *>(left);
      auto *const right_internal = static_cast<internal_node *>(right);

      relocate_key_slots_(left_internal, left_count, parent, left_index);
      for (size_type j = 0; j < right_count; ++j) {
        relocate_key_slots_(left_internal, left_count + 1 + j, right_internal, j);
      }
      left->count  = static_cast<node_count_type>(left_count + 1 + right_count);
      right->count = 0;

      for (size_type j = 0; j <= right_count; ++j) {
        node_base *const moved = right_internal->children[j];
        size_type const target = left_count + 1 + j;
        left_internal->children[target] = moved;
        moved->parent                   = left;
        moved->position                 = static_cast<node_count_type>(target);
        right_internal->children[j]     = nullptr;
      }

      close_key_hole_(parent, left_index, parent_count - 1);
      remove_child_slot_(parent, left_index + 1, parent_count + 1);
      parent->count = static_cast<node_count_type>(parent_count - 1);
      free_node_(right);
    }
  }

  /** @brief Balances two surviving siblings after a 3->2 B* merge through the parent slot. */
  constexpr void balance_pair_(internal_node *parent, size_type left_index, erase_cursor *cursor, erase_key_pool *pool)
  {
    for (;;) {
      size_type const left_count  = static_cast<size_type>(parent->children[left_index]->count);
      size_type const right_count = static_cast<size_type>(parent->children[left_index + 1]->count);
      if (left_count > right_count + 1) {
        borrow_from_left_(parent, left_index + 1, cursor, pool);
        continue;
      }
      if (right_count > left_count + 1) {
        borrow_from_right_(parent, left_index, cursor, pool);
        continue;
      }
      return;
    }
  }

  /** @brief Repairs an underflowing or preemptively minimal child; reports whether the parent shrank. */
  [[nodiscard]] constexpr bool repair_underflow_(internal_node *parent, size_type child_index, erase_cursor *cursor,
                                                 erase_key_pool *pool = nullptr)
  {
    size_type const parent_count = static_cast<size_type>(parent->count);
    assert(parent_count > 0 && child_index <= parent_count);
    node_base *const target      = parent->children[child_index];
    size_type const target_count = static_cast<size_type>(target->count);
    bool const has_left          = child_index > 0;
    bool const has_right         = child_index < parent_count;
    size_type const left_count   = has_left ? static_cast<size_type>(parent->children[child_index - 1]->count) : 0;
    size_type const right_count  = has_right ? static_cast<size_type>(parent->children[child_index + 1]->count) : 0;
    bool const leaf_without_parent_key = !node_policy::values_in_internal_nodes && target->is_leaf();
    underflow_repair_plan const plan = plan_underflow_repair_(target_count, left_count, right_count,
                                                              has_left, has_right, leaf_without_parent_key);

    auto borrow = [&](bool from_left, size_type amount) constexpr {
      if (target->is_leaf()) {
        // Leaf borrows relocate through the shared bulk primitive; B+ trees
        // consume the keys staged by the matching erase plan.
        if (from_left) {
          borrow_leaf_many_from_left_(parent, child_index, amount, cursor, pool);
        } else {
          borrow_leaf_many_from_right_(parent, child_index, amount, cursor, pool);
        }
      } else {
        for (size_type i = 0; i < amount; ++i) {
          if (from_left) {
            borrow_from_left_(parent, child_index, cursor, pool);
          } else {
            borrow_from_right_(parent, child_index, cursor, pool);
          }
        }
      }
    };

    switch (plan.kind) {
    case underflow_repair_kind::borrow_left : {
      borrow(true, plan.amount);
      return false;
    }
    case underflow_repair_kind::borrow_right : {
      borrow(false, plan.amount);
      return false;
    }
    case underflow_repair_kind::merge_left : {
      merge_children_(parent, child_index - 1, cursor, pool);
      return true;
    }
    case underflow_repair_kind::merge_right : {
      merge_children_(parent, child_index, cursor, pool);
      return true;
    }
    case underflow_repair_kind::merge_balance : {
      merge_children_(parent, child_index - 1, cursor, pool);
      balance_pair_(parent, child_index - 1, cursor, pool);
      return true;
    }
    }
    assert(false && "btree: unknown underflow repair plan");
    return false;
  }

  // ---- Cursor helpers -------------------------------------------------------

  /** @brief Materializes a tracked in-order successor after all structural repairs have settled. */
  [[nodiscard]] constexpr location resolve_successor_cursor_(erase_cursor const &cursor) const noexcept
  {
    if (root_ == nullptr || cursor.node == nullptr) [[unlikely]] return { nullptr, 0, false };
    if (cursor.index < static_cast<size_type>(cursor.node->count)) [[likely]] {
      return { cursor.node, static_cast<node_count_type>(cursor.index), false };
    }
    if (cursor.node->is_leaf()) [[likely]] {
      if constexpr (node_policy::leaf_linked) {
        auto *const leaf = static_cast<leaf_node *>(cursor.node);
        if (leaf->next_leaf != nullptr) return { static_cast<node_base *>(leaf->next_leaf), 0, false };
        return { nullptr, 0, false };
      } else {
        for (node_base *n = cursor.node; n->parent != nullptr; n = n->parent) {
          auto *const parent  = static_cast<internal_node *>(n->parent);
          size_type const idx = static_cast<size_type>(n->position);
          if (idx < static_cast<size_type>(parent->count)) {
            return { parent, static_cast<node_count_type>(idx), false };
          }
        }
        return { nullptr, 0, false };
      }
    } else {
      if constexpr (node_policy::values_in_internal_nodes) {
        if (cursor.index == static_cast<size_type>(cursor.node->count)) {
          auto *const internal  = static_cast<internal_node *>(cursor.node);
          node_base *const leaf = node_policy::subtree_leftmost(node_policy::child_at(internal, cursor.index));
          return { leaf, 0, false };
        }
      }
      return { nullptr, 0, false };
    }
  }

  /** @brief Finishes bottom-up repairs from `start` and resolves an optional successor. */
  template <bool NeedSuccessor>
  constexpr location finish_bottom_up_repair_(node_base *start, erase_cursor cursor, erase_key_pool *pool)
  {
    erase_cursor *track = nullptr;
    if constexpr (NeedSuccessor) track = &cursor;
    node_base *current = start;
    while (current != root_ && static_cast<size_type>(current->count) < min_values_per_node) {
      auto *const parent  = static_cast<internal_node *>(current->parent);
      size_type const idx = static_cast<size_type>(current->position);
      bool const shrank   = repair_underflow_(parent, idx, track, pool);
      current             = parent;
      if (!shrank) break;
    }
    shrink_root_if_needed_();
    if constexpr (!NeedSuccessor) {
      return { nullptr, 0, false };
    } else {
      return resolve_successor_cursor_(cursor);
    }
  }

  // ---- Bottom-up erasure ----------------------------------------------------

  template <bool NeedSuccessor>
  constexpr location erase_bottom_up_leaf_at_(node_base *node, size_type position, erase_key_pool *pool)
  {
    erase_cursor cursor {};
    if constexpr (NeedSuccessor) {
      cursor.node  = node;
      cursor.index = position;
    }

    auto *const leaf = static_cast<leaf_node *>(node);
    erase_leaf_slot_(leaf, position, pool);
    return finish_bottom_up_repair_<NeedSuccessor>(node, cursor, pool);
  }

  template <bool NeedSuccessor>
  constexpr location erase_bottom_up_btree_internal_(node_base *node, size_type position)
  {
    assert(node_policy::values_in_internal_nodes && !node->is_leaf());
    auto *const internal  = static_cast<internal_node *>(node);
    node_base *const left = internal->children[position];

    auto *const predecessor_leaf = static_cast<leaf_node *>(node_policy::subtree_rightmost(left));
    assert(predecessor_leaf->count > 0);
    size_type const predecessor_pos = static_cast<size_type>(predecessor_leaf->count) - 1;

    erase_cursor cursor {};
    if constexpr (NeedSuccessor) {
      node_base *const successor_leaf = node_policy::subtree_leftmost(internal->children[position + 1]);
      cursor.node                     = successor_leaf;
      cursor.index                    = 0;
    }

    node_policy::destroy_value(alloc_, node, position);
    relocate_value_(node, position, predecessor_leaf, predecessor_pos);
    predecessor_leaf->count = static_cast<node_count_type>(predecessor_pos);
    --size_;
    return finish_bottom_up_repair_<NeedSuccessor>(predecessor_leaf, cursor, nullptr);
  }

  template <bool NeedSuccessor>
  constexpr location erase_bottom_up_at_(node_base *node, size_type position)
  {
    if constexpr (node_policy::values_in_internal_nodes) {
      if (!node->is_leaf()) return erase_bottom_up_btree_internal_<NeedSuccessor>(node, position);
      return erase_bottom_up_leaf_at_<NeedSuccessor>(node, position, nullptr);
    } else {
      assert(node->is_leaf());
      auto *const leaf          = static_cast<leaf_node *>(node);
      size_type const old_count = static_cast<size_type>(leaf->count);
      if (leaf == root_ || old_count - 1 >= min_values_per_node) [[likely]] {
        erase_cursor cursor {};
        if constexpr (NeedSuccessor) {
          cursor.node  = node;
          cursor.index = position;
        }
        if (position == 0 && old_count > 1) {
          stdex::optional<key_type> staged_min;
          staged_min.emplace(node_policy::key_at(leaf, 1));
          remove_value_at_(leaf, position);
          --size_;
          refresh_bplus_boundary_staged_(leaf, *staged_min);
        } else {
          remove_value_at_(leaf, position);
          --size_;
        }
        if (leaf == root_) shrink_root_if_needed_();
        if constexpr (NeedSuccessor) {
          return resolve_successor_cursor_(cursor);
        } else {
          return { nullptr, 0, false };
        }
      }
      erase_key_pool pool;
      plan_bottom_up_bplus_single_(node, position, pool);
      location const result = erase_bottom_up_leaf_at_<NeedSuccessor>(node, position, &pool);
      pool.assert_consumed();
      return result;
    }
  }

  /** @brief Counts elements in a B+ subtree, stopping once `limit` is exceeded. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  [[nodiscard]] constexpr size_type subtree_value_count_bounded_(node_base const *node, size_type limit) const noexcept
  {
    if (node->is_leaf()) return static_cast<size_type>(node->count);
    auto const *const internal = static_cast<internal_node const *>(node);
    size_type total            = 0;
    for (size_type i = 0; i <= static_cast<size_type>(internal->count); ++i) {
      node_base const *const child = node_policy::child_at(internal, i);
      if (child->is_leaf()) {
        size_type const c = static_cast<size_type>(child->count);
        if (c > limit - total) return limit + 1;
        total += c;
      } else {
        size_type const remaining = limit - total;
        size_type const c         = subtree_value_count_bounded_(child, remaining);
        if (c > remaining) return limit + 1;
        total += c;
      }
    }
    return total;
  }

  /** @brief Counts elements in a B-tree subtree, stopping once `limit` is exceeded. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_subtree_value_count_bounded_(node_base const *node, size_type limit) const noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    if (count > limit) return limit + 1;
    if (node->is_leaf()) return count;
    size_type total            = count;
    auto const *const internal = static_cast<internal_node const *>(node);
    for (size_type i = 0; i <= static_cast<size_type>(internal->count); ++i) {
      size_type const remaining = limit - total;
      size_type const c         = btree_subtree_value_count_bounded_(node_policy::child_at(internal, i), remaining);
      if (c > remaining) return limit + 1;
      total += c;
    }
    return total;
  }

  /** @brief Detaches and destroys a contiguous B+ child-subtree range, then repairs upward once. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr location excise_bplus_children_(internal_node *parent, size_type first_child, size_type last_child,
                                            size_type *removed_count = nullptr)
  {
    size_type const old_count    = static_cast<size_type>(parent->count);
    size_type const old_children = old_count + 1;
    assert(first_child <= last_child && last_child < old_children);
    // An internal node must retain at least one child.
    assert(!(first_child == 0 && last_child == old_count));

    size_type const removed_children = last_child - first_child + 1;
    node_base *const first_sub       = parent->children[first_child];
    node_base *const last_sub        = parent->children[last_child];
    auto *const first_leaf           = static_cast<leaf_node *>(node_policy::subtree_leftmost(first_sub));
    auto *const last_leaf            = static_cast<leaf_node *>(node_policy::subtree_rightmost(last_sub));
    leaf_node *const prev_leaf       = first_leaf->prev_leaf;
    leaf_node *const next_leaf       = last_leaf->next_leaf;

    // Copy before destroying keys so the new subtree minimum stays available
    // for an ancestor separator. This is the only throwing step.
    stdex::optional<key_type> staged_new_min;
    if (first_child == 0 && parent->parent != nullptr && old_count > 0 && first_leaf != leftmost_) {
      assert(last_child < old_count);
      staged_new_min.emplace(node_policy::key_at(parent, last_child));
    }

    size_type const key_first    = first_child == 0 ? 0 : first_child - 1;
    size_type const removed_keys = removed_children;
    assert(key_first + removed_keys <= old_count);
    for (size_type i = 0; i < removed_keys; ++i) {
      node_policy::destroy_key_raw(parent, key_first + i);
    }
    key_slot_type *const keys = key_slots_(parent);
    if constexpr (key_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        size_type const tail = old_count - key_first - removed_keys;
        if (tail != 0) byte_move_slots_(keys + key_first, keys + key_first + removed_keys, tail);
      } else {
        for (size_type i = key_first + removed_keys; i < old_count; ++i) {
          relocate_key_slots_(parent, i - removed_keys, parent, i);
        }
      }
    } else {
      for (size_type i = key_first + removed_keys; i < old_count; ++i) {
        relocate_key_slots_(parent, i - removed_keys, parent, i);
      }
    }

    size_type removed = 0;
    for (size_type k = first_child; k <= last_child; ++k) {
      removed += destroy_subtree_count_(parent->children[k]);
    }

    size_type const new_children = old_children - removed_children;
    for (size_type j = first_child; j < new_children; ++j) {
      node_base *const moved = parent->children[j + removed_children];
      parent->children[j]    = moved;
      assert(moved != nullptr);
      moved->parent   = parent;
      moved->position = static_cast<node_count_type>(j);
    }
    for (size_type j = new_children; j < old_children; ++j) parent->children[j] = nullptr;
    parent->count = static_cast<node_count_type>(old_count - removed_keys);
    assert(static_cast<size_type>(parent->count) + 1 == new_children);

    if (prev_leaf != nullptr) prev_leaf->next_leaf = next_leaf;
    if (next_leaf != nullptr) next_leaf->prev_leaf = prev_leaf;
    if (leftmost_ == first_leaf) leftmost_ = next_leaf != nullptr ? static_cast<node_base *>(next_leaf) : nullptr;
    if (rightmost_ == last_leaf) rightmost_ = prev_leaf != nullptr ? static_cast<node_base *>(prev_leaf) : nullptr;

    size_ -= removed;
    if (removed_count != nullptr) *removed_count = removed;
    if (staged_new_min.has_value()) {
      refresh_bplus_boundary_staged_(parent, *staged_new_min);
    }
    (void) finish_bottom_up_repair_<false>(parent, erase_cursor {}, nullptr);
    return next_leaf != nullptr ? location { static_cast<node_base *>(next_leaf), 0, false }
                                : location { nullptr, 0, false };
  }

  /** @brief Detaches and destroys one complete B+ child subtree, then repairs upward. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  constexpr location excise_bplus_subtree_(node_base *sub, size_type *removed_count = nullptr)
  {
    auto *const parent        = static_cast<internal_node *>(sub->parent);
    size_type const child_idx = static_cast<size_type>(sub->position);
    return excise_bplus_children_(parent, child_idx, child_idx, removed_count);
  }

  /** @brief Detaches B-tree `(child, value)` pairs, destroys them, and repairs upward once. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  constexpr location excise_btree_units_(internal_node *parent, size_type first_child, size_type last_child,
                                         size_type *removed_count = nullptr)
  {
    size_type const old_count    = static_cast<size_type>(parent->count);
    size_type const old_children = old_count + 1;
    assert(first_child <= last_child && last_child < old_count);

    size_type const unit_count = last_child - first_child + 1;
    node_base *const first_sub = parent->children[first_child];
    node_base *const last_sub  = parent->children[last_child];
    auto *const first_leaf     = static_cast<leaf_node *>(node_policy::subtree_leftmost(first_sub));
    auto *const last_leaf      = static_cast<leaf_node *>(node_policy::subtree_rightmost(last_sub));

    value_slot_type *const slots = node_policy::value_slots(parent);
    for (size_type i = first_child; i <= last_child; ++i) {
      node_policy::destroy_slot(alloc_, slots, i);
    }
    close_value_gap_n_raw_(parent, first_child, old_count, unit_count);
    parent->count = static_cast<node_count_type>(old_count - unit_count);

    size_type removed = unit_count;
    for (size_type k = first_child; k <= last_child; ++k) {
      removed += destroy_subtree_count_(parent->children[k]);
    }

    size_type const new_children = old_children - unit_count;
    for (size_type j = first_child; j < new_children; ++j) {
      node_base *const moved = parent->children[j + unit_count];
      parent->children[j]    = moved;
      assert(moved != nullptr);
      moved->parent   = parent;
      moved->position = static_cast<node_count_type>(j);
    }
    for (size_type j = new_children; j < old_children; ++j) parent->children[j] = nullptr;

    // The surviving right neighbour starts the continuation of the erased range.
    node_base *const continuation = parent->children[first_child];
    assert(continuation != nullptr);
    node_base *const next_leaf = node_policy::subtree_leftmost(continuation);

    if (leftmost_ == first_leaf) leftmost_ = next_leaf;
    if (rightmost_ == last_leaf) {
      rightmost_ = node_policy::subtree_rightmost(parent->children[static_cast<size_type>(parent->count)]);
    }

    size_ -= removed;
    if (removed_count != nullptr) *removed_count = removed;
    (void) finish_bottom_up_repair_<false>(parent, erase_cursor {}, nullptr);
    return { next_leaf, 0, false };
  }

  /** @brief Number of values in a B-tree subtree. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_subtree_value_count_(node_base const *node) const noexcept
  {
    size_type total = static_cast<size_type>(node->count);
    if (!node->is_leaf()) {
      auto const *const internal = static_cast<internal_node const *>(node);
      for (size_type j = 0; j <= static_cast<size_type>(internal->count); ++j) {
        total += btree_subtree_value_count_(node_policy::child_at(internal, j));
      }
    }
    return total;
  }

  /** @brief Values in a B-tree node subtree from its value slot `pos` through the end. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_tail_from_slot_(node_base const *node, size_type pos) const noexcept
  {
    size_type const count = static_cast<size_type>(node->count);
    assert(pos < count);
    size_type total = count - pos;
    if (!node->is_leaf()) {
      auto const *const internal = static_cast<internal_node const *>(node);
      for (size_type j = pos + 1; j <= count; ++j) {
        total += btree_subtree_value_count_(node_policy::child_at(internal, j));
      }
    }
    return total;
  }

  /** @brief Values in a B-tree node subtree before its value slot `pos`. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_head_to_slot_(node_base const *node, size_type pos) const noexcept
  {
    if (node->is_leaf()) {
      assert(pos < static_cast<size_type>(node->count));
      return pos;
    }
    size_type const count = static_cast<size_type>(node->count);
    assert(pos < count);
    (void) count;
    size_type total            = pos;
    auto const *const internal = static_cast<internal_node const *>(node);
    for (size_type j = 0; j <= pos; ++j) {
      total += btree_subtree_value_count_(node_policy::child_at(internal, j));
    }
    return total;
  }

  /** @brief Values in a B-tree internal-node subtree before child `child_index`. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_prefix_before_child_(node_base const *node, size_type child_index) const noexcept
  {
    assert(!node->is_leaf() && child_index <= static_cast<size_type>(node->count));
    size_type total            = child_index;
    auto const *const internal = static_cast<internal_node const *>(node);
    for (size_type j = 0; j < child_index; ++j) {
      total += btree_subtree_value_count_(node_policy::child_at(internal, j));
    }
    return total;
  }

  /** @brief Values in one B-tree node between two value positions. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_same_node_range_(node_base const *node, size_type first_pos, size_type last_pos) const noexcept
  {
    assert(first_pos <= last_pos && last_pos < static_cast<size_type>(node->count));
    if (node->is_leaf()) return last_pos - first_pos;
    size_type total            = last_pos - first_pos;
    auto const *const internal = static_cast<internal_node const *>(node);
    for (size_type j = first_pos + 1; j <= last_pos; ++j) {
      total += btree_subtree_value_count_(node_policy::child_at(internal, j));
    }
    return total;
  }

  /** @brief Values from one B-tree location to the end of the tree. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_count_to_end_(node_base const *node, size_type pos) const noexcept
  {
    size_type total = btree_tail_from_slot_(node, pos);
    while (node->parent != nullptr) {
      auto const *const parent  = static_cast<internal_node const *>(node->parent);
      size_type const child_pos = static_cast<size_type>(node->position);
      if (child_pos < static_cast<size_type>(parent->count)) {
        total += btree_tail_from_slot_(parent, child_pos);
      }
      node = parent;
    }
    return total;
  }

  /** @brief Values in the B-tree range `[first, last)`, where null `last` means end. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_range_distance_(location const &first, node_base const *last_node, size_type last_pos) const noexcept
  {
    assert(first.node != nullptr && static_cast<size_type>(first.position) < static_cast<size_type>(first.node->count));
    node_base const *const first_node = first.node;
    size_type const first_pos         = static_cast<size_type>(first.position);
    if (last_node == nullptr) return btree_count_to_end_(first_node, first_pos);
    assert(last_node == first_node || static_cast<size_type>(last_pos) < static_cast<size_type>(last_node->count));
    if (last_node == first_node) return btree_same_node_range_(first_node, first_pos, last_pos);

    std::array<node_base const *, insertion_height_capacity> path_a {};
    std::array<node_base const *, insertion_height_capacity> path_b {};
    size_type len_a = 0;
    for (node_base const *p = first_node; p != nullptr; p = p->parent) {
      assert(len_a < insertion_height_capacity);
      path_a[len_a++] = p;
    }
    size_type len_b = 0;
    for (node_base const *p = last_node; p != nullptr; p = p->parent) {
      assert(len_b < insertion_height_capacity);
      path_b[len_b++] = p;
    }
    std::ptrdiff_t ia    = static_cast<std::ptrdiff_t>(len_a) - 1;
    std::ptrdiff_t ib    = static_cast<std::ptrdiff_t>(len_b) - 1;
    node_base const *lca = nullptr;
    while (ia >= 0 && ib >= 0 && path_a[static_cast<size_type>(ia)] == path_b[static_cast<size_type>(ib)]) {
      lca = path_a[static_cast<size_type>(ia)];
      --ia;
      --ib;
    }
    assert(lca != nullptr);

    bool const first_at_lca = ia < 0;
    bool const last_at_lca  = ib < 0;
    size_type result        = 0;
    size_type first_child   = 0;
    size_type last_child    = 0;

    if (!first_at_lca) {
      node_base const *node = first_node;
      result += btree_tail_from_slot_(node, first_pos);
      while (node->parent != lca) {
        auto const *const parent = static_cast<internal_node const *>(node->parent);
        assert(parent != nullptr);
        size_type const child_pos = static_cast<size_type>(node->position);
        if (child_pos < static_cast<size_type>(parent->count)) {
          result += btree_tail_from_slot_(parent, child_pos);
        }
        node = parent;
      }
      first_child = static_cast<size_type>(node->position);
    }

    size_type head = 0;
    if (!last_at_lca) {
      node_base const *node = last_node;
      head                  = btree_head_to_slot_(node, last_pos);
      while (node->parent != lca) {
        auto const *const parent = static_cast<internal_node const *>(node->parent);
        assert(parent != nullptr);
        size_type const child_pos = static_cast<size_type>(node->position);
        if (child_pos > 0) head += btree_prefix_before_child_(parent, child_pos);
        node = parent;
      }
      last_child = static_cast<size_type>(node->position);
    }

    auto const *const lca_internal = static_cast<internal_node const *>(lca);
    if (!first_at_lca && !last_at_lca) {
      assert(first_child < last_child);
      size_type middle = last_child - first_child;
      for (size_type j = first_child + 1; j < last_child; ++j) {
        middle += btree_subtree_value_count_(node_policy::child_at(lca_internal, j));
      }
      result += middle + head;
    } else if (first_at_lca) {
      assert(!last_at_lca);
      size_type const first_value = first_pos;
      assert(first_value < last_child && first_value < static_cast<size_type>(lca->count));
      size_type middle = last_child - first_value;
      for (size_type j = first_value + 1; j < last_child; ++j) {
        middle += btree_subtree_value_count_(node_policy::child_at(lca_internal, j));
      }
      result = middle + head;
    } else {
      assert(last_at_lca);
      size_type const last_value = last_pos;
      assert(last_value >= first_child && last_value < static_cast<size_type>(lca->count));
      size_type middle = last_value - first_child;
      for (size_type j = first_child + 1; j <= last_value; ++j) {
        middle += btree_subtree_value_count_(node_policy::child_at(lca_internal, j));
      }
      result += middle;
    }
    return result;
  }

  /** @brief Values in the B+ leaf-chain range `[first, last)`, where null `last_node` means end. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  [[nodiscard]] constexpr size_type bplus_range_distance_(location const &first, node_base const *last_node, size_type last_pos) const noexcept
  {
    auto const *const first_leaf = static_cast<leaf_node const *>(first.node);
    size_type const first_pos    = static_cast<size_type>(first.position);
    assert(first.node != nullptr && first.node->is_leaf() && first_pos < static_cast<size_type>(first_leaf->count));
    if (last_node == first.node) return last_pos - first_pos;

    size_type total = static_cast<size_type>(first_leaf->count) - first_pos;
    for (auto const *leaf = first_leaf->next_leaf; leaf != nullptr; leaf = leaf->next_leaf) {
      if (leaf == last_node) {
        total += last_pos;
        return total;
      }
      total += static_cast<size_type>(leaf->count);
    }
    assert(last_node == nullptr);
    return total;
  }

  /** @brief Values in `[first, last)`, where null `last_node` means tree end. */
  [[nodiscard]] constexpr size_type range_distance_(location const &first, node_base const *last_node, size_type last_pos) const noexcept
  {
    if constexpr (node_policy::values_in_internal_nodes) {
      return btree_range_distance_(first, last_node, last_pos);
    } else {
      return bplus_range_distance_(first, last_node, last_pos);
    }
  }

  /** @brief Counts elements equivalent to `key` from a B+ lower-bound location along the leaf chain. */
  template <class K, bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  [[nodiscard]] constexpr size_type bplus_equal_count_from_(location const &first, K const &key) const noexcept
  {
    auto const *leaf = static_cast<leaf_node const *>(first.node);
    size_type pos    = static_cast<size_type>(first.position);
    size_type total  = 0;
    for (;;) {
      size_type const count = static_cast<size_type>(leaf->count);
      if (pos == 0 && key_less_(key, node_key_at_<true>(leaf, 0))) return total;
      assert(pos < count && !key_less_(key, node_key_at_<true>(leaf, pos)));
      if (!key_less_(key, node_key_at_<true>(leaf, count - 1))) {
        total += count - pos;
        auto const *const next = leaf->next_leaf;
        if (next == nullptr) return total;
        leaf = next;
        pos  = 0;
        continue;
      }
      size_type end = pos;
      if constexpr (use_linear_search) {
        while (end < count && !key_less_(key, node_key_at_<true>(leaf, end))) ++end;
      } else {
        size_type hi = count;
        while (end < hi) {
          size_type const mid = end + (hi - end) / 2;
          if (!key_less_(key, node_key_at_<true>(leaf, mid))) {
            end = mid + 1;
          } else {
            hi = mid;
          }
        }
      }
      total += end - pos;
      return total;
    }
  }

  /** @brief In-order successor of a located element in a B-tree. */
  template <bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr location btree_in_order_successor_(location const &loc) const noexcept
  {
    node_base const *node = loc.node;
    size_type const pos   = static_cast<size_type>(loc.position);
    if (!node->is_leaf()) {
      auto const *const internal = static_cast<internal_node const *>(node);
      node_base const *child     = node_policy::child_at(internal, pos + 1);
      while (!child->is_leaf()) {
        child = node_policy::child_at(static_cast<internal_node const *>(child), 0);
      }
      return { const_cast<node_base *>(child), 0, false };
    }
    if (pos + 1 < static_cast<size_type>(node->count)) {
      return { const_cast<node_base *>(node), static_cast<node_count_type>(pos + 1), false };
    }
    for (;;) {
      node_base const *const parent = node->parent;
      if (parent == nullptr) return { nullptr, 0, false };
      size_type const child_pos = static_cast<size_type>(node->position);
      if (child_pos < static_cast<size_type>(parent->count)) {
        return { const_cast<node_base *>(parent), static_cast<node_count_type>(child_pos), false };
      }
      node = parent;
    }
  }

  /** @brief Counts equivalent keys from a B-tree lower bound, using a short in-order scan before falling back. */
  template <class K, bool BTreeOnly = node_policy::values_in_internal_nodes>
  requires BTreeOnly
  [[nodiscard]] constexpr size_type btree_equal_count_from_(location const &first, K const &key) const noexcept
  {
    constexpr size_type scan_limit = 32;
    size_type total                = 1;
    location loc                   = btree_in_order_successor_(first);
    for (size_type step = 1; step < scan_limit && loc.node != nullptr; ++step) {
      assert(static_cast<size_type>(loc.position) < static_cast<size_type>(loc.node->count));
      if (key_less_(key, node_policy::key_at(loc.node, static_cast<size_type>(loc.position)))) return total;
      ++total;
      loc = btree_in_order_successor_(loc);
    }
    if (loc.node == nullptr) return total;
    location const last = upper_bound_loc_(key);
    return range_distance_(first, last.node, last.node != nullptr ? static_cast<size_type>(last.position) : 0);
  }

  /** @brief True when `ancestor` is `node` or one of its ancestors. */
  [[nodiscard]] static constexpr bool node_contains_(node_base const *ancestor, node_base const *node) noexcept
  {
    for (node_base const *probe = node; probe != nullptr; probe = probe->parent) {
      if (probe == ancestor) return true;
    }
    return false;
  }

  /** @brief Bottom-up erases `count` consecutive in-order elements, batching each leaf chunk. */
  constexpr location erase_range_bottom_up_(location cur, size_type count, node_base const *last_node = nullptr)
  {
    assert(cur.node != nullptr && count > 0 && count <= size_);
    bool last_may_have_moved = false;
    while (count != 0) {
      assert(cur.node != nullptr);
      if (cur.node->is_leaf()) {
        auto *const leaf = static_cast<leaf_node *>(cur.node);
        if constexpr (node_policy::leaf_linked) {
          if (cur.position == 0) [[likely]] {
            node_base *probe           = cur.node;
            node_base *candidate       = nullptr;
            size_type candidate_sz     = 0;
            bool candidate_count_known = false;
            while (probe->parent != nullptr) {
              if (last_node != nullptr && !last_may_have_moved) {
                if (node_contains_(probe, last_node)) break;
              } else {
                size_type const c = subtree_value_count_bounded_(probe, count);
                if (c > count) break;
                candidate_sz          = c;
                candidate_count_known = true;
              }
              candidate = probe;
              if (probe->position != 0) break;
              probe = probe->parent;
            }
            if (candidate != nullptr) {
              if (!candidate_count_known) {
                candidate_sz = subtree_value_count_bounded_(candidate, count);
              }
              // Batch adjacent complete siblings under the candidate's parent.
              // This removes several child subtrees and one parent repair even
              // when the parent is still non-minimal after the excision.
              if (candidate_sz < count && candidate->parent != nullptr) {
                auto *const parent            = static_cast<internal_node *>(candidate->parent);
                size_type const p             = static_cast<size_type>(candidate->position);
                size_type const parent_values = static_cast<size_type>(parent->count);
                size_type q                   = p;
                size_type batch_sz            = candidate_sz;
                size_type remaining           = count - batch_sz;
                while (q < parent_values && remaining != 0) {
                  size_type const next = q + 1;
                  if (p == 0 && next == parent_values) break;
                  size_type const c = subtree_value_count_bounded_(parent->children[next], remaining);
                  if (c > remaining) break;
                  batch_sz += c;
                  remaining -= c;
                  q = next;
                }
                if (q > p) {
                  size_type removed = 0;
                  cur               = excise_bplus_children_(parent, p, q, &removed);
                  assert(removed == batch_sz);
                  count -= removed;
                  continue;
                }
              }
              size_type removed = 0;
              cur               = excise_bplus_subtree_(candidate, &removed);
              assert(removed <= count);
              count -= removed;
              continue;
            }
          }
        } else if constexpr (node_policy::values_in_internal_nodes) {
          // A B-tree child subtree plus the parent value that follows it is a
          // contiguous in-order unit; batch whole units from one parent.
          if (cur.position == 0) {
            node_base *child           = cur.node;
            auto *parent               = static_cast<internal_node *>(child->parent);
            internal_node *best_parent = nullptr;
            size_type best_first       = 0;
            size_type best_last        = 0;
            size_type best_removed     = 0;
            size_type child_values     = static_cast<size_type>(child->count);
            while (parent != nullptr) {
              size_type const p             = static_cast<size_type>(child->position);
              size_type const parent_values = static_cast<size_type>(parent->count);
              if (p >= parent_values || count <= 1) break;
              size_type const limit = count - 1;
              if (child_values > limit) break;

              size_type q         = p;
              size_type removed   = child_values + 1;
              size_type remaining = count - removed;
              while (q + 1 < parent_values) {
                if (remaining <= 1) break;
                size_type const next_limit      = remaining - 1;
                node_base const *const next_sub = parent->children[q + 1];
                size_type const c               = next_sub->is_leaf()
                                                    ? static_cast<size_type>(next_sub->count)
                                                    : btree_subtree_value_count_bounded_(next_sub, next_limit);
                if (c > next_limit) break;
                size_type const need = c + 1;
                removed += need;
                remaining -= need;
                ++q;
              }
              best_parent  = parent;
              best_first   = p;
              best_last    = q;
              best_removed = removed;
              if (p != 0) break;
              if (q + 1 != parent_values) break;
              node_base *const next_child = static_cast<node_base *>(parent);
              if (next_child->parent == nullptr) break;
              // The prefix consumed every parent value, leaving only the last
              // child. Carry its count into the parent level so the same
              // nodes are not recounted for each ancestor candidate.
              if (removed >= limit) break;
              size_type const tail_limit  = limit - removed;
              node_base const *const tail = parent->children[parent_values];
              size_type const tail_values = tail->is_leaf()
                                              ? static_cast<size_type>(tail->count)
                                              : btree_subtree_value_count_bounded_(tail, tail_limit);
              if (tail_values > tail_limit) break;
              child_values = removed + tail_values;
              child        = next_child;
              parent       = static_cast<internal_node *>(next_child->parent);
            }
            if (best_parent != nullptr) {
              size_type removed = 0;
              cur               = excise_btree_units_(best_parent, best_first, best_last, &removed);
              assert(removed == best_removed);
              count -= removed;
              continue;
            }
          }
        }
        assert(static_cast<size_type>(cur.position) < static_cast<size_type>(cur.node->count));
        size_type const pos         = static_cast<size_type>(cur.position);
        size_type const in_leaf     = static_cast<size_type>(leaf->count) - pos;
        size_type const erase_count = count < in_leaf ? count : in_leaf;
        if constexpr (node_policy::values_in_internal_nodes) {
          cur = erase_bottom_up_leaf_range_<true>(leaf, pos, erase_count, nullptr);
        } else {
          erase_key_pool pool;
          plan_bottom_up_bplus_batch_(leaf, pos, erase_count, pool);
          cur = erase_bottom_up_leaf_range_<true>(leaf, pos, erase_count, &pool);
          pool.assert_consumed();
        }
        count -= erase_count;
        if (count != 0) last_may_have_moved = true;
      } else {
        assert(static_cast<size_type>(cur.position) < static_cast<size_type>(cur.node->count));
        if constexpr (node_policy::values_in_internal_nodes) {
          cur = erase_bottom_up_btree_internal_<true>(cur.node, static_cast<size_type>(cur.position));
          --count;
        } else {
          assert(false && "b+ tree range erase must address leaf values");
        }
      }
    }
    return cur;
  }

  // ---- Top-down erasure -----------------------------------------------------

  /** @brief Prebalances the extreme root-to-leaf path beneath `start`, returning its headroom-rich leaf. */
  [[nodiscard]] constexpr leaf_node *prepare_extreme_path_(node_base *start, bool rightmost)
  {
    assert(start != nullptr && static_cast<size_type>(start->count) > min_values_per_node);
    node_base *node = start;
    while (!node->is_leaf()) {
      auto *const internal = static_cast<internal_node *>(node);
      size_type idx        = rightmost ? static_cast<size_type>(internal->count) : 0;
      node_base *child     = internal->children[idx];
      if (static_cast<size_type>(child->count) == min_values_per_node) {
        (void) repair_underflow_(internal, idx, nullptr, nullptr);
        idx   = rightmost ? static_cast<size_type>(internal->count) : 0;
        child = internal->children[idx];
      }
      assert(static_cast<size_type>(child->count) > min_values_per_node);
      node = child;
    }
    assert(node->is_leaf());
    return static_cast<leaf_node *>(node);
  }

  template <bool NeedSuccessor>
  constexpr location erase_top_down_leaf_at_(node_base *node, size_type position, erase_key_pool *pool)
  {
    assert(node->is_leaf() && position < static_cast<size_type>(node->count));
    auto *const leaf = static_cast<leaf_node *>(node);
    erase_cursor cursor {};
    if constexpr (NeedSuccessor) {
      cursor.node  = node;
      cursor.index = position;
    }

    erase_leaf_slot_(leaf, position, pool);

    if (leaf == root_) {
      if (leaf->count == 0) [[unlikely]] {
        shrink_root_if_needed_();
      }
    } else {
      assert(static_cast<size_type>(leaf->count) >= min_values_per_node);
    }

    if constexpr (!NeedSuccessor) {
      return { nullptr, 0, false };
    } else {
      return resolve_successor_cursor_(cursor);
    }
  }

  template <bool NeedSuccessor>
  constexpr location erase_top_down_btree_internal_(node_base *node, size_type position)
  {
    assert(node_policy::values_in_internal_nodes && !node->is_leaf());
    node_base *current = node;
    size_type pos      = position;
    for (;;) {
      assert(current != nullptr && !current->is_leaf());
      auto *const internal = static_cast<internal_node *>(current);
      assert(pos < static_cast<size_type>(internal->count));
      node_base *const left  = internal->children[pos];
      node_base *const right = internal->children[pos + 1];

      if (static_cast<size_type>(left->count) > min_values_per_node) {
        leaf_node *const predecessor_leaf = prepare_extreme_path_(left, true);
        size_type const predecessor_pos   = static_cast<size_type>(predecessor_leaf->count) - 1;
        assert(static_cast<size_type>(predecessor_leaf->count) > min_values_per_node);
        node_policy::destroy_value(alloc_, current, pos);
        relocate_value_(current, pos, predecessor_leaf, predecessor_pos);
        predecessor_leaf->count = static_cast<node_count_type>(predecessor_pos);
        --size_;
        if constexpr (NeedSuccessor) {
          return { node_policy::subtree_leftmost(right), 0, false };
        } else {
          return { nullptr, 0, false };
        }
      }

      if (static_cast<size_type>(right->count) > min_values_per_node) {
        leaf_node *const successor_leaf = prepare_extreme_path_(right, false);
        size_type const old_count       = static_cast<size_type>(successor_leaf->count);
        assert(old_count > min_values_per_node);
        node_policy::destroy_value(alloc_, current, pos);
        relocate_value_(current, pos, successor_leaf, 0);
        if (old_count > 1) close_value_hole_(successor_leaf, 0, old_count - 1);
        successor_leaf->count = static_cast<node_count_type>(old_count - 1);
        --size_;
        if constexpr (NeedSuccessor) {
          return { current, static_cast<node_count_type>(pos), false };
        } else {
          return { nullptr, 0, false };
        }
      }

      // Both separating children are minimal: fold the target value into the
      // left child and continue erasing that element one level lower.
      erase_cursor target { current, pos };
      merge_children_(internal, pos, &target, nullptr);
      assert(target.node == left);
      if (current == root_) shrink_root_if_needed_();

      assert(target.node != nullptr && target.index < static_cast<size_type>(target.node->count));
      if (target.node->is_leaf()) {
        return erase_top_down_leaf_at_<NeedSuccessor>(target.node, target.index, nullptr);
      }
      current = target.node;
      pos     = target.index;
    }
  }

  template <bool NeedSuccessor>
  constexpr location erase_top_down_at_impl_(node_base *node, size_type position, erase_key_pool *pool)
  {
    assert(root_ != nullptr && node != nullptr && position < static_cast<size_type>(node->count));
    erase_cursor target { node, position };
    std::array<node_base *, insertion_height_capacity> up;
    auto rebuild_full = [&]() constexpr -> size_type {
      size_type count = 0;
      for (node_base *probe = target.node; probe != nullptr; probe = probe->parent) {
        assert(count < insertion_height_capacity);
        up[count++] = probe;
      }
      assert(count > 0 && up[count - 1] == root_);
      return count;
    };
    size_type up_size   = rebuild_full();
    size_type cur_index = up_size - 1;

    for (;;) {
      node_base *const current = up[cur_index];
      if (target.node == current) {
        if (current->is_leaf()) [[likely]]
          return erase_top_down_leaf_at_<NeedSuccessor>(current, target.index, pool);
        if constexpr (node_policy::values_in_internal_nodes) {
          return erase_top_down_btree_internal_<NeedSuccessor>(current, target.index);
        } else {
          assert(false && "b+ tree erase target must be a leaf");
          return { nullptr, 0, false };
        }
      }

      assert(!current->is_leaf() && cur_index > 0);
      auto *const internal   = static_cast<internal_node *>(current);
      node_base *const child = up[cur_index - 1];
      assert(child->parent == current);
      size_type const idx = static_cast<size_type>(child->position);
      assert(node_policy::child_at(internal, idx) == child);
      assert(static_cast<size_type>(child->count) >= min_values_per_node);
      if (static_cast<size_type>(child->count) > min_values_per_node) {
        cur_index -= 1;
        continue;
      }

      (void) repair_underflow_(internal, idx, &target, pool);
      if (current == root_ && internal->count == 0) [[unlikely]] {
        shrink_root_if_needed_();
        up_size   = rebuild_full();
        cur_index = up_size - 1;
        continue;
      }
      // Repair only rewrites `current`'s children, so refresh target's segment to it.
      size_type k = 0;
      for (node_base *probe = target.node;; probe = probe->parent) {
        assert(probe != nullptr && k < insertion_height_capacity);
        up[k] = probe;
        if (probe == current) break;
        ++k;
      }
      cur_index = k;
    }
  }

  /** @brief Whether a top-down B+ leaf erase needs the throwing-key preplan. */
  template <bool BPlusOnly = !node_policy::values_in_internal_nodes>
  requires BPlusOnly
  [[nodiscard]] constexpr bool bplus_top_down_erase_needs_plan_(leaf_node const *leaf, size_type position) const noexcept
  {
    assert(leaf != nullptr && leaf->is_leaf());
    return !(position != 0 && (leaf == root_ || static_cast<size_type>(leaf->count) > min_values_per_node));
  }

  template <bool NeedSuccessor>
  constexpr location erase_top_down_at_(node_base *node, size_type position)
  {
    if constexpr (!node_policy::values_in_internal_nodes) {
      assert(node != nullptr && node->is_leaf());
      auto *const leaf = static_cast<leaf_node *>(node);
      if (!bplus_top_down_erase_needs_plan_(leaf, position)) {
        return erase_top_down_at_impl_<NeedSuccessor>(node, position, nullptr);
      }
      erase_key_pool pool;
      plan_top_down_bplus_erase_(node, position, pool);
      location const result = erase_top_down_at_impl_<NeedSuccessor>(node, position, &pool);
      pool.assert_consumed();
      return result;
    } else {
      return erase_top_down_at_impl_<NeedSuccessor>(node, position, nullptr);
    }
  }

  /** @brief Stages every throwing B+ key copy for erasing one source slot. */
  constexpr void plan_merge_source_erase_(node_base *node, size_type position, erase_key_pool &pool)
  {
    if constexpr (!node_policy::values_in_internal_nodes) {
      assert(node != nullptr && node->is_leaf());
      if constexpr (rebalance_direction == btree_rebalance_direction::bottom_up) {
        plan_bottom_up_bplus_single_(node, position, pool);
      } else if constexpr (rebalance_direction == btree_rebalance_direction::top_down) {
        plan_top_down_bplus_erase_(node, position, pool);
      } else {
        static_assert(btree_detail::dependent_false_v<Traits>, "btree: unknown rebalance_direction");
      }
    } else {
      (void) node;
      (void) position;
      (void) pool;
    }
  }

  /** @brief Commits a source slot erase whose B+ key copies were preplanned. */
  template <bool NeedSuccessor>
  constexpr location erase_merge_source_commit_(node_base *node, size_type position, erase_key_pool &pool)
  {
    if constexpr (!node_policy::values_in_internal_nodes) {
      assert(node != nullptr && node->is_leaf());
      if constexpr (rebalance_direction == btree_rebalance_direction::bottom_up) {
        return erase_bottom_up_leaf_at_<NeedSuccessor>(node, position, &pool);
      } else if constexpr (rebalance_direction == btree_rebalance_direction::top_down) {
        return erase_top_down_at_impl_<NeedSuccessor>(node, position, &pool);
      } else {
        static_assert(btree_detail::dependent_false_v<Traits>, "btree: unknown rebalance_direction");
      }
    } else {
      (void) pool;
      return erase_at_<NeedSuccessor>(node, position);
    }
  }

  template <bool NeedSuccessor>
  constexpr location erase_at_(node_base *node, size_type position)
  {
    assert(node != nullptr && position < static_cast<size_type>(node->count));
    if constexpr (erase_underflow_action != btree_erase_underflow_action::borrow_or_merge &&
                  erase_underflow_action != btree_erase_underflow_action::redistribute_then_merge) {
      static_assert(btree_detail::dependent_false_v<Traits>, "btree: unknown erase_underflow_action");
    } else if constexpr (rebalance_direction == btree_rebalance_direction::bottom_up) {
      return erase_bottom_up_at_<NeedSuccessor>(node, position);
    } else if constexpr (rebalance_direction == btree_rebalance_direction::top_down) {
      return erase_top_down_at_<NeedSuccessor>(node, position);
    } else {
      static_assert(btree_detail::dependent_false_v<Traits>, "btree: unknown rebalance_direction");
    }
  }

  template <class K>
  constexpr size_type erase_key_(K const &key)
  {
    location const first = lower_bound_loc_(key);
    if (first.node == nullptr || !first.found) return 0;
    if constexpr (!is_multi) {
      (void) erase_at_<false>(first.node, static_cast<size_type>(first.position));
      return 1;
    } else {
      size_type count;
      if constexpr (node_policy::values_in_internal_nodes) {
        count = btree_equal_count_from_(first, key);
      } else {
        count = bplus_equal_count_from_(first, key);
      }
      if (count == 1) {
        (void) erase_at_<false>(first.node, static_cast<size_type>(first.position));
        return 1;
      }
      if (count == size_) [[unlikely]] {
        clear();
      } else {
        // Multi-key erase(key) erases a contiguous equivalent-key range; use
        // the same batched path as range erasure.
        (void) erase_range_bottom_up_(first, count);
      }
      return count;
    }
  }

  struct extract_result
  {
    node_type node;
    location next;
  };

  /** @brief Detaches one element into an allocator-matched node handle. */
  template <bool NeedSuccessor>
  [[nodiscard]] constexpr extract_result extract_at_(node_base *node, size_type position)
  {
    assert(node != nullptr && position < static_cast<size_type>(node->count));
    node_type result { alloc_ };
    location next { nullptr, 0, false };

    // All throwing B+ key staging happens before the value is moved out, so
    // the erase after this point cannot leave a moved-from slot behind.
    auto construct_result = [&]() constexpr {
      value_type &source = node_policy::value_at(node, position);
      if constexpr (std::is_nothrow_move_constructible_v<value_type>) {
        (void) result.construct_value_(std::move(source));
      } else {
        (void) result.construct_value_(std::as_const(source));
      }
    };

    if constexpr (!node_policy::values_in_internal_nodes) {
      assert(node->is_leaf());
      auto *const leaf = static_cast<leaf_node *>(node);
      if constexpr (rebalance_direction == btree_rebalance_direction::bottom_up) {
        erase_key_pool pool;
        plan_bottom_up_bplus_single_(leaf, position, pool);
        construct_result();
        next = erase_bottom_up_leaf_at_<NeedSuccessor>(leaf, position, &pool);
        pool.assert_consumed();
      } else if (!bplus_top_down_erase_needs_plan_(leaf, position)) {
        construct_result();
        next = erase_top_down_at_impl_<NeedSuccessor>(leaf, position, nullptr);
      } else {
        erase_key_pool pool;
        plan_top_down_bplus_erase_(leaf, position, pool);
        construct_result();
        next = erase_top_down_at_impl_<NeedSuccessor>(leaf, position, &pool);
        pool.assert_consumed();
      }
    } else if constexpr (rebalance_direction == btree_rebalance_direction::bottom_up) {
      construct_result();
      if (node->is_leaf()) {
        next = erase_bottom_up_leaf_at_<NeedSuccessor>(node, position, nullptr);
      } else {
        next = erase_bottom_up_btree_internal_<NeedSuccessor>(node, position);
      }
    } else {
      construct_result();
      next = erase_top_down_at_impl_<NeedSuccessor>(node, position, nullptr);
    }
    return { std::move(result), next };
  }

  template <class K>
  [[nodiscard]] constexpr node_type extract_key_(K const &key)
  {
    location const loc = lower_bound_loc_(key);
    if (loc.node == nullptr || !loc.found) return node_type {};
    auto result = extract_at_<false>(loc.node, static_cast<size_type>(loc.position));
    return std::move(result.node);
  }

  [[nodiscard]] constexpr node_insert_result_type insert_node_(node_type &&node)
  {
    assert(!node.empty());
    assert(allocators_equal_(alloc_, node.alloc_));
    key_type const &key = traits_type::key_of(node.value());
    if constexpr (is_multi) {
      iterator const inserted = insert_with_key_(key, node_value_source { node.value() });
      node.clear_();
      return inserted;
    } else {
      auto inserted = insert_with_key_(key, node_value_source { node.value() });
      if (inserted.second) {
        node.clear_();
        return { inserted.first, true, node_type {} };
      }
      return { inserted.first, false, std::move(node) };
    }
  }

  /** @brief Destroys selected leaf slots and compacts survivors without changing ordering. */
  constexpr void compact_leaf_after_erase_if_(leaf_node *leaf, std::array<bool, max_values_per_node> const &remove,
                                              size_type old_count, size_type survivors) noexcept
  {
    value_slot_type *const slots = node_policy::value_slots(leaf);
    for (size_type i = 0; i < old_count; ++i) {
      if (remove[i]) node_policy::destroy_slot(alloc_, slots, i);
    }
    if constexpr (value_slot_byte_relocatable) {
      if (!std::is_constant_evaluated()) {
        size_type write = 0;
        size_type read  = 0;
        while (read < old_count) {
          while (read < old_count && remove[read]) ++read;
          size_type const run_start = read;
          while (read < old_count && !remove[read]) ++read;
          size_type const run_len = read - run_start;
          if (run_len != 0 && write != run_start) {
            byte_move_slots_(slots + write, slots + run_start, run_len);
          }
          write += run_len;
        }
        assert(write == survivors);
        leaf->count = static_cast<node_count_type>(survivors);
        return;
      }
    }
    size_type write = 0;
    for (size_type read = 0; read < old_count; ++read) {
      if (remove[read]) continue;
      if (write != read) relocate_value_slots_(slots, write, slots, read);
      ++write;
    }
    assert(write == survivors);
    leaf->count = static_cast<node_count_type>(survivors);
  }

  template <class Pred>
  constexpr size_type erase_if_impl_(Pred &pred)
  {
    if (root_ == nullptr) return 0;

    using value_reference = std::conditional_t<traits_type::is_map,
                                               typename traits_type::reference,
                                               typename traits_type::const_reference>;
    auto value_at_ref     = [&](node_base *node, size_type index) constexpr -> value_reference {
      return traits_type::to_reference(node_policy::value_at(node, index));
    };

    size_type removed_total = 0;
    iterator it             = begin();
    while (it != end()) {
      node_base *const node = it.node_;
      size_type const start = static_cast<size_type>(it.position_);
      if (!node->is_leaf()) {
        assert(node_policy::values_in_internal_nodes);
        if (pred(value_at_ref(node, start))) {
          it = make_iter_(erase_at_<true>(node, start));
          ++removed_total;
        } else {
          ++it;
        }
        continue;
      }

      auto *const leaf          = static_cast<leaf_node *>(node);
      size_type const old_count = static_cast<size_type>(leaf->count);
      assert(start < old_count);
      std::array<bool, max_values_per_node> remove {};
      size_type removed = 0;
      for (size_type i = start; i < old_count; ++i) {
        if (pred(value_at_ref(leaf, i))) {
          remove[i] = true;
          ++removed;
        }
      }
      if (removed == 0) {
        erase_cursor const cursor { node, old_count };
        it = make_iter_(resolve_successor_cursor_(cursor));
        continue;
      }

      size_type const survivors = old_count - removed;
      stdex::optional<key_type> staged_new_min;
      if constexpr (node_policy::leaf_linked) {
        if (leaf != leftmost_ && remove[0] && survivors > 0) {
          size_type first_survivor = 0;
          while (remove[first_survivor]) ++first_survivor;
          staged_new_min.emplace(node_policy::key_at(leaf, first_survivor));
        }
      }

      erase_key_pool pool;
      if constexpr (node_policy::leaf_linked) {
        if (leaf != root_ && survivors < min_values_per_node) {
          sim_node target_model {};
          target_model.real  = leaf;
          target_model.count = survivors;
          size_type write    = 0;
          for (size_type i = 0; i < old_count; ++i) {
            if (!remove[i]) target_model.keys[write++] = std::addressof(node_policy::key_at(leaf, i));
          }
          plan_bottom_up_bplus_repair_(leaf, survivors, target_model, pool);
        }
      }

      compact_leaf_after_erase_if_(leaf, remove, old_count, survivors);
      if constexpr (node_policy::leaf_linked) {
        if (staged_new_min.has_value()) refresh_bplus_boundary_staged_(leaf, *staged_new_min);
      }
      size_ -= removed;
      removed_total += removed;

      if (leaf == root_) {
        shrink_root_if_needed_();
        break;
      }
      erase_cursor const cursor { leaf, survivors };
      location const next = finish_bottom_up_repair_<true>(leaf, cursor, &pool);
      if constexpr (node_policy::leaf_linked) pool.assert_consumed();
      it = make_iter_(next);
    }
    return removed_total;
  }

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
  return container.erase_if_impl_(pred);
}
} // namespace stdex
