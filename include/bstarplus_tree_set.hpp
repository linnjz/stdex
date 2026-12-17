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

#include <concepts>         // std::input_iterator
#include <functional>       // std::less
#include <initializer_list> // std::initializer_list
#include <iterator>         // std::input_iterator, std::iter_value_t
#include <memory>           // std::allocator
#include <ranges>           // std::ranges::input_range
#include <type_traits>      // std::is_object_v, std::is_same_v
#include <utility>          // std::pair
#include <version>          // __cpp_lib_containers_ranges

#include "containers_detail/container_compatible_range.hpp"
#include "containers_detail/hash_traits.hpp"
#include "btree.hpp"

namespace stdex
{
/**
 * @brief Ordered set backed by the B*+ tree node layout.
 *
 * @details
 * `N` is a B-tree-specific extension inserted before the comparator so the
 * standard prefix `bstarplus_tree_set<Key>` still works positionally; write
 * `bstarplus_tree_set<Key, N, Compare, Allocator>` when selecting a fanout
 * explicitly. Values live only in linked leaves; internal nodes hold separator
 * keys plus child pointers. B*+ balancing redistributes an overflowing child
 * with a sibling before splitting (2 -> 3) and redistributes with siblings
 * before merging on underflow.
 *
 * A set has no `mapped_type`, no `operator[]`, and no `at`. Those members are
 * deliberately absent from the common engine and are added only by the map
 * facades.
 *
 * A `std::format_kind` specialization is provided when the standard library
 * supports range formatting.
 *
 * @par Iterator and reference invalidation
 * Insertion may invalidate iterators and references to elements that are
 * relocated inside their node (the shifted suffix of the target node, the
 * nodes participating in a split, and `end()` when a split replaces the
 * rightmost leaf); erasure similarly invalidates elements relocated by slot
 * compaction or by a borrow/merge and updates `end()` when the rightmost leaf
 * is merged away. All other elements' iterators and references stay valid.
 *
 * @tparam KeyType   Key and element type.
 * @tparam N         Maximum fanout; must be even and >= 4. The default is
 *                   derived from a 256-byte budget covering the larger of the
 *                   leaf layout (values plus sibling links) and the internal
 *                   separator/child layout.
 * @tparam Compare   Key comparator.
 * @tparam Allocator Allocator; its value_type must be `KeyType`.
 */
template <class KeyType, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<KeyType>>,
          class Compare = std::less<KeyType>, class Allocator = std::allocator<KeyType>>
class bstarplus_tree_set
    : public btree<bstarplus_tree_set_traits<KeyType>, N, Compare, Allocator>
{
  using traits = bstarplus_tree_set_traits<KeyType>;
  using base   = btree<traits, N, Compare, Allocator>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_same_v<typename std::allocator_traits<Allocator>::value_type, typename base::value_type>,
                "allocator value_type must match the container value_type");

  static_assert(N >= 4 && N % 2 == 0, "fanout N must be even and at least 4 for a B*+ tree");

public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  // Re-exposed from `btree`; the contracts live on the base class.
  using typename base::allocator_type;
  using typename base::const_iterator;
  using typename base::const_pointer;
  using typename base::const_reference;
  using typename base::const_reverse_iterator;
  using typename base::difference_type;
  using typename base::extract_and_get_next_return_type;
  using typename base::insert_return_type;
  using typename base::iterator;
  using typename base::key_compare;
  using typename base::key_type;
  using typename base::node_type;
  using typename base::pointer;
  using typename base::reference;
  using typename base::reverse_iterator;
  using typename base::size_type;
  using typename base::value_compare;
  using typename base::value_type;

  // Constructors forward to the engine; the derived class adds no data members.
  constexpr bstarplus_tree_set()                                       = default;
  constexpr ~bstarplus_tree_set()                                      = default;
  constexpr bstarplus_tree_set &operator= (bstarplus_tree_set const &) = default;
  constexpr bstarplus_tree_set &operator= (bstarplus_tree_set &&)      = default;
  constexpr bstarplus_tree_set(bstarplus_tree_set &&)                  = default;
  constexpr bstarplus_tree_set(bstarplus_tree_set const &other)
      : base { other, std::allocator_traits<allocator_type>::select_on_container_copy_construction(other.get_allocator()) }
  {
  }

  constexpr explicit bstarplus_tree_set(allocator_type const &alloc)
      : base { alloc }
  {
  }

  constexpr bstarplus_tree_set(bstarplus_tree_set const &other, allocator_type const &alloc)
      : base { other, alloc }
  {
  }

  constexpr bstarplus_tree_set(bstarplus_tree_set &&other, allocator_type const &alloc)
      : base { std::move(other), alloc }
  {
  }

  constexpr explicit bstarplus_tree_set(key_compare const &comp)
      : base { comp, allocator_type {} }
  {
  }

  constexpr explicit bstarplus_tree_set(key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_set(InputIt first, InputIt last)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_set(InputIt first, InputIt last, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_set(InputIt first, InputIt last, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_set(InputIt first, InputIt last, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(first, last);
  }

  constexpr bstarplus_tree_set(std::initializer_list<value_type> ilist)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_set(std::initializer_list<value_type> ilist, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_set(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_set(std::initializer_list<value_type> ilist, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_set(std::from_range_t, Rng &&rng)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_set(std::from_range_t, Rng &&rng, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_set(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_set(std::from_range_t, Rng &&rng, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }
#endif

  constexpr bstarplus_tree_set &operator= (std::initializer_list<value_type> ilist)
  {
    this->clear();
    this->insert(ilist.begin(), ilist.end());
    return *this;
  }

  // Re-expose the engine half of the standard surface.
  using base::begin;
  using base::cbegin;
  using base::cend;
  using base::clear;
  using base::contains;
  using base::count;
  using base::crbegin;
  using base::crend;
  using base::emplace;
  using base::emplace_hint;
  using base::empty;
  using base::end;
  using base::equal_range;
  using base::erase;
  using base::extract;
  using base::extract_and_get_next;
  using base::find;
  using base::get_allocator;
  using base::insert;
#ifdef __cpp_lib_containers_ranges
  using base::insert_range;
#endif
  using base::key_comp;
  using base::lower_bound;
  using base::max_size;
  using base::merge;
  using base::rbegin;
  using base::rend;
  using base::size;
  using base::swap;
  using base::upper_bound;
  using base::value_comp;
};

/**
 * @brief Ordered multiset backed by the B*+ tree node layout.
 *
 * @details
 * Shares @ref bstarplus_tree_set's engine and value model, but equivalent keys may
 * repeat. Insertions append after the existing equivalent range so insertion
 * order among equivalent elements is preserved; `insert` and `emplace` return
 * an `iterator`, `erase(key)` removes the whole equivalent range, and
 * `count(key)` reports its size.
 *
 * @tparam KeyType   Key and element type.
 * @tparam N         Maximum fanout; must be even and >= 4.
 * @tparam Compare   Key comparator.
 * @tparam Allocator Allocator; its value_type must be `KeyType`.
 */
template <class KeyType, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<KeyType>>,
          class Compare = std::less<KeyType>, class Allocator = std::allocator<KeyType>>
class bstarplus_tree_multiset
    : public btree<bstarplus_tree_multiset_traits<KeyType>, N, Compare, Allocator>
{
  using traits = bstarplus_tree_multiset_traits<KeyType>;
  using base   = btree<traits, N, Compare, Allocator>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_same_v<typename std::allocator_traits<Allocator>::value_type, typename base::value_type>,
                "allocator value_type must match the container value_type");

  static_assert(N >= 4 && N % 2 == 0, "fanout N must be even and at least 4 for a B*+ tree");

public:
  // Re-exposed from `btree`; the contracts live on the base class.
  using typename base::allocator_type;
  using typename base::const_iterator;
  using typename base::const_pointer;
  using typename base::const_reference;
  using typename base::const_reverse_iterator;
  using typename base::difference_type;
  using typename base::extract_and_get_next_return_type;
  using typename base::insert_return_type;
  using typename base::iterator;
  using typename base::key_compare;
  using typename base::key_type;
  using typename base::node_type;
  using typename base::pointer;
  using typename base::reference;
  using typename base::reverse_iterator;
  using typename base::size_type;
  using typename base::value_compare;
  using typename base::value_type;

  constexpr bstarplus_tree_multiset()                                            = default;
  constexpr ~bstarplus_tree_multiset()                                           = default;
  constexpr bstarplus_tree_multiset &operator= (bstarplus_tree_multiset const &) = default;
  constexpr bstarplus_tree_multiset &operator= (bstarplus_tree_multiset &&)      = default;
  constexpr bstarplus_tree_multiset(bstarplus_tree_multiset &&)                  = default;
  constexpr bstarplus_tree_multiset(bstarplus_tree_multiset const &other)
      : base { other, std::allocator_traits<allocator_type>::select_on_container_copy_construction(other.get_allocator()) }
  {
  }

  constexpr explicit bstarplus_tree_multiset(allocator_type const &alloc)
      : base { alloc }
  {
  }

  constexpr bstarplus_tree_multiset(bstarplus_tree_multiset const &other, allocator_type const &alloc)
      : base { other, alloc }
  {
  }

  constexpr bstarplus_tree_multiset(bstarplus_tree_multiset &&other, allocator_type const &alloc)
      : base { std::move(other), alloc }
  {
  }

  constexpr explicit bstarplus_tree_multiset(key_compare const &comp)
      : base { comp, allocator_type {} }
  {
  }

  constexpr explicit bstarplus_tree_multiset(key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multiset(InputIt first, InputIt last)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multiset(InputIt first, InputIt last, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multiset(InputIt first, InputIt last, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multiset(InputIt first, InputIt last, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(first, last);
  }

  constexpr bstarplus_tree_multiset(std::initializer_list<value_type> ilist)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_multiset(std::initializer_list<value_type> ilist, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_multiset(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_multiset(std::initializer_list<value_type> ilist, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multiset(std::from_range_t, Rng &&rng)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multiset(std::from_range_t, Rng &&rng, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multiset(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multiset(std::from_range_t, Rng &&rng, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }
#endif

  constexpr bstarplus_tree_multiset &operator= (std::initializer_list<value_type> ilist)
  {
    this->clear();
    this->insert(ilist.begin(), ilist.end());
    return *this;
  }

  // Re-expose the engine half of the standard surface.
  using base::begin;
  using base::cbegin;
  using base::cend;
  using base::clear;
  using base::contains;
  using base::count;
  using base::crbegin;
  using base::crend;
  using base::emplace;
  using base::emplace_hint;
  using base::empty;
  using base::end;
  using base::equal_range;
  using base::erase;
  using base::extract;
  using base::extract_and_get_next;
  using base::find;
  using base::get_allocator;
  using base::insert;
#ifdef __cpp_lib_containers_ranges
  using base::insert_range;
#endif
  using base::key_comp;
  using base::lower_bound;
  using base::max_size;
  using base::merge;
  using base::rbegin;
  using base::rend;
  using base::size;
  using base::swap;
  using base::upper_bound;
  using base::value_comp;
};

// -----------------------------------------------------------------------------
// Deduction guides
//
// Each guide deduces Key/Compare/Allocator and lets the class default compute
// N from the leaf/internal node budget.
// -----------------------------------------------------------------------------

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<std::iter_value_t<InputIt>>>,
          class Compare = std::less<std::iter_value_t<InputIt>>, class Alloc = std::allocator<std::iter_value_t<InputIt>>>
requires std::input_iterator<InputIt> && (!containers_detail::is_allocator<Compare>) && containers_detail::is_allocator<Alloc>
bstarplus_tree_set(InputIt, InputIt, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_set<std::iter_value_t<InputIt>, N, Compare, Alloc>;

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<std::iter_value_t<InputIt>>>, class Alloc>
requires std::input_iterator<InputIt> && containers_detail::is_allocator<Alloc>
bstarplus_tree_set(InputIt, InputIt, Alloc)
    -> bstarplus_tree_set<std::iter_value_t<InputIt>, N, std::less<std::iter_value_t<InputIt>>, Alloc>;

template <class Key, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<Key>>,
          class Compare = std::less<Key>, class Alloc = std::allocator<Key>>
requires (!containers_detail::is_allocator<Compare>) && containers_detail::is_allocator<Alloc>
bstarplus_tree_set(std::initializer_list<Key>, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_set<Key, N, Compare, Alloc>;

template <class Key, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<Key>>, class Alloc>
requires containers_detail::is_allocator<Alloc>
bstarplus_tree_set(std::initializer_list<Key>, Alloc)
    -> bstarplus_tree_set<Key, N, std::less<Key>, Alloc>;

#ifdef __cpp_lib_containers_ranges
template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<std::ranges::range_value_t<Rng>>>,
          class Compare = std::less<std::ranges::range_value_t<Rng>>, class Alloc = std::allocator<std::ranges::range_value_t<Rng>>>
requires (!containers_detail::is_allocator<Compare>) && containers_detail::is_allocator<Alloc>
bstarplus_tree_set(std::from_range_t, Rng &&, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_set<std::ranges::range_value_t<Rng>, N, Compare, Alloc>;

template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_set_traits<std::ranges::range_value_t<Rng>>>, class Alloc>
requires containers_detail::is_allocator<Alloc>
bstarplus_tree_set(std::from_range_t, Rng &&, Alloc)
    -> bstarplus_tree_set<std::ranges::range_value_t<Rng>, N, std::less<std::ranges::range_value_t<Rng>>, Alloc>;
#endif

// -----------------------------------------------------------------------------
// Deduction guides: bstarplus_tree_multiset
// -----------------------------------------------------------------------------

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<std::iter_value_t<InputIt>>>,
          class Compare = std::less<std::iter_value_t<InputIt>>, class Alloc = std::allocator<std::iter_value_t<InputIt>>>
requires std::input_iterator<InputIt> && (!containers_detail::is_allocator<Compare>) && containers_detail::is_allocator<Alloc>
bstarplus_tree_multiset(InputIt, InputIt, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_multiset<std::iter_value_t<InputIt>, N, Compare, Alloc>;

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<std::iter_value_t<InputIt>>>, class Alloc>
requires std::input_iterator<InputIt> && containers_detail::is_allocator<Alloc>
bstarplus_tree_multiset(InputIt, InputIt, Alloc)
    -> bstarplus_tree_multiset<std::iter_value_t<InputIt>, N, std::less<std::iter_value_t<InputIt>>, Alloc>;

template <class Key, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<Key>>,
          class Compare = std::less<Key>, class Alloc = std::allocator<Key>>
requires (!containers_detail::is_allocator<Compare>) && containers_detail::is_allocator<Alloc>
bstarplus_tree_multiset(std::initializer_list<Key>, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_multiset<Key, N, Compare, Alloc>;

template <class Key, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<Key>>, class Alloc>
requires containers_detail::is_allocator<Alloc>
bstarplus_tree_multiset(std::initializer_list<Key>, Alloc)
    -> bstarplus_tree_multiset<Key, N, std::less<Key>, Alloc>;

#ifdef __cpp_lib_containers_ranges
template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<std::ranges::range_value_t<Rng>>>,
          class Compare = std::less<std::ranges::range_value_t<Rng>>, class Alloc = std::allocator<std::ranges::range_value_t<Rng>>>
requires (!containers_detail::is_allocator<Compare>) && containers_detail::is_allocator<Alloc>
bstarplus_tree_multiset(std::from_range_t, Rng &&, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_multiset<std::ranges::range_value_t<Rng>, N, Compare, Alloc>;

template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_multiset_traits<std::ranges::range_value_t<Rng>>>, class Alloc>
requires containers_detail::is_allocator<Alloc>
bstarplus_tree_multiset(std::from_range_t, Rng &&, Alloc)
    -> bstarplus_tree_multiset<std::ranges::range_value_t<Rng>, N, std::less<std::ranges::range_value_t<Rng>>, Alloc>;
#endif

// -----------------------------------------------------------------------------
// Non-member functions
//
// operator==, operator<=>, swap, and erase_if are namespace-scope templates in
// btree.hpp. They accept a `btree` parameter, and a `bstarplus_tree_set` argument is
// deduced through its unique base class.
// -----------------------------------------------------------------------------

} // namespace stdex

#include <memory_resource>

// -----------------------------------------------------------------------------
// PMR aliases
// -----------------------------------------------------------------------------

namespace stdex::pmr
{
template <class Key, std::size_t N = stdex::btree_default_fanout<stdex::bstarplus_tree_set_traits<Key>>,
          class Compare = std::less<Key>>
using bstarplus_tree_set = stdex::bstarplus_tree_set<Key, N, Compare, std::pmr::polymorphic_allocator<Key>>;

template <class Key, std::size_t N = stdex::btree_default_fanout<stdex::bstarplus_tree_multiset_traits<Key>>,
          class Compare = std::less<Key>>
using bstarplus_tree_multiset = stdex::bstarplus_tree_multiset<Key, N, Compare, std::pmr::polymorphic_allocator<Key>>;
} // namespace stdex::pmr

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

// -----------------------------------------------------------------------------
// std::format_kind Specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class Key, std::size_t N, class Compare, class Alloc>
inline constexpr range_format format_kind<stdex::bstarplus_tree_set<Key, N, Compare, Alloc>> = range_format::set;

template <class Key, std::size_t N, class Compare, class Alloc>
inline constexpr range_format format_kind<stdex::bstarplus_tree_multiset<Key, N, Compare, Alloc>> = range_format::set;
} // namespace std
#endif
