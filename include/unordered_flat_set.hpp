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

#include <version>

#include "unordered_flat_detail/ufset_traits.hpp" // ufset_traits
#include "unordered_flat_detail/hash_table.hpp"   // hash_table, guide_*
#include "hash.hpp"                               // stdex::hash

namespace stdex
{
/**
 * @brief Flat hash set with optional inline storage and average O(1) lookup.
 *
 * @details
 * Keys are stored in one contiguous array; a separate array of 15-slot groups
 * stores the fingerprint and occupancy bits used to skip empty slots.
 * Insertion past `N` moves the table to a heap block; `reset` clears the table
 * and moves it back when `N != 0`.
 *
 * The interface is `std::unordered_set` plus `reset`, `capacity`,
 * `inline_capacity`, `is_heap`, and `is_stack`. `const_view` and `freeze`
 * expose a pointer-only read-only view for statically stored tables.
 *
 * @tparam KeyType Key type; must be an object type.
 * @tparam N Inline element count; `0` disables inline storage. Other values
 *         must equal `groups * 15 - 1` (29, 59, 119, ...), matching the
 *         group-of-15 layout.
 * @tparam Hasher Hash function type.
 * @tparam KeyEqual Key equality type.
 * @tparam Allocator Allocator type; rebound to `KeyType`.
 *
 * @par Complexity
 * Lookup, insertion, and erase are average O(1); the worst case is O(n) when
 * every key lands in one group.
 *
 * @warning Insertion and `rehash` may move elements, invalidating all
 * iterators and references when the table grows. Erase invalidates only the
 * erased element. `clear` and `reset` invalidate every iterator and reference.
 */
template <class KeyType, std::size_t N = 0,
          class Hasher = stdex::hash<KeyType>,
          class KeyEqual = std::equal_to<KeyType>,
          class Allocator = std::allocator<KeyType>>
class unordered_flat_set : public unordered_flat_detail::hash_table<unordered_flat_detail::ufset_traits<KeyType, N>,
                                                                    Hasher,
                                                                    KeyEqual,
                                                                    Allocator>
{
  using traits = unordered_flat_detail::ufset_traits<KeyType, N>;
  using base   = unordered_flat_detail::hash_table<traits, Hasher, KeyEqual, Allocator>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_same_v<typename Allocator::value_type, typename base::value_type>,
                "allocator value_type must match the container value_type");

public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  // Re-exposed from `hash_table`; the contracts live on the base class.
  using typename base::allocator_type;
  using typename base::hasher;
  using typename base::key_equal;

  /** @brief Read-only view over a frozen table (see `freeze`). */
  using typename base::const_view;

  using typename base::const_pointer;
  using typename base::const_reference;
  using typename base::difference_type;
  using typename base::key_type;
  using typename base::pointer;
  using typename base::reference;
  using typename base::size_type;
  using typename base::value_type;

  using typename base::const_iterator;
  using typename base::iterator;
  using typename base::lazy_iterator;

  using typename base::insert_return_type;
  using typename base::node_type;

  // ---------------------------------------------------------------------------
  // Forwarded Interface
  // ---------------------------------------------------------------------------

  // The base stays public so the standard container requirements hold; these
  // declarations keep the full surface visible in this header.

  /** @brief Number of elements stored inline; equal to `N`. */
  using base::inline_capacity;

  // Storage-state observers; with `N == 0`, `is_heap()` is always true.
  using base::is_heap;
  using base::is_stack;

  // Observers.
  using base::get_allocator;
  using base::hash_function;
  using base::key_eq;

  // Capacity. `bucket_count()` equals `capacity()`; both report the slot
  // count (`groups * 15 - 1` once storage is allocated).
  using base::bucket_count;
  using base::capacity;
  using base::empty;
  using base::load_factor;
  using base::max_load_factor; // Fixed at 0.875; the setter is ignored.
  using base::max_size;
  using base::size;

  // Iterators.
  using base::begin;
  using base::cbegin;
  using base::cend;
  using base::end;

  // Modifiers. `rehash` takes a slot count; `reserve` takes an element count;
  // `reset` returns a heap-backed table to inline storage when `N != 0`.
  using base::swap;

  using base::clear;
  using base::rehash;
  using base::reserve;
  using base::reset;

  using base::emplace;
  using base::emplace_hint;
  using base::erase;
  using base::extract;
  using base::insert;
  using base::insert_range;
  using base::merge;

  // Lookup.
  using base::contains;
  using base::count;
  using base::equal_range;
  using base::find;

public:
  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  constexpr unordered_flat_set(): base { hasher {}, key_equal {}, allocator_type {} } {};

  constexpr explicit unordered_flat_set(allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
  }

  constexpr unordered_flat_set(unordered_flat_set const &other)
      : base { other, std::allocator_traits<allocator_type>::select_on_container_copy_construction(other.get_allocator()) }
  {
  }

  constexpr unordered_flat_set(unordered_flat_set const &other, allocator_type const &alloc)
      : base { other, alloc }
  {
  }

  constexpr unordered_flat_set(unordered_flat_set &&other)
      : base { std::move(other) }
  {
  }

  constexpr unordered_flat_set(unordered_flat_set &&other, allocator_type const &alloc)
      : base { std::move(other), alloc }
  {
  }

  constexpr ~unordered_flat_set() = default;

  constexpr unordered_flat_set &operator= (unordered_flat_set const &other)
  {
    base::operator= (other);
    return *this;
  }

  constexpr unordered_flat_set &operator= (unordered_flat_set &&other) noexcept(std::is_nothrow_move_assignable_v<base>)
  {
    base::operator= (std::move(other));
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr explicit unordered_flat_set(size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_set(size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_set(size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_set(size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_set(size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_set(size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  // Iterator-range constructors.
  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_set(Iter first, Iter last, size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

#ifdef __cpp_lib_containers_ranges
  // From-range constructors.
  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_set(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }
#endif // __cpp_lib_containers_ranges

  // Initializer-list constructors.
  constexpr unordered_flat_set(std::initializer_list<value_type> ilist)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_set(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr unordered_flat_set &operator= (std::initializer_list<value_type> ilist)
  {
    this->clear();
    this->insert(ilist.begin(), ilist.end());
    return *this;
  }
};

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

// Iterator-range guides.
template <class Iter,
          class Hash  = stdex::hash<std::iter_value_t<Iter>>,
          class KeyEq = std::equal_to<std::iter_value_t<Iter>>,
          class Alloc = std::allocator<std::iter_value_t<Iter>>>
requires std::input_iterator<Iter>
      && unordered_flat_detail::is_hasher_for<Hash, std::iter_value_t<Iter>>
      && (!unordered_flat_detail::is_allocator<KeyEq>)
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(Iter, Iter, unordered_flat_detail::guide_size_type_t<Alloc> = 0, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
unordered_flat_set<std::iter_value_t<Iter>, 0, Hash, KeyEq, Alloc>;

template <class Iter, class Alloc>
requires std::input_iterator<Iter> && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(Iter, Iter, Alloc) ->
unordered_flat_set<std::iter_value_t<Iter>, 0, stdex::hash<std::iter_value_t<Iter>>, std::equal_to<std::iter_value_t<Iter>>, Alloc>;

template <class Iter, class Alloc>
requires std::input_iterator<Iter> && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(Iter, Iter, unordered_flat_detail::guide_size_type_t<Alloc>, Alloc) ->
unordered_flat_set<std::iter_value_t<Iter>, 0, stdex::hash<std::iter_value_t<Iter>>, std::equal_to<std::iter_value_t<Iter>>, Alloc>;

template <class Iter, class Hash, class Alloc>
requires std::input_iterator<Iter>
      && unordered_flat_detail::is_hasher_for<Hash, std::iter_value_t<Iter>>
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(Iter, Iter, unordered_flat_detail::guide_size_type_t<Alloc>, Hash, Alloc) ->
unordered_flat_set<std::iter_value_t<Iter>, 0, Hash, std::equal_to<std::iter_value_t<Iter>>, Alloc>;

// Initializer-list guides.
template <class Key,
          class Hash  = stdex::hash<Key>,
          class KeyEq = std::equal_to<Key>,
          class Alloc = std::allocator<Key>>
requires unordered_flat_detail::is_hasher_for<Hash, Key>
      && (!unordered_flat_detail::is_allocator<KeyEq>)
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::initializer_list<Key>, unordered_flat_detail::guide_size_type_t<Alloc> = 0, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
unordered_flat_set<Key, 0, Hash, KeyEq, Alloc>;

template <class Key, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::initializer_list<Key>, Alloc) ->
unordered_flat_set<Key, 0, stdex::hash<Key>, std::equal_to<Key>, Alloc>;

template <class Key, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::initializer_list<Key>, unordered_flat_detail::guide_size_type_t<Alloc>, Alloc) ->
unordered_flat_set<Key, 0, stdex::hash<Key>, std::equal_to<Key>, Alloc>;

template <class Key, class Hash, class Alloc>
requires unordered_flat_detail::is_hasher_for<Hash, Key>
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::initializer_list<Key>, unordered_flat_detail::guide_size_type_t<Alloc>, Hash, Alloc) ->
unordered_flat_set<Key, 0, Hash, std::equal_to<Key>, Alloc>;

#ifdef __cpp_lib_containers_ranges
// From-range guides.
template <std::ranges::input_range Rng,
          class Hash  = stdex::hash<std::ranges::range_value_t<Rng>>,
          class KeyEq = std::equal_to<std::ranges::range_value_t<Rng>>,
          class Alloc = std::allocator<std::ranges::range_value_t<Rng>>>
requires unordered_flat_detail::is_hasher_for<Hash, std::ranges::range_value_t<Rng>>
      && (!unordered_flat_detail::is_allocator<KeyEq>)
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::from_range_t, Rng &&, unordered_flat_detail::guide_size_type_t<Alloc> = 0, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
unordered_flat_set<std::ranges::range_value_t<Rng>, 0, Hash, KeyEq, Alloc>;

template <std::ranges::input_range Rng, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::from_range_t, Rng &&, Alloc) ->
unordered_flat_set<std::ranges::range_value_t<Rng>, 0, stdex::hash<std::ranges::range_value_t<Rng>>, std::equal_to<std::ranges::range_value_t<Rng>>, Alloc>;

template <std::ranges::input_range Rng, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::from_range_t, Rng &&, unordered_flat_detail::guide_size_type_t<Alloc>, Alloc) ->
unordered_flat_set<std::ranges::range_value_t<Rng>, 0, stdex::hash<std::ranges::range_value_t<Rng>>, std::equal_to<std::ranges::range_value_t<Rng>>, Alloc>;

template <std::ranges::input_range Rng, class Hash, class Alloc>
requires unordered_flat_detail::is_hasher_for<Hash, std::ranges::range_value_t<Rng>>
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_set(std::from_range_t, Rng &&, unordered_flat_detail::guide_size_type_t<Alloc>, Hash, Alloc) ->
unordered_flat_set<std::ranges::range_value_t<Rng>, 0, Hash, std::equal_to<std::ranges::range_value_t<Rng>>, Alloc>;
#endif // __cpp_lib_containers_ranges

// -----------------------------------------------------------------------------
// Non-member functions: swap/erase_if
// -----------------------------------------------------------------------------

/** @brief Swaps two sets. */
template <class KeyType, std::size_t N, class Hasher, class KeyEqual, class Allocator>
constexpr void swap(unordered_flat_set<KeyType, N, Hasher, KeyEqual, Allocator> &a,
                    unordered_flat_set<KeyType, N, Hasher, KeyEqual, Allocator> &b)
    noexcept(noexcept(a.swap(b)))
{
  a.swap(b);
}

template <class KeyType, std::size_t N, class Hasher, class KeyEqual, class Allocator, class Pred>
typename unordered_flat_set<KeyType, N, Hasher, KeyEqual, Allocator>::size_type
erase_if(unordered_flat_set<KeyType, N, Hasher, KeyEqual, Allocator> &c, Pred pred)
{
  using set_t = unordered_flat_set<KeyType, N, Hasher, KeyEqual, Allocator>;
  auto const old_size = c.size();
  for (auto it = c.begin(); it != c.end(); ) {
    if (pred(*it)) it = c.erase(it);   // lazy_iterator -> iterator
    else           ++it;
  }
  return static_cast<typename set_t::size_type>(old_size - c.size());
}
} // namespace stdex

// -----------------------------------------------------------------------------
// PMR aliases
// -----------------------------------------------------------------------------

#include <memory_resource>
namespace stdex::pmr
{
template <class KeyType, std::size_t N = 0, class Hasher = stdex::hash<KeyType>, class KeyEqual = std::equal_to<KeyType>>
using unordered_flat_set = stdex::unordered_flat_set<
    KeyType,
    N,
    Hasher,
    KeyEqual,
    std::pmr::polymorphic_allocator<KeyType>>;

} // namespace stdex::pmr

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

// -----------------------------------------------------------------------------
// std::format_kind Specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class KeyType, std::size_t N, class Hasher, class KeyEqual, class Allocator>
inline constexpr range_format format_kind<stdex::unordered_flat_set<KeyType, N, Hasher, KeyEqual, Allocator>> = range_format::set;
} // namespace std

#endif
