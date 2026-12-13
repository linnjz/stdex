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
#include <stdexcept> // std::out_of_range
#include <version>   // __cpp_lib_containers_ranges

#include "unordered_flat_detail/ufmap_traits.hpp" // ufmap_traits
#include "unordered_flat_detail/hash_table.hpp"   // hash_table, guide_*
#include "hash.hpp"                               // stdex::hash
#include "optional.hpp"                           // stdex::optional, nullopt

namespace stdex
{
/**
 * @brief Flat hash map with optional inline storage and average O(1) lookup.
 *
 * @details
 * Keys and mapped values are stored in one contiguous array; a separate array
 * of 15-slot groups stores the fingerprint and occupancy bits used to skip
 * empty slots. Insertion past `N` moves the table to a heap block; `reset`
 * clears the table and moves it back when `N != 0`.
 *
 * The interface is `std::unordered_map` plus `lookup`, `reset`, `capacity`,
 * `inline_capacity`, `is_heap`, and `is_stack`. `const_view` and `freeze`
 * expose a pointer-only read-only view for statically stored tables.
 *
 * @tparam KeyType Key type; must be an object type.
 * @tparam MappedType Mapped value type; must be an object type.
 * @tparam N Inline element count; `0` disables inline storage. Other values
 *         must equal `groups * 15 - 1` (29, 59, 119, ...), matching the
 *         group-of-15 layout.
 * @tparam Hasher Hash function type.
 * @tparam KeyEqual Key equality type.
 * @tparam Allocator Allocator type; rebound to `std::pair<KeyType,
 *         MappedType>`.
 *
 * @par Complexity
 * Lookup, insertion, and erase are average O(1); the worst case is O(n) when
 * every key lands in one group.
 *
 * @warning Insertion and `rehash` may move elements, invalidating all
 * iterators and references when the table grows. Erase invalidates only the
 * erased element. `clear` and `reset` invalidate every iterator and reference.
 */
template <class KeyType, class MappedType, std::size_t N = 0,
          class Hasher = stdex::hash<KeyType>,
          class KeyEqual = std::equal_to<KeyType>,
          class Allocator = std::allocator<std::pair<KeyType, MappedType>>>
class unordered_flat_map : public unordered_flat_detail::hash_table<unordered_flat_detail::ufmap_traits<KeyType, MappedType, N>,
                                                                    Hasher,
                                                                    KeyEqual,
                                                                    Allocator>
{
  using traits = unordered_flat_detail::ufmap_traits<KeyType, MappedType, N>;
  using base = unordered_flat_detail::hash_table<traits, Hasher, KeyEqual, Allocator>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_object_v<MappedType>, "containers require object value types ([container.requirements])");
  static_assert(std::is_same_v<typename Allocator::value_type, typename base::value_type>,
                "allocator value_type must match the container value_type");
public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  // Re-exposed from `hash_table`; the contracts live on the base class.
  using typename base::hasher;
  using typename base::key_equal;
  using typename base::allocator_type;

  /** @brief Read-only view over a frozen table (see `freeze`). */
  using typename base::const_view;

  /** @brief Mapped value type stored with each key. */
  using mapped_type = typename traits::mapped_type;

  using typename base::key_type;
  using typename base::value_type;
  using typename base::size_type;
  using typename base::difference_type;
  using typename base::pointer;
  using typename base::const_pointer;
  using typename base::reference;
  using typename base::const_reference;

  using typename base::const_iterator;
  using typename base::iterator;
  using typename base::lazy_iterator;

  using typename base::node_type;
  using typename base::insert_return_type;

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
  using base::rehash;
  using base::reserve;
  using base::clear;
  using base::reset;

  using base::emplace;
  using base::emplace_hint;
  using base::insert;
  using base::insert_range;
  using base::erase;
  using base::extract;
  using base::merge;

  // Lookup.
  using base::find;
  using base::count;
  using base::contains;
  using base::equal_range;

public:
  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  constexpr unordered_flat_map()
      : base { hasher {}, key_equal {}, allocator_type {} } { };

  constexpr explicit unordered_flat_map(allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
  }

  constexpr unordered_flat_map(unordered_flat_map const &other)
      : base { other, std::allocator_traits<allocator_type>::select_on_container_copy_construction(other.get_allocator()) }
  {
  }

  constexpr unordered_flat_map(unordered_flat_map const &other, allocator_type const &alloc)
      : base { other, alloc }
  {
  }

  constexpr unordered_flat_map(unordered_flat_map &&other)
      : base { std::move(other) }
  {
  }

  constexpr unordered_flat_map(unordered_flat_map &&other, allocator_type const &alloc)
      : base { std::move(other), alloc }
  {
  }

  constexpr ~unordered_flat_map() = default;

  constexpr unordered_flat_map &operator= (unordered_flat_map const &other)
  {
    base::operator= (other);
    return *this;
  }

  constexpr unordered_flat_map &operator= (unordered_flat_map &&other) noexcept(std::is_nothrow_move_assignable_v<base>)
  {
    base::operator= (std::move(other));
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr explicit unordered_flat_map(size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_map(size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_map(size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_map(size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_map(size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  constexpr unordered_flat_map(size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
  }

  // Iterator-range constructors.
  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

  template <class Iter>
  constexpr unordered_flat_map(Iter first, Iter last, size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(first, last);
  }

#ifdef __cpp_lib_containers_ranges
  // From-range constructors.
  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }

  template <unordered_flat_detail::container_compatible_range<value_type> Rng>
  constexpr unordered_flat_map(std::from_range_t, Rng &&rng, size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert_range(std::forward<Rng>(rng));
  }
#endif // __cpp_lib_containers_ranges

  // Initializer-list constructors.
  constexpr unordered_flat_map(std::initializer_list<value_type> ilist)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, size_type buckets)
      : base { hasher {}, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, size_type buckets, allocator_type const &alloc)
      : base { hasher {}, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash)
      : base { hash, key_equal {}, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash, allocator_type const &alloc)
      : base { hash, key_equal {}, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash, key_equal const &eq)
      : base { hash, eq, allocator_type {} }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr unordered_flat_map(std::initializer_list<value_type> ilist, size_type buckets, hasher const &hash, key_equal const &eq, allocator_type const &alloc)
      : base { hash, eq, alloc }
  {
    if (buckets > 0) this->reserve(buckets);
    this->insert(ilist.begin(), ilist.end());
  }

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr unordered_flat_map &operator= (std::initializer_list<value_type> ilist)
  {
    this->clear();
    this->insert(ilist.begin(), ilist.end());
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  constexpr mapped_type &operator[] (key_type const &key_val)
  {
    return this->emplace(std::piecewise_construct, std::forward_as_tuple(key_val), std::forward_as_tuple()).first->second;
  }

  constexpr mapped_type &operator[] (key_type &&key_val)
  {
    return this->emplace(std::piecewise_construct, std::forward_as_tuple(std::move(key_val)), std::forward_as_tuple()).first->second;
  }

  constexpr mapped_type &at(key_type const &key_val)
  {
    auto it = this->find(key_val);
    if (it == this->end()) throw std::out_of_range("unordered_flat_map::at: key not found");
    return it->second;
  }

  constexpr mapped_type const &at(key_type const &key_val) const
  {
    auto it = this->find(key_val);
    if (it == this->end()) throw std::out_of_range("unordered_flat_map::at: key not found");
    return it->second;
  }

  template <class K> requires unordered_flat_detail::heterogeneous_key<K const &, hasher, key_equal, iterator, const_iterator>
  constexpr mapped_type &at(K const &key_val)
  {
    auto it = this->find(key_val);
    if (it == this->end()) throw std::out_of_range("unordered_flat_map::at: key not found");
    return it->second;
  }

  template <class K> requires unordered_flat_detail::heterogeneous_key<K const &, hasher, key_equal, iterator, const_iterator>
  constexpr mapped_type const &at(K const &key_val) const
  {
    auto it = this->find(key_val);
    if (it == this->end()) throw std::out_of_range("unordered_flat_map::at: key not found");
    return it->second;
  }

  // ---------------------------------------------------------------------------
  // Lookup
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr stdex::optional<mapped_type &> lookup(key_type const &key_val)
  {
    auto it = this->find(key_val);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  [[nodiscard]] constexpr stdex::optional<mapped_type const &> lookup(key_type const &key_val) const
  {
    auto it = this->find(key_val);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  template <class K> requires unordered_flat_detail::heterogeneous_key<K const &, hasher, key_equal, iterator, const_iterator>
  [[nodiscard]] constexpr stdex::optional<mapped_type &> lookup(K const &key_val)
  {
    auto it = this->find(key_val);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  template <class K> requires unordered_flat_detail::heterogeneous_key<K const &, hasher, key_equal, iterator, const_iterator>
  [[nodiscard]] constexpr stdex::optional<mapped_type const &> lookup(K const &key_val) const
  {
    auto it = this->find(key_val);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <class... Mappedty>
  constexpr std::pair<iterator, bool> try_emplace(key_type const &key_val, Mappedty &&...args)
  {
    return this->emplace(std::piecewise_construct,
                         std::forward_as_tuple(key_val),
                         std::forward_as_tuple(std::forward<Mappedty>(args)...));
  }

  template <class... Mappedty>
  constexpr std::pair<iterator, bool> try_emplace(key_type &&key_val, Mappedty &&...args)
  {
    return this->emplace(std::piecewise_construct,
                         std::forward_as_tuple(std::move(key_val)),
                         std::forward_as_tuple(std::forward<Mappedty>(args)...));
  }

  template <class... Mappedty>
  constexpr iterator try_emplace(const_iterator /*hint*/, key_type const &key_val, Mappedty &&...args)
  {
    return try_emplace(key_val, std::forward<Mappedty>(args)...).first;
  }

  template <class... Mappedty>
  constexpr iterator try_emplace(const_iterator /*hint*/, key_type &&key_val, Mappedty &&...args)
  {
    return try_emplace(std::move(key_val), std::forward<Mappedty>(args)...).first;
  }

  template <class Mappedty>
  constexpr std::pair<iterator, bool> insert_or_assign(key_type const &key_val, Mappedty &&obj)
  {
    auto it = this->find(key_val);
    if (it != this->end()) {
      it->second = std::forward<Mappedty>(obj);
      return { it, false };
    }
    return this->emplace(std::piecewise_construct,
                         std::forward_as_tuple(key_val),
                         std::forward_as_tuple(std::forward<Mappedty>(obj)));
  }

  template <class Mappedty>
  constexpr std::pair<iterator, bool> insert_or_assign(key_type &&key_val, Mappedty &&obj)
  {
    auto it = this->find(key_val);
    if (it != this->end()) {
      it->second = std::forward<Mappedty>(obj);
      return { it, false };
    }
    return this->emplace(std::piecewise_construct,
                         std::forward_as_tuple(std::move(key_val)),
                         std::forward_as_tuple(std::forward<Mappedty>(obj)));
  }

  template <class Mappedty>
  constexpr iterator insert_or_assign(const_iterator /*hint*/, key_type const &key_val, Mappedty &&obj)
  {
    return insert_or_assign(key_val, std::forward<Mappedty>(obj)).first;
  }

  template <class Mappedty>
  constexpr iterator insert_or_assign(const_iterator /*hint*/, key_type &&key_val, Mappedty &&obj)
  {
    return insert_or_assign(std::move(key_val), std::forward<Mappedty>(obj)).first;
  }
};

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

// Iterator-range guides.
template <class Iter,
          class Hash  = stdex::hash<unordered_flat_detail::guide_key_t<Iter>>,
          class KeyEq = std::equal_to<unordered_flat_detail::guide_key_t<Iter>>,
          class Alloc = std::allocator<std::iter_value_t<Iter>>>
requires std::input_iterator<Iter>
      && unordered_flat_detail::is_hasher_for<Hash, unordered_flat_detail::guide_key_t<Iter>>
      && (!unordered_flat_detail::is_allocator<KeyEq>)
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(Iter, Iter, unordered_flat_detail::guide_size_type_t<Alloc> = 0, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
unordered_flat_map<unordered_flat_detail::guide_key_t<Iter>, unordered_flat_detail::guide_mapped_t<Iter>, 0, Hash, KeyEq, Alloc>;

template <class Iter, class Alloc>
requires std::input_iterator<Iter> && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(Iter, Iter, Alloc) ->
unordered_flat_map<unordered_flat_detail::guide_key_t<Iter>, unordered_flat_detail::guide_mapped_t<Iter>, 0,
                   stdex::hash<unordered_flat_detail::guide_key_t<Iter>>, std::equal_to<unordered_flat_detail::guide_key_t<Iter>>, Alloc>;

template <class Iter, class Alloc>
requires std::input_iterator<Iter> && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(Iter, Iter, unordered_flat_detail::guide_size_type_t<Alloc>, Alloc) ->
unordered_flat_map<unordered_flat_detail::guide_key_t<Iter>, unordered_flat_detail::guide_mapped_t<Iter>, 0,
                   stdex::hash<unordered_flat_detail::guide_key_t<Iter>>, std::equal_to<unordered_flat_detail::guide_key_t<Iter>>, Alloc>;

template <class Iter, class Hash, class Alloc>
requires std::input_iterator<Iter>
      && unordered_flat_detail::is_hasher_for<Hash, unordered_flat_detail::guide_key_t<Iter>>
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(Iter, Iter, unordered_flat_detail::guide_size_type_t<Alloc>, Hash, Alloc) ->
unordered_flat_map<unordered_flat_detail::guide_key_t<Iter>, unordered_flat_detail::guide_mapped_t<Iter>, 0,
                   Hash, std::equal_to<unordered_flat_detail::guide_key_t<Iter>>, Alloc>;

// Initializer-list guides.
template <class Key, class T,
          class Hash  = stdex::hash<Key>,
          class KeyEq = std::equal_to<Key>,
          class Alloc = std::allocator<std::pair<Key, T>>>
requires unordered_flat_detail::is_hasher_for<Hash, Key>
      && (!unordered_flat_detail::is_allocator<KeyEq>)
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::initializer_list<std::pair<Key, T>>, unordered_flat_detail::guide_size_type_t<Alloc> = 0, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
unordered_flat_map<Key, T, 0, Hash, KeyEq, Alloc>;

template <class Key, class T, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::initializer_list<std::pair<Key, T>>, Alloc) ->
unordered_flat_map<Key, T, 0, stdex::hash<Key>, std::equal_to<Key>, Alloc>;

template <class Key, class T, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::initializer_list<std::pair<Key, T>>, unordered_flat_detail::guide_size_type_t<Alloc>, Alloc) ->
unordered_flat_map<Key, T, 0, stdex::hash<Key>, std::equal_to<Key>, Alloc>;

template <class Key, class T, class Hash, class Alloc>
requires unordered_flat_detail::is_hasher_for<Hash, Key>
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::initializer_list<std::pair<Key, T>>, unordered_flat_detail::guide_size_type_t<Alloc>, Hash, Alloc) ->
unordered_flat_map<Key, T, 0, Hash, std::equal_to<Key>, Alloc>;

#ifdef __cpp_lib_containers_ranges
// From-range guides.
template <std::ranges::input_range Rng,
          class Hash  = stdex::hash<unordered_flat_detail::range_key_t<Rng>>,
          class KeyEq = std::equal_to<unordered_flat_detail::range_key_t<Rng>>,
          class Alloc = std::allocator<std::ranges::range_value_t<Rng>>>
requires unordered_flat_detail::is_hasher_for<Hash, unordered_flat_detail::range_key_t<Rng>>
      && (!unordered_flat_detail::is_allocator<KeyEq>)
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::from_range_t, Rng &&, unordered_flat_detail::guide_size_type_t<Alloc> = 0, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
unordered_flat_map<unordered_flat_detail::range_key_t<Rng>, unordered_flat_detail::range_mapped_t<Rng>, 0, Hash, KeyEq, Alloc>;

template <std::ranges::input_range Rng, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::from_range_t, Rng &&, Alloc) ->
unordered_flat_map<unordered_flat_detail::range_key_t<Rng>, unordered_flat_detail::range_mapped_t<Rng>, 0,
                   stdex::hash<unordered_flat_detail::range_key_t<Rng>>, std::equal_to<unordered_flat_detail::range_key_t<Rng>>, Alloc>;

template <std::ranges::input_range Rng, class Alloc>
requires unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::from_range_t, Rng &&, unordered_flat_detail::guide_size_type_t<Alloc>, Alloc) ->
unordered_flat_map<unordered_flat_detail::range_key_t<Rng>, unordered_flat_detail::range_mapped_t<Rng>, 0,
                   stdex::hash<unordered_flat_detail::range_key_t<Rng>>, std::equal_to<unordered_flat_detail::range_key_t<Rng>>, Alloc>;

template <std::ranges::input_range Rng, class Hash, class Alloc>
requires unordered_flat_detail::is_hasher_for<Hash, unordered_flat_detail::range_key_t<Rng>>
      && unordered_flat_detail::is_allocator<Alloc>
unordered_flat_map(std::from_range_t, Rng &&, unordered_flat_detail::guide_size_type_t<Alloc>, Hash, Alloc) ->
unordered_flat_map<unordered_flat_detail::range_key_t<Rng>, unordered_flat_detail::range_mapped_t<Rng>, 0,
                   Hash, std::equal_to<unordered_flat_detail::range_key_t<Rng>>, Alloc>;
#endif // __cpp_lib_containers_ranges

// -----------------------------------------------------------------------------
// Non-member functions: swap/erase_if
// -----------------------------------------------------------------------------

template <class KeyType, class MappedType, std::size_t N, class Hasher, class KeyEqual, class Allocator>
constexpr void swap(unordered_flat_map<KeyType, MappedType, N, Hasher, KeyEqual, Allocator> &a,
                    unordered_flat_map<KeyType, MappedType, N, Hasher, KeyEqual, Allocator> &b)
    noexcept(noexcept(a.swap(b)))
{
  a.swap(b);
}

template <class KeyType, class MappedType, std::size_t N, class Hasher, class KeyEqual, class Allocator, class Pred>
typename unordered_flat_map<KeyType, MappedType, N, Hasher, KeyEqual, Allocator>::size_type
erase_if(unordered_flat_map<KeyType, MappedType, N, Hasher, KeyEqual, Allocator> &c, Pred pred)
{
  using map_t = unordered_flat_map<KeyType, MappedType, N, Hasher, KeyEqual, Allocator>;
  auto const old_size = c.size();
  for (auto it = c.begin(); it != c.end(); ) {
    if (pred(*it)) it = c.erase(it);   // lazy_iterator -> iterator
    else           ++it;
  }
  return static_cast<typename map_t::size_type>(old_size - c.size());
}
} // namespace stdex

// -----------------------------------------------------------------------------
// PMR aliases
// -----------------------------------------------------------------------------

#include <memory_resource>
namespace stdex::pmr
{
template <class KeyType, class MappedType, std::size_t N = 0, class Hasher = stdex::hash<KeyType>, class KeyEqual = std::equal_to<KeyType>>
using unordered_flat_map = stdex::unordered_flat_map<
    KeyType,
    MappedType,
    N,
    Hasher,
    KeyEqual,
    std::pmr::polymorphic_allocator<std::pair<KeyType, MappedType>>>;

} // namespace stdex::pmr

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

// -----------------------------------------------------------------------------
// std::format_kind Specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class KeyType, class MappedType, std::size_t N, class Hasher, class KeyEqual, class Allocator>
inline constexpr range_format format_kind<stdex::unordered_flat_map<KeyType, MappedType, N, Hasher, KeyEqual, Allocator>> = range_format::map;
} // namespace std

#endif
