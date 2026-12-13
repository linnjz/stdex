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

#include <functional> // std::equal_to
#include <iterator>   // std::input_iterator
#include <memory>     // std::allocator
#include <utility>    // std::pair
#include <version>    // __cpp_lib_containers_ranges

#include "hash.hpp"                                      // stdex::hash
#include "minimal_perfect_hash_detail/mphmap_traits.hpp" // mphmap_traits
#include "minimal_perfect_hash_detail/hash_table.hpp"    // hash_table, guide_*
#include "optional.hpp"                                  // stdex::optional

namespace stdex
{
/**
 * @brief Immutable hash map with O(1) lookup and no insertion or erase
 * operations.
 *
 * @details
 * The key set is fixed at construction. Keys must be unique; construction
 * throws if the minimal-perfect hash index cannot be built from them. Because
 * the table is immutable, `lookup` and `at` expose only const references to
 * mapped values, and references stay valid for the lifetime of the container.
 *
 * `Options` selects the hash scheme, storage policy, and tuning profile. It
 * must use `ptr_hash_scheme::minimal_perfect`; heap options allocate through
 * their allocator, while stack options keep the index and values inline.
 *
 * @tparam KeyType Key type; must be an object type.
 * @tparam MappedType Mapped value type; must be an object type.
 * @tparam Hasher Hash function type.
 * @tparam KeyEqual Key equality type.
 * @tparam Options `ptr_hash_options` value; its `hash_scheme` must be
 *         `ptr_hash_scheme::minimal_perfect`.
 *
 * @par Complexity
 * Lookup is O(1) after construction; building the index is expected O(n).
 *
 * @throws std::runtime_error If the index cannot be built within the
 *         configured attempt and eviction limits.
 * @throws std::length_error If the key count exceeds the index's
 *         `2^32 - 1` limit.
 */
template <class KeyType, class MappedType, class Hasher = stdex::hash<KeyType>, class KeyEqual = std::equal_to<KeyType>, auto Options = ptr_hash_heap_options<std::allocator<std::pair<KeyType, MappedType>>>::profile_default()>
class minimal_perfect_hash_map
    : public minimal_perfect_hash_detail::hash_table<minimal_perfect_hash_detail::mphmap_traits<KeyType, MappedType>, Hasher, KeyEqual, Options>
{
  using traits = minimal_perfect_hash_detail::mphmap_traits<KeyType, MappedType>;
  using base   = minimal_perfect_hash_detail::hash_table<traits, Hasher, KeyEqual, Options>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_object_v<MappedType>, "containers require object value types ([container.requirements])");
  // Only the heap build allocates through the option set's allocator; stack
  // options carry a placeholder allocator and never allocate.
  // base::allocator_type is already rebound to value_type, so validate the
  // option set's allocator instead -- that is what actually catches a user
  // allocator whose value_type differs from value_type.
  static_assert(base::storage_policy == ptr_hash_storage_policy::stack ||
                std::is_same_v<
                    typename std::allocator_traits<typename base::options_type::storage_traits::allocator_type>::value_type,
                    typename base::value_type>,
                "allocator value_type must match the container value_type");
public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  // Re-exposed from `hash_table`; the contracts live on the base class.
  using typename base::allocator_type;
  using typename base::const_iterator;
  using typename base::const_pointer;
  using typename base::const_reference;
  using typename base::pointer;
  using typename base::reference;
  using typename base::difference_type;
  using typename base::hasher;
  using typename base::iterator;
  using typename base::key_equal;
  using typename base::key_type;
  using typename base::mapped_type;
  using typename base::size_type;
  using typename base::value_type;

  /** @brief Read-only view over a frozen table (see `freeze`). */
  using typename base::const_view;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  // The inherited constructors accept an iterator range, an initializer list,
  // or a `std::from_range_t` range, each with optional hasher, key_equal, and
  // allocator arguments. They build the index during construction.
  using base::base;

  /** @brief Constructs an empty map with no index. */
  constexpr minimal_perfect_hash_map() = default;

  // ---------------------------------------------------------------------------
  // Lookup
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr stdex::optional<mapped_type const &> lookup(key_type const &key) const
  {
    auto const it = this->find(key);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  template <class K>
  requires minimal_perfect_hash_detail::heterogeneous_key<key_type, hasher, key_equal, iterator, const_iterator, K>
  [[nodiscard]] constexpr stdex::optional<mapped_type const &> lookup(K const &key) const
  {
    auto const it = this->find(key);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }
};

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

// Iterator-range guides.
template <class Iter,
          class Hash  = stdex::hash<minimal_perfect_hash_detail::guide_key_t<Iter>>,
          class KeyEq = std::equal_to<minimal_perfect_hash_detail::guide_key_t<Iter>>,
          class Alloc = std::allocator<std::pair<minimal_perfect_hash_detail::guide_key_t<Iter>,
                                                 minimal_perfect_hash_detail::guide_mapped_t<Iter>>>>
requires std::input_iterator<Iter>
      && minimal_perfect_hash_detail::is_hasher_for<Hash, minimal_perfect_hash_detail::guide_key_t<Iter>>
      && (!minimal_perfect_hash_detail::is_allocator<KeyEq>)
      && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(Iter, Iter, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
minimal_perfect_hash_map<minimal_perfect_hash_detail::guide_key_t<Iter>,
                         minimal_perfect_hash_detail::guide_mapped_t<Iter>, Hash, KeyEq,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

template <class Iter, class Alloc>
requires std::input_iterator<Iter> && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(Iter, Iter, Alloc) ->
minimal_perfect_hash_map<minimal_perfect_hash_detail::guide_key_t<Iter>, minimal_perfect_hash_detail::guide_mapped_t<Iter>,
                         stdex::hash<minimal_perfect_hash_detail::guide_key_t<Iter>>,
                         std::equal_to<minimal_perfect_hash_detail::guide_key_t<Iter>>,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

template <class Iter, class Hash, class Alloc>
requires std::input_iterator<Iter>
      && minimal_perfect_hash_detail::is_hasher_for<Hash, minimal_perfect_hash_detail::guide_key_t<Iter>>
      && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(Iter, Iter, Hash, Alloc) ->
minimal_perfect_hash_map<minimal_perfect_hash_detail::guide_key_t<Iter>, minimal_perfect_hash_detail::guide_mapped_t<Iter>,
                         Hash, std::equal_to<minimal_perfect_hash_detail::guide_key_t<Iter>>,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

// Initializer-list guides.
template <class Key, class T,
          class Hash  = stdex::hash<Key>,
          class KeyEq = std::equal_to<Key>,
          class Alloc = std::allocator<std::pair<Key, T>>>
requires minimal_perfect_hash_detail::is_hasher_for<Hash, Key>
      && (!minimal_perfect_hash_detail::is_allocator<KeyEq>)
      && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(std::initializer_list<std::pair<Key, T>>, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
minimal_perfect_hash_map<Key, T, Hash, KeyEq, stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

template <class Key, class T, class Alloc>
requires minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(std::initializer_list<std::pair<Key, T>>, Alloc) ->
minimal_perfect_hash_map<Key, T, stdex::hash<Key>, std::equal_to<Key>,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

template <class Key, class T, class Hash, class Alloc>
requires minimal_perfect_hash_detail::is_hasher_for<Hash, Key>
      && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(std::initializer_list<std::pair<Key, T>>, Hash, Alloc) ->
minimal_perfect_hash_map<Key, T, Hash, std::equal_to<Key>,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

#ifdef __cpp_lib_containers_ranges
// From-range guides.
template <std::ranges::input_range Rng,
          class Hash  = stdex::hash<minimal_perfect_hash_detail::range_key_t<Rng>>,
          class KeyEq = std::equal_to<minimal_perfect_hash_detail::range_key_t<Rng>>,
          class Alloc = std::allocator<std::pair<minimal_perfect_hash_detail::range_key_t<Rng>,
                                                 minimal_perfect_hash_detail::range_mapped_t<Rng>>>>
requires minimal_perfect_hash_detail::is_hasher_for<Hash, minimal_perfect_hash_detail::range_key_t<Rng>>
      && (!minimal_perfect_hash_detail::is_allocator<KeyEq>)
      && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(std::from_range_t, Rng &&, Hash = Hash(), KeyEq = KeyEq(), Alloc = Alloc()) ->
minimal_perfect_hash_map<minimal_perfect_hash_detail::range_key_t<Rng>,
                         minimal_perfect_hash_detail::range_mapped_t<Rng>, Hash, KeyEq,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

template <std::ranges::input_range Rng, class Alloc>
requires minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(std::from_range_t, Rng &&, Alloc) ->
minimal_perfect_hash_map<minimal_perfect_hash_detail::range_key_t<Rng>, minimal_perfect_hash_detail::range_mapped_t<Rng>,
                         stdex::hash<minimal_perfect_hash_detail::range_key_t<Rng>>,
                         std::equal_to<minimal_perfect_hash_detail::range_key_t<Rng>>,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;

template <std::ranges::input_range Rng, class Hash, class Alloc>
requires minimal_perfect_hash_detail::is_hasher_for<Hash, minimal_perfect_hash_detail::range_key_t<Rng>>
      && minimal_perfect_hash_detail::is_allocator<Alloc>
minimal_perfect_hash_map(std::from_range_t, Rng &&, Hash, Alloc) ->
minimal_perfect_hash_map<minimal_perfect_hash_detail::range_key_t<Rng>, minimal_perfect_hash_detail::range_mapped_t<Rng>,
                         Hash, std::equal_to<minimal_perfect_hash_detail::range_key_t<Rng>>,
                         stdex::ptr_hash_heap_options<Alloc>::profile_default()>;
#endif // __cpp_lib_containers_ranges
} // namespace stdex

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

// -----------------------------------------------------------------------------
// std::format_kind Specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class KeyType, class MappedType, class Hasher, class KeyEqual, auto Options>
inline constexpr range_format format_kind<stdex::minimal_perfect_hash_map<KeyType, MappedType, Hasher, KeyEqual, Options>> = range_format::map;
} // namespace std

#endif
