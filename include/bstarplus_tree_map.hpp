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

#include <concepts>         // std::constructible_from
#include <functional>       // std::less
#include <initializer_list> // std::initializer_list
#include <iterator>         // std::input_iterator, std::iter_value_t
#include <memory>           // std::allocator
#include <ranges>           // std::ranges::input_range
#include <tuple>            // std::forward_as_tuple
#include <type_traits>      // std::remove_const_t
#include <utility>          // std::pair, std::piecewise_construct
#include <version>          // __cpp_lib_containers_ranges

#include "containers_detail/associative_traits.hpp"
#include "containers_detail/container_compatible_range.hpp"
#include "containers_detail/hash_traits.hpp"
#include "containers_detail/throw_helpers.hpp"
#include "btree.hpp"
#include "optional.hpp"

namespace stdex
{
namespace bstarplus_tree_map_detail
{
using containers_detail::iter_key_t;
using containers_detail::iter_mapped_t;
using containers_detail::range_key_t;
using containers_detail::range_mapped_t;
using containers_detail::is_allocator;
} // namespace bstarplus_tree_map_detail

/**
 * @brief Ordered map backed by the B*+ tree node layout.
 *
 * @details
 * `N` is a B-tree-specific extension inserted before the comparator so the
 * standard prefix `bstarplus_tree_map<Key, T>` still works positionally; write
 * `bstarplus_tree_map<Key, T, N, Compare, Allocator>` when selecting a fanout
 * explicitly. Values live only in linked leaves; internal nodes hold separator
 * keys plus child pointers. B*+ balancing redistributes an overflowing child
 * with a sibling before splitting (2 -> 3) and redistributes with siblings
 * before merging on underflow.
 *
 * `bstarplus_tree_map` publicly inherits the common engine. The common engine has no
 * `mapped_type`, `operator[]`, `at`, `try_emplace`, or `insert_or_assign`;
 * those are declared only here.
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
 * An `emplace` argument that directly addresses a slot of the target node is
 * copied to a local before the slot shift; hidden indirect aliases to elements
 * of the container being modified remain a precondition violation.
 *
 * @tparam KeyType    Key type.
 * @tparam MappedType Mapped type.
 * @tparam N          Maximum fanout; must be even and >= 4. The default is
 *                    derived from a 256-byte budget covering the larger of the
 *                    leaf layout (values plus sibling links) and the internal
 *                    separator/child layout.
 * @tparam Compare    Key comparator.
 * @tparam Allocator  Allocator; its value_type must be `value_type`.
 */
template <class KeyType, class MappedType,
          std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<KeyType, MappedType>>,
          class Compare = std::less<KeyType>, class Allocator = std::allocator<std::pair<KeyType const, MappedType>>>
class bstarplus_tree_map
    : public btree<bstarplus_tree_map_traits<KeyType, MappedType>, N, Compare, Allocator>
{
  using traits = bstarplus_tree_map_traits<KeyType, MappedType>;
  using base   = btree<traits, N, Compare, Allocator>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_object_v<MappedType>, "containers require object value types ([container.requirements])");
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

  using mapped_type = MappedType;

  // Constructors forward to the engine; the derived class adds no data members.
  constexpr bstarplus_tree_map()                                       = default;
  constexpr ~bstarplus_tree_map()                                      = default;
  constexpr bstarplus_tree_map &operator= (bstarplus_tree_map const &) = default;
  constexpr bstarplus_tree_map &operator= (bstarplus_tree_map &&)      = default;
  constexpr bstarplus_tree_map(bstarplus_tree_map &&)                  = default;
  constexpr bstarplus_tree_map(bstarplus_tree_map const &other)
      : base { other, std::allocator_traits<allocator_type>::select_on_container_copy_construction(other.get_allocator()) }
  {
  }

  constexpr explicit bstarplus_tree_map(allocator_type const &alloc)
      : base { alloc }
  {
  }

  constexpr bstarplus_tree_map(bstarplus_tree_map const &other, allocator_type const &alloc)
      : base { other, alloc }
  {
  }

  constexpr bstarplus_tree_map(bstarplus_tree_map &&other, allocator_type const &alloc)
      : base { std::move(other), alloc }
  {
  }

  constexpr explicit bstarplus_tree_map(key_compare const &comp)
      : base { comp, allocator_type {} }
  {
  }

  constexpr explicit bstarplus_tree_map(key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_map(InputIt first, InputIt last)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_map(InputIt first, InputIt last, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_map(InputIt first, InputIt last, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_map(InputIt first, InputIt last, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(first, last);
  }

  constexpr bstarplus_tree_map(std::initializer_list<value_type> ilist)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_map(std::initializer_list<value_type> ilist, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_map(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_map(std::initializer_list<value_type> ilist, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_map(std::from_range_t, Rng &&rng)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_map(std::from_range_t, Rng &&rng, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_map(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_map(std::from_range_t, Rng &&rng, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }
#endif

  constexpr bstarplus_tree_map &operator= (std::initializer_list<value_type> ilist)
  {
    this->clear();
    this->insert(ilist.begin(), ilist.end());
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  constexpr mapped_type &operator[] (key_type const &key) { return this->try_emplace(key).first->second; }
  constexpr mapped_type &operator[] (key_type &&key) { return this->try_emplace(std::move(key)).first->second; }

  constexpr mapped_type &at(key_type const &key)
  {
    iterator it = this->find(key);
    if (it == this->end()) containers_detail::throw_key_not_found();
    return it->second;
  }

  constexpr mapped_type const &at(key_type const &key) const
  {
    const_iterator it = this->find(key);
    if (it == this->end()) containers_detail::throw_key_not_found();
    return it->second;
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, Compare, key_type, iterator, const_iterator>
  constexpr mapped_type &at(K const &key)
  {
    iterator it = this->find(key);
    if (it == this->end()) containers_detail::throw_key_not_found();
    return it->second;
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, Compare, key_type, iterator, const_iterator>
  constexpr mapped_type const &at(K const &key) const
  {
    const_iterator it = this->find(key);
    if (it == this->end()) containers_detail::throw_key_not_found();
    return it->second;
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <class... Args>
  constexpr std::pair<iterator, bool> try_emplace(key_type const &key, Args &&...args)
  {
    return this->emplace(std::piecewise_construct, std::forward_as_tuple(key), std::forward_as_tuple(std::forward<Args>(args)...));
  }

  template <class... Args>
  constexpr std::pair<iterator, bool> try_emplace(key_type &&key, Args &&...args)
  {
    return this->emplace(std::piecewise_construct, std::forward_as_tuple(std::move(key)), std::forward_as_tuple(std::forward<Args>(args)...));
  }

  template <class... Args>
  constexpr iterator try_emplace(const_iterator hint, key_type const &key, Args &&...args)
  {
    return this->emplace_hint(hint, std::piecewise_construct, std::forward_as_tuple(key), std::forward_as_tuple(std::forward<Args>(args)...));
  }

  template <class... Args>
  constexpr iterator try_emplace(const_iterator hint, key_type &&key, Args &&...args)
  {
    return this->emplace_hint(hint, std::piecewise_construct, std::forward_as_tuple(std::move(key)), std::forward_as_tuple(std::forward<Args>(args)...));
  }

  template <class M>
  constexpr std::pair<iterator, bool> insert_or_assign(key_type const &key, M &&obj)
  {
    iterator it = this->lower_bound(key);
    if (it != this->end() && !this->key_comp()(key, it->first)) {
      it->second = std::forward<M>(obj);
      return { it, false };
    }
    return { this->emplace_hint(it, std::piecewise_construct, std::forward_as_tuple(key), std::forward_as_tuple(std::forward<M>(obj))), true };
  }

  template <class M>
  constexpr std::pair<iterator, bool> insert_or_assign(key_type &&key, M &&obj)
  {
    iterator it = this->lower_bound(key);
    if (it != this->end() && !this->key_comp()(key, it->first)) {
      it->second = std::forward<M>(obj);
      return { it, false };
    }
    return { this->emplace_hint(it, std::piecewise_construct, std::forward_as_tuple(std::move(key)), std::forward_as_tuple(std::forward<M>(obj))), true };
  }

  template <class M>
  constexpr iterator insert_or_assign(const_iterator hint, key_type const &key, M &&obj)
  {
    if (hint != const_iterator {} && hint != this->cend() &&
        !this->key_comp()(key, hint->first) && !this->key_comp()(hint->first, key)) {
      iterator const it = this->to_mutable_iterator(hint);
      it->second = std::forward<M>(obj);
      return it;
    }
    return this->insert_or_assign(key, std::forward<M>(obj)).first;
  }

  template <class M>
  constexpr iterator insert_or_assign(const_iterator hint, key_type &&key, M &&obj)
  {
    if (hint != const_iterator {} && hint != this->cend() &&
        !this->key_comp()(key, hint->first) && !this->key_comp()(hint->first, key)) {
      iterator const it = this->to_mutable_iterator(hint);
      it->second = std::forward<M>(obj);
      return it;
    }
    return this->insert_or_assign(std::move(key), std::forward<M>(obj)).first;
  }

  template <class P>
  requires std::constructible_from<value_type, P &&>
  constexpr std::pair<iterator, bool> insert(P &&value)
  {
    return this->emplace(std::forward<P>(value));
  }

  template <class P>
  requires std::constructible_from<value_type, P &&>
  constexpr iterator insert(const_iterator hint, P &&value)
  {
    return this->emplace_hint(hint, std::forward<P>(value));
  }

  using base::erase;
  using base::insert;

  constexpr iterator erase(iterator position) { return base::erase(const_iterator(position)); }

  // ---------------------------------------------------------------------------
  // Lookup
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr stdex::optional<mapped_type &> lookup(key_type const &key)
  {
    iterator it = this->find(key);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  [[nodiscard]] constexpr stdex::optional<mapped_type const &> lookup(key_type const &key) const
  {
    const_iterator it = this->find(key);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, Compare, key_type, iterator, const_iterator>
  [[nodiscard]] constexpr stdex::optional<mapped_type &> lookup(K const &key)
  {
    iterator it = this->find(key);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
  }

  template <class K>
  requires btree_detail::heterogeneous_key<K, Compare, key_type, iterator, const_iterator>
  [[nodiscard]] constexpr stdex::optional<mapped_type const &> lookup(K const &key) const
  {
    const_iterator it = this->find(key);
    if (it == this->end()) return stdex::nullopt;
    return it->second;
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
  using base::extract;
  using base::extract_and_get_next;
  using base::find;
  using base::get_allocator;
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
 * @brief Ordered multimap backed by the B*+ tree node layout.
 *
 * @details
 * Shares @ref bstarplus_tree_map's engine and value model, but equivalent keys may
 * repeat. Insertions append after the existing equivalent range so insertion
 * order among equivalent elements is preserved; `insert` and `emplace` return
 * an `iterator`, `erase(key)` removes the whole equivalent range, and
 * `count(key)` reports its size. The unique-map element-access members
 * (`operator[]`, `at`, `try_emplace`, `insert_or_assign`, `lookup`) are absent,
 * matching `std::multimap`.
 *
 * @tparam KeyType    Key type.
 * @tparam MappedType Mapped type.
 * @tparam N          Maximum fanout; must be even and >= 4.
 * @tparam Compare    Key comparator.
 * @tparam Allocator  Allocator; its value_type must be `value_type`.
 */
template <class KeyType, class MappedType,
          std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<KeyType, MappedType>>,
          class Compare = std::less<KeyType>, class Allocator = std::allocator<std::pair<KeyType const, MappedType>>>
class bstarplus_tree_multimap
    : public btree<bstarplus_tree_multimap_traits<KeyType, MappedType>, N, Compare, Allocator>
{
  using traits = bstarplus_tree_multimap_traits<KeyType, MappedType>;
  using base   = btree<traits, N, Compare, Allocator>;

  static_assert(std::is_object_v<KeyType>, "containers require object key types ([container.requirements])");
  static_assert(std::is_object_v<MappedType>, "containers require object value types ([container.requirements])");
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

  using mapped_type = MappedType;

  constexpr bstarplus_tree_multimap()                                            = default;
  constexpr ~bstarplus_tree_multimap()                                           = default;
  constexpr bstarplus_tree_multimap &operator= (bstarplus_tree_multimap const &) = default;
  constexpr bstarplus_tree_multimap &operator= (bstarplus_tree_multimap &&)      = default;
  constexpr bstarplus_tree_multimap(bstarplus_tree_multimap &&)                  = default;
  constexpr bstarplus_tree_multimap(bstarplus_tree_multimap const &other)
      : base { other, std::allocator_traits<allocator_type>::select_on_container_copy_construction(other.get_allocator()) }
  {
  }

  constexpr explicit bstarplus_tree_multimap(allocator_type const &alloc)
      : base { alloc }
  {
  }

  constexpr bstarplus_tree_multimap(bstarplus_tree_multimap const &other, allocator_type const &alloc)
      : base { other, alloc }
  {
  }

  constexpr bstarplus_tree_multimap(bstarplus_tree_multimap &&other, allocator_type const &alloc)
      : base { std::move(other), alloc }
  {
  }

  constexpr explicit bstarplus_tree_multimap(key_compare const &comp)
      : base { comp, allocator_type {} }
  {
  }

  constexpr explicit bstarplus_tree_multimap(key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multimap(InputIt first, InputIt last)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multimap(InputIt first, InputIt last, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multimap(InputIt first, InputIt last, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(first, last);
  }

  template <std::input_iterator InputIt>
  constexpr bstarplus_tree_multimap(InputIt first, InputIt last, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(first, last);
  }

  constexpr bstarplus_tree_multimap(std::initializer_list<value_type> ilist)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_multimap(std::initializer_list<value_type> ilist, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_multimap(std::initializer_list<value_type> ilist, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

  constexpr bstarplus_tree_multimap(std::initializer_list<value_type> ilist, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert(ilist.begin(), ilist.end());
  }

#ifdef __cpp_lib_containers_ranges
  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multimap(std::from_range_t, Rng &&rng)
      : base { key_compare {}, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multimap(std::from_range_t, Rng &&rng, key_compare const &comp)
      : base { comp, allocator_type {} }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multimap(std::from_range_t, Rng &&rng, allocator_type const &alloc)
      : base { alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }

  template <containers_detail::container_compatible_range<value_type> Rng>
  constexpr bstarplus_tree_multimap(std::from_range_t, Rng &&rng, key_compare const &comp, allocator_type const &alloc)
      : base { comp, alloc }
  {
    this->insert_range(std::forward<Rng>(rng));
  }
#endif

  constexpr bstarplus_tree_multimap &operator= (std::initializer_list<value_type> ilist)
  {
    this->clear();
    this->insert(ilist.begin(), ilist.end());
    return *this;
  }

  template <class P>
  requires std::constructible_from<value_type, P &&>
  constexpr iterator insert(P &&value)
  {
    return this->emplace(std::forward<P>(value));
  }

  template <class P>
  requires std::constructible_from<value_type, P &&>
  constexpr iterator insert(const_iterator hint, P &&value)
  {
    return this->emplace_hint(hint, std::forward<P>(value));
  }

  using base::erase;
  using base::insert;

  constexpr iterator erase(iterator position) { return base::erase(const_iterator(position)); }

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
  using base::extract;
  using base::extract_and_get_next;
  using base::find;
  using base::get_allocator;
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
// Each guide deduces Key/Mapped/Compare/Allocator and lets the class default
// compute N from the leaf/internal node budget.
// -----------------------------------------------------------------------------

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>>>,
          class Compare = std::less<bstarplus_tree_map_detail::iter_key_t<InputIt>>, class Alloc = std::allocator<std::pair<bstarplus_tree_map_detail::iter_key_t<InputIt> const, bstarplus_tree_map_detail::iter_mapped_t<InputIt>>>>
requires std::input_iterator<InputIt> && (!bstarplus_tree_map_detail::is_allocator<Compare>) && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_map(InputIt, InputIt, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_map<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>, N, Compare, Alloc>;

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>>>, class Alloc>
requires std::input_iterator<InputIt> && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_map(InputIt, InputIt, Alloc)
    -> bstarplus_tree_map<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>, N, std::less<bstarplus_tree_map_detail::iter_key_t<InputIt>>, Alloc>;

template <class Key, class T, std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<std::remove_const_t<Key>, T>>,
          class Compare = std::less<std::remove_const_t<Key>>, class Alloc = std::allocator<std::pair<std::remove_const_t<Key> const, T>>>
requires (!bstarplus_tree_map_detail::is_allocator<Compare>) && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_map(std::initializer_list<std::pair<Key, T>>, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_map<std::remove_const_t<Key>, T, N, Compare, Alloc>;

template <class Key, class T, std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<std::remove_const_t<Key>, T>>, class Alloc>
requires bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_map(std::initializer_list<std::pair<Key, T>>, Alloc)
    -> bstarplus_tree_map<std::remove_const_t<Key>, T, N, std::less<std::remove_const_t<Key>>, Alloc>;

#ifdef __cpp_lib_containers_ranges
template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>>>,
          class Compare = std::less<bstarplus_tree_map_detail::range_key_t<Rng>>, class Alloc = std::allocator<std::pair<bstarplus_tree_map_detail::range_key_t<Rng> const, bstarplus_tree_map_detail::range_mapped_t<Rng>>>>
requires (!bstarplus_tree_map_detail::is_allocator<Compare>) && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_map(std::from_range_t, Rng &&, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_map<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>, N, Compare, Alloc>;

template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_map_traits<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>>>, class Alloc>
requires bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_map(std::from_range_t, Rng &&, Alloc)
    -> bstarplus_tree_map<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>, N, std::less<bstarplus_tree_map_detail::range_key_t<Rng>>, Alloc>;
#endif

// -----------------------------------------------------------------------------
// Deduction guides: bstarplus_tree_multimap
// -----------------------------------------------------------------------------

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>>>,
          class Compare = std::less<bstarplus_tree_map_detail::iter_key_t<InputIt>>, class Alloc = std::allocator<std::pair<bstarplus_tree_map_detail::iter_key_t<InputIt> const, bstarplus_tree_map_detail::iter_mapped_t<InputIt>>>>
requires std::input_iterator<InputIt> && (!bstarplus_tree_map_detail::is_allocator<Compare>) && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_multimap(InputIt, InputIt, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_multimap<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>, N, Compare, Alloc>;

template <class InputIt, std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>>>, class Alloc>
requires std::input_iterator<InputIt> && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_multimap(InputIt, InputIt, Alloc)
    -> bstarplus_tree_multimap<bstarplus_tree_map_detail::iter_key_t<InputIt>, bstarplus_tree_map_detail::iter_mapped_t<InputIt>, N, std::less<bstarplus_tree_map_detail::iter_key_t<InputIt>>, Alloc>;

template <class Key, class T, std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<std::remove_const_t<Key>, T>>,
          class Compare = std::less<std::remove_const_t<Key>>, class Alloc = std::allocator<std::pair<std::remove_const_t<Key> const, T>>>
requires (!bstarplus_tree_map_detail::is_allocator<Compare>) && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_multimap(std::initializer_list<std::pair<Key, T>>, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_multimap<std::remove_const_t<Key>, T, N, Compare, Alloc>;

template <class Key, class T, std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<std::remove_const_t<Key>, T>>, class Alloc>
requires bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_multimap(std::initializer_list<std::pair<Key, T>>, Alloc)
    -> bstarplus_tree_multimap<std::remove_const_t<Key>, T, N, std::less<std::remove_const_t<Key>>, Alloc>;

#ifdef __cpp_lib_containers_ranges
template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>>>,
          class Compare = std::less<bstarplus_tree_map_detail::range_key_t<Rng>>, class Alloc = std::allocator<std::pair<bstarplus_tree_map_detail::range_key_t<Rng> const, bstarplus_tree_map_detail::range_mapped_t<Rng>>>>
requires (!bstarplus_tree_map_detail::is_allocator<Compare>) && bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_multimap(std::from_range_t, Rng &&, Compare = Compare(), Alloc = Alloc())
    -> bstarplus_tree_multimap<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>, N, Compare, Alloc>;

template <std::ranges::input_range Rng, std::size_t N = btree_default_fanout<bstarplus_tree_multimap_traits<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>>>, class Alloc>
requires bstarplus_tree_map_detail::is_allocator<Alloc>
bstarplus_tree_multimap(std::from_range_t, Rng &&, Alloc)
    -> bstarplus_tree_multimap<bstarplus_tree_map_detail::range_key_t<Rng>, bstarplus_tree_map_detail::range_mapped_t<Rng>, N, std::less<bstarplus_tree_map_detail::range_key_t<Rng>>, Alloc>;
#endif

// -----------------------------------------------------------------------------
// Non-member functions
//
// operator==, operator<=>, swap, and erase_if are namespace-scope templates in
// btree.hpp. They accept a `btree` parameter, and a `bstarplus_tree_map` argument is
// deduced through its unique base class.
// -----------------------------------------------------------------------------

} // namespace stdex

#include <memory_resource>

// -----------------------------------------------------------------------------
// PMR aliases
// -----------------------------------------------------------------------------

namespace stdex::pmr
{
template <class Key, class T, std::size_t N = stdex::btree_default_fanout<stdex::bstarplus_tree_map_traits<Key, T>>,
          class Compare = std::less<Key>>
using bstarplus_tree_map = stdex::bstarplus_tree_map<
    Key,
    T,
    N,
    Compare,
    std::pmr::polymorphic_allocator<std::pair<Key const, T>>>;

template <class Key, class T, std::size_t N = stdex::btree_default_fanout<stdex::bstarplus_tree_multimap_traits<Key, T>>,
          class Compare = std::less<Key>>
using bstarplus_tree_multimap = stdex::bstarplus_tree_multimap<
    Key,
    T,
    N,
    Compare,
    std::pmr::polymorphic_allocator<std::pair<Key const, T>>>;
} // namespace stdex::pmr

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

// -----------------------------------------------------------------------------
// std::format_kind Specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class Key, class T, std::size_t N, class Compare, class Alloc>
inline constexpr range_format format_kind<stdex::bstarplus_tree_map<Key, T, N, Compare, Alloc>> = range_format::map;

template <class Key, class T, std::size_t N, class Compare, class Alloc>
inline constexpr range_format format_kind<stdex::bstarplus_tree_multimap<Key, T, N, Compare, Alloc>> = range_format::map;
} // namespace std
#endif
