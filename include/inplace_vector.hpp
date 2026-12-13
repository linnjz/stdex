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

#include <algorithm>        // std::copy_n, std::equal, std::fill_n, std::move
#include <cassert>          // assert
#include <compare>          // std::lexicographical_compare_three_way
#include <concepts>         // std::constructible_from, std::input_iterator
#include <cstddef>          // std::size_t, std::ptrdiff_t
#include <cstring>          // std::memcpy, std::memmove, std::memset
#include <initializer_list> // std::initializer_list
#include <iterator>         // std::reverse_iterator, std::iter_reference_t
#include <memory>           // std::destroy, std::addressof, std::to_address
#include <ranges>           // std::ranges::subrange, std::ranges::begin/end
#include <type_traits>      // std::is_nothrow_move_constructible_v
#include <utility>          // std::forward, std::move, std::swap
#include <version>          // __cpp_lib_containers_ranges

#include "inplace_storage.hpp"
#include "optional.hpp"
#include "uninitialized_algorithms.hpp"

namespace stdex
{
/**
 * @brief Fixed-capacity contiguous container with a dynamic size (P0843).
 *
 * @details
 * Elements are embedded in the object; `T` need not be default-constructible.
 * Non-trivial values are constructed in place and destroyed on removal.
 *
 * Before C++26 only trivial values are usable in constant expressions; from
 * C++26 on, the `inplace_storage` holder and `std::start_lifetime` extend this
 * to every type the compiler can constant-evaluate.
 *
 * Growing past `capacity()` throws `std::bad_alloc`, matching `std::vector`'s
 * out-of-memory handling.
 *
 * @tparam T Element type.
 * @tparam N Maximum number of elements the container can hold.
 */
template <class T, std::size_t N>
class inplace_vector : private inplace_storage<inplace_storage_detail::storage_size_base, T, N>
{
  static_assert(std::is_object_v<T>, "containers require object value types ([container.requirements])");
  using base = inplace_storage<inplace_storage_detail::storage_size_base, T, N>;

public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  using value_type             = base::value_type;
  using pointer                = base::pointer;
  using const_pointer          = base::const_pointer;
  using reference              = base::reference;
  using const_reference        = base::const_reference;
  using size_type              = base::size_type;
  using difference_type        = base::difference_type;
  using iterator               = base::iterator;
  using const_iterator         = base::const_iterator;
  using reverse_iterator       = base::reverse_iterator;
  using const_reverse_iterator = base::const_reverse_iterator;

  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  constexpr inplace_vector() noexcept
      : base {}
  {
  }

  constexpr ~inplace_vector() requires std::is_trivially_destructible_v<T> = default;
  constexpr ~inplace_vector() noexcept
  requires (!std::is_trivially_destructible_v<T>)
  {
    std::destroy_n(data(), size());
  }

  constexpr inplace_vector(inplace_vector const &)             requires std::is_trivially_copy_constructible_v<T> = default;
  constexpr inplace_vector(inplace_vector &&)                  requires std::is_trivially_move_constructible_v<T> = default;
  constexpr inplace_vector &operator= (inplace_vector const &) requires std::is_trivially_copy_assignable_v<T>    = default;
  constexpr inplace_vector &operator= (inplace_vector &&)      requires std::is_trivially_move_assignable_v<T>    = default;

  constexpr inplace_vector(inplace_vector const &other)
      noexcept(std::is_nothrow_copy_constructible_v<value_type>)
  requires (!std::is_trivially_copy_constructible_v<T>)
      : base {}
  {
    (void) ::stdex::uninitialized_copy(other.begin(), other.end(), data(), data() + other.size());
    this->size_ = other.size();
  }

  constexpr inplace_vector(inplace_vector &&other)
      noexcept(std::is_nothrow_move_constructible_v<value_type>)
  requires (!std::is_trivially_move_constructible_v<T>)
      : base {}
  {
    (void) ::stdex::uninitialized_move(other.begin(), other.end(), data(), data() + other.size());
    this->size_ = other.size();
  }

  constexpr inplace_vector &operator= (inplace_vector const &other)
      noexcept(std::is_nothrow_copy_assignable_v<value_type> && std::is_nothrow_copy_constructible_v<value_type>)
  requires (!std::is_trivially_copy_assignable_v<T>)
  {
    if (this != std::addressof(other)) assign(other.begin(), other.end());
    return *this;
  }

  constexpr inplace_vector &operator= (inplace_vector &&other)
      noexcept(std::is_nothrow_move_assignable_v<value_type> && std::is_nothrow_move_constructible_v<value_type>)
  requires (!std::is_trivially_move_assignable_v<T>)
  {
    if (this != std::addressof(other)) assign(std::make_move_iterator(other.begin()), std::make_move_iterator(other.end()));
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr explicit inplace_vector(size_type const count)
      : inplace_vector {}
  {
    if (count > capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    (void) ::stdex::uninitialized_value_construct_n(data(), static_cast<difference_type>(count));
    this->size_ = count;
  }

  constexpr inplace_vector(size_type const count, const_reference value)
      : inplace_vector {}
  {
    if (count > capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    (void) ::stdex::uninitialized_fill_n(data(), static_cast<difference_type>(count), value);
    this->size_ = count;
  }

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  constexpr inplace_vector(InputIt first, Sentinel last)
      : inplace_vector {}
  {
    append_range(std::ranges::subrange { std::move(first), std::move(last) });
  }

  constexpr inplace_vector(std::initializer_list<value_type> ilist)
      : inplace_vector { ilist.begin(), ilist.end() }
  {
  }

#ifdef __cpp_lib_containers_ranges
  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr inplace_vector(std::from_range_t, R &&rg)
      : inplace_vector {}
  {
    append_range(std::forward<R>(rg));
  }
#endif

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr inplace_vector &operator= (std::initializer_list<value_type> ilist)
  {
    assign(ilist.begin(), ilist.end());
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  using base::operator[];
  using base::at;
  using base::front;
  using base::back;
  using base::data;

  // ---------------------------------------------------------------------------
  // Capacity
  // ---------------------------------------------------------------------------

  using base::empty;
  using base::max_size;
  using base::size;
  [[nodiscard]] static constexpr size_type capacity() noexcept { return N; }
  static constexpr void shrink_to_fit() noexcept { }
  static constexpr void reserve(size_type const count)
  {
    if (count > N) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  // ---------------------------------------------------------------------------
  // Iterators
  // ---------------------------------------------------------------------------

  using base::begin;
  using base::end;
  using base::rbegin;
  using base::rend;
  using base::cbegin;
  using base::cend;
  using base::crbegin;
  using base::crend;

private:
  // ---------------------------------------------------------------------------
  // Element lifetime and bulk assignment
  // ---------------------------------------------------------------------------

  /**
   * @brief Destroys the tail `[new_size, size())` and lowers the size.
   * 
   * @details
   * The `if constexpr` guard is not merely an optimization. For trivially
   * destructible `T`, elements are subobjects of the backing
   * `std::array<T, N>`; the array's trivial destructor already ends their
   * lifetimes, so destroying them explicitly is redundant.
   * 
   * MSVC's constant evaluator (cl.exe) still treats `std::destroy` and
   * `std::destroy_at` on those subobjects as ending their lifetimes, and the
   * later destruction of the parent `std::array` then fails with C2131:
   * "destroying an object that has already been destroyed".
   * 
   * The guard keeps constexpr uses (`clear`, `erase`, shrinking `resize`,
   * shrinking `assign`, `swap`) compiling on MSVC. GCC and Clang accept the
   * redundant calls, but the guard also skips pointless destructor loops.
   * 
   * The caller must pass `new_size <= size()`; debug builds assert it.
   */
  constexpr void destroy_from_(size_type const new_size) noexcept
  {
    assert(new_size <= size());
    if constexpr (!std::is_trivially_destructible_v<value_type>) {
      std::destroy(data() + static_cast<difference_type>(new_size), data() + static_cast<difference_type>(size()));
    }
    this->size_ = new_size;
  }

  constexpr bool try_memset_fill_n_from_(size_type index, size_type count, const_reference value)
  {
    constexpr bool memset_ok = uninitialized_detail::fill_memset_is_safe<decltype(data()), value_type>;
    constexpr bool zero_ok   = uninitialized_detail::fill_zero_memset_is_safe<decltype(data()), value_type>;

    if constexpr (memset_ok) {
      if (!std::is_constant_evaluated()) {
        uninitialized_detail::invoke_memset(data() + static_cast<difference_type>(index), value, count);
        return true;
      }
    } else if constexpr (zero_ok) {
      if (!std::is_constant_evaluated() && ::stdex::is_all_bits_zero(value)) {
        uninitialized_detail::invoke_zero_memset(data() + static_cast<difference_type>(index), count);
        return true;
      }
    }
    return false;
  }

  template <class... Args>
  constexpr void emplace_at_unchecked_(size_type i, Args &&...args) noexcept(std::is_nothrow_constructible_v<value_type, Args...>)
  {
    std::construct_at(data() + static_cast<difference_type>(i), std::forward<Args>(args)...);
    this->size_ = i + 1;
  }

  template <std::forward_iterator InputIt>
  requires std::assignable_from<value_type &, std::iter_reference_t<InputIt>> &&
           std::constructible_from<value_type, std::iter_reference_t<InputIt>>
  constexpr void assign_forward_(InputIt first, size_type const count)
  {
    size_type const old    = size();
    size_type const common = count < old ? count : old;

    (void) std::copy_n(first, static_cast<difference_type>(common), data());
    if (count > old) {
      std::ranges::advance(first, static_cast<difference_type>(common));

      if constexpr (uninitialized_detail::iter_copy_cat<InputIt, value_type *>::bitcopy_constructible) {
        if (!std::is_constant_evaluated()) {
          (void) uninitialized_detail::invoke_memcpy(
              first, first + static_cast<difference_type>(count - old),
              data() + static_cast<difference_type>(old), data() + static_cast<difference_type>(count));
          this->size_ = count;
          return;
        }
      }

      for (size_type i = old; i < count; ++i, ++first) {
        emplace_at_unchecked_(i, *first);
      }
    } else if (count < old) {
      destroy_from_(count);
    }
  }

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  requires std::assignable_from<value_type &, std::iter_reference_t<InputIt>> &&
           std::constructible_from<value_type, std::iter_reference_t<InputIt>>
  constexpr void assign_input_(InputIt first, Sentinel last)
  {
    size_type i { 0 };
    size_type const old = size();
    for (; i < old && first != last; ++i, ++first) data()[i] = *first;
    if (i == old) {
      for (; first != last; ++first) emplace_back(*first); // capacity-checked, size tracked
    } else {
      destroy_from_(i);
    }
  }

public:
  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  requires std::constructible_from<value_type, std::iter_reference_t<InputIt>>
  constexpr void assign(InputIt first, Sentinel last)
  {
    if constexpr (std::assignable_from<value_type &, std::iter_reference_t<InputIt>>) {
      if constexpr (std::forward_iterator<InputIt>) {
        size_type const count = static_cast<size_type>(std::ranges::distance(first, last));
        if (count > capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
        assign_forward_(first, count);
      } else {
        assign_input_(first, last);
      }
    } else {
      if constexpr (std::forward_iterator<InputIt>) {
        size_type const count = static_cast<size_type>(std::ranges::distance(first, last));
        if (count > capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
        clear();
        for (; first != last; ++first) (void) unchecked_emplace_back(*first); // capacity pre-checked
      } else {
        clear();
        for (; first != last; ++first) (void) emplace_back(*first); // count unknown: keep per-element check
      }
    }
  }

  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr void assign_range(R &&rg)
  {
    assign(std::ranges::begin(rg), std::ranges::end(rg));
  }

  constexpr void assign(size_type const count, const_reference value)
  {
    if (count > capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();

    value_type const copy(value);
    if constexpr (std::is_assignable_v<value_type &, const_reference>) {
      size_type const old    = size();
      size_type const common = count < old ? count : old;

      (void) std::fill_n(data(), static_cast<difference_type>(common), copy);

      if (count > old) {
        if (try_memset_fill_n_from_(old, count - old, copy)) {
          this->size_ = count;
        } else {
          for (size_type i = old; i < count; ++i) emplace_at_unchecked_(i, copy);
        }
      }
      if (count < old) {
        destroy_from_(count);
      }
    } else {
      clear();
      for (size_type i = 0; i < count; ++i) emplace_at_unchecked_(i, copy);
    }
  }

  constexpr void assign(std::initializer_list<value_type> ilist) { assign(ilist.begin(), ilist.end()); }

private:
  constexpr size_type resize_prepare_(size_type const count)
  {
    if (count > capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    size_type const old = size();
    if (count < old) {
      destroy_from_(count);
    }
    return old;
  }

public:
  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  constexpr void resize(size_type const count)
  requires std::default_initializable<value_type>
  {
    size_type const old = resize_prepare_(count);
    if (count <= old) return;
    // Strong guarantee: uninitialized_value_construct_n rolls back (backout)
    // on throw, and still takes the zero-memset fast path for scalars.
    (void) ::stdex::uninitialized_value_construct_n(data() + static_cast<difference_type>(old),
                                                    static_cast<difference_type>(count - old));
    this->size_ = count;
  }

  constexpr void resize(size_type const count, const_reference value)
  {
    size_type const old = resize_prepare_(count);
    if (count <= old) return;
    (void) ::stdex::uninitialized_fill_n(data() + static_cast<difference_type>(old),
                                         static_cast<difference_type>(count - old), value);
    this->size_ = count;
  }

  template <class... Args>
  requires std::constructible_from<value_type, Args...>
  constexpr reference unchecked_emplace_back(Args &&...args) noexcept(std::is_nothrow_constructible_v<value_type, Args...>)
  {
    size_type const index = size();
    assert(index < capacity());
    value_type &element = *std::construct_at(data() + static_cast<difference_type>(index), std::forward<Args>(args)...);
    this->size_ = index + 1;
    return element;
  }

  constexpr reference unchecked_push_back(const_reference value) noexcept(noexcept(unchecked_emplace_back(value)))
  {
    assert(size() < capacity());
    return unchecked_emplace_back(value);
  }

  constexpr reference unchecked_push_back(value_type &&value) noexcept(noexcept(unchecked_emplace_back(std::move(value))))
  {
    assert(size() < capacity());
    return unchecked_emplace_back(std::move(value));
  }

  template <class... Args>
  requires std::constructible_from<value_type, Args...>
  constexpr reference emplace_back(Args &&...args)
  {
    if (size() == capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    return unchecked_emplace_back(std::forward<Args>(args)...);
  }

  constexpr reference push_back(const_reference value) { return emplace_back(value); }

  constexpr reference push_back(value_type &&value) { return emplace_back(std::move(value)); }

  template <class... Args>
  requires std::constructible_from<value_type, Args...>
  [[nodiscard]] constexpr stdex::optional<value_type &> try_emplace_back(Args &&...args)
      noexcept(noexcept(unchecked_emplace_back(std::forward<Args>(args)...)))
  {
    if (size() == capacity()) {
      return stdex::nullopt;
    }
    reference element = unchecked_emplace_back(std::forward<Args>(args)...);
    return element;
  }

  [[nodiscard]] constexpr stdex::optional<value_type &> try_push_back(const_reference value)
      noexcept(noexcept(try_emplace_back(value)))
  {
    return try_emplace_back(value);
  }

  [[nodiscard]] constexpr stdex::optional<value_type &> try_push_back(value_type &&value)
      noexcept(noexcept(try_emplace_back(std::move(value))))
  {
    return try_emplace_back(std::move(value));
  }

  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr void append_range(R &&rg)
  {
    if constexpr (std::ranges::sized_range<R> || std::ranges::forward_range<R>) {
      size_type const count = static_cast<size_type>(std::ranges::distance(rg));
      size_type const old   = size();
      if (count > capacity() - old) [[unlikely]] inplace_storage_detail::throw_bad_alloc();

      if constexpr (uninitialized_detail::iter_copy_cat<std::ranges::iterator_t<R>, value_type *>::bitcopy_constructible) {
        if (!std::is_constant_evaluated()) {
          if (count != 0) {
            auto const src = std::ranges::begin(rg);
            (void) uninitialized_detail::invoke_memcpy(
                src, src + static_cast<difference_type>(count),
                data() + static_cast<difference_type>(old), data() + static_cast<difference_type>(old + count));
          }
          this->size_ = old + count;
          return;
        }
      }
      for (auto &&value : rg) (void) unchecked_emplace_back(std::forward<decltype(value)>(value));
    } else {
      for (auto &&value : rg) (void) emplace_back(std::forward<decltype(value)>(value));
    }
  }

  constexpr void pop_back() noexcept
  {
    assert(!empty());
    destroy_from_(size() - 1);
  }

  template <class... Args>
  requires std::constructible_from<value_type, Args...> && std::movable<value_type>
  constexpr iterator emplace(const_iterator position, Args &&...args)
  {
    size_type const old = size();
    if (old == capacity()) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    size_type const index = static_cast<size_type>(position - cbegin());

    if constexpr (uninitialized_detail::iter_move_cat<value_type *, value_type *>::bitcopy_constructible && std::is_trivially_destructible_v<value_type>) {
      if (!std::is_constant_evaluated()) {
        value_type temp(std::forward<Args>(args)...);
        std::memmove(static_cast<void *>(data() + index + 1),
                     static_cast<void const *>(data() + index), (old - index) * sizeof(value_type));
        (void) std::construct_at(data() + static_cast<difference_type>(index), std::move(temp));
        this->size_ = old + 1;
        return begin() + index;
      }
    }

    (void) unchecked_emplace_back(std::forward<Args>(args)...);
    iterator const inserted = begin() + static_cast<difference_type>(index);
    std::rotate(inserted, end() - 1, end());
    return inserted;
  }

  constexpr iterator insert(const_iterator position, const_reference value)
  {
    return emplace(position, value);
  }

  constexpr iterator insert(const_iterator position, value_type &&value)
  {
    return emplace(position, std::move(value));
  }

  constexpr iterator insert(const_iterator position, size_type const count, const_reference value)
  requires std::movable<value_type>
  {
    size_type const old = size();
    if (count > capacity() - old) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    size_type const index = static_cast<size_type>(position - cbegin());
    if (count == 0) [[unlikely]] return begin() + static_cast<difference_type>(index);

    if constexpr (uninitialized_detail::iter_move_cat<value_type *, value_type *>::bitcopy_constructible && std::is_trivially_destructible_v<value_type>) {
      if (!std::is_constant_evaluated()) {
        value_type const copy(value); // value may alias an element shifted by memmove
        std::memmove(static_cast<void *>(data() + index + count),
                     static_cast<void const *>(data() + index), (old - index) * sizeof(value_type));
        if (!try_memset_fill_n_from_(index, count, copy)) {
          (void) ::stdex::uninitialized_fill_n(data() + static_cast<difference_type>(index),
                                               static_cast<difference_type>(count), copy);
        }
        this->size_ = old + count;
        return begin() + index;
      }
    }

    for (size_type i = 0; i < count; ++i) (void) unchecked_emplace_back(value);
    std::rotate(begin() + static_cast<difference_type>(index), end() - static_cast<difference_type>(count), end());
    return begin() + static_cast<difference_type>(index);
  }

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  requires std::constructible_from<value_type, std::iter_reference_t<InputIt>> && std::movable<value_type>
  constexpr iterator insert(const_iterator position, InputIt first, Sentinel last)
  {
    size_type const old   = size();
    size_type const index = static_cast<size_type>(position - cbegin());

    if constexpr (std::forward_iterator<InputIt>) {
      size_type const count = static_cast<size_type>(std::ranges::distance(first, last));
      if (count > capacity() - old) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
      if (count == 0) [[unlikely]] return begin() + static_cast<difference_type>(index);

      constexpr bool can_relocate = uninitialized_detail::iter_move_cat<value_type *, value_type *>::bitcopy_constructible && std::is_trivially_destructible_v<value_type>;
      constexpr bool can_copy_in  = uninitialized_detail::iter_copy_cat<InputIt, value_type *>::bitcopy_constructible;

      if constexpr (can_relocate && can_copy_in) {
        if (!std::is_constant_evaluated()) {
          std::memmove(static_cast<void *>(data() + index + count),
                       static_cast<void const *>(data() + index), (old - index) * sizeof(value_type));
          std::memcpy(static_cast<void *>(data() + index), std::to_address(first), count * sizeof(value_type));
          this->size_ = old + count;
          return begin() + static_cast<difference_type>(index);
        }
      }
      for (; first != last; ++first) (void) unchecked_emplace_back(*first);
    } else {
      for (; first != last; ++first) (void) emplace_back(*first);
    }
    std::rotate(begin() + static_cast<difference_type>(index), begin() + static_cast<difference_type>(old), end());
    return begin() + static_cast<difference_type>(index);
  }

  template <inplace_storage_detail::container_compatible_range<value_type> R>
  requires std::movable<value_type>
  constexpr iterator insert_range(const_iterator position, R &&rg)
  {
    return insert(position, std::ranges::begin(rg), std::ranges::end(rg));
  }

  constexpr iterator insert(const_iterator position, std::initializer_list<value_type> ilist)
  requires std::movable<value_type>
  {
    return insert(position, ilist.begin(), ilist.end());
  }

  constexpr iterator erase(const_iterator position) noexcept(std::is_nothrow_move_assignable_v<value_type>)
  requires std::movable<value_type>
  {
    return erase(position, position + 1);
  }

  constexpr iterator erase(const_iterator first, const_iterator last) noexcept(std::is_nothrow_move_assignable_v<value_type>)
  requires std::movable<value_type>
  {
    size_type const old   = size();
    size_type const index = static_cast<size_type>(first - cbegin());
    size_type const count = static_cast<size_type>(last - first);
    if (count == 0) [[unlikely]] return begin() + static_cast<difference_type>(index);
    std::move(data() + static_cast<difference_type>(index + count),
              data() + static_cast<difference_type>(old), data() + static_cast<difference_type>(index));
    destroy_from_(old - count);
    return begin() + static_cast<difference_type>(index);
  }

  constexpr void clear() noexcept { destroy_from_(0); }

  constexpr void swap(inplace_vector &other) noexcept(std::is_nothrow_swappable_v<value_type> && std::is_nothrow_move_constructible_v<value_type>)
  requires std::swappable<value_type>
  {
    if (this == std::addressof(other)) return;

    inplace_vector *const smaller = other.size() < size() ? std::addressof(other) : this;
    inplace_vector *const bigger  = other.size() < size() ? this : std::addressof(other);
    size_type const common        = smaller->size();
    size_type const extra         = bigger->size();

    std::swap_ranges(smaller->data(), smaller->data() + common, bigger->data());

    if constexpr (uninitialized_detail::iter_move_cat<value_type *, value_type *>::bitcopy_constructible && std::is_trivially_destructible_v<value_type>) {
      if (!std::is_constant_evaluated()) {
        (void) uninitialized_detail::invoke_memcpy(bigger->data() + common, bigger->data() + extra,
                                                   smaller->data() + common, smaller->data() + extra);
        smaller->size_ = extra;
        bigger->destroy_from_(common);
        return;
      }
    }

    for (size_type i = common; i < extra; ++i) {
      (void) std::construct_at(smaller->data() + i, std::move((*bigger)[i]));
      smaller->size_ = i + 1;
    }
    bigger->destroy_from_(common);
  }

  friend constexpr void swap(inplace_vector &lhs, inplace_vector &rhs) noexcept(noexcept(lhs.swap(rhs)))
  {
    lhs.swap(rhs);
  }

  // ---------------------------------------------------------------------------
  // Comparison
  // ---------------------------------------------------------------------------

  friend constexpr bool operator== (inplace_vector const &lhs, inplace_vector const &rhs)
  requires std::equality_comparable<value_type>
  {
    return lhs.size() == rhs.size() && std::equal(lhs.begin(), lhs.end(), rhs.begin());
  }

  friend constexpr auto operator<=> (inplace_vector const &lhs, inplace_vector const &rhs)
  requires requires (value_type const &lhs_value, value_type const &rhs_value) {
    inplace_storage_detail::synth_three_way(lhs_value, rhs_value);
  }
  {
    return std::lexicographical_compare_three_way(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), inplace_storage_detail::synth_three_way);
  }
};

/**
 * @brief Zero-capacity `inplace_vector` specialization.
 *
 * @details
 * The container is permanently empty. Any operation that would need storage
 * throws `std::bad_alloc`, the `try_*` modifiers return `stdex::nullopt`, and
 * both `pop_back()` and erasing a non-empty range assert. All instances
 * compare equal.
 *
 * @tparam T Element type.
 */
template <class T>
class inplace_vector<T, 0> : private inplace_storage<inplace_storage_detail::storage_no_size_base, T, 0>
{
  static_assert(std::is_object_v<T>, "containers require object value types ([container.requirements])");
  using base = inplace_storage<inplace_storage_detail::storage_no_size_base, T, 0>;

public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  using typename base::value_type;
  using typename base::pointer;
  using typename base::const_pointer;
  using typename base::reference;
  using typename base::const_reference;
  using typename base::size_type;
  using typename base::difference_type;
  using typename base::iterator;
  using typename base::const_iterator;
  using typename base::reverse_iterator;
  using typename base::const_reverse_iterator;

  // Element access, capacity, and iterators are inherited empty from the base.
  using base::operator[];
  using base::at;
  using base::front;
  using base::back;
  using base::data;
  using base::empty;
  using base::max_size;
  using base::size;
  using base::begin;
  using base::end;
  using base::rbegin;
  using base::rend;
  using base::cbegin;
  using base::cend;
  using base::crbegin;
  using base::crend;

  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  constexpr inplace_vector() noexcept                          = default;
  constexpr ~inplace_vector()                                  = default;
  constexpr inplace_vector(inplace_vector const &)             = default;
  constexpr inplace_vector(inplace_vector &&)                  = default;
  constexpr inplace_vector &operator= (inplace_vector const &) = default;
  constexpr inplace_vector &operator= (inplace_vector &&)      = default;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr explicit inplace_vector(size_type const count)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  constexpr inplace_vector(size_type const count, const_reference)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  constexpr inplace_vector(InputIt first, Sentinel last)
  {
    if (first != last) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  constexpr inplace_vector(std::initializer_list<value_type> ilist)
  {
    if (ilist.size() != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

#ifdef __cpp_lib_containers_ranges
  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr inplace_vector(std::from_range_t, R &&rg)
  {
    if (std::ranges::begin(rg) != std::ranges::end(rg)) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }
#endif

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr inplace_vector &operator=(std::initializer_list<value_type> ilist)
  {
    if (ilist.size() != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    return *this;
  }

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  constexpr void assign(InputIt first, Sentinel last)
  {
    if (first != last) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr void assign_range(R &&rg)
  {
    if (std::ranges::begin(rg) != std::ranges::end(rg)) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  constexpr void assign(size_type const count, const_reference)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  constexpr void assign(std::initializer_list<value_type> ilist)
  {
    if (ilist.size() != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  // ---------------------------------------------------------------------------
  // Capacity
  // ---------------------------------------------------------------------------

  [[nodiscard]] static constexpr size_type capacity() noexcept { return 0; }
  static constexpr void shrink_to_fit() noexcept {}

  static constexpr void reserve(size_type const count)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  constexpr void resize(size_type const count)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  constexpr void resize(size_type const count, const_reference)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  template <class... Args>
  constexpr reference emplace_back(Args &&...) { inplace_storage_detail::throw_bad_alloc(); }
  constexpr reference push_back(const_reference) { inplace_storage_detail::throw_bad_alloc(); }

  constexpr reference push_back(value_type &&) { inplace_storage_detail::throw_bad_alloc(); }

  template <class... Args>
  [[nodiscard]] constexpr stdex::optional<value_type &> try_emplace_back(Args &&...) noexcept
  {
    return stdex::nullopt;
  }

  [[nodiscard]] constexpr stdex::optional<value_type &> try_push_back(const_reference) noexcept
  {
    return try_emplace_back();
  }

  [[nodiscard]] constexpr stdex::optional<value_type &> try_push_back(value_type &&) noexcept
  {
    return try_emplace_back();
  }

  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr void append_range(R &&rg)
  {
    if (std::ranges::begin(rg) != std::ranges::end(rg)) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
  }

  constexpr void pop_back() noexcept { assert(false && "inplace_vector<T, 0>::pop_back on empty"); }

  template <class... Args>
  constexpr iterator emplace(const_iterator, Args &&...) { inplace_storage_detail::throw_bad_alloc(); }
  constexpr iterator insert(const_iterator, const_reference) { inplace_storage_detail::throw_bad_alloc(); }
  constexpr iterator insert(const_iterator, value_type &&) { inplace_storage_detail::throw_bad_alloc(); }
  constexpr iterator insert(const_iterator, size_type const count, const_reference)
  {
    if (count != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    return nullptr;
  }
  template <std::input_iterator InputIt, std::sentinel_for<InputIt> Sentinel>
  constexpr iterator insert(const_iterator, InputIt first, Sentinel last)
  {
    if (first != last) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    return nullptr;
  }
  template <inplace_storage_detail::container_compatible_range<value_type> R>
  constexpr iterator insert_range(const_iterator, R &&rg)
  {
    if (std::ranges::begin(rg) != std::ranges::end(rg)) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    return nullptr;
  }
  constexpr iterator insert(const_iterator, std::initializer_list<value_type> ilist)
  {
    if (ilist.size() != 0) [[unlikely]] inplace_storage_detail::throw_bad_alloc();
    return nullptr;
  }

  constexpr iterator erase(const_iterator) noexcept { assert(false && "erase on empty inplace_vector"); return nullptr; }
  constexpr iterator erase(const_iterator first, const_iterator last) noexcept
  {
    assert(first == last && "erase range on empty inplace_vector");
    (void) first;
    (void) last;
    return nullptr;
  }

  constexpr void clear() noexcept {}
  constexpr void swap(inplace_vector &) noexcept {}
  friend constexpr void swap(inplace_vector &, inplace_vector &) noexcept {}

  // ---------------------------------------------------------------------------
  // Comparison
  // ---------------------------------------------------------------------------

  friend constexpr bool operator==(inplace_vector const &, inplace_vector const &) noexcept { return true; }
  friend constexpr auto operator<=>(inplace_vector const &, inplace_vector const &) noexcept
  {
    return std::strong_ordering::equal;
  }
};

// -----------------------------------------------------------------------------
// Non-member functions: erase/erase_if
// -----------------------------------------------------------------------------

template <class T, std::size_t N, class U = T>
constexpr typename inplace_vector<T, N>::size_type erase(inplace_vector<T, N> &container, U const &value)
{
  if (container.empty()) return 0;
  auto const removed = std::remove(container.begin(), container.end(), value);
  auto const count   = static_cast<typename inplace_vector<T, N>::size_type>(container.end() - removed);
  container.erase(removed, container.end());
  return count;
}

template <class T, std::size_t N, class Predicate>
constexpr typename inplace_vector<T, N>::size_type erase_if(inplace_vector<T, N> &container, Predicate predicate)
{
  if (container.empty()) return 0;
  auto const removed = std::remove_if(container.begin(), container.end(), predicate);
  auto const count   = static_cast<typename inplace_vector<T, N>::size_type>(container.end() - removed);
  container.erase(removed, container.end());
  return count;
}
} // namespace stdex

// -----------------------------------------------------------------------------
// std::format_kind Specialization
// -----------------------------------------------------------------------------

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

namespace std
{
// Opts `inplace_vector` into sequence formatting, `[a, b, c]`.
template <class T, std::size_t N>
inline constexpr range_format format_kind<stdex::inplace_vector<T, N>> = range_format::sequence;
} // namespace std

#endif
