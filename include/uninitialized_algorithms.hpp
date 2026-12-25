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

#include <array>       // std::array
#include <cassert>     // assert
#include <concepts>    // std::constructible_from
#include <cstddef>     // std::size_t, std::byte
#include <cstdint>     // std::uint8_t, ...
#include <cstring>     // std::memcpy, std::memset
#include <iterator>    // std::contiguous_iterator, std::iter_difference_t, std::iter_value_t,
#include <memory>      // std::to_address, std::construct_at, std::destroy
#include <new>         // ::new (placement)
#include <type_traits> // std::is_same_v, std::remove_const_t, ...
#include <utility>     // std::forward, std::move, std::pair

#include "bit.hpp"

#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wattributes"
#elif defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wattributes"
#elif defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 5030)
#endif

namespace stdex
{
namespace uninitialized_detail
{
template <class T>
struct unwrap_enum
{
  using type = T;
};

template <class T>
requires (std::is_enum_v<T>)
struct unwrap_enum<T>
{
  using type = std::underlying_type_t<T>;
};

template <class T>
using unwrap_enum_t = typename unwrap_enum<T>::type;

template <class DestRef, class SourceRef>
concept is_trivially_assignable_returning_same_reference =
    std::is_trivially_assignable_v<DestRef, SourceRef> &&
    requires { { std::declval<DestRef>() = std::declval<SourceRef>() } -> std::same_as<DestRef>; };

template <class Source, class Dest>
concept is_pointer_address_convertible = std::disjunction_v<std::is_void<Source>, std::is_void<Dest>,
                       std::is_same<std::remove_cv_t<Source>, std::remove_cv_t<Dest>>,
                       std::is_pointer_interconvertible_base_of<Dest, Source>>;

template <class Iter>
using iter_ref_t = std::iter_reference_t<Iter>;

template <class Iter>
using iter_value_t = std::iter_value_t<Iter>;

template <class Iter>
concept iterator_is_contiguous = std::contiguous_iterator<Iter>;

template <class Iter>
concept iterator_is_volatile = std::is_volatile_v<std::remove_reference_t<iter_ref_t<Iter>>>;

template <class Iter1, class Iter2>
concept iterators_are_contiguous = iterator_is_contiguous<Iter1> && iterator_is_contiguous<Iter2>;

template <class Iter>
concept iterator_yields_mutable_value_reference = std::same_as<iter_ref_t<Iter>, iter_value_t<Iter>&>;

template <class Source, class Dest, class SourceRef, class DestRef>
struct trivial_category
{
  using unwarp_source = unwrap_enum_t<Source>;
  using unwarp_dest   = unwrap_enum_t<Dest>;

  static constexpr bool same_size_and_compatible = std::conjunction_v<
      std::bool_constant<sizeof(Source) == sizeof(Dest)>,
      std::bool_constant<(std::is_same_v<bool, unwarp_source> >= std::is_same_v<bool, unwarp_dest>)>,
      std::disjunction<std::is_same<unwarp_source, unwarp_dest>,
                       std::conjunction<std::is_integral<unwarp_source>, std::is_integral<unwarp_dest>>,
                       std::conjunction<std::is_floating_point<unwarp_source>, std::is_floating_point<unwarp_dest>>>>;

  static constexpr bool bitcopy_constructible = std::conjunction_v<
      std::bool_constant<same_size_and_compatible>,
      std::is_trivially_constructible<Dest, SourceRef>>; // UB is ok, not set is_trivially_destructible

  static constexpr bool bitcopy_assignable = same_size_and_compatible &&
    is_trivially_assignable_returning_same_reference<DestRef, SourceRef>;
};

template <class Source, class Dest, class SourceRef, class DestRef>
struct trivial_category<Source *, Dest *, SourceRef, DestRef>
{
  static constexpr bool bitcopy_constructible = is_pointer_address_convertible<Source, Dest> &&
    std::is_trivially_constructible_v<Dest *, SourceRef>; // UB is ok, not set is_trivially_destructible_v

  static constexpr bool bitcopy_assignable = is_pointer_address_convertible<Source, Dest> &&
    is_trivially_assignable_returning_same_reference<DestRef, SourceRef>;
};

struct false_trivial_category
{
  static constexpr bool bitcopy_constructible = false;
  static constexpr bool bitcopy_assignable    = false;
};

template <class SourceIt, class DestIt, bool AreContiguous = iterators_are_contiguous<SourceIt, DestIt> &&
                                                             !iterator_is_volatile<SourceIt> &&
                                                             !iterator_is_volatile<DestIt>>
struct iter_move_cat : trivial_category<iter_value_t<SourceIt>,
                                        iter_value_t<DestIt>,
                                        std::remove_reference_t<iter_ref_t<SourceIt>> &&,
                                        iter_ref_t<DestIt>>
{
};

template <class SourceIt, class DestIt>
struct iter_move_cat<SourceIt, DestIt, false> : false_trivial_category
{
};

template <class SourceIt, class DestIt>
struct iter_move_cat<std::move_iterator<SourceIt>, DestIt, false> : iter_move_cat<SourceIt, DestIt>
{
};

template <class SourceIt, class DestIt, bool AreContiguous = iterators_are_contiguous<SourceIt, DestIt> &&
                                                             !iterator_is_volatile<SourceIt> &&
                                                             !iterator_is_volatile<DestIt>>
struct iter_copy_cat : trivial_category<iter_value_t<SourceIt>,
                                        iter_value_t<DestIt>,
                                        iter_ref_t<SourceIt>,
                                        iter_ref_t<DestIt>>
{
};

template <class SourceIt, class DestIt>
struct iter_copy_cat<SourceIt, DestIt, false> : false_trivial_category
{
};

template <class SourceIt, class DestIt>
struct iter_copy_cat<std::move_iterator<SourceIt>, DestIt, false> : iter_move_cat<SourceIt, DestIt>
{
};

template <class Sent, class It>
concept sized_or_unreachable_sentinel_for =
    std::sized_sentinel_for<Sent, It> || std::same_as<Sent, std::unreachable_sentinel_t>;

template <class It>
constexpr auto to_address_unwrap(It const &it) noexcept
{
  if constexpr (requires { it.base(); }) {
    return std::to_address(it.base());
  } else {
    return std::to_address(it);
  }
}

template <class InIt, class InSent, class OutIt, class OutSent>
[[nodiscard]]
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::forceinline, gnu::always_inline]]
#endif
auto invoke_memcpy(InIt first, InSent last, OutIt dest_first, OutSent dest_last)
    -> std::ranges::in_out_result<InIt, OutIt>
{
  constexpr bool sized_src = std::sized_sentinel_for<InSent, InIt>;
  constexpr bool sized_dst = std::sized_sentinel_for<OutSent, OutIt>;
  static_assert(sized_src || sized_dst, "invoke_memcpy requires at least one sized side");

  std::ptrdiff_t n = 0;
  if constexpr (sized_src && sized_dst) {
    std::ptrdiff_t const src_n = static_cast<std::ptrdiff_t>(last - first);
    std::ptrdiff_t const dst_n = static_cast<std::ptrdiff_t>(dest_last - dest_first);
    n = src_n < dst_n ? src_n : dst_n;
  } else if constexpr (sized_src) {
    n = static_cast<std::ptrdiff_t>(last - first);
  } else {
    n = static_cast<std::ptrdiff_t>(dest_last - dest_first);
  }

  if (n <= 0) [[unlikely]] {
    return { first, dest_first };
  }

  std::memcpy(static_cast<void *>(to_address_unwrap(dest_first)),
                static_cast<void const *>(to_address_unwrap(first)),
                static_cast<std::size_t>(n) * sizeof(std::iter_value_t<OutIt>));

  return { first + static_cast<std::iter_difference_t<InIt>>(n),
           dest_first + static_cast<std::iter_difference_t<OutIt>>(n) };
}

template <class OutIt, class T, bool = iterator_is_contiguous<OutIt>>
constexpr bool fill_memset_is_safe = std::conjunction_v<std::is_scalar<T>,
    std::bool_constant<byte_sized_scalar<std::iter_value_t<OutIt>>>,
    std::negation<std::is_volatile<std::remove_reference_t<std::iter_reference_t<OutIt>>>>,
    std::is_assignable<std::iter_reference_t<OutIt>, T const &>>;

template <class OutIt, class T>
constexpr bool fill_memset_is_safe<OutIt, T, false> = false;

template <class OutIt, class T, bool = iterator_is_contiguous<OutIt>>
constexpr bool fill_zero_memset_is_safe = std::conjunction_v<std::is_scalar<T>,
    std::is_scalar<std::iter_value_t<OutIt>>,
    std::negation<std::is_member_pointer<std::iter_value_t<OutIt>>>,
    std::negation<std::is_volatile<std::remove_reference_t<std::iter_reference_t<OutIt>>>>,
    std::is_assignable<std::iter_reference_t<OutIt>, T const &>>;

template <class OutIt, class T>
constexpr bool fill_zero_memset_is_safe<OutIt, T, false> = false;

template <class OutIt, class T>
void invoke_memset(OutIt dest_first, T const &val, std::size_t count)
{
  using value_type = std::iter_value_t<OutIt>;
  static_assert(sizeof(value_type) == sizeof(unsigned char));
  value_type dest_val = static_cast<value_type>(val);
  std::memset(static_cast<void *>(to_address_unwrap(dest_first)), static_cast<unsigned char>(dest_val), count);
}

template <class OutIt>
void invoke_zero_memset(OutIt dest_first, std::size_t count)
{
  std::memset(static_cast<void *>(to_address_unwrap(dest_first)), 0, count * sizeof(std::iter_value_t<OutIt>));
}

template <class OutIt, bool = iterator_is_contiguous<OutIt>>
constexpr bool use_memset_value_construct = std::conjunction_v<
    std::is_scalar<std::iter_value_t<OutIt>>,
    std::negation<std::is_volatile<std::remove_reference_t<std::iter_reference_t<OutIt>>>>,
    std::negation<std::is_member_pointer<std::iter_value_t<OutIt>>>>;

template <class OutIt>
constexpr bool use_memset_value_construct<OutIt, false> = false;
} // namespace uninitialized_detail

template <class Alloc, class Ptr, class... Args>
concept has_custom_construct = requires (Alloc &a, Ptr p, Args &&...args) {
  a.construct(p, std::forward<Args>(args)...);
};

template <class Alloc, class Ptr>
concept has_custom_destroy = requires (Alloc &a, Ptr p) {
  a.destroy(p);
};

template <class T>
#if defined(__cpp_lib_constexpr_new)
constexpr
#endif
void default_construct_in_place(T &obj) noexcept(std::is_nothrow_default_constructible_v<T>)
{
  ::new (static_cast<void *>(std::addressof(obj))) T;
}

template <class T, class... Args>
constexpr void construct_in_place(T &obj, Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...>)
{
#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wsign-conversion"
#elif defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wsign-conversion"
#endif
  if (std::is_constant_evaluated()) {
    std::construct_at(std::addressof(obj), std::forward<Args>(args)...);
  } else {
    ::new (static_cast<void *>(std::addressof(obj))) T(std::forward<Args>(args)...);
  }
#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#endif
}

template <class NoThrowForwardIt>
struct [[nodiscard]] uninitialized_backout
{
  constexpr explicit uninitialized_backout(NoThrowForwardIt dest)
      : first_ { dest }
      , last_ { dest }
  {
  }

  constexpr uninitialized_backout(NoThrowForwardIt first, NoThrowForwardIt last)
      : first_ { first }
      , last_ { last }
  {
  }

  uninitialized_backout(uninitialized_backout const &)             = delete;
  uninitialized_backout &operator= (uninitialized_backout const &) = delete;

  constexpr ~uninitialized_backout() noexcept
  {
    if constexpr (!std::is_trivially_destructible_v<std::iter_value_t<NoThrowForwardIt>>) {
      std::destroy(first_, last_);
    }
  }

  template <class... Args>
  constexpr void emplace_back(Args &&...args) noexcept(
      noexcept(construct_in_place(*last_, std::forward<Args>(args)...)) && noexcept(++last_))
  {
    construct_in_place(*last_, std::forward<Args>(args)...);
    ++last_;
  }

#if defined(__cpp_lib_constexpr_new)
  constexpr
#endif
  void emplace_default() noexcept(noexcept(default_construct_in_place(*last_)) && noexcept(++last_))
  {
    default_construct_in_place(*last_);
    ++last_;
  }

  constexpr NoThrowForwardIt release() noexcept
  {
    first_ = last_;
    return last_;
  }

  constexpr NoThrowForwardIt const &last() noexcept { return last_;  }

private:
  NoThrowForwardIt first_;
  NoThrowForwardIt last_;
};

template <class Allocator, class OutIt>
struct [[nodiscard]] uninitialized_backout_al
{
private:
  using allocator_traits = std::allocator_traits<Allocator>;
  using value_type       = typename allocator_traits::value_type;

public:
  constexpr explicit uninitialized_backout_al(OutIt dest, Allocator &alloc)
      : first_ { dest }
      , last_ { dest }
      , alloc_ { alloc }
  {
  }

  uninitialized_backout_al(uninitialized_backout_al const &)             = delete;
  uninitialized_backout_al &operator= (uninitialized_backout_al const &) = delete;

  constexpr ~uninitialized_backout_al() noexcept
  {
    if constexpr (std::disjunction_v<std::negation<std::is_trivially_destructible<value_type>>,
                                     std::bool_constant<has_custom_destroy<Allocator, value_type *>>>) {
      for (; first_ != last_; ++first_) {
        allocator_traits::destroy(alloc_, std::to_address(first_));
      }
    }
  }

  template <class... Args>
  constexpr void emplace_back(Args &&...args) noexcept(
      noexcept(allocator_traits::construct(
          alloc_, std::to_address(last_), std::forward<Args>(args)...)) &&
      noexcept(++last_))
  {
    allocator_traits::construct(alloc_, std::to_address(last_), std::forward<Args>(args)...);
    ++last_;
  }

  constexpr void emplace_default() noexcept(
          (has_custom_construct<Allocator, value_type *>
               ? noexcept(allocator_traits::construct(alloc_, std::to_address(last_)))
               : std::is_nothrow_default_constructible_v<value_type>) &&
          noexcept(++last_))
  {
    allocator_traits::construct(alloc_, std::to_address(last_));
    ++last_;
  }

  constexpr OutIt release() noexcept
  {
    first_ = last_;
    return last_;
  }

  constexpr OutIt const &last() const noexcept { return last_; }

private:
  OutIt first_;
  OutIt last_;
  Allocator &alloc_;
};

template <std::input_iterator InIt, std::sentinel_for<InIt> InSent,
          std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_rvalue_reference_t<InIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr auto uninitialized_move(InIt first, InSent last, OutIt dest_first, OutSent dest_last)
    -> std::ranges::in_out_result<InIt, OutIt>
{
  constexpr bool sized_src  = std::sized_sentinel_for<InSent, InIt>;
  constexpr bool sized_dst  = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool can_memcpy = uninitialized_detail::iter_move_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<InSent, InIt> &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt>;

  if constexpr (can_memcpy && (sized_src || sized_dst)) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, last, dest_first, dest_last);
    }
  } else if constexpr (can_memcpy) {
    static_assert(!(std::same_as<InSent, std::unreachable_sentinel_t> &&
                    std::same_as<OutSent, std::unreachable_sentinel_t>),
                  "uninitialized_move() cannot have two unreachable sentinels");
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  for (; first != last && backout.last() != dest_last; ++first) {
    backout.emplace_back(std::ranges::iter_move(first));
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt, std::sentinel_for<InIt> InSent,
          std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class Allocator>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_rvalue_reference_t<InIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr auto uninitialized_move(InIt first, InSent last, OutIt dest_first, OutSent dest_last,
                                  Allocator &alloc)
    -> std::ranges::in_out_result<InIt, OutIt>
{
  constexpr bool sized_src  = std::sized_sentinel_for<InSent, InIt>;
  constexpr bool sized_dst  = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool can_memcpy = uninitialized_detail::iter_move_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<InSent, InIt> &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt> &&
                              (!has_custom_construct<
                                  Allocator,
                                  typename std::allocator_traits<Allocator>::value_type *,
                                  std::iter_rvalue_reference_t<InIt>>);

  if constexpr (can_memcpy && (sized_src || sized_dst)) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, last, dest_first, dest_last);
    }
  } else if constexpr (can_memcpy) {
    static_assert(!(std::same_as<InSent, std::unreachable_sentinel_t> &&
                    std::same_as<OutSent, std::unreachable_sentinel_t>),
                  "uninitialized_move() cannot have two unreachable sentinels");
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  for (; first != last && backout.last() != dest_last; ++first) {
    backout.emplace_back(std::ranges::iter_move(first));
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt,
          std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_rvalue_reference_t<InIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr auto uninitialized_move_n(InIt first, std::iter_difference_t<InIt> count,
                                    OutIt dest_first, OutSent dest_last)
    -> std::ranges::uninitialized_move_n_result<InIt, OutIt>
{
  if (count <= 0) [[unlikely]] {
    return { std::move(first), std::move(dest_first) };
  }

  constexpr bool can_memcpy = uninitialized_detail::iter_move_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt>;

  if constexpr (can_memcpy) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, first + count, dest_first, dest_last);
    }
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  for (; count > 0 && backout.last() != dest_last; --count, ++first) {
    backout.emplace_back(std::ranges::iter_move(first));
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt, std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class Allocator>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_rvalue_reference_t<InIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr auto uninitialized_move_n(InIt first, std::iter_difference_t<InIt> count,
                                    OutIt dest_first, OutSent dest_last, Allocator &alloc)
    -> std::ranges::uninitialized_move_n_result<InIt, OutIt>
{
  if (count <= 0) [[unlikely]] {
    return { std::move(first), std::move(dest_first) };
  }

  constexpr bool can_memcpy = uninitialized_detail::iter_move_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt> &&
                              (!has_custom_construct<
                                Allocator,
                                typename std::allocator_traits<Allocator>::value_type *,
                                std::iter_rvalue_reference_t<InIt>>);

  if constexpr (can_memcpy) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, first + count, dest_first, dest_last);
    }
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  for (; count > 0 && backout.last() != dest_last; --count, ++first) {
    backout.emplace_back(std::ranges::iter_move(first));
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt, std::sentinel_for<InIt> InSent,
          std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_reference_t<InIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr auto uninitialized_copy(InIt first, InSent last, OutIt dest_first, OutSent dest_last)
    -> std::ranges::uninitialized_copy_result<InIt, OutIt>
{
  constexpr bool sized_src  = std::sized_sentinel_for<InSent, InIt>;
  constexpr bool sized_dst  = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool can_memcpy = uninitialized_detail::iter_copy_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<InSent, InIt> &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt>;

  if constexpr (can_memcpy && (sized_src || sized_dst)) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, last, dest_first, dest_last);
    }
  } else if constexpr (can_memcpy) {
    static_assert(!(std::same_as<InSent, std::unreachable_sentinel_t> &&
                    std::same_as<OutSent, std::unreachable_sentinel_t>),
                  "uninitialized_copy() cannot have two unreachable sentinels");
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  for (; first != last && backout.last() != dest_last; ++first) {
    backout.emplace_back(*first);
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt, std::sentinel_for<InIt> InSent,
          std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class Allocator>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_reference_t<InIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr auto uninitialized_copy(InIt first, InSent last, OutIt dest_first, OutSent dest_last, Allocator &alloc)
    -> std::ranges::uninitialized_copy_result<InIt, OutIt>
{
  constexpr bool sized_src  = std::sized_sentinel_for<InSent, InIt>;
  constexpr bool sized_dst  = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool can_memcpy = uninitialized_detail::iter_copy_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<InSent, InIt> &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt> &&
                              (!has_custom_construct<
                                Allocator,
                                typename std::allocator_traits<Allocator>::value_type *,
                                std::iter_reference_t<InIt>>);

  if constexpr (can_memcpy && (sized_src || sized_dst)) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, last, dest_first, dest_last);
    }
  } else if constexpr (can_memcpy) {
    static_assert(!(std::same_as<InSent, std::unreachable_sentinel_t> &&
                    std::same_as<OutSent, std::unreachable_sentinel_t>),
                  "uninitialized_copy() cannot have two unreachable sentinels");
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  for (; first != last && backout.last() != dest_last; ++first) {
    backout.emplace_back(*first);
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt,
          std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_reference_t<InIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr auto uninitialized_copy_n(InIt first, std::iter_difference_t<InIt> count,
                                    OutIt dest_first, OutSent dest_last)
    -> std::ranges::uninitialized_copy_n_result<InIt, OutIt>
{
  if (count <= 0) [[unlikely]] {
    return { std::move(first), std::move(dest_first) };
  }

  constexpr bool can_memcpy = uninitialized_detail::iter_copy_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt>;

  if constexpr (can_memcpy) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, first + count, dest_first, dest_last);
    }
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  for (; count > 0 && backout.last() != dest_last; --count, ++first) {
    backout.emplace_back(*first);
  }
  return { std::move(first), backout.release() };
}

template <std::input_iterator InIt, std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class Allocator>
requires std::constructible_from<std::iter_value_t<OutIt>, std::iter_reference_t<InIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr auto uninitialized_copy_n(InIt first, std::iter_difference_t<InIt> count,
                                    OutIt dest_first, OutSent dest_last, Allocator &alloc)
    -> std::ranges::uninitialized_copy_n_result<InIt, OutIt>
{
  if (count <= 0) [[unlikely]] {
    return { std::move(first), std::move(dest_first) };
  }

  constexpr bool can_memcpy = uninitialized_detail::iter_copy_cat<InIt, OutIt>::bitcopy_constructible &&
                              uninitialized_detail::sized_or_unreachable_sentinel_for<OutSent, OutIt> &&
                              (!has_custom_construct<
                                Allocator,
                                typename std::allocator_traits<Allocator>::value_type *,
                                std::iter_reference_t<InIt>>);

  if constexpr (can_memcpy) {
    if (!std::is_constant_evaluated()) {
      return uninitialized_detail::invoke_memcpy(first, first + count, dest_first, dest_last);
    }
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  for (; count > 0 && backout.last() != dest_last; --count, ++first) {
    backout.emplace_back(*first);
  }
  return { std::move(first), backout.release() };
}

template <std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent, class T>
requires std::constructible_from<std::iter_value_t<OutIt>, T const &> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr OutIt uninitialized_fill(OutIt dest_first, OutSent dest_last, T const &val)
{
  constexpr bool sized      = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool memset_ok  = sized && uninitialized_detail::fill_memset_is_safe<OutIt, T>;
  constexpr bool zero_ok    = sized && uninitialized_detail::fill_zero_memset_is_safe<OutIt, T>;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      auto const n = static_cast<std::iter_difference_t<OutIt>>(dest_last - dest_first);
      if (n <= 0) [[unlikely]] {
        return dest_first;
      }
      uninitialized_detail::invoke_memset(dest_first, val, static_cast<std::size_t>(n));
      return dest_first + n;
    }
  } else if constexpr (zero_ok) {
    if (!std::is_constant_evaluated() && is_all_bits_zero(val)) {
      auto const n = static_cast<std::iter_difference_t<OutIt>>(dest_last - dest_first);
      if (n <= 0) [[unlikely]] {
        return dest_first;
      }
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(n));
      return dest_first + n;
    }
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  while (backout.last() != dest_last) {
    backout.emplace_back(val);
  }
  return backout.release();
}

template <std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class T, class Allocator>
requires std::constructible_from<std::iter_value_t<OutIt>, T const &> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr OutIt uninitialized_fill(OutIt dest_first, OutSent dest_last, T const &val, Allocator &alloc)
{
  constexpr bool sized     = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool use_alloc = has_custom_construct<Allocator,
                               typename std::allocator_traits<Allocator>::value_type *, T const &>;
  constexpr bool memset_ok = sized && uninitialized_detail::fill_memset_is_safe<OutIt, T> && !use_alloc;
  constexpr bool zero_ok   = sized && uninitialized_detail::fill_zero_memset_is_safe<OutIt, T> && !use_alloc;

  if constexpr (sized) {
    auto const n = static_cast<std::iter_difference_t<OutIt>>(dest_last - dest_first);
    if (n <= 0) [[unlikely]] {
      return dest_first;
    }

    if constexpr (memset_ok) {
      if (!std::is_constant_evaluated()) {
        uninitialized_detail::invoke_memset(dest_first, val, static_cast<std::size_t>(n));
        return dest_first + n;
      }
    } else if constexpr (zero_ok) {
      if (!std::is_constant_evaluated() && is_all_bits_zero(val)) {
        uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(n));
        return dest_first + n;
      }
    }

    constexpr bool trivial_assign_ok = !use_alloc &&
                                       std::is_trivially_copyable_v<std::iter_value_t<OutIt>>;
    if constexpr (trivial_assign_ok) {
      if (!std::is_constant_evaluated()) {
        for (std::iter_difference_t<OutIt> i = 0; i < n; ++i) {
          dest_first[i] = static_cast<std::iter_value_t<OutIt>>(val);
        }
        return dest_first + n;
      }
    }
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  while (backout.last() != dest_last) {
    backout.emplace_back(val);
  }
  return backout.release();
}

template <std::forward_iterator OutIt, class T>
requires std::constructible_from<std::iter_value_t<OutIt>, T const &> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr OutIt uninitialized_fill_n(OutIt dest_first, std::iter_difference_t<OutIt> count, T const &val)
{
  if (count <= 0) [[unlikely]] {
    return dest_first;
  }

  constexpr bool memset_ok = uninitialized_detail::fill_memset_is_safe<OutIt, T>;
  constexpr bool zero_ok   = uninitialized_detail::fill_zero_memset_is_safe<OutIt, T>;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      uninitialized_detail::invoke_memset(dest_first, val, static_cast<std::size_t>(count));
      return dest_first + count;
    }
  } else if constexpr (zero_ok) {
    if (!std::is_constant_evaluated() && is_all_bits_zero(val)) {
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(count));
      return dest_first + count;
    }
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  for (; count > 0; --count) {
    backout.emplace_back(val);
  }
  return backout.release();
}

template <std::contiguous_iterator OutIt, class T, class Allocator>
requires std::constructible_from<std::iter_value_t<OutIt>, T const &> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr OutIt uninitialized_fill_n(OutIt dest_first, std::iter_difference_t<OutIt> count,
                                      T const &val, Allocator &alloc)
{
  if (count <= 0) [[unlikely]] {
    return dest_first;
  }

  constexpr bool use_alloc = has_custom_construct<Allocator,
                               typename std::allocator_traits<Allocator>::value_type *, T const &>;
  constexpr bool memset_ok = uninitialized_detail::fill_memset_is_safe<OutIt, T> && !use_alloc;
  constexpr bool zero_ok   = uninitialized_detail::fill_zero_memset_is_safe<OutIt, T> && !use_alloc;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      uninitialized_detail::invoke_memset(dest_first, val, static_cast<std::size_t>(count));
      return dest_first + count;
    }
  } else if constexpr (zero_ok) {
    if (!std::is_constant_evaluated() && is_all_bits_zero(val)) {
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(count));
      return dest_first + count;
    }
  }

  constexpr bool trivial_assign_ok = !use_alloc && std::is_trivially_copyable_v<std::iter_value_t<OutIt>> &&
                                     std::contiguous_iterator<OutIt>;
  if constexpr (trivial_assign_ok) {
    if (!std::is_constant_evaluated()) {
      for (std::iter_difference_t<OutIt> i = 0; i < count; ++i) {
        dest_first[i] = static_cast<std::iter_value_t<OutIt>>(val);
      }
      return dest_first + count;
    }
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  for (; count > 0; --count) {
    backout.emplace_back(val);
  }
  return backout.release();
}

template <std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr OutIt uninitialized_default_construct(OutIt dest_first, OutSent dest_last)
{
  if constexpr (std::is_trivially_default_constructible_v<std::iter_value_t<OutIt>>) {
    auto last = std::move(dest_first);
    std::ranges::advance(last, dest_last);
    return last;
  } else {
    uninitialized_backout<OutIt> backout { std::move(dest_first) };
    while (backout.last() != dest_last) {
      backout.emplace_default();
    }
    return backout.release();
  }
}

template <std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class Allocator>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr OutIt uninitialized_default_construct(OutIt dest_first, OutSent dest_last, Allocator &alloc)
{
  constexpr bool use_alloc = has_custom_construct<Allocator,
                               typename std::allocator_traits<Allocator>::value_type *>;

  if constexpr (std::is_trivially_default_constructible_v<std::iter_value_t<OutIt>> && !use_alloc) {
    auto last = std::move(dest_first);
    std::ranges::advance(last, dest_last);
    return last;
  } else {
    uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
    while (backout.last() != dest_last) {
      backout.emplace_default();
    }
    return backout.release();
  }
}

template <std::forward_iterator OutIt>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr OutIt uninitialized_default_construct_n(OutIt dest_first, std::iter_difference_t<OutIt> count)
{
  if (count <= 0) [[unlikely]] {
    return dest_first;
  }

  if constexpr (std::is_trivially_default_constructible_v<std::iter_value_t<OutIt>>) {
    auto last = std::move(dest_first);
    std::ranges::advance(last, count);
    return last;
  } else {
    uninitialized_backout<OutIt> backout { std::move(dest_first) };
    for (; count > 0; --count) {
      backout.emplace_default();
    }
    return backout.release();
  }
}

template <std::contiguous_iterator OutIt, class Allocator>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr OutIt uninitialized_default_construct_n(OutIt dest_first, std::iter_difference_t<OutIt> count,
                                                  Allocator &alloc)
{
  if (count <= 0) [[unlikely]] {
    return dest_first;
  }

  constexpr bool use_alloc = has_custom_construct<Allocator,
                               typename std::allocator_traits<Allocator>::value_type *>;

  if constexpr (std::is_trivially_default_constructible_v<std::iter_value_t<OutIt>> && !use_alloc) {
    auto last = std::move(dest_first);
    std::ranges::advance(last, count);
    return last;
  } else {
    uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
    for (; count > 0; --count) {
      backout.emplace_default();
    }
    return backout.release();
  }
}

template <std::forward_iterator OutIt, std::sentinel_for<OutIt> OutSent>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr OutIt uninitialized_value_construct(OutIt dest_first, OutSent dest_last)
{
  constexpr bool sized     = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool memset_ok = sized && uninitialized_detail::use_memset_value_construct<OutIt>;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      auto const n = static_cast<std::iter_difference_t<OutIt>>(dest_last - dest_first);
      if (n <= 0) [[unlikely]] {
        return dest_first;
      }
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(n));
      return dest_first + n;
    }
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  while (backout.last() != dest_last) {
    backout.emplace_back();
  }
  return backout.release();
}

template <std::contiguous_iterator OutIt, std::sentinel_for<OutIt> OutSent, class Allocator>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr OutIt uninitialized_value_construct(OutIt dest_first, OutSent dest_last, Allocator &alloc)
{
  constexpr bool sized     = std::sized_sentinel_for<OutSent, OutIt>;
  constexpr bool use_alloc = has_custom_construct<Allocator,
                               typename std::allocator_traits<Allocator>::value_type *>;
  constexpr bool memset_ok = sized && uninitialized_detail::use_memset_value_construct<OutIt> && !use_alloc;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      auto const n = static_cast<std::iter_difference_t<OutIt>>(dest_last - dest_first);
      if (n <= 0) [[unlikely]] {
        return dest_first;
      }
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(n));
      return dest_first + n;
    }
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  while (backout.last() != dest_last) {
    backout.emplace_back();
  }
  return backout.release();
}

template <std::forward_iterator OutIt>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         uninitialized_detail::iterator_yields_mutable_value_reference<OutIt>
constexpr OutIt uninitialized_value_construct_n(OutIt dest_first, std::iter_difference_t<OutIt> count)
{
  if (count <= 0) [[unlikely]] {
    return dest_first;
  }

  constexpr bool memset_ok = uninitialized_detail::use_memset_value_construct<OutIt>;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(count));
      return dest_first + count;
    }
  }

  uninitialized_backout<OutIt> backout { std::move(dest_first) };
  for (; count > 0; --count) {
    backout.emplace_back();
  }
  return backout.release();
}

template <std::contiguous_iterator OutIt, class Allocator>
requires std::default_initializable<std::iter_value_t<OutIt>> &&
         std::same_as<typename std::allocator_traits<Allocator>::value_type, std::iter_value_t<OutIt>>
constexpr OutIt uninitialized_value_construct_n(OutIt dest_first, std::iter_difference_t<OutIt> count, Allocator &alloc)
{
  if (count <= 0) [[unlikely]] {
    return dest_first;
  }

  constexpr bool use_alloc = has_custom_construct<Allocator,
                               typename std::allocator_traits<Allocator>::value_type *>;
  constexpr bool memset_ok = uninitialized_detail::use_memset_value_construct<OutIt> && !use_alloc;

  if constexpr (memset_ok) {
    if (!std::is_constant_evaluated()) {
      uninitialized_detail::invoke_zero_memset(dest_first, static_cast<std::size_t>(count));
      return dest_first + count;
    }
  }

  uninitialized_backout_al<Allocator, OutIt> backout { dest_first, alloc };
  for (; count > 0; --count) {
    backout.emplace_back();
  }
  return backout.release();
}

} // namespace stdex

#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#  pragma warning(pop)
#endif
