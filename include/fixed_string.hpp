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

#include <concepts>      // std::convertible_to, std::integral
#include <cstddef>       // std::size_t, std::ptrdiff_t
#include <format>        // std::formatter
#include <iterator>      // std::input_iterator, std::sentinel_for, std::iter_value_t, std::reverse_iterator
#include <ostream>       // std::basic_ostream
#include <ranges>        // std::ranges::input_range, std::ranges::range_reference_t, std::ranges::begin/end, std::from_range_t
#include <stdexcept>     // std::runtime_error, std::out_of_range
#include <string_view>   // std::basic_string_view, std::hash<basic_string_view>
#include <type_traits>   // std::is_pointer_v, std::integral_constant, std::bool_constant
#include <utility>       // std::index_sequence, std::make_index_sequence, std::move, std::forward
#include <version>

namespace stdex
{
namespace basic_fixed_string_detail
{
/// @brief Mandates check: the last element of the array must be a null terminator.
/// 
/// @details
/// Only called in a `consteval` context, using `throw` to trigger a
/// compile-time error. See proposal sections [P3094R5]/9.4.3.4/9.4.3.8/9.4.3.9.
/// 
/// @tparam charT Character type.
/// @tparam N Array bound including the terminator.
/// @param arr Null-terminated character array to validate.
/// @param what Error message reported when the check fails.
template <class charT, std::size_t N>
consteval void fixed_string_require_nt(charT const (&arr)[N], char const *what)
{
  if (arr[N - 1] != charT()) {
    throw std::runtime_error(what);
  }
}

/// @brief Initialize the storage array from a character pack expanded from index_sequence.
/// 
/// @details
/// Writes characters to indices [0, N) and explicitly sets the terminator to charT{}.
/// 
/// @note
/// Deviation from P3094R5:6.1 (synopsis: cb7-6 "charT data_[N+1] = {};").
/// The proposal relies on the default member initializer "= {}" to implicitly
/// provide the null terminator at index N. However, that initializer makes the
/// type non-trivial ("__is_trivial==false", not "is_trivially_default_constructible"),
/// which breaks "constexpr" usage in "std::inplace_vector". The libstdc++ implementation
/// requires a trivial element type in its "consteval" path
/// (libstdc++-v3/include/std/inplace_vector:845-857):
///   - "if constexpr (is_trivial_v<Tp>)" is used;
///   - otherwise, "__builtin_unreachable()" is invoked.
/// To resolve this, this implementation explicitly guarantees the terminator
/// by writing "out[Size-1] = charT{}". This allows the class to remain trivial,
/// as documented in the notes on "data_" and the defaulted default constructor.
/// 
/// @tparam charT Character type.
/// @tparam Size Storage array size (payload N plus terminator).
/// @tparam Is Index sequence for the payload positions.
/// @tparam Chars Character pack types, each convertible to charT.
/// @param out Storage array to initialize.
/// @param Unused index sequence placeholder.
/// @param chars Character values to copy into the payload.
template <class charT, std::size_t Size, std::size_t... Is, std::convertible_to<charT>... Chars>
constexpr void fixed_string_init(charT (&out)[Size], std::index_sequence<Is...> /*unused*/, Chars... chars) noexcept
{
  ((out[Is] = static_cast<charT>(chars)), ...);
  out[Size - 1] = charT {};
}

/// @brief Copy values from the range [first, last) into the storage array.
/// 
/// @details
/// At most "Size-1" payload elements are copied; any remaining payload
/// and the terminator are zero-initialized with "charT{}".
/// 
/// @note
/// Deviation from P3094R5:6.1 -- same rationale as "fixed_string_init".
/// The proposal's wording assumes that "data_[N+1] = {}" zero-initializes
/// the tail and the terminator. However, because "= {}" is removed in this
/// implementation to preserve triviality, the tail must be cleared explicitly.
/// Consequently, the loop "for (; i < Size; ++i) out[i] = charT{}" writes both:
///   - the unused payload elements, and
///   - "out[Size-1]" (the exposition-only null terminator, per
///     [P3094R5]/9.4.3.3 p4: "[data(), data()+size()]" is valid and
///     "data()[size] == charT{}").
/// Without this explicit clearing, "consteval" construction leaves
/// "data_[N]" indeterminate and triggers the error:
///   "error: is not a constant expression because it refers to an
///    incompletely initialized variable"
/// when used in "constexpr std::inplace_vector" (observed on GCC 16.2).
/// 
/// @tparam charT Character type.
/// @tparam Size Storage array size (payload N plus terminator).
/// @tparam It Input iterator type.
/// @tparam S Sentinel type for It.
/// @param out Storage array to fill.
/// @param first Beginning of the source range.
/// @param last End of the source range.
template <class charT, std::size_t Size, std::input_iterator It, std::sentinel_for<It> S>
constexpr void fixed_string_copy(charT (&out)[Size], It first, S last) noexcept
{
  std::size_t i = 0;
  for (; first != last && i < Size - 1; ++first, ++i) {
    out[i] = static_cast<charT>(*first);
  }
  for (; i < Size; ++i) {
    out[i] = charT {};
  }
}
} // namespace basic_fixed_string_detail

/**
 * @brief Compile-time fixed-capacity string with a guaranteed null terminator.
 *
 * @details
 * C++20 NTTP (non-type template parameters) [P1907R1] requires a
 * structural type to expose all its members publicly. The proposal P3094R5
 * makes `data_` exposition-only with a default member initializer `= {}`
 * and no default constructor, which makes the type non-trivial and breaks
 * `constexpr` use with `std::inplace_vector`. This implementation diverges:
 * `data_` has no default member initializer (preserving triviality), the
 * null terminator invariant `data()[N] == charT{}` is established explicitly
 * by `fixed_string_init` / `fixed_string_copy`, and an explicit trivial
 * default constructor is provided. `N == 0` remains well-formed via the
 * variadic constructor with an empty pack.
 *
 * @tparam charT Character type; must be integral.
 * @tparam N Capacity; the buffer is `charT[N + 1]` with `data()[N] == charT{}`.
 */
template <std::integral charT, std::size_t N>
class basic_fixed_string
{
public:
  /** @brief Underlying character buffer, size N + 1; data()[N] == charT{}. */
  charT data_[N + 1];

  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  using value_type             = charT;
  using pointer                = value_type *;
  using const_pointer          = value_type const *;
  using reference              = value_type &;
  using const_reference        = value_type const &;
  using const_iterator         = charT const *;
  using iterator               = const_iterator;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;
  using reverse_iterator       = const_reverse_iterator;
  using size_type              = std::size_t;
  using difference_type        = std::ptrdiff_t;

  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  /** @brief Trivial default constructor -- deviation from P3094R5:6.1 (see class @details). */
  constexpr basic_fixed_string() noexcept                                       = default;
  constexpr basic_fixed_string(basic_fixed_string const &) noexcept             = default;
  constexpr basic_fixed_string &operator= (basic_fixed_string const &) noexcept = default;
  constexpr basic_fixed_string(basic_fixed_string &&) noexcept                  = default;
  constexpr basic_fixed_string &operator= (basic_fixed_string &&) noexcept      = default;
  constexpr ~basic_fixed_string()                                               = default;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  template <std::convertible_to<charT>... Chars>
  requires (sizeof...(Chars) == N) && (... && !std::is_pointer_v<Chars>)
  constexpr explicit basic_fixed_string(Chars... chars) noexcept
  {
    basic_fixed_string_detail::fixed_string_init<charT>(data_, std::make_index_sequence<N> {}, static_cast<charT>(chars)...);
  }

  consteval basic_fixed_string(charT const (&txt)[N + 1]) noexcept
  {
    basic_fixed_string_detail::fixed_string_require_nt(txt, "basic_fixed_string: array argument must be null-terminated");
    basic_fixed_string_detail::fixed_string_copy<charT>(data_, txt, txt + N);
  }

  template <std::input_iterator It, std::sentinel_for<It> S>
  requires std::convertible_to<std::iter_value_t<It>, charT>
  constexpr basic_fixed_string(It begin, S end)
  {
    basic_fixed_string_detail::fixed_string_copy<charT>(data_, std::move(begin), std::move(end));
  }

#ifdef __cpp_lib_containers_ranges
  template <std::ranges::input_range R>
  requires std::convertible_to<std::ranges::range_reference_t<R>, charT>
  constexpr basic_fixed_string(std::from_range_t /*unused*/, R &&r)
  {
    auto &&range = std::forward<R>(r);
    basic_fixed_string_detail::fixed_string_copy<charT>(data_, std::ranges::begin(range), std::ranges::end(range));
  }
#endif // __cpp_lib_containers_ranges

  // ---------------------------------------------------------------------------
  // Iterators
  // ---------------------------------------------------------------------------

  constexpr const_iterator begin() const noexcept { return data_; }
  constexpr const_iterator end() const noexcept { return data_ + N; }
  constexpr const_iterator cbegin() const noexcept { return data_; }
  constexpr const_iterator cend() const noexcept { return data_ + N; }
  constexpr const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
  constexpr const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }
  constexpr const_reverse_iterator crbegin() const noexcept { return const_reverse_iterator(cend()); }
  constexpr const_reverse_iterator crend() const noexcept { return const_reverse_iterator(cbegin()); }

  // ---------------------------------------------------------------------------
  // Capacity
  // ---------------------------------------------------------------------------

  static constexpr std::integral_constant<size_type, N> size {};
  static constexpr std::integral_constant<size_type, N> length {};
  static constexpr std::integral_constant<size_type, N> max_size {};
  static constexpr std::bool_constant<N == 0> empty {};

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  constexpr const_reference operator[] (size_type pos) const noexcept { return data_[pos]; }

  constexpr const_reference at(size_type pos) const
  {
    if (pos >= N) {
      throw std::out_of_range("basic_fixed_string::at: index out of range");
    }
    return data_[pos];
  }

  constexpr const_reference front() const noexcept { return data_[0]; }
  constexpr const_reference back() const noexcept { return data_[N - 1]; }

  // ---------------------------------------------------------------------------
  // Swap
  // ---------------------------------------------------------------------------

  constexpr void swap(basic_fixed_string &s) noexcept
  {
    for (size_type i = 0; i < N; ++i) {
      charT tmp  = data_[i];
      data_[i]   = s.data_[i];
      s.data_[i] = tmp;
    }
  }

  // ---------------------------------------------------------------------------
  // String operations
  // ---------------------------------------------------------------------------

  constexpr const_pointer c_str() const noexcept { return data_; }
  constexpr const_pointer data() const noexcept { return data_; }
  constexpr std::basic_string_view<charT> view() const noexcept { return std::basic_string_view<charT>(data_, N); }
  constexpr operator std::basic_string_view<charT>() const noexcept { return view(); }

  template <std::size_t N2>
  friend constexpr basic_fixed_string<charT, N + N2>
  operator+ (basic_fixed_string const &lhs, basic_fixed_string<charT, N2> const &rhs) noexcept
  {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>)
    {
      return basic_fixed_string<charT, N + N2> { (Is < N ? lhs[Is] : rhs[Is - N])... };
    }(std::make_index_sequence<N + N2> {});
  }

  friend constexpr basic_fixed_string<charT, N + 1>
  operator+ (basic_fixed_string const &lhs, charT rhs) noexcept
  {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>)
    {
      return basic_fixed_string<charT, N + 1> { (Is < N ? lhs[Is] : rhs)... };
    }(std::make_index_sequence<N + 1> {});
  }

  friend constexpr basic_fixed_string<charT, 1 + N>
  operator+ (charT lhs, basic_fixed_string const &rhs) noexcept
  {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>)
    {
      return basic_fixed_string<charT, 1 + N> { (Is == 0 ? lhs : rhs[Is - 1])... };
    }(std::make_index_sequence<1 + N> {});
  }

  template <std::size_t N2>
  consteval friend basic_fixed_string<charT, N + N2 - 1>
  operator+ (basic_fixed_string const &lhs, charT const (&rhs)[N2]) noexcept
  {
    basic_fixed_string_detail::fixed_string_require_nt(rhs, "basic_fixed_string: array argument must be null-terminated");
    return [&]<std::size_t... Is>(std::index_sequence<Is...>)
    {
      return basic_fixed_string<charT, N + N2 - 1> { (Is < N ? lhs[Is] : rhs[Is - N])... };
    }(std::make_index_sequence<N + N2 - 1> {});
  }

  template <std::size_t N1>
  consteval friend basic_fixed_string<charT, N1 + N - 1>
  operator+ (charT const (&lhs)[N1], basic_fixed_string const &rhs) noexcept
  {
    basic_fixed_string_detail::fixed_string_require_nt(lhs, "basic_fixed_string: array argument must be null-terminated");
    return [&]<std::size_t... Is>(std::index_sequence<Is...>)
    {
      return basic_fixed_string<charT, N1 + N - 1> { (Is < N1 - 1 ? lhs[Is] : rhs[Is - (N1 - 1)])... };
    }(std::make_index_sequence<N1 + N - 1> {});
  }

  // ---------------------------------------------------------------------------
  // Comparison
  // ---------------------------------------------------------------------------

  template <std::size_t N2>
  friend constexpr bool operator== (basic_fixed_string const &lhs, basic_fixed_string<charT, N2> const &rhs)
  {
    return lhs.view() == rhs.view();
  }

  template <std::size_t N2>
  friend consteval bool operator== (basic_fixed_string const &lhs, charT const (&rhs)[N2])
  {
    basic_fixed_string_detail::fixed_string_require_nt(rhs, "basic_fixed_string: array argument must be null-terminated");
    return lhs.view() == std::basic_string_view<charT>(rhs, rhs + N2 - 1);
  }

  template <std::size_t N2>
  friend constexpr auto operator<=> (basic_fixed_string const &lhs, basic_fixed_string<charT, N2> const &rhs)
  {
    return lhs.view() <=> rhs.view();
  }

  template <std::size_t N2>
  friend consteval auto operator<=> (basic_fixed_string const &lhs, charT const (&rhs)[N2])
  {
    basic_fixed_string_detail::fixed_string_require_nt(rhs, "basic_fixed_string: array argument must be null-terminated");
    return lhs.view() <=> std::basic_string_view<charT>(rhs, rhs + N2 - 1);
  }

  // ---------------------------------------------------------------------------
  // Extractors
  // ---------------------------------------------------------------------------

  friend std::basic_ostream<charT> &operator<< (std::basic_ostream<charT> &os, basic_fixed_string const &str)
  {
    return os << str.view();
  }
};

// -----------------------------------------------------------------------------
// Non-member functions: swap
// -----------------------------------------------------------------------------

template <class charT, std::size_t N>
constexpr void swap(basic_fixed_string<charT, N> &x, basic_fixed_string<charT, N> &y) noexcept
{
  x.swap(y);
}

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

template <typename CharT, std::convertible_to<CharT>... Rest>
basic_fixed_string(CharT, Rest...) -> basic_fixed_string<CharT, 1 + sizeof...(Rest)>;

template <typename charT, std::size_t N>
basic_fixed_string(charT const (&str)[N]) -> basic_fixed_string<charT, N - 1>;

#ifdef __cpp_lib_containers_ranges
template <typename CharT, std::size_t N>
basic_fixed_string(std::from_range_t, std::array<CharT, N>) -> basic_fixed_string<CharT, N>;
#endif // __cpp_lib_containers_ranges

// -----------------------------------------------------------------------------
// Typedef-alias-names
// -----------------------------------------------------------------------------

template <std::size_t N>
using fixed_string = basic_fixed_string<char, N>;
template <std::size_t N>
using fixed_u8string = basic_fixed_string<char8_t, N>;
template <std::size_t N>
using fixed_u16string = basic_fixed_string<char16_t, N>;
template <std::size_t N>
using fixed_u32string = basic_fixed_string<char32_t, N>;
template <std::size_t N>
using fixed_wstring = basic_fixed_string<wchar_t, N>;

// -----------------------------------------------------------------------------
// Literals
// -----------------------------------------------------------------------------

// The UDL proposal was rejected [P3094R5]/6.8
inline namespace literals
{

#if defined(__clang__)
// Clang's warning name; GCC does not know -Wuser-defined-literals and emits
// -Wpragmas for it, which breaks -Werror builds.
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wuser-defined-literals"
#elif defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wliteral-suffix"
#elif defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 4455)
#endif
inline namespace [[deprecated("Proposal [P3094R5]/6.8 on user-defined literals was rejected.")]] fixed_string_literals
{

template <fixed_string fs>
constexpr auto operator""_fs () noexcept
{
  return fs;
}

template <fixed_wstring fws>
constexpr auto operator""_fws () noexcept
{
  return fws;
}

template <fixed_u8string fu8s>
constexpr auto operator""_fu8s () noexcept
{
  return fu8s;
}

template <fixed_u16string fu16s>
constexpr auto operator""_fu16s () noexcept
{
  return fu16s;
}

template <fixed_u32string fu32s>
constexpr auto operator""_fu32s () noexcept
{
  return fu32s;
}
} // namespace fixed_string_literals

#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#  pragma warning(pop)
#endif
} // namespace literals
} // namespace stdex

// -----------------------------------------------------------------------------
// std::hash/std::formatter specialization
// -----------------------------------------------------------------------------

namespace std
{
template <std::size_t N>
struct hash<stdex::fixed_string<N>> : hash<string_view>
{
};

template <std::size_t N>
struct hash<stdex::fixed_u8string<N>> : hash<u8string_view>
{
};

template <std::size_t N>
struct hash<stdex::fixed_u16string<N>> : hash<u16string_view>
{
};

template <std::size_t N>
struct hash<stdex::fixed_u32string<N>> : hash<u32string_view>
{
};

template <std::size_t N>
struct hash<stdex::fixed_wstring<N>> : hash<wstring_view>
{
};

template <class charT, std::size_t N>
struct formatter<stdex::basic_fixed_string<charT, N>, charT> : formatter<basic_string_view<charT>, charT>
{
};
} // namespace std
