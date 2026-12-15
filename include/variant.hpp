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

#include <cassert>          // assert
#include <compare>          // std::strong_ordering, std::common_comparison_category_t
#include <concepts>         // std::convertible_to
#include <cstddef>          // std::size_t
#include <cstdlib>          // std::abort
#include <exception>        // std::exception
#include <functional>       // std::hash
#include <initializer_list> // std::initializer_list
#include <memory>           // std::addressof
#include <tuple>            // std::tuple, std::tuple_element_t
#include <type_traits>      // std::is_*, std::remove_const_t, std::remove_cv_t, std::remove_cvref_t
#include <utility>          // std::in_place_t, std::in_place_index_t, std::in_place_type_t, std::forward, std::move

#include "hash.hpp"
#include "union_storage.hpp" // union_storage, variant_detail::*

namespace stdex
{
/** @brief Exception thrown when an accessor names an inactive alternative. */
class bad_variant_access : public std::exception
{
public:
  bad_variant_access() noexcept = default;

  char const *what() const noexcept override { return "bad variant access"; }
};

/** @brief Index reported by `variant::index()` when no alternative is alive. */
inline constexpr std::size_t variant_npos = static_cast<std::size_t>(-1);

// -----------------------------------------------------------------------------
// Monostate
// -----------------------------------------------------------------------------

/**
 * @brief Unit alternative for variants that need a default-constructible first
 *        type.
 *
 * All `monostate` values compare equal and hash alike; the type carries no
 * state.
 */
struct monostate
{
};

constexpr bool operator== (monostate, monostate) noexcept
{
  return true;
}

constexpr std::strong_ordering operator<=> (monostate, monostate) noexcept
{
  return std::strong_ordering::equal;
}

template <>
struct hash<monostate>
{
  using argument_type = monostate;
  using result_type   = std::size_t;

  [[nodiscard]] constexpr std::size_t operator() (monostate, std::uint64_t const seed = 0) const noexcept
  {
    return stdex::hash<std::size_t> {}(0, seed);
  }
};

template <>
struct seeded_hash<monostate>
{
  using argument_type = monostate;
  using result_type   = std::size_t;

  std::uint64_t seed {};

  [[nodiscard]] constexpr std::size_t operator() (argument_type value) const noexcept
  {
    return stdex::hash<monostate> {}(value, seed);
  }

  friend constexpr bool operator== (seeded_hash const &, seeded_hash const &) noexcept = default;
};

template <class... Ts>
class variant;

namespace variant_detail
{
template <class T>
struct is_variant : std::false_type
{
};

template <class... Ts>
struct is_variant<variant<Ts...>> : std::true_type
{
};
} // namespace variant_detail

// -----------------------------------------------------------------------------
// Type traits
// -----------------------------------------------------------------------------

/**
 * @brief Number of alternatives in a `variant`; undefined for other types.
 *
 * The cv-qualified specializations forward to the unqualified one, so
 * `variant_size_v<variant<Ts...> const>` equals `sizeof...(Ts)`.
 */
template <class T>
struct variant_size; // undefined primary: only variants have a size

template <class... Ts>
struct variant_size<variant<Ts...>> : std::integral_constant<std::size_t, sizeof...(Ts)>
{
};

template <class T>
struct variant_size<T const> : variant_size<T>
{
};

template <class T>
struct variant_size<T volatile> : variant_size<T>
{
};

template <class T>
struct variant_size<T const volatile> : variant_size<T>
{
};

/** @brief `variant_size<T>::value`. */
template <class T>
inline constexpr std::size_t variant_size_v = variant_size<T>::value;

/**
 * @brief Type of the `I`th alternative of a `variant`.
 *
 * The cv-qualified specializations copy the qualifier onto the alternative
 * type; an out-of-range index is a compile-time error.
 */
template <std::size_t I, class T>
struct variant_alternative; // undefined primary

template <std::size_t I, class... Ts>
struct variant_alternative<I, variant<Ts...>>
{
  static_assert(I < sizeof...(Ts), "variant_alternative index out of bounds");
  using type = std::tuple_element_t<I, std::tuple<Ts...>>;
};

template <std::size_t I, class T>
struct variant_alternative<I, T const>
{
  using type = std::add_const_t<typename variant_alternative<I, T>::type>;
};

template <std::size_t I, class T>
struct variant_alternative<I, T volatile>
{
  using type = std::add_volatile_t<typename variant_alternative<I, T>::type>;
};

template <std::size_t I, class T>
struct variant_alternative<I, T const volatile>
{
  using type = std::add_cv_t<typename variant_alternative<I, T>::type>;
};

/** @brief `variant_alternative<I, T>::type`. */
template <std::size_t I, class T>
using variant_alternative_t = typename variant_alternative<I, T>::type;

namespace variant_detail
{
/// @brief Type of the `I`th alternative.
template <std::size_t I, class... Ts>
using nth_type = std::tuple_element_t<I, std::tuple<Ts...>>;

/// @brief Number of alternatives exactly equal to `T`.
template <class T, class... Ts>
inline constexpr std::size_t count_of_v = (std::size_t { 0 } + ... + (std::is_same_v<T, Ts> ? std::size_t { 1 } : std::size_t { 0 }));

/// @brief Index of the unique alternative exactly equal to `T`.
///
/// Returns `sizeof...(Ts)` when `T` is absent or occurs more than once, so
/// callers that require uniqueness can compare against the alternative count.
template <class T, class... Ts>
constexpr std::size_t index_of_fn() noexcept
{
  constexpr bool same[] = { std::is_same_v<T, Ts>... };
  std::size_t idx       = sizeof...(Ts);
  std::size_t count     = 0;
  for (std::size_t i = 0; i < sizeof...(Ts); ++i) {
    if (same[i]) {
      idx = i;
      ++count;
    }
  }
  return count == 1 ? idx : sizeof...(Ts);
}

/// @brief `index_of_fn<T, Ts...>()`.
template <class T, class... Ts>
inline constexpr std::size_t index_of_v = index_of_fn<T, Ts...>();

/// @brief Detects `std::in_place_t`, `std::in_place_type_t`, and
/// `std::in_place_index_t` arguments.
///
/// The converting constructor and assignment must not hijack the in-place
/// overloads, so they exclude every in-place tag.
template <class T>
struct is_in_place_tag : std::false_type
{
};

template <>
struct is_in_place_tag<std::in_place_t> : std::true_type
{
};

template <class U>
struct is_in_place_tag<std::in_place_type_t<U>> : std::true_type
{
};

template <std::size_t I>
struct is_in_place_tag<std::in_place_index_t<I>> : std::true_type
{
};

/// @brief Copy-list-initialization validity test: `Ti x[] = {arg};` (one
/// element) is well-formed.
///
/// Passing a braced list to a `Ti` parameter reproduces the standard
/// list-initialization rules (narrowing rejected, explicit constructors
/// excluded), which P0608R3 requires to decide candidate FUN overloads.
template <class Ti>
void list_init_probe(Ti);

/// @brief Whether `Ti x[] = {u}` is well-formed.
template <class Ti, class U>
concept brace_list_initializable = requires (U &&u) { list_init_probe<Ti>({ std::forward<U>(u) }); };

/// @brief One imaginary `FUN(Ti)` overload of [variant.ctor].
///
/// `operator()` is considered only when `Ti x[] = {t}` is well-formed and,
/// for cv bool `Ti`, only when the source is itself bool. Overload resolution
/// over the surviving `FUN` picks the unique best match; an ambiguous or
/// absent match makes `select_result_t` ill-formed (SFINAE), which disables
/// the converting constructor and assignment.
template <class T, std::size_t I, class Ti>
struct select_overload
{
  template <class U = T>
  requires brace_list_initializable<Ti, U> &&
           (!std::is_same_v<std::remove_cv_t<Ti>, bool> || std::is_same_v<std::remove_cvref_t<T>, bool>)
  constexpr std::integral_constant<std::size_t, I> operator() (Ti) const noexcept;
};

/// @brief Overload set holding every `select_overload` of the variant.
template <class T, class Seq, class... Ts>
struct select_set;

template <class T, std::size_t... Is, class... Ts>
struct select_set<T, std::index_sequence<Is...>, Ts...> : select_overload<T, Is, Ts>...
{
  using select_overload<T, Is, Ts>::operator()...;
};

/// @brief Result of overload resolution over the accepted imaginary FUN set.
template <class T, class... Ts>
using select_result_t = decltype(select_set<T, std::index_sequence_for<Ts...>, Ts...> {}(std::declval<T>()));

/// @brief Whether the converting constructor has a unique best alternative.
template <class T, class... Ts>
concept has_single_best_match = requires { typename select_result_t<T, Ts...>; };

/// @brief Index selected by the accepted imaginary FUN set.
template <class T, class... Ts>
inline constexpr std::size_t select_index_v = select_result_t<T, Ts...>::value;

/// @brief Alternative type selected by the accepted imaginary FUN set.
template <class T, class... Ts>
using select_alternative_t = nth_type<select_index_v<T, Ts...>, Ts...>;

/// @brief Per-alternative comparison category.
///
/// An empty alternative compares as `std::strong_ordering::equal` because it
/// carries no state, which avoids requiring `<=>` on it.
template <class M, bool = std::is_empty_v<std::remove_cvref_t<M>>>
struct member_cmp_impl
{
  using type = std::strong_ordering;
};

template <class M>
struct member_cmp_impl<M, false>
{
  using type = decltype(std::declval<M const &>() <=> std::declval<M const &>());
};

/// @brief `member_cmp_impl<M>::type`.
template <class M>
using member_cmp_t = typename member_cmp_impl<M>::type;

/// @brief Common comparison category over every alternative.
template <class Tuple>
struct compare_cat_of;

template <class... Ms>
struct compare_cat_of<std::tuple<Ms...>>
{
  using type = std::common_comparison_category_t<member_cmp_t<Ms>..., std::strong_ordering>;
};

/// @brief Throws `bad_variant_access`, or aborts when exceptions are off.
[[noreturn]] inline void throw_bad_variant_access()
{
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
  throw bad_variant_access {};
#else
  std::abort();
#endif
}
} // namespace variant_detail

/**
 * @brief Tagged union that holds at most one alternative of `Ts...`.
 *
 * @details
 * Storage, lifetime management, and the P0848 conditional special member
 * functions are delegated to `union_storage<Ts...>`. Constructing an
 * alternative that throws leaves the variant valueless, as
 * `[variant.assign]` specifies: `index()` then reports `variant_npos` and
 * `valueless_by_exception()` returns `true`.
 *
 * The interface follows `std::variant`, including the C++20 three-way
 * comparison and the C++26 member `visit` (P2637). Free `visit`, `get`,
 * `get_if`, and `holds_alternative` are provided below. `stdex::hash`,
 * `stdex::seeded_hash`, and `std::hash` specializations are available when
 * every alternative is hashable.
 *
 * @tparam Ts Alternative types; each must be a destructible, non-array object
 *         type, and at least one alternative is required.
 */
template <class... Ts>
class variant
{
  static_assert(sizeof...(Ts) > 0, "variant requires at least one alternative");
  static_assert((std::is_object_v<Ts> && ...), "variant alternatives must be object types (not reference, function, or void)");
  static_assert((!std::is_array_v<Ts> && ...), "variant alternatives must not be arrays");
  static_assert((std::is_destructible_v<Ts> && ...), "variant alternatives must be destructible (Cpp17Destructible)");

  static constexpr std::size_t N = sizeof...(Ts);

  using storage_type = union_storage<Ts...>;
  using first_type   = variant_detail::nth_type<0, Ts...>;

  template <std::size_t I>
  using nth_t = variant_detail::nth_type<I, Ts...>;

public:
  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr variant() noexcept(std::is_nothrow_default_constructible_v<first_type>)
  requires (std::is_default_constructible_v<first_type>)
      : s_()
  {
    s_.template emplace<0>();
  }

  constexpr variant(variant const &) = default;
  constexpr variant(variant &&)      = default;

  // Converting construction follows the P0608R3 overload-resolution rules
  // encoded in `variant_detail::select_overload` above.
  template <class T>
  requires (!std::is_same_v<std::remove_cvref_t<T>, variant> &&
            !variant_detail::is_in_place_tag<std::remove_cvref_t<T>>::value &&
            variant_detail::has_single_best_match<T &&, Ts...> &&
            std::is_constructible_v<variant_detail::select_alternative_t<T &&, Ts...>, T &&>)
  constexpr explicit(!std::is_convertible_v<T &&, variant_detail::select_alternative_t<T &&, Ts...>>) variant(T &&value)
      : s_()
  {
    s_.template emplace<variant_detail::select_index_v<T &&, Ts...>>(std::forward<T>(value));
  }

  template <class T, class... Args>
  requires (variant_detail::count_of_v<T, Ts...> == 1 && std::is_constructible_v<T, Args...>)
  constexpr explicit variant(std::in_place_type_t<T>, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<T, Args...>)
  {
    s_.template emplace<variant_detail::index_of_v<T, Ts...>>(std::forward<Args>(args)...);
  }

  template <class T, class U, class... Args>
  requires (variant_detail::count_of_v<T, Ts...> == 1 && std::is_constructible_v<T, std::initializer_list<U> &, Args...>)
  constexpr explicit variant(std::in_place_type_t<T>, std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<T, std::initializer_list<U> &, Args...>)
  {
    s_.template emplace<variant_detail::index_of_v<T, Ts...>>(il, std::forward<Args>(args)...);
  }

  template <std::size_t I, class... Args>
  requires (I < N && std::is_constructible_v<nth_t<I>, Args...>)
  constexpr explicit variant(std::in_place_index_t<I>, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<nth_t<I>, Args...>)
  {
    s_.template emplace<I>(std::forward<Args>(args)...);
  }

  template <std::size_t I, class U, class... Args>
  requires (I < N && std::is_constructible_v<nth_t<I>, std::initializer_list<U> &, Args...>)
  constexpr explicit variant(std::in_place_index_t<I>, std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<nth_t<I>, std::initializer_list<U> &, Args...>)
  {
    s_.template emplace<I>(il, std::forward<Args>(args)...);
  }

  constexpr ~variant() = default;

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr variant &operator= (variant const &)
  requires ((std::is_trivially_copy_constructible_v<Ts> &&
            std::is_trivially_copy_assignable_v<Ts> &&
            std::is_trivially_destructible_v<Ts>) && ...)
  = default;

  constexpr variant &operator= (variant const &rhs)
  requires (!((std::is_trivially_copy_constructible_v<Ts> &&
            std::is_trivially_copy_assignable_v<Ts> &&
            std::is_trivially_destructible_v<Ts>) && ...) &&
            ((std::is_copy_constructible_v<Ts> && std::is_copy_assignable_v<Ts>) && ...))
  {
    if (valueless_by_exception() && rhs.valueless_by_exception()) {
      // no effect
    } else if (rhs.valueless_by_exception()) {
      s_.destroy_active();
    } else if (index() == rhs.index()) {
      variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
        s_.template get<I>() = rhs.s_.template get<I>();
      });
    } else {
      variant_detail::at_index<N>(rhs, [&]<std::size_t J>(std::integral_constant<std::size_t, J>) {
        using alt_t = nth_t<J>;
        if constexpr (std::is_nothrow_copy_constructible_v<alt_t> || !std::is_nothrow_move_constructible_v<alt_t>) {
          s_.destroy_active();
          s_.template emplace<J>(rhs.template get<J>());
        } else {
          alt_t tmp(rhs.template get<J>()); // may throw: *this left unchanged (strong)
          s_.destroy_active();
          s_.template emplace<J>(std::move(tmp)); // nothrow commit
        }
      });
    }
    return *this;
  }

  constexpr variant &operator= (variant const &)
  requires (!((std::is_copy_constructible_v<Ts> && std::is_copy_assignable_v<Ts>) && ...))
  = delete;

  constexpr variant &operator= (variant &&)
  requires ((std::is_trivially_move_constructible_v<Ts> && std::is_trivially_move_assignable_v<Ts> &&
            std::is_trivially_destructible_v<Ts>) && ...)
  = default;

  constexpr variant &operator= (variant &&rhs)
      noexcept(((std::is_nothrow_move_constructible_v<Ts> && std::is_nothrow_move_assignable_v<Ts>) && ...))
  requires (!((std::is_trivially_move_constructible_v<Ts> &&
            std::is_trivially_move_assignable_v<Ts> &&
            std::is_trivially_destructible_v<Ts>) && ...) &&
            ((std::is_move_constructible_v<Ts> && std::is_move_assignable_v<Ts>) && ...))
  {
    if (valueless_by_exception() && rhs.valueless_by_exception()) {
      // no effect
    } else if (rhs.valueless_by_exception()) {
      s_.destroy_active();
    } else if (index() == rhs.index()) {
      variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
        s_.template get<I>() = std::move(rhs.s_.template get<I>());
      });
    } else {
      variant_detail::at_index<N>(rhs, [&]<std::size_t J>(std::integral_constant<std::size_t, J>) {
        // Move across alternatives: destroy then move-construct directly (the
        // standard allows a valueless variant if the move throws); this avoids
        // an extra move.
        s_.destroy_active();
        s_.template emplace<J>(std::move(rhs.template get<J>()));
      });
    }
    return *this;
  }

  constexpr variant &operator= (variant &&)
  requires (!((std::is_move_constructible_v<Ts> && std::is_move_assignable_v<Ts>) && ...))
  = delete;

  template <class T>
  requires (!std::is_same_v<std::remove_cvref_t<T>, variant> &&
            !variant_detail::is_in_place_tag<std::remove_cvref_t<T>>::value &&
            variant_detail::has_single_best_match<T &&, Ts...> &&
            std::is_constructible_v<variant_detail::select_alternative_t<T &&, Ts...>, T &&> &&
            std::is_assignable_v<variant_detail::select_alternative_t<T &&, Ts...> &, T &&>)
  constexpr variant &operator= (T &&value)
      noexcept(std::is_nothrow_assignable_v<variant_detail::select_alternative_t<T &&, Ts...> &, T &&> &&
               std::is_nothrow_constructible_v<variant_detail::select_alternative_t<T &&, Ts...>, T &&>)
  {
    constexpr std::size_t I = variant_detail::select_index_v<T &&, Ts...>;
    if (index() == I) {
      s_.template get<I>() = std::forward<T>(value);
    } else {
      s_.template emplace<I>(std::forward<T>(value));
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  constexpr std::size_t index() const noexcept { return s_.valueless() ? variant_npos : s_.index(); }

  constexpr bool valueless_by_exception() const noexcept { return s_.valueless(); }

  static constexpr std::size_t size() noexcept { return N; }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  template <std::size_t I>
  [[nodiscard]] constexpr nth_t<I> &get() &
  {
    static_assert(I < N, "variant::get<I>: index out of range");
    if (index() != I) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return s_.template get<I>();
  }

  template <std::size_t I>
  [[nodiscard]] constexpr nth_t<I> const &get() const &
  {
    static_assert(I < N, "variant::get<I>: index out of range");
    if (index() != I) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return s_.template get<I>();
  }

  template <std::size_t I>
  [[nodiscard]] constexpr nth_t<I> &&get() &&
  {
    static_assert(I < N, "variant::get<I>: index out of range");
    if (index() != I) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return static_cast<nth_t<I> &&>(s_.template get<I>());
  }

  template <std::size_t I>
  [[nodiscard]] constexpr nth_t<I> const &&get() const &&
  {
    static_assert(I < N, "variant::get<I>: index out of range");
    if (index() != I) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return static_cast<nth_t<I> const &&>(s_.template get<I>());
  }

  template <class T>
  [[nodiscard]] constexpr T &get() &
  {
    static_assert(variant_detail::count_of_v<T, Ts...> == 1, "variant::get<T>: T must occur exactly once");
    return this->template get<variant_detail::index_of_v<T, Ts...>>();
  }

  template <class T>
  [[nodiscard]] constexpr T const &get() const &
  {
    static_assert(variant_detail::count_of_v<T, Ts...> == 1, "variant::get<T>: T must occur exactly once");
    return this->template get<variant_detail::index_of_v<T, Ts...>>();
  }

  template <class T>
  [[nodiscard]] constexpr T &&get() &&
  {
    static_assert(variant_detail::count_of_v<T, Ts...> == 1, "variant::get<T>: T must occur exactly once");
    return std::move(this->template get<variant_detail::index_of_v<T, Ts...>>());
  }

  template <class T>
  [[nodiscard]] constexpr T const &&get() const &&
  {
    static_assert(variant_detail::count_of_v<T, Ts...> == 1, "variant::get<T>: T must occur exactly once");
    return std::move(this->template get<variant_detail::index_of_v<T, Ts...>>());
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <std::size_t I, class... Args>
  requires (I < N && std::is_constructible_v<nth_t<I>, Args...>)
  constexpr nth_t<I> &emplace(Args &&...args) noexcept(std::is_nothrow_constructible_v<nth_t<I>, Args...>)
  {
    return s_.template emplace<I>(std::forward<Args>(args)...);
  }

  template <std::size_t I, class U, class... Args>
  requires (I < N && std::is_constructible_v<nth_t<I>, std::initializer_list<U> &, Args...>)
  constexpr nth_t<I> &emplace(std::initializer_list<U> il, Args &&...args) noexcept(
      std::is_nothrow_constructible_v<nth_t<I>, std::initializer_list<U> &, Args...>)
  {
    return s_.template emplace<I>(il, std::forward<Args>(args)...);
  }

  template <class T, class... Args>
  requires (variant_detail::count_of_v<T, Ts...> == 1 && std::is_constructible_v<T, Args...>)
  constexpr T &emplace(Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...>)
  {
    return this->template emplace<variant_detail::index_of_v<T, Ts...>>(std::forward<Args>(args)...);
  }

  template <class T, class U, class... Args>
  requires (variant_detail::count_of_v<T, Ts...> == 1 && std::is_constructible_v<T, std::initializer_list<U> &, Args...>)
  constexpr T &emplace(std::initializer_list<U> il, Args &&...args) noexcept(
      std::is_nothrow_constructible_v<T, std::initializer_list<U> &, Args...>)
  {
    return this->template emplace<variant_detail::index_of_v<T, Ts...>>(il, std::forward<Args>(args)...);
  }

  constexpr void swap(variant &other) noexcept(((std::is_nothrow_move_constructible_v<Ts> && std::is_nothrow_swappable_v<Ts>) && ...))
  requires ((std::is_move_constructible_v<Ts> && std::is_swappable_v<Ts>) && ...)
  {
    if (valueless_by_exception() && other.valueless_by_exception()) {
      return;
    }
    if (index() == other.index()) {
      variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
        using std::swap;
        swap(s_.template get<I>(), other.s_.template get<I>());
      });
    } else {
      variant tmp(std::move(other));
      other = std::move(*this);
      *this = std::move(tmp);
    }
  }

  // ---------------------------------------------------------------------------
  // Visitation
  // ---------------------------------------------------------------------------

  // C++26 member `visit` (P2637): travels through the Cartesian product of the
  // active alternatives and propagates the value category of `*this`. A
  // valueless variant throws `bad_variant_access`.
  template <class Visitor>
  constexpr decltype(auto) visit(Visitor &&vis) &
  {
    if (valueless_by_exception()) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return variant_detail::visit_impl(std::forward<Visitor>(vis), *this);
  }

  template <class Visitor>
  constexpr decltype(auto) visit(Visitor &&vis) const &
  {
    if (valueless_by_exception()) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return variant_detail::visit_impl(std::forward<Visitor>(vis), *this);
  }

  template <class Visitor>
  constexpr decltype(auto) visit(Visitor &&vis) &&
  {
    if (valueless_by_exception()) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return variant_detail::visit_impl(std::forward<Visitor>(vis), std::move(*this));
  }

  template <class Visitor>
  constexpr decltype(auto) visit(Visitor &&vis) const &&
  {
    if (valueless_by_exception()) [[unlikely]] {
      variant_detail::throw_bad_variant_access();
    }
    return variant_detail::visit_impl(std::forward<Visitor>(vis), std::move(*this));
  }

  template <class R, class Visitor>
  constexpr R visit(Visitor &&vis) &
  {
    if constexpr (std::is_void_v<R>) {
      this->visit(std::forward<Visitor>(vis));
    } else {
      return static_cast<R>(this->visit(std::forward<Visitor>(vis)));
    }
  }

  template <class R, class Visitor>
  constexpr R visit(Visitor &&vis) const &
  {
    if constexpr (std::is_void_v<R>) {
      this->visit(std::forward<Visitor>(vis));
    } else {
      return static_cast<R>(this->visit(std::forward<Visitor>(vis)));
    }
  }

  template <class R, class Visitor>
  constexpr R visit(Visitor &&vis) &&
  {
    if constexpr (std::is_void_v<R>) {
      std::move(*this).visit(std::forward<Visitor>(vis));
    } else {
      return static_cast<R>(std::move(*this).visit(std::forward<Visitor>(vis)));
    }
  }

  template <class R, class Visitor>
  constexpr R visit(Visitor &&vis) const &&
  {
    if constexpr (std::is_void_v<R>) {
      std::move(*this).visit(std::forward<Visitor>(vis));
    } else {
      return static_cast<R>(std::move(*this).visit(std::forward<Visitor>(vis)));
    }
  }

private:
  storage_type s_;
};

// -----------------------------------------------------------------------------
// Non-member functions: get, get_if, and holds_alternative
// -----------------------------------------------------------------------------

template <std::size_t I, class... Ts>
constexpr variant_alternative_t<I, variant<Ts...>> &get(variant<Ts...> &v)
{
  return v.template get<I>();
}

template <std::size_t I, class... Ts>
constexpr variant_alternative_t<I, variant<Ts...>> const &get(variant<Ts...> const &v)
{
  return v.template get<I>();
}

template <std::size_t I, class... Ts>
constexpr variant_alternative_t<I, variant<Ts...>> &&get(variant<Ts...> &&v)
{
  return std::move(v).template get<I>();
}

template <std::size_t I, class... Ts>
constexpr variant_alternative_t<I, variant<Ts...>> const &&get(variant<Ts...> const &&v)
{
  return std::move(v).template get<I>();
}

template <class T, class... Ts>
constexpr T &get(variant<Ts...> &v)
{
  return v.template get<T>();
}

template <class T, class... Ts>
constexpr T const &get(variant<Ts...> const &v)
{
  return v.template get<T>();
}

template <class T, class... Ts>
constexpr T &&get(variant<Ts...> &&v)
{
  return std::move(v).template get<T>();
}

template <class T, class... Ts>
constexpr T const &&get(variant<Ts...> const &&v)
{
  return std::move(v).template get<T>();
}

template <std::size_t I, class... Ts>
constexpr variant_alternative_t<I, variant<Ts...>> *get_if(variant<Ts...> *p) noexcept
{
  static_assert(I < sizeof...(Ts), "get_if<I>: index out of range");
  if (p == nullptr || p->index() != I) [[unlikely]] {
    return nullptr;
  }
  return std::addressof(p->template get<I>());
}

template <std::size_t I, class... Ts>
constexpr variant_alternative_t<I, variant<Ts...>> const *get_if(variant<Ts...> const *p) noexcept
{
  static_assert(I < sizeof...(Ts), "get_if<I>: index out of range");
  if (p == nullptr || p->index() != I) [[unlikely]] {
    return nullptr;
  }
  return std::addressof(p->template get<I>());
}

template <class T, class... Ts>
constexpr T *get_if(variant<Ts...> *p) noexcept
{
  static_assert(variant_detail::count_of_v<T, Ts...> == 1, "get_if<T>: T must occur exactly once");
  return get_if<variant_detail::index_of_v<T, Ts...>>(p);
}

template <class T, class... Ts>
constexpr T const *get_if(variant<Ts...> const *p) noexcept
{
  static_assert(variant_detail::count_of_v<T, Ts...> == 1, "get_if<T>: T must occur exactly once");
  return get_if<variant_detail::index_of_v<T, Ts...>>(p);
}

template <class T, class... Ts>
constexpr bool holds_alternative(variant<Ts...> const &v) noexcept
{
  static_assert(variant_detail::count_of_v<T, Ts...> == 1, "holds_alternative<T>: T must occur exactly once");
  return v.index() == variant_detail::index_of_v<T, Ts...>;
}

// -----------------------------------------------------------------------------
// Non-member functions: visit
// -----------------------------------------------------------------------------

template <class Visitor, class... Variants>
requires (sizeof...(Variants) > 0)
constexpr decltype(auto) visit(Visitor &&vis, Variants &&...vars)
{
  if ((vars.valueless_by_exception() || ...)) [[unlikely]] {
    variant_detail::throw_bad_variant_access();
  }
  return variant_detail::visit_impl(std::forward<Visitor>(vis), std::forward<Variants>(vars)...);
}

template <class R, class Visitor, class... Variants>
requires (sizeof...(Variants) > 0)
constexpr R visit(Visitor &&vis, Variants &&...vars)
{
  if ((vars.valueless_by_exception() || ...)) [[unlikely]] {
    variant_detail::throw_bad_variant_access();
  }
  if constexpr (std::is_void_v<R>) {
    variant_detail::visit_impl(std::forward<Visitor>(vis), std::forward<Variants>(vars)...);
  } else {
    return static_cast<R>(variant_detail::visit_impl(std::forward<Visitor>(vis), std::forward<Variants>(vars)...));
  }
}

// -----------------------------------------------------------------------------
// Non-member functions: comparison
// -----------------------------------------------------------------------------

template <class... Ts>
requires ((requires (Ts const &t) { { t == t } -> std::convertible_to<bool>; }) && ...)
constexpr bool operator== (variant<Ts...> const &lhs, variant<Ts...> const &rhs)
{
  if (lhs.valueless_by_exception() || rhs.valueless_by_exception()) {
    return lhs.valueless_by_exception() && rhs.valueless_by_exception();
  }
  if (lhs.index() != rhs.index()) {
    return false;
  }
  return variant_detail::at_index<sizeof...(Ts)>(lhs, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
    return lhs.template get<I>() == rhs.template get<I>();
  });
}

template <class... Ts>
requires ((std::three_way_comparable<Ts> && ...))
constexpr auto operator<=> (variant<Ts...> const &lhs, variant<Ts...> const &rhs)
    -> typename variant_detail::compare_cat_of<std::tuple<Ts...>>::type
{
  using cmp_t            = typename variant_detail::compare_cat_of<std::tuple<Ts...>>::type;
  bool const left_empty  = lhs.valueless_by_exception();
  bool const right_empty = rhs.valueless_by_exception();
  if (left_empty || right_empty) {
    if (left_empty && right_empty) {
      return cmp_t(std::strong_ordering::equal);
    }
    return left_empty ? cmp_t(std::strong_ordering::less) : cmp_t(std::strong_ordering::greater);
  }
  if (lhs.index() != rhs.index()) {
    return cmp_t(lhs.index() <=> rhs.index());
  }
  return variant_detail::at_index<sizeof...(Ts)>(lhs, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) -> cmp_t {
    if constexpr (std::is_empty_v<std::remove_cvref_t<variant_detail::nth_type<I, Ts...>>>) {
      return cmp_t(std::strong_ordering::equal);
    } else {
      return static_cast<cmp_t>(lhs.template get<I>() <=> rhs.template get<I>());
    }
  });
}

// -----------------------------------------------------------------------------
// Non-member functions: swap
// -----------------------------------------------------------------------------

template <class... Ts>
constexpr void swap(variant<Ts...> &lhs, variant<Ts...> &rhs) noexcept(noexcept(lhs.swap(rhs)))
requires ((std::is_move_constructible_v<Ts> && std::is_swappable_v<Ts>) && ...)
{
  lhs.swap(rhs);
}

// -----------------------------------------------------------------------------
// Non-member functions: hash
// -----------------------------------------------------------------------------

// The active index is folded into the hash, so two alternatives with equal
// hashes stay distinguishable before mixing.
template <class... Ts>
requires ((::stdex::hash_invocable<std::remove_const_t<Ts>> && ...))
struct hash<variant<Ts...>>
{
  using argument_type = variant<Ts...>;
  using result_type   = std::size_t;

  [[nodiscard]] constexpr std::size_t operator() (argument_type const &v, std::uint64_t const seed = 0) const
      noexcept((noexcept(stdex::hash<std::remove_const_t<Ts>> {}(std::declval<std::remove_const_t<Ts> const &>(), seed)) && ...))
  {
    if (v.valueless_by_exception()) {
      return stdex::hash<std::size_t> {}(variant_npos, seed);
    }
    std::size_t const index = v.index();
    return variant_detail::at_index<sizeof...(Ts)>(v, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
      using alt_t = std::remove_const_t<variant_detail::nth_type<I, Ts...>>;
      std::uint64_t const alt_hash = static_cast<std::uint64_t>(stdex::hash<alt_t> {}(v.template get<I>(), seed));
      return stdex::hash<uint128_t> {}(uint128_t { alt_hash, static_cast<std::uint64_t>(index) }, seed);
    });
  }
};

template <class... Ts>
requires ((::stdex::hash_invocable<std::remove_const_t<Ts>> && ...))
struct seeded_hash<variant<Ts...>>
{
  using argument_type = variant<Ts...>;
  using result_type   = std::size_t;

  std::uint64_t seed {};

  [[nodiscard]] constexpr std::size_t operator() (argument_type const &v) const
      noexcept(noexcept(stdex::hash<variant<Ts...>> {}(v, seed)))
  {
    return stdex::hash<variant<Ts...>> {}(v, seed);
  }

  friend constexpr bool operator== (seeded_hash const &, seeded_hash const &) noexcept = default;
};
} // namespace stdex

// -----------------------------------------------------------------------------
// std::hash specialization
// -----------------------------------------------------------------------------

namespace std
{
template <>
struct hash<stdex::monostate>
{
  constexpr std::size_t operator() (stdex::monostate value) const noexcept
  {
    return stdex::hash<stdex::monostate> {}(value);
  }
};

template <class... Ts>
requires ((::stdex::hash_invocable<std::remove_const_t<Ts>> && ...))
struct hash<stdex::variant<Ts...>>
{
  constexpr std::size_t operator() (stdex::variant<Ts...> const &v) const
      noexcept(noexcept(stdex::hash<stdex::variant<Ts...>> {}(v)))
  {
    return stdex::hash<stdex::variant<Ts...>> {}(v);
  }
};
} // namespace std
