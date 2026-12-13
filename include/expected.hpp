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
#include <functional>       // std::invoke
#include <initializer_list> // std::initializer_list
#include <memory>           // std::addressof
#include <tuple>            // std::tuple, std::tuple_element_t
#include <type_traits>      // std::is_*, std::remove_cv_t, std::remove_cvref_t
#include <utility>          // std::in_place_t, std::forward, std::move, std::swap

#include "union_storage.hpp" // union_storage

/**
 * @brief Makes `expected` `[[nodiscard]]` unless `STDEX_EXPECTED_NO_NODISCARD`
 *        is defined before inclusion.
 *
 * @details
 * An unobserved `expected` is usually a dropped error. Defining the macro
 * gives the discardable behavior of `std::expected`.
 */
#if defined(STDEX_EXPECTED_NO_NODISCARD)
#  define STDEX_EXPECTED_NODISCARD
#else
#  define STDEX_EXPECTED_NODISCARD [[nodiscard]]
#endif

/**
 * @brief Precondition check used by `operator*`, `operator->`, and `error()`.
 *
 * @details
 * Debug builds use `assert`. Defining `STDEX_EXPECTED_HARDENING` turns a
 * violated precondition into an unconditional `std::abort`, so release builds
 * fail fast instead of continuing with undefined behavior.
 *
 * @param expr Expression that must hold.
 */
#if defined(STDEX_EXPECTED_HARDENING)
#  define STDEX_EXPECTED_CHECK(expr) ((expr) ? static_cast<void>(0) : std::abort())
#else
#  define STDEX_EXPECTED_CHECK(expr) assert(expr)
#endif

namespace stdex
{
template <class E>
class unexpected;
template <class T, class E>
class expected;

namespace expected_detail
{
template <class T>
struct is_unexpected : std::false_type
{
};

template <class E>
struct is_unexpected<unexpected<E>> : std::true_type
{
};

template <class T>
inline constexpr bool is_unexpected_v = is_unexpected<std::remove_cvref_t<T>>::value;

/// @brief Whether `E` is a valid error type: a cv-unqualified, non-array
/// object type that is not an `unexpected` specialization
/// ([expected.un.general]).
template <class E>
inline constexpr bool is_valid_error_type =
    std::is_object_v<E> && !std::is_array_v<E> && !std::is_const_v<E> && !std::is_volatile_v<E> &&
    !is_unexpected_v<E>;
} // namespace expected_detail

/** @brief Tag selecting the unexpected (error) constructor. */
struct unexpect_t
{
  explicit constexpr unexpect_t() = default;
};

/** @brief Instance of `unexpect_t` passed to the error-side constructor. */
inline constexpr unexpect_t unexpect {};

template <class E>
class bad_expected_access; // primary

/**
 * @brief Common base of every `bad_expected_access<E>`; the `void`
 * specialization carries no error value.
 */
template <>
class bad_expected_access<void> : public std::exception
{
protected:
  bad_expected_access() noexcept                                   = default;
  bad_expected_access(bad_expected_access const &)                 = default;
  bad_expected_access(bad_expected_access &&) noexcept             = default;
  bad_expected_access &operator= (bad_expected_access const &)     = default;
  bad_expected_access &operator= (bad_expected_access &&) noexcept = default;
  ~bad_expected_access() override                                  = default;

public:
  char const *what() const noexcept override { return "bad expected access"; }
};

/**
 * @brief Exception thrown by `expected::value()` when an error is stored.
 *
 * @tparam E Stored error type; a copy is kept for `error()`.
 */
template <class E>
class bad_expected_access : public bad_expected_access<void>
{
  E err_; ///< Copy of the error that caused the access.

public:
  explicit bad_expected_access(E e)
      : err_(std::move(e))
  {
  }

  E &error() & noexcept { return err_; }
  E const &error() const & noexcept { return err_; }
  E &&error() && noexcept { return std::move(err_); }
  E const &&error() const && noexcept { return std::move(err_); }
};

/**
 * @brief Wraps an error value for the error-side `expected` constructor and
 *        for comparison with `unexpect`.
 *
 * @details
 * The constructor is implicit when `E` is implicitly constructible from the
 * argument, matching `std::unexpected`. There is no default constructor.
 *
 * @tparam E Error type; must be a cv-unqualified, non-array object type that
 *         is not an `unexpected` specialization.
 */
template <class E>
class unexpected
{
  static_assert(expected_detail::is_valid_error_type<E>,
                "unexpected<E> requires a cv-unqualified, non-array object type that is not an unexpected specialization");

  E err_; ///< Stored error.

public:
  unexpected() = delete;

  template <class G = E>
  requires (!std::is_same_v<std::remove_cvref_t<G>, unexpected> &&
            !std::is_same_v<std::remove_cvref_t<G>, std::in_place_t> &&
            std::is_constructible_v<E, G>)
  constexpr explicit(!std::is_convertible_v<G, E>) unexpected(G &&e) noexcept(std::is_nothrow_constructible_v<E, G>)
      : err_(std::forward<G>(e))
  {
  }

  template <class... Args>
  requires (std::is_constructible_v<E, Args...>)
  constexpr explicit unexpected(std::in_place_t, Args &&...args) noexcept(std::is_nothrow_constructible_v<E, Args...>)
      : err_(std::forward<Args>(args)...)
  {
  }

  template <class U, class... Args>
  requires (std::is_constructible_v<E, std::initializer_list<U> &, Args...>)
  constexpr explicit unexpected(std::in_place_t, std::initializer_list<U> il, Args &&...args) noexcept(
      std::is_nothrow_constructible_v<E, std::initializer_list<U> &, Args...>)
      : err_(il, std::forward<Args>(args)...)
  {
  }

  constexpr E &error() & noexcept { return err_; }
  constexpr E const &error() const & noexcept { return err_; }
  constexpr E &&error() && noexcept { return std::move(err_); }
  constexpr E const &&error() const && noexcept { return std::move(err_); }

  constexpr void swap(unexpected &other) noexcept(std::is_nothrow_swappable_v<E>)
  {
    using std::swap;
    swap(err_, other.err_);
  }

  template <class E2>
  requires requires (E const &a, E2 const &b) { { a == b } -> std::convertible_to<bool>; }
  friend constexpr bool operator== (unexpected const &lhs, unexpected<E2> const &rhs) noexcept(noexcept(lhs.error() == rhs.error()))
  {
    return lhs.error() == rhs.error();
  }
};

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

template <class E>
unexpected(E) -> unexpected<E>;

// ---------------------------------------------------------------------------
// Non-member functions: Swap
// ---------------------------------------------------------------------------

template <class E>
constexpr void swap(unexpected<E> &lhs, unexpected<E> &rhs) noexcept(noexcept(lhs.swap(rhs)))
{
  lhs.swap(rhs);
}

namespace expected_detail
{
template <class T>
struct is_expected : std::false_type
{
};

template <class T, class E>
struct is_expected<expected<T, E>> : std::true_type
{
};

template <class T>
inline constexpr bool is_expected_v = is_expected<std::remove_cvref_t<T>>::value;

/// @brief Whether `X::error_type` exists and equals `E`.
///
/// `and_then` requires its returned `expected` to share this `expected`'s error
/// type. An `X` without `error_type` yields `false` instead of a hard error.
template <class X, class E, class = void>
struct same_error_type : std::false_type
{
};
template <class X, class E>
struct same_error_type<X, E, std::void_t<typename X::error_type>> : std::is_same<typename X::error_type, E>
{
};

template <class E>
[[noreturn]] inline void throw_bad_expected_access(E &&e)
{
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
  // Callers enforce E's copy-constructibility; [except.throw]/5 requires the
  // exception type to be copy-initializable from a const lvalue.
  throw bad_expected_access<std::remove_cvref_t<E>>(std::forward<E>(e));
#else
  (void) e;
  std::abort();
#endif
}
} // namespace expected_detail

/**
 * @brief Holds exactly one of a value `T` or an error `E`, and is never
 *        valueless.
 *
 * @details
 * Storage and the P0848 special members use `union_storage<T, E>` (index 0 =
 * value, index 1 = error). Transitions that must preserve the invariant
 * (copy/move assignment and converting assignment) construct a temporary
 * first, so a throwing construction leaves the object unchanged whenever the
 * alternatives allow it.
 *
 * @tparam T Value type; must be a non-reference object type.
 * @tparam E Error type; must be a cv-unqualified, non-array object type that
 *         is not an `unexpected` specialization.
 */
template <class T, class E>
class STDEX_EXPECTED_NODISCARD expected
{
  static_assert(!std::is_reference_v<T>, "expected<T,E> requires non-reference T");
  static_assert(!std::is_function_v<T> && !std::is_array_v<T>, "expected<T,E> requires a non-function, non-array T");
  static_assert(!std::is_same_v<std::remove_cv_t<T>, std::in_place_t>, "T must not be std::in_place_t");
  static_assert(!std::is_same_v<std::remove_cv_t<T>, unexpect_t>, "T must not be unexpect_t");
  static_assert(!expected_detail::is_unexpected_v<T>, "T must not be an unexpected specialization");
  static_assert(expected_detail::is_valid_error_type<E>,
                "expected<T,E> requires E to be a cv-unqualified, non-array object type that is not an unexpected specialization");

  static constexpr std::size_t val_index = 0;
  static constexpr std::size_t err_index = 1;

  using storage_type = union_storage<T, E>;

  template <class, class>
  friend class expected;

  /**
   * @brief Builds the stored alternative `I` directly from
   *        `std::invoke(f, args...)`.
   *
   * No intervening temporary, so a non-movable value or error needs no extra
   * move (`transform` and `transform_error`; LWG-4509 analogue for
   * `expected`).
   */
  template <std::size_t I, class F, class... Args>
  constexpr explicit expected(union_storage_detail::from_invoke_t<I>, F &&f, Args &&...args)
  {
    s_.template emplace_with_invoke<I>(std::forward<F>(f), std::forward<Args>(args)...);
  }

public:
  using value_type      = T;
  using error_type      = E;
  using unexpected_type = unexpected<E>;

  /** @brief `expected` with value type `U` and the same `error_type`. */
  template <class U>
  using rebind = expected<U, error_type>;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr expected() noexcept(std::is_nothrow_default_constructible_v<T>)
  requires (std::is_default_constructible_v<T>)
      : s_()
  {
    s_.template emplace<val_index>();
  }

  constexpr expected(expected const &) = default;
  constexpr expected(expected &&)      = default;

  template <class U, class G>
  requires (!std::is_same_v<U, T> || !std::is_same_v<G, E>) &&
           std::is_constructible_v<T, U const &> && std::is_constructible_v<E, G const &>
  constexpr explicit(!std::is_convertible_v<U const &, T> || !std::is_convertible_v<G const &, E>)
  expected(expected<U, G> const &other)
      : s_()
  {
    if (other.has_value()) {
      s_.template emplace<val_index>(*other);
    } else {
      s_.template emplace<err_index>(other.error());
    }
  }

  template <class U, class G>
  requires (!std::is_same_v<U, T> || !std::is_same_v<G, E>) &&
           std::is_constructible_v<T, U> && std::is_constructible_v<E, G>
  constexpr explicit(!std::is_convertible_v<U, T> || !std::is_convertible_v<G, E>)
  expected(expected<U, G> &&other)
      : s_()
  {
    if (other.has_value()) {
      s_.template emplace<val_index>(std::move(*other));
    } else {
      s_.template emplace<err_index>(std::move(other).error());
    }
  }

  template <class U = T>
  requires (!std::is_same_v<std::remove_cvref_t<U>, expected> &&
            !std::is_same_v<std::remove_cvref_t<U>, std::in_place_t> &&
            !std::is_same_v<std::remove_cvref_t<U>, unexpect_t> &&
            !expected_detail::is_unexpected_v<U> &&
            std::is_constructible_v<T, U>)
  constexpr explicit(!std::is_convertible_v<U, T>) expected(U &&value)
      noexcept(std::is_nothrow_constructible_v<T, U>)
      : s_()
  {
    s_.template emplace<val_index>(std::forward<U>(value));
  }

  template <class G>
  requires (std::is_constructible_v<E, G const &>)
  constexpr explicit(!std::is_convertible_v<G const &, E>) expected(unexpected<G> const &u)
      noexcept(std::is_nothrow_constructible_v<E, G const &>)
      : s_()
  {
    s_.template emplace<err_index>(u.error());
  }

  template <class G>
  requires (std::is_constructible_v<E, G>)
  constexpr explicit(!std::is_convertible_v<G, E>) expected(unexpected<G> &&u)
      noexcept(std::is_nothrow_constructible_v<E, G>)
      : s_()
  {
    s_.template emplace<err_index>(std::move(u).error());
  }

  template <class... Args>
  requires (std::is_constructible_v<T, Args...>)
  constexpr explicit expected(std::in_place_t, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<T, Args...>)
      : s_()
  {
    s_.template emplace<val_index>(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  requires (std::is_constructible_v<T, std::initializer_list<U> &, Args...>)
  constexpr explicit expected(std::in_place_t, std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<T, std::initializer_list<U> &, Args...>)
      : s_()
  {
    s_.template emplace<val_index>(il, std::forward<Args>(args)...);
  }

  template <class... Args>
  requires (std::is_constructible_v<E, Args...>)
  constexpr explicit expected(unexpect_t, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<E, Args...>)
      : s_()
  {
    s_.template emplace<err_index>(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  requires (std::is_constructible_v<E, std::initializer_list<U> &, Args...>)
  constexpr explicit expected(unexpect_t, std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<E, std::initializer_list<U> &, Args...>)
      : s_()
  {
    s_.template emplace<err_index>(il, std::forward<Args>(args)...);
  }

  constexpr ~expected() = default;

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  /**
   * @note P0848-conditional triviality; otherwise the state transition
   *       reinitializes under the strong guarantee.
   */
  constexpr expected &operator= (expected const &)
  requires (std::is_trivially_copy_constructible_v<T> && std::is_trivially_copy_assignable_v<T> && std::is_trivially_destructible_v<T> &&
            std::is_trivially_copy_constructible_v<E> && std::is_trivially_copy_assignable_v<E> && std::is_trivially_destructible_v<E>)
  = default;

  constexpr expected &operator= (expected const &other)
      noexcept(std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_copy_assignable_v<T> &&
               std::is_nothrow_copy_constructible_v<E> && std::is_nothrow_copy_assignable_v<E>)
  requires (!(std::is_trivially_copy_constructible_v<T> &&
            std::is_trivially_copy_assignable_v<T> &&
            std::is_trivially_destructible_v<T> &&
            std::is_trivially_copy_constructible_v<E> &&
            std::is_trivially_copy_assignable_v<E> &&
            std::is_trivially_destructible_v<E>) &&
            std::is_copy_constructible_v<T> &&
            std::is_copy_assignable_v<T> &&
            std::is_copy_constructible_v<E> &&
            std::is_copy_assignable_v<E> &&
            (std::is_nothrow_move_constructible_v<T> || std::is_nothrow_move_constructible_v<E>))
  {
    if (has_value() && other.has_value()) {
      s_.template get<val_index>() = other.s_.template get<val_index>();
    } else if (!has_value() && !other.has_value()) {
      s_.template get<err_index>() = other.s_.template get<err_index>();
    } else if (has_value()) {
      reinit_expected_<err_index, val_index>(s_, other.s_.template get<err_index>());
    } else {
      reinit_expected_<val_index, err_index>(s_, other.s_.template get<val_index>());
    }
    return *this;
  }

  constexpr expected &operator= (expected const &)
  requires (!(std::is_copy_constructible_v<T> && std::is_copy_assignable_v<T> &&
            std::is_copy_constructible_v<E> && std::is_copy_assignable_v<E> &&
            (std::is_nothrow_move_constructible_v<T> || std::is_nothrow_move_constructible_v<E>)))
  = delete;

  constexpr expected &operator= (expected &&)
  requires (std::is_trivially_move_constructible_v<T> && std::is_trivially_move_assignable_v<T> && std::is_trivially_destructible_v<T> &&
            std::is_trivially_move_constructible_v<E> && std::is_trivially_move_assignable_v<E> && std::is_trivially_destructible_v<E>)
  = default;

  constexpr expected &operator= (expected &&other)
    noexcept(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T> &&
             std::is_nothrow_move_constructible_v<E> && std::is_nothrow_move_assignable_v<E>)
  requires (!(std::is_trivially_move_constructible_v<T> &&
            std::is_trivially_move_assignable_v<T> &&
            std::is_trivially_destructible_v<T> &&
            std::is_trivially_move_constructible_v<E> &&
            std::is_trivially_move_assignable_v<E> &&
            std::is_trivially_destructible_v<E>) &&
            std::is_move_constructible_v<T> &&
            std::is_move_assignable_v<T> &&
            std::is_move_constructible_v<E> &&
            std::is_move_assignable_v<E> &&
            (std::is_nothrow_move_constructible_v<T> || std::is_nothrow_move_constructible_v<E>))
  {
    if (has_value() && other.has_value()) {
      s_.template get<val_index>() = std::move(other.s_.template get<val_index>());
    } else if (!has_value() && !other.has_value()) {
      s_.template get<err_index>() = std::move(other.s_.template get<err_index>());
    } else if (has_value()) {
      reinit_expected_<err_index, val_index>(s_, std::move(other.s_.template get<err_index>()));
    } else {
      reinit_expected_<val_index, err_index>(s_, std::move(other.s_.template get<val_index>()));
    }
    return *this;
  }

  constexpr expected &operator= (expected &&)
  requires (!(std::is_move_constructible_v<T> && std::is_move_assignable_v<T> &&
            std::is_move_constructible_v<E> && std::is_move_assignable_v<E> &&
            (std::is_nothrow_move_constructible_v<T> || std::is_nothrow_move_constructible_v<E>)))
  = delete;

  template <class U = T>
  requires (!std::is_same_v<std::remove_cvref_t<U>, expected> &&
            !std::is_same_v<std::remove_cvref_t<U>, std::in_place_t> &&
            !std::is_same_v<std::remove_cvref_t<U>, unexpect_t> &&
            !expected_detail::is_unexpected_v<U> &&
            std::is_constructible_v<T, U> &&
            std::is_assignable_v<T &, U> &&
            (std::is_nothrow_constructible_v<T, U> || std::is_nothrow_move_constructible_v<T> ||
             std::is_nothrow_move_constructible_v<E>))
  constexpr expected &operator= (U &&value) noexcept(std::is_nothrow_constructible_v<T, U> && std::is_nothrow_assignable_v<T &, U>)
  {
    if (has_value()) {
      s_.template get<val_index>() = std::forward<U>(value);
    } else {
      reinit_expected_<val_index, err_index>(s_, std::forward<U>(value));
    }
    return *this;
  }

  template <class G>
  requires (std::is_constructible_v<E, G const &> && std::is_assignable_v<E &, G const &> &&
            (std::is_nothrow_constructible_v<E, G const &> || std::is_nothrow_move_constructible_v<T> ||
             std::is_nothrow_move_constructible_v<E>))
  constexpr expected &operator= (unexpected<G> const &u)
  {
    if (has_value()) {
      reinit_expected_<err_index, val_index>(s_, u.error());
    } else {
      s_.template get<err_index>() = u.error();
    }
    return *this;
  }

  template <class G>
  requires (std::is_constructible_v<E, G> && std::is_assignable_v<E &, G> &&
            (std::is_nothrow_constructible_v<E, G> || std::is_nothrow_move_constructible_v<T> ||
             std::is_nothrow_move_constructible_v<E>))
  constexpr expected &operator= (unexpected<G> &&u)
  {
    if (has_value()) {
      reinit_expected_<err_index, val_index>(s_, std::move(u).error());
    } else {
      s_.template get<err_index>() = std::move(u).error();
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  constexpr bool has_value() const noexcept { return s_.index() == val_index; }
  constexpr bool has_error() const noexcept { return !has_value(); }

  constexpr explicit operator bool() const noexcept { return has_value(); }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr T const *operator->() const noexcept
  {
    STDEX_EXPECTED_CHECK(has_value());
    return std::addressof(s_.template get<val_index>());
  }

  [[nodiscard]] constexpr T *operator->() noexcept
  {
    STDEX_EXPECTED_CHECK(has_value());
    return std::addressof(s_.template get<val_index>());
  }

  [[nodiscard]] constexpr T const &operator* () const & noexcept
  {
    STDEX_EXPECTED_CHECK(has_value());
    return s_.template get<val_index>();
  }

  [[nodiscard]] constexpr T &operator* () & noexcept
  {
    STDEX_EXPECTED_CHECK(has_value());
    return s_.template get<val_index>();
  }

  [[nodiscard]] constexpr T &&operator* () && noexcept
  {
    STDEX_EXPECTED_CHECK(has_value());
    return std::move(s_.template get<val_index>());
  }

  [[nodiscard]] constexpr T const &&operator* () const && noexcept
  {
    STDEX_EXPECTED_CHECK(has_value());
    return std::move(s_.template get<val_index>());
  }

  [[nodiscard]] constexpr T const &value() const &
  {
    static_assert(std::is_copy_constructible_v<E>, "expected::value() const&: E must be copy constructible");
    if (!has_value()) [[unlikely]] {
      expected_detail::throw_bad_expected_access(s_.template get<err_index>());
    }
    return s_.template get<val_index>();
  }

  [[nodiscard]] constexpr T &value() &
  {
    static_assert(std::is_copy_constructible_v<E>, "expected::value() &: E must be copy constructible");
    if (!has_value()) [[unlikely]] {
      expected_detail::throw_bad_expected_access(s_.template get<err_index>());
    }
    return s_.template get<val_index>();
  }

  [[nodiscard]] constexpr T &&value() &&
  {
    static_assert(std::is_copy_constructible_v<E> && std::is_move_constructible_v<E>,
                  "expected::value() &&: E must be copy- and move-constructible");
    if (!has_value()) [[unlikely]] {
      expected_detail::throw_bad_expected_access(std::move(s_.template get<err_index>()));
    }
    return std::move(s_.template get<val_index>());
  }

  [[nodiscard]] constexpr T const &&value() const &&
  {
    static_assert(std::is_copy_constructible_v<E>, "expected::value() const&&: E must be copy constructible");
    static_assert(std::is_constructible_v<E, const E&&>, "expected::value() const&&: E must be constructible from const E&&");
    if (!has_value()) [[unlikely]] {
      expected_detail::throw_bad_expected_access(std::move(s_.template get<err_index>()));
    }
    return std::move(s_.template get<val_index>());
  }

  [[nodiscard]] constexpr E const &error() const & noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return s_.template get<err_index>();
  }

  [[nodiscard]] constexpr E &error() & noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return s_.template get<err_index>();
  }

  [[nodiscard]] constexpr E &&error() && noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return std::move(s_.template get<err_index>());
  }

  [[nodiscard]] constexpr E const &&error() const && noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return std::move(s_.template get<err_index>());
  }

  // ---------------------------------------------------------------------------
  // Fallback access
  // ---------------------------------------------------------------------------

  template <class U = std::remove_cv_t<T>>
  [[nodiscard]] constexpr std::remove_cv_t<T> value_or(U &&default_value) const &
  {
    using X = std::remove_cv_t<T>;
    static_assert(std::is_convertible_v<T const &, X>,
                  "expected::value_or: const T& must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    static_assert(std::is_convertible_v<U, X>,
                  "expected::value_or: U must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    if (has_value()) {
      return s_.template get<val_index>();
    }
    return std::forward<U>(default_value);
  }

  template <class U = std::remove_cv_t<T>>
  [[nodiscard]] constexpr std::remove_cv_t<T> value_or(U &&default_value) &&
  {
    using X = std::remove_cv_t<T>;
    static_assert(std::is_convertible_v<T, X>,
                  "expected::value_or: T must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    static_assert(std::is_convertible_v<U, X>,
                  "expected::value_or: U must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    if (has_value()) {
      return std::move(s_.template get<val_index>());
    }
    return std::forward<U>(default_value);
  }

  /**
   * @brief Constructs the fallback in place from `args` when no value is stored.
   *
   * @details
   * The arguments are used only on the no-value path, so the fallback is built
   * directly instead of through an intermediate `T` that would then be moved.
   * This is the P3413R0 companion to `value_or_else`.
   */
  template <class... Args>
  [[nodiscard]] constexpr T value_or_construct(Args &&...args) const &
  {
    static_assert(std::is_copy_constructible_v<T>, "expected::value_or_construct: T must be copy constructible");
    static_assert(std::is_constructible_v<T, Args...>,
                  "expected::value_or_construct: T must be constructible from Args (P3413R0)");
    if (has_value()) {
      return s_.template get<val_index>();
    }
    return T(std::forward<Args>(args)...);
  }

  template <class... Args>
  [[nodiscard]] constexpr T value_or_construct(Args &&...args) &&
  {
    static_assert(std::is_move_constructible_v<T>, "expected::value_or_construct: T must be move constructible");
    static_assert(std::is_constructible_v<T, Args...>,
                  "expected::value_or_construct: T must be constructible from Args (P3413R0)");
    if (has_value()) {
      return std::move(s_.template get<val_index>());
    }
    return T(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  [[nodiscard]] constexpr T value_or_construct(std::initializer_list<U> il, Args &&...args) const &
  {
    static_assert(std::is_copy_constructible_v<T>, "expected::value_or_construct: T must be copy constructible");
    static_assert(std::is_constructible_v<T, std::initializer_list<U> &, Args...>,
                  "expected::value_or_construct: T must be constructible from (initializer_list, Args) (P3413R0)");
    if (has_value()) {
      return s_.template get<val_index>();
    }
    return T(il, std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  [[nodiscard]] constexpr T value_or_construct(std::initializer_list<U> il, Args &&...args) &&
  {
    static_assert(std::is_move_constructible_v<T>, "expected::value_or_construct: T must be move constructible");
    static_assert(std::is_constructible_v<T, std::initializer_list<U> &, Args...>,
                  "expected::value_or_construct: T must be constructible from (initializer_list, Args) (P3413R0)");
    if (has_value()) {
      return std::move(s_.template get<val_index>());
    }
    return T(il, std::forward<Args>(args)...);
  }

  /**
   * @brief Returns the stored value, or the result of `f` when no value is stored.
   *
   * @details
   * Accepts a nullary callable or an error-fed callable `f(error())`; the
   * error-fed form is selected when both are invocable. This is the P3413R0
   * lazy fallback.
   */
  template <class F>
  requires (std::invocable<F> || std::invocable<F, E const &>)
  [[nodiscard]] constexpr T value_or_else(F &&f) const &
  {
    static_assert(std::is_copy_constructible_v<T>, "expected::value_or_else: T must be copy constructible");
    if (has_value()) {
      return s_.template get<val_index>();
    }
    if constexpr (std::invocable<F, E const &>) {
      static_assert(std::is_convertible_v<std::invoke_result_t<F, E const &>, T>,
                    "expected::value_or_else: f(error()) must be convertible to T (P3413R0)");
      return std::invoke(std::forward<F>(f), s_.template get<err_index>());
    } else {
      static_assert(std::is_convertible_v<std::invoke_result_t<F>, T>,
                    "expected::value_or_else: f() must be convertible to T (P3413R0)");
      return std::invoke(std::forward<F>(f));
    }
  }

  template <class F>
  requires (std::invocable<F> || std::invocable<F, E &&>)
  [[nodiscard]] constexpr T value_or_else(F &&f) &&
  {
    static_assert(std::is_move_constructible_v<T>, "expected::value_or_else: T must be move constructible");
    if (has_value()) {
      return std::move(s_.template get<val_index>());
    }
    if constexpr (std::invocable<F, E &&>) {
      static_assert(std::is_convertible_v<std::invoke_result_t<F, E &&>, T>,
                    "expected::value_or_else: f(error()) must be convertible to T (P3413R0)");
      return std::invoke(std::forward<F>(f), std::move(s_.template get<err_index>()));
    } else {
      static_assert(std::is_convertible_v<std::invoke_result_t<F>, T>,
                    "expected::value_or_else: f() must be convertible to T (P3413R0)");
      return std::invoke(std::forward<F>(f));
    }
  }

  template <class G = E>
  [[nodiscard]] constexpr E error_or(G &&default_value) const &
  {
    static_assert(std::is_copy_constructible_v<E>, "expected::error_or: E must be copy constructible");
    static_assert(std::is_convertible_v<G, E>, "expected::error_or: G must be convertible to E (LWG-4281/4406)");
    if (has_value()) {
      return std::forward<G>(default_value);
    }
    return s_.template get<err_index>();
  }

  template <class G = E>
  [[nodiscard]] constexpr E error_or(G &&default_value) &&
  {
    static_assert(std::is_move_constructible_v<E>, "expected::error_or: E must be move constructible");
    static_assert(std::is_convertible_v<G, E>, "expected::error_or: G must be convertible to E (LWG-4281/4406)");
    if (has_value()) {
      return std::forward<G>(default_value);
    }
    return std::move(s_.template get<err_index>());
  }

  // ---------------------------------------------------------------------------
  // Monadic operations
  // ---------------------------------------------------------------------------

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) &
  {
    using result_t = std::invoke_result_t<F, T &>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), s_.template get<val_index>());
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const &
  {
    using result_t = std::invoke_result_t<F, T const &>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), s_.template get<val_index>());
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) &&
  {
    using result_t = std::invoke_result_t<F, T &&>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), std::move(s_.template get<val_index>()));
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const &&
  {
    using result_t = std::invoke_result_t<F, T const &&>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), std::move(s_.template get<val_index>()));
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) &
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T &>>;
    static_assert_expected_transformable_<result_t>();
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f), s_.template get<val_index>());
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<val_index> {}, std::forward<F>(f),
                                     s_.template get<val_index>());
      }
    }
    return expected<result_t, E>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) const &
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T const &>>;
    static_assert_expected_transformable_<result_t>();
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f), s_.template get<val_index>());
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<val_index> {}, std::forward<F>(f),
                                     s_.template get<val_index>());
      }
    }
    return expected<result_t, E>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) &&
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T &&>>;
    static_assert_expected_transformable_<result_t>();
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f), std::move(s_.template get<val_index>()));
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<val_index> {}, std::forward<F>(f),
                                     std::move(s_.template get<val_index>()));
      }
    }
    return expected<result_t, E>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) const &&
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T const &&>>;
    static_assert_expected_transformable_<result_t>();
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f), std::move(s_.template get<val_index>()));
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<val_index> {}, std::forward<F>(f),
                                     std::move(s_.template get<val_index>()));
      }
    }
    return expected<result_t, E>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  requires (std::is_constructible_v<T, T &>)
  [[nodiscard]] constexpr auto or_else(F &&f) &
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E &>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>, "expected::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t(std::in_place, s_.template get<val_index>());
    }
    return std::invoke(std::forward<F>(f), s_.template get<err_index>());
  }

  template <class F>
  requires (std::is_constructible_v<T, T const &>)
  [[nodiscard]] constexpr auto or_else(F &&f) const &
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E const &>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>, "expected::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t(std::in_place, s_.template get<val_index>());
    }
    return std::invoke(std::forward<F>(f), s_.template get<err_index>());
  }

  template <class F>
  requires (std::is_constructible_v<T, T &&>)
  [[nodiscard]] constexpr auto or_else(F &&f) &&
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E &&>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>, "expected::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t(std::in_place, std::move(s_.template get<val_index>()));
    }
    return std::invoke(std::forward<F>(f), std::move(s_.template get<err_index>()));
  }

  template <class F>
  requires (std::is_constructible_v<T, T const &&>)
  [[nodiscard]] constexpr auto or_else(F &&f) const &&
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E const &&>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>, "expected::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t(std::in_place, std::move(s_.template get<val_index>()));
    }
    return std::invoke(std::forward<F>(f), std::move(s_.template get<err_index>()));
  }

  template <class F>
  requires (std::is_constructible_v<T, T &>)
  [[nodiscard]] constexpr auto transform_error(F &&f) &
  {
    static_assert(std::invocable<F, E &>,
                  "expected::transform_error: F must be invocable with E&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E &>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>(std::in_place, s_.template get<val_index>());
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<err_index> {}, std::forward<F>(f),
                                 s_.template get<err_index>());
  }

  template <class F>
  requires (std::is_constructible_v<T, T const &>)
  [[nodiscard]] constexpr auto transform_error(F &&f) const &
  {
    static_assert(std::invocable<F, E const &>,
                  "expected::transform_error: F must be invocable with E const&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E const &>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>(std::in_place, s_.template get<val_index>());
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<err_index> {}, std::forward<F>(f),
                                 s_.template get<err_index>());
  }

  template <class F>
  requires (std::is_constructible_v<T, T &&>)
  [[nodiscard]] constexpr auto transform_error(F &&f) &&
  {
    static_assert(std::invocable<F, E &&>,
                  "expected::transform_error: F must be invocable with E&&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E &&>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>(std::in_place, std::move(s_.template get<val_index>()));
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<err_index> {}, std::forward<F>(f),
                                 std::move(s_.template get<err_index>()));
  }

  template <class F>
  requires (std::is_constructible_v<T, T const &&>)
  [[nodiscard]] constexpr auto transform_error(F &&f) const &&
  {
    static_assert(std::invocable<F, E const &&>,
                  "expected::transform_error: F must be invocable with E const&&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E const &&>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>(std::in_place, std::move(s_.template get<val_index>()));
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<err_index> {}, std::forward<F>(f),
                                 std::move(s_.template get<err_index>()));
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <class... Args>
  requires (std::is_nothrow_constructible_v<T, Args...>)
  constexpr T &emplace(Args &&...args) noexcept
  {
    if (has_value()) {
      s_.template destroy<val_index>();
    } else {
      s_.template destroy<err_index>();
    }
    return s_.template emplace<val_index>(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  requires (std::is_nothrow_constructible_v<T, std::initializer_list<U> &, Args...>)
  constexpr T &emplace(std::initializer_list<U> il, Args &&...args) noexcept
  {
    if (has_value()) {
      s_.template destroy<val_index>();
    } else {
      s_.template destroy<err_index>();
    }
    return s_.template emplace<val_index>(il, std::forward<Args>(args)...);
  }

  // ---------------------------------------------------------------------------
  // Swap
  // ---------------------------------------------------------------------------

  constexpr void swap(expected &other)
      noexcept(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_swappable_v<T> &&
               std::is_nothrow_move_constructible_v<E> && std::is_nothrow_swappable_v<E>)
  requires (std::is_swappable_v<T> &&
            std::is_swappable_v<E> &&
            std::is_move_constructible_v<T> &&
            std::is_move_constructible_v<E> &&
            (std::is_nothrow_move_constructible_v<T> || std::is_nothrow_move_constructible_v<E>))
  {
    using std::swap;
    if (has_value() && other.has_value()) {
      swap(s_.template get<val_index>(), other.s_.template get<val_index>());
    } else if (!has_value() && !other.has_value()) {
      swap(s_.template get<err_index>(), other.s_.template get<err_index>());
    } else {
      expected tmp(std::move(other));
      other = std::move(*this);
      *this = std::move(tmp);
    }
  }

private:
  template <class OldT, std::size_t OldI>
  struct rollback_guard
  {
    ~rollback_guard()
    {
      if (dismissed_) [[likely]] return;
      s_.template emplace<OldI>(std::move(backup_));
    }

    rollback_guard(rollback_guard const &)             = delete;
    rollback_guard &operator= (rollback_guard const &) = delete;

    void dismiss() noexcept { dismissed_ = true; }

    storage_type &s_;
    OldT backup_;
    bool dismissed_ = false;
  };

  /**
   * @brief Strong-guarantee transition between alternatives `NewI` and `OldI`.
   *
   * A temporary holds the new value until the old alternative can be
   * destroyed safely, so a throwing construction leaves the object unchanged.
   */
  template <std::size_t NewI, std::size_t OldI, class... Args>
  static constexpr void reinit_expected_(storage_type &s, Args &&...args)
  {
    using new_t = std::conditional_t<NewI == val_index, T, E>;
    using old_t = std::conditional_t<OldI == val_index, T, E>;
    if constexpr (std::is_nothrow_constructible_v<new_t, Args...>) {
      s.template destroy<OldI>();
      s.template emplace<NewI>(std::forward<Args>(args)...);
    } else if constexpr (std::is_nothrow_move_constructible_v<new_t>) {
      new_t tmp(std::forward<Args>(args)...); // may throw: *this unchanged
      s.template destroy<OldI>();
      s.template emplace<NewI>(std::move(tmp)); // nothrow
    } else if constexpr (std::is_nothrow_move_constructible_v<old_t>) {
      rollback_guard<old_t, OldI> rg { s, std::move(s.template get<OldI>()) };
      s.template destroy<OldI>();
      s.template emplace<NewI>(std::forward<Args>(args)...);
      rg.dismiss();
    } else {
      s.template destroy<OldI>();
      s.template emplace<NewI>(std::forward<Args>(args)...);
    }
  }

  template <class U>
  static constexpr void static_assert_expected_transformable_()
  {
    static_assert(!std::is_array_v<U>, "expected::transform: f must not return an array");
    static_assert(!std::is_same_v<U, std::in_place_t>, "expected::transform: f must not return std::in_place_t");
    static_assert(!std::is_same_v<U, unexpect_t>, "expected::transform: f must not return unexpect_t");
    static_assert(!expected_detail::is_unexpected_v<U>, "expected::transform: f must not return unexpected");
    static_assert(std::is_void_v<U> || std::is_object_v<U>, "expected::transform: f must return an object type or void");
  }

  storage_type s_; ///< Storage; the active index selects the alternative.
};

/**
 * @brief Specialization for `T = cv void`: the success side carries no state,
 *        only success or failure.
 *
 * @details
 * `union_storage<E>` holds the error; index 0 engaged means an error is
 * present, and "valueless" means success.
 *
 * @tparam E Error type; must be a cv-unqualified, non-array object type that
 *         is not an `unexpected` specialization.
 */
template <class T, class E>
requires (std::is_void_v<T>)
class STDEX_EXPECTED_NODISCARD expected<T, E>
{
  static_assert(expected_detail::is_valid_error_type<E>,
                "expected<T,E> requires E to be a cv-unqualified, non-array object type that is not an unexpected specialization");

  static constexpr std::size_t err_index = 0;

  using storage_type = union_storage<E>;

  template <class, class>
  friend class expected;

  /**
   * @brief Builds the stored error directly from `std::invoke(f, args...)`.
   *
   * No extra move, so `transform_error` works with a non-movable error type.
   */
  template <std::size_t I, class F, class... Args>
  constexpr explicit expected(union_storage_detail::from_invoke_t<I>, F &&f, Args &&...args)
  {
    s_.template emplace_with_invoke<I>(std::forward<F>(f), std::forward<Args>(args)...);
  }

public:
  using value_type      = T;
  using error_type      = E;
  using unexpected_type = unexpected<E>;

  /** @brief `expected` with value type `U` and the same `E`. */
  template <class U>
  using rebind = expected<U, E>;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr expected() noexcept
      : s_()
  {
  }

  constexpr expected(expected const &) = default;
  constexpr expected(expected &&)      = default;

  template <class U, class G>
  requires (std::is_void_v<U>) &&
           (!std::is_same_v<U, T> || !std::is_same_v<G, E>) &&
           std::is_constructible_v<E, G const &>
  constexpr explicit(!std::is_convertible_v<G const &, E>) expected(expected<U, G> const &other)
      : s_()
  {
    if (!other.has_value()) {
      s_.template emplace<err_index>(other.error());
    }
  }

  template <class U, class G>
  requires (std::is_void_v<U>) &&
           (!std::is_same_v<U, T> || !std::is_same_v<G, E>) &&
           std::is_constructible_v<E, G>
  constexpr explicit(!std::is_convertible_v<G, E>) expected(expected<U, G> &&other)
      : s_()
  {
    if (!other.has_value()) {
      s_.template emplace<err_index>(std::move(other).error());
    }
  }

  constexpr explicit expected(std::in_place_t) noexcept
      : s_()
  {
  }

  template <class G>
  requires (std::is_constructible_v<E, G const &>)
  constexpr explicit(!std::is_convertible_v<G const &, E>) expected(unexpected<G> const &u)
      noexcept(std::is_nothrow_constructible_v<E, G const &>)
      : s_()
  {
    s_.template emplace<err_index>(u.error());
  }

  template <class G>
  requires (std::is_constructible_v<E, G>)
  constexpr explicit(!std::is_convertible_v<G, E>) expected(unexpected<G> &&u)
      noexcept(std::is_nothrow_constructible_v<E, G>)
      : s_()
  {
    s_.template emplace<err_index>(std::move(u).error());
  }

  template <class... Args>
  requires (std::is_constructible_v<E, Args...>)
  constexpr explicit expected(unexpect_t, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<E, Args...>)
      : s_()
  {
    s_.template emplace<err_index>(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  requires (std::is_constructible_v<E, std::initializer_list<U> &, Args...>)
  constexpr explicit expected(unexpect_t, std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<E, std::initializer_list<U> &, Args...>)
      : s_()
  {
    s_.template emplace<err_index>(il, std::forward<Args>(args)...);
  }

  constexpr ~expected() = default;

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr expected &operator= (expected const &)
  requires (std::is_trivially_copy_constructible_v<E> && std::is_trivially_copy_assignable_v<E> && std::is_trivially_destructible_v<E>)
  = default;

  constexpr expected &operator= (expected const &other)
      noexcept(std::is_nothrow_copy_constructible_v<E> && std::is_nothrow_copy_assignable_v<E>)
  requires (!(std::is_trivially_copy_constructible_v<E> &&
            std::is_trivially_copy_assignable_v<E> &&
            std::is_trivially_destructible_v<E>) &&
            std::is_copy_constructible_v<E> &&
            std::is_copy_assignable_v<E>)
  {
    if (!s_.valueless() && !other.s_.valueless()) {
      s_.template get<err_index>() = other.s_.template get<err_index>();
    } else if (!s_.valueless() && other.s_.valueless()) {
      s_.template destroy<err_index>();
    } else if (s_.valueless() && !other.s_.valueless()) {
      s_.template emplace<err_index>(other.s_.template get<err_index>());
    }
    return *this;
  }

  constexpr expected &operator= (expected const &)
  requires (!(std::is_copy_constructible_v<E> && std::is_copy_assignable_v<E>) )
  = delete;

  constexpr expected &operator= (expected &&)
  requires (std::is_trivially_move_constructible_v<E> && std::is_trivially_move_assignable_v<E> && std::is_trivially_destructible_v<E>)
  = default;

  constexpr expected &operator= (expected &&other)
      noexcept(std::is_nothrow_move_constructible_v<E> && std::is_nothrow_move_assignable_v<E>)
  requires (!(std::is_trivially_move_constructible_v<E> &&
            std::is_trivially_move_assignable_v<E> &&
            std::is_trivially_destructible_v<E>) &&
            std::is_move_constructible_v<E> && std::is_move_assignable_v<E>)
  {
    if (!s_.valueless() && !other.s_.valueless()) {
      s_.template get<err_index>() = std::move(other.s_.template get<err_index>());
    } else if (!s_.valueless() && other.s_.valueless()) {
      s_.template destroy<err_index>();
    } else if (s_.valueless() && !other.s_.valueless()) {
      s_.template emplace<err_index>(std::move(other.s_.template get<err_index>()));
    }
    return *this;
  }

  constexpr expected &operator= (expected &&)
  requires (!(std::is_move_constructible_v<E> && std::is_move_assignable_v<E>) )
  = delete;

  template <class G>
  requires (std::is_constructible_v<E, G const &> && std::is_assignable_v<E &, G const &>)
  constexpr expected &operator= (unexpected<G> const &u)
  {
    if (s_.valueless()) {
      s_.template emplace<err_index>(u.error());
    } else {
      s_.template get<err_index>() = u.error();
    }
    return *this;
  }

  template <class G>
  requires (std::is_constructible_v<E, G> && std::is_assignable_v<E &, G>)
  constexpr expected &operator= (unexpected<G> &&u)
  {
    if (s_.valueless()) {
      s_.template emplace<err_index>(std::move(u).error());
    } else {
      s_.template get<err_index>() = std::move(u).error();
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  constexpr bool has_value() const noexcept { return s_.valueless(); }
  constexpr bool has_error() const noexcept { return !has_value(); }

  constexpr explicit operator bool() const noexcept { return has_value(); }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  constexpr void value() const &
  {
    static_assert(std::is_copy_constructible_v<E>, "expected<void,E>::value() const&: E must be copy constructible");
    if (!has_value()) [[unlikely]] {
      expected_detail::throw_bad_expected_access(s_.template get<err_index>());
    }
  }

  constexpr void value() &&
  {
    static_assert(std::is_copy_constructible_v<E> && std::is_move_constructible_v<E>,
                  "expected<void,E>::value() &&: E must be copy- and move-constructible");
    if (!has_value()) [[unlikely]] {
      expected_detail::throw_bad_expected_access(std::move(s_.template get<err_index>()));
    }
  }

  constexpr void operator* () const noexcept { STDEX_EXPECTED_CHECK(has_value()); }

  constexpr E &error() & noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return s_.template get<err_index>();
  }

  constexpr E const &error() const & noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return s_.template get<err_index>();
  }

  constexpr E &&error() && noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return std::move(s_.template get<err_index>());
  }

  constexpr E const &&error() const && noexcept
  {
    STDEX_EXPECTED_CHECK(!has_value());
    return std::move(s_.template get<err_index>());
  }

  // ---------------------------------------------------------------------------
  // Fallback access
  // ---------------------------------------------------------------------------

  template <class G = E>
  [[nodiscard]] constexpr E error_or(G &&default_value) const &
  {
    static_assert(std::is_copy_constructible_v<E>, "expected<void>::error_or: E must be copy constructible");
    static_assert(std::is_convertible_v<G, E>, "expected<void>::error_or: G must be convertible to E (LWG-4281/4406)");
    if (has_value()) {
      return std::forward<G>(default_value);
    }
    return s_.template get<err_index>();
  }

  template <class G = E>
  [[nodiscard]] constexpr E error_or(G &&default_value) &&
  {
    static_assert(std::is_move_constructible_v<E>, "expected<void>::error_or: E must be move constructible");
    static_assert(std::is_convertible_v<G, E>, "expected<void>::error_or: G must be convertible to E (LWG-4281/4406)");
    if (has_value()) {
      return std::forward<G>(default_value);
    }
    return std::move(s_.template get<err_index>());
  }

  // ---------------------------------------------------------------------------
  // Monadic operations
  // ---------------------------------------------------------------------------

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) &
  {
    using result_t = std::invoke_result_t<F>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected<void>::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f));
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const &
  {
    using result_t = std::invoke_result_t<F>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected<void>::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f));
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) &&
  {
    using result_t = std::invoke_result_t<F>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected<void>::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f));
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const &&
  {
    using result_t = std::invoke_result_t<F>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::and_then: f must return an expected");
    static_assert(expected_detail::same_error_type<std::remove_cvref_t<result_t>, E>::value,
                  "expected<void>::and_then: f's expected must use error type E");
    if (has_value()) {
      return std::invoke(std::forward<F>(f));
    }
    return std::remove_cvref_t<result_t>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) &
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F>>;
    static_assert(std::is_void_v<result_t> || std::is_object_v<result_t>,
                  "expected<void>::transform: f must return an object type or void");
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f));
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f));
      }
    }
    return expected<result_t, E>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) const &
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F>>;
    static_assert(std::is_void_v<result_t> || std::is_object_v<result_t>,
                  "expected<void>::transform: f must return an object type or void");
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f));
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f));
      }
    }
    return expected<result_t, E>(stdex::unexpect, s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) &&
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F>>;
    static_assert(std::is_void_v<result_t> || std::is_object_v<result_t>,
                  "expected<void>::transform: f must return an object type or void");
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f));
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f));
      }
    }
    return expected<result_t, E>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) const &&
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F>>;
    static_assert(std::is_void_v<result_t> || std::is_object_v<result_t>,
                  "expected<void>::transform: f must return an object type or void");
    if (has_value()) {
      if constexpr (std::is_void_v<result_t>) {
        std::invoke(std::forward<F>(f));
        return expected<void, E> {};
      } else {
        return expected<result_t, E>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f));
      }
    }
    return expected<result_t, E>(stdex::unexpect, std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto or_else(F &&f) &
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E &>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>,
                  "expected<void>::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t {};
    }
    return std::invoke(std::forward<F>(f), s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto or_else(F &&f) const &
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E const &>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>,
                  "expected<void>::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t {};
    }
    return std::invoke(std::forward<F>(f), s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto or_else(F &&f) &&
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E &&>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>,
                  "expected<void>::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t {};
    }
    return std::invoke(std::forward<F>(f), std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto or_else(F &&f) const &&
  {
    using result_t = std::remove_cvref_t<std::invoke_result_t<F, E const &&>>;
    static_assert(expected_detail::is_expected_v<result_t>, "expected<void>::or_else: f must return an expected");
    static_assert(std::is_same_v<typename result_t::value_type, T>,
                  "expected<void>::or_else: f's expected must have value type T");
    if (has_value()) {
      return result_t {};
    }
    return std::invoke(std::forward<F>(f), std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto transform_error(F &&f) &
  {
    static_assert(std::invocable<F, E &>,
                  "expected::transform_error: F must be invocable with E&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E &>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>();
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f),
                                 s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto transform_error(F &&f) const &
  {
    static_assert(std::invocable<F, E const &>,
                  "expected::transform_error: F must be invocable with E const&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E const &>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>();
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f),
                                 s_.template get<err_index>());
  }

  template <class F>
  [[nodiscard]] constexpr auto transform_error(F &&f) &&
  {
    static_assert(std::invocable<F, E &&>,
                  "expected::transform_error: F must be invocable with E&&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E &&>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>();
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f),
                                 std::move(s_.template get<err_index>()));
  }

  template <class F>
  [[nodiscard]] constexpr auto transform_error(F &&f) const &&
  {
    static_assert(std::invocable<F, E const &&>,
                  "expected::transform_error: F must be invocable with E const&&");
    using result_t = std::remove_cv_t<std::invoke_result_t<F, E const &&>>;
    static_assert(expected_detail::is_valid_error_type<result_t>,
                  "expected::transform_error: result of f(error()) must be a valid error type");
    if (has_value()) {
      return expected<T, result_t>();
    }
    return expected<T, result_t>(union_storage_detail::from_invoke_t<0> {}, std::forward<F>(f),
                                 std::move(s_.template get<err_index>()));
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  constexpr void emplace() noexcept
  {
    if (!s_.valueless()) {
      s_.template destroy<err_index>();
    }
  }

  // ---------------------------------------------------------------------------
  // Swap
  // ---------------------------------------------------------------------------

  constexpr void swap(expected &other) noexcept(std::is_nothrow_move_constructible_v<E> && std::is_nothrow_swappable_v<E>)
  requires (std::is_swappable_v<E> && std::is_move_constructible_v<E>)
  {
    using std::swap;
    if (!has_value() && !other.has_value()) {
      swap(s_.template get<err_index>(), other.s_.template get<err_index>());
    } else if (has_value() != other.has_value()) {
      expected tmp(std::move(other));
      other = std::move(*this);
      *this = std::move(tmp);
    }
  }

private:
  storage_type s_;
};

// -----------------------------------------------------------------------------
// Non-member functions: swap
// -----------------------------------------------------------------------------

template <class T, class E>
requires (std::is_void_v<T>) &&
         (std::is_swappable_v<E> && std::is_move_constructible_v<E>)
constexpr void swap(expected<T, E> &lhs, expected<T, E> &rhs) noexcept(noexcept(lhs.swap(rhs)))
{
  lhs.swap(rhs);
}

template <class T, class E>
requires (std::is_swappable_v<T> && std::is_swappable_v<E> && std::is_move_constructible_v<T> &&
          std::is_move_constructible_v<E> && (std::is_nothrow_move_constructible_v<T> || std::is_nothrow_move_constructible_v<E>) )
constexpr void swap(expected<T, E> &lhs, expected<T, E> &rhs) noexcept(noexcept(lhs.swap(rhs)))
{
  lhs.swap(rhs);
}

// -----------------------------------------------------------------------------
// Non-member functions: operator==
// -----------------------------------------------------------------------------

template <class T, class E, class T2, class E2>
requires (std::is_void_v<T> && std::is_void_v<T2>) &&
         requires (E const &a, E2 const &b) { { a == b } -> std::convertible_to<bool>; }
constexpr bool operator== (expected<T, E> const &lhs, expected<T2, E2> const &rhs)
{
  if (lhs.has_value() != rhs.has_value()) {
    return false;
  }
  return lhs.has_value() ? true : (lhs.error() == rhs.error());
}

template <class T, class E, class G>
requires (std::is_void_v<T>) &&
         requires (E const &e, G const &g) { { e == g } -> std::convertible_to<bool>; }
constexpr bool operator== (expected<T, E> const &lhs, unexpected<G> const &u)
{
  return !lhs.has_value() && lhs.error() == u.error();
}

template <class T, class E, class G>
requires (std::is_void_v<T>) &&
         requires (E const &e, G const &g) { { e == g } -> std::convertible_to<bool>; }
constexpr bool operator== (unexpected<G> const &u, expected<T, E> const &rhs)
{
  return !rhs.has_value() && u.error() == rhs.error();
}

template <class T, class E, class T2, class E2>
requires (!std::is_void_v<T> && !std::is_void_v<T2>) &&
         requires (T const &t, T2 const &u) { { t == u } -> std::convertible_to<bool>; } &&
         requires (E const &e, E2 const &g) { { e == g } -> std::convertible_to<bool>; }
constexpr bool operator== (expected<T, E> const &lhs, expected<T2, E2> const &rhs)
{
  if (lhs.has_value() != rhs.has_value()) {
    return false;
  }
  return lhs.has_value() ? (*lhs == *rhs) : (lhs.error() == rhs.error());
}

template <class T, class E, class U>
requires (!expected_detail::is_expected_v<U> && !expected_detail::is_unexpected_v<U> &&
          requires (T const &t, U const &u) { { t == u } -> std::convertible_to<bool>; })
constexpr bool operator== (expected<T, E> const &lhs, U const &value)
{
  return lhs.has_value() && *lhs == value;
}

template <class T, class E, class U>
requires (!expected_detail::is_expected_v<U> && !expected_detail::is_unexpected_v<U> &&
          requires (T const &t, U const &u) { { t == u } -> std::convertible_to<bool>; })
constexpr bool operator== (U const &value, expected<T, E> const &rhs)
{
  return rhs.has_value() && value == *rhs;
}

template <class T, class E, class G>
requires (!std::is_void_v<T>) &&
         requires (E const &e, G const &g) { { e == g } -> std::convertible_to<bool>; }
constexpr bool operator== (expected<T, E> const &lhs, unexpected<G> const &u)
{
  return !lhs.has_value() && lhs.error() == u.error();
}

template <class T, class E, class G>
requires (!std::is_void_v<T>) &&
         requires (E const &e, G const &g) { { e == g } -> std::convertible_to<bool>; }
constexpr bool operator== (unexpected<G> const &u, expected<T, E> const &rhs)
{
  return !rhs.has_value() && u.error() == rhs.error();
}
} // namespace stdex

#undef STDEX_EXPECTED_CHECK
#undef STDEX_EXPECTED_NODISCARD
