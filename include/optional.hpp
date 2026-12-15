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
#include <compare>          // std::strong_ordering, std::compare_three_way_result_t, std::three_way_comparable_with
#include <concepts>         // std::convertible_to
#include <cstddef>          // std::size_t
#include <cstdint>          // std::uint64_t
#include <cstdlib>          // std::abort
#include <exception>        // std::exception
#include <functional>       // std::invoke
#include <initializer_list> // std::initializer_list
#include <memory>           // std::addressof
#include <ranges>           // std::ranges::enable_view, enable_borrowed_range
#include <type_traits>      // std::is_*, std::remove_const_t, std::remove_cv_t, std::remove_cvref_t, std::decay_t
#include <utility>          // std::in_place_t, std::forward, std::move, std::swap

#include "hash.hpp"
#include "union_storage.hpp" // union_storage

namespace stdex
{
template <class T>
class optional;

namespace optional_detail
{
template <class T>
struct is_optional : std::false_type
{
};

template <class T>
struct is_optional<optional<T>> : std::true_type
{
};

template <class T>
inline constexpr bool is_optional_v = is_optional<std::remove_cvref_t<T>>::value;

/// @brief Marker type that keeps `nullopt_t`'s constructor explicit.
struct nullopt_init
{
};
} // namespace optional_detail

/** @brief Disengaged tag for `optional`. */
struct nullopt_t
{
  constexpr explicit nullopt_t(optional_detail::nullopt_init) noexcept { }
};

/** @brief Disengaged value passed to the `nullopt_t` constructor. */
inline constexpr nullopt_t nullopt { optional_detail::nullopt_init {} };

/** @brief Exception thrown by `value()` when the optional is disengaged. */
class bad_optional_access : public std::exception
{
public:
  bad_optional_access() noexcept = default;

  char const *what() const noexcept override { return "bad optional access"; }
};

namespace optional_detail
{
/// @brief Throws `bad_optional_access`, or aborts when exceptions are off.
[[noreturn]] inline void throw_bad_optional_access()
{
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
  throw bad_optional_access {};
#else
  std::abort();
#endif
}
} // namespace optional_detail

/**
 * @brief Holds a value of `T` or nothing.
 *
 * @details
 * Storage, lifetime bookkeeping, and the P0848 conditional special member
 * functions are delegated to `optional_storage_t<T>`: `union_storage<T>` by
 * default, or `sentinel_storage<T>` when `T` opts into `optional_niche<T>`.
 * `optional<T>` therefore shares the triviality of `T`, and the sentinel
 * representation needs no discriminator.
 *
 * The type requires a non-array object type. Reference semantics live in the
 * `optional<T&>` partial specialization below; a pointer representation is
 * used there because a reference has no lifetime of its own.
 *
 * `stdex::hash`, `stdex::seeded_hash`, and `std::hash` specializations are
 * provided when `T` is hashable, and `std::ranges::enable_view` is `true`.
 *
 * @tparam T Stored value type; a non-array object type that is not
 *         `std::in_place_t` or `nullopt_t`.
 */
template <class T>
class optional
{
  static_assert(std::is_object_v<T> && !std::is_array_v<T>,
                "optional<T> requires a non-array object type; use optional<T&> for references");
  static_assert(std::is_destructible_v<T>, "optional<T> requires a destructible T");
  static_assert(!std::is_same_v<std::remove_cv_t<T>, std::in_place_t>, "T must not be std::in_place_t");
  static_assert(!std::is_same_v<std::remove_cv_t<T>, nullopt_t>, "T must not be nullopt_t");

  using storage_type = optional_storage_t<T>;

  template <class>
  friend class optional;

  /**
   * @brief Builds the stored value directly from `std::invoke(f, args...)`.
   * 
   * The invoke result initializes the value in place, so no move or copy of
   * the result type is required (`transform()` with a non-movable mapped
   * type; LWG-4509).
   */
  template <class F, class... Args>
  constexpr explicit optional(union_storage_detail::from_invoke_t<>, F &&f, Args &&...args)
  {
    s_.template emplace_with_invoke<0>(std::forward<F>(f), std::forward<Args>(args)...);
  }

public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  using value_type     = T;
  using iterator       = T *;
  using const_iterator = T const *;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr optional() noexcept = default;

  constexpr optional(nullopt_t) noexcept { }

  constexpr optional(optional const &) = default;
  constexpr optional(optional &&)      = default;

  template <class U = T>
  requires (!std::is_same_v<std::remove_cvref_t<U>, optional> &&
            !std::is_same_v<std::remove_cvref_t<U>, std::in_place_t> &&
            !std::is_same_v<std::remove_cvref_t<U>, nullopt_t> &&
            std::is_constructible_v<T, U>)
  constexpr explicit(!std::is_convertible_v<U, T>) optional(U &&value) noexcept(std::is_nothrow_constructible_v<T, U>)
  {
    s_.template emplace<0>(std::forward<U>(value));
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_constructible_v<T, U const &>)
  constexpr explicit(!std::is_convertible_v<U const &, T>) optional(optional<U> const &other)
  {
    if (other.has_value()) {
      s_.template emplace<0>(*other);
    }
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_constructible_v<T, U &&>)
  constexpr explicit(!std::is_convertible_v<U &&, T>) optional(optional<U> &&other)
  {
    if (other.has_value()) {
      s_.template emplace<0>(std::move(*other));
    }
  }

  template <class... Args>
  requires (std::is_constructible_v<T, Args...>)
  constexpr explicit optional(std::in_place_t, Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...>)
  {
    s_.template emplace<0>(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  requires (std::is_constructible_v<T, std::initializer_list<U> &, Args...>)
  constexpr explicit optional(std::in_place_t, std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<T, std::initializer_list<U> &, Args...>)
  {
    s_.template emplace<0>(il, std::forward<Args>(args)...);
  }

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr optional &operator= (nullopt_t) noexcept
  {
    reset();
    return *this;
  }

  constexpr optional &operator= (optional const &) = default;
  constexpr optional &operator= (optional &&)      = default;

  template <class U = T>
  requires (!std::is_same_v<std::remove_cvref_t<U>, optional> &&
            !std::is_same_v<std::remove_cvref_t<U>, nullopt_t> &&
            std::is_constructible_v<T, U> &&
            std::is_assignable_v<T &, U>)
  constexpr optional &operator= (U &&value) noexcept(std::is_nothrow_constructible_v<T, U> && std::is_nothrow_assignable_v<T &, U>)
  {
    if (has_value()) {
      s_.template get<0>() = std::forward<U>(value);
    } else {
      s_.template emplace<0>(std::forward<U>(value));
    }
    return *this;
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_constructible_v<T, U const &> && std::is_assignable_v<T &, U const &>)
  constexpr optional &operator= (optional<U> const &other)
  {
    if (other.has_value()) {
      if (has_value()) {
        s_.template get<0>() = *other;
      } else {
        s_.template emplace<0>(*other);
      }
    } else {
      reset();
    }
    return *this;
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_constructible_v<T, U &&> && std::is_assignable_v<T &, U &&>)
  constexpr optional &operator= (optional<U> &&other)
  {
    if (other.has_value()) {
      if (has_value()) {
        s_.template get<0>() = std::move(*other);
      } else {
        s_.template emplace<0>(std::move(*other));
      }
    } else {
      reset();
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr T const *operator->() const noexcept
  {
    assert(has_value());
    return std::addressof(s_.template get<0>());
  }

  [[nodiscard]] constexpr T *operator->() noexcept
  {
    assert(has_value());
    return std::addressof(s_.template get<0>());
  }

  [[nodiscard]] constexpr T const &operator* () const & noexcept
  {
    assert(has_value());
    return s_.template get<0>();
  }

  [[nodiscard]] constexpr T &operator* () & noexcept
  {
    assert(has_value());
    return s_.template get<0>();
  }

  [[nodiscard]] constexpr T &&operator* () && noexcept
  {
    assert(has_value());
    return std::move(s_.template get<0>());
  }

  [[nodiscard]] constexpr T const &&operator* () const && noexcept
  {
    assert(has_value());
    return std::move(s_.template get<0>());
  }

  constexpr explicit operator bool() const noexcept { return has_value(); }

  [[nodiscard]] constexpr bool has_value() const noexcept { return s_.has_value(); }

  [[nodiscard]] constexpr T const &value() const &
  {
    if (!has_value()) [[unlikely]] {
      optional_detail::throw_bad_optional_access();
    }
    return s_.template get<0>();
  }

  [[nodiscard]] constexpr T &value() &
  {
    if (!has_value()) [[unlikely]] {
      optional_detail::throw_bad_optional_access();
    }
    return s_.template get<0>();
  }

  [[nodiscard]] constexpr T &&value() &&
  {
    if (!has_value()) [[unlikely]] {
      optional_detail::throw_bad_optional_access();
    }
    return std::move(s_.template get<0>());
  }

  [[nodiscard]] constexpr T const &&value() const &&
  {
    if (!has_value()) [[unlikely]] {
      optional_detail::throw_bad_optional_access();
    }
    return std::move(s_.template get<0>());
  }

  // ---------------------------------------------------------------------------
  // Fallback access
  // ---------------------------------------------------------------------------

  // The fallback is evaluated only when disengaged; `value_or` and
  // `value_or_construct` return `remove_cv_t<T>`, as LWG-3424/4406 and
  // P3413R0 require.
  template <class U = std::remove_cv_t<T>>
  [[nodiscard]] constexpr std::remove_cv_t<T> value_or(U &&default_value) const &
  {
    using X = std::remove_cv_t<T>;
    static_assert(std::is_copy_constructible_v<T>, "optional<T>::value_or: T must be copy constructible");
    static_assert(std::is_convertible_v<T const &, X>,
                  "optional<T>::value_or: const T& must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    static_assert(std::is_convertible_v<U, X>,
                  "optional<T>::value_or: U must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    if (has_value()) {
      return s_.template get<0>();
    }
    return std::forward<U>(default_value);
  }

  template <class U = std::remove_cv_t<T>>
  [[nodiscard]] constexpr std::remove_cv_t<T> value_or(U &&default_value) &&
  {
    using X = std::remove_cv_t<T>;
    static_assert(std::is_move_constructible_v<T>, "optional<T>::value_or: T must be move constructible");
    static_assert(std::is_convertible_v<T, X>,
                  "optional<T>::value_or: T must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    static_assert(std::is_convertible_v<U, X>,
                  "optional<T>::value_or: U must be convertible to remove_cv_t<T> (LWG-3424/4406)");
    if (has_value()) {
      return std::move(s_.template get<0>());
    }
    return std::forward<U>(default_value);
  }

  // `value_or_construct` (P3413R0) builds the fallback in place from
  // constructor arguments instead of accepting an already-built temporary.
  template <class... Args>
  [[nodiscard]] constexpr T value_or_construct(Args &&...args) const &
  {
    static_assert(std::is_copy_constructible_v<T>, "optional<T>::value_or_construct: T must be copy constructible");
    static_assert(std::is_constructible_v<T, Args...>,
                  "optional<T>::value_or_construct: T must be constructible from Args (P3413R0)");
    if (has_value()) {
      return s_.template get<0>();
    }
    return T(std::forward<Args>(args)...);
  }

  template <class... Args>
  [[nodiscard]] constexpr T value_or_construct(Args &&...args) &&
  {
    static_assert(std::is_move_constructible_v<T>, "optional<T>::value_or_construct: T must be move constructible");
    static_assert(std::is_constructible_v<T, Args...>,
                  "optional<T>::value_or_construct: T must be constructible from Args (P3413R0)");
    if (has_value()) {
      return std::move(s_.template get<0>());
    }
    return T(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  [[nodiscard]] constexpr T value_or_construct(std::initializer_list<U> il, Args &&...args) const &
  {
    static_assert(std::is_copy_constructible_v<T>, "optional<T>::value_or_construct: T must be copy constructible");
    static_assert(std::is_constructible_v<T, std::initializer_list<U> &, Args...>,
                  "optional<T>::value_or_construct: T must be constructible from (initializer_list, Args) (P3413R0)");
    if (has_value()) {
      return s_.template get<0>();
    }
    return T(il, std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  [[nodiscard]] constexpr T value_or_construct(std::initializer_list<U> il, Args &&...args) &&
  {
    static_assert(std::is_move_constructible_v<T>, "optional<T>::value_or_construct: T must be move constructible");
    static_assert(std::is_constructible_v<T, std::initializer_list<U> &, Args...>,
                  "optional<T>::value_or_construct: T must be constructible from (initializer_list, Args) (P3413R0)");
    if (has_value()) {
      return std::move(s_.template get<0>());
    }
    return T(il, std::forward<Args>(args)...);
  }

  // `value_or_else` (P3413R0) invokes the fallback only when disengaged.
  template <class F>
  requires std::invocable<F>
  [[nodiscard]] constexpr T value_or_else(F &&f) const &
  {
    static_assert(std::is_copy_constructible_v<T>, "optional<T>::value_or_else: T must be copy constructible");
    static_assert(std::is_convertible_v<std::invoke_result_t<F>, T>,
                  "optional<T>::value_or_else: f() must be convertible to T (P3413R0)");
    if (has_value()) {
      return s_.template get<0>();
    }
    return std::invoke(std::forward<F>(f));
  }

  template <class F>
  requires std::invocable<F>
  [[nodiscard]] constexpr T value_or_else(F &&f) &&
  {
    static_assert(std::is_move_constructible_v<T>, "optional<T>::value_or_else: T must be move constructible");
    static_assert(std::is_convertible_v<std::invoke_result_t<F>, T>,
                  "optional<T>::value_or_else: f() must be convertible to T (P3413R0)");
    if (has_value()) {
      return std::move(s_.template get<0>());
    }
    return std::invoke(std::forward<F>(f));
  }

  // ---------------------------------------------------------------------------
  // Monadic operations
  // ---------------------------------------------------------------------------

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) &
  {
    using result_t = std::invoke_result_t<F, T &>;
    static_assert(optional_detail::is_optional_v<result_t>, "optional::and_then: f must return an optional");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), s_.template get<0>());
    }
    return std::remove_cvref_t<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const &
  {
    using result_t = std::invoke_result_t<F, T const &>;
    static_assert(optional_detail::is_optional_v<result_t>, "optional::and_then: f must return an optional");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), s_.template get<0>());
    }
    return std::remove_cvref_t<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) &&
  {
    using result_t = std::invoke_result_t<F, T &&>;
    static_assert(optional_detail::is_optional_v<result_t>, "optional::and_then: f must return an optional");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), std::move(s_.template get<0>()));
    }
    return std::remove_cvref_t<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const &&
  {
    using result_t = std::invoke_result_t<F, T const &&>;
    static_assert(optional_detail::is_optional_v<result_t>, "optional::and_then: f must return an optional");
    if (has_value()) {
      return std::invoke(std::forward<F>(f), std::move(s_.template get<0>()));
    }
    return std::remove_cvref_t<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) &
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T &>>;
    static_assert_transformed_<result_t>();
    if (has_value()) {
      return optional<result_t>(union_storage_detail::from_invoke_t<> {}, std::forward<F>(f), s_.template get<0>());
    }
    return optional<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) const &
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T const &>>;
    static_assert_transformed_<result_t>();
    if (has_value()) {
      return optional<result_t>(union_storage_detail::from_invoke_t<> {}, std::forward<F>(f), s_.template get<0>());
    }
    return optional<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) &&
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T &&>>;
    static_assert_transformed_<result_t>();
    if (has_value()) {
      return optional<result_t>(union_storage_detail::from_invoke_t<> {}, std::forward<F>(f), std::move(s_.template get<0>()));
    }
    return optional<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr auto transform(F &&f) const &&
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T const &&>>;
    static_assert_transformed_<result_t>();
    if (has_value()) {
      return optional<result_t>(union_storage_detail::from_invoke_t<> {}, std::forward<F>(f), std::move(s_.template get<0>()));
    }
    return optional<result_t>();
  }

  template <class F>
  requires (std::invocable<F> && std::is_copy_constructible_v<T>)
  [[nodiscard]] constexpr optional or_else(F &&f) const &
  {
    static_assert(std::is_same_v<std::remove_cvref_t<std::invoke_result_t<F>>, optional>,
                  "optional::or_else: f must return the same optional type");
    if (has_value()) {
      return *this;
    }
    return std::forward<F>(f)();
  }

  template <class F>
  requires (std::invocable<F> && std::is_move_constructible_v<T>)
  [[nodiscard]] constexpr optional or_else(F &&f) &&
  {
    static_assert(std::is_same_v<std::remove_cvref_t<std::invoke_result_t<F>>, optional>,
                  "optional::or_else: f must return the same optional type");
    if (has_value()) {
      return std::move(*this);
    }
    return std::forward<F>(f)();
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <class... Args>
  constexpr T &emplace(Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...>)
  {
    return s_.template emplace<0>(std::forward<Args>(args)...);
  }

  template <class U, class... Args>
  constexpr T &emplace(std::initializer_list<U> il, Args &&...args)
      noexcept(std::is_nothrow_constructible_v<T, std::initializer_list<U> &, Args...>)
  {
    return s_.template emplace<0>(il, std::forward<Args>(args)...);
  }

  constexpr void reset() noexcept
  {
    if (has_value()) {
      s_.template destroy<0>();
    }
  }

  constexpr void swap(optional &other) noexcept(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_swappable_v<T>)
  requires (std::is_move_constructible_v<T> && std::is_swappable_v<T>)
  {
    if (has_value() && other.has_value()) {
      using std::swap;
      swap(s_.template get<0>(), other.s_.template get<0>());
    } else if (has_value()) {
      other.s_.template emplace<0>(std::move(s_.template get<0>()));
      reset();
    } else if (other.has_value()) {
      s_.template emplace<0>(std::move(other.s_.template get<0>()));
      other.reset();
    }
  }

  // ---------------------------------------------------------------------------
  // Iterators
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr iterator begin() noexcept { return has_value() ? std::addressof(s_.template get<0>()) : nullptr; }
  [[nodiscard]] constexpr const_iterator begin() const noexcept { return has_value() ? std::addressof(s_.template get<0>()) : nullptr; }

  [[nodiscard]] constexpr iterator end() noexcept { return begin() + (has_value() ? 1 : 0); }
  [[nodiscard]] constexpr const_iterator end() const noexcept { return begin() + (has_value() ? 1 : 0); }

private:
  template <class U>
  static constexpr void static_assert_transformed_()
  {
    static_assert(!std::is_array_v<U>, "optional::transform: f must not return an array");
    static_assert(!std::is_same_v<U, std::in_place_t>, "optional::transform: f must not return std::in_place_t");
    static_assert(!std::is_same_v<U, nullopt_t>, "optional::transform: f must not return nullopt_t");
    static_assert(std::is_object_v<U>, "optional::transform: f must return an object type");
  }

  storage_type s_;
};

/**
 * @brief Holds a reference to `T` or nothing (P2988R12, C++26).
 *
 * @details
 * The representation is a single pointer; `nullptr` is the disengaged state,
 * so `sizeof(optional<T&>) == sizeof(T *)` and the type is trivially
 * copyable. Assignment and `emplace` rebind the pointer instead of assigning
 * through it, and the constness of the `optional` does not propagate to the
 * referent, so `operator*` is `const` but returns `T&`.
 *
 * `std::ranges::enable_borrowed_range` is `true` for this specialization.
 *
 * @tparam T Referent type; an object type.
 */
template <class T>
class optional<T &>
{
  static_assert(std::is_object_v<T>, "optional<T&> requires an object referent type");

  T *ptr_ = nullptr;

  template <class>
  friend class optional;

public:
  // ---------------------------------------------------------------------------
  // Types
  // ---------------------------------------------------------------------------

  using value_type     = T;
  using iterator       = T *;
  using const_iterator = T *;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr optional() noexcept = default;

  constexpr optional(nullopt_t) noexcept { }

  constexpr optional(optional const &) noexcept = default;
  constexpr optional(optional &&) noexcept      = default;

  template <class U>
  requires (!std::is_same_v<std::remove_cvref_t<U>, optional>
            && std::is_lvalue_reference_v<U &&>
            && std::is_convertible_v<std::remove_reference_t<U> *, T *>)
  constexpr explicit(!std::is_convertible_v<U &&, T &>) optional(U &&u) noexcept
  {
    ptr_ = std::addressof(u);
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_object_v<U> && std::is_convertible_v<U *, T *>)
  constexpr explicit(!std::is_convertible_v<U *, T *>) optional(optional<U> &rhs) noexcept
  {
    if (rhs.has_value()) {
      ptr_ = std::addressof(*rhs);
    }
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_object_v<U> && std::is_convertible_v<U *, T *>)
  constexpr explicit(!std::is_convertible_v<U *, T *>) optional(optional<U &> const &rhs) noexcept
  {
    if (rhs.has_value()) {
      ptr_ = std::addressof(*rhs);
    }
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_object_v<U> && std::is_convertible_v<U const *, T *>)
  constexpr explicit(!std::is_convertible_v<U const *, T *>) optional(optional<U> const &rhs) noexcept
  {
    if (rhs.has_value()) {
      ptr_ = std::addressof(*rhs);
    }
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_object_v<U> && std::is_convertible_v<U *, T *>)
  constexpr explicit(!std::is_convertible_v<U *, T *>) optional(optional<U> &&rhs) noexcept
  {
    if (rhs.has_value()) {
      ptr_ = std::addressof(*rhs);
    }
  }

  template <class U>
  requires (!std::is_same_v<U, T> && std::is_object_v<U> && std::is_convertible_v<U const *, T *>)
  constexpr explicit(!std::is_convertible_v<U const *, T *>) optional(optional<U> const &&rhs) noexcept
  {
    if (rhs.has_value()) {
      ptr_ = std::addressof(*rhs);
    }
  }

  template <class Arg>
  constexpr explicit optional(std::in_place_t, Arg &&arg) noexcept(noexcept(emplace(std::forward<Arg>(arg))))
  {
    emplace(std::forward<Arg>(arg));
  }

  constexpr ~optional() = default;

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  constexpr optional &operator= (nullopt_t) noexcept
  {
    reset();
    return *this;
  }

  constexpr optional &operator= (optional const &) noexcept = default;
  constexpr optional &operator= (optional &&) noexcept      = default;

  template <class U>
  requires (std::is_lvalue_reference_v<U &&> && std::is_convertible_v<std::remove_reference_t<U> *, T *>)
  constexpr optional &operator= (U &&u) noexcept
  {
    ptr_ = std::addressof(u);
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr T *operator->() const noexcept
  {
    assert(ptr_ != nullptr);
    return ptr_;
  }

  [[nodiscard]] constexpr T &operator* () const noexcept
  {
    assert(ptr_ != nullptr);
    return *ptr_;
  }

  constexpr explicit operator bool() const noexcept { return ptr_ != nullptr; }

  [[nodiscard]] constexpr bool has_value() const noexcept { return ptr_ != nullptr; }

  [[nodiscard]] constexpr T &value() const
  {
    if (ptr_ == nullptr) [[unlikely]] {
      optional_detail::throw_bad_optional_access();
    }
    return *ptr_;
  }

  // ---------------------------------------------------------------------------
  // Fallback access
  // ---------------------------------------------------------------------------

  template <class U = std::remove_cv_t<T>>
  requires (!std::is_array_v<T>)
  [[nodiscard]] constexpr std::decay_t<T> value_or(U &&default_value) const
  {
    using X = std::remove_cv_t<T>;
    static_assert(std::is_convertible_v<T &, X>,
                  "optional<T&>::value_or: T& must be convertible to remove_cv_t<T> (LWG-4406)");
    static_assert(std::is_convertible_v<U, X>,
                  "optional<T&>::value_or: U must be convertible to remove_cv_t<T> (LWG-4406)");
    if (ptr_ != nullptr) {
      return *ptr_;
    }
    return std::forward<U>(default_value);
  }

  template <class F>
  requires (std::invocable<F> && !std::is_array_v<T>)
  [[nodiscard]] constexpr std::decay_t<T> value_or_else(F &&f) const
  {
    using X = std::remove_cv_t<T>;
    static_assert(std::is_convertible_v<T &, X>,
                  "optional<T&>::value_or_else: T& must be convertible to remove_cv_t<T> (P3413R0)");
    static_assert(std::is_convertible_v<std::invoke_result_t<F>, X>,
                  "optional<T&>::value_or_else: f() must be convertible to remove_cv_t<T> (P3413R0)");
    if (ptr_ != nullptr) {
      return *ptr_;
    }
    return std::invoke(std::forward<F>(f));
  }

  // ---------------------------------------------------------------------------
  // Monadic operations
  // ---------------------------------------------------------------------------

  template <class F>
  [[nodiscard]] constexpr auto and_then(F &&f) const
  {
    using result_t = std::invoke_result_t<F, T &>;
    static_assert(optional_detail::is_optional_v<result_t>, "optional<T&>::and_then: f must return an optional");
    if (ptr_ != nullptr) {
      return std::invoke(std::forward<F>(f), *ptr_);
    }
    return std::remove_cvref_t<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr optional<std::remove_cv_t<std::invoke_result_t<F, T &>>> transform(F &&f) const
  {
    using result_t = std::remove_cv_t<std::invoke_result_t<F, T &>>;
    static_assert(!std::is_array_v<std::remove_cvref_t<result_t>>,
                  "optional<T&>::transform: f must not return an array");
    static_assert(!std::is_same_v<std::remove_cvref_t<result_t>, std::in_place_t>,
                  "optional<T&>::transform: f must not return std::in_place_t");
    static_assert(!std::is_same_v<std::remove_cvref_t<result_t>, nullopt_t>,
                  "optional<T&>::transform: f must not return nullopt_t");
    static_assert(std::is_lvalue_reference_v<result_t> || std::is_object_v<result_t>,
                  "optional<T&>::transform: f must return an object type or lvalue reference");
    if (ptr_ != nullptr) {
      if constexpr (std::is_lvalue_reference_v<result_t>) {
        // A reference result just rebinds the pointer; nothing is moved.
        return optional<result_t>(std::in_place, std::invoke(std::forward<F>(f), *ptr_));
      } else {
        // Object result: build it in place from invoke(...) so a non-movable
        // result type needs no extra move, as in the value specialization.
        return optional<result_t>(union_storage_detail::from_invoke_t<> {}, std::forward<F>(f), *ptr_);
      }
    }
    return optional<result_t>();
  }

  template <class F>
  [[nodiscard]] constexpr optional or_else(F &&f) const
  {
    static_assert(std::is_same_v<std::remove_cvref_t<std::invoke_result_t<F>>, optional>,
                  "optional<T&>::or_else: f must return the same optional type");
    if (ptr_ != nullptr) {
      return *this;
    }
    return std::forward<F>(f)();
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <class U>
  requires (std::is_lvalue_reference_v<U &&> && std::is_convertible_v<std::remove_reference_t<U> *, T *>)
  constexpr T &emplace(U &&u) noexcept
  {
    ptr_ = std::addressof(u);
    return *ptr_;
  }

  constexpr void reset() noexcept { ptr_ = nullptr; }

  constexpr void swap(optional &other) noexcept
  {
    using std::swap;
    swap(ptr_, other.ptr_);
  }

  // ---------------------------------------------------------------------------
  // Iterators
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr iterator begin() const noexcept { return ptr_; }
  [[nodiscard]] constexpr iterator end() const noexcept { return ptr_ != nullptr ? ptr_ + 1 : ptr_; }
};

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

template <class T>
optional(T) -> optional<T>;

// -----------------------------------------------------------------------------
// Non-member functions: make_optional
// -----------------------------------------------------------------------------

template <class T>
constexpr optional<std::decay_t<T>> make_optional(T &&value)
{
  return optional<std::decay_t<T>>(std::in_place, std::forward<T>(value));
}

template <class T, class... Args>
constexpr optional<T> make_optional(Args &&...args)
{
  return optional<T>(std::in_place, std::forward<Args>(args)...);
}

template <class T, class U, class... Args>
constexpr optional<T> make_optional(std::initializer_list<U> il, Args &&...args)
{
  return optional<T>(std::in_place, il, std::forward<Args>(args)...);
}

// -----------------------------------------------------------------------------
// Non-member functions: comparison
// -----------------------------------------------------------------------------

template <class T, class U>
requires requires (T const &t, U const &u) { { t == u } -> std::convertible_to<bool>; }
constexpr bool operator== (optional<T> const &lhs, optional<U> const &rhs)
{
  if (static_cast<bool>(lhs) != static_cast<bool>(rhs)) {
    return false;
  }
  if (!lhs) {
    return true;
  }
  return *lhs == *rhs;
}

template <class T, class U>
requires (!optional_detail::is_optional_v<U> &&
          !std::is_same_v<std::remove_cvref_t<U>, nullopt_t> &&
          requires (T const &t, U const &u) { { t == u } -> std::convertible_to<bool>; })
constexpr bool operator== (optional<T> const &lhs, U const &value)
{
  return static_cast<bool>(lhs) && *lhs == value;
}

template <class T, class U>
requires (!optional_detail::is_optional_v<T> &&
          !std::is_same_v<std::remove_cvref_t<T>, nullopt_t> &&
          requires (T const &t, U const &u) { { t == u } -> std::convertible_to<bool>; })
constexpr bool operator== (T const &value, optional<U> const &rhs)
{
  return static_cast<bool>(rhs) && value == *rhs;
}

template <class T>
constexpr bool operator== (optional<T> const &lhs, nullopt_t) noexcept
{
  return !static_cast<bool>(lhs);
}

template <class T>
constexpr bool operator== (nullopt_t, optional<T> const &rhs) noexcept
{
  return !static_cast<bool>(rhs);
}

template <class T, class U>
requires std::three_way_comparable_with<T, U>
constexpr auto operator<=> (optional<T> const &lhs, optional<U> const &rhs) -> std::compare_three_way_result_t<T, U>
{
  if (lhs && rhs) {
    return *lhs <=> *rhs;
  }
  return static_cast<bool>(lhs) <=> static_cast<bool>(rhs);
}

template <class T, class U>
requires (!optional_detail::is_optional_v<U> &&
          !std::is_same_v<std::remove_cvref_t<U>, nullopt_t> &&
          std::three_way_comparable_with<T, U>)
constexpr auto operator<=> (optional<T> const &lhs, U const &value) -> std::compare_three_way_result_t<T, U>
{
  if (lhs) {
    return *lhs <=> value;
  }
  return std::compare_three_way_result_t<T, U>(std::strong_ordering::less);
}

template <class T, class U>
requires (!optional_detail::is_optional_v<T> &&
          !std::is_same_v<std::remove_cvref_t<T>, nullopt_t> &&
          std::three_way_comparable_with<T, U>)
constexpr auto operator<=> (T const &value, optional<U> const &rhs) -> std::compare_three_way_result_t<T, U>
{
  if (rhs) {
    return value <=> *rhs;
  }
  return std::compare_three_way_result_t<T, U>(std::strong_ordering::greater);
}

template <class T>
constexpr std::strong_ordering operator<=> (optional<T> const &lhs, nullopt_t) noexcept
{
  return static_cast<bool>(lhs) <=> false;
}

template <class T>
constexpr std::strong_ordering operator<=> (nullopt_t, optional<T> const &rhs) noexcept
{
  return false <=> static_cast<bool>(rhs);
}

// -----------------------------------------------------------------------------
// Non-member functions: swap
// -----------------------------------------------------------------------------

template <class T>
constexpr void swap(optional<T> &lhs, optional<T> &rhs) noexcept(noexcept(lhs.swap(rhs)))
{
  lhs.swap(rhs);
}

// -----------------------------------------------------------------------------
// Non-member functions: hash
// -----------------------------------------------------------------------------

template <class T>
requires (!std::is_reference_v<T> && ::stdex::hash_invocable<std::remove_const_t<T>>)
struct hash<optional<T>>
{
  using argument_type = optional<T>;
  using result_type   = std::size_t;

  [[nodiscard]] constexpr std::size_t operator() (argument_type const &opt, std::uint64_t const seed = 0) const
      noexcept(noexcept(stdex::hash<std::remove_const_t<T>> {}(*opt, seed)))
  {
    bool const engaged        = opt.has_value();
    std::uint64_t const value = engaged ? static_cast<std::uint64_t>(stdex::hash<std::remove_const_t<T>> {}(*opt, seed)) : 0;
    return stdex::hash<uint128_t> {}(uint128_t { value, static_cast<std::uint64_t>(engaged) }, seed);
  }
};

template <class T>
requires (!std::is_reference_v<T> && ::stdex::hash_invocable<std::remove_const_t<T>>)
struct seeded_hash<optional<T>>
{
  using argument_type = optional<T>;
  using result_type   = std::size_t;

  std::uint64_t seed {};

  [[nodiscard]] constexpr std::size_t operator() (argument_type const &opt) const
      noexcept(noexcept(stdex::hash<optional<T>> {}(opt, seed)))
  {
    return stdex::hash<optional<T>> {}(opt, seed);
  }

  friend constexpr bool operator== (seeded_hash const &, seeded_hash const &) noexcept = default;
};
} // namespace stdex

// -----------------------------------------------------------------------------
// std::hash specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class T>
requires (!std::is_reference_v<T> && ::stdex::hash_invocable<std::remove_const_t<T>>)
struct hash<stdex::optional<T>>
{
  constexpr std::size_t operator() (stdex::optional<T> const &opt) const noexcept(noexcept(stdex::hash<stdex::optional<T>> {}(opt)))
  {
    return stdex::hash<stdex::optional<T>> {}(opt);
  }
};

// -----------------------------------------------------------------------------
// std::ranges opt-in
// -----------------------------------------------------------------------------

namespace ranges
{
template <class T>
inline constexpr bool enable_view<stdex::optional<T>> = true;

template <class T>
inline constexpr bool enable_borrowed_range<stdex::optional<T &>> = true;
} // namespace ranges
} // namespace std
