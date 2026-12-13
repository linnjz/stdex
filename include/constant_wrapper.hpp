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

#include <cstddef>     // std::size_t
#include <type_traits> // std::is_constructible_v, std::remove_cvref_t
#include <utility>     // std::index_sequence, std::make_index_sequence
#include <version>     // __cpp_multidimensional_subscript

namespace stdex
{
namespace constant_wrapper_detail
{
/// @brief Structural carrier for a non-type template argument.
///
/// A class-type NTTP cannot be initialized from an array prvalue, so array
/// arguments are copied element-wise by this specialization. Storing the
/// elements (instead of a pointer) is also what makes string literals usable
/// as `cw<"foo">` arguments.
template <class T>
struct cw_fixed_value
{
  using type = T;

  constexpr cw_fixed_value(type v) noexcept
      : data(v)
  {
  }

  T data;
};

template <class T, std::size_t Extent>
struct cw_fixed_value<T[Extent]>
{
  using type = T[Extent];

  constexpr cw_fixed_value(T (&arr)[Extent]) noexcept
      : cw_fixed_value(arr, std::make_index_sequence<Extent>())
  {
  }

  T data[Extent];

private:
  template <std::size_t... Idx>
  constexpr cw_fixed_value(T (&arr)[Extent], std::index_sequence<Idx...>) noexcept
      : data { arr[Idx]... }
  {
  }
};

template <class T, std::size_t Extent>
cw_fixed_value(T (&)[Extent]) -> cw_fixed_value<T[Extent]>;
} // namespace constant_wrapper_detail

/**
 * @brief Wraps a constant value as a type so that it stays usable in constant
 * expressions after being passed through ordinary function parameters.
 *
 * Implements P2781R9.
 *
 * The unnamed second template parameter intentionally repeats the wrapped
 * type: it becomes an associated type of the specialization and therefore
 * makes ADL consider the wrapped type's namespace when an operator or free
 * function relies on implicit conversion.
 */
template <constant_wrapper_detail::cw_fixed_value X, class = typename decltype(constant_wrapper_detail::cw_fixed_value(X))::type>
struct constant_wrapper;

namespace constant_wrapper_detail
{
/// @brief Types that expose a `value` usable as a `constant_wrapper` argument.
template <class T>
concept constexpr_param = requires { typename constant_wrapper<T::value>; };

/// @brief Materializes both operands before applying `->*`.
///
/// Evaluating `L::value->*R::value` directly inside a template argument
/// crashes MSVC 19.51's constant evaluator when `L::value` names a template
/// parameter subobject. Copies are equivalent for the pointer and
/// pointer-to-member operands this operator supports and keep the expression
/// SFINAE-friendly through the constraint.
template <class L, class R>
requires requires { L::value->*R::value; } &&
         (!std::is_member_function_pointer_v<std::remove_cvref_t<decltype(R::value)>>) &&
         (std::is_object_v<std::remove_cvref_t<decltype(L::value->*R::value)>>)
struct arrow_star_result
{
  static constexpr auto lhs   = L::value;
  static constexpr auto rhs   = R::value;
  static constexpr auto value = lhs->*rhs;
};

/// @brief Common operator layer; every operation is defined only when the same
/// operation is well-formed on the wrapped values and its result is a valid
/// non-type template argument.
struct cw_operators
{
  // ---------------------------------------------------------------------------
  // Unary operators
  // ---------------------------------------------------------------------------

  template <constexpr_param T>
  friend constexpr auto operator+ (T) noexcept -> constant_wrapper<(+T::value)>
  {
    return {};
  }

  template <constexpr_param T>
  friend constexpr auto operator- (T) noexcept -> constant_wrapper<(-T::value)>
  {
    return {};
  }

  template <constexpr_param T>
  friend constexpr auto operator~(T) noexcept -> constant_wrapper<(~T::value)>
  {
    return {};
  }

  template <constexpr_param T>
  friend constexpr auto operator!(T) noexcept -> constant_wrapper<(!T::value)>
  {
    return {};
  }

  template <constexpr_param T>
  friend constexpr auto operator& (T) noexcept -> constant_wrapper<(&T::value)>
  {
    return {};
  }

  template <constexpr_param T>
  friend constexpr auto operator* (T) noexcept -> constant_wrapper<(*T::value)>
  {
    return {};
  }

  // ---------------------------------------------------------------------------
  // Binary operators
  // ---------------------------------------------------------------------------

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator+ (L, R) noexcept -> constant_wrapper<(L::value + R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator- (L, R) noexcept -> constant_wrapper<(L::value - R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator* (L, R) noexcept -> constant_wrapper<(L::value * R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator/ (L, R) noexcept -> constant_wrapper<(L::value / R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator% (L, R) noexcept -> constant_wrapper<(L::value % R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator<< (L, R) noexcept -> constant_wrapper<(L::value << R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator>> (L, R) noexcept -> constant_wrapper<(L::value >> R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator& (L, R) noexcept -> constant_wrapper<(L::value & R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator| (L, R) noexcept -> constant_wrapper<(L::value | R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator^ (L, R) noexcept -> constant_wrapper<(L::value ^ R::value)>
  {
    return {};
  }

  /// @note Overloading && or || would defeat short-circuiting for every type
  ///       that is contextually convertible to bool, so those overloads exist
  ///       only for operands that are not bool-convertible.
  template <constexpr_param L, constexpr_param R>
  requires (!std::is_constructible_v<bool, decltype(L::value)> || !std::is_constructible_v<bool, decltype(R::value)>)
  friend constexpr auto operator&& (L, R) noexcept -> constant_wrapper<(L::value && R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  requires (!std::is_constructible_v<bool, decltype(L::value)> || !std::is_constructible_v<bool, decltype(R::value)>)
  friend constexpr auto operator|| (L, R) noexcept -> constant_wrapper<(L::value || R::value)>
  {
    return {};
  }

  // ---------------------------------------------------------------------------
  // Comparisons
  // ---------------------------------------------------------------------------

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator<=> (L, R) noexcept -> constant_wrapper<(L::value <=> R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator< (L, R) noexcept -> constant_wrapper<(L::value < R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator<= (L, R) noexcept -> constant_wrapper<(L::value <= R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator== (L, R) noexcept -> constant_wrapper<(L::value == R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator!= (L, R) noexcept -> constant_wrapper<(L::value != R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator> (L, R) noexcept -> constant_wrapper<(L::value > R::value)>
  {
    return {};
  }

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator>= (L, R) noexcept -> constant_wrapper<(L::value >= R::value)>
  {
    return {};
  }

  // ---------------------------------------------------------------------------
  // Deleted and pointer-to-member operators
  // ---------------------------------------------------------------------------

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator, (L, R) noexcept = delete;

  template <constexpr_param L, constexpr_param R>
  friend constexpr auto operator->*(L, R) noexcept -> constant_wrapper<arrow_star_result<L, R>::value>
  {
    return {};
  }

  // call and index are provided by cw_member_operators below because they
  // need to be member functions of the wrapper itself.
};

/// @brief Operators that must be members of the wrapper: call, subscript, and
///        pseudo-mutation.
template <class Derived>
struct cw_member_operators : cw_operators
{
  // ---------------------------------------------------------------------------
  // Call and subscript
  // ---------------------------------------------------------------------------

  template <constexpr_param... Args>
  constexpr auto operator() (Args...) const noexcept
  requires requires (Args...) { constant_wrapper<Derived::value(Args::value...)>(); }
  {
    return constant_wrapper<Derived::value(Args::value...)> {};
  }

#if defined(__cpp_multidimensional_subscript) && __cpp_multidimensional_subscript >= 202110L
  /// @note P2128 multidimensional subscript; P2781R9 uses the pack form.
  template <constexpr_param... Args, class D = Derived>
  constexpr auto operator[] (Args...) const noexcept -> constant_wrapper<(D::value[Args::value...])>
  {
    return {};
  }
#else
  /// @note C++20 only permits a single subscript parameter.
  template <constexpr_param Arg, class D = Derived>
  constexpr auto operator[] (Arg) const noexcept -> constant_wrapper<(D::value[Arg::value])>
  {
    return {};
  }
#endif

  // ---------------------------------------------------------------------------
  // Pseudo-mutators
  // ---------------------------------------------------------------------------

  /// @note The lambda evaluates the modification on a fresh copy so the result
  ///       is a constant expression; the wrapper itself never changes.
  template <class D = Derived>
  constexpr auto operator++ () const noexcept
  requires requires (typename D::value_type x) { ++x; }
  {
    return constant_wrapper<[] {
      auto c = D::value;
      return ++c;
    }()> {};
  }

  template <class D = Derived>
  constexpr auto operator++ (int) const noexcept
  requires requires (typename D::value_type x) { x++; }
  {
    return constant_wrapper<[] {
      auto c = D::value;
      return c++;
    }()> {};
  }

  template <class D = Derived>
  constexpr auto operator-- () const noexcept
  requires requires (typename D::value_type x) { --x; }
  {
    return constant_wrapper<[] {
      auto c = D::value;
      return --c;
    }()> {};
  }

  template <class D = Derived>
  constexpr auto operator-- (int) const noexcept
  requires requires (typename D::value_type x) { x--; }
  {
    return constant_wrapper<[] {
      auto c = D::value;
      return c--;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator+= (R) const noexcept
  requires requires (typename Derived::value_type x) { x += R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v += R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator-= (R) const noexcept
  requires requires (typename Derived::value_type x) { x -= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v -= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator*= (R) const noexcept
  requires requires (typename Derived::value_type x) { x *= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v *= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator/= (R) const noexcept
  requires requires (typename Derived::value_type x) { x /= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v /= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator%= (R) const noexcept
  requires requires (typename Derived::value_type x) { x %= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v %= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator&= (R) const noexcept
  requires requires (typename Derived::value_type x) { x &= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v &= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator|= (R) const noexcept
  requires requires (typename Derived::value_type x) { x |= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v |= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator^= (R) const noexcept
  requires requires (typename Derived::value_type x) { x ^= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v ^= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator<<= (R) const noexcept
  requires requires (typename Derived::value_type x) { x <<= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v <<= R::value;
    }()> {};
  }

  template <constexpr_param R>
  constexpr auto operator>>= (R) const noexcept
  requires requires (typename Derived::value_type x) { x >>= R::value; }
  {
    return constant_wrapper<[] {
      auto v = Derived::value;
      return v >>= R::value;
    }()> {};
  }
};
} // namespace constant_wrapper_detail

template <constant_wrapper_detail::cw_fixed_value X, class>
struct constant_wrapper : constant_wrapper_detail::cw_member_operators<constant_wrapper<X>>
{
  static constexpr auto const &value = X.data;

  using type       = constant_wrapper;
  using value_type = typename decltype(X)::type;

  template <constant_wrapper_detail::constexpr_param R>
  constexpr auto operator= (R) const noexcept
  requires requires (value_type x) { x = R::value; }
  {
    return constant_wrapper<[] {
      auto v   = value;
      return v = R::value;
    }()> {};
  }

  constexpr operator decltype(auto)() const noexcept { return value; }
};

/** @brief Variable template that builds a `constant_wrapper`: `cw<42>`. */
template <constant_wrapper_detail::cw_fixed_value X>
constexpr auto cw = constant_wrapper<X> {};
} // namespace stdex
