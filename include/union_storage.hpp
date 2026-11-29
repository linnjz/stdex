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

#include <cassert>     // assert
#include <concepts>    // std::convertible_to
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint8_t/16/32/64_t
#include <functional>  // std::invoke
#include <memory>      // std::construct_at, std::destroy_at, std::addressof
#include <tuple>       // std::tuple, std::tuple_element_t
#include <type_traits> // std::is_*, std::conditional_t, std::remove_cv_t
#include <utility>     // std::in_place_index_t, std::forward, std::move, std::swap

#include "variant_detail/variant_dispatch.hpp" // variant_detail::at_index, forward_like

namespace stdex
{
/// Compile-time facts about a set of alternatives, shared by every sum-type
/// facade to drive its P0848 conditional special members. The C++20-or-later
/// three-way comparison block lets the facades synthesize operator<=>.
template <class... Ts>
struct storage_traits
{
  static constexpr bool all_destructible                 = (std::is_destructible_v<Ts> && ...);
  static constexpr bool all_trivially_destructible       = (std::is_trivially_destructible_v<Ts> && ...);
  static constexpr bool all_nothrow_destructible         = (std::is_nothrow_destructible_v<Ts> && ...);
  static constexpr bool all_copy_constructible           = (std::is_copy_constructible_v<Ts> && ...);
  static constexpr bool all_trivially_copy_constructible = (std::is_trivially_copy_constructible_v<Ts> && ...);
  static constexpr bool all_nothrow_copy_constructible   = (std::is_nothrow_copy_constructible_v<Ts> && ...);
  static constexpr bool all_move_constructible           = (std::is_move_constructible_v<Ts> && ...);
  static constexpr bool all_trivially_move_constructible = (std::is_trivially_move_constructible_v<Ts> && ...);
  static constexpr bool all_nothrow_move_constructible   = (std::is_nothrow_move_constructible_v<Ts> && ...);
  /// Assignment triviality additionally requires (trivial) construction, since
  /// switching alternatives must be able to build the new value.
  static constexpr bool all_copy_assignable           = ((std::is_copy_constructible_v<Ts> && std::is_copy_assignable_v<Ts>) && ...);
  static constexpr bool all_trivially_copy_assignable = ((std::is_trivially_copy_constructible_v<Ts> && std::is_trivially_copy_assignable_v<Ts>) && ...);
  static constexpr bool all_nothrow_copy_assignable   = ((std::is_nothrow_copy_constructible_v<Ts> && std::is_nothrow_copy_assignable_v<Ts>) && ...);
  static constexpr bool all_move_assignable           = ((std::is_move_constructible_v<Ts> && std::is_move_assignable_v<Ts>) && ...);
  static constexpr bool all_trivially_move_assignable = ((std::is_trivially_move_constructible_v<Ts> && std::is_trivially_move_assignable_v<Ts>) && ...);
  static constexpr bool all_nothrow_move_assignable   = ((std::is_nothrow_move_constructible_v<Ts> && std::is_nothrow_move_assignable_v<Ts>) && ...);
};

namespace union_storage_detail
{
/// Smallest unsigned tag able to represent 0..N (N == the valueless sentinel).
template <std::size_t N>
using tag_type = std::conditional_t<
    (N < 256),
    std::uint8_t,
    std::conditional_t<(N < 65536), std::uint16_t, std::conditional_t<(N < 4294967296ULL), std::uint32_t, std::uint64_t>>>;

/// Tag selecting construction of the alternative by invoking a callable, so the
/// contained value is direct-initialized from the result of std::invoke (no
/// intervening temporary, hence no move/copy requirement on the value type).
/// This is what optional::transform needs: the standard mandates the stored
/// value be direct-non-list-initialized from invoke(...) and imposes no
/// movability requirement on the mapped type (LWG-4509). The optional index
/// parameter lets a facade (e.g. expected) select which alternative to build;
/// the storage engine itself always requests the no-index `from_invoke_t<>`.
template <std::size_t I = 0>
struct from_invoke_t
{
  explicit from_invoke_t() = default;
};

/// Recursive union holding one of Ts..., laid out exactly like std's
/// variant storage: a `char dummy_` first (so a valueless storage still has a
/// live trivial member), the head alternative stored as remove_cv_t<T> (so
/// std::construct_at can build into it), and a tail union for the rest.
///
/// Construction goes through the chained in_place_index constructors; a
/// constexpr evaluator rejects placement-new into a nested union member, so
/// switching alternatives must reconstruct the whole union object (see
/// union_storage::emplace). The non-trivial destructor is deliberately empty:
/// only union_storage knows which alternative is active, and it dispatches
/// destruction itself.
template <class... Ts>
union union_holder;

template <class T>
union union_holder<T>
{
  char dummy_;
  std::remove_cv_t<T> head_;

  static constexpr bool triv_dtor = std::is_trivially_destructible_v<T>;
  static constexpr bool triv_cc   = std::is_trivially_copy_constructible_v<T>;
  static constexpr bool triv_mc   = std::is_trivially_move_constructible_v<T>;
  static constexpr bool triv_ca   = triv_cc && std::is_trivially_copy_assignable_v<T>;
  static constexpr bool triv_ma   = triv_mc && std::is_trivially_move_assignable_v<T>;

  constexpr union_holder() noexcept
      : dummy_ {}
  {
  }

  template <class... Args>
  constexpr explicit union_holder(std::in_place_index_t<0>, Args &&...args)
      : head_(std::forward<Args>(args)...)
  {
  }

  template <class F, class... Args>
  constexpr explicit union_holder(std::in_place_index_t<0>, from_invoke_t<>, F &&f, Args &&...args)
      : head_(std::invoke(std::forward<F>(f), std::forward<Args>(args)...))
  {
  }

  constexpr union_holder(union_holder const &)
  requires (triv_cc)
  = default;

  constexpr union_holder(union_holder const &)
  requires (!triv_cc)
      : dummy_ {}
  {
  }

  constexpr union_holder(union_holder &&)
  requires (triv_mc)
  = default;

  constexpr union_holder(union_holder &&)
  requires (!triv_mc)
      : dummy_ {}
  {
  }

  constexpr union_holder &operator= (union_holder const &)
  requires (triv_ca)
  = default;

  constexpr union_holder &operator= (union_holder const &)
  requires (!triv_ca)
  {
    return *this;
  }

  constexpr union_holder &operator= (union_holder &&)
  requires (triv_ma)
  = default;

  constexpr union_holder &operator= (union_holder &&)
  requires (!triv_ma)
  {
    return *this;
  }

  constexpr ~union_holder()
  requires (triv_dtor)
  = default;

  constexpr ~union_holder() noexcept
  requires (!triv_dtor)
  {
  }
};

template <class T, class... Rest>
union union_holder<T, Rest...>
{
  char dummy_;
  std::remove_cv_t<T> head_;
  union_holder<Rest...> tail_;

  static constexpr bool triv_dtor = std::is_trivially_destructible_v<T> && (std::is_trivially_destructible_v<Rest> && ...);
  static constexpr bool triv_cc   = std::is_trivially_copy_constructible_v<T> && (std::is_trivially_copy_constructible_v<Rest> && ...);
  static constexpr bool triv_mc   = std::is_trivially_move_constructible_v<T> && (std::is_trivially_move_constructible_v<Rest> && ...);
  static constexpr bool triv_ca   = triv_cc && std::is_trivially_copy_assignable_v<T> && (std::is_trivially_copy_assignable_v<Rest> && ...);
  static constexpr bool triv_ma   = triv_mc && std::is_trivially_move_assignable_v<T> && (std::is_trivially_move_assignable_v<Rest> && ...);

  constexpr union_holder() noexcept
      : dummy_ {}
  {
  }

  template <class... Args>
  constexpr explicit union_holder(std::in_place_index_t<0>, Args &&...args)
      : head_(std::forward<Args>(args)...)
  {
  }

  template <std::size_t I, class... Args>
  constexpr explicit union_holder(std::in_place_index_t<I>, Args &&...args)
      : tail_(std::in_place_index<I - 1>, std::forward<Args>(args)...)
  {
  }

  template <class F, class... Args>
  constexpr explicit union_holder(std::in_place_index_t<0>, from_invoke_t<>, F &&f, Args &&...args)
      : head_(std::invoke(std::forward<F>(f), std::forward<Args>(args)...))
  {
  }

  template <std::size_t I, class F, class... Args>
  constexpr explicit union_holder(std::in_place_index_t<I>, from_invoke_t<>, F &&f, Args &&...args)
      : tail_(std::in_place_index<I - 1>, from_invoke_t<> {}, std::forward<F>(f), std::forward<Args>(args)...)
  {
  }

  constexpr union_holder(union_holder const &)
  requires (triv_cc)
  = default;

  constexpr union_holder(union_holder const &)
  requires (!triv_cc)
      : dummy_ {}
  {
  }

  constexpr union_holder(union_holder &&)
  requires (triv_mc)
  = default;

  constexpr union_holder(union_holder &&)
  requires (!triv_mc)
      : dummy_ {}
  {
  }

  constexpr union_holder &operator= (union_holder const &)
  requires (triv_ca)
  = default;

  constexpr union_holder &operator= (union_holder const &)
  requires (!triv_ca)
  {
    return *this;
  }

  constexpr union_holder &operator= (union_holder &&)
  requires (triv_ma)
  = default;

  constexpr union_holder &operator= (union_holder &&)
  requires (!triv_ma)
  {
    return *this;
  }

  constexpr ~union_holder()
  requires (triv_dtor)
  = default;

  constexpr ~union_holder() noexcept
  requires (!triv_dtor)
  {
  }
};

/// Address of the I-th alternative inside the nested union (0-based, absolute).
template <std::size_t I, class... Ts>
constexpr auto *head_ptr(union_holder<Ts...> &u) noexcept
{
  if constexpr (I == 0) {
    return std::addressof(u.head_);
  } else {
    return head_ptr<I - 1>(u.tail_);
  }
}

template <std::size_t I, class... Ts>
constexpr auto const *head_ptr(union_holder<Ts...> const &u) noexcept
{
  if constexpr (I == 0) {
    return std::addressof(u.head_);
  } else {
    return head_ptr<I - 1>(u.tail_);
  }
}
} // namespace union_storage_detail

/**
 * @brief Tagged inline storage for at most one object drawn from Ts.
 *
 * This is the common kernel of optional, variant and expected.
 * index() == size() denotes "no alternative alive" (optional's disengaged /
 * variant's valueless state); expected simply never lets that state arise.
 *
 * The default engine keeps the discriminator in a separate minimal-width tag.
 * Niche layouts (pointer-niche, empty-tag compression) are opt-in and live in
 * sibling engines selected through storage_for, so this one stays predictable.
 */
template <class... Ts>
class union_storage
{
  static_assert(sizeof...(Ts) >= 1, "union_storage requires at least one alternative");

  static constexpr std::size_t N = sizeof...(Ts);
  using data_t                   = union_storage_detail::union_holder<Ts...>;
  using tag_t                    = union_storage_detail::tag_type<N>;

public:
  using traits = storage_traits<Ts...>;

  static constexpr std::size_t npos = N;

  static constexpr std::size_t size() noexcept { return N; }

  constexpr std::size_t index() const noexcept { return static_cast<std::size_t>(which_); }

  constexpr bool has_value() const noexcept { return static_cast<std::size_t>(which_) != N; }

  constexpr bool valueless() const noexcept { return static_cast<std::size_t>(which_) == N; }

  /// ---- special members: P0848 conditional triviality ----
  constexpr union_storage() noexcept = default;

  constexpr ~union_storage()
  requires (traits::all_trivially_destructible)
  = default;

  constexpr ~union_storage()
  requires (!traits::all_trivially_destructible && traits::all_destructible)
  {
    if (has_value()) destroy_active();
  }

  constexpr ~union_storage()
  requires (!traits::all_destructible)
  = delete;

  constexpr union_storage(union_storage const &)
  requires (traits::all_trivially_copy_constructible)
  = default;

  constexpr union_storage(union_storage const &other) noexcept(traits::all_nothrow_copy_constructible)
  requires (!traits::all_trivially_copy_constructible && traits::all_copy_constructible)
      : data_ {}
  {
    copy_construct_from(other);
  }

  constexpr union_storage(union_storage const &)
  requires (!traits::all_copy_constructible)
  = delete;

  constexpr union_storage(union_storage &&)
  requires (traits::all_trivially_move_constructible)
  = default;

  constexpr union_storage(union_storage &&other) noexcept(traits::all_nothrow_move_constructible)
  requires (!traits::all_trivially_move_constructible && traits::all_move_constructible)
      : data_ {}
  {
    move_construct_from(static_cast<union_storage &&>(other));
  }

  constexpr union_storage(union_storage &&)
  requires (!traits::all_move_constructible)
  = delete;

  constexpr union_storage &operator= (union_storage const &)
  requires (traits::all_trivially_copy_assignable)
  = default;

  constexpr union_storage &operator= (union_storage const &other)
      noexcept(traits::all_nothrow_copy_constructible && traits::all_nothrow_copy_assignable)
  requires (!traits::all_trivially_copy_assignable && traits::all_copy_assignable)
  {
    copy_assign_from(other);
    return *this;
  }

  constexpr union_storage &operator= (union_storage const &)
  requires (!traits::all_copy_assignable)
  = delete;

  constexpr union_storage &operator= (union_storage &&)
  requires (traits::all_trivially_move_assignable)
  = default;

  constexpr union_storage &operator= (union_storage &&other)
      noexcept(traits::all_nothrow_move_constructible && traits::all_nothrow_move_assignable)
  requires (!traits::all_trivially_move_assignable && traits::all_move_assignable)
  {
    move_assign_from(static_cast<union_storage &&>(other));
    return *this;
  }

  constexpr union_storage &operator= (union_storage &&)
  requires (!traits::all_move_assignable)
  = delete;

  /// ---- element access ----
  /// Four ref-qualified overloads,
  /// so the engine keeps C++20 compatibility without a deducing-this parameter.
  template <std::size_t I>
  using alternative_type = std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>>;

  template <std::size_t I>
  requires (I < N)
  [[nodiscard]] constexpr alternative_type<I> &get() & noexcept
  {
    assert(static_cast<std::size_t>(which_) == I && "union_storage::get: alternative is not active");
    return *union_storage_detail::head_ptr<I>(data_);
  }

  template <std::size_t I>
  requires (I < N)
  [[nodiscard]] constexpr alternative_type<I> const &get() const & noexcept
  {
    assert(static_cast<std::size_t>(which_) == I && "union_storage::get: alternative is not active");
    return *union_storage_detail::head_ptr<I>(data_);
  }

  template <std::size_t I>
  requires (I < N)
  [[nodiscard]] constexpr alternative_type<I> &&get() && noexcept
  {
    assert(static_cast<std::size_t>(which_) == I && "union_storage::get: alternative is not active");
    return static_cast<alternative_type<I> &&>(*union_storage_detail::head_ptr<I>(data_));
  }

  template <std::size_t I>
  requires (I < N)
  [[nodiscard]] constexpr alternative_type<I> const &&get() const && noexcept
  {
    assert(static_cast<std::size_t>(which_) == I && "union_storage::get: alternative is not active");
    return static_cast<alternative_type<I> const &&>(*union_storage_detail::head_ptr<I>(data_));
  }

  template <std::size_t I, class... Args>
  requires (I < N)
  constexpr decltype(auto) emplace(Args &&...args)
      noexcept(std::is_nothrow_constructible_v<std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>>, Args...>)
  {
    if (has_value()) destroy_active();
    /// Reconstruct the union as a whole object (chained constructor); building a
    /// nested union member in place is not a constant expression.
    std::construct_at(std::addressof(data_), std::in_place_index<I>, std::forward<Args>(args)...);
    which_ = static_cast<tag_t>(I);
    return this->template get<I>();
  }

  /// Like emplace<I>, but the alternative is built from `std::invoke(f, args...)`
  /// inside the union member initializer, so a returned prvalue initializes the
  /// member directly (guaranteed copy elision) instead of being materialized and
  /// then moved/copied into place.
  template <std::size_t I, class F, class... Args>
  requires (I < N && std::invocable<F, Args...>)
  constexpr decltype(auto) emplace_with_invoke(F &&f, Args &&...args) noexcept(std::is_nothrow_invocable_v<F, Args...>)
  {
    if (has_value()) destroy_active();
    std::construct_at(std::addressof(data_), std::in_place_index<I>, union_storage_detail::from_invoke_t<> {},
                      std::forward<F>(f), std::forward<Args>(args)...);
    which_ = static_cast<tag_t>(I);
    return this->template get<I>();
  }

  template <std::size_t I>
  requires (I < N)
  constexpr void destroy() noexcept(std::is_nothrow_destructible_v<std::tuple_element_t<I, std::tuple<Ts...>>>)
  {
    assert(static_cast<std::size_t>(which_) == I && "union_storage::destroy: alternative is not active");
    using value_t = std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>>;
    if constexpr (!std::is_trivially_destructible_v<value_t>) {
      std::destroy_at(union_storage_detail::head_ptr<I>(data_));
    }
    which_ = static_cast<tag_t>(N);
  }

  constexpr void destroy_active() noexcept(traits::all_nothrow_destructible)
  {
    if (!has_value()) {
      return;
    }
    if constexpr (N == 1) {
      this->template destroy<0>();
    } else {
      variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
        this->template destroy<I>();
      });
    }
  }

  /// ---- whole-object copy / move / swap (reused by the facades) ----
  constexpr void copy_construct_from(union_storage const &other) noexcept(traits::all_nothrow_copy_constructible)
  {
    if (!other.has_value()) {
      return;
    }
    variant_detail::at_index<N>(other, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
      this->template emplace<I>(other.template get<I>());
    });
  }

  constexpr void move_construct_from(union_storage &&other) noexcept(traits::all_nothrow_move_constructible)
  {
    if (!other.has_value()) {
      return;
    }
    variant_detail::at_index<N>(other, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
      this->template emplace<I>(std::move(other.template get<I>()));
    });
  }

  constexpr void copy_assign_from(union_storage const &other)
      noexcept(traits::all_nothrow_copy_constructible && traits::all_nothrow_copy_assignable)
  {
    if (which_ == other.which_) {
      if (has_value()) {
        variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
          this->template get<I>() = other.template get<I>();
        });
      }
    } else {
      if (has_value()) {
        destroy_active();
      }
      copy_construct_from(other);
    }
  }

  constexpr void move_assign_from(union_storage &&other)
      noexcept(traits::all_nothrow_move_constructible && traits::all_nothrow_move_assignable)
  {
    if (which_ == other.which_) {
      if (has_value()) {
        variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
          this->template get<I>() = std::move(other.template get<I>());
        });
      }
    } else {
      if (has_value()) {
        destroy_active();
      }
      move_construct_from(static_cast<union_storage &&>(other));
    }
  }

  constexpr void swap(union_storage &other)
      noexcept(traits::all_nothrow_move_constructible && traits::all_nothrow_move_assignable)
  {
    if (which_ == other.which_) {
      if (has_value()) {
        variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
          using std::swap;
          swap(this->template get<I>(), other.template get<I>());
        });
      }
    } else {
      union_storage tmp(static_cast<union_storage &&>(*this));
      *this = static_cast<union_storage &&>(other);
      other = static_cast<union_storage &&>(tmp);
    }
  }

private:
  data_t data_ {};
  tag_t which_ { static_cast<tag_t>(N) };
};

/**
 * @brief Pointer-based niche storage for a single reference alternative.
 *
 * The value is a pointer whose null state encodes "disengaged".
 * This is the representation the standard mandates for optional<T&> (P2988: sizeof == sizeof(T*)),
 * and it must not be expressed as a union of objects because a reference is not an object with its own lifetime.
 */
template <class... Refs>
class pointer_niche_storage; // multi-reference packing is planned (P4)

template <class Ref>
class pointer_niche_storage<Ref>
{
  static_assert(std::is_reference_v<Ref>, "pointer_niche_storage stores a reference alternative");

  using element_t = std::remove_reference_t<Ref>;
  element_t *ptr_ = nullptr;

public:
  static constexpr std::size_t npos = 1;

  static constexpr std::size_t size() noexcept { return 1; }

  constexpr pointer_niche_storage() noexcept = default;

  constexpr std::size_t index() const noexcept { return ptr_ ? 0 : 1; }

  constexpr bool has_value() const noexcept { return ptr_ != nullptr; }

  constexpr bool valueless() const noexcept { return ptr_ == nullptr; }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr element_t &get() & noexcept
  {
    assert(ptr_ != nullptr && "pointer_niche_storage::get: disengaged");
    return *ptr_;
  }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr element_t const &get() const & noexcept
  {
    assert(ptr_ != nullptr && "pointer_niche_storage::get: disengaged");
    return *ptr_;
  }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr element_t &&get() && noexcept
  {
    assert(ptr_ != nullptr && "pointer_niche_storage::get: disengaged");
    return std::move(*ptr_);
  }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr element_t const &&get() const && noexcept
  {
    assert(ptr_ != nullptr && "pointer_niche_storage::get: disengaged");
    return std::move(*ptr_);
  }

  template <std::size_t I, class U>
  requires (I == 0)
  constexpr decltype(auto) emplace(U &&u) noexcept
  {
    static_assert(std::is_lvalue_reference_v<U &&>, "pointer niche: referent must be an lvalue");
    static_assert(std::is_convertible_v<std::remove_reference_t<U> *, element_t *>, "pointer niche: referent type mismatch");
    ptr_ = std::addressof(u);
    return this->template get<0>();
  }

  template <std::size_t I>
  requires (I == 0)
  constexpr void destroy() noexcept
  {
    ptr_ = nullptr;
  }

  constexpr void destroy_active() noexcept { ptr_ = nullptr; }
};

/// ---- Opt-in sentinel niche for optional<T> ----
/// The primary template is a "disabled" marker: it does not (and cannot) name a
/// sentinel. To opt in, fully specialize it for a trivially copyable T and
/// supply BOTH `enabled` and a `disengaged` value that T can hold:
///
///   enum class Handle : int { Invalid = -1, A = 0, B = 1 };
///   template <> struct stdex::optional_niche<Handle> {
///     static constexpr bool   enabled    = true;
///     static constexpr Handle disengaged = Handle::Invalid;
///   };
///
/// optional<T> then stores T directly (sizeof == sizeof(T), no discriminator);
/// the trade-off is that `disengaged` can never be held as an engaged value.
template <class T>
struct optional_niche
{
  static constexpr bool enabled = false;
};

/// The opt-in contract: enabled, a `disengaged` value convertible to T, and T
/// trivially copyable (so "always constructed" has no observable lifetime cost).
template <class T>
concept optional_niche_contract = optional_niche<T>::enabled &&
                                  requires { { optional_niche<T>::disengaged } -> std::convertible_to<T>; } &&
                                  std::is_trivially_copyable_v<T>;

namespace union_storage_detail
{
/// Sentinel-backed single-value storage: T is always alive; `sentinel` denotes
/// disengaged. Restricted to trivially copyable T so "always constructed" has no
/// observable lifetime cost.
template <class T>
class sentinel_storage
{
  static_assert(optional_niche_contract<T>,
                "sentinel_storage<T>: specialize stdex::optional_niche<T> with `enabled = true`and "
                "a `static constexpr T disengaged` (convertible to T); T must be trivially copyable");

  static constexpr T sentinel = optional_niche<T>::disengaged;
  T value_ { sentinel };

public:
  static constexpr std::size_t npos = 1;

  static constexpr std::size_t size() noexcept { return 1; }

  constexpr sentinel_storage() noexcept = default;

  constexpr bool has_value() const noexcept { return !(value_ == sentinel); }

  constexpr bool valueless() const noexcept { return value_ == sentinel; }

  constexpr std::size_t index() const noexcept { return static_cast<std::size_t>(has_value() ? 0 : 1); }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr T &get() & noexcept
  {
    assert(has_value());
    return value_;
  }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr T const &get() const & noexcept
  {
    assert(has_value());
    return value_;
  }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr T &&get() && noexcept
  {
    assert(has_value());
    return std::move(value_);
  }

  template <std::size_t I>
  requires (I == 0)
  [[nodiscard]] constexpr T const &&get() const && noexcept
  {
    assert(has_value());
    return std::move(value_);
  }

  template <std::size_t I, class... Args>
  requires (I == 0)
  constexpr T &emplace(Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...> && std::is_nothrow_assignable_v<T &, T>)
  {
    value_ = T(std::forward<Args>(args)...);
    return value_;
  }

  /// Sentinel-backed storage keeps T permanently alive, so it always assigns;
  /// a sentinel-niche T is trivially copyable, hence there is never an extra-
  /// move concern here (non-movable types never use this engine).
  template <std::size_t I, class F, class... Args>
  requires (I == 0 && std::invocable<F, Args...>)
  constexpr T &emplace_with_invoke(F &&f, Args &&...args)
      noexcept(std::is_nothrow_invocable_v<F, Args...> && std::is_nothrow_assignable_v<T &, std::invoke_result_t<F, Args...>>)
  {
    value_ = std::invoke(std::forward<F>(f), std::forward<Args>(args)...);
    return value_;
  }

  template <std::size_t I>
  requires (I == 0)
  constexpr void destroy() noexcept
  {
    value_ = sentinel;
  }

  constexpr void destroy_active() noexcept { value_ = sentinel; }

  constexpr void swap(sentinel_storage &other) noexcept(std::is_nothrow_swappable_v<T>)
  {
    using std::swap;
    swap(value_, other.value_);
  }
};
} // namespace union_storage_detail

/// Storage selection for optional<T>. A type that opted into the sentinel niche
/// (optional_niche<T>::enabled) but violates the contract produces a clear
/// diagnostic instead of a cryptic "no member 'disengaged'" inside sentinel_storage.
template <class T, bool = optional_niche<T>::enabled>
struct optional_storage_impl
{
  using type = union_storage<T>;
};

template <class T>
struct optional_storage_impl<T, true>
{
  static_assert(optional_niche_contract<T>,
                "stdex::optional_niche<T> is enabled but invalid: provide "
                "`static constexpr T disengaged` (convertible to T) and ensure T is trivially copyable");
  using type = std::conditional_t<optional_niche_contract<T>, union_storage_detail::sentinel_storage<T>, union_storage<T>>;
};

template <class T>
using optional_storage_t = typename optional_storage_impl<T>::type;

/// Storage-selection policies. Niche layouts are strictly opt-in so the default
/// engine's size and semantics never change behind a caller's back.
struct default_storage_policy
{
  static constexpr bool pointer_niche = false;
};

struct pointer_niche_policy
{
  static constexpr bool pointer_niche = true;
};

template <class Policy, class... Ts>
using storage_for = std::conditional_t<
    (Policy::pointer_niche && sizeof...(Ts) == 1 && (std::is_reference_v<Ts> && ...)),
    pointer_niche_storage<Ts...>,
    union_storage<Ts...>>;
} // namespace stdex
