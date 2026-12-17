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
#include <concepts>    // std::constructible_from, std::convertible_to, std::destructible
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint8_t/16/32/64_t
#include <functional>  // std::invoke
#include <memory>      // std::construct_at, std::destroy_at, std::addressof
#include <tuple>       // std::tuple, std::tuple_element_t
#include <type_traits> // std::is_*, std::conditional_t, std::remove_cv_t
#include <utility>     // std::in_place_index_t, std::forward, std::move

#include "variant_detail/variant_dispatch.hpp" // variant_detail::at_index

namespace stdex
{
/**
 * @brief Compile-time facts about a set of alternatives.
 *
 * @details
 * Shared by every sum-type facade to drive its P0848 conditional special
 * member functions.
 *
 * @tparam Ts Alternative types.
 */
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
  // Assignment traits additionally require (trivial) construction, since
  // switching alternatives must be able to build the new value.
  static constexpr bool all_copy_assignable           = ((std::is_copy_constructible_v<Ts> && std::is_copy_assignable_v<Ts>) && ...);
  static constexpr bool all_trivially_copy_assignable = ((std::is_trivially_copy_constructible_v<Ts> && std::is_trivially_copy_assignable_v<Ts>) && ...);
  static constexpr bool all_nothrow_copy_assignable   = ((std::is_nothrow_copy_constructible_v<Ts> && std::is_nothrow_copy_assignable_v<Ts>) && ...);
  static constexpr bool all_move_assignable           = ((std::is_move_constructible_v<Ts> && std::is_move_assignable_v<Ts>) && ...);
  static constexpr bool all_trivially_move_assignable = ((std::is_trivially_move_constructible_v<Ts> && std::is_trivially_move_assignable_v<Ts>) && ...);
  static constexpr bool all_nothrow_move_assignable   = ((std::is_nothrow_move_constructible_v<Ts> && std::is_nothrow_move_assignable_v<Ts>) && ...);
};

namespace union_storage_detail
{
/// @brief Smallest unsigned tag able to represent `0..N`.
///
/// `N` is the valueless sentinel, so the tag needs `N + 1` values.
template <std::size_t N>
using tag_type = std::conditional_t<
    (N < 256),
    std::uint8_t,
    std::conditional_t<(N < 65536), std::uint16_t, std::conditional_t<(N < 4294967296ULL), std::uint32_t, std::uint64_t>>>;

/// @brief Tag that selects construction from an invocation result.
///
/// The alternative is direct-initialized from `std::invoke(f, args...)`, with
/// no intervening temporary, so the value type does not need a move or copy
/// constructor. `optional::transform` requires this (LWG-4509). The index
/// parameter lets a facade such as `expected` choose the alternative; the
/// storage engine always requests `from_invoke_t<>`.
///
/// @tparam I Alternative index; defaults to `0`.
template <std::size_t I = 0>
struct from_invoke_t
{
  explicit from_invoke_t() = default;
};

/// @brief Recursive union that holds one of `Ts...`.
///
/// Laid out like `std::variant` storage: a `char dummy_` first fixes the
/// layout without ever being read; the head alternative is stored as
/// `std::remove_cv_t<T>` so `std::construct_at` can build into it; and a tail
/// union holds the remaining alternatives. Default construction deliberately
/// starts no variant member, so constructing an array of slots does not write
/// `dummy_` per cell. Tagged storage (`union_storage`) already distinguishes
/// the valueless state with its tag; untagged callers
/// (`untagged_union_storage`) track lifetimes externally and must not touch
/// `head_` before constructing it.
///
/// Construction goes through the chained `std::in_place_index_t`
/// constructors. A constant evaluator rejects placement-new into a nested
/// union member, so switching alternatives reconstructs the whole union object
/// (see `union_storage::emplace`). The non-trivial destructor is deliberately
/// empty: only `union_storage` knows which alternative is active and
/// dispatches destruction itself.
///
/// @tparam Ts Alternative types.
template <class... Ts>
union union_holder;

template <class T>
union union_holder<T>
{
  char dummy_;               ///< Layout prefix; never read.
  std::remove_cv_t<T> head_; ///< Storage of the alternative.

  static constexpr bool triv_dtor = std::is_trivially_destructible_v<T>;
  static constexpr bool triv_cc   = std::is_trivially_copy_constructible_v<T>;
  static constexpr bool triv_mc   = std::is_trivially_move_constructible_v<T>;
  static constexpr bool triv_ca   = triv_cc && std::is_trivially_copy_assignable_v<T>;
  static constexpr bool triv_ma   = triv_mc && std::is_trivially_move_assignable_v<T>;

  constexpr union_holder() noexcept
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
  char dummy_;                 ///< Layout prefix; never read.
  std::remove_cv_t<T> head_;   ///< Head alternative.
  union_holder<Rest...> tail_; ///< Remaining alternatives.

  static constexpr bool triv_dtor = std::is_trivially_destructible_v<T> && (std::is_trivially_destructible_v<Rest> && ...);
  static constexpr bool triv_cc   = std::is_trivially_copy_constructible_v<T> && (std::is_trivially_copy_constructible_v<Rest> && ...);
  static constexpr bool triv_mc   = std::is_trivially_move_constructible_v<T> && (std::is_trivially_move_constructible_v<Rest> && ...);
  static constexpr bool triv_ca   = triv_cc && std::is_trivially_copy_assignable_v<T> && (std::is_trivially_copy_assignable_v<Rest> && ...);
  static constexpr bool triv_ma   = triv_mc && std::is_trivially_move_assignable_v<T> && (std::is_trivially_move_assignable_v<Rest> && ...);

  constexpr union_holder() noexcept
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

/// @brief Returns the address of alternative `I` in `u`.
///
/// `I` is absolute and 0-based, counted from the outermost holder.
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
 * @brief Untagged storage for exactly one `T`, with caller-managed lifetime.
 *
 * @details
 * The tag-less counterpart of `union_storage`: one union slot, no
 * discriminator. The caller owns the disengaged state (its own flag, or the
 * knowledge that a value is always alive) and drives `construct`/`destroy` in
 * matching pairs; this type never starts or ends a value on its own. Because
 * there is no tag, `construct` does not destroy a live value and `get` cannot
 * assert that one is engaged.
 *
 * Copying and moving are enabled exactly when `T` is trivially
 * copy/move-constructible (and assignable): an engaged value can then be
 * relocated by copying its object representation. For a non-trivial `T` those
 * operations are deleted, since relocation would have to run constructors that
 * this buffer deliberately never runs.
 *
 * @tparam T Value type; a non-cv, non-array object type.
 */
template <class T>
class untagged_union_storage
{
  static_assert(std::is_object_v<T>, "untagged_union_storage requires an object type");
  static_assert(!std::is_reference_v<T>, "untagged_union_storage requires a non-reference type");
  static_assert(!std::is_array_v<T>, "untagged_union_storage does not support array types");
  static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>, "untagged_union_storage requires a cv-unqualified type");

  using data_t = union_storage_detail::union_holder<T>; ///< Raw union slot.

public:
  using value_type = T;                 ///< Stored value type.
  using traits     = storage_traits<T>; ///< Trait bundle of the value type.

  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  constexpr untagged_union_storage() noexcept = default;

  constexpr ~untagged_union_storage() = default;

  constexpr untagged_union_storage(untagged_union_storage const &)
  requires (traits::all_trivially_copy_constructible)
  = default;

  constexpr untagged_union_storage(untagged_union_storage const &)
  requires (!traits::all_trivially_copy_constructible)
  = delete;

  constexpr untagged_union_storage(untagged_union_storage &&)
  requires (traits::all_trivially_move_constructible)
  = default;

  constexpr untagged_union_storage(untagged_union_storage &&)
  requires (!traits::all_trivially_move_constructible)
  = delete;

  constexpr untagged_union_storage &operator= (untagged_union_storage const &)
  requires (traits::all_trivially_copy_assignable)
  = default;

  constexpr untagged_union_storage &operator= (untagged_union_storage const &)
  requires (!traits::all_trivially_copy_assignable)
  = delete;

  constexpr untagged_union_storage &operator= (untagged_union_storage &&)
  requires (traits::all_trivially_move_assignable)
  = default;

  constexpr untagged_union_storage &operator= (untagged_union_storage &&)
  requires (!traits::all_trivially_move_assignable)
  = delete;

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr T &get() & noexcept { return data_.head_; }
  [[nodiscard]] constexpr T const &get() const & noexcept { return data_.head_; }
  [[nodiscard]] constexpr T &&get() && noexcept { return static_cast<T &&>(data_.head_); }
  [[nodiscard]] constexpr T const &&get() const && noexcept { return static_cast<T const &&>(data_.head_); }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  /**
   * @brief Starts the lifetime of the value.
   *
   * @details
   * Reconstructs the union slot as a whole: placement-new into a nested union
   * member is rejected in constant evaluation (same reason as
   * `union_storage::emplace`).
   *
   * @pre No value is alive; call `destroy()` first when replacing one.
   * @return A reference to the new value.
   */
  template <class... Args>
  requires std::constructible_from<T, Args...>
  constexpr T &construct(Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...>)
  {
    std::construct_at(std::addressof(data_), std::in_place_index<0>, std::forward<Args>(args)...);
    return data_.head_;
  }

  /**
   * @brief Starts the lifetime of the value through an allocator.
   *
   * @details
   * The allocator-aware counterpart of @ref construct: `allocator_traits::construct`
   * is used (constexpr since C++20) so a custom allocator's `construct` (and
   * `uses_allocator` propagation performed by e.g. `scoped_allocator_adaptor`)
   * is honoured, in constant evaluation too.
   *
   * @pre No value is alive; call `destroy()` first when replacing one.
   * @return A reference to the new value.
   */
  template <class Alloc, class... Args>
  requires requires (Alloc &a, T *p, Args &&...args) {
    std::allocator_traits<Alloc>::construct(a, p, std::forward<Args>(args)...);
  }
  constexpr T &construct_with_allocator(Alloc &alloc, Args &&...args)
      noexcept(noexcept(std::allocator_traits<Alloc>::construct(
          alloc, static_cast<T *>(nullptr), std::forward<Args>(args)...)))
  {
    std::allocator_traits<Alloc>::construct(alloc, std::addressof(data_.head_), std::forward<Args>(args)...);
    return data_.head_;
  }

  /**
   * @brief Ends the lifetime of the value.
   *
   * @details
   * A no-op for a trivially destructible `T`, so it stays usable in constant
   * evaluation for those types.
   *
   * @pre A value is alive.
   */
  constexpr void destroy() noexcept(std::is_nothrow_destructible_v<T>)
  requires std::destructible<T>
  {
    if constexpr (!std::is_trivially_destructible_v<T>) {
      std::destroy_at(std::addressof(data_.head_));
    }
  }

  /**
   * @brief Ends the lifetime of the value through an allocator.
   *
   * @details
   * Mirrors @ref destroy but lets an allocator's custom `destroy` see the
   * element. `allocator_traits::destroy` is constexpr since C++20, so this
   * works in constant evaluation too.
   *
   * @pre A value is alive.
   */
  template <class Alloc>
  constexpr void destroy_with_allocator(Alloc &alloc)
      noexcept(std::is_nothrow_destructible_v<T> &&
               noexcept(std::allocator_traits<Alloc>::destroy(alloc, static_cast<T *>(nullptr))))
  requires std::is_destructible_v<T>
  {
    std::allocator_traits<Alloc>::destroy(alloc, std::addressof(data_.head_));
  }

private:
  data_t data_ {}; ///< Union slot; no member is alive until `construct`.
};

/**
 * @brief Tagged inline storage for at most one object from `Ts...`.
 *
 * @details
 * This is the common kernel of `optional`, `variant`, and `expected`.
 * `index() == size()` denotes that no alternative is alive: `optional`'s
 * disengaged state or `variant`'s valueless state. `expected` never allows that
 * state to arise.
 *
 * The default engine keeps the discriminator in a separate minimal-width tag.
 * Niche layouts (pointer niche, sentinel niche) are strictly opt-in and live in
 * sibling engines, so this engine stays predictable.
 *
 * @tparam Ts Alternative types; at least one is required.
 */
template <class... Ts>
class union_storage
{
  static_assert(sizeof...(Ts) >= 1, "union_storage requires at least one alternative");

  static constexpr std::size_t N = sizeof...(Ts); ///< Number of alternatives.
  using data_t                   = union_storage_detail::union_holder<Ts...>;
  using tag_t                    = union_storage_detail::tag_type<N>;

public:
  using traits = storage_traits<Ts...>; ///< Trait bundle of the alternatives.

  static constexpr std::size_t npos = N; ///< Index of the valueless state.

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  static constexpr std::size_t size() noexcept { return N; }
  constexpr std::size_t index() const noexcept { return static_cast<std::size_t>(which_); }
  constexpr bool has_value() const noexcept { return static_cast<std::size_t>(which_) != N; }
  constexpr bool valueless() const noexcept { return static_cast<std::size_t>(which_) == N; }

  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  // P0848 conditional triviality: each special member has a trivial, a
  // non-trivial, and a deleted overload, and constraints enable exactly one.

  /** @brief Creates storage with no alternative alive. */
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

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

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

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <std::size_t I, class... Args>
  requires (I < N)
  constexpr decltype(auto) emplace(Args &&...args)
      noexcept(std::is_nothrow_constructible_v<std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>>, Args...>)
  {
    if (has_value()) destroy_active();
    // Reconstruct the union as a whole object (chained constructor); building
    // a nested union member in place is not a constant expression.
    std::construct_at(std::addressof(data_), std::in_place_index<I>, std::forward<Args>(args)...);
    which_ = static_cast<tag_t>(I);
    return this->template get<I>();
  }

  /**
   * @brief Emplaces alternative `I` from `std::invoke(f, args...)`.
   *
   * @details
   * The invoke result initializes the union member directly (guaranteed copy
   * elision), so it is not materialized and then moved or copied into place.
   *
   * @return A reference to the new alternative.
   */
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

  /**
   * @brief Emplaces alternative `I` through an allocator.
   *
   * @details
   * Allocator-aware counterpart of @ref emplace: `allocator_traits::construct`
   * is used so a custom allocator's `construct` is honoured. At run time the
   * alternative pointer is passed, so `scoped_allocator_adaptor`'s
   * `uses_allocator` propagation also sees the alternative. Constant evaluation
   * must instead reconstruct the whole union holder through
   * `allocator_traits::construct` (a nested union member cannot be
   * placement-newed there); in that mode an allocator hook sees the holder, not
   * the alternative.
   *
   * @tparam I   Alternative index.
   * @tparam Alloc Allocator type.
   * @tparam Args  Constructor argument types.
   * @param alloc  Allocator reference used for construction.
   * @param args  Arguments forwarded to the alternative's constructor.
   * @return A reference to the new alternative.
   */
  template <std::size_t I, class Alloc, class... Args>
  requires (I < N) &&
           requires (Alloc &a, std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>> *p, Args &&...args) {
             std::allocator_traits<Alloc>::construct(a, p, std::forward<Args>(args)...);
           }
  constexpr decltype(auto) emplace_with_allocator(Alloc &alloc, Args &&...args)
      noexcept(traits::all_nothrow_destructible &&
               noexcept(std::allocator_traits<Alloc>::construct(
                   alloc,
                   static_cast<std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>> *>(nullptr),
                   std::forward<Args>(args)...)))
  {
    if (has_value()) destroy_active_with_allocator(alloc);
    if (std::is_constant_evaluated()) {
      std::allocator_traits<Alloc>::construct(alloc, std::addressof(data_), std::in_place_index<I>,
                                               std::forward<Args>(args)...);
    } else {
      std::allocator_traits<Alloc>::construct(alloc, union_storage_detail::head_ptr<I>(data_), std::forward<Args>(args)...);
    }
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

  /**
   * @brief Destroys alternative `I` through an allocator.
   *
   * @details
   * Mirrors @ref destroy but lets an allocator's custom `destroy` see the
   * element. `allocator_traits::destroy` is constexpr since C++20, so this
   * works in constant evaluation too.
   *
   * @pre Alternative `I` is active.
   */
  template <std::size_t I, class Alloc>
  requires (I < N) &&
           std::is_destructible_v<std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>>>
  constexpr void destroy_with_allocator(Alloc &alloc)
      noexcept(std::is_nothrow_destructible_v<std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>>> &&
               noexcept(std::allocator_traits<Alloc>::destroy(
                   alloc,
                   static_cast<std::remove_cv_t<std::tuple_element_t<I, std::tuple<Ts...>>> *>(nullptr))))
  {
    assert(static_cast<std::size_t>(which_) == I && "union_storage::destroy: alternative is not active");
    std::allocator_traits<Alloc>::destroy(alloc, union_storage_detail::head_ptr<I>(data_));
    which_ = static_cast<tag_t>(N);
  }

  constexpr void destroy_active() noexcept(traits::all_nothrow_destructible)
  {
    if (!has_value()) return;
    if constexpr (N == 1) {
      this->template destroy<0>();
    } else {
      variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
        this->template destroy<I>();
      });
    }
  }

  /**
   * @brief Destroys the active alternative through an allocator.
   *
   * @details
   * Allocator-aware counterpart of @ref destroy_active.
   *
   * @param alloc Allocator reference used for destruction.
   */
  template <class Alloc>
  constexpr void destroy_active_with_allocator(Alloc &alloc) noexcept(traits::all_nothrow_destructible)
  {
    if (!has_value()) {
      return;
    }
    if constexpr (N == 1) {
      this->template destroy_with_allocator<0>(alloc);
    } else {
      variant_detail::at_index<N>(*this, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) {
        this->template destroy_with_allocator<I>(alloc);
      });
    }
  }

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
  data_t data_ {}; ///< Union storage for the alternatives.
  tag_t which_ { static_cast<tag_t>(N) }; ///< Index of the active alternative, or `N` when none is alive.
};

/**
 * @brief Pointer-based niche storage for reference alternatives.
 *
 * @details
 * Only the single-reference specialization is defined. The value is a pointer
 * whose null state encodes "disengaged"; this is the representation the
 * standard requires for `optional<T&>` (P2988: `sizeof == sizeof(T*)`). It is
 * not a union of objects because a reference has no lifetime of its own.
 *
 * Multi-reference packing is planned (P4).
 *
 * @tparam Refs Reference alternatives.
 */
template <class... Refs>
class pointer_niche_storage;

/**
 * @brief Pointer-niche storage for a single reference alternative.
 *
 * @details
 * `ptr_` is null exactly when the storage is disengaged.
 *
 * @tparam Ref Reference alternative.
 */
template <class Ref>
class pointer_niche_storage<Ref>
{
  static_assert(std::is_reference_v<Ref>, "pointer_niche_storage stores a reference alternative");

  using element_t = std::remove_reference_t<Ref>; ///< Referent type.
  element_t *ptr_ = nullptr;                      ///< Null when disengaged.

public:
  static constexpr std::size_t npos = 1; ///< Index of the disengaged state.

  static constexpr std::size_t size() noexcept { return 1; }
  constexpr pointer_niche_storage() noexcept = default;
  constexpr std::size_t index() const noexcept { return ptr_ ? 0 : 1; }
  constexpr bool has_value() const noexcept { return ptr_ != nullptr; }
  constexpr bool valueless() const noexcept { return ptr_ == nullptr; }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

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

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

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

/**
 * @brief Opt-in sentinel niche for `optional<T>`.
 *
 * @details
 * The primary template is a disabled marker: it does not (and cannot) name a
 * sentinel. To opt in, fully specialize it for a trivially copyable `T` and
 * provide both `enabled` and a `disengaged` value that `T` can hold:
 *
 * @code
 * enum class Handle : int { Invalid = -1, A = 0, B = 1 };
 * template <> struct stdex::optional_niche<Handle> {
 *   static constexpr bool   enabled    = true;
 *   static constexpr Handle disengaged = Handle::Invalid;
 * };
 * @endcode
 *
 * `optional<T>` then stores `T` directly (`sizeof == sizeof(T)`, no
 * discriminator); the trade-off is that `disengaged` can never be held as an
 * engaged value.
 *
 * @tparam T Value type.
 */
template <class T>
struct optional_niche
{
  static constexpr bool enabled = false; ///< Whether the niche is enabled.
};

/**
 * @brief Contract for an enabled `optional_niche<T>` specialization.
 *
 * @details
 * Requires `enabled`, a `disengaged` value convertible to `T`, and a
 * trivially copyable `T`, so "always constructed" has no observable lifetime
 * cost.
 *
 * @tparam T Value type.
 */
template <class T>
concept optional_niche_contract = optional_niche<T>::enabled &&
                                  requires { { optional_niche<T>::disengaged } -> std::convertible_to<T>; } &&
                                  std::is_trivially_copyable_v<T>;

namespace union_storage_detail
{
/// @brief Sentinel-backed storage for a single value.
///
/// `T` is always alive and `sentinel` denotes disengaged. Restricted to
/// trivially copyable `T`, so "always constructed" has no observable lifetime
/// cost.
///
/// @tparam T Value type.
template <class T>
class sentinel_storage
{
  static_assert(optional_niche_contract<T>,
                "sentinel_storage<T>: specialize stdex::optional_niche<T> with `enabled = true`and "
                "a `static constexpr T disengaged` (convertible to T); T must be trivially copyable");

  static constexpr T sentinel = optional_niche<T>::disengaged; ///< Value that denotes disengaged.
  T value_ { sentinel }; ///< Always-constructed value.

public:
  static constexpr std::size_t npos = 1; ///< Index of the disengaged state.

  constexpr sentinel_storage() noexcept = default;

  static constexpr std::size_t size() noexcept { return 1; }
  constexpr bool has_value() const noexcept { return !(value_ == sentinel); }
  constexpr bool valueless() const noexcept { return value_ == sentinel; }
  constexpr std::size_t index() const noexcept { return static_cast<std::size_t>(has_value() ? 0 : 1); }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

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

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  template <std::size_t I, class... Args>
  requires (I == 0)
  constexpr T &emplace(Args &&...args) noexcept(std::is_nothrow_constructible_v<T, Args...> && std::is_nothrow_assignable_v<T &, T>)
  {
    value_ = T(std::forward<Args>(args)...);
    return value_;
  }

  /// @brief Assigns the result of `std::invoke(f, args...)`.
  ///
  /// The storage keeps `T` permanently alive, so this always assigns. A
  /// sentinel-niche `T` is trivially copyable, so there is no extra-move
  /// concern here; non-movable types never use this engine.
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

/// @brief Storage selection for `optional<T>`.
/// 
/// @details
/// A type that opted into the sentinel niche (`optional_niche<T>::enabled`) but
/// violates the contract produces a clear diagnostic instead of a cryptic
/// "no member 'disengaged'" inside `sentinel_storage`.
/// 
/// @tparam T Value type.
/// @tparam Enabled Whether `optional_niche<T>::enabled` is true.
template <class T, bool = optional_niche<T>::enabled>
struct optional_storage_impl
{
  using type = union_storage<T>;
};

/// @brief Enables the sentinel engine for a valid niche specialization.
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

// Niche layouts are strictly opt-in, so the default engine's size and semantics
// never change behind a caller's back.

/** @brief Baseline policy: no niche layout. */
struct default_storage_policy
{
  static constexpr bool pointer_niche = false; ///< Disables the pointer niche.
};

/** @brief Policy that enables the pointer niche for reference alternatives. */
struct pointer_niche_policy
{
  static constexpr bool pointer_niche = true; ///< Enables the pointer niche.
};

/**
 * @brief Storage engine selected by `Policy` for `Ts...`.
 *
 * @details
 * Selects `pointer_niche_storage<Ts...>` when the policy enables the pointer
 * niche and `Ts...` is a single reference alternative; otherwise selects
 * `union_storage<Ts...>`.
 *
 * @tparam Policy Storage-selection policy.
 * @tparam Ts Alternative types.
 */
template <class Policy, class... Ts>
using storage_for = std::conditional_t<
    (Policy::pointer_niche && sizeof...(Ts) == 1 && (std::is_reference_v<Ts> && ...)),
    pointer_niche_storage<Ts...>,
    union_storage<Ts...>>;
} // namespace stdex
