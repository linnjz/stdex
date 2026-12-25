/*
 * Copyright (C) 2026 LinnJz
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
#include <cstddef>          // std::nullptr_t, std::size_t
#include <cstring>          // std::memcpy
#include <exception>        // std::terminate
#include <functional>       // std::bad_function_call, std::invoke
#include <initializer_list> // std::initializer_list
#include <memory>           // std::addressof, std::construct_at, std::destroy_at
#include <new>              // std::launder, placement new
#include <tuple>            // std::tuple
#include <type_traits>      // std::is_*, std::decay_t, std::remove_cvref_t, std::invoke_result_t
#include <utility>          // std::exchange, std::forward, std::in_place_type_t, std::move, std::swap

#include "constant_wrapper.hpp"

#pragma push_macro("STDEX_FUNCTION_TRAITS")
#pragma push_macro("STDEX_FUNCTION_TRAITS_CV")
#pragma push_macro("STDEX_FUNCTION_REF_SPECIALIZATION")
#pragma push_macro("STDEX_COPYABLE_FUNCTION_SPECIALIZATION")
#pragma push_macro("STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION")

#undef STDEX_FUNCTION_TRAITS
#undef STDEX_FUNCTION_TRAITS_CV
#undef STDEX_FUNCTION_REF_SPECIALIZATION
#undef STDEX_COPYABLE_FUNCTION_SPECIALIZATION
#undef STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION

namespace stdex
{
/** @brief Type-erased owner wrapper for a move-only callable (P0288). */
template <class... S>
class move_only_function;

/** @brief Type-erased owner wrapper for a copyable callable (P2548). */
template <class... S>
class copyable_function;

/** @brief Non-owning callable reference (P0792, P3948, P3961). */
template <class... S>
class function_ref;

/**
 * @brief Traits of a function or member-function type.
 *
 * Exposes the result type, parameter tuple, cv/ref qualifiers, `noexcept`,
 * arity, and whether the type is variadic or a member-function pointer.
 */
template <class Sig>
struct function_traits;

/**
 * @brief Emits the `function_traits` specializations for one qualifier set.
 *
 * @param CV cv-qualifier applied to the type.
 * @param CONSTNESS Value of `function_traits::is_const`.
 * @param VOLATILITY Value of `function_traits::is_volatile`.
 * @param REF Ref-qualifier (`&`, `&&`, or empty).
 * @param IS_LV Value of `function_traits::is_lvalue_this`.
 * @param IS_RV Value of `function_traits::is_rvalue_this`.
 * @param NOEX `noexcept` specifier or empty.
 * @param IS_NOEX Value of `function_traits::is_noexcept`.
 */
#define STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, REF, IS_LV, IS_RV, NOEX, IS_NOEX)  \
  template <class R, class... Args>                                                         \
  struct function_traits<R(Args...) CV REF NOEX>                                            \
  {                                                                                         \
    using signature_type                     = R(Args...) CV REF NOEX;                      \
    using result                             = R;                                           \
    using params                             = std::tuple<Args...>;                         \
    static constexpr bool is_member_function = false;                                       \
    static constexpr bool is_varargs         = false;                                       \
    static constexpr bool is_noexcept        = IS_NOEX;                                     \
    static constexpr bool is_const           = CONSTNESS;                                   \
    static constexpr bool is_volatile        = VOLATILITY;                                  \
    static constexpr bool is_lvalue_this     = IS_LV;                                       \
    static constexpr bool is_rvalue_this     = IS_RV;                                       \
    static constexpr std::size_t arity       = sizeof...(Args);                             \
  };                                                                                        \
  template <class R, class... Args>                                                         \
  struct function_traits<R(Args..., ...) CV REF NOEX>                                       \
  {                                                                                         \
    using signature_type                     = R(Args..., ...) CV REF NOEX;                 \
    using result                             = R;                                           \
    using params                             = std::tuple<Args...>;                         \
    static constexpr bool is_member_function = false;                                       \
    static constexpr bool is_varargs         = true;                                        \
    static constexpr bool is_noexcept        = IS_NOEX;                                     \
    static constexpr bool is_const           = CONSTNESS;                                   \
    static constexpr bool is_volatile        = VOLATILITY;                                  \
    static constexpr bool is_lvalue_this     = IS_LV;                                       \
    static constexpr bool is_rvalue_this     = IS_RV;                                       \
    static constexpr std::size_t arity       = sizeof...(Args);                             \
  };                                                                                        \
  template <class C, class R, class... Args>                                                \
  struct function_traits<R (C::*)(Args...) CV REF NOEX>                                     \
  {                                                                                         \
    using signature_type                     = R (C::*)(Args...) CV REF NOEX;               \
    using class_type                         = C;                                           \
    using result                             = R;                                           \
    using params                             = std::tuple<Args...>;                         \
    static constexpr bool is_member_function = true;                                        \
    static constexpr bool is_varargs         = false;                                       \
    static constexpr bool is_noexcept        = IS_NOEX;                                     \
    static constexpr bool is_const           = CONSTNESS;                                   \
    static constexpr bool is_volatile        = VOLATILITY;                                  \
    static constexpr bool is_lvalue_this     = IS_LV;                                       \
    static constexpr bool is_rvalue_this     = IS_RV;                                       \
    static constexpr std::size_t arity       = sizeof...(Args);                             \
  };                                                                                        \
  template <class C, class R, class... Args>                                                \
  struct function_traits<R (C::*)(Args..., ...) CV REF NOEX>                                \
  {                                                                                         \
    using signature_type                     = R (C::*)(Args..., ...) CV REF NOEX;          \
    using class_type                         = C;                                           \
    using result                             = R;                                           \
    using params                             = std::tuple<Args...>;                         \
    static constexpr bool is_member_function = true;                                        \
    static constexpr bool is_varargs         = true;                                        \
    static constexpr bool is_noexcept        = IS_NOEX;                                     \
    static constexpr bool is_const           = CONSTNESS;                                   \
    static constexpr bool is_volatile        = VOLATILITY;                                  \
    static constexpr bool is_lvalue_this     = IS_LV;                                       \
    static constexpr bool is_rvalue_this     = IS_RV;                                       \
    static constexpr std::size_t arity       = sizeof...(Args);                             \
  };

/**
 * @brief Emits the `function_traits` variants for one cv-qualification.
 *
 * @param CV cv-qualifier applied to the type.
 * @param CONSTNESS Value of `function_traits::is_const`.
 * @param VOLATILITY Value of `function_traits::is_volatile`.
 */
#define STDEX_FUNCTION_TRAITS_CV(CV, CONSTNESS, VOLATILITY)                        \
  STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, , false, false, , false)        \
  STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, , false, false, noexcept, true) \
  STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, &, true, false, , false)        \
  STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, &, true, false, noexcept, true) \
  STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, &&, false, true, , false)       \
  STDEX_FUNCTION_TRAITS(CV, CONSTNESS, VOLATILITY, &&, false, true, noexcept, true)

STDEX_FUNCTION_TRAITS_CV(, false, false)
STDEX_FUNCTION_TRAITS_CV(const, true, false)
STDEX_FUNCTION_TRAITS_CV(volatile, false, true)
STDEX_FUNCTION_TRAITS_CV(const volatile, true, true)

/**
 * @brief Traits of pointers and references to free functions.
 *
 * They carry no cv/ref-qualified object, so only `noexcept` distinguishes
 * them; the base is the unqualified function type.
 */
template <class R, class... Args>
struct function_traits<R (*)(Args...)> : function_traits<R(Args...)>
{
};

template <class R, class... Args>
struct function_traits<R (*)(Args...) noexcept> : function_traits<R(Args...) noexcept>
{
};

template <class R, class... Args>
struct function_traits<R (&)(Args...)> : function_traits<R(Args...)>
{
};

template <class R, class... Args>
struct function_traits<R (&)(Args...) noexcept> : function_traits<R(Args...) noexcept>
{
};

namespace functional_detail
{
template <class R, class F, class... Args>
constexpr R invoke_r(F &&f, Args &&...args) noexcept(std::is_nothrow_invocable_r_v<R, F, Args...>)
{
  if constexpr (std::is_void_v<R>) {
    std::invoke(std::forward<F>(f), std::forward<Args>(args)...);
  } else {
    return static_cast<R>(std::invoke(std::forward<F>(f), std::forward<Args>(args)...));
  }
}

template <class T>
struct is_in_place_type : std::false_type
{
};

template <class T>
struct is_in_place_type<std::in_place_type_t<T>> : std::true_type
{
};

template <class T>
inline constexpr bool is_in_place_type_v = is_in_place_type<std::remove_cvref_t<T>>::value;

template <class T>
inline constexpr bool is_polymorphic_function_v = false;

template <class... S>
inline constexpr bool is_polymorphic_function_v<move_only_function<S...>> = true;

template <class... S>
inline constexpr bool is_polymorphic_function_v<copyable_function<S...>> = true;

template <bool Noex, class R, class F, class... Args>
inline constexpr bool is_invocable_using_v = Noex ? std::is_nothrow_invocable_r_v<R, F, Args...>
                                                  : std::is_invocable_r_v<R, F, Args...>;

template <bool Noex, class R, class F1, class F2, class... Args>
inline constexpr bool is_invocable_using2_v = Noex ? std::is_nothrow_invocable_r_v<R, F1, F2, Args...>
                                                   : std::is_invocable_r_v<R, F1, F2, Args...>;

template <bool Noex, class R, class F1, class F2, class... Args>
inline constexpr bool is_callable_from_v = is_invocable_using_v<Noex, R, F1, Args...> && is_invocable_using_v<Noex, R, F2, Args...>;

template <class T, bool Constness, bool IsRvalue>
using qualified_ref_t = std::conditional_t<
    IsRvalue,
    std::add_rvalue_reference_t<std::conditional_t<Constness, T const, T>>,
    std::add_lvalue_reference_t<std::conditional_t<Constness, T const, T>>>;

/// @brief Type-erasure core for the owning function wrappers.
///
/// Stores small callables inline (up to three pointers, when nothrow
/// move-constructible) and larger ones on the heap; a vtable of thunks
/// dispatches invocation, destruction, move, and (when `Copyable`) copy.
template <bool Copyable, bool Constness, bool IsRvalue, bool IsNoexcept, class R, class... ArgTypes>
class function_base
{
  static constexpr std::size_t small_buffer_align = alignof(void *);
  static constexpr std::size_t small_buffer_size  = sizeof(void *) * std::size_t { 3 };

  template <class T>
  inline static constexpr bool is_small_object_v =
      sizeof(T) <= small_buffer_size &&
      alignof(T) <= small_buffer_align &&
      std::is_nothrow_move_constructible_v<T>;

  template <class T>
  using inv_ref_qual_t = qualified_ref_t<T, Constness, IsRvalue>;

  using invoke_function_pointer  = R (*)(function_base const *, ArgTypes &&...) noexcept(IsNoexcept);
  using destroy_function_pointer = void (*)(function_base &) noexcept;
  using move_function_pointer    = void (*)(function_base &, function_base &) noexcept;
  using copy_function_pointer    = void (*)(function_base &, function_base const &);

  struct function_vtable
  {
    invoke_function_pointer invoke   = nullptr;
    destroy_function_pointer destroy = nullptr;
    move_function_pointer move       = nullptr;
    copy_function_pointer copy       = nullptr;
  };

  union storage_type
  {
    void *object_;
    alignas(small_buffer_align) std::byte small_buffer_[small_buffer_size];
  };

public:
  function_base() noexcept = default;
  ~function_base() { reset(); }

  function_base(function_base const &other)
  requires (Copyable)
  {
    if (other.vtable_) {
      other.vtable_->copy(*this, other);
      vtable_ = other.vtable_;
    }
  }

  function_base(function_base &&other) noexcept
  {
    if (other.vtable_) {
      other.vtable_->move(*this, other);
      vtable_       = other.vtable_;
      other.vtable_ = nullptr;
    }
  }

  function_base &operator= (function_base const &other)
  requires (Copyable)
  {
    if (this != std::addressof(other)) {
      function_base tmp(other);
      swap(tmp);
    }
    return *this;
  }

  function_base &operator= (function_base &&other) noexcept
  {
    if (this != std::addressof(other)) {
      reset();
      if (other.vtable_) {
        other.vtable_->move(*this, other);
        vtable_       = other.vtable_;
        other.vtable_ = nullptr;
      }
    }
    return *this;
  }

  bool empty() const noexcept { return vtable_ == nullptr; }

  void reset() noexcept
  {
    if (vtable_) {
      vtable_->destroy(*this);
      vtable_ = nullptr;
    }
  }

  void swap(function_base &other) noexcept
  {
    if (this != std::addressof(other)) {
      function_base tmp(std::move(other));
      other = std::move(*this);
      *this = std::move(tmp);
    }
  }

  R invoke(ArgTypes &&...args) const noexcept(IsNoexcept)
  {
    if (!vtable_) [[unlikely]] {
      if constexpr (IsNoexcept)
        std::terminate();
      else
        throw std::bad_function_call {};
    }
    return vtable_->invoke(this, std::forward<ArgTypes>(args)...);
  }

  template <class T, class... Args>
  requires std::is_constructible_v<T, Args...>
  void init(Args &&...args)
  {
    assert(empty());
    static_assert(std::is_object_v<T>, "stored callable must be an object type");
    static_assert(std::is_same_v<T, std::decay_t<T>>, "stored callable type must be decayed");
    static_assert(std::is_invocable_r_v<R, inv_ref_qual_t<T>, ArgTypes...>,
                  "stored callable is not invocable with the specified argument types");
    static_assert(!IsNoexcept || std::is_nothrow_invocable_r_v<R, inv_ref_qual_t<T>, ArgTypes...>,
                  "IsNoexcept is true but the stored callable may throw");

    if constexpr (is_small_object_v<T>) {
      std::construct_at(reinterpret_cast<T *>(storage_.small_buffer_), std::forward<Args>(args)...);
    } else {
      storage_.object_ = new T(std::forward<Args>(args)...);
    }
    vtable_ = &vtable_instance_<T>;
  }

  /// @brief Initializes the wrapper from `f`.
  ///
  /// A null function/member pointer or an empty polymorphic wrapper yields the
  /// empty state.
  template <class F>
  requires std::is_constructible_v<std::decay_t<F>, F>
  void init_from(F &&f)
  {
    using fdecay_t = std::decay_t<F>;
    using fraw_t   = std::remove_cvref_t<F>;
    if constexpr ((std::is_pointer_v<fdecay_t> || std::is_member_pointer_v<fdecay_t>) &&
                  (std::is_pointer_v<fraw_t> || std::is_member_pointer_v<fraw_t>)) {
      if (static_cast<fdecay_t>(f) == nullptr) return;
    } else if constexpr (functional_detail::is_polymorphic_function_v<fdecay_t>) {
      if (!f) return;
    }
    this->template init<fdecay_t>(std::forward<F>(f));
  }

  template <class T, class... Args>
  requires std::is_same_v<std::decay_t<T>, T>
  void init_in_place(Args &&...args)
  {
    this->template init<std::decay_t<T>>(std::forward<Args>(args)...);
  }

private:
  /// @brief Raw storage pointer for placement construction.
  ///
  /// Reads go through `storage_ptr_`, which applies `std::launder`.
  template <class T>
  T *storage_raw_ptr_() noexcept
  {
    if constexpr (is_small_object_v<T>)
      return reinterpret_cast<T *>(storage_.small_buffer_);
    else
      return static_cast<T *>(storage_.object_);
  }

  template <class T>
  T *storage_ptr_() noexcept
  {
    if constexpr (is_small_object_v<T>)
      return std::launder(reinterpret_cast<T *>(storage_.small_buffer_));
    else
      return static_cast<T *>(storage_.object_);
  }

  template <class T>
  T const *storage_ptr_() const noexcept
  {
    if constexpr (is_small_object_v<T>)
      return std::launder(reinterpret_cast<T const *>(storage_.small_buffer_));
    else
      return static_cast<T const *>(storage_.object_);
  }

  template <class T>
  static R invoke_thunk_(function_base const *self, ArgTypes &&...args) noexcept(IsNoexcept)
  {
    auto *p = const_cast<function_base *>(self)->template storage_ptr_<T>();
    return invoke_r<R>(static_cast<inv_ref_qual_t<T>>(*p), std::forward<ArgTypes>(args)...);
  }

  template <class T>
  static void destroy_thunk_(function_base &self) noexcept
  {
    if constexpr (is_small_object_v<T>) {
      std::destroy_at(self.template storage_ptr_<T>());
    } else {
      delete static_cast<T *>(self.storage_.object_);
    }
  }

  template <class T>
  static void move_thunk_(function_base &dst, function_base &src) noexcept
  {
    if constexpr (is_small_object_v<T>) {
      if constexpr (std::is_trivially_copyable_v<T>) {
        std::memcpy(static_cast<void *>(dst.template storage_raw_ptr_<T>()),
                    static_cast<void const *>(src.template storage_ptr_<T>()), sizeof(T));
      } else {
        std::construct_at(dst.template storage_raw_ptr_<T>(), std::move(*src.template storage_ptr_<T>()));
        std::destroy_at(src.template storage_ptr_<T>());
      }
    } else {
      dst.storage_.object_ = std::exchange(src.storage_.object_, nullptr);
    }
  }

  template <class T>
  static void copy_thunk_(function_base &dst, function_base const &src)
  {
    if constexpr (is_small_object_v<T>) {
      if constexpr (std::is_trivially_copyable_v<T>) {
        std::memcpy(static_cast<void *>(dst.template storage_raw_ptr_<T>()),
                    static_cast<void const *>(src.template storage_ptr_<T>()), sizeof(T));
      } else {
        std::construct_at(dst.template storage_raw_ptr_<T>(), *src.template storage_ptr_<T>());
      }
    } else {
      dst.storage_.object_ = new T(*static_cast<T const *>(src.storage_.object_));
    }
  }

  template <class T>
  static constexpr function_vtable make_vtable_() noexcept
  {
    if constexpr (Copyable) {
      return function_vtable { &invoke_thunk_<T>, &destroy_thunk_<T>, &move_thunk_<T>, &copy_thunk_<T> };
    } else {
      return function_vtable { &invoke_thunk_<T>, &destroy_thunk_<T>, &move_thunk_<T>, nullptr };
    }
  }

  template <class T>
  inline static constexpr function_vtable vtable_instance_ = make_vtable_<T>();

  storage_type storage_ {};
  function_vtable const *vtable_ { nullptr };
};
} // namespace functional_detail

/**
 * @brief Defines the `move_only_function` specialization for a qualifier set.
 *
 * @param CV cv-qualifier of the call operator.
 * @param CONSTNESS Whether the call operator is `const`.
 * @param REF Ref-qualifier of the call operator (`&`, `&&`, or empty).
 * @param IS_RV Whether the call operator is rvalue-qualified.
 * @param NOEX `noexcept` specifier or empty.
 * @param IS_NOEX Whether the call operator is `noexcept`.
 * @param INV_REFQUAL Ref-qualifier used to invoke the stored callable.
 */
#define STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(CV, CONSTNESS, REF, IS_RV, NOEX, IS_NOEX, INV_REFQUAL)  \
                                                                                                        \
template <class R, class... ArgTypes>                                                                   \
class move_only_function<R(ArgTypes...) CV REF NOEX>                                                    \
    : private functional_detail::function_base<false, CONSTNESS, IS_RV, IS_NOEX, R, ArgTypes...>        \
{                                                                                                       \
  using base_type = functional_detail::function_base<false, CONSTNESS, IS_RV, IS_NOEX, R, ArgTypes...>; \
                                                                                                        \
  template <class VT>                                                                                   \
  static constexpr bool is_callable_from =                                                              \
     functional_detail::is_callable_from_v<IS_NOEX, R, VT CV REF, VT CV INV_REFQUAL, ArgTypes...>;      \
                                                                                                        \
public:                                                                                                 \
  using result_type = R;                                                                                \
                                                                                                        \
  move_only_function(std::nullptr_t) noexcept { }                                                       \
  move_only_function &operator= (std::nullptr_t) noexcept                                               \
  {                                                                                                     \
    this->reset();                                                                                      \
    return *this;                                                                                       \
  }                                                                                                     \
                                                                                                        \
  move_only_function()  = default;                                                                      \
  ~move_only_function() = default;                                                                      \
                                                                                                        \
  move_only_function(move_only_function const &)             = delete;                                  \
  move_only_function &operator= (move_only_function const &) = delete;                                  \
  move_only_function(move_only_function &&)                  = default;                                 \
  move_only_function &operator= (move_only_function &&)      = default;                                 \
                                                                                                        \
  template <class F>                                                                                    \
  requires (!std::is_same_v<std::remove_cvref_t<F>, move_only_function> &&                              \
            !functional_detail::is_in_place_type_v<F> &&                                                \
            is_callable_from<std::decay_t<F>>)                                                          \
  move_only_function(F &&f)                                                                             \
  {                                                                                                     \
    this->init_from(std::forward<F>(f));                                                                \
  }                                                                                                     \
                                                                                                        \
  template <class F>                                                                                    \
  requires std::is_constructible_v<move_only_function, F>                                               \
  move_only_function &operator= (F &&f)                                                                 \
  {                                                                                                     \
    move_only_function tmp(std::forward<F>(f));                                                         \
    this->swap(tmp);                                                                                    \
    return *this;                                                                                       \
  }                                                                                                     \
                                                                                                        \
  template <class T, class... Args>                                                                     \
  requires (std::is_constructible_v<std::decay_t<T>, Args...> &&                                        \
            is_callable_from<std::decay_t<T>>)                                                          \
  explicit move_only_function(std::in_place_type_t<T>, Args &&...args)                                  \
  {                                                                                                     \
    this->template init_in_place<T>(std::forward<Args>(args)...);                                       \
  }                                                                                                     \
                                                                                                        \
  template <class T, class U, class... Args>                                                            \
  requires (std::is_constructible_v<std::decay_t<T>, std::initializer_list<U> &, Args...> &&            \
            is_callable_from<std::decay_t<T>>)                                                          \
  explicit move_only_function(std::in_place_type_t<T>, std::initializer_list<U> ilist, Args &&...args)  \
  {                                                                                                     \
    this->template init_in_place<T>(ilist, std::forward<Args>(args)...);                                \
  }                                                                                                     \
                                                                                                        \
  void swap(move_only_function &other) noexcept { base_type::swap(other); }                             \
  friend void swap(move_only_function &lhs, move_only_function &rhs) noexcept { lhs.swap(rhs); }        \
                                                                                                        \
  friend bool operator== (move_only_function const &f, std::nullptr_t) noexcept { return f.empty(); }   \
                                                                                                        \
  explicit operator bool() const noexcept { return !this->empty(); }                                    \
                                                                                                        \
  R operator() (ArgTypes... args) CV REF noexcept(IS_NOEX)                                              \
  {                                                                                                     \
    return this->invoke(std::forward<ArgTypes>(args)...);                                               \
  }                                                                                                     \
};

STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(, false, , false, , false, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(, false, , false, noexcept, true, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(, false, &, false, , false, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(, false, &, false, noexcept, true, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(, false, &&, true, , false, &&)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(, false, &&, true, noexcept, true, &&)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(const, true, , false, , false, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(const, true, , false, noexcept, true, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(const, true, &, false, , false, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(const, true, &, false, noexcept, true, &)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(const, true, &&, true, , false, &&)
STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION(const, true, &&, true, noexcept, true, &&)

/**
 * @brief Defines the `copyable_function` specialization for a qualifier set.
 *
 * @param CV cv-qualifier of the call operator.
 * @param CONSTNESS Whether the call operator is `const`.
 * @param REF Ref-qualifier of the call operator (`&`, `&&`, or empty).
 * @param IS_RV Whether the call operator is rvalue-qualified.
 * @param NOEX `noexcept` specifier or empty.
 * @param IS_NOEX Whether the call operator is `noexcept`.
 * @param INV_REFQUAL Ref-qualifier used to invoke the stored callable.
 */
#define STDEX_COPYABLE_FUNCTION_SPECIALIZATION(CV, CONSTNESS, REF, IS_RV, NOEX, IS_NOEX, INV_REFQUAL)   \
                                                                                                        \
template <class R, class... ArgTypes>                                                                   \
class copyable_function<R(ArgTypes...) CV REF NOEX>                                                     \
    : private functional_detail::function_base<true, CONSTNESS, IS_RV, IS_NOEX, R, ArgTypes...>         \
{                                                                                                       \
  using base_type = functional_detail::function_base<true, CONSTNESS, IS_RV, IS_NOEX, R, ArgTypes...>;  \
                                                                                                        \
  template <class VT>                                                                                   \
  static constexpr bool is_callable_from =                                                              \
     functional_detail::is_callable_from_v<IS_NOEX, R, VT CV REF, VT CV INV_REFQUAL, ArgTypes...>;      \
                                                                                                        \
public:                                                                                                 \
  using result_type = R;                                                                                \
                                                                                                        \
  copyable_function(std::nullptr_t) noexcept { }                                                        \
  copyable_function &operator= (std::nullptr_t) noexcept                                                \
  {                                                                                                     \
    this->reset();                                                                                      \
    return *this;                                                                                       \
  }                                                                                                     \
                                                                                                        \
  copyable_function() noexcept  = default;                                                              \
  ~copyable_function() noexcept = default;                                                              \
                                                                                                        \
  copyable_function(copyable_function const &)             = default;                                   \
  copyable_function(copyable_function &&)                  = default;                                   \
  copyable_function &operator= (copyable_function const &) = default;                                   \
  copyable_function &operator= (copyable_function &&)      = default;                                   \
                                                                                                        \
  template <class F>                                                                                    \
  requires (!std::is_same_v<std::remove_cvref_t<F>, copyable_function> &&                               \
            !functional_detail::is_in_place_type_v<F> &&                                                \
            is_callable_from<std::decay_t<F>>)                                                          \
  copyable_function(F &&f)                                                                              \
  {                                                                                                     \
    static_assert(std::is_copy_constructible_v<std::decay_t<F>>,                                        \
                  "copyable_function requires a copy-constructible target");                            \
    this->init_from(std::forward<F>(f));                                                                \
  }                                                                                                     \
                                                                                                        \
  template <class F>                                                                                    \
  requires std::is_constructible_v<copyable_function, F>                                                \
  copyable_function &operator= (F &&f)                                                                  \
  {                                                                                                     \
    copyable_function tmp(std::forward<F>(f));                                                          \
    this->swap(tmp);                                                                                    \
    return *this;                                                                                       \
  }                                                                                                     \
                                                                                                        \
  template <class T, class... Args>                                                                     \
  requires (std::is_constructible_v<std::decay_t<T>, Args...> &&                                        \
            is_callable_from<std::decay_t<T>>)                                                          \
  explicit copyable_function(std::in_place_type_t<T>, Args &&...args)                                   \
  {                                                                                                     \
    static_assert(std::is_copy_constructible_v<std::decay_t<T>>,                                        \
                  "copyable_function requires a copy-constructible target");                            \
    this->template init_in_place<T>(std::forward<Args>(args)...);                                       \
  }                                                                                                     \
                                                                                                        \
  template <class T, class U, class... Args>                                                            \
  requires (std::is_constructible_v<std::decay_t<T>, std::initializer_list<U> &, Args...> &&            \
            is_callable_from<std::decay_t<T>>)                                                          \
  explicit copyable_function(std::in_place_type_t<T>, std::initializer_list<U> ilist, Args &&...args)   \
  {                                                                                                     \
    static_assert(std::is_copy_constructible_v<std::decay_t<T>>,                                        \
                  "copyable_function requires a copy-constructible target");                            \
    this->template init_in_place<T>(ilist, std::forward<Args>(args)...);                                \
  }                                                                                                     \
                                                                                                        \
  void swap(copyable_function &other) noexcept { base_type::swap(other); }                              \
  friend void swap(copyable_function &lhs, copyable_function &rhs) noexcept { lhs.swap(rhs); }          \
                                                                                                        \
  friend bool operator== (copyable_function const &f, std::nullptr_t) noexcept { return f.empty(); }    \
                                                                                                        \
  explicit operator bool() const noexcept { return !this->empty(); }                                    \
                                                                                                        \
  R operator() (ArgTypes... args) CV REF noexcept(IS_NOEX)                                              \
  {                                                                                                     \
    return this->invoke(std::forward<ArgTypes>(args)...);                                               \
  }                                                                                                     \
};

STDEX_COPYABLE_FUNCTION_SPECIALIZATION(, false, , false, , false, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(, false, , false, noexcept, true, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(, false, &, false, , false, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(, false, &, false, noexcept, true, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(, false, &&, true, , false, &&)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(, false, &&, true, noexcept, true, &&)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(const, true, , false, , false, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(const, true, , false, noexcept, true, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(const, true, &, false, , false, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(const, true, &, false, noexcept, true, &)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(const, true, &&, true, , false, &&)
STDEX_COPYABLE_FUNCTION_SPECIALIZATION(const, true, &&, true, noexcept, true, &&)

namespace functional_detail
{
template <class T>
concept constexpr_param = requires { typename constant_wrapper<T::value>; };

template <class T>
struct is_constant_wrapper : std::false_type
{
};

template <auto X, class T>
struct is_constant_wrapper<constant_wrapper<X, T>> : std::true_type
{
};

template <class T>
inline constexpr bool is_constant_wrapper_v = is_constant_wrapper<std::remove_cvref_t<T>>::value;

template <class T>
struct is_function_ref : std::false_type
{
};

template <class... S>
struct is_function_ref<function_ref<S...>> : std::true_type
{
};

template <class T>
inline constexpr bool is_function_ref_v = is_function_ref<std::remove_cvref_t<T>>::value;

/// @brief Traits of the signature stored by a `function_ref`.
template <class T>
struct function_ref_traits
{
  static constexpr bool is_function_ref = false;
  static constexpr bool is_const       = false;
  static constexpr bool is_noexcept    = false;

  using result_type = void;
  using arg_types   = void;
};

template <class T>
requires (is_function_ref_v<T> && requires { typename T::signature_type; })
struct function_ref_traits<T> : function_traits<typename T::signature_type>
{
  using traits = function_traits<typename T::signature_type>;

  static constexpr bool is_function_ref = true;

  using result_type = typename traits::result;
  using arg_types   = typename traits::params;
};

template <class R, class Tuple, bool Noex>
struct plain_function_signature;

template <class R, class... Args, bool Noex>
struct plain_function_signature<R, std::tuple<Args...>, Noex>
{
  using type = R(Args...) noexcept(Noex);
};

template <class F>
struct function_ref_member_function_signature
{
};

/// @brief Deduces the plain signature of a member-function pointer.
///
/// `function_traits` already exposes the result, params, and `noexcept`, so a
/// single specialization replaces the per-cv/ref/`noexcept` copies.
///
/// `&&`-qualified and variadic member pointers are excluded: the
/// `constant_wrapper` + object deduction path does not support them.
template <class F>
requires (std::is_member_function_pointer_v<F> &&
          !function_traits<F>::is_varargs &&
          !function_traits<F>::is_rvalue_this)
struct function_ref_member_function_signature<F>
{
  using traits = function_traits<F>;
  using type   = typename plain_function_signature<typename traits::result, typename traits::params, traits::is_noexcept>::type;
};

template <class F>
struct function_ref_function_pointer_signature
{
};

template <class R, class G, class... Args>
struct function_ref_function_pointer_signature<R (*)(G, Args...)>
{
  using type = R(Args...);
};

template <class R, class G, class... Args>
struct function_ref_function_pointer_signature<R (*)(G, Args...) noexcept>
{
  using type = R(Args...) noexcept;
};

/// @brief Deduces the `function_ref` signature from a callable and target.
template <class F, class T>
struct function_ref_deduced_signature
{
};

template <class F, class T>
requires (std::is_member_function_pointer_v<F> &&
          requires { typename function_ref_member_function_signature<F>::type; })
struct function_ref_deduced_signature<F, T>
{
  using type = typename function_ref_member_function_signature<F>::type;
};

template <class F, class T>
requires (std::is_member_object_pointer_v<F> &&
          requires { typename std::invoke_result_t<F, T &>; })
struct function_ref_deduced_signature<F, T>
{
  using type = std::invoke_result_t<F, T &>() noexcept;
};

template <class F, class T>
requires (std::is_pointer_v<F> &&
          std::is_function_v<std::remove_pointer_t<F>> &&
          requires { typename function_ref_function_pointer_signature<F>::type; })
struct function_ref_deduced_signature<F, T>
{
  using type = typename function_ref_function_pointer_signature<F>::type;
};

template <class Source, class R, class ArgsTuple, bool TargetConst, bool TargetNoexcept>
struct is_convertible_from_specialization_impl
{
  using traits = function_ref_traits<Source>;

  static constexpr bool value =
      traits::is_function_ref &&
      std::is_same_v<typename traits::result_type, R> &&
      std::is_same_v<typename traits::arg_types, ArgsTuple> &&
      (traits::is_noexcept || !TargetNoexcept) &&
      (traits::is_const || !TargetConst);
};

/// @brief Storage word for a `function_ref`.
///
/// Holds either an object pointer or a function pointer. Shared across every
/// `function_ref_base` specialization so that cross-constness conversion
/// (`set_from`) can copy `storage_` and `invoker_` between them.
union function_ref_storage
{
  void *object_;
  void (*function_)();
};

/// @brief Type-erasure core for the `function_ref` specializations.
///
/// A single storage word and an invoker thunk capture a function pointer or an
/// object; cross-constness conversion copies both via `set_from`.
template <bool Constness, bool IsNoexcept, class R, class... ArgTypes>
class function_ref_base
{
  template <bool, bool, class, class...>
  friend class function_ref_base;

  using storage_type = function_ref_storage;

  using invoke_function_pointer = R (*)(storage_type, ArgTypes &&...) noexcept(IsNoexcept);

  template <class T>
  using cv_ref_t = std::add_lvalue_reference_t<std::conditional_t<Constness, T const, T>>;

  template <class T>
  using cv_ptr_t = std::add_pointer_t<std::conditional_t<Constness, T const, T>>;

public:
  constexpr function_ref_base() noexcept                                      = default;
  constexpr function_ref_base(function_ref_base const &) noexcept             = default;
  constexpr function_ref_base &operator= (function_ref_base const &) noexcept = default;

  template <class F>
  constexpr void set_function_pointer(F *f) noexcept
  {
    static_assert(std::is_function_v<F>, "function_ref: F* must point to a function");
    storage_.function_ = reinterpret_cast<void (*)()>(f);
    invoker_           = &invoke_function_pointer_thunk_<F>;
  }

  template <class T>
  constexpr void set_object(T &obj) noexcept
  {
    if constexpr (std::is_function_v<T>) {
      storage_.function_ = reinterpret_cast<void (*)()>(std::addressof(obj));
    } else {
      storage_.object_ = const_cast<void *>(static_cast<void const volatile *>(std::addressof(obj)));
    }
    invoker_ = &invoke_object_thunk_<T>;
  }

  template <auto C, class T>
  constexpr void set_cw_object(T &obj) noexcept
  {
    if constexpr (std::is_function_v<T>) {
      storage_.function_ = reinterpret_cast<void (*)()>(std::addressof(obj));
    } else {
      storage_.object_ = const_cast<void *>(static_cast<void const volatile *>(std::addressof(obj)));
    }
    invoker_ = &invoke_cw_object_thunk_<C, T>;
  }

  template <auto C, class T>
  constexpr void set_cw_pointer(T *obj) noexcept
  {
    if constexpr (std::is_function_v<T>) {
      storage_.function_ = reinterpret_cast<void (*)()>(obj);
    } else {
      storage_.object_ = const_cast<void *>(static_cast<void const volatile *>(obj));
    }
    invoker_ = &invoke_cw_pointer_thunk_<C, T>;
  }

  template <auto C>
  constexpr void set_cw_constant() noexcept
  {
    storage_.object_ = nullptr;
    invoker_         = &invoke_cw_constant_thunk_<C>;
  }

  template <bool OtherConstness, bool OtherNoexcept>
  constexpr void set_from(function_ref_base<OtherConstness, OtherNoexcept, R, ArgTypes...> const &other) noexcept
  {
    storage_ = other.storage_;
    invoker_ = other.invoker_;
  }

  R invoke(ArgTypes &&...args) const noexcept(IsNoexcept)
  {
    return invoker_(storage_, std::forward<ArgTypes>(args)...);
  }

private:
  template <class F>
  static R invoke_function_pointer_thunk_(storage_type s, ArgTypes &&...args) noexcept(IsNoexcept)
  {
    return invoke_r<R>(reinterpret_cast<F *>(s.function_), std::forward<ArgTypes>(args)...);
  }

  template <class T>
  static R invoke_object_thunk_(storage_type s, ArgTypes &&...args) noexcept(IsNoexcept)
  {
    if constexpr (std::is_function_v<T>) {
      return invoke_r<R>(*reinterpret_cast<T *>(s.function_), std::forward<ArgTypes>(args)...);
    } else {
      T &obj = *static_cast<T *>(s.object_);
      return invoke_r<R>(static_cast<cv_ref_t<T>>(obj), std::forward<ArgTypes>(args)...);
    }
  }

  template <auto C, class T>
  static R invoke_cw_object_thunk_(storage_type s, ArgTypes &&...args) noexcept(IsNoexcept)
  {
    if constexpr (std::is_function_v<T>) {
      return invoke_r<R>(C, *reinterpret_cast<T *>(s.function_), std::forward<ArgTypes>(args)...);
    } else {
      T &obj = *static_cast<T *>(s.object_);
      return invoke_r<R>(C, static_cast<cv_ref_t<T>>(obj), std::forward<ArgTypes>(args)...);
    }
  }

  template <auto C, class T>
  static R invoke_cw_pointer_thunk_(storage_type s, ArgTypes &&...args) noexcept(IsNoexcept)
  {
    if constexpr (std::is_function_v<T>) {
      return invoke_r<R>(C, reinterpret_cast<T *>(s.function_), std::forward<ArgTypes>(args)...);
    } else {
      return invoke_r<R>(C, static_cast<cv_ptr_t<T>>(s.object_), std::forward<ArgTypes>(args)...);
    }
  }

  template <auto C>
  static R invoke_cw_constant_thunk_(storage_type, ArgTypes &&...args) noexcept(IsNoexcept)
  {
    return invoke_r<R>(C, std::forward<ArgTypes>(args)...);
  }

private:
  storage_type storage_ {};
  invoke_function_pointer invoker_ { nullptr };
};
} // namespace functional_detail

// CWG 1584 (drafting): for a const target, cv T* cannot name a function type.
// MSVC ignores the cv and would capture a function pointer by value here,
// bypassing the U&& overload; non-const function types remain valid.
/**
 * @brief Defines the `function_ref` specialization for a qualifier set.
 *
 * @param CV cv-qualifier of the stored signature.
 * @param CONSTNESS Whether the target is treated as `const`.
 * @param NOEX `noexcept` specifier or empty.
 * @param IS_NOEX Whether invocation is `noexcept`.
 */
#define STDEX_FUNCTION_REF_SPECIALIZATION(CV, CONSTNESS, NOEX, IS_NOEX)                                                     \
                                                                                                                            \
template <class R, class... ArgTypes>                                                                                       \
class function_ref<R(ArgTypes...) CV NOEX>                                                                                  \
    : private functional_detail::function_ref_base<CONSTNESS, IS_NOEX, R, ArgTypes...>                                      \
{                                                                                                                           \
  using base_type = functional_detail::function_ref_base<CONSTNESS, IS_NOEX, R, ArgTypes...>;                               \
                                                                                                                            \
  template <class...>                                                                                                       \
  friend class function_ref;                                                                                                \
                                                                                                                            \
  template <class... T>                                                                                                     \
  static constexpr bool is_invocable_using = functional_detail::is_invocable_using_v<IS_NOEX, R, T..., ArgTypes...>;        \
                                                                                                                            \
  template <class F, class T>                                                                                               \
  static constexpr bool is_invocable_using2_v = functional_detail::is_invocable_using2_v<IS_NOEX, R, F, T, ArgTypes...>;    \
                                                                                                                            \
  template <class T>                                                                                                        \
  static constexpr bool is_convertible_from_specialization =                                                                \
      functional_detail::is_convertible_from_specialization_impl<                                                           \
          T,                                                                                                                \
          R,                                                                                                                \
          std::tuple<ArgTypes...>,                                                                                          \
          CONSTNESS,                                                                                                        \
          IS_NOEX>::value;                                                                                                  \
                                                                                                                            \
public:                                                                                                                     \
  using signature_type = R(ArgTypes...) CV NOEX;                                                                            \
                                                                                                                            \
  constexpr function_ref()                                          = delete;                                               \
  constexpr function_ref(function_ref const &) noexcept             = default;                                              \
  constexpr function_ref &operator= (function_ref const &) noexcept = default;                                              \
                                                                                                                            \
  template <class F>                                                                                                        \
  requires (std::is_function_v<F> && is_invocable_using<F>)                                                                 \
  function_ref(F *f) noexcept                                                                                               \
  {                                                                                                                         \
    assert(f != nullptr);                                                                                                   \
    this->template set_function_pointer<F>(f);                                                                              \
  }                                                                                                                         \
                                                                                                                            \
  template <class F>                                                                                                        \
  requires (!std::is_same_v<std::remove_cvref_t<F>, function_ref> &&                                                        \
            !std::is_member_pointer_v<std::remove_reference_t<F>> &&                                                        \
            !functional_detail::is_constant_wrapper_v<std::remove_cvref_t<F>> &&                                            \
            is_invocable_using<CV std::remove_reference_t<F> &>)                                                            \
  constexpr function_ref(F &&f) noexcept                                                                                    \
  {                                                                                                                         \
    using T           = std::remove_reference_t<F>;                                                                         \
    using source_type = std::remove_cvref_t<F>;                                                                             \
    if constexpr (functional_detail::is_function_ref_v<source_type> &&                                                      \
                  is_convertible_from_specialization<std::remove_cv_t<T>>) {                                                \
      using source_base = typename source_type::base_type;                                                                  \
      this->set_from(static_cast<source_base const &>(f));                                                                  \
    } else {                                                                                                                \
      this->template set_object<T>(f);                                                                                      \
    }                                                                                                                       \
  }                                                                                                                         \
                                                                                                                            \
  template <class CW>                                                                                                       \
  requires (functional_detail::is_constant_wrapper_v<CW> &&                                                                 \
            is_invocable_using<typename CW::value_type const &>)                                                            \
  constexpr function_ref(CW) noexcept                                                                                       \
  {                                                                                                                         \
    using F = typename CW::value_type;                                                                                      \
    if constexpr (std::is_pointer_v<F> || std::is_member_pointer_v<F>) {                                                    \
      static_assert(CW::value != nullptr, "function_ref: constant callable must not be null");                              \
    }                                                                                                                       \
    if constexpr (sizeof...(ArgTypes) > 0) {                                                                                \
      if constexpr ((... && functional_detail::constexpr_param<std::remove_cvref_t<ArgTypes>>)) {                           \
        static_assert(!requires {                                                                                           \
                          typename constant_wrapper<std::invoke(CW::value, std::remove_cvref_t<ArgTypes>::value...)>;       \
                      },                                                                                                    \
                      "function_ref: constant_wrapper invocation shall not be a valid type");                               \
      }                                                                                                                     \
    }                                                                                                                       \
    this->template set_cw_constant<CW::value>();                                                                            \
  }                                                                                                                         \
                                                                                                                            \
  template <class CW, class U>                                                                                              \
  requires (!std::is_rvalue_reference_v<U &&> &&                                                                            \
            functional_detail::is_constant_wrapper_v<CW> &&                                                                 \
            is_invocable_using2_v<typename CW::value_type const &, CV std::remove_reference_t<U> &>)                        \
  constexpr function_ref(CW, U &&obj) noexcept                                                                              \
  {                                                                                                                         \
    using F = typename CW::value_type;                                                                                      \
    if constexpr (std::is_pointer_v<F> || std::is_member_pointer_v<F>) {                                                    \
      static_assert(CW::value != nullptr, "function_ref: constant callable must not be null");                              \
    }                                                                                                                       \
    using T = std::remove_reference_t<U>;                                                                                   \
    this->template set_cw_object<CW::value, T>(obj);                                                                        \
  }                                                                                                                         \
                                                                                                                            \
  template <class CW, class T>                                                                                              \
  requires (!(CONSTNESS && std::is_function_v<T>) &&                                                                        \
            functional_detail::is_constant_wrapper_v<CW> &&                                                                 \
            is_invocable_using2_v<typename CW::value_type const &, CV T *>)                                                 \
  constexpr function_ref(CW, CV T *obj) noexcept                                                                            \
  {                                                                                                                         \
    using F = typename CW::value_type;                                                                                      \
    if constexpr (std::is_pointer_v<F> || std::is_member_pointer_v<F>) {                                                    \
      static_assert(CW::value != nullptr, "function_ref: constant callable must not be null");                              \
    }                                                                                                                       \
    if constexpr (std::is_member_pointer_v<F>) {                                                                            \
      assert(obj != nullptr);                                                                                               \
    }                                                                                                                       \
    this->template set_cw_pointer<CW::value, CV T>(obj);                                                                    \
  }                                                                                                                         \
                                                                                                                            \
  template <class T>                                                                                                        \
  requires (!is_convertible_from_specialization<T> && !std::is_pointer_v<T> &&                                              \
            !functional_detail::is_constant_wrapper_v<T>)                                                                   \
  function_ref &operator= (T) = delete;                                                                                     \
                                                                                                                            \
  R operator() (ArgTypes... args) const noexcept(IS_NOEX)                                                                   \
  {                                                                                                                         \
    return this->invoke(std::forward<ArgTypes>(args)...);                                                                   \
  }                                                                                                                         \
};

STDEX_FUNCTION_REF_SPECIALIZATION(, false, , false)
STDEX_FUNCTION_REF_SPECIALIZATION(, false, noexcept, true)
STDEX_FUNCTION_REF_SPECIALIZATION(const, true, , false)
STDEX_FUNCTION_REF_SPECIALIZATION(const, true, noexcept, true)

// -----------------------------------------------------------------------------
// Deduction guides
// -----------------------------------------------------------------------------

template <class F>
requires std::is_function_v<F>
function_ref(F *) -> function_ref<F>;

template <class CW>
requires (functional_detail::is_constant_wrapper_v<CW> &&
          std::is_function_v<std::remove_pointer_t<typename CW::value_type>>)
function_ref(CW) -> function_ref<std::remove_pointer_t<typename CW::value_type>>;

template <class CW, class T>
requires (functional_detail::is_constant_wrapper_v<CW> &&
          requires { typename functional_detail::function_ref_deduced_signature<typename CW::value_type, T>::type; })
function_ref(CW, T &&) -> function_ref<typename functional_detail::function_ref_deduced_signature<typename CW::value_type, T>::type>;
} // namespace stdex

#pragma pop_macro("STDEX_FUNCTION_TRAITS")
#pragma pop_macro("STDEX_FUNCTION_TRAITS_CV")
#pragma pop_macro("STDEX_FUNCTION_REF_SPECIALIZATION")
#pragma pop_macro("STDEX_COPYABLE_FUNCTION_SPECIALIZATION")
#pragma pop_macro("STDEX_MOVE_ONLY_FUNCTION_SPECIALIZATION")

