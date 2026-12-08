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

#include <exception>   // std::uncaught_exceptions
#include <functional>  // std::reference_wrapper
#include <type_traits> // std::conditional_t, std::decay_t, std::remove_cvref_t, std::is_*_v
#include <utility>     // std::as_const, std::exchange, std::forward, std::move

namespace stdex
{
namespace scope_detail
{
struct unique_resource_access;

/// Tag selecting the transfer constructor of the storage helpers. It bypasses
/// the "dispose the argument on failure" behaviour because ownership already
/// belongs to the source object during a move.
struct transfer_tag_t
{
};

/// Maps From to From&& when constructing To from an rvalue is noexcept, and to
/// From& otherwise. This implements the "move if nothrow, copy otherwise" rule
/// shared by the scope guards and unique_resource.
template <class To, class From>
using move_or_copy_construct_t = std::conditional_t<std::is_nothrow_constructible_v<To, From>, From &&, From &>;

/// Calls a cleanup callable on scope exit unless dismissed. It is constructed
/// before the wrapped callable and destroyed during unwinding if storing that
/// callable throws.
template <class F>
class init_guard
{
public:
  explicit init_guard(F &f) noexcept
      : f_ { f }
  {
  }

  init_guard(init_guard const &)             = delete;
  init_guard &operator= (init_guard const &) = delete;

  ~init_guard() noexcept
  {
    if (active_) {
      f_();
    }
  }

  void dismiss() noexcept { active_ = false; }

  F &get() noexcept { return f_; }

private:
  F &f_;
  bool active_ = true;
};

/// Storage shared by scope_exit, scope_fail and scope_success. The destructor
/// work is left to the enclosing classes, whose exception specifications differ.
template <class EF>
class scope_guard_storage
{
public:
  template <class EFP>
  explicit scope_guard_storage(EFP &&f, std::true_type)
      noexcept(std::is_nothrow_constructible_v<EF, EFP> || std::is_nothrow_constructible_v<EF, EFP &>)
      : scope_guard_storage { init_guard<EFP>(f) }
  {
  }

  template <class EFP>
  explicit scope_guard_storage(EFP &&f, std::false_type)
      noexcept(std::is_nothrow_constructible_v<EF, EFP> || std::is_nothrow_constructible_v<EF, EFP &>)
      : exit_function { static_cast<move_or_copy_construct_t<EF, EFP>>(f) }
  {
    static_assert(std::is_invocable_v<std::remove_reference_t<EF> &>, "EF must be callable as an lvalue");
    static_assert(std::is_invocable_v<EFP &>, "the exit function f() must be well-formed");
  }

  scope_guard_storage(scope_guard_storage &&rhs)
      noexcept(std::is_nothrow_move_constructible_v<EF> || std::is_nothrow_copy_constructible_v<EF>)
  requires (std::is_nothrow_move_constructible_v<EF> || std::is_copy_constructible_v<EF>)
      : exit_function { static_cast<std::conditional_t<std::is_nothrow_move_constructible_v<EF>, EF &&, EF &>>(rhs.exit_function) }
      , execute_on_destruction { rhs.execute_on_destruction }
  {
    rhs.release();
  }

  scope_guard_storage(scope_guard_storage const &)             = delete;
  scope_guard_storage &operator= (scope_guard_storage const &) = delete;
  scope_guard_storage &operator= (scope_guard_storage &&)      = delete;

  ~scope_guard_storage() = default;

  void release() noexcept { execute_on_destruction = false; }

  [[no_unique_address]] EF exit_function; // exposition only
  bool execute_on_destruction { true };   // exposition only

private:
  template <class EFP>
  explicit scope_guard_storage(init_guard<EFP> &&init)
      noexcept(std::is_nothrow_constructible_v<EF, EFP> || std::is_nothrow_constructible_v<EF, EFP &>)
      : exit_function { static_cast<move_or_copy_construct_t<EF, EFP>>(init.get()) }
  {
    static_assert(std::is_invocable_v<std::remove_reference_t<EF> &>, "EF must be callable as an lvalue");
    static_assert(std::is_invocable_v<EFP &>, "the exit function f() must be well-formed");
    init.dismiss();
  }
};

/// Disposes the source handle if the resource constructor throws.
template <class RR, class DD>
class resource_init_guard
{
public:
  resource_init_guard(RR &r, DD &d, bool allocated) noexcept
      : r_ { r }
      , d_ { d }
      , allocated_ { allocated }
  {
  }

  resource_init_guard(resource_init_guard const &)             = delete;
  resource_init_guard &operator= (resource_init_guard const &) = delete;

  ~resource_init_guard() noexcept
  {
    if (active_ && allocated_) {
      d_(r_);
    }
  }

  void dismiss() noexcept { active_ = false; }

  RR &r_;
  DD &d_;
  bool allocated_;
  bool active_ { true };
};

template <class R, class R1>
class resource_holder
{
public:
  constexpr resource_holder() noexcept(std::is_nothrow_default_constructible_v<R1>)
      : resource_ {}
  {
  }

  template <class RR, class DD>
  explicit resource_holder(RR &&r, DD &&d, bool allocated)
      noexcept(std::is_nothrow_constructible_v<R1, move_or_copy_construct_t<R1, RR>>)
      : resource_holder { resource_init_guard<RR, DD>(r, d, allocated) }
  {
  }

  template <class U>
  explicit resource_holder(transfer_tag_t, U &&r) noexcept(std::is_nothrow_constructible_v<R1, U>)
      : resource_ { std::forward<U>(r) }
  {
  }

  constexpr R1 &get_raw() noexcept { return resource_; }
  constexpr R1 const &get_raw() const noexcept { return resource_; }

  constexpr decltype(auto) get() noexcept
  {
    if constexpr (std::is_reference_v<R>) {
      return resource_.get();
    } else {
      return (resource_);
    }
  }

  constexpr decltype(auto) get() const noexcept
  {
    if constexpr (std::is_reference_v<R>) {
      return resource_.get();
    } else {
      return (resource_);
    }
  }

private:
  template <class RR, class DD>
  explicit resource_holder(resource_init_guard<RR, DD> &&init)
      noexcept(std::is_nothrow_constructible_v<R1, move_or_copy_construct_t<R1, RR>>)
      : resource_ { static_cast<move_or_copy_construct_t<R1, RR>>(init.r_) }
  {
    init.dismiss();
  }

  R1 resource_;
};

/// Disposes the constructed resource if the deleter constructor throws.
template <class DD, class Resources>
class deleter_init_guard
{
public:
  deleter_init_guard(DD &d, Resources &resources, bool allocated) noexcept
      : d_ { d }
      , resources_ { resources }
      , allocated_ { allocated }
  {
  }

  deleter_init_guard(deleter_init_guard const &)             = delete;
  deleter_init_guard &operator= (deleter_init_guard const &) = delete;

  ~deleter_init_guard() noexcept
  {
    if (active_ && allocated_) {
      d_(resources_.get());
    }
  }

  void dismiss() noexcept { active_ = false; }

  DD &d_;
  Resources &resources_;
  bool allocated_;
  bool active_ { true };
};

template <class D>
class deleter_holder
{
public:
  constexpr deleter_holder() noexcept(std::is_nothrow_default_constructible_v<D>)
      : deleter_ {}
  {
  }

  template <class DD, class Resources>
  explicit deleter_holder(DD &&d, Resources &resources, bool allocated)
      noexcept(std::is_nothrow_constructible_v<D, move_or_copy_construct_t<D, DD>>)
      : deleter_holder { deleter_init_guard<DD, Resources>(d, resources, allocated) }
  {
  }

  template <class U>
  explicit deleter_holder(transfer_tag_t, U &&d) noexcept(std::is_nothrow_constructible_v<D, U>)
      : deleter_ { std::forward<U>(d) }
  {
  }

  constexpr D &get() noexcept { return deleter_; }
  constexpr D const &get() const noexcept { return deleter_; }

private:
  template <class DD, class Resources>
  explicit deleter_holder(deleter_init_guard<DD, Resources> &&init)
      noexcept(std::is_nothrow_constructible_v<D, move_or_copy_construct_t<D, DD>>)
      : deleter_ { static_cast<move_or_copy_construct_t<D, DD>>(init.d_) }
  {
    init.dismiss();
  }

  D deleter_;
};

/// Disposes the source resource if moving out of it fails midway.
template <class Resource>
class move_cleanup_guard
{
public:
  explicit move_cleanup_guard(Resource &resource) noexcept
      : resource_ { resource }
  {
  }

  move_cleanup_guard(move_cleanup_guard const &)             = delete;
  move_cleanup_guard &operator= (move_cleanup_guard const &) = delete;

  ~move_cleanup_guard() noexcept
  {
    if (active_ && resource_.execute_on_reset_) {
      resource_.deleter_.get()(resource_.resource_.get());
      resource_.execute_on_reset_ = false;
    }
  }

  void dismiss() noexcept { active_ = false; }

private:
  Resource &resource_;
  bool active_ { true };
};

/// Selects the run condition and the store-throw policy of a scope guard.
enum class scope_exit_kind : unsigned char
{
  always,     ///< run unconditionally, call f() if storing throws (scope_exit)
  on_fail,    ///< run only while unwinding, call f() if storing throws (scope_fail)
  on_success, ///< run only on normal exit, do not call f() if storing throws (scope_success)
};

/// Holds the uncaught_exceptions() snapshot only for the guards that need it.
template <scope_exit_kind Kind>
struct uncaught_snapshot
{
  int value { std::uncaught_exceptions() };
};

template <>
struct uncaught_snapshot<scope_exit_kind::always>
{
};

/// Single implementation behind scope_exit / scope_fail / scope_success.
/// The snapshot is an empty base for scope_exit so it costs no space even on
/// ABIs that ignore [[no_unique_address]].
template <class EF, scope_exit_kind Kind>
class scope_guard_base : private uncaught_snapshot<Kind>
{
  static constexpr bool run_on_store_throw = Kind != scope_exit_kind::on_success;

public:
  template <class EFP>
  requires (!std::is_same_v<std::remove_cvref_t<EFP>, scope_guard_base> && std::is_constructible_v<EF, EFP> && std::is_invocable_v<EF &>)
  explicit scope_guard_base(EFP &&f) noexcept(std::is_nothrow_constructible_v<EF, EFP> || std::is_nothrow_constructible_v<EF, EFP &>)
      : storage_ { std::forward<EFP>(f), std::bool_constant<run_on_store_throw> {} }
  {
  }

  scope_guard_base(scope_guard_base &&rhs)
      noexcept(std::is_nothrow_move_constructible_v<EF> || std::is_nothrow_copy_constructible_v<EF>)
  requires (std::is_nothrow_move_constructible_v<EF> || std::is_copy_constructible_v<EF>)
      : uncaught_snapshot<Kind> { rhs }
      , storage_ { std::move(rhs.storage_) }
  {
  }

  scope_guard_base(scope_guard_base const &)             = delete;
  scope_guard_base &operator= (scope_guard_base const &) = delete;
  scope_guard_base &operator= (scope_guard_base &&)      = delete;

  ~scope_guard_base() noexcept(Kind != scope_exit_kind::on_success || std::is_nothrow_invocable_v<EF &>)
  {
    if (storage_.execute_on_destruction && should_run_()) {
      storage_.exit_function();
    }
  }

  void release() noexcept { storage_.release(); }

  /// @note stdex extension: reports whether the guard will run its exit function.
  bool active() const noexcept { return storage_.execute_on_destruction; }

  /// @note stdex extension: re-arming a moved-from guard is undefined behavior.
  void set_active(bool value) noexcept { storage_.execute_on_destruction = value; }

private:
  bool should_run_() const noexcept
  {
    if constexpr (Kind == scope_exit_kind::always) {
      return true;
    } else if constexpr (Kind == scope_exit_kind::on_fail) {
      return std::uncaught_exceptions() > this->value;
    } else {
      return std::uncaught_exceptions() <= this->value;
    }
  }

  scope_guard_storage<EF> storage_;
};
} // namespace scope_detail

/**
 * @brief Scope guard that invokes its exit function unconditionally on destruction.
 *
 * The exit function is stored by value (decayed through CTAD) and called at most
 * once, when the guard is destroyed, unless release() disarms it first. Copying
 * is disabled; the move constructor is available when EF is nothrow-move
 * constructible or copy constructible and leaves the source inactive.
 *
 * @note If storing the exit function throws, the constructor calls f() before
 *       rethrowing (P0052R10 [scopeguard.exit]).
 */
template <class EF>
class scope_exit : public scope_detail::scope_guard_base<EF, scope_detail::scope_exit_kind::always>
{
  using base = scope_detail::scope_guard_base<EF, scope_detail::scope_exit_kind::always>;

public:
  using base::base;
};

template <class EF>
scope_exit(EF) -> scope_exit<EF>;

/**
 * @brief Scope guard that invokes its exit function only on exception unwind.
 *
 * Records uncaught_exceptions() at construction and compares it again at
 * destruction; the exit function is called only when an exception is
 * propagating. The destructor is unconditionally noexcept, so a throwing exit
 * function terminates.
 *
 * @note If storing the exit function throws, the constructor calls f() before
 *       rethrowing (P0052R10 [scopeguard.exit]).
 */
template <class EF>
class scope_fail : public scope_detail::scope_guard_base<EF, scope_detail::scope_exit_kind::on_fail>
{
  using base = scope_detail::scope_guard_base<EF, scope_detail::scope_exit_kind::on_fail>;

public:
  using base::base;
};

template <class EF>
scope_fail(EF) -> scope_fail<EF>;

/**
 * @brief Scope guard that invokes its exit function only on normal scope exit.
 *
 * Records uncaught_exceptions() at construction and calls the exit function iff
 * no new exception is propagating. Unlike the other guards, the destructor is
 * conditionally noexcept and an exit function may throw when no exception is
 * being unwound.
 *
 * @note If storing the exit function throws, f() is not called (P0052R10
 *       [scopeguard.exit]).
 */
template <class EF>
class scope_success : public scope_detail::scope_guard_base<EF, scope_detail::scope_exit_kind::on_success>
{
  using base = scope_detail::scope_guard_base<EF, scope_detail::scope_exit_kind::on_success>;

public:
  using base::base;
};

template <class EF>
scope_success(EF) -> scope_success<EF>;

/**
 * @brief RAII wrapper owning one resource handle together with its deleter.
 *
 * R is either an object type or an lvalue reference; references are stored as
 * reference_wrapper so that the wrapper remains assignable. On destruction,
 * reset(), or move assignment the deleter is invoked with the owned handle
 * unless release() disarmed ownership. Copying is disabled; moving transfers
 * ownership and leaves the source disarmed.
 *
 * D must be a function object type for which d(r) is well-formed and which is
 * either copy constructible or nothrow move constructible.
 */
template <class R, class D>
class unique_resource
{
  struct nothrow_move_tag {};
  struct copy_move_tag {};

  friend struct scope_detail::unique_resource_access;

  template <class Resource>
  friend class scope_detail::move_cleanup_guard;

  using R1 = std::conditional_t<std::is_reference_v<R>, std::reference_wrapper<std::remove_reference_t<R>>, R>;

public:
  using resource_type = R;
  using deleter_type  = D;
  
  template <class RR, class DD>
  requires (std::is_constructible_v<R1, RR> &&
            std::is_constructible_v<D, DD> &&
            (std::is_nothrow_constructible_v<R1, RR> || std::is_constructible_v<R1, RR &>) &&
            (std::is_nothrow_constructible_v<D, DD> || std::is_constructible_v<D, DD &>))
  unique_resource(RR &&r, DD &&d)
      noexcept((std::is_nothrow_constructible_v<R1, RR> || std::is_nothrow_constructible_v<R1, RR &>) &&
               (std::is_nothrow_constructible_v<D, DD> || std::is_nothrow_constructible_v<D, DD &>))
      : unique_resource { scope_detail::transfer_tag_t {}, std::forward<RR>(r), std::forward<DD>(d), true }
  {
  }

  unique_resource()
  requires (std::is_default_constructible_v<R> && std::is_default_constructible_v<D>)
      : resource_ {}
      , deleter_ {}
      , execute_on_reset_ { false }
  {
  }

  unique_resource(unique_resource const &)             = delete;
  unique_resource &operator= (unique_resource const &) = delete;

  unique_resource(unique_resource &&rhs)
      noexcept(std::is_nothrow_move_constructible_v<R1> && std::is_nothrow_move_constructible_v<D>)
      : unique_resource { std::conditional_t<std::is_nothrow_move_constructible_v<R1>, nothrow_move_tag, copy_move_tag> {},
                          std::move(rhs) }
  {
  }

  unique_resource &operator= (unique_resource &&rhs)
      noexcept(std::is_nothrow_move_assignable_v<R1> && std::is_nothrow_move_assignable_v<D>)
  {
    if (this == std::addressof(rhs)) return *this;

    reset();
    if constexpr (std::is_nothrow_move_assignable_v<R1>) {
      if constexpr (std::is_nothrow_move_assignable_v<D>) {
        resource_.get_raw() = std::move(rhs.resource_.get_raw());
        deleter_.get()      = std::move(rhs.deleter_.get());
      } else {
        deleter_.get()      = rhs.deleter_.get();
        resource_.get_raw() = std::move(rhs.resource_.get_raw());
      }
    } else {
      if constexpr (std::is_nothrow_move_assignable_v<D>) {
        resource_.get_raw() = rhs.resource_.get_raw();
        deleter_.get()      = std::move(rhs.deleter_.get());
      } else {
        resource_.get_raw() = rhs.resource_.get_raw();
        deleter_.get()      = rhs.deleter_.get();
      }
    }
    execute_on_reset_ = std::exchange(rhs.execute_on_reset_, false);
    return *this;
  }

  ~unique_resource() { reset(); }

  void reset() noexcept
  {
    if (execute_on_reset_) {
      execute_on_reset_ = false;
      deleter_.get()(resource_.get());
    }
  }

  /// @note The selected assignment into the stored resource must be well-formed
  ///       and deleter(r) must be well-formed; if the assignment throws,
  ///       deleter(r) is invoked (P0052R10 [scopeguard.uniqueres.members]).
  template <class RR>
  requires (std::is_nothrow_assignable_v<R1 &, RR> || std::is_assignable_v<R1 &, std::remove_reference_t<RR> const &>)
  void reset(RR &&r)
  {
    static_assert(std::is_invocable_v<D &, RR &>, "deleter(r) must be well-formed");

    reset();
    try {
      if constexpr (std::is_nothrow_assignable_v<R1 &, RR>) {
        resource_.get_raw() = std::forward<RR>(r);
      } else {
        resource_.get_raw() = std::as_const(r);
      }
    } catch (...) {
      deleter_.get()(r);
      throw;
    }
    execute_on_reset_ = true;
  }

  void release() noexcept { execute_on_reset_ = false; }

  /// @note stdex extension: true when destruction/reset will invoke the deleter.
  bool owns() const noexcept { return execute_on_reset_; }

  /// @note stdex extension: equivalent to owns().
  explicit operator bool() const noexcept { return execute_on_reset_; }

  R const &get() const noexcept { return resource_.get(); }

  std::add_lvalue_reference_t<std::remove_pointer_t<R>> operator* () const noexcept
  requires (std::is_pointer_v<R> && !std::is_void_v<std::remove_pointer_t<R>>)
  {
    return *get();
  }

  R operator->() const noexcept
  requires (std::is_pointer_v<R>)
  {
    return get();
  }

  D const &get_deleter() const noexcept { return deleter_.get(); }

  void swap(unique_resource &other) noexcept(std::is_nothrow_swappable_v<R1> && std::is_nothrow_swappable_v<D>)
  requires (std::is_swappable_v<R1> && std::is_swappable_v<D>)
  {
    using std::swap;
    swap(resource_.get_raw(), other.resource_.get_raw());
    swap(deleter_.get(), other.deleter_.get());
    swap(execute_on_reset_, other.execute_on_reset_);
  }

  friend void swap(unique_resource &lhs, unique_resource &rhs) noexcept(noexcept(lhs.swap(rhs)))
  requires (std::is_swappable_v<R1> && std::is_swappable_v<D>)
  {
    lhs.swap(rhs);
  }

private:
  template <class RR, class DD>
  unique_resource(scope_detail::transfer_tag_t, RR &&r, DD &&d, bool owns)
      noexcept((std::is_nothrow_constructible_v<R1, RR> || std::is_nothrow_constructible_v<R1, RR &>) &&
               (std::is_nothrow_constructible_v<D, DD> || std::is_nothrow_constructible_v<D, DD &>))
      : resource_ { std::forward<RR>(r), d, owns }
      , deleter_ { std::forward<DD>(d), resource_, owns }
      , execute_on_reset_ { owns }
  {
  }

  unique_resource(nothrow_move_tag, unique_resource &&rhs)
      : unique_resource { scope_detail::move_cleanup_guard<unique_resource>(rhs), std::move(rhs) }
  {
  }

  unique_resource(scope_detail::move_cleanup_guard<unique_resource> &&cleanup, unique_resource &&rhs)
      noexcept(std::is_nothrow_move_constructible_v<D>)
      : resource_ { scope_detail::transfer_tag_t {}, std::move(rhs.resource_.get_raw()) }
      , deleter_ { scope_detail::transfer_tag_t {},
                   static_cast<std::conditional_t<std::is_nothrow_move_constructible_v<D>, D &&, D &>>(rhs.deleter_.get()) }
      , execute_on_reset_ { rhs.execute_on_reset_ }
  {
    rhs.execute_on_reset_ = false;
    cleanup.dismiss();
  }

  unique_resource(copy_move_tag, unique_resource &&rhs)
      : resource_ { scope_detail::transfer_tag_t {}, rhs.resource_.get_raw() }
      , deleter_ { scope_detail::transfer_tag_t {},
                   static_cast<std::conditional_t<std::is_nothrow_move_constructible_v<D>, D &&, D &>>(rhs.deleter_.get()) }
      , execute_on_reset_ { rhs.execute_on_reset_ }
  {
    rhs.execute_on_reset_ = false;
  }

  scope_detail::resource_holder<R, R1> resource_;
  scope_detail::deleter_holder<D> deleter_;
  bool execute_on_reset_ { true };
};

template <class R, class D>
unique_resource(R, D) -> unique_resource<R, D>;

namespace scope_detail
{
struct unique_resource_access
{
  template <class R, class D, class RR, class DD>
  static unique_resource<R, D> make(RR &&r, DD &&d, bool owns)
  {
    return unique_resource<R, D>(transfer_tag_t {}, std::forward<RR>(r), std::forward<DD>(d), owns);
  }
};
} // namespace scope_detail

/**
 * @brief Creates a unique_resource that owns r only when r differs from invalid.
 *
 * The comparison r == invalid is evaluated before any resource is moved, so an
 * invalid handle never reaches the deleter, including when construction throws.
 */
template <class R, class D, class S = std::decay_t<R>>
unique_resource<std::decay_t<R>, std::decay_t<D>>
make_unique_resource_checked(R &&r, S const &invalid, D &&d)
    noexcept(std::is_nothrow_constructible_v<std::decay_t<R>, R> && std::is_nothrow_constructible_v<std::decay_t<D>, D>)
{
  bool const owns = !static_cast<bool>(r == invalid);
  return scope_detail::unique_resource_access::make<std::decay_t<R>, std::decay_t<D>>(std::forward<R>(r), std::forward<D>(d), owns);
}
} // namespace stdex
