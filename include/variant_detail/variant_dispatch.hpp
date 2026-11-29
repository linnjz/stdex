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
#include <cstddef>     // std::size_t
#include <type_traits> // std::conditional_t, std::is_const_v, std::remove_reference_t, std::common_reference_t
#include <utility>     // std::forward, std::move, std::index_sequence, std::make_index_sequence

namespace stdex
{
namespace variant_detail
{
/// C++20 backport of C++23 std::forward_like, so the engine compiles under a
/// C++20 baseline. Mirrors the standard's cv/value-category propagation: the
/// result carries the cv-qualification of T but the value category of U.
template <class T, class U>
constexpr auto &&forward_like(U &&x) noexcept
{
  using U_t               = std::remove_reference_t<U>;
  constexpr bool is_const = std::is_const_v<std::remove_reference_t<T>>;
  if constexpr (std::is_lvalue_reference_v<T &&>) {
    return static_cast<std::conditional_t<is_const, U_t const &, U_t &>>(x);
  } else {
    return static_cast<std::conditional_t<is_const, U_t const &&, U_t &&>>(std::move(x));
  }
}

/// Reachability marker usable inside constexpr functions on a C++20 baseline
/// (std::unreachable is C++23). Only ever invoked on a genuinely unreachable
/// path, so it is never evaluated during constant evaluation.
[[noreturn]] inline constexpr void unreachable() noexcept
{
#if defined(__cpp_lib_unreachable) && __cpp_lib_unreachable >= 202202L
  std::unreachable();
#elif defined(_MSC_VER)
  __assume(false);
#elif defined(__GNUC__)
  __builtin_unreachable();
#else
  assert(false);
#endif
}

#pragma push_macro("VD_CASE")
#pragma push_macro("VD_CASE2")
#pragma push_macro("VD_CASE4")
#pragma push_macro("VD_CASE8")
#pragma push_macro("VD_CASE16")
#pragma push_macro("VD_CASE32")
#pragma push_macro("VD_CASE64")
#pragma push_macro("VD_CASE128")
#pragma push_macro("VD_CASE256")

#undef VD_CASE
#undef VD_CASE2
#undef VD_CASE4
#undef VD_CASE8
#undef VD_CASE16
#undef VD_CASE32
#undef VD_CASE64
#undef VD_CASE128
#undef VD_CASE256
/// Dispatches f over the active index of a storage-like `self` (one exposing
/// `index()` returning [0, N), or N when valueless). Two implementations,
/// mirroring MSVC STL's `_Variant_raw_visit1` strategy:
///   - a macro-stamped switch of 4..256 cases for N <= 256 (a jump table offline,
///     cheaper than an indirect call through a constexpr table);
///   - a function-pointer table (with a disengaged sentinel slot) for larger N.
/// Both stay usable during constant evaluation, since calling a constexpr
/// function through a function pointer is a constant expression.
#define VD_CASE(n)                                                           \
  case (n) :                                                                 \
    if constexpr ((n) < N) {                                                 \
      return static_cast<R>(f(std::integral_constant<std::size_t, (n)> {})); \
    } else {                                                                 \
      unreachable();                                                         \
    }

#define VD_CASE2(n)   VD_CASE(n) VD_CASE(n + 1)
#define VD_CASE4(n)   VD_CASE2(n) VD_CASE2(n + 2)
#define VD_CASE8(n)   VD_CASE4(n) VD_CASE4(n + 4)
#define VD_CASE16(n)  VD_CASE8(n) VD_CASE8(n + 8)
#define VD_CASE32(n)  VD_CASE16(n) VD_CASE16(n + 16)
#define VD_CASE64(n)  VD_CASE32(n) VD_CASE32(n + 32)
#define VD_CASE128(n) VD_CASE64(n) VD_CASE64(n + 64)
#define VD_CASE256(n) VD_CASE128(n) VD_CASE128(n + 128)

template <std::size_t Stamped, std::size_t N, class R, class Self, class F>
constexpr R at_index_switch(Self &&self, F &&f)
{
  if constexpr (Stamped == 4) {
    switch (self.index()) {
      VD_CASE4(0)
    default : unreachable();
    }
  } else if constexpr (Stamped == 8) {
    switch (self.index()) {
      VD_CASE8(0)
    default : unreachable();
    }
  } else if constexpr (Stamped == 16) {
    switch (self.index()) {
      VD_CASE16(0)
    default : unreachable();
    }
  } else if constexpr (Stamped == 32) {
    switch (self.index()) {
      VD_CASE32(0)
    default : unreachable();
    }
  } else if constexpr (Stamped == 64) {
    switch (self.index()) {
      VD_CASE64(0)
    default : unreachable();
    }
  } else if constexpr (Stamped == 128) {
    switch (self.index()) {
      VD_CASE128(0)
    default : unreachable();
    }
  } else {
    switch (self.index()) {
      VD_CASE256(0)
    default : unreachable();
    }
  }
}

#pragma pop_macro("VD_CASE256")
#pragma pop_macro("VD_CASE128")
#pragma pop_macro("VD_CASE64")
#pragma pop_macro("VD_CASE32")
#pragma pop_macro("VD_CASE16")
#pragma pop_macro("VD_CASE8")
#pragma pop_macro("VD_CASE4")
#pragma pop_macro("VD_CASE2")
#pragma pop_macro("VD_CASE")

/// Calls f with the compile-time index I; the uniform table entry signature.
template <std::size_t I, class R, class Self, class F>
constexpr R at_dispatch(Self &&self, F &&f)
{
  (void) self;
  return static_cast<R>(f(std::integral_constant<std::size_t, I> {}));
}

/// Last table slot, never selected by valid callers (callers only reach
/// at_index when the storage holds a value); mirrors the I == N sentinel.
template <class R, class Self, class F>
[[noreturn]] constexpr R at_dispatch_disengaged(Self &&, F &&)
{
  unreachable();
}

template <std::size_t N, class R, class Self, class F>
constexpr R at_index_table(Self &&self, F &&f)
{
  return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
    using dispatch_fn = R (*)(Self &&, F &&);
    constexpr dispatch_fn table[N + 1] { &at_dispatch<Is, R, Self, F>..., &at_dispatch_disengaged<R, Self, F> };
    return table[self.index()](static_cast<Self &&>(self), static_cast<F &&>(f));
  }(std::make_index_sequence<N> {});
}

template <std::size_t N, class Self, class F>
constexpr decltype(auto) at_index(Self &&self, F &&f)
{
  assert(self.index() < N && "at_index: storage is valueless");
  return [&]<std::size_t... Is>(std::index_sequence<Is...>) -> decltype(auto) {
    using R = std::common_reference_t<decltype(f(std::integral_constant<std::size_t, Is> {}))...>;
    if constexpr (N <= 4) {
      return at_index_switch<4, N, R>(self, f);
    } else if constexpr (N <= 8) {
      return at_index_switch<8, N, R>(self, f);
    } else if constexpr (N <= 16) {
      return at_index_switch<16, N, R>(self, f);
    } else if constexpr (N <= 32) {
      return at_index_switch<32, N, R>(self, f);
    } else if constexpr (N <= 64) {
      return at_index_switch<64, N, R>(self, f);
    } else if constexpr (N <= 128) {
      return at_index_switch<128, N, R>(self, f);
    } else if constexpr (N <= 256) {
      return at_index_switch<256, N, R>(self, f);
    } else {
      return at_index_table<N, R>(self, f);
    }
  }(std::make_index_sequence<N> {});
}

/// Cartesian visit (std::visit alignment). Mirrors libc++/MSVC: a single
/// variant dispatches via at_index<size()>; two variants flatten their N*M
/// product into one stamped switch when it fits, otherwise nest; three or more
/// dispatch the leading variant and recurse. Callers must have ruled out
/// valueless states first (std::visit throws bad_variant_access before here).
inline constexpr std::size_t kVdFlatLimit = 256;

/// Proxy whose index() returns the flattened pair index I*NB + J.
struct flat_self
{
  std::size_t flat;

  constexpr std::size_t index() const noexcept { return flat; }
};

template <class A, class B, class Visitor>
constexpr decltype(auto) visit_2(Visitor &&vis, A &&a, B &&b)
{
  constexpr std::size_t NA = std::remove_cvref_t<A>::size();
  constexpr std::size_t NB = std::remove_cvref_t<B>::size();
  constexpr std::size_t K  = NA * NB;
  if constexpr (K <= kVdFlatLimit) {
    return at_index<K>(flat_self { static_cast<std::size_t>(a.index()) * NB + static_cast<std::size_t>(b.index()) }, [&]<std::size_t n>(std::integral_constant<std::size_t, n>) -> decltype(auto) {
      return vis(::stdex::variant_detail::forward_like<A>(a).template get<n / NB>(), ::stdex::variant_detail::forward_like<B>(b).template get<n % NB>());
    });
  } else {
    return at_index<NA>(a, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) -> decltype(auto) {
      return at_index<NB>(b, [&]<std::size_t J>(std::integral_constant<std::size_t, J>) -> decltype(auto) {
        return vis(::stdex::variant_detail::forward_like<A>(a).template get<I>(), ::stdex::variant_detail::forward_like<B>(b).template get<J>());
      });
    });
  }
}

/// Base case: a single variant.
template <class V, class Visitor>
constexpr decltype(auto) visit_impl(Visitor &&vis, V &&v)
{
  using VV = std::remove_cvref_t<V>;
  return at_index<VV::size()>(v, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) -> decltype(auto) {
    return vis(::stdex::variant_detail::forward_like<V>(v).template get<I>());
  });
}

/// Two or more variants: two use the Cartesian fast path; three or more dispatch
/// the leading variant and recurse with a wrapped visitor.
template <class V, class W, class... Rest, class Visitor>
constexpr decltype(auto) visit_impl(Visitor &&vis, V &&v, W &&w, Rest &&...rest)
{
  if constexpr (sizeof...(Rest) == 0) {
    return visit_2(vis, v, w);
  } else {
    using VV = std::remove_cvref_t<V>;
    return at_index<VV::size()>(v, [&]<std::size_t I>(std::integral_constant<std::size_t, I>) -> decltype(auto) {
      return visit_impl([&](auto &&...vals) -> decltype(auto) {
        return vis(::stdex::variant_detail::forward_like<V>(v).template get<I>(), std::forward<decltype(vals)>(vals)...);
      }, w, rest...);
    });
  }
}
} // namespace variant_detail
} // namespace stdex
