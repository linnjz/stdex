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

#include <compare> // std::compare_three_way_result_t, std::weak_ordering
#include <utility> // std::declval

namespace stdex::containers_detail
{
/// @brief `synth-three-way`: `<=>` when available, otherwise a synthesized
/// `weak_ordering` from `<`.
///
/// This is the rule the standard algorithms use, and the one `std::vector` and
/// `std::inplace_vector` follow.
struct synth_three_way_fn
{
  template <class T, class U>
  requires requires (T const &lhs, U const &rhs) { lhs <=> rhs; }
  constexpr std::compare_three_way_result_t<T, U> operator() (T const &lhs, U const &rhs) const
  {
    return lhs <=> rhs;
  }

  template <class T, class U>
  requires (!requires (T const &lhs, U const &rhs) { lhs <=> rhs; }) &&
           requires (T const &lhs, U const &rhs) { lhs < rhs; rhs < lhs; }
  constexpr std::weak_ordering operator() (T const &lhs, U const &rhs) const
  {
    if (lhs < rhs) return std::weak_ordering::less;
    if (rhs < lhs) return std::weak_ordering::greater;
    return std::weak_ordering::equivalent;
  }
};

inline constexpr synth_three_way_fn synth_three_way {};

template <class T, class U = T>
using synth_three_way_result = decltype(synth_three_way(std::declval<T>(), std::declval<U>()));
} // namespace stdex::containers_detail
