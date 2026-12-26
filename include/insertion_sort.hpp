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

#include <algorithm>   // std::ranges::move_backward
#include <cstddef>     // std::size_t
#include <functional>  // std::ranges::less
#include <iterator>    // std::bidirectional_iterator, std::indirect_strict_weak_order,
                       // std::iter_value_t, std::next, std::prev, std::ranges::iter_move
#include <type_traits> // std::is_trivially_copyable_v, std::is_nothrow_move_constructible_v,
                       // std::is_nothrow_move_assignable_v
#include <utility>     // std::move

namespace stdex
{
namespace insertion_sort_detail
{
/// @brief Compile-time lookup used by insertion_sort_threshold.
///
/// @details
/// Thresholds come from a cost model plus measurements over element sizes,
/// array lengths and input distributions: moving a trivially copyable
/// element costs about sizeof(T) bytes, so the threshold falls as the
/// element grows; an element with a non-trivial move cannot be assumed to
/// be a plain byte copy and gets a conservative threshold.
template <class T>
constexpr std::size_t insertion_sort_threshold_value() noexcept
{
  if constexpr (!std::is_trivially_copyable_v<T>) {
    if constexpr (std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>) {
      return 16;
    } else {
      return 8;
    }
  } else if constexpr (sizeof(T) <= 8) {
    return 32;
  } else if constexpr (sizeof(T) <= 24) {
    return 24;
  } else if constexpr (sizeof(T) <= 64) {
    return 16;
  } else {
    return 8;
  }
}
} // namespace insertion_sort_detail

/**
 * @brief Threshold below which insertion sort is preferred.
 *
 * @details
 * Compile-time heuristic threshold derived from the element's move cost:
 * trivially copyable elements (move cost grows with sizeof(T)) use a
 * size-graded threshold (32 for <= 8 bytes, 24 for <= 24, 16 for <= 64,
 * 8 above); non-trivial movable elements get the conservative 16, or 8
 * when their move is not noexcept. The values are the plateau centers
 * measured with insertion_sort against the surrounding sort on arrays of
 * 8..64 elements and all common input distributions.
 */
template <class T>
inline constexpr std::size_t insertion_sort_threshold = insertion_sort_detail::insertion_sort_threshold_value<T>();

/**
 * @brief Insertion sort over a bidirectional iterator range `[first, last)`.
 *
 * @details
 * An in-place, stable insertion sort. If the last element compares less
 * than the first, the leading strictly descending run is scanned and
 * reversed in place; the rest is then handled by the regular insertion
 * pass, so a fully reverse-sorted range is linear. An already-sorted
 * range only pays one comparison per element. In the main loop each
 * element is moved into its position in the already-sorted prefix: an
 * element that belongs at the front shifts the whole prefix with
 * `std::ranges::move_backward` (or an iterator loop for proxy
 * references), while the others fill the hole left by an ordinary shift.
 *
 * @tparam BiIter  Bidirectional iterator type.
 * @tparam Compare Strict weak ordering callable (default: `std::ranges::less`).
 * @param first    Inclusive start of the range.
 * @param last     Exclusive end of the range.
 * @param comp     Comparison functor returning `true` when the first argument
 *                 is ordered before the second.
 */
template <
    std::bidirectional_iterator BiIter,
    std::indirect_strict_weak_order<BiIter> Compare = std::ranges::less>
constexpr void insertion_sort(BiIter first, BiIter last, Compare comp = {})
{
  using value_type = std::iter_value_t<BiIter>;

  constexpr bool is_proxy_iterator =
      !std::is_reference_v<std::iter_reference_t<BiIter>> ||
      !std::is_same_v<std::remove_cvref_t<std::iter_reference_t<BiIter>>, std::iter_value_t<BiIter>>;

  if (first == last) return;

  BiIter current { std::next(first) };
  if (current == last) return;

  BiIter prev { first };
  if (BiIter tail { std::prev(last) }; comp(*tail, *first)) {
    for (; current != last && comp(*current, *prev); prev = current, ++current);

    if constexpr (!is_proxy_iterator) {
      std::ranges::reverse(first, current);
    } else {
      for (BiIter a = first, b = current; a != b && a != --b;) {
        std::ranges::iter_swap(a, b);
        ++a;
      }
    }
    if (current == last) return;
  }

  for (; current != last; prev = current, ++current) {
    if (!comp(*current, *prev)) continue;
    value_type value { std::ranges::iter_move(current) };
    if (comp(value, *first)) {
      if constexpr (!is_proxy_iterator) {
        std::ranges::move_backward(first, current, std::next(current));
      } else {
        for (BiIter dest = current; dest != first;) {
          BiIter source { std::prev(dest) };
          *dest = std::ranges::iter_move(source);
          dest  = source;
        }
      }
      *first = std::move(value);
      continue;
    }

    BiIter hole { current };
    do {
      *hole = std::ranges::iter_move(prev);
      hole  = prev;
    } while (comp(value, *--prev));
    *hole = std::move(value);
  }
}
} // namespace stdex
