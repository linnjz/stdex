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
 * Sorts the elements in `[first, last)` in ascending order according
 * to `comp` using the classic insertion sort algorithm. Each element
 * is moved into its correct position relative to the already-sorted
 * prefix.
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
requires std::sortable<BiIter, Compare>
constexpr void insertion_sort(BiIter first, BiIter last, Compare comp = {})
{
  if (first == last) return;

  for (auto current = std::next(first); current != last; ++current) {
    auto prev = std::prev(current);
    if (!comp(*current, *prev)) continue;

    std::iter_value_t<BiIter> value = std::ranges::iter_move(current);
    auto hole { current };
    do {
      *hole = std::ranges::iter_move(prev);
      hole  = prev;
    } while (hole != first && (--prev, comp(value, *prev)));
    *hole = std::move(value);
  }
}

/**
 * @brief Insertion sort over a bidirectional iterator range `[first, last)`
 *        using a sentinel element.
 *
 * @details
 * Same algorithm as `insertion_sort`, but the inner loop omits the
 * boundary comparison against `first`. Dropping that check saves one
 * comparison per inner-loop iteration and can be measurably faster
 * for small ranges.
 *
 * @warning
 * **Caller precondition:** `first - 1` must be a valid iterator
 * (the element immediately before `first` must exist) and its value
 * must not be greater than any element in `[first, last)` according
 * to `comp`. The sentinel acts as a lower bound that stops the inner
 * loop, so violating this precondition reads out of bounds and is
 * undefined behavior.
 *
 * @pre The caller guarantees that `first - 1` exists and compares not greater
 *      than every element in `[first, last)`.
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
constexpr void insertion_sort_unguarded(BiIter first, BiIter last, Compare comp = {})
{
  if (first == last) return;

  for (auto current = std::next(first); current != last; ++current) {
    auto prev = std::prev(current);
    if (!comp(*current, *prev)) continue;

    std::iter_value_t<BiIter> value = std::move(*current);
    auto hole { current };
    do {
      *hole = std::move(*prev);
      hole  = prev;
      --prev;
    } while (comp(value, *prev));
    *hole = std::move(value);
  }
}
} // namespace stdex
