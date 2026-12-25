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
#include <utility>     // std::move

namespace stdex
{
template <class T>
inline constexpr std::size_t insertion_sort_threshold = sizeof(T) <= 8 ? 32 : 16;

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
  if (first == last) [[unlikely]] return;

  using value_type = std::iter_value_t<BiIter>;
  for (auto current = std::next(first); current != last; ++current) {
    value_type value = std::move(*current);
    auto hole        = current;
    auto prev        = hole;
    while (prev != first && comp(value, *std::prev(prev))) {
      --prev;
      *hole = std::move(*prev);
      hole  = prev;
    }
    *hole = std::move(value);
  }
}
} // namespace stdex
