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

#include <algorithm>   // std::adjacent_find, std::ranges::reverse
#include <bit>         // std::bit_width
#include <cassert>     // assert
#include <cstddef>     // std::ptrdiff_t, std::size_t
#include <functional>  // std::less
#include <iterator>    // std::iter_difference_t, std::iter_value_t, std::random_access_iterator,
                       // std::ranges::iter_move, std::ranges::iter_swap
#include <memory>      // std::addressof
#include <type_traits> // std::is_reference_v
#include <utility>     // std::move, std::pair

#include "heap_algorithms.hpp"
#include "insertion_sort.hpp"

namespace stdex
{
namespace sort_detail
{
inline constexpr std::size_t kTukeyNintherThreshold { 128 };
inline constexpr std::size_t kBranchlessPartitionThreshold { 64 };

template <std::random_access_iterator RandIt, class Compare>
constexpr void compare_swap(RandIt a, RandIt b, Compare comp)
{
  if (comp(*b, *a)) std::ranges::iter_swap(a, b);
}

template <std::random_access_iterator RandIt, class Compare>
constexpr RandIt median_of_three(RandIt first, RandIt mid, RandIt last, Compare comp)
{
  compare_swap(first, mid, comp);
  compare_swap(mid, last, comp);
  compare_swap(first, mid, comp);
  return mid;
}

template <std::random_access_iterator RandIt, class Compare>
constexpr RandIt tukey_ninther(RandIt first, RandIt last, Compare comp)
{
  std::iter_difference_t<RandIt> const count    = last - first;
  std::iter_difference_t<RandIt> const mid      = count / 2;
  std::iter_difference_t<RandIt> const step     = (count + 1) / 8;
  std::iter_difference_t<RandIt> const two_step = step * 2;

  median_of_three(first, first + step, first + two_step, comp);
  median_of_three(first + mid - step, first + mid, first + mid + step, comp);
  median_of_three(last - two_step, last - step, last - 1, comp);

  return median_of_three(first + step, first + mid, last - step, comp);
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void sort_three_in_place(RandIt a, RandIt b, RandIt c, Compare comp)
{
  compare_swap(a, b, comp);
  compare_swap(b, c, comp);
  compare_swap(a, b, comp);
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void sort_four_in_place(RandIt a, RandIt b, RandIt c, RandIt d, Compare comp)
{
  sort_three_in_place(a, b, c, comp);
  if (comp(*d, *c)) {
    std::ranges::iter_swap(c, d);
    if (comp(*c, *b)) {
      std::ranges::iter_swap(b, c);
      if (comp(*b, *a)) std::ranges::iter_swap(a, b);
    }
  }
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void sort_five_in_place(RandIt a, RandIt b, RandIt c, RandIt d, RandIt e, Compare comp)
{
  sort_four_in_place(a, b, c, d, comp);
  if (comp(*e, *d)) {
    std::ranges::iter_swap(d, e);
    if (comp(*d, *c)) {
      std::ranges::iter_swap(c, d);
      if (comp(*c, *b)) {
        std::ranges::iter_swap(b, c);
        if (comp(*b, *a)) std::ranges::iter_swap(a, b);
      }
    }
  }
}

/// @brief Bounded insertion sort that reports whether it finished the range.
///
/// @details
/// Ranges of up to five elements are sorted exactly by the hand-written
/// networks above. Longer ranges run a bounded insertion sort that
/// gives up after moving eight elements: once eight moves have
/// happened the range is no longer a cheap cleanup candidate, so the
/// remaining work is handed back to the caller's real sort. Aborting
/// on the eighth move is what keeps this helper linear for the
/// already-mostly-sorted partitions that `ipnsort` produces.
///
/// @return `true` when the range is now fully sorted, `false` when the move
///         budget was exhausted before the range was finished.
template <std::random_access_iterator RandIt, class Compare>
constexpr bool insertion_sort_incomplete(RandIt first, RandIt last, Compare comp)
{
  auto const count = last - first;
  switch (count) {
  case 0 :
  case 1 :
    return true;
  case 2 :
    if (comp(*--last, *first)) std::ranges::iter_swap(first, last);
    return true;
  case 3 :
    sort_three_in_place(first, first + 1, last - 1, comp);
    return true;
  case 4 :
    sort_four_in_place(first, first + 1, first + 2, last - 1, comp);
    return true;
  case 5 :
    sort_five_in_place(first, first + 1, first + 2, first + 3, last - 1, comp);
    return true;
  }

  auto j = first + 2;
  sort_three_in_place(first, first + 1, j, comp);
  unsigned moved_count = 0;
  for (auto i = j + 1; i != last; ++i) {
    if (comp(*i, *j)) {
      // Shift the out-of-order element left, keeping `j` pointing at the gap.
      std::iter_value_t<RandIt> value { std::ranges::iter_move(i) };
      auto k = j;
      j      = i;
      do {
        *j = std::ranges::iter_move(k);
        j  = k;
      } while (j != first && comp(value, *--k));
      *j = std::move(value);
      // Budget exhausted: bail out and let the caller keep sorting.
      if (++moved_count == 8) [[unlikely]] return ++i == last;
    }
    j = i;
  }
  return true;
}

template <std::random_access_iterator RandIt, class Compare>
constexpr auto find_monotonic_run(RandIt first, RandIt last, Compare comp)
    -> std::pair<RandIt, bool>
{
  assert(last - first > 1 && "find_monotonic_run requires the range to contain at least 2 elements");
  bool const is_descending = comp(first[1], first[0]);

  auto const boundary_point = is_descending
                                ? std::adjacent_find(first + 1, last, [&](auto const &left, auto const &right) { return !comp(right, left); })
                                : std::adjacent_find(first + 1, last, [&](auto const &left, auto const &right) { return comp(right, left); });

  return { boundary_point, is_descending };
}

template <class RandIt, class T>
struct partition_gap_guard
{
  RandIt const *position = nullptr; ///< Local gap iterator; null once restored or unused.
  T *value = nullptr;               ///< The value that was moved out of `**position`.

  constexpr ~partition_gap_guard()
  {
    if (position != nullptr) [[unlikely]] *(*position) = std::move(*value);
  }
};

/// @brief Partitions `[first, last)` around `*pivot` using a branchy Hoare
///        scheme with a single parked gap element.
///
/// @details
/// Classic two-pointer Hoare partition: `left_index` advances over
/// elements `< pivot` and `right_index` retreats over elements
/// `>= pivot`; the two are then swapped. Unlike the textbook version,
/// one slot is always kept free as a move buffer (`gap_value` /
/// `gap_it`) so that each swap is one move instead of three.
///
/// The pivot element itself is not part of this range; the caller
/// owns it and places the pivot afterwards. This is why the pivot is
/// addressed by iterator and its element is never moved: the slot it
/// refers to stays stable even while the range churns beneath it. A
/// proxy reference cannot be addressed with a raw pointer, so using
/// the iterator keeps this path uniform for plain, fancy, and proxy
/// iterators without copying the pivot value.
///
/// @param first  Inclusive start of the range to partition.
/// @param last   Exclusive end of the range to partition.
/// @param pivot  Iterator to the pivot value; must point outside `[first, last)`.
/// @param comp   Strict weak ordering callable.
///
/// @return The number of elements `< *pivot`, and whether the range turned out
///         to already be partitioned (no element moved), which lets the caller
///         skip work on a nearly sorted input.
template <std::random_access_iterator RandIt, class Compare>
constexpr auto partition_hoare_branchy_cyclic_without_pivot(RandIt first, RandIt last, RandIt pivot, Compare comp)
    -> std::pair<std::size_t, bool>
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  difference_type const count = last - first;
  if (count == 0) [[unlikely]] return { 0, true };

  difference_type left_index = 0, right_index = count;
  while (left_index < right_index && comp(first[left_index], *pivot)) ++left_index;
  do {
    --right_index;
  } while (left_index < right_index && !comp(first[right_index], *pivot));

  // No swap needed: the range is already partitioned and no value was moved.
  if (left_index >= right_index) [[unlikely]] return { static_cast<std::size_t>(left_index), true };

  // Park the first left element once; the loop below then only rotates through
  // the gap without a per-iteration engaged check.
  value_type gap_value = std::ranges::iter_move(first + left_index);
  RandIt gap_it        = first + right_index;
  partition_gap_guard<RandIt, value_type> guard { &gap_it, std::addressof(gap_value) };
  first[left_index] = std::ranges::iter_move(gap_it);
  ++left_index;

  while (true) {
    while (left_index < right_index && comp(first[left_index], *pivot)) ++left_index;
    do {
      --right_index;
    } while (left_index < right_index && !comp(first[right_index], *pivot));

    if (left_index >= right_index) [[unlikely]] break;

    // Park the left element in the free slot, then refill that slot with the
    // right element; the right slot becomes the new free slot next iteration.
    *gap_it = std::ranges::iter_move(first + left_index);
    RandIt const right_it = first + right_index;
    gap_it = right_it;
    first[left_index] = std::ranges::iter_move(right_it);
    ++left_index;
  }

  // Write the parked element back into the gap.
  *gap_it        = std::move(gap_value);
  guard.position = nullptr;
  return { static_cast<std::size_t>(left_index), false };
}

template <std::random_access_iterator RandIt, class Compare>
constexpr auto partition_hoare_branchy_cyclic(RandIt first, RandIt last, Compare comp)
    -> std::pair<RandIt, bool>
{
  auto const count = last - first;
  if (count < 2) [[unlikely]] return { first, true };

  auto const [less_count, already_partitioned] = partition_hoare_branchy_cyclic_without_pivot(first + 1, last, first, comp);
  auto const pivot_position { first + static_cast<std::iter_difference_t<RandIt>>(less_count) };
  std::ranges::iter_swap(first, pivot_position);
  return { pivot_position, already_partitioned };
}

/// @brief Partitions `[first, last)` around `*pivot` branchlessly (Lomuto,
///        cyclic).
///
/// @details
/// The loop body has no data-dependent branch: every iteration moves
/// two elements and updates the running counts unconditionally, which
/// keeps the branch predictor out of the picture. `less_count` counts
/// elements `< *pivot` seen so far; `*gap_it` is the free slot that a
/// cyclic rotation keeps refilling.
///
/// `first[less_count]` is the next position an element `< pivot`
/// belongs in, so each iteration rotates the gap element through it.
/// The parked element lives in `gap_value`, and `partition_gap_guard`
/// guarantees it is written back even if `comp` throws.
///
/// `max_less_index` records the highest index that held an element
/// `< pivot`; if it equals the final count minus one, the range was
/// already partitioned and the caller can skip work.
///
/// @param first  Inclusive start of the range to partition.
/// @param last   Exclusive end of the range to partition.
/// @param pivot  Iterator to the pivot value; must point outside `[first, last)`.
/// @param comp   Strict weak ordering callable.
///
/// @return The number of elements `< *pivot`, and whether the range turned out
///         to already be partitioned.
template <std::random_access_iterator RandIt, class Compare>
constexpr auto partition_lomuto_branchless_cyclic_without_pivot(RandIt first, RandIt last, RandIt pivot, Compare comp)
    -> std::pair<std::size_t, bool>
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  difference_type const count = last - first;
  if (count == 0) [[unlikely]] return { 0, true };

  // Declare the gap iterator and parked value before the guard so the guard's
  // destructor can safely read both if the comparator or a move throws.
  RandIt gap_it        = first;
  value_type gap_value = std::ranges::iter_move(first);
  partition_gap_guard<RandIt, value_type> guard { &gap_it, std::addressof(gap_value) };

  difference_type less_count = 0, max_less_index = 0;
  for (difference_type right_index = 1; right_index < count; ++right_index) {
    RandIt const right_it = first + right_index;
    bool const right_is_less { comp(*right_it, *pivot) };
    RandIt const left_it = first + less_count;
    // Rotate: move the slot-`less_count` value into the gap, bring the scanned
    // value into slot `less_count`, then record `right_it` as the new gap.
    *gap_it = std::ranges::iter_move(left_it);
    *left_it = std::ranges::iter_move(right_it);
    gap_it   = right_it;
    less_count += static_cast<difference_type>(right_is_less);
    max_less_index = right_is_less ? right_index : max_less_index;
  }

  // Place the parked element: it is `< pivot` exactly when it lands at the
  // boundary `less_count`, so the count is bumped instead of branching.
  bool const gap_is_less { comp(gap_value, *pivot) };
  RandIt const left_it = first + less_count;
  *gap_it        = std::ranges::iter_move(left_it);
  *left_it       = std::move(gap_value);
  guard.position = nullptr;
  less_count += static_cast<difference_type>(gap_is_less);
  return { static_cast<std::size_t>(less_count), less_count == 0 || max_less_index == less_count - 1 };
}

template <std::random_access_iterator RandIt, class Compare>
constexpr std::pair<RandIt, bool> partition_lomuto_branchless_cyclic(RandIt first, RandIt last, Compare comp)
{
  auto const count = last - first;
  if (count < 2) [[unlikely]] return { first, true };

  auto const [less_count, already_partitioned] = partition_lomuto_branchless_cyclic_without_pivot(first + 1, last, first, comp);
  auto const pivot_position { first + static_cast<std::iter_difference_t<RandIt>>(less_count) };
  std::ranges::iter_swap(first, pivot_position);
  return { pivot_position, already_partitioned };
}

template <std::random_access_iterator RandIt, class Compare>
constexpr std::pair<RandIt, bool> partition_pivot(RandIt first, RandIt last, Compare comp)
{
  if constexpr (sizeof(std::iter_value_t<RandIt>) <= kBranchlessPartitionThreshold) {
    return partition_lomuto_branchless_cyclic(first, last, comp);
  } else {
    return partition_hoare_branchy_cyclic(first, last, comp);
  }
}

template <std::random_access_iterator RandIt, class Compare>
requires std::sortable<RandIt, Compare>
constexpr void ipnsort(RandIt first, RandIt last, Compare comp,
                       int recursion_limit,
                       bool has_sentinel = false,
                       bool has_ancestor_pivot = false)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  auto size = static_cast<difference_type>(last - first);
  while (true) {
    if (static_cast<std::size_t>(size) <= insertion_sort_threshold<value_type>) {
      if (has_sentinel) [[likely]] {
        insertion_sort_unguarded(first, last, comp);
      } else {
        insertion_sort(first, last, comp);
      }
      return;
    }

    if (recursion_limit == 0) [[unlikely]] {
      heap_sort(first, last, comp);
      return;
    }
    --recursion_limit;

    RandIt pivot = static_cast<std::size_t>(size) <= kTukeyNintherThreshold
                     ? median_of_three(first, first + (size / 2), last - 1, comp)
                     : tukey_ninther(first, last, comp);
    if (has_ancestor_pivot) [[likely]] {
      // The ancestor pivot is always the element immediately before `first`
      // (every path that sets the flag advances `first` past that pivot), so
      // only its existence needs a bit of state. If the new pivot compares
      // equivalent to it, partition once with the reversed comparator: the
      // left block (elements equivalent to the pivot, including the pivot
      // itself) is final, so the search can continue in the right part
      // (> pivot) without recursing.
      if (!comp(*(first - 1), *pivot)) {
        std::ranges::iter_swap(first, pivot);
        auto const pivot_after_partition = partition_pivot(first, last, [&](auto &&left, auto &&right) {
          return !comp(right, left);
        }).first;
        auto const less_count = static_cast<std::size_t>(pivot_after_partition - first);
        first += static_cast<std::ptrdiff_t>(less_count + 1);
        size -= less_count + 1;
        has_ancestor_pivot = false;
        has_sentinel       = true;
        continue;
      }
    }
    std::ranges::iter_swap(first, pivot);
    auto const [pivot_after_partition, already_partitioned] = partition_pivot(first, last, comp);
    auto const less_count { static_cast<std::size_t>(pivot_after_partition - first) };

    // A partition that moved nothing means the slice was already partitioned
    // around the pivot: try to finish both sides with insertion sort and only
    // recurse where that cheap pass gave up. This is the adaptive path for
    // nearly sorted inputs.
    if (already_partitioned) [[unlikely]] {
      bool const left_sorted  = insertion_sort_incomplete(first, pivot_after_partition, comp);
      bool const right_sorted = insertion_sort_incomplete(pivot_after_partition + 1, last, comp);
      if (left_sorted && right_sorted) return;
      if (left_sorted) {
        // Left half done: recurse into the right half, keeping the pivot as
        // the sentinel/ancestor bound for it.
        first = pivot_after_partition + 1;
        size -= less_count + 1;
        has_ancestor_pivot = true;
        has_sentinel       = true;
        continue;
      }
      if (right_sorted) {
        // Right half done: keep sorting the left half in this loop.
        last = pivot_after_partition;
        size = static_cast<difference_type>(less_count);
        continue;
      }
    }

    // The left interval with less_count <= 1 is already sorted,
    // skipping recursion and moving on to the threshold check call.
    if (less_count > 1) [[likely]] {
      ipnsort(first, pivot_after_partition, comp, recursion_limit, has_sentinel, has_ancestor_pivot);
    }

    // Recurse only into the left side; continue the loop on the right, which
    // bounds stack depth by the recursion rather than the range length.
    first = pivot_after_partition + 1;
    size -= less_count + 1;
    has_ancestor_pivot = true;
    has_sentinel       = true;
  }
}
} // namespace sort_detail

/**
 * @brief Sorts `[first, last)` in ascending order.
 *
 * @details
 * Pattern-defeating quicksort. Trivial and small ranges are handled by
 * insertion sort, an already sorted (or monotonically descending)
 * range is detected and returned (or reversed) without a full sort,
 * and everything else goes through `sort_detail::ipnsort` with a depth
 * budget of `2 * log2(n)` that degrades to heap sort rather than
 * quadratic behavior on adversarial inputs.
 *
 * Element movement goes through `std::ranges::iter_move` and
 * `std::ranges::iter_swap`, and the pivot is addressed by iterator rather
 * than by pointer. Proxy references (such as `std::vector<bool>::reference`)
 * and fancy iterators therefore work without flattening elements into
 * extra copies.
 *
 * @tparam RandIt  Random-access iterator type.
 * @tparam Compare Strict weak ordering callable (default: `std::less<>`).
 * @param first    Inclusive start of the range.
 * @param last     Exclusive end of the range.
 * @param comp     Comparison functor returning `true` when the first argument
 *                 is ordered before the second.
 */
template <std::random_access_iterator RandIt, class Compare = std::less<>>
requires std::sortable<RandIt, Compare>
constexpr void sort(RandIt first, RandIt last, Compare comp = {})
{
  auto const size = static_cast<std::size_t>(last - first);
  if (size <= insertion_sort_threshold<std::iter_value_t<RandIt>>) {
    insertion_sort(first, last, comp);
    return;
  }
  if (auto const [boundary_point, is_descending] = sort_detail::find_monotonic_run(first, last, comp);
      boundary_point == last) {
    if (is_descending) std::ranges::reverse(first, last);
    return;
  }
  sort_detail::ipnsort(first, last, comp, 2 * (std::bit_width(size) - 1));
}

template <std::random_access_iterator RandIt, class Compare = std::less<>>
requires std::sortable<RandIt, Compare>
void parallel_sort(RandIt first, RandIt last, Compare comp = {})
{
  static_assert(std::is_reference_v<std::iter_reference_t<RandIt>>,
                "Proxy references (like std::vector<bool>) cannot safely "
                "be written in parallel through their bit-packed words.");
  sort(first, last, std::move(comp));
}
} // namespace stdex
