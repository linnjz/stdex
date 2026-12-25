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

#include <algorithm>   // std::is_sorted, std, std::ranges::reverse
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
inline constexpr std::size_t kBlockPartitionSize { 64 };

inline constexpr std::size_t kNearlySortedSampleCount { 256 };
inline constexpr std::size_t kNearlySortedExactDescentDivisor { 8 };
inline constexpr std::size_t kNearlySortedSampleDescentDivisor { 4 };

template <std::random_access_iterator RandIt, class Compare>
constexpr RandIt median_of_three(RandIt first, RandIt mid, RandIt last, Compare comp)
{
  if (comp(*mid, *first)) std::ranges::iter_swap(first, mid);
  if (comp(*last, *mid)) std::ranges::iter_swap(mid, last);
  if (comp(*mid, *first)) std::ranges::iter_swap(first, mid);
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
  if (comp(*b, *a)) std::ranges::iter_swap(a, b);
  if (comp(*c, *b)) std::ranges::iter_swap(b, c);
  if (comp(*b, *a)) std::ranges::iter_swap(a, b);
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
  auto const ascending_end = std::is_sorted_until(first, last, comp);
  if (ascending_end == last) return { last, false };

  using value_type = std::iter_value_t<RandIt>;
  // is_sorted_until proved [first, ascending_end) is nondecreasing. A
  // nonincreasing range can only continue from there if that whole prefix is
  // equivalent; for a nondecreasing prefix that reduces to comparing its ends.
  bool const prefix_equivalent = !comp(*first, *(ascending_end - 1)) && !comp(*(ascending_end - 1), *first);
  if (!prefix_equivalent) return { ascending_end, false };

  constexpr bool is_default_less     = std::is_same_v<Compare, std::less<>> ||
                                       std::is_same_v<Compare, std::less<value_type>> ||
                                       std::is_same_v<Compare, std::ranges::less>;
  constexpr bool has_builtin_greater = std::is_arithmetic_v<value_type> || std::is_pointer_v<value_type>;
  if constexpr (is_default_less && has_builtin_greater) {
    // std::greater is one of the comparators (like MSVC) whose is_sorted path vectorizes.
    if (std::is_sorted(ascending_end, last, std::greater<> {})) return { last, true };
  } else {
    auto const reversed = [&](auto const &left, auto const &right) { return comp(right, left); };
    if (std::is_sorted(ascending_end, last, reversed)) return { last, true };
  }
  return { ascending_end, false };
}


/// @brief Counts adjacent pairs where the next element compares before the previous one.
template <std::random_access_iterator RandIt, class Compare>
constexpr std::size_t count_adjacent_descents(RandIt first, RandIt last, Compare comp)
{
  std::size_t count = 0;
  for (auto it = first + 1; it != last; ++it) {
    count += static_cast<std::size_t>(comp(*it, *(it - 1)));
  }
  return count;
}

/// @brief Samples whether `[first, last)` is dominated by an already sorted order.
///
/// @details
/// A full disorder count would add a linear pass to every random sort, so large
/// ranges sample kNearlySortedSampleCount evenly spaced adjacent pairs. Both
/// thresholds are empirical, not statistical bounds: exact counting (n <= 256)
/// accepts at most 1/8 adjacent descents, sampling at most 1/4. Measured descent
/// rates are ~1% (Partial99), ~9.5% (Partial90), ~37.5% (Partial50) and ~50%
/// (random). A wrong answer only picks a different partition policy, never
/// changes the sort result.
template <std::random_access_iterator RandIt, class Compare>
constexpr bool is_likely_nearly_sorted(RandIt first, RandIt last, Compare comp)
{
  using difference_type       = std::iter_difference_t<RandIt>;
  difference_type const count = last - first;
  if (count <= static_cast<difference_type>(kNearlySortedSampleCount)) {
    return count_adjacent_descents(first, last, comp) * kNearlySortedExactDescentDivisor <= static_cast<std::size_t>(count);
  }

  std::size_t descents = 0;
  for (std::size_t sample = 0; sample < kNearlySortedSampleCount; ++sample) {
    auto const i = 1 + static_cast<difference_type>((static_cast<std::size_t>(count) - 1) * sample / kNearlySortedSampleCount);
    descents += static_cast<std::size_t>(comp(first[i], first[i - 1]));
  }
  return descents * kNearlySortedSampleDescentDivisor <= kNearlySortedSampleCount;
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
  // partition only moves elements, so trivial move operations (not a trivial
  // copy path) are what makes the branchless permutation cheap.
  if constexpr (std::is_trivially_move_constructible_v<std::iter_value_t<RandIt>>
                && std::is_trivially_move_assignable_v<std::iter_value_t<RandIt>>
                && std::is_trivially_destructible_v<std::iter_value_t<RandIt>>
                && sizeof(std::iter_value_t<RandIt>) <= kBranchlessPartitionThreshold) {
    return partition_lomuto_branchless_cyclic(first, last, comp);
  } else {
    return partition_hoare_branchy_cyclic(first, last, comp);
  }
}

template <std::random_access_iterator RandIt>
constexpr void swap_block_offsets(RandIt first, RandIt last, unsigned char const *offsets_l, unsigned char const *offsets_r, std::size_t num, bool use_swaps)
{
  if (use_swaps) {
    for (std::size_t i = 0; i < num; ++i) {
      std::ranges::iter_swap(first + offsets_l[i], last - offsets_r[i]);
    }
  } else if (num > 0) {
    auto l   = first + offsets_l[0];
    auto r   = last - offsets_r[0];
    auto tmp = std::ranges::iter_move(l);
    *l       = std::ranges::iter_move(r);
    for (std::size_t i = 1; i < num; ++i) {
      l  = first + offsets_l[i];
      *r = std::ranges::iter_move(l);
      r  = last - offsets_r[i];
      *l = std::ranges::iter_move(r);
    }
    *r = std::move(tmp);
  }
}

/// @brief BlockQuicksort partition (pdqsort's block partition), for nearly sorted ranges.
///
/// @details
/// Collects the offsets of out-of-order elements in small stack buffers so the
/// comparison loop stays branchless without paying the cyclic-Lomuto cost of
/// moving every element unconditionally. This is the partition that makes the
/// pdqsort loop fast on almost-sorted data.
template <std::random_access_iterator RandIt, class Compare>
constexpr std::pair<RandIt, bool> partition_block_branchless(RandIt first, RandIt last, Compare comp)
{
  using value_type = std::iter_value_t<RandIt>;
  if (last - first < 2) return { first, true };
  auto const begin = first;
  value_type pivot = std::ranges::iter_move(first);

  auto left = first + 1;
  while (left < last && comp(*left, pivot)) ++left;

  if (left - 1 == begin) {
    while (left < last && !comp(*--last, pivot));
  } else {
    while (!comp(*--last, pivot));
  }
  bool const already_partitioned = left >= last;
  if (!already_partitioned) {
    std::ranges::iter_swap(left, last);
    ++left;

    alignas(64) unsigned char offsets_l_storage[kBlockPartitionSize];
    alignas(64) unsigned char offsets_r_storage[kBlockPartitionSize];
    unsigned char *offsets_l = offsets_l_storage;
    unsigned char *offsets_r = offsets_r_storage;
    auto offsets_l_base      = left;
    auto offsets_r_base      = last;
    std::size_t num_l = 0, num_r = 0, start_l = 0, start_r = 0;

    while (left < last) {
      std::size_t const num_unknown = static_cast<std::size_t>(last - left);
      std::size_t const left_split  = num_l == 0 ? (num_r == 0 ? num_unknown / 2 : num_unknown) : 0;
      std::size_t const right_split = num_r == 0 ? num_unknown - left_split : 0;
      std::size_t const left_count  = std::min(left_split, kBlockPartitionSize);
      std::size_t const right_count = std::min(right_split, kBlockPartitionSize);

      for (std::size_t i = 0; i < left_count; ++i) {
        offsets_l[num_l] = static_cast<unsigned char>(i);
        num_l += static_cast<std::size_t>(!comp(*left, pivot));
        ++left;
      }
      for (std::size_t i = 0; i < right_count;) {
        offsets_r[num_r] = static_cast<unsigned char>(++i);
        num_r += static_cast<std::size_t>(comp(*--last, pivot));
      }

      std::size_t const num = num_l < num_r ? num_l : num_r;
      swap_block_offsets(offsets_l_base, offsets_r_base, offsets_l + start_l, offsets_r + start_r, num, num_l == num_r);
      num_l -= num;
      num_r -= num;
      start_l += num;
      start_r += num;

      if (num_l == 0) {
        start_l        = 0;
        offsets_l_base = left;
      }
      if (num_r == 0) {
        start_r        = 0;
        offsets_r_base = last;
      }
    }

    if (num_l != 0) {
      offsets_l += start_l;
      while (num_l-- != 0) std::ranges::iter_swap(offsets_l_base + offsets_l[num_l], --last);
      left = last;
    }
    if (num_r != 0) {
      offsets_r += start_r;
      while (num_r-- != 0) std::ranges::iter_swap(offsets_r_base - offsets_r[num_r], left), ++left;
      last = left;
    }
  }

  auto const pivot_pos = left - 1;
  *begin               = std::ranges::iter_move(pivot_pos);
  *pivot_pos           = std::move(pivot);
  return { pivot_pos, already_partitioned };
}

template <std::random_access_iterator RandIt, class Compare>
requires std::sortable<RandIt, Compare>
constexpr void ipnsort(RandIt first, RandIt last, Compare comp,
                       int recursion_limit,
                       bool use_block_partition = false,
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
        auto const partition_pred = [&](auto &&left, auto &&right) { return !comp(right, left); };
        auto const pivot_after_partition =
            (!use_block_partition
                 ? partition_pivot(first, last, partition_pred)
                 : partition_block_branchless(first, last, partition_pred))
                .first;
        auto const less_count = static_cast<std::size_t>(pivot_after_partition - first);
        first += static_cast<std::ptrdiff_t>(less_count + 1);
        size -= less_count + 1;
        has_ancestor_pivot = false;
        has_sentinel       = true;
        continue;
      }
    }
    std::ranges::iter_swap(first, pivot);
    auto const [pivot_after_partition, already_partitioned] = !use_block_partition
                                                                ? partition_pivot(first, last, comp)
                                                                : partition_block_branchless(first, last, comp);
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
      ipnsort(first, pivot_after_partition, comp, recursion_limit, use_block_partition, has_sentinel, has_ancestor_pivot);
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
 * a sampled descent count selects the block partition for nearly
 * sorted ranges, and everything else goes through
 * `sort_detail::ipnsort` with a depth budget of `2 * log2(n)` that
 * degrades to heap sort rather than quadratic behavior on adversarial
 * inputs.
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
    insertion_sort(first, last, std::move(comp));
    return;
  }
  if (auto const [boundary_point, is_descending] = sort_detail::find_monotonic_run(first, last, comp);
      boundary_point == last) {
    if (is_descending) std::ranges::reverse(first, last);
    return;
  }
  // Branchless Lomuto partition wins by removing random-data branch
  // mispredictions; on a nearly sorted range its unconditional rotations cost
  // more than the block partition whose offset buffers only touch misplaced
  // elements.
  if constexpr (std::is_reference_v<std::iter_reference_t<RandIt>>) {
    if (sort_detail::is_likely_nearly_sorted(first, last, comp)) {
      sort_detail::ipnsort(first, last, std::move(comp), 2 * (std::bit_width(size) - 1), true);
      return;
    }
  }
  sort_detail::ipnsort(first, last, std::move(comp), 2 * (std::bit_width(size) - 1));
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
