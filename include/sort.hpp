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

#include <algorithm>   // std::is_sorted, std::ranges::reverse
#include <bit>         // std::bit_width
#include <cassert>     // assert
#include <cstddef>     // std::ptrdiff_t, std::size_t
#include <functional>  // std::less
#include <iterator>    // std::iter_difference_t, std::iter_value_t, std::random_access_iterator,
                       // std::ranges::iter_move, std::ranges::iter_swap
#include <memory>      // std::addressof
#include <type_traits> // std::is_reference_v
#include <utility>     // std::move, std::pair

#if defined(_MSC_VER)
#  include <intrin.h> // _mm_prefetch, __prefetch
#endif

#include "heap_algorithms.hpp"
#include "insertion_sort.hpp"

#if defined(__clang__)
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wattributes"
#elif defined(__GNUC__)
#  pragma GCC diagnostic push
#  pragma GCC diagnostic ignored "-Wattributes"
#elif defined(_MSC_VER)
#  pragma warning(push)
#  pragma warning(disable : 5030)
#endif

namespace stdex
{
namespace sort_detail
{
template <class InputIt>
inline constexpr bool is_proxy_iterator_v =
    !std::is_reference_v<std::iter_reference_t<InputIt>> ||
    !std::is_same_v<std::remove_cvref_t<std::iter_reference_t<InputIt>>, std::iter_value_t<InputIt>>;

template <class InputIt>
inline constexpr bool is_branchless_swap_v =
#if defined(_MSC_VER) && !defined(__clang__)
    // MSVC selects floating-point values through memory and branches instead
    // of emitting register conditional moves, which makes unconditional
    // swaps slower than the branchy fallback for these types.
    !std::is_floating_point_v<std::iter_value_t<InputIt>> &&
#endif
    std::is_trivially_copyable_v<std::iter_value_t<InputIt>> &&
    std::is_trivially_copy_assignable_v<std::iter_value_t<InputIt>> &&
    (sizeof(std::iter_value_t<InputIt>) <= 2 * sizeof(void *));

inline constexpr std::size_t kTukeyNintherThreshold { 128 };
inline constexpr std::size_t kBranchlessPartitionThreshold { 64 };
inline constexpr std::size_t kBlockPartitionSize { 64 };
inline constexpr std::size_t kBlockScanPrefetchAhead { kBlockPartitionSize / 4 };
inline constexpr std::size_t kSmallPartitionThreshold { 256 };
inline constexpr std::size_t kNearlySortedSampleCount { 256 };
inline constexpr std::size_t kNearlySortedSampleDescentDivisor { 4 };

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::forceinline, gnu::always_inline]]
#endif
constexpr void swap_if_less(RandIt a, RandIt b, Compare comp)
{
  using value_type = std::iter_value_t<RandIt>;

  if constexpr (is_branchless_swap_v<RandIt>) {
    value_type const va = *a;
    value_type const vb = *b;

    bool const less = comp(vb, va);

    *a = less ? vb : va;
    *b = less ? va : vb;
  } else {
    if (comp(*b, *a)) std::ranges::iter_swap(a, b);
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr RandIt median_of_three(RandIt first, RandIt mid, RandIt last, Compare comp)
{
  swap_if_less(first, mid, comp);
  swap_if_less(mid, last, comp);
  swap_if_less(first, mid, comp);
  return mid;
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::flatten, gnu::flatten]]
#endif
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

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void sort_three_in_place(RandIt a, RandIt b, RandIt c, Compare comp)
{
  swap_if_less(a, b, comp);
  swap_if_less(b, c, comp);
  swap_if_less(a, b, comp);
}

// Inserts element `Index` into an already-sorted prefix by swapping it left
// while it is out of order. Written as a compile-time nested branch chain so
// already-sorted inputs stop after one comparison per element.
template <std::size_t Index, std::random_access_iterator RandIt,
          std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::forceinline, gnu::always_inline]]
#endif
constexpr void insert_sorted_element(RandIt first, Compare comp)
{
  if constexpr (Index > 0) {
    constexpr auto offset = static_cast<std::iter_difference_t<RandIt>>(Index);
    if (comp(*(first + offset), *(first + offset - 1))) {
      std::ranges::iter_swap(first + offset, first + offset - 1);
      insert_sorted_element<Index - 1>(first, comp);
    }
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void sort_four_in_place(RandIt first, Compare comp)
{
  // Branchless swaps suit small trivially copyable types: the flat network
  // avoids unpredictable branches on random input. Expensive-to-swap types
  // use the nested insertion chain, which skips work on sorted input.
  if constexpr (is_branchless_swap_v<RandIt>) {
    swap_if_less(first + 0, first + 2, comp); // 0, 2
    swap_if_less(first + 1, first + 3, comp); // 1, 3
    swap_if_less(first + 0, first + 1, comp); // 0, 1
    swap_if_less(first + 2, first + 3, comp); // 2, 3
    swap_if_less(first + 1, first + 2, comp); // 1, 2
  } else {
    sort_three_in_place(first, first + 1, first + 2, comp);
    insert_sorted_element<3>(first, comp);
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void sort_five_in_place(RandIt first, Compare comp)
{
  if constexpr (is_branchless_swap_v<RandIt>) {
    swap_if_less(first + 0, first + 3, comp); // 0, 3
    swap_if_less(first + 1, first + 4, comp); // 1, 4
    swap_if_less(first + 0, first + 2, comp); // 0, 2
    swap_if_less(first + 1, first + 3, comp); // 1, 3
    swap_if_less(first + 0, first + 1, comp); // 0, 1
    swap_if_less(first + 2, first + 4, comp); // 2, 4
    swap_if_less(first + 1, first + 2, comp); // 1, 2
    swap_if_less(first + 3, first + 4, comp); // 3, 4
    swap_if_less(first + 2, first + 3, comp); // 2, 3
  } else {
    sort_four_in_place(first, comp);
    insert_sorted_element<4>(first, comp);
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void sort_nine_in_place(RandIt first, Compare comp)
{
  if constexpr (is_branchless_swap_v<RandIt>) {
    swap_if_less(first + 0, first + 3, comp); // 0, 3
    swap_if_less(first + 1, first + 7, comp); // 1, 7
    swap_if_less(first + 2, first + 5, comp); // 2, 5
    swap_if_less(first + 4, first + 8, comp); // 4, 8
    swap_if_less(first + 0, first + 7, comp); // 0, 7
    swap_if_less(first + 2, first + 4, comp); // 2, 4
    swap_if_less(first + 3, first + 8, comp); // 3, 8
    swap_if_less(first + 5, first + 6, comp); // 5, 6
    swap_if_less(first + 0, first + 2, comp); // 0, 2
    swap_if_less(first + 1, first + 3, comp); // 1, 3
    swap_if_less(first + 4, first + 5, comp); // 4, 5
    swap_if_less(first + 7, first + 8, comp); // 7, 8
    swap_if_less(first + 1, first + 4, comp); // 1, 4
    swap_if_less(first + 3, first + 6, comp); // 3, 6
    swap_if_less(first + 5, first + 7, comp); // 5, 7
    swap_if_less(first + 0, first + 1, comp); // 0, 1
    swap_if_less(first + 2, first + 4, comp); // 2, 4
    swap_if_less(first + 3, first + 5, comp); // 3, 5
    swap_if_less(first + 6, first + 8, comp); // 6, 8
    swap_if_less(first + 2, first + 3, comp); // 2, 3
    swap_if_less(first + 4, first + 5, comp); // 4, 5
    swap_if_less(first + 6, first + 7, comp); // 6, 7
    swap_if_less(first + 1, first + 2, comp); // 1, 2
    swap_if_less(first + 3, first + 4, comp); // 3, 4
    swap_if_less(first + 5, first + 6, comp); // 5, 6
  } else {
    sort_three_in_place(first, first + 1, first + 2, comp);
    insert_sorted_element<3>(first, comp);
    insert_sorted_element<4>(first, comp);
    insert_sorted_element<5>(first, comp);
    insert_sorted_element<6>(first, comp);
    insert_sorted_element<7>(first, comp);
    insert_sorted_element<8>(first, comp);
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void sort_thirteen_in_place(RandIt first, Compare comp)
{
  if constexpr (is_branchless_swap_v<RandIt>) {
    swap_if_less(first + 0, first + 12, comp);  // 0, 12
    swap_if_less(first + 1, first + 10, comp);  // 1, 10
    swap_if_less(first + 2, first + 9, comp);   // 2, 9
    swap_if_less(first + 3, first + 7, comp);   // 3, 7
    swap_if_less(first + 5, first + 11, comp);  // 5, 11
    swap_if_less(first + 6, first + 8, comp);   // 6, 8
    swap_if_less(first + 1, first + 6, comp);   // 1, 6
    swap_if_less(first + 2, first + 3, comp);   // 2, 3
    swap_if_less(first + 4, first + 11, comp);  // 4, 11
    swap_if_less(first + 7, first + 9, comp);   // 7, 9
    swap_if_less(first + 8, first + 10, comp);  // 8, 10
    swap_if_less(first + 0, first + 4, comp);   // 0, 4
    swap_if_less(first + 1, first + 2, comp);   // 1, 2
    swap_if_less(first + 3, first + 6, comp);   // 3, 6
    swap_if_less(first + 7, first + 8, comp);   // 7, 8
    swap_if_less(first + 9, first + 10, comp);  // 9, 10
    swap_if_less(first + 11, first + 12, comp); // 11, 12
    swap_if_less(first + 4, first + 6, comp);   // 4, 6
    swap_if_less(first + 5, first + 9, comp);   // 5, 9
    swap_if_less(first + 8, first + 11, comp);  // 8, 11
    swap_if_less(first + 10, first + 12, comp); // 10, 12
    swap_if_less(first + 0, first + 5, comp);   // 0, 5
    swap_if_less(first + 3, first + 8, comp);   // 3, 8
    swap_if_less(first + 4, first + 7, comp);   // 4, 7
    swap_if_less(first + 6, first + 11, comp);  // 6, 11
    swap_if_less(first + 9, first + 10, comp);  // 9, 10
    swap_if_less(first + 0, first + 1, comp);   // 0, 1
    swap_if_less(first + 2, first + 5, comp);   // 2, 5
    swap_if_less(first + 6, first + 9, comp);   // 6, 9
    swap_if_less(first + 7, first + 8, comp);   // 7, 8
    swap_if_less(first + 10, first + 11, comp); // 10, 11
    swap_if_less(first + 1, first + 3, comp);   // 1, 3
    swap_if_less(first + 2, first + 4, comp);   // 2, 4
    swap_if_less(first + 5, first + 6, comp);   // 5, 6
    swap_if_less(first + 9, first + 10, comp);  // 9, 10
    swap_if_less(first + 1, first + 2, comp);   // 1, 2
    swap_if_less(first + 3, first + 4, comp);   // 3, 4
    swap_if_less(first + 5, first + 7, comp);   // 5, 7
    swap_if_less(first + 6, first + 8, comp);   // 6, 8
    swap_if_less(first + 2, first + 3, comp);   // 2, 3
    swap_if_less(first + 4, first + 5, comp);   // 4, 5
    swap_if_less(first + 6, first + 7, comp);   // 6, 7
    swap_if_less(first + 8, first + 9, comp);   // 8, 9
    swap_if_less(first + 3, first + 4, comp);   // 3, 4
    swap_if_less(first + 5, first + 6, comp);   // 5, 6
  } else {
    sort_three_in_place(first, first + 1, first + 2, comp);
    insert_sorted_element<3>(first, comp);
    insert_sorted_element<4>(first, comp);
    insert_sorted_element<5>(first, comp);
    insert_sorted_element<6>(first, comp);
    insert_sorted_element<7>(first, comp);
    insert_sorted_element<8>(first, comp);
    insert_sorted_element<9>(first, comp);
    insert_sorted_element<10>(first, comp);
    insert_sorted_element<11>(first, comp);
    insert_sorted_element<12>(first, comp);
  }
}

/// @brief Bounded insertion sort that reports whether it finished the range.
///
/// @details
/// Ported from libc++'s `__insertion_sort_incomplete`. Ranges of up to five
/// elements are sorted exactly by the hand-written networks above. Longer
/// ranges first sort their first three elements, then run a linear insertion
/// pass that gives up after shifting eight elements: at that point the range
/// is no longer a cheap cleanup candidate and the remaining work is handed
/// back to the caller's real sort. Aborting on the eighth shift is what
/// keeps this helper linear for the already-mostly-sorted partitions that
/// `ipnsort` produces.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range.
/// @param last      Exclusive end of the range.
/// @param comp      Comparison functor.
///
/// @return `true` when the range is now fully sorted, `false` when the move
///         budget was exhausted before the range was finished.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::flatten, gnu::flatten]]
#endif
constexpr bool insertion_sort_incomplete(RandIt first, RandIt last, Compare comp)
{
  auto const count = last - first;
  // Sizes up to five are finished by the dedicated sorting networks.
  switch (count) {
  case 0 :
  case 1 :
    return true;
  case 2 :
    swap_if_less(first, first + 1, comp);
    return true;
  case 3 :
    sort_three_in_place(first, first + 1, first + 2, comp);
    return true;
  case 4 :
    sort_four_in_place(first, comp);
    return true;
  case 5 :
    sort_five_in_place(first, comp);
    return true;
  }

  // Seed the sorted prefix with the first three elements; `j` is its tail.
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
    // Whether a shift happened or not, the scanned element is the new prefix tail.
    j = i;
  }
  return true;
}

/// @brief Finds whether the whole range is monotonic and in which direction.
///
/// @details
/// `std::is_sorted_until` first finds the end of the nondecreasing prefix.
/// Reaching `last` means the whole range is already sorted. Otherwise a
/// nonincreasing range can only continue past that point if the entire
/// nondecreasing prefix is equivalent to `first` (the repeated leading 5s
/// of 5,5,4,3,...); comparing the two ends of the prefix checks this with
/// two comparisons. The suffix is then checked with the reversed comparator.
/// This is what lets a non-strictly descending range such as 5,5,4,3 be
/// recognised and reversed instead of sorted from scratch.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range. Requires `last - first > 1`.
/// @param last      Exclusive end of the range.
/// @param comp      Comparison functor.
///
/// @return `{boundary_point, is_descending}`. `boundary_point == last` means
///         the whole range is monotonic, and `is_descending` tells whether it
///         must be reversed to become ascending. Otherwise `boundary_point`
///         is the first element that breaks the nondecreasing prefix.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::flatten, gnu::flatten]]
#endif
constexpr std::pair<RandIt, bool> find_monotonic_run(RandIt first, RandIt last, Compare comp)
{
  using value_type = std::iter_value_t<RandIt>;
  assert(last - first >= 2 && "find_monotonic_run requires the range to contain at least 2 elements");
  auto const ascending_end = std::is_sorted_until(first, last, comp);
  // The common case: the whole range is nondecreasing.
  if (ascending_end == last) return { last, false };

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
    // std::greater lets the standard library use its vectorized is_sorted path.
    if (std::is_sorted(ascending_end, last, std::greater<> {})) return { last, true };
  } else {
    auto const reversed = [&](auto &&left, auto &&right) { return comp(right, left); };
    if (std::is_sorted(ascending_end, last, reversed)) return { last, true };
  }
  return { ascending_end, false };
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr bool is_likely_nearly_sorted(RandIt first, RandIt last, Compare comp)
{
  using difference_type = std::iter_difference_t<RandIt>;

  difference_type const count = last - first;
  if (count <= static_cast<difference_type>(kSmallPartitionThreshold)) return false;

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
  RandIt const *position = nullptr;
  T *value               = nullptr;

  constexpr ~partition_gap_guard()
  {
    if (position != nullptr) [[unlikely]] *(*position) = std::move(*value);
  }
};

/// @brief Exchanges the out-of-place elements named by a block partition's offset pair.
///
/// @details
/// `offsets_l[i]` is an index forward from `first`; `offsets_r[i]` is an
/// index backward from `last`. Only the first `num` entries of each list
/// are paired. With `use_swaps` every pair is a plain `iter_swap`; without
/// it the pairs are folded into one cyclic rotation around a single saved
/// value, costing one move per element instead of a three-move swap. The
/// caller passes `use_swaps` when both sides have equally many offsets.
///
/// @tparam RandIt    Random-access iterator type.
/// @param first      Left base iterator the left offsets index from.
/// @param last       Right base iterator the right offsets count back from.
/// @param offsets_l  Pointer to the next left offset entry.
/// @param offsets_r  Pointer to the next right offset entry.
/// @param num        Number of pairs to exchange.
/// @param use_swaps  Whether to use one iter_swap per pair.
template <std::random_access_iterator RandIt>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::flatten, gnu::flatten]]
#endif
constexpr void swap_block_offsets(RandIt first, RandIt last,
                                  unsigned char const *offsets_l, unsigned char const *offsets_r,
                                  std::size_t num, bool use_swaps)
{
  // Equal-sized buffers: a plain swap per pair.
  if (use_swaps) {
    for (std::size_t i = 0; i < num; ++i) {
      std::ranges::iter_swap(first + offsets_l[i], last - offsets_r[i]);
    }
  } else if (num > 0) {
    // Unequal buffers: one saved value threads the holes through all pairs.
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

// Prefetch the storage a comparison will touch. For value types whose data
// lives outside the sorted array (std::string and similar contiguous owners),
// the element headers are streamed sequentially but that backing storage is
// not, so warming it ahead of the comparison hides the cache-miss latency.
template <class T>
constexpr void prefetch_compare_value(T const &value) noexcept
{
  (void)value;
  if constexpr (requires(T const &item) { { item.data() } noexcept; }) {
    using data_pointer = decltype(std::declval<T const &>().data());
    if constexpr (std::is_pointer_v<data_pointer> &&
                  std::is_convertible_v<data_pointer, void const *>) {
      if (!std::is_constant_evaluated()) {
        void const *const data_ptr = static_cast<void const *>(value.data());
#if defined(__clang__) || defined(__GNUC__)
        // clang-cl also defines _MSC_VER, and MinGW's GCC/Clang frontends provide this builtin.
        __builtin_prefetch(data_ptr, 0, 3);
#elif defined(_MSC_VER)
#  if defined(_M_ARM64) || defined(_M_ARM64EC) || defined(_M_HYBRID_X86_ARM64)
        __prefetch(data_ptr);
#  elif defined(_M_X64) || defined(_M_AMD64) || defined(_M_IX86)
        _mm_prefetch(static_cast<char const *>(data_ptr), _MM_HINT_T0);
#  endif
#endif
      }
    }
  }
}

/// @brief Partitions `[first, last)` around its first element with the pdqsort block partition.
///
/// @details
/// BlockQuicksort-style partition (the block partition used by pdqsort).
/// Instead of moving every element like the branchless Lomuto partition,
/// it scans up to `kBlockPartitionSize` elements per side and records only
/// the offsets of out-of-place elements in two small stack buffers: left
/// offsets for elements not less than the pivot, right offsets for elements
/// less than the pivot found from the back. The comparison loops stay
/// branchless, and `swap_block_offsets` pairs the two lists once both
/// buffers have entries. This is the partition for large or non-trivially
/// relocatable value types with reference-returning iterators, where
/// unconditional moves are expensive.
///
/// `*first` is the pivot. It is parked in a local before any element moves;
/// `partition_gap_guard` restores it to `first` if the comparator throws.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range; also holds the pivot.
/// @param last      Exclusive end of the range. Requires `last - first >= 2`.
/// @param comp      Comparison functor.
///
/// @return `{pivot_position, already_partitioned}`: every element before
///         `pivot_position` compares less than the pivot and every element
///         after it does not; `already_partitioned` is true when the initial
///         scans crossed without moving any element.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::flatten, gnu::flatten]]
#endif
constexpr std::pair<RandIt, bool> partition_block_branchless_cyclic(RandIt first, RandIt last, Compare comp)
{
  using value_type = std::iter_value_t<RandIt>;
  // `last` is consumed as a scan cursor, so remember the pivot slot in `begin`.
  auto const begin = first;
  // Park the pivot in a local; the guard restores it to `first` on a throwing exit.
  value_type pivot = std::ranges::iter_move(first);
  partition_gap_guard<RandIt, value_type> pivot_guard { &first, std::addressof(pivot) };

  // Walk the leading elements that are less than the pivot and the trailing
  // elements that are not: the first pair out of order is swapped below.
  auto left = first + 1;
  while (left < last && comp(*left, pivot)) ++left;

  // left == first + 1 means no left element is less than the pivot, so the
  // right scan needs its own bound; otherwise left already guards it.
  if (left - 1 == begin) {
    while (left < last && !comp(*--last, pivot));
  } else {
    while (!comp(*--last, pivot));
  }

  bool const already_partitioned = left >= last;
  if (!already_partitioned) {
    std::ranges::iter_swap(left, last);
    ++left;

    // Two byte-sized offset buffers hold up to kBlockPartitionSize entries each.
    alignas(64) unsigned char offsets_l_storage[kBlockPartitionSize];
    alignas(64) unsigned char offsets_r_storage[kBlockPartitionSize];
    unsigned char *offsets_l = offsets_l_storage;
    unsigned char *offsets_r = offsets_r_storage;
    auto offsets_l_base      = left;
    auto offsets_r_base      = last;
    std::size_t num_l = 0, num_r = 0, start_l = 0, start_r = 0;

    while (left < last) {
      std::size_t const num_unknown = static_cast<std::size_t>(last - left);
      // Refill whichever buffer is empty; when both are, split the unknown range in half.
      std::size_t const left_split  = num_l == 0 ? (num_r == 0 ? num_unknown / 2 : num_unknown) : 0;
      std::size_t const right_split = num_r == 0 ? num_unknown - left_split : 0;
      std::size_t const left_count  = std::min(left_split, kBlockPartitionSize);
      std::size_t const right_count = std::min(right_split, kBlockPartitionSize);

      // Warm the first elements of both scans, then keep prefetching a quarter
      // block ahead so every element's backing storage is requested before its
      // comparison while staying well inside the block's working set.
      std::size_t const left_lead  = std::min(left_count, kBlockScanPrefetchAhead);
      std::size_t const right_lead = std::min(right_count, kBlockScanPrefetchAhead);
      for (std::size_t j = 0; j < left_lead; ++j) prefetch_compare_value(left[j]);
      for (std::size_t j = 0; j < right_lead; ++j) prefetch_compare_value(last[-1 - static_cast<std::ptrdiff_t>(j)]);

      // Record the offset before testing, then add the predicate's bool: the
      // hot scan stays branchless.
      for (std::size_t i = 0; i < left_count; ++i) {
        if (i + kBlockScanPrefetchAhead < left_count) {
          prefetch_compare_value(left[kBlockScanPrefetchAhead]);
        }
        offsets_l[num_l] = static_cast<unsigned char>(i);
        num_l += static_cast<std::size_t>(!comp(*left, pivot));
        ++left;
      }
      for (std::size_t i = 0; i < right_count;) {
        if (i + kBlockScanPrefetchAhead < right_count) {
          prefetch_compare_value(last[-1 - static_cast<std::ptrdiff_t>(kBlockScanPrefetchAhead)]);
        }
        offsets_r[num_r] = static_cast<unsigned char>(++i);
        num_r += static_cast<std::size_t>(comp(*--last, pivot));
      }

      std::size_t const num = num_l < num_r ? num_l : num_r;
      // Pair the out-of-place elements found so far; leftovers stay buffered.
      swap_block_offsets(offsets_l_base, offsets_r_base, offsets_l + start_l, offsets_r + start_r, num, num_l == num_r);
      num_l -= num;
      num_r -= num;
      start_l += num;
      start_r += num;

      // A drained side restarts its buffer at the current boundary.
      if (num_l == 0) {
        start_l        = 0;
        offsets_l_base = left;
      }
      if (num_r == 0) {
        start_r        = 0;
        offsets_r_base = last;
      }
    }

    // Flush whichever side still has unmatched offsets across the remaining gap.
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

  // Put the pivot into the slot at the meeting point and disarm the guard.
  auto const pivot_position = left - 1;
  *begin                    = std::ranges::iter_move(pivot_position);
  *pivot_position           = std::move(pivot);
  pivot_guard.position      = nullptr;
  return { pivot_position, already_partitioned };
}

/// @brief Partitions `[first, last)` around its first element with a branchy Hoare scan.
///
/// @details
/// Classic two-pointer Hoare partition: `left` advances over elements less
/// than the pivot and `right` retreats over elements greater than or equal
/// to it; every pair found is exchanged. The exchange is cyclic: one value
/// is parked in a local gap and each later move fills a hole and creates
/// the next one, so a pair costs two moves instead of a three-move swap.
/// It serves small ranges, the caller's nearly-sorted hint, and proxy
/// iterators, where the other partition paths are not usable.
///
/// `*first` is the pivot. It is parked in a local before any element moves;
/// `partition_gap_guard` restores it to `first` if the comparator throws.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range; also holds the pivot.
/// @param last      Exclusive end of the range. Requires `last - first >= 2`.
/// @param comp      Comparison functor.
///
/// @return `{pivot_position, already_partitioned}`: every element before
///         `pivot_position` compares less than the pivot and every element
///         after it does not; `already_partitioned` is true when the initial
///         scans crossed without moving any element.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr std::pair<RandIt, bool> partition_hoare_branchy_cyclic(RandIt first, RandIt last, Compare comp)
{
  using value_type = std::iter_value_t<RandIt>;

  // Park the pivot in a local; the guard restores it to `first` on a throwing exit.
  value_type pivot = std::ranges::iter_move(first);
  partition_gap_guard<RandIt, value_type> pivot_guard { &first, std::addressof(pivot) };
  auto left  = first;
  auto right = last;

  // Skip the leading run already less than the pivot.
  do {
    ++left;
  } while (left != last && comp(*left, pivot));

  // left == first + 1 means no left element is less than the pivot, so the
  // right scan needs its own bound; otherwise left already guards it.
  if (left - 1 == first) {
    while (left < right && !comp(*--right, pivot));
  } else {
    while (!comp(*--right, pivot));
  }

  bool const already_partitioned = left >= right;
  if (!already_partitioned) [[likely]] {
    // Park *left as the first gap; filling it from the right opens the next gap.
    value_type gap_value = std::ranges::iter_move(left);
    RandIt gap_it        = right;
    partition_gap_guard<RandIt, value_type> gap_guard { &gap_it, std::addressof(gap_value) };
    *left = std::ranges::iter_move(right);
    ++left;

    // Alternate the two scans and move the next misplaced value into the gap.
    while (left < right) {
      while (left < right && comp(*left, pivot)) ++left;
      do {
        --right;
      } while (left < right && !comp(*right, pivot));
      if (left >= right) [[unlikely]] break;

      *gap_it = std::ranges::iter_move(left);
      gap_it  = right;
      *left   = std::ranges::iter_move(right);
      ++left;
    }
    *gap_it            = std::move(gap_value);
    gap_guard.position = nullptr;
  }

  // Put the pivot into the hole at the meeting point and disarm the guard.
  auto const pivot_position = left - 1;
  *first                    = std::ranges::iter_move(pivot_position);
  *pivot_position           = std::move(pivot);
  pivot_guard.position      = nullptr;
  return { pivot_position, already_partitioned };
}

/// @brief Partitions `[first, last)` around its first element with a branchless cyclic Lomuto scan.
///
/// @details
/// The main loop has no data-dependent branch: every iteration moves two
/// values through a one-slot gap unconditionally and updates the running
/// counts with arithmetic on a `bool`. `less_count` is the number of elements
/// known to be less than the pivot, so `data_first + less_count` is the next
/// slot a less element belongs in; `gap_it` is the hole the cyclic move
/// leaves behind and `gap_value` the value parked in it. `max_less_index`
/// records the highest scanned index that held a less element, maintained
/// with a branchless ternary: `less_count == 0 || max_less_index ==
/// less_count - 1` after the pass means the input was already partitioned.
///
/// This is the Rust ipnsort branchless Lomuto partition shape. It pays two
/// moves per element unconditionally, so it is only chosen for small,
/// trivially relocatable value types.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range; also holds the pivot.
/// @param last      Exclusive end of the range. Requires `last - first >= 2`.
/// @param comp      Comparison functor.
///
/// @return `{pivot_position, already_partitioned}`: every element before
///         `pivot_position` compares less than the pivot and every element
///         after it does not; `already_partitioned` is true when the input
///         was already partitioned.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr std::pair<RandIt, bool> partition_lomuto_branchless_cyclic(RandIt first, RandIt last, Compare comp)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  // Index 0 holds the pivot; data_first points at the rest of the range to scan.
  difference_type const count      = last - first;
  RandIt const data_first          = first + 1;
  difference_type const data_count = count - 1;

  // Park the first data value; gap_it is the hole that cycles through the range.
  RandIt gap_it        = data_first;
  value_type gap_value = std::ranges::iter_move(data_first);
  partition_gap_guard<RandIt, value_type> guard { &gap_it, std::addressof(gap_value) };

  difference_type less_count = 0, max_less_index = 0;
  for (difference_type right_index = 1; right_index < data_count; ++right_index) {
    RandIt const right_it { data_first + right_index };
    bool const right_is_less { comp(*right_it, *first) };
    RandIt const left_it { data_first + less_count };
    // Rotate the gap through left_it: move its value into the gap, put the
    // scanned value into left_it, then right_it becomes the new gap.
    *gap_it  = std::ranges::iter_move(left_it);
    *left_it = std::ranges::iter_move(right_it);
    gap_it   = right_it;
    less_count += static_cast<difference_type>(right_is_less);
    max_less_index = right_is_less ? right_index : max_less_index;
  }

  // Place the parked element: it is < pivot exactly when it lands at the
  // boundary less_count, so the count is bumped instead of branching.
  bool const gap_is_less { comp(gap_value, *first) };
  RandIt const left_it { data_first + less_count };
  *gap_it        = std::ranges::iter_move(left_it);
  *left_it       = std::move(gap_value);
  guard.position = nullptr;
  less_count += static_cast<difference_type>(gap_is_less);

  // Move the pivot from index 0 to its partition point.
  RandIt const pivot_position { first + less_count };
  std::ranges::iter_swap(first, pivot_position);
  return { pivot_position, less_count == 0 || max_less_index == less_count - 1 };
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::flatten, gnu::flatten]]
#endif
constexpr std::pair<RandIt, bool> partition_pivot(RandIt first, RandIt last, Compare comp, bool use_branchy_partition)
{
  assert(last - first >= 2 && "partition_pivot requires at least 2 elements");

  using value_type = std::iter_value_t<RandIt>;
  constexpr bool is_trivially_relocatable =
      std::is_trivially_move_constructible_v<value_type> &&
      std::is_trivially_move_assignable_v<value_type> &&
      std::is_trivially_destructible_v<value_type>;
  constexpr bool use_small_branchless = is_trivially_relocatable && sizeof(value_type) < kBranchlessPartitionThreshold;

  std::size_t const count = static_cast<std::size_t>(last - first);
  if (use_branchy_partition || count <= kSmallPartitionThreshold) {
    return partition_hoare_branchy_cyclic(first, last, comp);
  }

  if constexpr (use_small_branchless) {
    return partition_lomuto_branchless_cyclic(first, last, comp);
  } else {
    if constexpr (std::is_reference_v<std::iter_reference_t<RandIt>>) {
      // If the data distribution has long common prefix strings, block might be over 10% slower than hoare.
      return partition_block_branchless_cyclic(first, last, comp);
    } else {
      return partition_hoare_branchy_cyclic(first, last, comp);
    }
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void insertion_sort(RandIt first, RandIt mid, RandIt last, Compare comp)
{
  using value_type      = std::iter_value_t<RandIt>;

  assert(last - first >= 2 && "insertion_sort requires the range to contain at least 2 elements");

  RandIt start = (mid == first) ? std::next(first) : mid;
  for (RandIt prev = std::prev(start), current = start; current != last; prev = current, ++current) {
    if (!comp(*current, *prev)) continue;

    value_type value { std::ranges::iter_move(current) };
    if (comp(value, *first)) {
      if constexpr (!is_proxy_iterator_v<RandIt>) {
        std::ranges::move_backward(first, current, std::next(current));
      } else {
        for (RandIt dest = current; dest != first;) {
          RandIt source { std::prev(dest) };
          *dest = std::ranges::iter_move(source);
          dest  = source;
        }
      }
      *first = std::move(value);
      continue;
    }

    RandIt hole { current };
    do {
      *hole = std::ranges::iter_move(prev);
      hole  = prev;
    } while (comp(value, *--prev));
    *hole = std::move(value);
  }
}

template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void leaf_small_sort(RandIt first, RandIt last, Compare comp)
{
  using difference_type = std::iter_difference_t<RandIt>;
  difference_type const size = last - first;
  if (size <= 1) return;

  difference_type presorted = 1;
  if (size >= 13) {
    sort_thirteen_in_place(first, comp);
    presorted = 13;
  } else if (size >= 9) {
    sort_nine_in_place(first, comp);
    presorted = 9;
  }
  insertion_sort(first, first + presorted, last, comp);
}

/// @brief Introsort-style quicksort kernel: partition in a loop and fall back to heap sort.
///
/// @details
/// Drives one quicksort partition chain over `[first, last)`. Small ranges go
/// to `insertion_sort`; after `recursion_limit` partition levels the range
/// falls back to `heap_sort` so the worst case stays O(n log n). Pivot choice
/// is `median_of_three` up to `kTukeyNintherThreshold` and `tukey_ninther`
/// (ninther of nine) above.
///
/// The loop recurses into the smaller partition and continues iteratively
/// with the larger one, which bounds the stack depth at O(log n). When
/// `has_ancestor_pivot` is set, the element at `first - 1` is the pivot of
/// the enclosing partition: a new pivot equivalent to it lets the whole
/// equal block be partitioned off with the reversed comparator in one pass.
/// After a partition that reports `already_partitioned`, both sides get a
/// cheap `insertion_sort_incomplete` attempt before any real recursion.
/// `use_branchy_partition` forwards the caller's nearly-sorted hint to
/// `partition_pivot`.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range.
/// @param last      Exclusive end of the range.
/// @param comp      Comparison functor.
/// @param recursion_limit  Remaining partition budget; zero hands the range
///                         to `heap_sort`.
/// @param use_branchy_partition  Prefer the branchy Hoare partition (set for
///                               possibly nearly sorted input).
/// @param has_ancestor_pivot     Whether `first - 1` is the enclosing pivot.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void ipnsort(RandIt first, RandIt last, Compare comp,
                       int recursion_limit,
                       bool use_branchy_partition = false,
                       bool has_ancestor_pivot = false)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  auto size = static_cast<difference_type>(last - first);
  
  while (true) {
    if (size <= 16) {
      // Small ranges: a sorting network plus insertion has lower overhead than a partition.
      leaf_small_sort(first, last, comp);
      return;
    }
    if (recursion_limit == 0) [[unlikely]] {
      // Depth budget exhausted: heapsort caps the worst case at O(n log n).
      heap_sort(first, last, comp);
      return;
    }
    --recursion_limit;

    // Median-of-three for short ranges, Tukey ninther (median of nine) for long ones.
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
        auto const partition_pred        = [&](auto &&left, auto &&right) { return !comp(right, left); };
        auto const pivot_after_partition = partition_pivot(first, last, partition_pred, use_branchy_partition).first;
        auto const less_count            = static_cast<std::size_t>(pivot_after_partition - first);
        first += static_cast<std::ptrdiff_t>(less_count + 1);
        size -= less_count + 1;
        has_ancestor_pivot = false;
        continue;
      }
    }
    std::ranges::iter_swap(first, pivot);
    auto const [pivot_after_partition, already_partitioned] = partition_pivot(first, last, comp, use_branchy_partition);
    auto const less_count { static_cast<std::size_t>(pivot_after_partition - first) };

    // already_partitioned means the partition moved nothing: try to finish
    // both sides with bounded insertion sort and only recurse where it gave up.
    if (already_partitioned) [[unlikely]] {
      bool const left_sorted  = insertion_sort_incomplete(first, pivot_after_partition, comp);
      bool const right_sorted = insertion_sort_incomplete(pivot_after_partition + 1, last, comp);
      if (left_sorted && right_sorted) return;
      if (left_sorted) {
        // Left side done: continue with the right side in this loop.
        first = pivot_after_partition + 1;
        size -= less_count + 1;
        has_ancestor_pivot = true;
        continue;
      }
      if (right_sorted) {
        // Right side done: continue with the left side in this loop.
        last = pivot_after_partition;
        size = static_cast<difference_type>(less_count);
        continue;
      }
    }

    auto const left_size  = static_cast<difference_type>(less_count);
    auto const right_size = size - left_size - 1;

    // Recurse into the smaller partition and loop on the larger one: this is
    // the tail-recursion elimination that keeps stack depth logarithmic.
    if (left_size <= right_size) {
      if (left_size > 1) [[likely]] {
        ipnsort(first, pivot_after_partition, comp, recursion_limit, use_branchy_partition, has_ancestor_pivot);
      }
      first              = pivot_after_partition + 1;
      size               = right_size;
      has_ancestor_pivot = true;
    } else {
      if (right_size > 1) [[likely]] {
        ipnsort(pivot_after_partition + 1, last, comp, recursion_limit, use_branchy_partition, true);
      }
      last = pivot_after_partition;
      size = left_size;
    }
  }
}
} // namespace sort_detail

/**
 * @brief Sorts `[first, last)` in ascending order.
 *
 * @details
 * In-place, unstable introsort-style sort. Ranges no larger than
 * `insertion_sort_threshold<value_type>` go straight to `insertion_sort`.
 * A monotonic run covering the whole range is detected and returned
 * (reversed when descending); otherwise `sort_detail::ipnsort` runs with a
 * depth budget of `2 * (std::bit_width(size) - 1)` and falls back to
 * `heap_sort` instead of taking quadratic time. A sampled descent count
 * (`is_likely_nearly_sorted`) tells `ipnsort` to prefer the branchy Hoare
 * partition for nearly sorted input.
 *
 * All element access goes through `std::ranges::iter_move` and
 * `std::ranges::iter_swap` (the pivot is held by value, never by address),
 * so proxy references (such as `std::vector<bool>::reference`) and fancy
 * iterators work without flattening elements into extra copies.
 *
 * @tparam RandIt  Random-access iterator type.
 * @tparam Compare Strict weak ordering callable (default: `std::less<>`).
 * @param first    Inclusive start of the range.
 * @param last     Exclusive end of the range.
 * @param comp     Comparison functor returning `true` when the first argument
 *                 is ordered before the second.
 */
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare = std::less<>>
constexpr void sort(RandIt first, RandIt last, Compare comp = {})
{
  auto const size = static_cast<std::size_t>(last - first);
  if (size <= insertion_sort_threshold<std::iter_value_t<RandIt>>) {
    // Small ranges: insertion sort has lower overhead than a partition.
    insertion_sort(first, last, std::move(comp));
    return;
  }
  auto const [boundary_point, is_descending] = sort_detail::find_monotonic_run(first, last, comp);
  if (boundary_point == last) {
    // The whole range is monotonic: only a descending run needs reversing.
    if (is_descending) std::ranges::reverse(first, last);
    return;
  }
  // Sample descents so nearly sorted input gets the cheaper branchy Hoare path.
  bool const is_almost_sorted = sort_detail::is_likely_nearly_sorted(first, last, comp);
  // 2 * floor(log2(size)) partition levels before the heapsort fallback.
  sort_detail::ipnsort(first, last, std::move(comp), 2 * (std::bit_width(size) - 1), is_almost_sorted);
}

/**
 * @brief Sorts `[first, last)` in ascending order through the parallel-sort entry point.
 *
 * @details
 * The ordering contract is the same as `sort`. Proxy-reference ranges
 * (such as `std::vector<bool>`) are rejected by a `static_assert`: their
 * bit-packed words cannot safely be written in parallel. This implementation
 * currently forwards to the serial `sort` kernel.
 *
 * @tparam RandIt  Random-access iterator type; its reference type must be a
 *                 real reference.
 * @tparam Compare Strict weak ordering callable (default: `std::less<>`).
 * @param first    Inclusive start of the range.
 * @param last     Exclusive end of the range.
 * @param comp     Comparison functor returning `true` when the first argument
 *                 is ordered before the second.
 */
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare = std::less<>>
void parallel_sort(RandIt first, RandIt last, Compare comp = {})
{
  static_assert(std::is_reference_v<std::iter_reference_t<RandIt>>,
                "Proxy references (like std::vector<bool>) cannot safely "
                "be written in parallel through their bit-packed words.");
  // The parallel entry point currently uses the serial kernel.
  sort(first, last, std::move(comp));
}
} // namespace stdex

#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#  pragma warning(pop)
#endif
