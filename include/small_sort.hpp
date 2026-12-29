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

#include <algorithm>   // std::ranges::is_sorted_until, std::ranges::move_backward, std::ranges::reverse
#include <cassert>     // assert
#include <concepts>    // std::indirect_strict_weak_order, std::random_access_iterator
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint16_t
#include <cstring>     // std::memcpy
#include <functional>  // std::ranges::less
#include <iterator>    // std::bidirectional_iterator, std::indirect_strict_weak_order,
                       // std::iter_value_t, std::next, std::prev, std::ranges::iter_move
#include <memory>      // std::addressof
#include <type_traits> // std::is_aggregate_v, std::is_constant_evaluated, ...
#include <utility>     // std::move, std::index_sequence, std::make_index_sequence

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
template <class InputIt>
inline constexpr bool is_proxy_iterator_v =
    !std::is_reference_v<std::iter_reference_t<InputIt>> ||
    !std::is_same_v<std::remove_cvref_t<std::iter_reference_t<InputIt>>, std::iter_value_t<InputIt>>;

template <
    std::bidirectional_iterator BiIter,
    std::indirect_strict_weak_order<BiIter> Compare = std::ranges::less>
constexpr void insertion_sort(BiIter first, BiIter last, Compare comp = {});

template <
    std::size_t N,
    std::random_access_iterator RandIt,
    std::indirect_strict_weak_order<RandIt> Compare = std::ranges::less>
constexpr void network_sort(RandIt first, RandIt last, Compare comp = {});

template <
    std::random_access_iterator RandIt,
    std::indirect_strict_weak_order<RandIt> Compare = std::ranges::less>
constexpr void small_sort(RandIt first, RandIt last, Compare comp = {});

// ---------------------------------------------------------------------------
// Small sort detail
// ---------------------------------------------------------------------------

namespace small_sort_detail
{
template <class InputIt>
inline constexpr bool is_memcpy_swap_v =
    (sizeof(std::iter_value_t<InputIt>) > 2 * sizeof(void *)) &&
    std::is_trivially_copyable_v<std::iter_value_t<InputIt>> &&
    std::is_aggregate_v<std::iter_value_t<InputIt>> &&
    !is_proxy_iterator_v<InputIt>;

template <class InputIt>
inline constexpr bool is_branchless_swap_v =
#if defined(_MSC_VER) && !defined(__clang__)
    // MSVC selects floating-point values through memory and branches instead
    // of emitting register conditional moves, which makes unconditional
    // swaps slower than the branchy fallback for these types.
    !std::is_floating_point_v<std::iter_value_t<InputIt>> &&
#endif
    (sizeof(std::iter_value_t<InputIt>) <= 2 * sizeof(void *)) &&
    std::is_trivially_copyable_v<std::iter_value_t<InputIt>> &&
    std::is_trivially_copy_assignable_v<std::iter_value_t<InputIt>>;

// GCC's tree-SRA decomposes a 64-byte aggregate temporary into vpinsrq /
// vinserti128 fragment reassembly when std::swap's move sequence is visible.
// Copying through an unsigned char buffer keeps the transfer as two 32-byte
// vector moves, the same shape libstdc++'s own std::swap uses.
template <std::forward_iterator ForwardIt>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::forceinline, gnu::always_inline]]
#endif
constexpr void iter_swap_wrapper(ForwardIt a, ForwardIt b)
{
#if defined(__GNUC__) && !defined(__clang__)
  using value_type = std::iter_value_t<ForwardIt>;
  if constexpr (is_memcpy_swap_v<ForwardIt>) {
    if (!std::is_constant_evaluated()) {
      alignas(alignof(value_type)) unsigned char tmp[sizeof(value_type)];
      std::memcpy(tmp, std::addressof(*a), sizeof(value_type));
      std::memcpy(std::addressof(*a), std::addressof(*b), sizeof(value_type));
      std::memcpy(std::addressof(*b), tmp, sizeof(value_type));
      return;
    }
  }
#endif // defined(__GNUC__) && !defined(__clang__)
  std::ranges::iter_swap(a, b);
}

template <std::bidirectional_iterator BiIter, std::indirect_strict_weak_order<BiIter> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::forceinline, gnu::always_inline]]
#endif
constexpr void swap_if_less(BiIter a, BiIter b, Compare comp)
{
  using value_type = std::iter_value_t<BiIter>;

  if constexpr (is_branchless_swap_v<BiIter>) {
    value_type const va = *a;
    value_type const vb = *b;

    bool const less = comp(vb, va);

    *a = less ? vb : va;
    *b = less ? va : vb;
  } else {
    if (comp(*b, *a)) iter_swap_wrapper(a, b);
  }
}
} // namespace small_sort_detail

// ---------------------------------------------------------------------------
// Insertion sort detail
// ---------------------------------------------------------------------------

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

template <std::size_t Index, std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
#if !defined(DEBUG) && !defined(_DEBUG)
[[msvc::forceinline, gnu::always_inline]]
#endif
constexpr void insert_sorted_element(RandIt first, Compare comp)
{
  if constexpr (Index > 0) {
    constexpr auto off = static_cast<std::iter_difference_t<RandIt>>(Index);
    if (comp(*(first + off), *(first + off - 1))) {
      small_sort_detail::iter_swap_wrapper(first + off, first + off - 1);
      insert_sorted_element<Index - 1>(first, comp);
    }
  }
}

template <std::bidirectional_iterator BiIter, std::indirect_strict_weak_order<BiIter> Compare>
constexpr void insert_sorted_tail(BiIter first, BiIter mid, BiIter last, Compare comp)
{
  using value_type = std::iter_value_t<BiIter>;

  assert(last - first >= 2 && "insertion_sort requires the range to contain at least 2 elements");

  BiIter start = (mid == first) ? std::next(first) : mid;
  for (BiIter prev = std::prev(start), current = start; current != last; prev = current, ++current) {
    if (!comp(*current, *prev)) continue;

    value_type value { std::ranges::iter_move(current) };
    if (comp(value, *first)) {
      if constexpr (!is_proxy_iterator_v<BiIter>) {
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

/// @brief Inserts the tail after a sorted prefix with binary search.
///
/// @details
/// Same contract as `insert_sorted_tail`, but finds each insertion point in
/// `[first, current)` with an upper-bound binary search: O(log n) comparisons
/// per element instead of up to O(n). Element shifts are unchanged, so this
/// is for comparison-expensive, cheap-to-move types such as `std::string`.
///
/// @tparam RandIt   Random-access iterator type.
/// @tparam Compare  Strict weak ordering callable.
/// @param first     Inclusive start of the range.
/// @param mid       Start of the tail; `[first, mid)` must be nondecreasing.
/// @param last      Exclusive end of the range.
/// @param comp      Comparison functor.
template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
constexpr void binary_insert_sorted_tail(RandIt first, RandIt mid, RandIt last, Compare comp)
{
  using value_type = std::iter_value_t<RandIt>;

  assert(last - first >= 2 && "binary_insert_sorted_tail requires the range to contain at least 2 elements");

  RandIt start = (mid == first) ? std::next(first) : mid;

  for (RandIt current = start; current != last; ++current) {
    if (!comp(*current, *std::prev(current))) continue;

    value_type value { std::ranges::iter_move(current) };

    RandIt lo = first;
    RandIt hi = current;
    while (lo < hi) {
      RandIt m = lo + (hi - lo) / 2;
      if (comp(value, *m)) {
        hi = m;
      } else {
        lo = std::next(m);
      }
    }

    if constexpr (!is_proxy_iterator_v<RandIt>) {
      std::ranges::move_backward(lo, current, std::next(current));
    } else {
      for (RandIt dest = current; dest != lo;) {
        RandIt source = std::prev(dest);
        *dest         = std::ranges::iter_move(source);
        dest          = source;
      }
    }

    *lo = std::move(value);
  }
}

/// @brief Bounded insertion sort that reports whether it finished the range.
///
/// @details
/// Ported from libc++'s `__insertion_sort_incomplete`. Ranges of up to five
/// elements are sorted exactly by the `network_sort` sorting networks. Longer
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
    small_sort_detail::swap_if_less(first, first + 1, comp);
    return true;
  case 3 :
    network_sort<3>(first, last, comp);
    return true;
  case 4 :
    network_sort<4>(first, last, comp);
    return true;
  case 5 :
    network_sort<5>(first, last, comp);
    return true;
  }

  // Seed the sorted prefix with the first three elements; `j` is its tail.
  auto j = first + 2;
  network_sort<3>(first, first + 3, comp);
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
      if (++moved_count == 8) [[unlikely]]
        return ++i == last;
    }
    // Whether a shift happened or not, the scanned element is the new prefix tail.
    j = i;
  }
  return true;
}
} // namespace insertion_sort_detail

// ---------------------------------------------------------------------------
// Insertion sort
// ---------------------------------------------------------------------------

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
    std::indirect_strict_weak_order<BiIter> Compare>
constexpr void insertion_sort(BiIter first, BiIter last, Compare comp)
{
  using value_type = std::iter_value_t<BiIter>;
  if (first == last) return;

  BiIter current { std::next(first) };
  if (current == last) return;

  BiIter prev { first };
  if (BiIter tail { std::prev(last) }; comp(*tail, *first)) {
    for (; current != last && comp(*current, *prev); prev = current, ++current);

    if constexpr (!is_proxy_iterator_v<BiIter>) {
      std::ranges::reverse(first, current);
    } else {
      for (BiIter a = first, b = current; a != b && a != --b; ++a) {
        small_sort_detail::iter_swap_wrapper(a, b);
      }
    }
    if (current == last) return;
  }

  for (; current != last; prev = current, ++current) {
    if (!comp(*current, *prev)) continue;
    value_type value { std::ranges::iter_move(current) };
    if (comp(value, *first)) {
      if constexpr (!is_proxy_iterator_v<BiIter>) {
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

template <std::size_t N, std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare, std::size_t... I>
constexpr void insertion_sort_unrolled(RandIt first, Compare comp, std::index_sequence<I...>)
{
  (insertion_sort_detail::insert_sorted_element<I>(first, comp), ...);
}

// ---------------------------------------------------------------------------
// Network sort detail
// ---------------------------------------------------------------------------

namespace network_sort_detail
{
// clang-format off
// 
// Best-known networks for sizes 2..32 from
// https://bertdobbelaere.github.io/network_sort.html.
// Each compare-exchange pair is packed as (left << 5) | right.
inline constexpr std::uint16_t kNetworkPairs[] {
  // N=2
  1,
  // N=3
  2, 1, 34,
  // N=4
  2, 35, 1, 67, 34,
  // N=5
  3, 36, 2, 35, 1, 68, 34, 100, 67,
  // N=6
  5, 35, 68, 34, 100, 3, 69, 1, 67, 133, 34, 100,
  // N=7
  6, 67, 133, 2, 36, 102, 1, 69, 100, 34, 134, 67, 133, 34, 100, 166,
  // N=8
  2, 35, 134, 167, 4, 37, 70, 103, 1, 67, 133, 199, 68, 101, 36, 102,
  34, 100, 166,
  // N=9
  3, 39, 69, 136, 7, 68, 104, 166, 2, 35, 133, 232, 36, 102, 167, 1,
  68, 101, 200, 67, 133, 199, 34, 100, 166,
  // N=10
  8, 41, 71, 101, 134, 2, 36, 168, 233, 3, 68, 167, 201, 1, 102, 265,
  37, 67, 136, 199, 34, 101, 134, 232, 67, 133, 199, 100, 166,
  // N=11
  9, 38, 68, 103, 168, 1, 101, 138, 201, 232, 35, 69, 135, 266, 4, 34,
  103, 169, 200, 1, 70, 133, 232, 298, 68, 102, 167, 265, 34, 100, 166, 232,
  67, 133, 199,
  // N=12
  8, 39, 70, 107, 138, 169, 1, 69, 100, 201, 232, 331, 2, 38, 170, 299,
  3, 34, 134, 167, 267, 298, 36, 101, 200, 234, 35, 69, 201, 266, 67, 133,
  199, 265, 134, 167, 100, 166, 232,
  // N=13
  12, 42, 73, 103, 171, 200, 38, 67, 139, 233, 266, 4, 34, 102, 232, 298,
  364, 134, 169, 267, 332, 5, 104, 135, 203, 298, 1, 69, 201, 232, 331, 35,
  68, 166, 298, 34, 100, 167, 200, 67, 133, 199, 265, 100, 166,
  // N=14
  1, 67, 133, 199, 265, 331, 397, 2, 35, 136, 169, 332, 365, 4, 34, 103,
  168, 202, 301, 364, 6, 37, 105, 138, 237, 268, 74, 107, 134, 233, 35, 72,
  171, 199, 332, 36, 70, 101, 235, 266, 300, 68, 102, 168, 234, 299, 100, 166,
  232, 298, 199,
  // N=15
  34, 106, 142, 168, 205, 236, 299, 14, 37, 72, 103, 201, 332, 365, 7, 38,
  73, 138, 171, 269, 398, 6, 68, 101, 235, 266, 300, 430, 3, 34, 135, 169,
  200, 331, 397, 1, 67, 134, 233, 332, 365, 34, 101, 266, 364, 100, 166, 232,
  298, 67, 133, 199, 265, 331, 166, 232,
  // N=16
  13, 44, 79, 110, 136, 166, 235, 298, 5, 39, 73, 100, 205, 270, 335, 364,
  1, 67, 133, 200, 233, 331, 397, 463, 2, 35, 138, 171, 199, 265, 398, 431,
  34, 108, 134, 167, 266, 299, 430, 36, 70, 168, 234, 301, 366, 68, 102, 300,
  365, 101, 200, 233, 332, 100, 166, 232, 298, 364, 199, 265,
  // N=17
  11, 47, 74, 101, 134, 268, 304, 430, 6, 45, 72, 142, 175, 235, 8, 103,
  137, 208, 331, 398, 2, 36, 166, 237, 265, 332, 366, 496, 3, 69, 203, 234,
  301, 399, 464, 1, 100, 170, 201, 232, 367, 430, 34, 103, 136, 204, 365, 463,
  35, 71, 133, 299, 332, 430, 67, 134, 167, 266, 100, 200, 233, 332, 166, 232,
  298, 364, 133, 199, 265, 331, 397,
  // N=18
  1, 67, 133, 199, 265, 331, 397, 463, 529, 2, 35, 140, 173, 200, 299, 464,
  497, 14, 48, 79, 113, 6, 42, 73, 240, 271, 369, 36, 105, 167, 270, 332,
  432, 1, 69, 109, 142, 233, 266, 399, 529, 34, 101, 134, 365, 398, 496, 136,
  172, 202, 235, 301, 36, 72, 102, 167, 303, 332, 366, 432, 68, 168, 202, 235,
  300, 431, 101, 200, 234, 299, 398, 100, 166, 232, 298, 364, 430,
  // N=19
  12, 36, 72, 101, 209, 235, 302, 333, 496, 2, 39, 102, 139, 177, 268, 335,
  432, 466, 106, 142, 175, 205, 233, 369, 530, 7, 42, 134, 303, 368, 401, 430,
  3, 70, 167, 267, 400, 40, 73, 100, 207, 237, 331, 402, 35, 69, 201, 236,
  266, 366, 562, 1, 67, 136, 202, 300, 463, 529, 34, 168, 199, 299, 333, 464,
  497, 102, 133, 233, 266, 364, 430, 496, 100, 166, 232, 298, 365, 398, 67, 133,
  199, 265, 331, 397, 463,
  // N=20
  3, 39, 69, 136, 201, 333, 367, 402, 465, 531, 14, 43, 80, 113, 140, 179,
  202, 239, 274, 301, 4, 34, 104, 167, 368, 398, 499, 562, 38, 76, 101, 139,
  241, 271, 434, 464, 1, 70, 234, 300, 433, 595, 38, 169, 235, 268, 334, 434,
  101, 135, 266, 299, 399, 464, 35, 68, 167, 202, 301, 398, 497, 530, 34, 100,
  199, 265, 331, 397, 496, 562, 67, 134, 168, 233, 332, 366, 431, 529, 133, 200,
  234, 300, 365, 463, 100, 166, 232, 298, 364, 430, 496,
  // N=21
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 2, 35, 134, 167, 266, 299,
  398, 431, 530, 563, 8, 41, 74, 107, 140, 173, 206, 239, 4, 37, 103, 212,
  268, 301, 334, 499, 70, 114, 244, 80, 102, 178, 241, 372, 2, 104, 204, 234,
  304, 367, 433, 466, 628, 39, 67, 137, 331, 432, 498, 563, 36, 170, 205, 232,
  366, 400, 497, 595, 34, 100, 166, 332, 365, 464, 562, 67, 133, 201, 331, 397,
  463, 529, 199, 265, 496, 134, 232, 300, 431, 100, 167, 266, 299, 398, 166, 232,
  298, 364, 430,
  // N=22
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 2, 35, 134, 167, 268,
  301, 464, 497, 596, 629, 4, 37, 70, 103, 266, 300, 365, 466, 499, 532, 565,
  14, 47, 82, 115, 144, 177, 212, 245, 299, 332, 72, 107, 201, 338, 399, 435,
  2, 42, 112, 178, 206, 239, 268, 301, 372, 629, 70, 106, 136, 172, 304, 370,
  433, 499, 36, 237, 270, 300, 564, 34, 104, 134, 235, 334, 434, 497, 628, 68,
  170, 233, 368, 398, 563, 166, 232, 299, 332, 430, 496, 101, 199, 266, 300, 365,
  463, 530, 100, 166, 232, 298, 364, 430, 496, 562,
  // N=23
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 2, 35, 134, 167, 266,
  299, 398, 431, 530, 563, 694, 4, 37, 70, 103, 268, 301, 334, 367, 565, 596,
  630, 8, 41, 74, 107, 140, 173, 206, 239, 34, 178, 243, 304, 341, 404, 502,
  169, 199, 338, 373, 401, 436, 463, 113, 208, 238, 268, 499, 661, 100, 168, 202,
  300, 432, 463, 562, 629, 5, 40, 76, 105, 138, 237, 369, 464, 596, 70, 101,
  136, 235, 332, 434, 465, 500, 35, 69, 201, 234, 365, 398, 498, 529, 628, 67,
  134, 265, 364, 430, 496, 563, 100, 166, 232, 298, 397, 463, 562, 133, 199, 265,
  331, 529,
  // N=24
  20, 44, 80, 119, 134, 170, 245, 270, 303, 374, 434, 563, 3, 43, 71, 145,
  173, 211, 265, 338, 406, 463, 533, 663, 1, 68, 108, 168, 201, 234, 372, 432,
  465, 498, 629, 727, 69, 136, 203, 238, 304, 401, 499, 597, 40, 110, 135, 308,
  332, 365, 502, 531, 7, 37, 100, 203, 271, 302, 333, 401, 535, 598, 628, 2,
  38, 135, 169, 266, 431, 466, 531, 566, 695, 67, 133, 200, 233, 331, 397, 464,
  497, 595, 661, 34, 102, 138, 232, 299, 398, 435, 496, 564, 694, 67, 170, 199,
  265, 434, 463, 529, 661, 100, 167, 332, 365, 530, 628, 134, 266, 300, 366, 431,
  563, 166, 232, 298, 364, 430, 496, 562,
  // N=25
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 727, 2, 35, 134, 167,
  266, 299, 398, 431, 530, 563, 694, 760, 4, 37, 70, 103, 268, 301, 334, 367,
  597, 663, 728, 8, 41, 74, 107, 140, 173, 206, 239, 532, 566, 632, 695, 50,
  117, 183, 211, 366, 504, 48, 113, 201, 235, 435, 471, 1, 80, 104, 244, 333,
  374, 503, 34, 170, 242, 373, 500, 630, 135, 166, 306, 337, 364, 437, 463, 628,
  727, 100, 232, 298, 368, 401, 434, 629, 662, 35, 68, 171, 208, 233, 266, 397,
  467, 498, 67, 167, 201, 267, 336, 398, 497, 101, 134, 232, 299, 332, 430, 496,
  562, 135, 200, 298, 364, 431, 464, 563, 597, 133, 199, 265, 331, 397, 463, 529,
  595, 661,
  // N=26
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 727, 793, 2, 35, 134,
  167, 266, 299, 464, 497, 596, 629, 728, 761, 4, 38, 69, 103, 270, 304, 335,
  369, 598, 632, 663, 697, 18, 51, 84, 117, 150, 183, 216, 249, 300, 432, 107,
  265, 333, 399, 470, 529, 8, 41, 78, 204, 239, 338, 375, 435, 536, 569, 34,
  114, 136, 246, 565, 760, 110, 138, 178, 244, 269, 374, 401, 501, 36, 166, 233,
  266, 497, 530, 628, 696, 69, 106, 206, 301, 371, 400, 502, 663, 72, 167, 201,
  364, 430, 531, 567, 596, 68, 101, 203, 234, 304, 397, 467, 498, 662, 695, 100,
  168, 199, 299, 332, 431, 464, 564, 595, 694, 166, 232, 298, 364, 430, 496, 562,
  628, 133, 199, 265, 331, 397, 463, 529, 595, 661,
  // N=27
  1, 67, 133, 199, 265, 331, 398, 496, 562, 628, 694, 760, 826, 2, 35, 134,
  167, 266, 299, 397, 497, 530, 629, 662, 761, 794, 23, 56, 89, 122, 136, 169,
  202, 235, 430, 499, 532, 565, 598, 4, 38, 83, 116, 173, 309, 366, 400, 567,
  600, 730, 177, 208, 246, 313, 344, 399, 436, 474, 44, 143, 247, 339, 368, 434,
  664, 729, 1, 204, 267, 303, 337, 472, 533, 595, 36, 72, 107, 399, 468, 534,
  697, 69, 113, 269, 375, 694, 793, 34, 106, 166, 237, 367, 469, 599, 662, 133,
  201, 232, 433, 464, 631, 728, 68, 102, 167, 268, 298, 365, 466, 497, 531, 695,
  101, 200, 233, 332, 366, 432, 498, 563, 661, 727, 166, 267, 298, 398, 431, 562,
  629, 133, 199, 265, 331, 397, 463, 529, 596, 694, 100, 166, 232, 298, 364, 430,
  496, 562, 628,
  // N=28
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 727, 793, 859, 2, 35,
  134, 167, 266, 299, 398, 431, 530, 563, 662, 695, 794, 827, 4, 37, 70, 103,
  268, 301, 466, 499, 664, 697, 730, 763, 20, 53, 86, 119, 152, 185, 218, 251,
  305, 338, 367, 400, 34, 148, 166, 247, 268, 304, 334, 370, 433, 499, 694, 826,
  8, 41, 76, 101, 138, 208, 237, 373, 468, 505, 567, 602, 635, 728, 68, 103,
  177, 270, 299, 342, 435, 530, 664, 761, 40, 105, 171, 202, 239, 404, 534, 565,
  600, 634, 34, 134, 169, 336, 369, 398, 431, 598, 695, 826, 136, 204, 235, 334,
  433, 501, 532, 631, 68, 200, 240, 302, 332, 372, 434, 497, 629, 761, 106, 172,
  233, 365, 464, 502, 568, 596, 102, 168, 234, 300, 366, 432, 498, 564, 630, 696,
  100, 166, 232, 298, 364, 430, 496, 562, 628, 694, 760,
  // N=29
  1, 67, 133, 199, 265, 331, 397, 463, 540, 570, 601, 631, 699, 728, 2, 35,
  134, 167, 266, 299, 398, 431, 566, 595, 667, 761, 794, 4, 37, 70, 103, 268,
  301, 334, 367, 532, 562, 630, 760, 826, 892, 8, 41, 74, 107, 140, 173, 206,
  239, 530, 662, 697, 795, 860, 40, 88, 147, 180, 213, 251, 306, 343, 378, 438,
  473, 508, 529, 6, 68, 120, 170, 403, 434, 469, 505, 663, 859, 16, 38, 108,
  136, 177, 248, 468, 506, 597, 631, 827, 37, 80, 106, 201, 242, 273, 371, 430,
  502, 695, 826, 34, 101, 136, 208, 235, 305, 332, 468, 498, 632, 731, 134, 304,
  333, 371, 398, 661, 730, 760, 68, 102, 240, 265, 369, 499, 599, 793, 100, 169,
  234, 365, 400, 465, 500, 629, 728, 168, 199, 300, 331, 430, 496, 564, 595, 695,
  793, 166, 232, 298, 364, 431, 464, 562, 628, 694, 133, 199, 265, 331, 397, 463,
  529, 595, 661, 727,
  // N=30
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 727, 793, 859, 925, 2,
  35, 134, 167, 266, 299, 431, 464, 596, 629, 728, 761, 860, 893, 4, 37, 70,
  103, 270, 305, 336, 404, 435, 501, 730, 763, 796, 829, 8, 41, 78, 113, 138,
  171, 208, 410, 439, 507, 600, 633, 668, 701, 45, 76, 111, 146, 179, 212, 245,
  278, 311, 344, 377, 474, 540, 571, 4, 72, 109, 169, 214, 247, 332, 367, 466,
  538, 563, 664, 699, 829, 2, 46, 101, 136, 301, 369, 402, 508, 532, 697, 794,
  893, 68, 169, 206, 237, 266, 503, 534, 629, 664, 827, 200, 235, 334, 400, 433,
  499, 598, 695, 134, 233, 266, 365, 398, 497, 530, 629, 662, 761, 40, 114, 180,
  246, 312, 332, 378, 431, 464, 563, 700, 34, 106, 172, 238, 304, 370, 436, 502,
  568, 634, 892, 68, 102, 168, 234, 300, 366, 432, 498, 564, 630, 696, 762, 827,
  100, 166, 232, 298, 364, 430, 496, 562, 628, 694, 760, 826,
  // N=31
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 727, 793, 859, 925, 2,
  35, 134, 167, 266, 299, 398, 431, 530, 563, 662, 695, 794, 827, 926, 4, 37,
  70, 103, 268, 301, 334, 367, 532, 565, 598, 631, 796, 829, 862, 8, 41, 74,
  107, 140, 173, 206, 239, 536, 569, 602, 635, 668, 701, 734, 16, 40, 68, 108,
  170, 201, 238, 365, 568, 596, 636, 698, 729, 766, 893, 34, 101, 136, 214, 235,
  313, 332, 430, 562, 629, 664, 763, 860, 958, 49, 82, 115, 148, 170, 247, 280,
  379, 412, 445, 478, 698, 113, 144, 181, 210, 233, 276, 346, 375, 441, 476, 507,
  728, 36, 104, 176, 241, 309, 342, 371, 404, 472, 506, 764, 894, 69, 232, 306,
  369, 400, 438, 468, 499, 760, 861, 68, 204, 304, 331, 433, 466, 502, 633, 661,
  893, 166, 268, 298, 365, 464, 497, 596, 631, 694, 826, 101, 199, 265, 332, 366,
  432, 498, 564, 629, 727, 793, 860, 100, 166, 232, 298, 364, 430, 496, 562, 628,
  694, 760, 826, 892,
  // N=32
  1, 67, 133, 199, 265, 331, 397, 463, 529, 595, 661, 727, 793, 859, 925, 991,
  2, 35, 134, 167, 266, 299, 398, 431, 530, 563, 662, 695, 794, 827, 926, 959,
  4, 37, 70, 103, 268, 301, 334, 367, 532, 565, 598, 631, 796, 829, 862, 895,
  8, 41, 74, 107, 140, 173, 206, 239, 536, 569, 602, 635, 668, 701, 734, 767,
  16, 40, 68, 108, 170, 201, 238, 365, 511, 568, 596, 636, 698, 729, 766, 893,
  34, 101, 136, 214, 235, 313, 332, 430, 562, 629, 664, 763, 860, 958, 49, 82,
  115, 148, 170, 247, 280, 379, 412, 445, 478, 698, 113, 144, 181, 210, 233, 276,
  346, 375, 441, 476, 507, 728, 36, 104, 176, 241, 309, 342, 371, 404, 472, 506,
  764, 894, 69, 232, 306, 369, 400, 438, 468, 499, 760, 861, 68, 204, 304, 331,
  433, 466, 502, 633, 661, 893, 166, 268, 298, 365, 464, 497, 596, 631, 694, 826,
  101, 199, 265, 332, 366, 432, 498, 564, 629, 727, 793, 860, 100, 166, 232, 298,
  364, 430, 496, 562, 628, 694, 760, 826, 892,
};

// Start offset of each network N = 2..32; the final entry is the pair count.
inline constexpr std::uint16_t kNetworkOffsets[] {
  0, 1, 4, 9, 18, 30, 46, 65, 90, 119, 154, 193, 238, 289, 345, 405,
  476, 553, 638, 729, 828, 934, 1048, 1168, 1298, 1436, 1583, 1738, 1902, 2074, 2254, 2439,
};

template <std::size_t N, class Sequence>
struct network_applier;

template <std::size_t N, std::size_t... Index>
struct network_applier<N, std::index_sequence<Index...>>
{
  template <std::random_access_iterator RandIt, std::indirect_strict_weak_order<RandIt> Compare>
  static constexpr void run(RandIt first, Compare comp)
  {
    constexpr std::size_t offset = kNetworkOffsets[N - 2];
    using difference_type        = std::iter_difference_t<RandIt>;

    (small_sort_detail::swap_if_less(first + static_cast<difference_type>(kNetworkPairs[offset + Index] >> 5),
                                     first + static_cast<difference_type>(kNetworkPairs[offset + Index] & 31), comp),
     ...);
  }
};

// clang-format on
} // namespace network_sort_detail

// ---------------------------------------------------------------------------
// Network sort
// ---------------------------------------------------------------------------

/**
 * @brief Sorts a fixed-size range with a sorting network.
 *
 * @details
 * Applies the best-known `N`-element comparator network for N in 2..32 to
 * the first `N` elements of `[first, last)`. When N >= 9 and
 * `small_sort_detail::is_branchless_swap_v<RandIt>` is false, the range is
 * first checked with `std::ranges::is_sorted_until`: an already-sorted
 * range returns early, and a range whose unsorted suffix has at most three
 * elements is finished by `insertion_sort_detail::insert_sorted_tail`
 * instead of the network. A sorted prefix covering at least two thirds of
 * the range is also finished by the insertion tail: the scan has already
 * paid for the prefix, and rerunning the whole network would redo it. Each
 * network is expanded at compile time from the compare-exchange pairs in
 * `network_sort_detail::kNetworkPairs`.
 *
 * @tparam N        Number of elements the network sorts (2..32).
 * @tparam RandIt   Random-access iterator type.
 * @tparam Compare  Strict weak ordering callable (default: `std::ranges::less`).
 * @param first     Inclusive start of the range.
 * @param last      Exclusive end of the range; must be at least `first + N`.
 * @param comp      Comparison functor returning `true` when the first argument
 *                  is ordered before the second.
 */
template <
    std::size_t N,
    std::random_access_iterator RandIt,
    std::indirect_strict_weak_order<RandIt> Compare>
constexpr void network_sort(RandIt first, RandIt last, Compare comp)
{
  static_assert(N <= 32, "network_sort supports at most 32 elements");

  if constexpr (N >= 9 && !small_sort_detail::is_branchless_swap_v<RandIt>) {
    RandIt const pos = std::ranges::is_sorted_until(first, last, comp);
    if (pos == last) return;

    if constexpr (std::indirectly_movable_storable<RandIt, RandIt>) {
      constexpr std::iter_difference_t<RandIt> tail_limit = 3;
      auto const tail_size = last - pos;
      // A prefix at least twice as long as the tail: the scan already paid
      // for the prefix, so insertion beats rerunning the whole network.
      if (tail_size <= tail_limit || pos - first >= tail_size * 2) {
        insertion_sort_detail::insert_sorted_tail(first, pos, last, comp);
        return;
      }
    }
  } else {
    if (first == last) return;
  }
  constexpr std::size_t offset = network_sort_detail::kNetworkOffsets[N - 2];
  constexpr std::size_t count  = network_sort_detail::kNetworkOffsets[N - 1] - offset;
  network_sort_detail::network_applier<N, std::make_index_sequence<count>>::run(first, comp);
}

// ---------------------------------------------------------------------------
// Small sort
// ---------------------------------------------------------------------------

/**
 * @brief Sorts a small range with a sorting network and an insertion tail.
 *
 * @details
 * Dispatches on the range length. Sizes 0..1 return immediately; size 2 is
 * a single compare-exchange and sizes 3..8 use the matching
 * `network_sort<N>` directly. Sizes 9..12, 13..16 and 17..20 first sort a
 * 9-, 13- or 17-element prefix with `network_sort`, then finish the
 * remaining at most three elements with
 * `insertion_sort_detail::insert_sorted_tail`. This is the leaf sort used
 * by `sort_detail::ipnsort` for ranges of at most 20 elements. For larger
 * ranges only the insertion-tail path runs.
 *
 * @tparam RandIt   Random-access iterator type.
 * @tparam Compare  Strict weak ordering callable (default: `std::ranges::less`).
 * @param first     Inclusive start of the range.
 * @param last      Exclusive end of the range.
 * @param comp      Comparison functor returning `true` when the first argument
 *                  is ordered before the second.
 */
template <
    std::random_access_iterator RandIt,
    std::indirect_strict_weak_order<RandIt> Compare>
constexpr void small_sort(RandIt first, RandIt last, Compare comp)
{
  using difference_type      = std::iter_difference_t<RandIt>;
  difference_type const size = last - first;
  if (size <= 1) return;

  difference_type presorted = 1;
  switch (size) {
  case 2 : {
    small_sort_detail::swap_if_less(first, first + 1, comp);
    return;
  }
  case 3 : {
    network_sort<3>(first, last, comp);
    return;
  }
  case 4 : {
    network_sort<4>(first, last, comp);
    return;
  }
  case 5 : {
    network_sort<5>(first, last, comp);
    return;
  }
  case 6 : {
    network_sort<6>(first, last, comp);
    return;
  }
  case 7 : {
    network_sort<7>(first, last, comp);
    return;
  }
  case 8 : {
    network_sort<8>(first, last, comp);
    return;
  }
  case 9 :
  case 10 :
  case 11 :
  case 12 : {
    network_sort<9>(first, last, comp);
    presorted = 9;
    break;
  }
  case 13 :
  case 14 :
  case 15 :
  case 16 : {
    network_sort<13>(first, last, comp);
    presorted = 13;
    break;
  }
  case 17 :
  case 18 :
  case 19 :
  case 20 : {
    network_sort<17>(first, last, comp);
    presorted = 17;
    break;
  }
  }

  insertion_sort_detail::insert_sorted_tail(first, first + presorted, last, comp);
}
} // namespace stdex

#if defined(__clang__)
#  pragma clang diagnostic pop
#elif defined(__GNUC__)
#  pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#  pragma warning(pop)
#endif
