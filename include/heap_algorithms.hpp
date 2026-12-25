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
#include <iterator>    // std::iter_difference_t, std::iter_value_t, std::random_access_iterator,
                       // std::ranges::iter_move
#include <type_traits> // std::is_trivially_copyable_v
#include <utility>     // std::move

namespace stdex
{
namespace heap_algorithms_detail
{
template <bool BothChildrenExist, std::random_access_iterator RandIt, class Compare>
constexpr void heap_sift_down_impl(RandIt first, std::iter_difference_t<RandIt> count,
                                   std::iter_difference_t<RandIt> start, Compare comp)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  assert(count >= 2 && start >= 0 && start < count);
  if constexpr (BothChildrenExist) assert((count & 1) != 0);

  difference_type const last_parent = count / 2 - 1;

  difference_type child = 2 * start + 1;
  if constexpr (BothChildrenExist) {
    child += static_cast<difference_type>(comp(first[child], first[child + 1]));
  } else if (child + 1 < count && comp(first[child], first[child + 1])) {
    ++child;
  }

  // The reverse comparison also stops for equivalent keys.  comp(child, start)
  // is false for them and would let every equal key slide down to a leaf.
  if (!comp(first[start], first[child])) return;

  value_type top = std::ranges::iter_move(first + start);
  do {
    first[start] = std::ranges::iter_move(first + child);
    start        = child;
    if (last_parent < child) break;

    child = 2 * child + 1;
    if constexpr (BothChildrenExist) {
      child += static_cast<difference_type>(comp(first[child], first[child + 1]));
    } else if (child + 1 < count && comp(first[child], first[child + 1])) {
      ++child;
    }
  } while (comp(top, first[child]));
  first[start] = std::move(top);
}

template <std::random_access_iterator RandIt, class Compare>
constexpr RandIt heap_floyd_sift_down_impl(RandIt first, std::iter_difference_t<RandIt> count,
                                           std::iter_difference_t<RandIt> start, Compare comp)
{
  using difference_type = std::iter_difference_t<RandIt>;

  assert(count >= 2 && start >= 0 && start < count);
  difference_type const last_parent = count / 2 - 1;
  RandIt hole                       = first + start;
  RandIt child_it                   = first + start;
  difference_type child             = start;
  while (true) {
    child_it += static_cast<difference_type>(child + 1);
    child = 2 * child + 1;
    if (child + 1 < count && comp(*child_it, *(child_it + 1))) {
      ++child_it;
      ++child;
    }
    *hole = std::ranges::iter_move(child_it);
    hole  = child_it;
    if (child > last_parent) return hole;
  }
}
} // namespace heap_algorithms_detail

/**
 * @brief Sift the element at `start` down to restore heap order.
 *
 * @details Complete operation: saves `first[start]` as `top`, moves children
 * up along the path, then places `top` back at its final position. On return
 * the heap order is restored and no hole remains for the caller to handle.
 *
 * @tparam RandIt   random access iterator type
 * @tparam Compare  comparison type
 * @param first     beginning of the heap range
 * @param count     number of elements in the heap
 * @param start     index of the element to sift down
 * @param comp      comparison object
 */
template <std::random_access_iterator RandIt, class Compare>
constexpr void heap_sift_down(RandIt first, std::iter_difference_t<RandIt> count,
                              std::iter_difference_t<RandIt> start, Compare comp)
{
  if (count < 2) return;
  assert(start >= 0 && start < count);
  if (count / 2 - 1 < start) return;

  // An odd-sized complete binary tree has two children for every internal
  // node, so the single-child test can be compiled out for that case.
  if ((count & 1) != 0) {
    heap_algorithms_detail::heap_sift_down_impl<true>(first, count, start, comp);
  } else {
    heap_algorithms_detail::heap_sift_down_impl<false>(first, count, start, comp);
  }
}

/**
 * @brief Floyd-style sift-down from `start` to a leaf, returning the hole.
 *
 * @details Half operation (down-only): moves children up along the path to a
 * leaf without placing the saved value back. Returns an iterator to the hole
 * so the caller can decide how to place the displaced value, typically by
 * sifting up from the hole.
 *
 * @tparam RandIt   random access iterator type
 * @tparam Compare  comparison type
 * @param first     beginning of the heap range
 * @param count     number of elements in the heap
 * @param comp      comparison object
 * @return iterator to the hole left at the leaf
 */
template <std::random_access_iterator RandIt, class Compare>
constexpr RandIt heap_floyd_sift_down(RandIt first, std::iter_difference_t<RandIt> count, Compare comp)
{
  if (count < 2) return first;
  return heap_algorithms_detail::heap_floyd_sift_down_impl(first, count, 0, comp);
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void heap_push(RandIt first, RandIt last, Compare comp)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  if (last - first <= 1) return;
  difference_type hole = last - first - 1;
  value_type value     = std::ranges::iter_move(first + hole);
  // hole > 0 inside the loop, so hole - 1 is non-negative: shift instead of
  // signed division, whose negative-fixup branch would sit in the hot loop.
  while (hole > 0) {
    difference_type const parent = (hole - 1) >> 1;
    if (!comp(first[parent], value)) break;
    first[hole] = std::ranges::iter_move(first + parent);
    hole        = parent;
  }
  first[hole] = std::move(value);
}

/**
 * @brief Sift the element at `last - 1` up to restore heap order.
 *
 * @details Complete operation: saves `first[last - 1]` as `value`, moves
 * parents down along the path, then places `value` back at its final
 * position. On return the heap order is restored and no hole remains for
 * the caller to handle.
 *
 * @tparam RandIt   random access iterator type
 * @tparam Compare  comparison type
 * @param first     beginning of the heap range
 * @param last      one past the end of the heap range
 * @param comp      comparison object
 */
template <std::random_access_iterator RandIt, class Compare>
constexpr void heap_sift_up(RandIt first, RandIt last, Compare comp)
{
  heap_push(first, last, comp);
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void heap_pop(RandIt first, RandIt last, Compare comp)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  difference_type const count = last - first;
  if (count <= 1) return;

  --last;
  value_type value = std::ranges::iter_move(last);
  *last            = std::ranges::iter_move(first);

  difference_type hole = 0, index = 0;
  difference_type const last_parent = count / 2 - 1;

  while (index < last_parent) {
    index = 2 * index + 2;
    if (comp(first[index], first[index - 1])) --index;
    first[hole] = std::ranges::iter_move(first + index);
    hole        = index;
  }

  if (index == last_parent && ((count - 1) & 1) == 0) {
    first[hole] = std::ranges::iter_move(first + (count - 2));
    hole        = count - 2;
  }

  // hole > 0 inside the loop, so hole - 1 is non-negative: shift instead of
  // signed division, whose negative-fixup branch would sit in the hot loop.
  while (hole > 0) {
    difference_type const parent = (hole - 1) >> 1;
    if (!comp(first[parent], value)) break;
    first[hole] = std::ranges::iter_move(first + parent);
    hole        = parent;
  }
  first[hole] = std::move(value);
}

/**
 * @brief Replace the heap top with value and restore heap order.
 *
 * @details Combines std::pop_heap and std::push_heap without the temporary
 * layout changes of either: the old top is returned and value is sifted down
 * from the root in one pass.
 */
template <std::random_access_iterator RandIt, class Compare>
constexpr std::iter_value_t<RandIt> heap_replace_top(RandIt first, RandIt last, std::iter_value_t<RandIt> value, Compare comp)
{
  using value_type      = std::iter_value_t<RandIt>;
  using difference_type = std::iter_difference_t<RandIt>;

  difference_type const count = last - first;
  assert(count >= 1);
  value_type top = std::ranges::iter_move(first);
  if (count > 1) {
    *first = std::move(value);
    heap_sift_down(first, count, 0, comp);
  } else {
    *first = std::move(value);
  }
  return top;
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void heap_make(RandIt first, RandIt last, Compare comp)
{
  using value_type          = std::iter_value_t<RandIt>;
  using difference_type     = std::iter_difference_t<RandIt>;
  using unsigned_difference = std::make_unsigned_t<difference_type>;

  difference_type const count = last - first;
  if (count <= 1) return;

  if constexpr (std::is_trivially_copyable_v<value_type>) {
    difference_type const sift_down_count = (count & 1) != 0 ? count : count - 1;
    for (unsigned_difference start = static_cast<unsigned_difference>(sift_down_count / 2); start-- > 0;) {
      heap_algorithms_detail::heap_sift_down_impl<true>(first, sift_down_count, static_cast<difference_type>(start), comp);
    }
    if ((count & 1) == 0) heap_push(first, last, comp);
  } else {
    // Non-trivially copyable elements: Floyd sift-down (descend to a leaf with
    // one comparison per level, then sift the displaced value up) instead of
    // the early-exit sift-down above. With a single value comparison per level
    // on the descent this does ~25% fewer comparisons for the same moves, which
    // is what std::make_heap does and what matters for expensive compares.
    for (unsigned_difference start = static_cast<unsigned_difference>(count / 2); start-- > 0;) {
      auto const top       = static_cast<difference_type>(start);
      value_type value     = std::ranges::iter_move(first + top);
      RandIt const hole_it = heap_algorithms_detail::heap_floyd_sift_down_impl(first, count, top, comp);
      difference_type hole = hole_it - first;
      while (hole > top) {
        difference_type const parent = (hole - 1) >> 1;
        if (!comp(first[parent], value)) break;
        first[hole] = std::ranges::iter_move(first + parent);
        hole        = parent;
      }
      first[hole] = std::move(value);
    }
  }
}

template <std::random_access_iterator RandIt, class Compare>
constexpr void heap_sort(RandIt first, RandIt last, Compare comp)
{
  using difference_type     = std::iter_difference_t<RandIt>;
  using unsigned_difference = std::make_unsigned_t<difference_type>;

  difference_type const count = last - first;
  if (count < 2) return;

  heap_make(first, last, comp);
  RandIt heap_last = last;
  for (unsigned_difference remaining = static_cast<unsigned_difference>(count); remaining > 1; --remaining, --heap_last) {
    heap_pop(first, heap_last, comp);
  }
}
} // namespace stdex
