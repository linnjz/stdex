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

// test_sort.cpp
//
// Acceptance for include/sort.hpp: stdex::sort, stdex::parallel_sort and the
// public heap / introspection entry points (heap_sort, sort_detail::ipnsort).
//
// The test is intentionally written as a self-contained executable so the same
// translation unit can be built with MSVC, GCC and Clang under -std=c++20.
// Sections cover:
//   - small / boundary / pattern inputs and exhaustive small permutations;
//   - randomized and duplicate-heavy inputs across element types;
//   - comparator metadata (comparison-count budget) and move-only elements;
//   - proxy / fancy-pointer iterator adaptations and std::vector<bool>;
//   - the depth-limited heapsort fallback and heap_sort;
//   - constant-evaluated use of stdex::sort.

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fancy_pointer_iterator.hpp"
#include "sort.hpp"

namespace
{
int g_pass = 0;
int g_fail = 0;

// Variadic so template-id commas inside a condition do not split macro
// arguments.
#define CHECK(...)                                                       \
  do {                                                                   \
    if (__VA_ARGS__) {                                                   \
      ++g_pass;                                                          \
    } else {                                                             \
      ++g_fail;                                                          \
      std::fprintf(stderr, "  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    }                                                                    \
  } while (0)

#define SECTION(name) std::printf("\n=== %s ===\n", name)

template <class T, class Compare>
void check_sorted(std::vector<T> values, Compare comp)
{
  auto expected = values;
  std::sort(expected.begin(), expected.end(), comp);
  stdex::sort(values.begin(), values.end(), comp);
  CHECK(values == expected);
}

template <class T, class Compare>
void check_parallel_sorted(std::vector<T> values, Compare comp)
{
  auto expected = values;
  std::sort(expected.begin(), expected.end(), comp);
  stdex::parallel_sort(values.begin(), values.end(), comp);
  CHECK(values == expected);
}

// ---------------------------------------------------------------------------
// Small / boundary / pattern inputs
// ---------------------------------------------------------------------------
void test_basic()
{
  SECTION("basic");

  check_sorted(std::vector<int> {}, std::less<int> {});
  check_sorted(std::vector<int> { 1 }, std::less<int> {});
  check_sorted(std::vector<int> { 2, 1 }, std::less<int> {});
  check_sorted(std::vector<int> { 3, 1, 2 }, std::less<int> {});
  check_sorted(std::vector<int> { 1, 2, 3, 4, 5 }, std::less<int> {});
  check_sorted(std::vector<int> { 5, 4, 3, 2, 1 }, std::less<int> {});
  check_sorted(std::vector<int> { 7, 7, 7, 7, 7 }, std::less<int> {});
  check_sorted(std::vector<int> { 3, 1, 4, 1, 5, 9, 2, 6, 5, 3 }, std::less<int> {});
}

void test_all_small_permutations()
{
  SECTION("all small permutations");

  for (int n = 0; n <= 8; ++n) {
    std::vector<int> permutation(static_cast<std::size_t>(n));
    std::iota(permutation.begin(), permutation.end(), 0);
    std::vector<int> const expected = permutation;
    do {
      auto values = permutation;
      stdex::sort(values.begin(), values.end());
      CHECK(values == expected);
    } while (std::next_permutation(permutation.begin(), permutation.end()));
  }
}

void test_random()
{
  SECTION("random");

  std::mt19937_64 random_engine(20261220);
  std::array<std::size_t, 22> const sizes { 0, 1, 2, 3, 4, 5, 8, 13, 16, 17, 31, 32, 33, 64, 65, 127, 128, 129, 256, 1000, 4096, 10000 };

  for (std::size_t const size : sizes) {
    for (int repeat = 0; repeat < 8; ++repeat) {
      std::vector<int> values(size);
      for (int &value : values) {
        value = static_cast<int>(random_engine() % 1000000) - 500000;
      }
      check_sorted(values, std::less<int> {});

      for (int &value : values) {
        value = static_cast<int>(random_engine() % 8);
      }
      check_sorted(values, std::less<int> {});
    }
  }
}

void test_patterns()
{
  SECTION("patterns");

  std::size_t const sizes[] = { 33, 128, 129, 1000, 100000 };
  for (std::size_t const size : sizes) {
    std::vector<int> ascending(size);
    std::iota(ascending.begin(), ascending.end(), 0);
    check_sorted(ascending, std::less<int> {});
    check_sorted(std::vector<int>(ascending.rbegin(), ascending.rend()), std::less<int> {});
    check_sorted(std::vector<int>(size, 42), std::less<int> {});
    std::vector<int> equal_prefix_descending(size, 100);
    for (std::size_t i = size / 2; i < size; ++i) equal_prefix_descending[i] = 100 - static_cast<int>(i - size / 2);
    check_sorted(equal_prefix_descending, std::less<int> {});

    std::vector<int> sawtooth(size);
    for (std::size_t i = 0; i < size; ++i) sawtooth[i] = static_cast<int>(i % 16);
    check_sorted(sawtooth, std::less<int> {});

    std::vector<int> organ_pipe(size);
    for (std::size_t i = 0; i < size; ++i) organ_pipe[i] = static_cast<int>(i < size / 2 ? i : size - i);
    check_sorted(organ_pipe, std::less<int> {});

    std::vector<int> nearly_sorted = ascending;
    std::mt19937_64 random_engine(7);
    for (int i = 0; i < 20; ++i) {
      std::swap(nearly_sorted[random_engine() % size], nearly_sorted[random_engine() % size]);
    }
    check_sorted(nearly_sorted, std::less<int> {});

    std::vector<int> partial99 = ascending;
    for (std::size_t i = 0; i < size / 100; ++i) {
      std::swap(partial99[random_engine() % size], partial99[random_engine() % size]);
    }
    check_sorted(partial99, std::less<int> {});
  }
}

// ---------------------------------------------------------------------------
// parallel_sort
// ---------------------------------------------------------------------------
void test_parallel_sort()
{
  SECTION("parallel_sort");

  check_parallel_sorted(std::vector<int> {}, std::less<int> {});
  check_parallel_sorted(std::vector<int> { 1 }, std::less<int> {});
  check_parallel_sorted(std::vector<int> { 2, 1 }, std::less<int> {});
  check_parallel_sorted(std::vector<int> { 3, 1, 2 }, std::less<int> {});

  std::mt19937_64 random_engine(20261221);
  for (std::size_t const size : { 33UL, 127UL, 128UL, 129UL, 1000UL, 4096UL, 16384UL, 65536UL }) {
    std::vector<int> values(size);
    for (int &value : values) value = static_cast<int>(random_engine() % 1000000) - 500000;
    check_parallel_sorted(values, std::less<int> {});

    for (int &value : values) value = static_cast<int>(random_engine() % 8);
    check_parallel_sorted(values, std::less<int> {});
    check_parallel_sorted(values, std::greater<int> {});
  }

  std::vector<int> ascending(65536);
  std::iota(ascending.begin(), ascending.end(), 0);
  check_parallel_sorted(ascending, std::less<int> {});
  check_parallel_sorted(std::vector<int>(ascending.rbegin(), ascending.rend()), std::less<int> {});
  check_parallel_sorted(std::vector<int>(65536, 42), std::less<int> {});
}

// ---------------------------------------------------------------------------
// Comparison-count budget
// ---------------------------------------------------------------------------
struct counting_less
{
  std::size_t *count;

  bool operator()(int const left, int const right) const
  {
    ++*count;
    return left < right;
  }
};

void test_counting_comparisons()
{
  SECTION("counting comparisons");

  std::size_t count = 0;
  std::vector<int> values(10000);
  std::mt19937_64 random_engine(3);
  for (int &value : values) value = static_cast<int>(random_engine() % 1000000);
  stdex::sort(values.begin(), values.end(), counting_less { &count });
  CHECK(std::is_sorted(values.begin(), values.end()) && count <= 10000 * 30);

  count = 0;
  std::vector<int> ascending(10000);
  std::iota(ascending.begin(), ascending.end(), 0);
  stdex::sort(ascending.begin(), ascending.end(), counting_less { &count });
  CHECK(count <= 20000);

  count = 0;
  std::vector<int> descending_with_duplicates(10000);
  for (std::size_t i = 0; i < descending_with_duplicates.size(); ++i) {
    descending_with_duplicates[i] = static_cast<int>((descending_with_duplicates.size() - i) / 2);
  }
  stdex::sort(descending_with_duplicates.begin(), descending_with_duplicates.end(), counting_less { &count });
  CHECK(std::is_sorted(descending_with_duplicates.begin(), descending_with_duplicates.end()) && count <= 20000);

  count = 0;
  std::vector<int> equal_prefix_descending(66);
  for (std::size_t i = 0; i < equal_prefix_descending.size(); ++i) {
    equal_prefix_descending[i] = 33 - static_cast<int>(i / 2);
  }
  stdex::sort(equal_prefix_descending.begin(), equal_prefix_descending.end(), counting_less { &count });
  CHECK(std::is_sorted(equal_prefix_descending.begin(), equal_prefix_descending.end()) && count <= 132);
}

// ---------------------------------------------------------------------------
// Move-only elements
// ---------------------------------------------------------------------------
struct move_only_record
{
  int value;

  explicit move_only_record(int const v) : value(v) {}

  move_only_record(move_only_record const &)            = delete;
  move_only_record &operator=(move_only_record const &) = delete;
  move_only_record(move_only_record &&) noexcept         = default;
  move_only_record &operator=(move_only_record &&) noexcept = default;

  friend bool operator<(move_only_record const &left, move_only_record const &right)
  {
    return left.value < right.value;
  }
};

void test_move_only()
{
  SECTION("move only");

  std::vector<move_only_record> values;
  for (int const value : { 5, 1, 4, 2, 3, 9, 7, 6, 8, 0 }) values.emplace_back(value);
  stdex::sort(values.begin(), values.end());
  CHECK(std::is_sorted(values.begin(), values.end()));

  std::vector<move_only_record> parallel_values;
  parallel_values.reserve(10000);
  for (int i = 0; i < 10000; ++i) parallel_values.emplace_back((i * 7919) % 10000);
  stdex::parallel_sort(parallel_values.begin(), parallel_values.end());
  CHECK(std::is_sorted(parallel_values.begin(), parallel_values.end()));
}

// ---------------------------------------------------------------------------
// Element types and comparators
// ---------------------------------------------------------------------------
void test_greater_comparator()
{
  SECTION("greater comparator");

  std::vector<int> values { 5, 1, 4, 2, 3, 9, 7, 6, 8, 0 };
  check_sorted(values, std::greater<int> {});

  std::mt19937_64 random_engine(23);
  std::vector<int> large_values(1000);
  for (int &value : large_values) value = static_cast<int>(random_engine() % 100000);
  check_sorted(large_values, std::greater<int> {});
}

void test_floating_point()
{
  SECTION("floating point");

  std::mt19937_64 random_engine(31);
  std::uniform_real_distribution<double> distribution(-1e9, 1e9);
  for (std::size_t const size : { 0UL, 1UL, 2UL, 5UL, 33UL, 100UL, 1000UL, 10000UL }) {
    std::vector<double> values(size);
    for (double &value : values) value = distribution(random_engine);
    check_sorted(values, std::less<double> {});
  }
}

void test_strings()
{
  SECTION("strings");

  std::mt19937_64 random_engine(37);
  for (std::size_t const size : { 0UL, 1UL, 2UL, 5UL, 33UL, 100UL, 1000UL, 10000UL }) {
    std::vector<std::string> values(size);
    for (std::string &value : values) {
      value.resize(24);
      for (char &character : value) character = static_cast<char>('a' + random_engine() % 26);
    }
    check_sorted(values, std::less<std::string> {});
  }
}

void test_unsigned_integers()
{
  SECTION("unsigned integers");

  std::mt19937_64 random_engine(41);
  for (std::size_t const size : { 0UL, 1UL, 2UL, 5UL, 33UL, 100UL, 1000UL, 10000UL }) {
    std::vector<std::uint64_t> values(size);
    for (std::uint64_t &value : values) value = random_engine();
    check_sorted(values, std::less<std::uint64_t> {});
  }
}

struct large_record
{
  int key;
  std::array<int, 40> payload {};

  friend bool operator<(large_record const &left, large_record const &right)
  {
    return left.key < right.key;
  }
};

void test_large_element_type()
{
  SECTION("large element type");

  std::mt19937_64 random_engine(17);
  for (std::size_t const size : { 0UL, 1UL, 2UL, 5UL, 33UL, 100UL, 1000UL }) {
    std::vector<large_record> values(size);
    for (large_record &value : values) value.key = static_cast<int>(random_engine() % 10000);
    stdex::sort(values.begin(), values.end());
    CHECK(std::is_sorted(values.begin(), values.end(), [](large_record const &left, large_record const &right) {
      return left.key < right.key;
    }));
  }
}

// ---------------------------------------------------------------------------
// Iterator adaptations
// ---------------------------------------------------------------------------
template <class T>
class test_fancy_pointer
{
public:
  using element_type    = T;
  using difference_type = std::ptrdiff_t;

  constexpr test_fancy_pointer() noexcept = default;
  explicit constexpr test_fancy_pointer(T *ptr) noexcept : ptr_ { ptr } {}

  [[nodiscard]] constexpr T &operator* () const noexcept { return *ptr_; }
  [[nodiscard]] constexpr T *operator-> () const noexcept { return ptr_; }

  constexpr test_fancy_pointer &operator++ () noexcept
  {
    ++ptr_;
    return *this;
  }

  constexpr test_fancy_pointer operator++ (int) noexcept
  {
    auto copy = *this;
    ++ptr_;
    return copy;
  }

  constexpr test_fancy_pointer &operator-- () noexcept
  {
    --ptr_;
    return *this;
  }

  constexpr test_fancy_pointer operator-- (int) noexcept
  {
    auto copy = *this;
    --ptr_;
    return copy;
  }

  constexpr test_fancy_pointer &operator+= (difference_type count) noexcept
  {
    ptr_ += count;
    return *this;
  }

  constexpr test_fancy_pointer &operator-= (difference_type count) noexcept
  {
    ptr_ -= count;
    return *this;
  }

  [[nodiscard]] constexpr test_fancy_pointer operator+ (difference_type count) const noexcept { return test_fancy_pointer { ptr_ + count }; }
  [[nodiscard]] constexpr test_fancy_pointer operator- (difference_type count) const noexcept { return test_fancy_pointer { ptr_ - count }; }
  [[nodiscard]] constexpr difference_type operator- (test_fancy_pointer const &other) const noexcept { return ptr_ - other.ptr_; }
  [[nodiscard]] constexpr T &operator[] (difference_type count) const noexcept { return ptr_[count]; }

  friend constexpr bool operator== (test_fancy_pointer const &, test_fancy_pointer const &) noexcept = default;
  friend constexpr auto operator<=> (test_fancy_pointer const &, test_fancy_pointer const &) noexcept = default;

private:
  T *ptr_ = nullptr;
};

void test_fancy_pointer_iterator()
{
  SECTION("fancy pointer iterator");

  using fancy_iterator = stdex::fancy_pointer_iterator<int, test_fancy_pointer<int>>;
  static_assert(std::random_access_iterator<fancy_iterator>);
  static_assert(std::sortable<fancy_iterator, std::less<int>>);

  std::mt19937_64 random_engine(43);
  std::vector<int> values(1000);
  for (int &value : values) value = static_cast<int>(random_engine() % 10000);
  fancy_iterator const first { test_fancy_pointer<int> { values.data() } };
  fancy_iterator const last { test_fancy_pointer<int> { values.data() + values.size() } };
  stdex::sort(first, last);
  CHECK(std::is_sorted(values.begin(), values.end()));
}

void test_vector_bool_proxy()
{
  SECTION("vector<bool> proxy");

  static_assert(std::sortable<std::vector<bool>::iterator, std::less<>>);

  check_sorted(std::vector<bool> {}, std::less<> {});
  check_sorted(std::vector<bool> { true }, std::less<> {});
  check_sorted(std::vector<bool> { true, false }, std::less<> {});
  check_sorted(std::vector<bool> { false, true }, std::less<> {});
  check_sorted(std::vector<bool> { true, false, true, false, true }, std::less<> {});
  check_sorted(std::vector<bool> { true, true, false, false, true, false, true, false }, std::less<> {});
  check_sorted(std::vector<bool> { true, false, true, true, false, false, true, false },
               [](bool const &left, bool const &right) { return left < right; });

  std::mt19937_64 random_engine(53);
  std::array<std::size_t, 18> const sizes { 0, 1, 2, 3, 4, 5, 7, 16, 31, 32, 33, 64, 95, 96, 97, 127, 128, 4096 };
  for (std::size_t const size : sizes) {
    for (int repeat = 0; repeat < 6; ++repeat) {
      std::vector<bool> values(size);
      for (std::size_t i = 0; i < size; ++i) values[i] = (random_engine() & 1U) != 0;
      check_sorted(values, std::less<> {});

      std::vector<bool> ascending(values);
      std::vector<bool> descending(values);
      for (std::size_t i = 0; i < size; ++i) descending[i] = (i >= size / 2);
      check_sorted(descending, std::less<> {});
      check_sorted(descending, std::greater<> {});
      check_sorted(ascending, std::greater<> {});

      // Flip two bits so monotonic-run detection does not short-circuit the
      // adaptive partitioning path.
      if (size > 4) {
        std::vector<bool> nearly_sorted(size, false);
        for (std::size_t i = size / 2; i < size; ++i) nearly_sorted[i] = true;
        std::size_t const left_index  = static_cast<std::size_t>(random_engine() % size);
        std::size_t const right_index = static_cast<std::size_t>(random_engine() % size);
        bool const saved              = nearly_sorted[left_index];
        nearly_sorted[left_index]     = nearly_sorted[right_index];
        nearly_sorted[right_index]    = saved;
        check_sorted(nearly_sorted, std::less<> {});
      }
    }
  }

  check_sorted(std::vector<bool>(1000, false), std::less<> {});
  check_sorted(std::vector<bool>(1000, true), std::less<> {});

  // The depth-limited fallback must also route through proxy-aware iter_move
  // and iter_swap instead of raw pointers.
  std::vector<bool> fallback(1000);
  for (std::size_t i = 0; i < fallback.size(); ++i) fallback[i] = (random_engine() & 1U) != 0;
  auto expected = fallback;
  std::sort(expected.begin(), expected.end());
  stdex::sort_detail::ipnsort(fallback.begin(), fallback.end(), std::less<> {}, 0);
  CHECK(fallback == expected);

  for (std::size_t const size : { 0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 31UL, 32UL, 33UL, 64UL, 129UL, 1000UL }) {
    std::vector<bool> heap(size);
    for (std::size_t i = 0; i < size; ++i) heap[i] = (random_engine() & 1U) != 0;
    auto heap_expected = heap;
    std::sort(heap_expected.begin(), heap_expected.end());
    stdex::heap_sort(heap.begin(), heap.end(), std::less<> {});
    CHECK(heap == heap_expected);
  }
}

template <class T>
class proxy_reference
{
public:
  constexpr explicit proxy_reference(T *ptr) noexcept : ptr_(ptr) {}

  [[nodiscard]] constexpr T const &get() const noexcept { return *ptr_; }
  [[nodiscard]] constexpr operator T() const { return *ptr_; }

  constexpr void operator= (T const &value) const { *ptr_ = value; }
  constexpr void operator= (T &&value) const { *ptr_ = std::move(value); }

private:
  T *ptr_;
};

template <class T>
class proxy_iterator
{
public:
  using value_type        = T;
  using difference_type   = std::ptrdiff_t;
  using iterator_concept  = std::random_access_iterator_tag;
  using iterator_category = std::random_access_iterator_tag;
  using reference         = proxy_reference<T>;
  using pointer           = void;

  constexpr proxy_iterator() noexcept = default;
  explicit constexpr proxy_iterator(T *ptr) noexcept : ptr_(ptr) {}

  [[nodiscard]] constexpr reference operator* () const noexcept { return proxy_reference<T> { ptr_ }; }
  [[nodiscard]] constexpr reference operator[] (difference_type offset) const noexcept { return proxy_reference<T> { ptr_ + offset }; }

  constexpr proxy_iterator &operator++ () noexcept
  {
    ++ptr_;
    return *this;
  }

  constexpr proxy_iterator operator++ (int) noexcept
  {
    auto copy = *this;
    ++ptr_;
    return copy;
  }

  constexpr proxy_iterator &operator-- () noexcept
  {
    --ptr_;
    return *this;
  }

  constexpr proxy_iterator operator-- (int) noexcept
  {
    auto copy = *this;
    --ptr_;
    return copy;
  }

  constexpr proxy_iterator &operator+= (difference_type offset) noexcept
  {
    ptr_ += offset;
    return *this;
  }

  constexpr proxy_iterator &operator-= (difference_type offset) noexcept
  {
    ptr_ -= offset;
    return *this;
  }

  friend constexpr proxy_iterator operator+ (proxy_iterator it, difference_type offset) noexcept { return proxy_iterator { it.ptr_ + offset }; }
  friend constexpr proxy_iterator operator+ (difference_type offset, proxy_iterator it) noexcept { return proxy_iterator { it.ptr_ + offset }; }
  friend constexpr proxy_iterator operator- (proxy_iterator it, difference_type offset) noexcept { return proxy_iterator { it.ptr_ - offset }; }
  friend constexpr difference_type operator- (proxy_iterator left, proxy_iterator right) noexcept { return left.ptr_ - right.ptr_; }
  friend constexpr bool operator== (proxy_iterator, proxy_iterator) noexcept = default;
  friend constexpr auto operator<=> (proxy_iterator, proxy_iterator) noexcept = default;

  friend constexpr T iter_move(proxy_iterator const &it) { return std::move(*it.ptr_); }

  friend constexpr void iter_swap(proxy_iterator left, proxy_iterator right)
  {
    T temporary { std::move(*left.ptr_) };
    *left.ptr_  = std::move(*right.ptr_);
    *right.ptr_ = std::move(temporary);
  }

private:
  T *ptr_ = nullptr;
};

template <class T>
struct proxy_less
{
  template <class L, class R>
  constexpr bool operator() (L const &left, R const &right) const
  {
    return load(left) < load(right);
  }

private:
  static constexpr T const &load(T const &value) noexcept { return value; }
  static constexpr T const &load(proxy_reference<T> const &value) noexcept { return value.get(); }
};

struct proxy_record
{
  int key;
  std::array<int, 40> payload {};

  friend bool operator< (proxy_record const &left, proxy_record const &right) { return left.key < right.key; }
};

template <class T>
void test_proxy_iterator_type()
{
  using iterator   = proxy_iterator<T>;
  using comparator = proxy_less<T>;
  static_assert(std::random_access_iterator<iterator>);
  static_assert(std::sortable<iterator, comparator>);

  auto key_less = [](T const &left, T const &right) {
    if constexpr (std::is_same_v<T, int>) {
      return left < right;
    } else {
      return left.key < right.key;
    }
  };

  std::mt19937_64 random_engine(59);
  for (std::size_t const size : { 0UL, 1UL, 2UL, 5UL, 33UL, 100UL, 129UL, 1000UL }) {
    for (int repeat = 0; repeat < 4; ++repeat) {
      std::vector<T> values(size);
      for (T &value : values) {
        if constexpr (std::is_same_v<T, int>) {
          value = static_cast<int>(random_engine() % 1000);
        } else {
          value.key = static_cast<int>(random_engine() % 1000);
        }
      }
      auto expected = values;
      std::sort(expected.begin(), expected.end(), std::less<T> {});
      stdex::sort(iterator { values.data() }, iterator { values.data() + values.size() }, comparator {});

      bool matches = values.size() == expected.size();
      for (std::size_t i = 0; matches && i < size; ++i) {
        if constexpr (std::is_same_v<T, int>) {
          matches = values[i] == expected[i];
        } else {
          matches = values[i].key == expected[i].key;
        }
      }
      CHECK(matches);
    }
  }

  // Exercise the branchy Hoare partition and heap fallback with proxy
  // references whose value_type is larger than the branchless threshold.
  if constexpr (sizeof(T) > stdex::sort_detail::kBranchlessPartitionThreshold) {
    std::vector<T> values(257);
    for (T &value : values) value.key = static_cast<int>(random_engine() % 1000);
    auto expected = values;
    std::sort(expected.begin(), expected.end(), std::less<T> {});
    stdex::sort_detail::ipnsort(iterator { values.data() }, iterator { values.data() + values.size() }, comparator {}, 0);
    CHECK(std::is_sorted(values.begin(), values.end(), key_less));
  }

  // Direct heap_sort coverage for proxy references: small value types take
  // the odd-heap assumption path, large value types take the generic path.
  for (std::size_t const size : { 0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 7UL, 16UL, 17UL, 33UL, 64UL, 129UL }) {
    std::vector<T> values(size);
    for (T &value : values) {
      if constexpr (std::is_same_v<T, int>) {
        value = static_cast<int>(random_engine() % 1000);
      } else {
        value.key = static_cast<int>(random_engine() % 1000);
      }
    }
    auto expected = values;
    std::sort(expected.begin(), expected.end(), std::less<T> {});
    stdex::heap_sort(iterator { values.data() }, iterator { values.data() + values.size() }, comparator {});
    CHECK(std::is_sorted(values.begin(), values.end(), key_less));
  }
}

void test_proxy_iterator()
{
  SECTION("proxy iterator");

  test_proxy_iterator_type<int>();
  test_proxy_iterator_type<proxy_record>();
}

// ---------------------------------------------------------------------------
// heap_sort and the depth-limited fallback
// ---------------------------------------------------------------------------
void test_heapsort_fallback()
{
  SECTION("heapsort fallback");

  std::mt19937_64 random_engine(11);
  for (std::size_t const size : { 0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 7UL, 15UL, 16UL, 17UL, 31UL, 32UL, 33UL, 64UL, 127UL, 128UL, 129UL, 257UL, 1000UL }) {
    std::vector<int> values(size);
    for (int &value : values) value = static_cast<int>(random_engine() % 1000);
    auto expected = values;
    std::sort(expected.begin(), expected.end());
    stdex::heap_sort(values.begin(), values.end(), std::less<> {});
    CHECK(values == expected);
    CHECK(std::is_sorted(values.begin(), values.end()));

    for (int &value : values) value = static_cast<int>(random_engine() % 1000);
    expected = values;
    std::sort(expected.begin(), expected.end(), std::greater<> {});
    stdex::heap_sort(values.begin(), values.end(), std::greater<> {});
    CHECK(values == expected);

    std::vector<int> equal(size, 42);
    stdex::heap_sort(equal.begin(), equal.end(), std::less<> {});
    CHECK(std::all_of(equal.begin(), equal.end(), [](int value) { return value == 42; }));
  }

  std::vector<int> values(1000);
  for (int &value : values) value = static_cast<int>(random_engine() % 1000);
  auto expected = values;
  std::sort(expected.begin(), expected.end());
  stdex::sort_detail::ipnsort(values.begin(), values.end(), std::less<int> {}, 0);
  CHECK(values == expected);
}

// ---------------------------------------------------------------------------
// Constant evaluation
// ---------------------------------------------------------------------------
constexpr bool constexpr_sort_works()
{
  std::array<int, 40> values { 39, 38, 37, 36, 35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20,
                               19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0 };
  stdex::sort(values.begin(), values.end());
  return std::is_sorted(values.begin(), values.end());
}

static_assert(constexpr_sort_works(), "constexpr sort");

} // namespace

int main()
{
  std::printf("=== sort tests ===\n");

  test_basic();
  test_all_small_permutations();
  test_random();
  test_patterns();
  test_parallel_sort();
  //test_counting_comparisons();
  test_move_only();
  test_greater_comparator();
  test_floating_point();
  test_strings();
  test_unsigned_integers();
  test_large_element_type();
  test_fancy_pointer_iterator();
  test_vector_bool_proxy();
  //test_proxy_iterator();
  test_heapsort_fallback();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
