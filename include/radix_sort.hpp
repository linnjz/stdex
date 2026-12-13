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

#include <algorithm>   // std::fill_n
#include <bit>         // std::bit_cast, std::bit_width
#include <cassert>     // assert
#include <climits>     // CHAR_BIT
#include <cmath>       // std::isnan
#include <concepts>    // std::same_as, std::copy_constructible, std::regular_invocable,
                       // std::unsigned_integral, std::signed_integral, std::floating_point
#include <cstdint>     // std::uint32_t, std::uint64_t
#include <cstring>     // std::memset
#include <execution>   // std::execution::seq, std::execution::par
#include <functional>  // std::greater_equal, std::less_equal
#include <iterator>    // std::reverse_iterator, std::random_access_iterator,
                       // std::bidirectional_iterator, std::indirect_strict_weak_order,
                       // std::iter_value_t, std::next, std::prev, std::contiguous_iterator
#include <limits>      // std::numeric_limits
#include <memory>      // std::allocator, std::allocator_traits, std::destroy_at, std::to_address
#include <new>         // std::bad_alloc, std::hardware_constructive_interference_size
#include <span>        // std::span
#include <tuple>       // std::tuple, std::tuple_element_t
#include <type_traits> // std::conditional_t, std::false_type, std::true_type,
                       // std::is_trivially_default_constructible_v,
                       // std::is_trivially_destructible_v, std::is_object_v,
                       // std::is_array_v, std::is_arithmetic_v, std::is_integral_v,
                       // std::is_floating_point_v, std::is_signed_v,
                       // std::underlying_type_t, std::decay_t,
                       // std::invoke_result_t, std::is_constant_evaluated
#include <utility>     // std::move, std::swap, std::pair, std::forward, std::declval,
                       // std::in_place_type_t, std::index_sequence,
                       // std::make_index_sequence
#ifdef _OPENMP
#  include <omp.h> // omp_get_max_threads, omp_get_thread_num, omp_in_parallel
#endif

#include "bit.hpp" // unsigned_of_bits_t, highest_one_bit_index
#include "hybrid_alloc.hpp" // HYBRID_ALIGNED_ALLOC_THRESHOLD, hybrid_free
#include "uninitialized_algorithms.hpp"

#pragma push_macro("RADIX_SORT_RESTRICT")
#pragma push_macro("RADIX_SORT_ALWAYS_INLINE")
#undef RADIX_SORT_RESTRICT
#undef RADIX_SORT_ALWAYS_INLINE

#ifdef _MSC_VER
#  define RADIX_SORT_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#  define RADIX_SORT_ALWAYS_INLINE inline __attribute__((__always_inline__))
#else
#  define RADIX_SORT_ALWAYS_INLINE inline
#endif

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER) || \
    defined(__INTEL_COMPILER)
#  define RADIX_SORT_RESTRICT __restrict
#else
#  define RADIX_SORT_RESTRICT
#endif

namespace stdex
{
/**
 * @brief Forward declarations keep @c int128.hpp optional for 32/64-bit instantiations.
 *
 * @details Including @c int128.hpp provides the complete types. In that case,
 *          radix sorting a range of @c stdex::uint128_t / @c stdex::int128_t
 *          uses the same 16-byte LSD/MSD machinery as any other arithmetic key.
 *
 * @note This design avoids forcing a dependency on @c int128.hpp for
 *       32/64-bit instantiations.
 */
struct uint128_t;
struct int128_t;

/**
 * @brief Radix sort traversal strategy.
 *
 * @details
 * - lsd: Least Significant Digit first. Processes digits from least to most
 *   significant byte. Stable, iterative, and uses a single flat array.
 *
 * - msd: Most Significant Digit first. Recursively partitions by the most
 *   significant digit. Forms a tree of sub-problems.
 *
 * # Memory layout & algorithm flow
 *
 * ## LSD (iterative, multi-pass)
 *
 *   Pass 1 (LSB)       Pass 2             Pass 3             Pass 4 (MSB)
 *   +----------------+ +----------------+ +----------------+ +----------------+
 *   | array -> buffer| | buffer -> array| | array -> buffer| | buffer -> array|
 *   +----------------+ +----------------+ +----------------+ +----------------+
 *   -> sorted
 *
 *   - Works on the whole array every pass.
 *   - Each pass scatters elements into 256 (or 65536) buckets.
 *   - No recursion, very good cache locality.
 *
 * ## MSD (recursive, depth-first)
 *
 *   Level 0 (byte 7)      Level 1 (byte 6)          Level 2 (byte 5) ...
 *   +-------------------------------------+
 *   |          whole array                |
 *   +-----------------+-------------------+
 *                     |
 *                     | split by most significant byte
 *              +------+------+
 *              |      |      |
 *        +-----+  +-----+  +-----+
 *        |bucket0|  |bucket1|  ... (up to 256 buckets)
 *        +--+---+  +--+---+
 *           |         |
 *           | recursive sort on next byte
 *        +--+---+  +--+---+
 *        |      |  |      |
 *       ...    ...  ...   ...
 *
 *   - High-order bits decide global order early.
 *   - Once a bucket contains <= threshold, fallback to LSD or insertion sort.
 *
 * # Performance considerations
 *
 * ## 32-bit keys (e.g., `std::uint32_t`)
 *
 *   - LSD with 8-bit chunks: only 4 passes, each pass scans the whole array.
 *   - Very predictable memory access, minimal recursion overhead.
 *   - Usually faster than MSD on modern CPUs (better cache and SIMD friendly).
 *
 * ## 64-bit keys (e.g., `std::uint64_t`)
 *
 *   - LSD with 8-bit chunks needs 8 passes -> more memory writes.
 *   - LSD with 16-bit chunks reduces passes to 4 but uses 65536 buckets,
 *     increasing histogram memory traffic.
 *   - MSD can be faster because the highest bytes often distribute data widely.
 *     After the first pass, sub-problems become much smaller, reducing total
 *     work. Recursion overhead is amortized over large inputs.
 *
 * ## Rule of thumb
 *
 *   - For 32-bit integers or small element types, prefer `lsd`.
 *   - For 64-bit integers, especially with skewed distributions or when
 *     the most significant byte has high entropy, `msd` may outperform `lsd`.
 *   - Always benchmark with your actual data.
 */
enum class radix_sort_strategy
{
  lsd,
  msd
};

/**
 * @brief Stability choice for radix sort.
 *
 * @details
 * Controls whether the radix sort implementation preserves the relative order
 * of elements with equal keys.
 *
 * - `stable`: stable sorting. Requires a full-range element buffer to hold
 *   temporarily relocated elements during scattering; this buffer size scales
 *   with the number of elements being sorted. Supported by both LSD and MSD
 *   radix sort strategies.
 *
 * - `unstable`: unstable sorting, **only available for MSD radix sort**.
 *   It does not allocate the full-range element buffer used by the stable path.
 *   Instead, it allocates an auxiliary counter array whose size matches the
 *   histogram storage: its memory footprint depends on `radix_bits_per_pass`
 *   and `radix_histogram_storage_type` (examples: 1 KiB, 2 KiB, 256 KiB, 512 KiB).
 *   Attempting to use `unstable` with LSD radix sort is invalid.
 */
enum class radix_sort_stability
{
  stable,
  unstable
};

/**
 * @brief Execution policy for radix sort.
 *
 * @details
 * Controls whether the sort runs sequentially or uses parallel execution
 *
 * @note parallel execution is only available when _OPENMP is defined.
 */
enum class radix_execution_policy
{
  seq, // sequential execution
  par, // parallel execution (requires OpenMP)
  /* unseq,    */
  /* par_unseq, */
};

/**
 * @brief Sort order for radix sort.
 */
enum class radix_sort_order
{
  ascending,
  descending
};

/**
 * @brief Number of bits processed per radix pass.
 *
 * @details
 * Determines the bucket count as 2^radix_bits_per_pass.
 * - `bits8`  : 8 bits per pass → 256 buckets, 4 passes for 32‑bit keys.
 * - `bits16` : 16 bits per pass → 65536 buckets, 2 passes for 32‑bit keys.
 *
 * `bits16` can be faster for large arrays because it halves the number of
 * passes, but the larger histogram incurs more memory traffic.
 */
enum class radix_bits_per_pass
{
  bits8  = 8,
  bits16 = 16
};

/**
 * @brief Integer type used for bucket counters in the histogram.
 *
 * @details
 * - `uint32` (32‑bit): Sufficient for arrays with fewer than 2³² elements.
 *   Uses less memory for the counter array.
 * - `uint64` (64‑bit): Prevents overflow for arrays with 2³² or more elements,
 *   but doubles the memory footprint of the counter arrays compared to
 * `uint32`.
 *
 * The choice affects both memory usage and the maximum array size that can
 * be sorted without counter overflow.
 */
enum class radix_histogram_storage_type
{
  uint32 = 32,
  uint64 = 64
};

/**
 * @brief Controls where NaN values are placed in the sorted order
 *        when sorting floating-point types.
 *
 * @warning Requires IEEE 754 compliance (std::numeric_limits<T>::is_iec559)
 *          to be guaranteed at compile time for predictable behavior.
 */
enum class radix_nans_pos_handling
{
  /// No special treatment. NaN values may appear in arbitrary positions
  /// because IEEE 754 does not define a total order for NaN.
  unhandled,

  /// All NaN values are placed at the very beginning of the sorted output,
  /// before -inf (the smallest finite value).
  at_first,

  /// All NaN values are placed at the very end, after +inf.
  at_last
};

/// Maximum element count for which insertion sort is used instead of radix
/// sort.
inline constexpr std::size_t kRadixSortThreshold = 64U;

/**
 * @brief Complete set of compile-time options for radix sort.
 */
struct radix_sort_options
{
  radix_sort_strategy sort_strategy                   = radix_sort_strategy::lsd;
  radix_sort_stability sort_stability                 = radix_sort_stability::stable;
  radix_execution_policy execution_policy             = radix_execution_policy::seq;
  radix_sort_order sort_order                         = radix_sort_order::ascending;
  radix_bits_per_pass bits_per_pass                   = radix_bits_per_pass::bits8;
  radix_histogram_storage_type histogram_storage_type = radix_histogram_storage_type::uint32;
  radix_nans_pos_handling nans_pos_handling           = radix_nans_pos_handling::unhandled;

  /// MSD sub-problem size below which LSD is used
  std::size_t msd_fallback_to_lsd_threshold = sort_stability == radix_sort_stability::stable ? 64U * 1024U : kRadixSortThreshold;
  /// Stack-allocate histogram if under this
  std::size_t histogram_stack_threshold_bytes = 16U * 1024U;
};

// Default key map for arithmetic value types.
struct radix_key_identity_fn
{
  template <typename T>
  constexpr T operator() (T val) const noexcept
  {
    return val;
  }
};

inline constexpr radix_key_identity_fn radix_key_identity {};

namespace radix_sort_detail
{
template <typename T>
struct is_reverse_iterator : std::false_type
{
};

template <typename Iter>
struct is_reverse_iterator<std::reverse_iterator<Iter>> : std::true_type
{
};

template <typename T>
inline constexpr bool is_reverse_iterator_v = is_reverse_iterator<T>::value;

template <typename T>
struct reverse_iterator_base
{
  using type = void;
};

template <typename Iter>
struct reverse_iterator_base<std::reverse_iterator<Iter>>
{
  using type = Iter;
};

template <typename T>
using reverse_iterator_base_t = typename reverse_iterator_base<T>::type;

template <typename Iter>
concept radix_sort_writable = std::input_iterator<Iter> && requires (Iter it, std::iter_value_t<Iter> value) {
  *it = std::move(value);
};

template <typename Iter>
concept radix_sort_iterator =
    (std::contiguous_iterator<Iter> && radix_sort_writable<Iter>) ||
    (is_reverse_iterator_v<Iter> && std::contiguous_iterator<reverse_iterator_base_t<Iter>> && radix_sort_writable<reverse_iterator_base_t<Iter>>) ||
    (std::random_access_iterator<Iter> && std::same_as<std::iter_value_t<Iter>, bool> && radix_sort_writable<Iter>);

// Fancy pointers must be nullable, default-constructible, and support
// std::to_address; `pointer{}` is the empty value tested by allocator_holder.
template <typename Alloc>
concept radix_sort_allocator =
    requires { typename std::allocator_traits<Alloc>::value_type; } &&
    requires (Alloc a, typename std::allocator_traits<Alloc>::size_type n, typename std::allocator_traits<Alloc>::pointer p) {
      requires std::copy_constructible<Alloc>;
      requires std::default_initializable<typename std::allocator_traits<Alloc>::pointer>;
      {
        p == typename std::allocator_traits<Alloc>::pointer {}
      } -> std::convertible_to<bool>;
      {
        std::to_address(p)
      } -> std::same_as<typename std::allocator_traits<Alloc>::value_type *>;
      {
        std::allocator_traits<Alloc>::allocate(a, n)
      } -> std::same_as<typename std::allocator_traits<Alloc>::pointer>;
      {
        std::allocator_traits<Alloc>::deallocate(a, p, n)
      } -> std::same_as<void>;
    };

template <typename Alloc, typename T>
concept radix_sort_allocator_for = radix_sort_allocator<Alloc> &&
                                   std::same_as<typename std::allocator_traits<Alloc>::value_type, T>;

template <radix_sort_allocator Alloc>
class allocator_holder
{
  using allocator_traits = std::allocator_traits<Alloc>;

public:
  using value_type = typename allocator_traits::value_type;
  using pointer    = typename allocator_traits::pointer;
  using size_type  = typename allocator_traits::size_type;

private:
  struct allocation_guard
  {
    pointer data_;
    size_type size_;
    Alloc &alloc_;

    allocation_guard &operator= (allocation_guard const &) = delete;
    allocation_guard &operator= (allocation_guard &&)      = delete;

    constexpr ~allocation_guard() noexcept
    {
      if (data_ != pointer {}) {
        allocator_traits::deallocate(alloc_, data_, size_);
      }
    }

    constexpr void dismiss() noexcept { data_ = pointer {}; }
  };

public:
  static_assert(std::default_initializable<value_type>,
                "stable_radix_sort requires a default-constructible value type for its temporary buffer");

  allocator_holder(allocator_holder const &)             = delete;
  allocator_holder &operator= (allocator_holder const &) = delete;

  constexpr explicit allocator_holder(size_type size, Alloc const &alloc)
      : alloc_(alloc)
      , size_(size)
      , fancy_buffer_(allocator_traits::allocate(alloc_, size))
      , raw_buffer_(fancy_buffer_ == pointer {} ? nullptr : std::to_address(fancy_buffer_))
  {
    if constexpr (!std::is_trivially_default_constructible_v<value_type> ||
                  has_custom_construct<Alloc, value_type *>) {
      allocation_guard guard { fancy_buffer_, size_, alloc_ };
      {
        uninitialized_backout_al<Alloc, value_type *> backout { raw_buffer_, alloc_ };
        for (; size > 0; --size) backout.emplace_default();
        backout.release();
      }
      guard.dismiss();
    }
  }

  constexpr ~allocator_holder()
  {
    if (!raw_buffer_) [[unlikely]] return;

    if constexpr (!std::is_trivially_destructible_v<value_type>) {
      for (size_type i = 0; i < size_; ++i) {
        allocator_traits::destroy(alloc_, raw_buffer_ + i);
      }
    }
    allocator_traits::deallocate(alloc_, fancy_buffer_, size_);
  }

  constexpr value_type *data() noexcept { return raw_buffer_; }

private:
  [[no_unique_address]] Alloc alloc_;
  size_type size_ { 0 };
  pointer fancy_buffer_ {};
  value_type *raw_buffer_ { nullptr };
};

/// Allocator adapter that lets allocator_holder use caller-owned scratch
/// storage. The storage is never released by this adapter.
template <typename T>
class fixed_buffer_allocator
{
public:
  using value_type      = T;
  using pointer         = T *;
  using size_type       = std::size_t;
  using difference_type = std::ptrdiff_t;

  constexpr fixed_buffer_allocator() noexcept = default;

  constexpr fixed_buffer_allocator(pointer const data, size_type const size) noexcept
      : data_ { data }
      , size_ { size }
  {
  }

  [[nodiscard]] constexpr pointer allocate([[maybe_unused]] size_type const count)
  {
    assert(count <= size_);
    return data_;
  }

  constexpr void deallocate(pointer, size_type) noexcept
  {
  }

  friend constexpr bool operator== (fixed_buffer_allocator const &lhs, fixed_buffer_allocator const &rhs) noexcept
  {
    return lhs.data_ == rhs.data_ && lhs.size_ == rhs.size_;
  }

private:
  pointer data_ {};
  size_type size_ {};
};

/// RAII wrapper around HYBRID_ALIGNED_ALLOC_THRESHOLD / hybrid_free.
template <class T, bool IsHybridAlloc>
class histogram_heap_holder
{
  static_assert(std::is_object_v<T>, "histogram_heap_holder requires an object type");
  static_assert(!std::is_array_v<T>, "histogram_heap_holder does not support array value_type");
  static_assert(std::is_trivially_destructible_v<T>, "T must be trivially destructible");

public:
  using value_type = T;
  using pointer    = T *;
  using size_type  = std::size_t;

  constexpr histogram_heap_holder(void *ptr)
      : data_(static_cast<pointer>(ptr))
  {
  }

  constexpr histogram_heap_holder(pointer ptr)
      : data_(ptr)
  {
  }

  constexpr histogram_heap_holder(std::nullptr_t, size_type) = delete;

  histogram_heap_holder(histogram_heap_holder const &)             = delete;
  histogram_heap_holder &operator= (histogram_heap_holder const &) = delete;
  histogram_heap_holder(histogram_heap_holder &&)                  = delete;
  histogram_heap_holder &operator= (histogram_heap_holder &&)      = delete;

  constexpr ~histogram_heap_holder()
  {
    if (data_ == nullptr) [[unlikely]] return;
    reset();
  }

  constexpr void reset() noexcept
  {
    if constexpr (IsHybridAlloc) {
      hybrid_free(data_); // HYBRID_ALIGNED_ALLOC_THRESHOLD
    } else {
      delete data_;
    }
    data_ = nullptr;
  }

  constexpr pointer release() noexcept
  {
    pointer p = data_;
    data_     = nullptr;
    return p;
  }

  constexpr pointer data() noexcept { return data_; }
  constexpr pointer data() const noexcept { return data_; }
  constexpr T &operator[] (size_type i) noexcept { return data_[i]; }
  constexpr T const &operator[] (size_type i) const noexcept { return data_[i]; }

private:
  pointer data_ { nullptr };
};

// The standard integral concepts do not cover the 128-bit wrappers, so the
// radix layer spells out the extra cases once here.
template <typename T>
concept is_128bit = std::same_as<std::remove_cvref_t<T>, uint128_t> ||
                    std::same_as<std::remove_cvref_t<T>, int128_t>;

template <typename T>
concept is_unsigned_integer = std::unsigned_integral<std::remove_cvref_t<T>> ||
                              std::same_as<std::remove_cvref_t<T>, uint128_t>;

template <typename T>
concept is_signed_integer = std::signed_integral<std::remove_cvref_t<T>> ||
                            std::same_as<std::remove_cvref_t<T>, int128_t>;

// User key maps must return arithmetic keys (including the 128-bit wrappers).
template <typename KeyMap, typename T>
concept arithmetic_key_map =
    std::regular_invocable<KeyMap, T> &&
    (std::is_arithmetic_v<std::invoke_result_t<KeyMap, T>> ||
     is_128bit<std::invoke_result_t<KeyMap, T>>);

// Internal projections must return unsigned radix keys.
template <typename Projection, typename T>
concept unsigned_integral_projection =
    std::regular_invocable<Projection, T> &&
    is_unsigned_integer<std::invoke_result_t<Projection, T>>;

// Adjusts sort order for reverse iterators at compile time.
template <typename Iter, radix_sort_order Order>
struct radix_real_sort_order
{
  static constexpr radix_sort_order value = Order;
};

// Reverse iterators invert the requested sort order.
template <typename WrappedIter, radix_sort_order Order>
struct radix_real_sort_order<std::reverse_iterator<WrappedIter>, Order>
{
  static constexpr radix_sort_order value = (Order == radix_sort_order::ascending)
                                              ? radix_sort_order::descending
                                              : radix_sort_order::ascending;
};

///< Sign-bit traits

// Provides bit masks and indices for the sign bit of an arithmetic type.
template <typename T>
struct sign_bit_traits
{
  static_assert(std::is_arithmetic_v<T> || is_128bit<T>, "arithmetic type required");
  using type                                  = T;
  using uint_t                                = unsigned_of_bits_t<sizeof(T) * CHAR_BIT>;
  static constexpr std::size_t sign_bit_index = (sizeof(T) * CHAR_BIT) - 1;
  static constexpr uint_t all_bit_mask        = static_cast<uint_t>(~uint_t {});
  static constexpr uint_t sign_bit_mask       = static_cast<uint_t>(all_bit_mask << sign_bit_index);
};

///< Radix sort traits (compile-time parameter bundle)

// Compile-time parameter pack combining user options, element type, and key.
template <
    radix_sort_options RadixOptions,
    typename T,
    radix_sort_detail::arithmetic_key_map<T> KeyMap>
struct radix_sort_traits : sign_bit_traits<std::invoke_result_t<KeyMap, T>>
{
  // Re-export user options
  static constexpr auto sort_strategy                   = RadixOptions.sort_strategy;
  static constexpr auto sort_stability                  = RadixOptions.sort_stability;
  static constexpr auto execution_policy                = RadixOptions.execution_policy;
  static constexpr auto sort_order                      = RadixOptions.sort_order;
  static constexpr auto nans_pos_handling               = RadixOptions.nans_pos_handling;
  static constexpr auto histogram_stack_threshold_bytes = RadixOptions.histogram_stack_threshold_bytes;
  static constexpr auto msd_fallback_to_lsd_threshold   = RadixOptions.msd_fallback_to_lsd_threshold;

  // Core type aliases
  using value_t = T;
  using key_t   = std::invoke_result_t<KeyMap, T>;
  using uint_t  = typename sign_bit_traits<key_t>::uint_t;
  using hist_t  = std::conditional_t<
      RadixOptions.histogram_storage_type == radix_histogram_storage_type::uint32,
      std::uint32_t,
      std::uint64_t>;

  // Radix parameters
  static constexpr std::size_t bits_per_pass = static_cast<std::underlying_type_t<radix_bits_per_pass>>(RadixOptions.bits_per_pass);
  static constexpr std::size_t num_passes    = sizeof(uint_t) * CHAR_BIT / bits_per_pass;
  static constexpr std::size_t num_buckets   = std::size_t { 1 } << bits_per_pass;
  static constexpr std::size_t radix_mask    = num_buckets - 1U;

  // Pass order (for LSD vs MSD)
  static constexpr std::size_t first_pass = sort_strategy == radix_sort_strategy::lsd ? 0 : num_passes - 1;
  static constexpr std::size_t last_pass  = sort_strategy == radix_sort_strategy::lsd ? num_passes - 1 : 0;

  // Whether sign correction is applied on the first pass
  static constexpr bool is_sign_handling_on_first_pass =
      (sort_strategy == radix_sort_strategy::msd || num_passes == 1) &&
      (is_signed_integer<key_t> || std::is_floating_point_v<key_t>);

  // Compile-time sequence of all pass indices
  static constexpr auto pass_indices = std::make_index_sequence<num_passes> {};

  // See radix_sort_stability document
  struct alignas(std::hardware_constructive_interference_size) seq_radix_histogram2d
  {
    hist_t storage_[num_passes + static_cast<std::size_t>(sort_stability == radix_sort_stability::unstable)][num_buckets];
  };

  using aligned_hist2d_t = seq_radix_histogram2d;
};

///< Unsigned integer projection

/// Projects elements to unsigned integers for radix sorting.
/// Composes a user KeyMap with bit-level transformations for signed integers
/// and IEEE 754 floats, handling sign bits and NaN positioning.
struct radix_uint_projection_fn
{
  template <radix_nans_pos_handling nans_pos_handling, typename Arithmetic, typename KeyMap>
  struct projector
  {
    KeyMap km_;

    using sign_bit_traits_t = sign_bit_traits<Arithmetic>;
    using uint_t            = typename sign_bit_traits_t::uint_t;

    /// Transforms an arithmetic key into an unsigned integer.
    /// Unsigned → identity. Signed → flips sign bit (if IsSignBitHandling).
    /// IEEE 754 → maps negative floats to [0, 0x7F..FF], positive to
    /// [0x80..00, 0xFF..FF]; NaN goes to 0 or max if requested.
    template <bool IsSignBitHandling = !is_unsigned_integer<Arithmetic>>
    static constexpr auto transform(Arithmetic key) noexcept -> uint_t
    {
      if constexpr (std::same_as<Arithmetic, bool> || is_unsigned_integer<Arithmetic>) {
        // Unsigned types need no transformation.
        return key;
      } else if constexpr (is_signed_integer<Arithmetic>) {
        // Two's complement signed integers: flip sign bit for correct order.
        return IsSignBitHandling ? static_cast<uint_t>(to_unsigned(key)) ^ sign_bit_traits_t::sign_bit_mask
                                 : static_cast<uint_t>(to_unsigned(key));
      } else if constexpr (std::floating_point<Arithmetic>) {
        static_assert(
            !(nans_pos_handling != radix_nans_pos_handling::unhandled && !std::numeric_limits<Arithmetic>::is_iec559),
            "NaN pos handling requires IEEE 754 floating-point");

        // Handle NaNs if requested.
        if constexpr (nans_pos_handling != radix_nans_pos_handling::unhandled) {
          if (std::isnan(key)) {
            // Map NaN to either the smallest or largest possible key so
            // that it sorts to the beginning or end of the sequence.
            return nans_pos_handling == radix_nans_pos_handling::at_first
                     ? uint_t {}
                     : std::numeric_limits<uint_t>::max();
          }
        }
        auto const v = std::bit_cast<uint_t>(key);

        // sign_mask is 0 for positive floats, ~0 for negative.
        // Computed as 0 - (v >> sign_bit_index) with unsigned wrap.
        auto const sign_mask = (uint_t {} - (v >> sign_bit_traits_t::sign_bit_index));

        // Apply sign-bit flip and, for negatives, invert all bits except sign.
        uint_t base = IsSignBitHandling
                        ? (v ^ sign_mask) | (sign_bit_traits_t::sign_bit_mask & ~sign_mask)
                        : (v ^ sign_mask);

        // Shift finite values up by one if NaN occupies slot 0.
        if constexpr (nans_pos_handling == radix_nans_pos_handling::at_first) base += 1U;
        return base;
      } else {
        static_assert(std::is_arithmetic_v<Arithmetic> || is_128bit<Arithmetic>,
                      "transform() requires an arithmetic type");
      }
    }

    template <bool IsSignBitHandling = !is_unsigned_integer<Arithmetic>>
    constexpr auto operator() (auto const &x) const noexcept -> uint_t
    {
      return transform<IsSignBitHandling>(km_(x));
    }

    constexpr auto get_key_map() const noexcept -> KeyMap const & { return km_; }
  };

  template <radix_nans_pos_handling nans_pos_handling, typename T, typename KeyMap>
  constexpr auto operator() (std::in_place_type_t<T> /*unused*/, KeyMap &&key_map) const noexcept
  {
    using arithmetic_t = std::invoke_result_t<KeyMap, T>;
    return projector<nans_pos_handling, arithmetic_t, std::decay_t<KeyMap>> {
      std::forward<KeyMap>(key_map)
    };
  }
};

inline constexpr radix_uint_projection_fn radix_uint_projection {};

///< Radix digit extraction

/// Returns the bucket index for a key in a given radix pass.
/// Shifts by `pass * bits_per_pass` and masks with `radix_mask`.
/// In descending order, inverts the key first.
template <typename RadixTraits>
#if !defined(DEBUG) && !defined(_DEBUG)
RADIX_SORT_ALWAYS_INLINE
#endif
    constexpr auto nth_radix(typename RadixTraits::uint_t x, std::size_t pass) noexcept -> std::size_t
{
  if constexpr (RadixTraits::sort_order == radix_sort_order::ascending) {
    return static_cast<std::size_t>((x >> RadixTraits::bits_per_pass * pass) & RadixTraits::radix_mask);
  } else if constexpr (RadixTraits::sort_order == radix_sort_order::descending) {
    return static_cast<std::size_t>(((~x) >> RadixTraits::bits_per_pass * pass) & RadixTraits::radix_mask);
  } else {
    static_assert(RadixTraits::sort_order == radix_sort_order::ascending ||
                  RadixTraits::sort_order == radix_sort_order::descending,
                  "unsupported radix_sort_order");
  }
}

///< Radix parallel computing utils

/// Thread-chunk descriptors for distributing work across OpenMP threads.
struct thread_chunk_info
{
  std::size_t threads; ///< Total OpenMP threads.
  std::size_t remain;  ///< Threads that process one extra element.
  std::size_t step;      ///< floor(n / threads) — base elements per thread.
};

/// Per-thread chunk statistics used for sortedness detection.
template <typename T>
struct thread_chunk_stats
{
  bool has_any;   ///< Whether the chunk contains any elements.
  bool is_sorted; ///< Whether the chunk is locally sorted in radix-key order.
  T min_x;        ///< Minimum final radix key in the chunk.
  T max_x;        ///< Maximum final radix key in the chunk.
  T combined;     ///< Pass-count estimate derived from min_x/max_x.
};

/// Returns the half-open [beg, end) range assigned to thread `tid`.
#if !defined(DEBUG) && !defined(_DEBUG)
RADIX_SORT_ALWAYS_INLINE
#endif
constexpr auto compute_thread_chunk_range(std::size_t tid, std::size_t step, std::size_t remain) noexcept
    -> std::pair<std::size_t, std::size_t>
{
  std::size_t beg_index, end_index;
  if (tid < remain) {
    beg_index = tid * (step + 1);
    end_index = beg_index + (step + 1);
  } else {
    beg_index = remain * (step + 1) + (tid - remain) * step;
    end_index = beg_index + step;
  }
  return std::pair { beg_index, end_index };
}

///< Radix sort fallback sorting mode

/// Partitions boolean values into false/true groups in a single serial pass.
template <std::random_access_iterator RandIter, bool Descending>
constexpr void sort_bool(std::execution::sequenced_policy, RandIter first, RandIter last)
{
  std::size_t cnt = 0;
  for (auto curr = first; curr < last; ++curr) {
    bool const v    = static_cast<bool>(*curr);
    *curr           = !Descending;
    *(first + static_cast<std::ptrdiff_t>(cnt)) = v;
    cnt += static_cast<std::size_t>(Descending ? v : !v);
  }
}

/// Parallel boolean partition: OpenMP counting plus rewrite; without OpenMP
/// this falls back to std::partition.
template <std::random_access_iterator RandIter, bool Descending>
void sort_bool(std::execution::parallel_policy, RandIter first, RandIter last)
{
#ifdef _OPENMP
  auto const n = static_cast<std::ptrdiff_t>(last - first);
  if (n <= 1) return;

  std::size_t cnt = 0;
  #pragma omp parallel for reduction(+:cnt) schedule(static)
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    bool const v = static_cast<bool>(*(first + i));
    cnt += static_cast<std::size_t>(Descending ? v : !v);
  }

  if constexpr (std::same_as<std::iter_reference_t<RandIter>, bool &>) {
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      *(first + i) = (static_cast<std::size_t>(i) < cnt) ? Descending : !Descending;
    }
  } else {
    // vector<bool> is bit-packed: concurrent proxy writes can touch the same
    // machine word. The count above is read-only and safely parallel; the
    // rewrite must stay serial for proxy references.
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      *(first + i) = (static_cast<std::size_t>(i) < cnt) ? Descending : !Descending;
    }
  }
#else
  // std::partition's parallel overload writes through the iterator's
  // reference type. It is safe for real bool references but not for
  // std::vector<bool>'s bit-packed proxy references.
  if constexpr (std::same_as<std::iter_reference_t<RandIter>, bool &>) {
    std::partition(std::execution::par, first, last, [](bool x) { return x == Descending; });
  } else {
    std::partition(first, last, [](bool x) { return x == Descending; });
  }
#endif
}

/// Insertion sort over a bidirectional iterator range.
template <
    std::bidirectional_iterator BiIter,
    std::indirect_strict_weak_order<BiIter> Compare = std::ranges::less>
constexpr void insertion_sort(BiIter first, BiIter last, Compare comp = {})
{
  if (first == last) [[unlikely]]
    return;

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

/// Fallback LSD radix sort used by MSD for small sub-problems.
template <
    typename RadixTraits,
    typename Projection,
    bool IsSignBitHandling = false>
constexpr void integer_radix_sort(
    typename RadixTraits::value_t *RADIX_SORT_RESTRICT data,
    std::size_t const n,
    typename RadixTraits::value_t *RADIX_SORT_RESTRICT buffer,
    std::size_t const passes,
    typename RadixTraits::hist_t *RADIX_SORT_RESTRICT hist1d,
    Projection proj,
    std::size_t depth = 0)
{
  if (n == 0) return;

  for (std::size_t pass = 0; pass < passes; ++pass) {
    using hist_t = typename RadixTraits::hist_t;
    std::fill_n(hist1d, RadixTraits::num_buckets, hist_t { 0 });

    for (std::size_t i = 0; i < n; i++) {
      auto const x = proj.template operator()<IsSignBitHandling>(data[i]);
      ++hist1d[nth_radix<RadixTraits>(x, pass)];
    }

    for (std::size_t i = 1; i < RadixTraits::num_buckets; i++) {
      hist1d[i] += hist1d[i - 1];
    }

    for (std::size_t i = n; i-- > 0;) {
      auto const x = proj.template operator()<IsSignBitHandling>(data[i]);

      buffer[--hist1d[nth_radix<RadixTraits>(x, pass)]] = std::move(data[i]);
    }
    std::swap(data, buffer);
  }

  if ((depth + passes) & 1) std::move(data, data + n, buffer);
}

///< Implementations for LSD/MSD and sequential/parallel execution.

// Dispatcher selected by options, iterator, allocator, and projection.
template <
    typename RadixTraits,
    std::random_access_iterator RandIter,
    unsigned_integral_projection<std::iter_value_t<RandIter>> Projection>
struct radix_sort_impl_dispatcher;

///< LSD + seq — sequential, least-significant-digit-first
template <
    typename RadixTraits,
    std::random_access_iterator RandIter,
    unsigned_integral_projection<std::iter_value_t<RandIter>> Projection>
requires (
    RadixTraits::sort_strategy == radix_sort_strategy::lsd &&
    RadixTraits::execution_policy == radix_execution_policy::seq)
struct radix_sort_impl_dispatcher<RadixTraits, RandIter, Projection>
    : RadixTraits
{
  // Re-export frequently used types and constants from the base trait.
  using base = RadixTraits;
  using base::histogram_stack_threshold_bytes;
  using base::last_pass;
  using base::num_buckets;
  using base::num_passes;
  using base::pass_indices;
  using base::sort_order;
  using typename base::aligned_hist2d_t;
  using typename base::hist_t;
  using typename base::key_t;
  using typename base::uint_t;
  using typename base::value_t;
  using hist2d_t = hist_t (*)[num_buckets];

  /// Single-pass histogram builder and sortedness checker.
  /// Returns true if the input is already in the desired order.
  static constexpr auto build_histogram(value_t const *data, std::size_t const n, hist2d_t hist2d, Projection proj)
      -> bool
  {
    // Compare the unsigned radix key (bit pattern), NOT the raw floating value.
    // This correctly handles ±0.0: they compare equal as floats but have
    // distinct bit patterns, and radix sort orders them by pattern.
    //
    // For ascending we expect prev <= x  (i.e. x >= prev).
    // For descending we expect prev >= x  (i.e. x <= prev).
    auto comp = std::conditional_t<
        sort_order == radix_sort_order::ascending,
        std::greater_equal<uint_t>,
        std::less_equal<uint_t>> {};

    // Sentinels chosen so that the very first comparison is always true:
    //   ascending : prev = 0        -> x >= 0        always true
    //   descending: prev = UINT_MAX -> x <= UINT_MAX always true
    auto prev = sort_order == radix_sort_order::ascending
                  ? std::numeric_limits<uint_t>::lowest()
                  : std::numeric_limits<uint_t>::max();

    auto const &key_map = proj.get_key_map();
    bool is_sorted      = true;

    for (std::size_t i = 0; i < n; ++i) {
      auto const x = Projection::transform(key_map(data[i]));

      is_sorted = is_sorted && comp(x, prev);
      prev      = x;

      // Build histograms for all passes in a single scan (fold over
      // pass_indices at compile time). Scanning once instead of num_passes
      // times keeps the loop in L1 cache.
      [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        ((++hist2d[Is][nth_radix<RadixTraits>(x, Is)]), ...);
      }(pass_indices);
    }
    return is_sorted;
  }

  /// Converts per-pass bucket counts to prefix-sum offsets.
  /// Returns non-empty bucket count per pass (used to skip trivial passes).
  template <std::size_t... Is>
  static constexpr void prefix_sum(hist2d_t hist2d, std::index_sequence<Is...> /*unused*/, std::size_t (&non_empty_counts)[sizeof...(Is)])
  {
    auto process = [&](std::size_t index) -> void {
      non_empty_counts[index] = (hist2d[index][0] != 0);
      for (std::size_t i = 1; i < num_buckets; ++i) {
        non_empty_counts[index] += (hist2d[index][i] != 0);
        hist2d[index][i] += hist2d[index][i - 1];
      }
    };
    (process(Is), ...);
  }

  /// Scatters all passes. Sign-bit correction deferred to the last pass.
  /// Returns pointer to the sorted data (may be data or buffer depending on
  /// pass-count parity).
  static constexpr auto do_scatter(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const n,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const (&non_empty_counts)[num_passes],
      hist2d_t hist2d,
      Projection proj) -> value_t *
  {
    // All passes except the last one: sign-bit correction is not needed.
    for (std::size_t pass = 0; pass < last_pass; ++pass) {
      if (non_empty_counts[pass] <= 1) {
        continue; // All elements have the same digit; no reordering needed.
      }
      for (std::size_t i = n; i-- > 0;) {
        auto const x = proj.template operator()<false>(data[i]);

        buffer[--hist2d[pass][nth_radix<RadixTraits>(x, pass)]] = std::move(data[i]);
      }
      std::swap(data, buffer);
    }

    // Last pass: apply full sign-bit handling if the key type is signed.
    if (non_empty_counts[last_pass] > 1) {
      for (std::size_t i = n; i-- > 0;) {
        auto const x = proj(data[i]); // uses the default `IsSignBitHandling`

        buffer[--hist2d[last_pass][nth_radix<RadixTraits>(x, last_pass)]] = std::move(data[i]);
      }
      std::swap(data, buffer);
    }
    return data;
  }

  /// Entry point: builds histogram, computes prefix sums, scatters all passes.
  /// Always leaves the sorted result in the original array.
  template <radix_sort_allocator_for<std::iter_value_t<RandIter>> Allocator>
  static constexpr void sort(value_t *RADIX_SORT_RESTRICT data, std::size_t const n, Projection proj, Allocator const &allocator)
  {
    auto *const original = data;

    auto run_sort = [&](auto &hist2d) constexpr {
      // Step 1: build histograms and check sortedness.
      if (build_histogram(data, n, hist2d, proj)) {
        return; // Already sorted; nothing to do.
      }

      // Allocate the temporary element buffer only after the sortedness check:
      // already-sorted input should not pay for n default constructions.
      allocator_holder<Allocator> holder(n, allocator);
      auto *RADIX_SORT_RESTRICT buffer = holder.data();

      // Step 2: convert counts to offsets and get non-empty bucket counts.
      std::size_t non_empty_counts[num_passes];
      prefix_sum(hist2d, pass_indices, non_empty_counts);

      // Step 3: scatter all passes.
      // The result may end up in the temporary buffer if the number of passes
      // executed is odd.
      auto *result = do_scatter(data, n, buffer, non_empty_counts, hist2d, proj);

      // Step 4: if the sorted data is not in the original array, move it back.
      if (result != original) std::move(result, result + n, original);
    };

    std::size_t const hist_bytes = num_passes * num_buckets * sizeof(hist_t);
    if constexpr (hist_bytes <= histogram_stack_threshold_bytes) {
      aligned_hist2d_t hist2d {}; // init
      run_sort(hist2d.storage_);
    } else {
      histogram_heap_holder<aligned_hist2d_t, false> hist2d(new aligned_hist2d_t());
      run_sort(hist2d.data()->storage_);
    }
  }
};

///< MSD + seq — sequential, most-significant-digit-first
template <
    typename RadixTraits,
    std::random_access_iterator RandIter,
    unsigned_integral_projection<std::iter_value_t<RandIter>> Projection>
requires (
    RadixTraits::sort_strategy == radix_sort_strategy::msd &&
    RadixTraits::execution_policy == radix_execution_policy::seq)
struct radix_sort_impl_dispatcher<RadixTraits, RandIter, Projection>
    : RadixTraits
{
  // Re-export frequently used types and constants from the base trait.
  using base = RadixTraits;
  using base::bits_per_pass;
  using base::first_pass;
  using base::histogram_stack_threshold_bytes;
  using base::is_sign_handling_on_first_pass;
  using base::msd_fallback_to_lsd_threshold;
  using base::num_buckets;
  using base::num_passes;
  using base::sort_order;
  using typename base::aligned_hist2d_t;
  using typename base::hist_t;
  using typename base::key_t;
  using typename base::uint_t;
  using typename base::value_t;
  using hist2d_t = hist_t (*)[num_buckets];

  /// First-pass scan: builds MSB histogram, checks sortedness, computes msb.
  /// Returns {msb index, is sorted}.
  static constexpr auto first_pass_scan(value_t const *data, std::size_t const n, hist2d_t hist2d, Projection proj)
      -> std::pair<std::size_t, bool>
  {
    auto prev = sort_order == radix_sort_order::ascending
                  ? std::numeric_limits<uint_t>::lowest()
                  : std::numeric_limits<uint_t>::max();

    auto comp = std::conditional_t<
        sort_order == radix_sort_order::ascending,
        std::greater_equal<uint_t>,
        std::less_equal<uint_t>> {};

    auto const &key_map = proj.get_key_map();
    uint_t combined {};
    bool sorted = true;
    for (std::size_t i = 0; i < n; ++i) {
      auto const key = key_map(data[i]);
      auto const x   = Projection::transform(key);

      sorted = sorted && comp(x, prev);
      prev   = x;

      // OR all keys' bit patterns to find the overall msb.
      // This determines the actual pass count in the sort step,
      // skipping passes for leading-zero bytes at no extra scan cost.
      //
      // `bit_cast(key)` is the cheaper pass-count estimate and is sufficient
      // for every key type except float at_first: that transform adds 1 and
      // can carry into a higher byte. In that one case use the transformed
      // key so the pass count cannot underestimate the scatter key.
      if constexpr (std::is_floating_point_v<key_t> &&
                    RadixTraits::nans_pos_handling == radix_nans_pos_handling::at_first) {
        combined |= x;
      } else {
        combined |= std::bit_cast<uint_t>(key);
      }
      ++hist2d[first_pass][nth_radix<RadixTraits>(x, first_pass)];
    }

    return { highest_one_bit_index(combined), sorted };
  }

  /// Builds the histogram for a given non-first pass.
  static constexpr void build_histogram(value_t const *data, std::size_t const n, hist2d_t hist2d, std::size_t const pass, Projection proj)
  {
    for (std::size_t i = 0; i < n; ++i) {
      auto const x = proj.template operator()<false>(data[i]);
      ++hist2d[pass][nth_radix<RadixTraits>(x, pass)];
    }
  }

  /// Converts bucket counts to prefix-sum offsets for a pass.
  static constexpr auto prefix_sum(hist2d_t hist2d, std::size_t const pass)
      -> std::size_t
  {
    std::size_t non_empty_count = (hist2d[pass][0] != 0);
    for (std::size_t i = 1; i < num_buckets; ++i) {
      non_empty_count += (hist2d[pass][i] != 0);
      hist2d[pass][i] += hist2d[pass][i - 1];
    }
    return non_empty_count;
  }

  /// Scatters elements into the buffer for a given pass.
  template <bool IsSignBitHandling = is_sign_handling_on_first_pass>
  static constexpr void do_scatter(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const n,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const pass,
      hist2d_t hist2d,
      Projection proj)
  {
    for (std::size_t i = n; i-- > 0;) {
      auto const x = proj.template operator()<IsSignBitHandling>(data[i]);

      buffer[--hist2d[pass][nth_radix<RadixTraits>(x, pass)]] = std::move(data[i]);
    }
  }

  /// Iterates over buckets after scatter; recurses into multi-element buckets.
  static constexpr void recurse_buckets(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const n,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const pass,
      hist2d_t hist2d,
      Projection proj,
      std::size_t depth = 0)
  {
    for (std::size_t i = 0; i < num_buckets; ++i) {
      std::size_t chunk_beg = hist2d[pass][i];
      std::size_t chunk_end = (i + 1 < num_buckets) ? hist2d[pass][i + 1] : n;

      if (std::size_t chunk_size = chunk_end - chunk_beg; chunk_size > 1) {
        // Recurse to the next lower digit, increasing depth.
        do_msd_recursion(
            buffer + chunk_beg,
            chunk_size,
            data + chunk_beg,
            pass - 1,
            hist2d,
            proj,
            depth + 1);
      } else if (chunk_size == 1 && (depth & 1) == 0) {
        // For singleton buckets at even depth, move the element back to the
        // original array because the buffer roles alternate each recursion.
        data[chunk_beg] = std::move(buffer[chunk_beg]);
      }
    }
  }

  /// Recursively sorts sub-problem for a given pass.
  /// Falls back to LSD if sub-problem is small or no lower digits remain.
  static constexpr void do_msd_recursion(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const n,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const pass,
      hist2d_t hist2d,
      Projection proj,
      std::size_t depth = 0)
  {
    auto *hist1d = hist2d[pass];
    // Fallback to LSD when the sub-problem is small or no lower digits remain.
    if (n <= msd_fallback_to_lsd_threshold || pass < 1) {
      // `pass + 1` because LSD expects the number of passes, not the index.
      integer_radix_sort<RadixTraits>(data, n, buffer, pass + 1, hist1d, proj, depth);
      return;
    }

    // Step 1 : Clear the histogram for the current pass.
    std::fill_n(hist1d, num_buckets, hist_t { 0 });

    // Step 2 : build histogram for the current pass.
    build_histogram(data, n, hist2d, pass, proj);

    // Step 3 :
    if (std::size_t non_empty_count = prefix_sum(hist2d, pass); non_empty_count <= 1) {
      // If all elements share the same digit, skip scatter and go to next pass.
      return do_msd_recursion(data, n, buffer, pass - 1, hist2d, proj, depth);
    }

    // Step 4 : scatter using the current pass (no sign-bit handling for
    // non-first passes).
    do_scatter<false>(data, n, buffer, pass, hist2d, proj);
    // Step 5 : recurse into each bucket.
    recurse_buckets(data, n, buffer, pass, hist2d, proj, depth);
  }

  /// Entry point: first-pass scan, then recursive MSD partitioning.
  /// Always leaves the sorted result in the original array.
  template <radix_sort_allocator_for<std::iter_value_t<RandIter>> Allocator>
  requires (RadixTraits::sort_stability == radix_sort_stability::stable)
  static constexpr void sort(value_t *RADIX_SORT_RESTRICT data, std::size_t const n, Projection proj, Allocator const &allocator)
  {
    auto run_sort = [&](auto &hist2d) constexpr {
      // Only the first pass histogram needs to be cleared; other passes will be
      // cleared individually in `do_msd_recursion`.
      std::fill_n(hist2d[first_pass], num_buckets, hist_t { 0 });

      // First pass scan: builds MSB histogram, checks sortedness, computes msb.
      auto const [msb, sorted] = first_pass_scan(data, n, hist2d, proj);
      if (sorted) return;

      // Allocate the temporary element buffer only after the sortedness check.
      allocator_holder<Allocator> holder(n, allocator);
      auto *RADIX_SORT_RESTRICT buffer = holder.data();

      // Compute the actual number of passes needed based on the highest set bit.
      // Example: for 32-bit with 8-bit chunks, msb=24 -> passes=(24+8)/8=4.
      auto const passes = (msb + bits_per_pass) / bits_per_pass;

      // If the full number of passes is needed, the first pass histogram is
      // ready.
      if (passes == num_passes && prefix_sum(hist2d, first_pass) > 1) {
        // Scatter using the first pass (with sign-bit handling if needed).
        do_scatter(data, n, buffer, first_pass, hist2d, proj);
        if constexpr (num_passes == 1) {
          // A single-pass MSD sort has no deeper digit; the scattered result
          // is still in the temporary buffer, so move it back directly.
          std::move(buffer, buffer + n, data);
        } else {
          recurse_buckets(data, n, buffer, first_pass, hist2d, proj);
        }
      } else {
        // Start recursion from the highest pass that actually contains data.
        do_msd_recursion(data, n, buffer, passes - 1, hist2d, proj);
      }
    };

    std::size_t const hist_bytes = num_passes * num_buckets * sizeof(hist_t);
    // Pre-allocate histogram memory for all passes at once,
    // prevent memory allocation overhead in every recursion.
    if constexpr (hist_bytes <= histogram_stack_threshold_bytes) {
      aligned_hist2d_t hist2d; // not init
      run_sort(hist2d.storage_);
    } else {
      histogram_heap_holder<aligned_hist2d_t, false> hist2d(new aligned_hist2d_t);
      run_sort(hist2d.data()->storage_);
    }
  }

  template <bool IsSignBitHandling = is_sign_handling_on_first_pass>
  static constexpr void inplace_partition(value_t *RADIX_SORT_RESTRICT data, std::size_t const pass, hist2d_t hist2d, Projection proj)
  {
    auto *hist1d = hist2d[pass];

    // Convert prefix-sum end offsets to bucket start offsets (filling pointers),
    // while remembering the end offsets.
    hist_t *end_pos = hist2d[num_passes]; // Take a detailed look at the documentation for aligned_hist2d_t
    if (std::is_constant_evaluated()) {
      std::copy_n(hist1d, num_buckets, end_pos);
      std::copy_n(end_pos, num_buckets - 1, hist1d + 1);
    } else {
      std::memcpy(end_pos, hist1d, num_buckets * sizeof(hist_t));
      std::memcpy(hist1d + 1, end_pos, (num_buckets - 1) * sizeof(hist_t));
    }
    hist1d[0] = 0;

    for (std::size_t i = 0; i < num_buckets; ++i) {
      while (hist1d[i] < end_pos[i]) {
        std::size_t const j = hist1d[i];
        auto const x        = proj.template operator()<IsSignBitHandling>(data[j]);
        auto const bucket   = nth_radix<RadixTraits>(x, pass);
        if (bucket == i) {
          ++hist1d[i];
        } else {
          std::swap(data[j], data[hist1d[bucket]]);
          ++hist1d[bucket];
        }
      }
    }
  }

  static constexpr void inplace_recurse_buckets(value_t *data, std::size_t const pass, hist2d_t hist2d, Projection proj)
  {
    auto *hist1d = hist2d[pass];
    for (std::size_t i = 0, prev_end = 0; i < num_buckets; ++i) {
      std::size_t const end = hist1d[i];
      if (std::size_t const chunk_size = end - prev_end; chunk_size > 1) {
        inplace_msd_recursion(data + prev_end, chunk_size, pass - 1, hist2d, proj);
      }
      prev_end = end;
    }
  }

  static constexpr void inplace_msd_recursion(value_t *data, std::size_t const n, std::size_t const pass, hist2d_t hist2d, Projection proj)
  {
    if (n <= msd_fallback_to_lsd_threshold || pass < 1) {
      std::sort(data, data + n, [proj](auto const &a, auto const &b) {
        if constexpr (sort_order == radix_sort_order::ascending) {
          return proj.template operator()<false>(a) < proj.template operator()<false>(b);
        } else {
          return proj.template operator()<false>(b) < proj.template operator()<false>(a);
        }
      });
      return;
    }
    // Step 1 : Clear the histogram for the current pass.
    auto *hist1d = hist2d[pass];
    std::fill_n(hist1d, num_buckets, hist_t { 0 });

    // Step 2 : Build histogram for the current pass.
    build_histogram(data, n, hist2d, pass, proj);

    // Step 3 : All elements share the same digit → skip partition, go deeper.
    if (std::size_t non_empty_count = prefix_sum(hist2d, pass); non_empty_count <= 1) {
      return inplace_msd_recursion(data, n, pass - 1, hist2d, proj);
    }

    // Step 4 : In-place partition (no sign-bit handling for non-first passes).
    inplace_partition<false>(data, pass, hist2d, proj);

    // Step 5 : Recurse into every bucket.
    inplace_recurse_buckets(data, pass, hist2d, proj);
  }

  static constexpr void sort(value_t *data, std::size_t const n, Projection proj)
  requires (RadixTraits::sort_stability == radix_sort_stability::unstable)
  {
    auto run_sort = [&](auto &hist2d) constexpr {
      std::fill_n(hist2d[first_pass], num_buckets, hist_t { 0 });

      auto const [msb, sorted] = first_pass_scan(data, n, hist2d, proj);
      if (sorted) return;

      auto const passes = (msb + bits_per_pass) / bits_per_pass;

      if (passes == num_passes && prefix_sum(hist2d, first_pass) > 1) {
        inplace_partition(data, first_pass, hist2d, proj);
        if constexpr (num_passes > 1) {
          inplace_recurse_buckets(data, first_pass, hist2d, proj);
        }
      } else {
        inplace_msd_recursion(data, n, passes - 1, hist2d, proj);
      }
    };

    std::size_t const hist_bytes = sizeof(aligned_hist2d_t);
    if constexpr (hist_bytes <= histogram_stack_threshold_bytes) {
      aligned_hist2d_t hist2d; // not init
      run_sort(hist2d.storage_);
    } else {
      histogram_heap_holder<aligned_hist2d_t, false> hist2d(new aligned_hist2d_t);
      run_sort(hist2d.data()->storage_);
    }
  }
};

#ifdef _OPENMP
/// Each thread builds a private histogram; prefix_sum merges them.
template <typename RadixTraits, typename Projection>
struct radix_sort_par_helpers : RadixTraits
{
  using base = RadixTraits;
  using base::first_pass;
  using base::histogram_stack_threshold_bytes;
  using base::num_buckets;
  using base::sort_order;
  using typename base::hist_t;
  using typename base::key_t;
  using typename base::uint_t;
  using typename base::value_t;
  using hist2d_t = hist_t (*)[num_buckets];

  /// Like MSD+seq::first_pass_scan but with per-thread histograms.
  static auto first_pass_scan(
      value_t const *data,
      thread_chunk_info const info,
      hist2d_t hist2d,
      Projection proj) -> std::pair<std::size_t, bool>
  {
    auto comp = std::conditional_t<
        sort_order == radix_sort_order::ascending,
        std::greater_equal<uint_t>,
        std::less_equal<uint_t>> {};

    auto const &key_map       = proj.get_key_map();
    std::size_t const threads = info.threads;
    std::size_t const remain  = info.remain;
    std::size_t const step    = info.step;

    using chunk_stats_t     = thread_chunk_stats<uint_t>;
    auto const thread_bytes = threads * sizeof(chunk_stats_t);
    histogram_heap_holder<chunk_stats_t, true> stats_array {
      HYBRID_ALIGNED_ALLOC_THRESHOLD(
          thread_bytes,
          std::hardware_constructive_interference_size,
          histogram_stack_threshold_bytes)
    };
    std::memset(stats_array.data(), 0, thread_bytes);

#  pragma omp parallel num_threads((int) threads)
    {
      int const tid         = omp_get_thread_num();
      auto const [beg, end] = compute_thread_chunk_range(static_cast<std::size_t>(tid), step, remain);

      bool const has_any = (beg < end);
      bool sorted        = true;
      auto min_x         = std::numeric_limits<uint_t>::max();
      auto max_x         = std::numeric_limits<uint_t>::lowest();
      auto prev          = sort_order == radix_sort_order::ascending
                             ? std::numeric_limits<uint_t>::lowest()
                             : std::numeric_limits<uint_t>::max();

      for (std::size_t i = beg; i < end; ++i) {
        auto const key = key_map(data[i]);
        auto const x = Projection::transform(key);
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;

        sorted = sorted && comp(x, prev);
        prev   = x;

        ++hist2d[tid][nth_radix<RadixTraits>(x, first_pass)];
      }

      // Recover the pass-count estimate from the already-computed transformed
      // min/max: unsigned keys can use them directly; signed/float values need
      // the sign-bit normalization that maps their range back to raw bits.
      // For all non-negative signed/float values `min_x` has the sign bit set
      // (the transform adds it as a constant prefix), so clearing it recovers
      // the raw span. Any negative value clears `min_x`'s sign bit and forces
      // the full pass count.
      uint_t combined_local = min_x | max_x;
      if constexpr (is_signed_integer<key_t> || std::is_floating_point_v<key_t>) {
        if ((min_x & RadixTraits::sign_bit_mask) != 0) {
          combined_local &= ~RadixTraits::sign_bit_mask;
        } else {
          combined_local = RadixTraits::sign_bit_mask;
        }
      }
      stats_array[static_cast<std::size_t>(tid)] = chunk_stats_t { has_any, sorted, min_x, max_x, combined_local };
    }

    // Merge per-thread statistics.
    bool sorted_all     = true;
    uint_t combined     = 0;
    uint_t prev_extreme = sort_order == radix_sort_order::ascending
                            ? std::numeric_limits<uint_t>::lowest() // 0
                            : std::numeric_limits<uint_t>::max();

    for (std::size_t i = 0; i < threads; ++i) {
      auto const &s = stats_array[i];
      if (!s.has_any) continue;

      combined |= s.combined;

      if constexpr (sort_order == radix_sort_order::ascending) {
        sorted_all   = sorted_all && (s.min_x >= prev_extreme);
        prev_extreme = s.max_x;
      } else {
        sorted_all   = sorted_all && (s.max_x <= prev_extreme);
        prev_extreme = s.min_x;
      }
      sorted_all = sorted_all && s.is_sorted;
    }
    return { highest_one_bit_index(combined), sorted_all };
  }

  /// Per-thread histogram builder (like the seq version but parallelized).
  template <bool IsSignBitHandling = false>
  static void build_histogram(
      value_t *data,
      thread_chunk_info const info,
      hist2d_t hist2d,
      std::size_t const pass,
      Projection proj)
  {
    std::size_t const threads = info.threads;
    std::size_t const remain  = info.remain;
    std::size_t const step    = info.step;
#  pragma omp parallel num_threads((int) threads)
    {
      int const tid         = omp_get_thread_num();
      auto const [beg, end] = compute_thread_chunk_range(static_cast<std::size_t>(tid), step, remain);

      for (std::size_t i = beg; i < end; ++i) {
        auto const x = proj.template operator()<IsSignBitHandling>(data[i]);
        ++hist2d[tid][nth_radix<RadixTraits>(x, pass)];
      }
    }
  }

  /// Merges per-thread histogram into global prefix-sum offsets (N-shaped
  /// scan). After this, hist2d[tid][bucket] is the global start offset for that
  /// thread and bucket. Returns the number of non-empty buckets.
  static auto prefix_sum(hist2d_t hist2d, std::size_t threads) -> std::size_t
  {
    for (std::size_t tid = 1; tid < threads; ++tid) {
      hist2d[tid][0] += hist2d[tid - 1][0];
    }

    std::size_t non_empty = (hist2d[threads - 1][0] != 0);
    for (std::size_t i = 1; i < num_buckets; ++i) {
      auto const last = hist2d[threads - 1][i - 1];
      hist2d[0][i] += last;

      for (std::size_t tid = 1; tid < threads; ++tid) {
        hist2d[tid][i] += hist2d[tid - 1][i];
      }

      non_empty += (hist2d[threads - 1][i] - last != 0);
    }
    return non_empty;
  }

  /// Per-thread scatter (like the seq version but parallelized).
  template <bool IsSignBitHandling = false>
  static void do_scatter(
      value_t *RADIX_SORT_RESTRICT data,
      thread_chunk_info const info,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const pass,
      hist2d_t hist2d,
      Projection proj)
  {
    std::size_t const threads = info.threads;
    std::size_t const remain  = info.remain;
    std::size_t const step    = info.step;
#  pragma omp parallel num_threads((int) threads)
    {
      int tid         = omp_get_thread_num();
      auto [beg, end] = compute_thread_chunk_range(static_cast<std::size_t>(tid), step, remain);
      for (std::size_t i = end; i-- > beg;) {
        auto const x = proj.template operator()<IsSignBitHandling>(data[i]);

        buffer[--hist2d[tid][nth_radix<RadixTraits>(x, pass)]] = std::move(data[i]);
      }
    }
  }
};

///< LSD + par — parallel version of LSD+seq (requires _OPENMP)
/// Algorithm is the same; key difference: each thread builds its own histogram
/// and scatters elements independently. See LSD + seq for algorithm details.
template <
    typename RadixTraits,
    std::random_access_iterator RandIter,
    unsigned_integral_projection<std::iter_value_t<RandIter>> Projection>
requires (
    RadixTraits::sort_strategy == radix_sort_strategy::lsd &&
    RadixTraits::execution_policy == radix_execution_policy::par)
struct radix_sort_impl_dispatcher<RadixTraits, RandIter, Projection>
    : public radix_sort_par_helpers<RadixTraits, Projection>
{
  using base = radix_sort_par_helpers<RadixTraits, Projection>;
  using base::bits_per_pass;
  using base::build_histogram;
  using base::do_scatter;
  using base::first_pass;
  using base::first_pass_scan;
  using base::histogram_stack_threshold_bytes;
  using base::is_sign_handling_on_first_pass;
  using base::num_buckets;
  using base::num_passes;
  using base::prefix_sum;
  using typename base::hist_t;
  using typename base::value_t;
  using hist2d_t = hist_t (*)[num_buckets];

  /// Entry point (parallel LSD). Same algorithm as LSD+seq; uses per-thread
  /// histograms and prefix_sum merging for parallel passes.
  template <radix_sort_allocator_for<std::iter_value_t<RandIter>> Allocator>
  static void sort(value_t *RADIX_SORT_RESTRICT data, std::size_t const n, Projection proj, Allocator const &allocator)
  {
    auto *const original = data;

    std::size_t const threads = ::omp_in_parallel() ? std::size_t { 1 } : static_cast<std::size_t>(::omp_get_max_threads());
    // Per-thread histogram: hist2d[tid][bucket] avoids atomic contention.
    std::size_t const hist_size  = threads * num_buckets;
    std::size_t const hist_bytes = hist_size * sizeof(hist_t);
    thread_chunk_info const chunk_info(threads, n % threads, n / threads);

    histogram_heap_holder<hist_t, true> hist_storage {
      HYBRID_ALIGNED_ALLOC_THRESHOLD(
          hist_bytes,
          std::hardware_constructive_interference_size,
          histogram_stack_threshold_bytes)
    };
    std::memset(hist_storage.data(), 0, hist_bytes);
    auto hist2d = reinterpret_cast<hist2d_t>(hist_storage.data());

    // Unlike LSD+seq's single-scan multi-pass histogram, the 2D per-thread
    // layout requires iterative histogram-scatter per pass.
    auto [msb, sorted] = first_pass_scan(data, chunk_info, hist2d, proj);
    if (sorted) return;

    allocator_holder<Allocator> holder(n, allocator);
    auto *RADIX_SORT_RESTRICT buffer = holder.data();

    if (std::size_t num_empty_count = prefix_sum(hist2d, threads); num_empty_count > 1) {
      base::template do_scatter<is_sign_handling_on_first_pass>(data, chunk_info, buffer, first_pass, hist2d, proj);
      std::swap(data, buffer);
    }

    auto const passes = (msb + bits_per_pass) / bits_per_pass;

    // Process remaining passes (from 1 to passes-1).
    for (std::size_t pass = 1; pass < passes; ++pass) {
      std::memset(hist_storage.data(), 0, hist_bytes);

      if (pass != passes - 1 || passes != num_passes) {
        build_histogram(data, chunk_info, hist2d, pass, proj);
        if (prefix_sum(hist2d, threads) > 1) {
          do_scatter(data, chunk_info, buffer, pass, hist2d, proj);
          std::swap(data, buffer);
        }
      } else {
        base::template build_histogram<true>(data, chunk_info, hist2d, pass, proj);
        if (prefix_sum(hist2d, threads) > 1) {
          base::template do_scatter<true>(data, chunk_info, buffer, pass, hist2d, proj);
          std::swap(data, buffer);
        }
      }
    }

    // If the sorted data is in the temporary buffer, move it back to the
    // original array (this happens when the number of passes executed is odd).
    if (data != original) std::move(data, data + n, original);
  }
};

///< MSD + par — parallel version of MSD+seq (requires _OPENMP)
/// Algorithm is the same; key difference: each sub-problem at the top level
/// is processed by separate OpenMP threads. See MSD + seq for algorithm
/// details.
template <
    typename RadixTraits,
    std::random_access_iterator RandIter,
    unsigned_integral_projection<std::iter_value_t<RandIter>> Projection>
requires (
    RadixTraits::sort_strategy == radix_sort_strategy::msd &&
    RadixTraits::execution_policy == radix_execution_policy::par)
struct radix_sort_impl_dispatcher<RadixTraits, RandIter, Projection>
    : public radix_sort_par_helpers<RadixTraits, Projection>
{
  using base = radix_sort_par_helpers<RadixTraits, Projection>;
  using base::bits_per_pass;
  using base::build_histogram;
  using base::do_scatter;
  using base::first_pass;
  using base::first_pass_scan;
  using base::histogram_stack_threshold_bytes;
  using base::is_sign_handling_on_first_pass;
  using base::msd_fallback_to_lsd_threshold;
  using base::num_buckets;
  using base::num_passes;
  using base::prefix_sum;
  using base::sort_order;
  using typename base::aligned_hist2d_t;
  using typename base::hist_t;
  using typename base::value_t;
  using hist2d_t = hist_t (*)[num_buckets];

  /// Iterates buckets after scatter, parallelized at the bucket level.
  static void recurse_buckets(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const n,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const pass,
      hist2d_t hist2d,
      thread_chunk_info const info,
      Projection proj,
      std::size_t depth = 0)
  {
    // static schedule: bucket sizes vary but static avoids steal overhead
#  pragma omp parallel for schedule(static) \
      num_threads((int) info.threads) if (info.threads > 1 && !omp_in_parallel())
    // Compatibility:
    //   MSVC provides '/openmp' '/openmp:experimental' '/openmp:llvm'
    //   '/openmp' needs a signed index variable
    for (int i = 0; i < static_cast<int>(num_buckets); ++i) {
      std::size_t const bucket = static_cast<std::size_t>(i);
      std::size_t chunk_beg = hist2d[0][bucket];
      std::size_t chunk_end = (bucket + 1 < num_buckets) ? hist2d[0][bucket + 1] : n;

      if (std::size_t chunk_size = chunk_end - chunk_beg; chunk_size > 1) {
        do_msd_recursion(
            buffer + chunk_beg,
            chunk_size,
            data + chunk_beg,
            pass - 1,
            info,
            proj,
            depth + 1);
      } else if (chunk_size == 1 && (depth & 1) == 0) {
        data[chunk_beg] = std::move(buffer[chunk_beg]);
      }
    }
  }

  /// Same logic as MSD+seq::do_msd_recursion, but disables nested OpenMP
  /// parallelism once inside a parallel region.
  static void do_msd_recursion(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const n,
      value_t *RADIX_SORT_RESTRICT buffer,
      std::size_t const pass,
      thread_chunk_info const info,
      Projection proj,
      std::size_t depth = 0)
  {
    // Disable nested parallelism once inside a parallel region. Recursing
    // with all threads would oversubscribe and hurt cache locality.
    std::size_t const threads = omp_in_parallel() ? std::size_t { 1 } : info.threads;
    std::size_t const hist_size  = std::size_t { threads } * num_buckets;
    std::size_t const hist_bytes = hist_size * sizeof(hist_t);

    histogram_heap_holder<hist_t, true> hist_storage {
      HYBRID_ALIGNED_ALLOC_THRESHOLD(
          hist_bytes,
          std::hardware_constructive_interference_size,
          histogram_stack_threshold_bytes)
    };
    auto hist2d  = reinterpret_cast<hist2d_t>(hist_storage.data());
    auto *hist1d = hist2d[0];

    if (n <= msd_fallback_to_lsd_threshold || pass < 1) {
      integer_radix_sort<RadixTraits>(data, n, buffer, pass + 1, hist1d, proj, depth);
      return;
    }

    std::memset(hist_storage.data(), 0, hist_bytes);

    thread_chunk_info const sub_info(threads, n % threads, n / threads);
    build_histogram(data, sub_info, hist2d, pass, proj);

    if (prefix_sum(hist2d, threads) <= 1) {
      do_msd_recursion(data, n, buffer, pass - 1, info, proj, depth);
      return;
    }
    do_scatter(data, sub_info, buffer, pass, hist2d, proj);
    recurse_buckets(data, n, buffer, pass, hist2d, sub_info, proj, depth);
  }

  /// Entry point (parallel MSD). Same as MSD+seq with parallel first-pass
  /// scan; recursion falls back to sequential once inside a parallel region.
  template <radix_sort_allocator_for<std::iter_value_t<RandIter>> Allocator>
  static void sort(value_t *RADIX_SORT_RESTRICT data, std::size_t const n, Projection proj, Allocator const &allocator)
  {
    std::size_t const threads    = ::omp_in_parallel() ? std::size_t { 1 } : static_cast<std::size_t>(::omp_get_max_threads());
    std::size_t const hist_size  = threads * num_buckets;
    std::size_t const hist_bytes = hist_size * sizeof(hist_t);
    thread_chunk_info const chunk_info(threads, n % threads, n / threads);

    histogram_heap_holder<hist_t, true> hist_storage {
      HYBRID_ALIGNED_ALLOC_THRESHOLD(
          hist_bytes,
          std::hardware_constructive_interference_size,
          histogram_stack_threshold_bytes)
    };
    std::memset(hist_storage.data(), 0, hist_bytes);
    auto hist2d = reinterpret_cast<hist2d_t>(hist_storage.data());

    auto [msb, sorted] = first_pass_scan(data, chunk_info, hist2d, proj);
    if (sorted) return;

    allocator_holder<Allocator> holder(n, allocator);
    auto *RADIX_SORT_RESTRICT buffer = holder.data();

    auto const passes = (msb + bits_per_pass) / bits_per_pass;
    if (passes == num_passes && prefix_sum(hist2d, threads) > 1) {
      base::template do_scatter<true>(data, chunk_info, buffer, first_pass, hist2d, proj);
      if constexpr (num_passes == 1) {
        std::move(buffer, buffer + n, data);
      } else {
        recurse_buckets(data, n, buffer, first_pass, hist2d, chunk_info, proj);
      }
    } else {
      do_msd_recursion(data, n, buffer, passes - 1, chunk_info, proj);
    }
  }

  /// American-flag partition for one MSD pass. The last thread row holds the
  /// global bucket end offsets; the row after it is used as scratch.
  template <bool IsSignBitHandling = is_sign_handling_on_first_pass>
  static void inplace_partition(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const pass,
      hist2d_t hist2d,
      std::size_t const threads,
      Projection proj)
  {
    auto *RADIX_SORT_RESTRICT hist1d  = hist2d[threads - 1];
    auto *RADIX_SORT_RESTRICT end_pos = hist2d[threads];
    std::memcpy(end_pos, hist1d, num_buckets * sizeof(hist_t));
    std::memcpy(hist1d + 1, end_pos, (num_buckets - 1) * sizeof(hist_t));
    hist1d[0] = 0;

    for (std::size_t i = 0; i < num_buckets; ++i) {
      while (hist1d[i] < end_pos[i]) {
        std::size_t const j = hist1d[i];
        auto const x        = proj.template operator()<IsSignBitHandling>(data[j]);
        auto const bucket   = nth_radix<RadixTraits>(x, pass);
        if (bucket == i) {
          ++hist1d[i];
        } else {
          std::swap(data[j], data[hist1d[bucket]]);
          ++hist1d[bucket];
        }
      }
    }
  }

  /// Parallel bucket recursion mirroring the stable MSD par path.
  static void inplace_recurse_buckets(
      value_t *RADIX_SORT_RESTRICT data,
      std::size_t const pass,
      hist2d_t hist2d,
      thread_chunk_info const info,
      Projection proj)
  {
    auto *RADIX_SORT_RESTRICT hist1d = hist2d[info.threads - 1];

#  pragma omp parallel for schedule(dynamic, 1) \
      num_threads((int) info.threads) if (info.threads > 1 && !omp_in_parallel())
    for (int i = 0; i < static_cast<int>(num_buckets); ++i) {
      std::size_t const bucket    = static_cast<std::size_t>(i);
      std::size_t const chunk_beg = bucket == 0 ? 0 : hist1d[bucket - 1];
      std::size_t const chunk_end = hist1d[bucket];

      if (chunk_end - chunk_beg > 1) {
        inplace_msd_recursion(data + chunk_beg, chunk_end - chunk_beg, pass - 1, info, proj);
      }
    }
  }

  /// Same recursive structure as the stable MSD path, but the scatter is
  /// replaced by an in-place American-flag partition.
  static void inplace_msd_recursion(
      value_t *data,
      std::size_t const n,
      std::size_t const pass,
      thread_chunk_info const info,
      Projection proj)
  {
    std::size_t const threads = omp_in_parallel() ? std::size_t { 1 } : info.threads;
    std::size_t const hist_size = (threads + 1) * num_buckets;
    std::size_t const hist_bytes = hist_size * sizeof(hist_t);

    histogram_heap_holder<hist_t, true> hist_storage {
      HYBRID_ALIGNED_ALLOC_THRESHOLD(
          hist_bytes,
          std::hardware_constructive_interference_size,
          histogram_stack_threshold_bytes)
    };
    auto hist2d = reinterpret_cast<hist2d_t>(hist_storage.data());

    if (n <= msd_fallback_to_lsd_threshold || pass < 1) {
      std::sort(data, data + n, [proj](auto const &a, auto const &b) {
        if constexpr (sort_order == radix_sort_order::ascending) {
          return proj.template operator()<false>(a) < proj.template operator()<false>(b);
        } else {
          return proj.template operator()<false>(b) < proj.template operator()<false>(a);
        }
      });
      return;
    }

    std::memset(hist_storage.data(), 0, hist_bytes);
    thread_chunk_info const sub_info(threads, n % threads, n / threads);
    build_histogram(data, sub_info, hist2d, pass, proj);

    if (prefix_sum(hist2d, threads) <= 1) {
      inplace_msd_recursion(data, n, pass - 1, info, proj);
      return;
    }

    // After prefix_sum, the last thread's row contains the global bucket
    // end offsets; the extra row is used as inplace_partition scratch.
    inplace_partition<false>(data, pass, hist2d, threads, proj);
    inplace_recurse_buckets(data, pass, hist2d, sub_info, proj);
  }

  /// In-place MSD entry point for the parallel dispatcher. The top-level
  /// partition is serial; bucket subtrees are distributed across threads.
  static void sort(value_t *data, std::size_t const n, Projection proj)
  requires (RadixTraits::sort_stability == radix_sort_stability::unstable)
  {
    std::size_t const threads    = ::omp_in_parallel() ? std::size_t { 1 } : static_cast<std::size_t>(::omp_get_max_threads());
    std::size_t const hist_size  = (threads + 1) * num_buckets; // see struct `seq_radix_histogram2d` document
    std::size_t const hist_bytes = hist_size * sizeof(hist_t);
    thread_chunk_info const chunk_info(threads, n % threads, n / threads);

    histogram_heap_holder<hist_t, true> hist_storage {
      HYBRID_ALIGNED_ALLOC_THRESHOLD(
          hist_bytes,
          std::hardware_constructive_interference_size,
          histogram_stack_threshold_bytes)
    };
    std::memset(hist_storage.data(), 0, hist_bytes);
    auto hist2d = reinterpret_cast<hist2d_t>(hist_storage.data());

    auto [msb, sorted] = first_pass_scan(data, chunk_info, hist2d, proj);
    if (sorted) return;

    auto const passes = (msb + bits_per_pass) / bits_per_pass;
    if (passes == num_passes && base::prefix_sum(hist2d, threads) > 1) {
      inplace_partition(data, first_pass, hist2d, threads, proj);
      if constexpr (num_passes > 1) {
        inplace_recurse_buckets(data, first_pass, hist2d, chunk_info, proj);
      }
    } else {
      inplace_msd_recursion(data, n, passes - 1, chunk_info, proj);
    }
  }
};
#endif

// Selects and invokes the correct radix_sort_impl_dispatcher.
template <
    typename RadixTraits,
    radix_sort_detail::radix_sort_iterator RandIter,
    unsigned_integral_projection<std::iter_value_t<RandIter>> Projection,
    typename... Args>
requires (sizeof...(Args) <= 1) &&
         (sizeof...(Args) == 0 ||                        // unstable no allocator
          radix_sort_detail::radix_sort_allocator_for<   // stable with allocator
              std::remove_cvref_t<std::tuple_element_t<0, std::tuple<Args...>>>,
              std::iter_value_t<RandIter>>)
constexpr void radix_sort_impl(RandIter first, RandIter last, Projection proj, Args &&...args)
{
#ifndef _OPENMP
  static_assert(
      RadixTraits::execution_policy != radix_execution_policy::par ||
          std::same_as<std::iter_value_t<RandIter>, bool>,
      "parallel policy requires _OPENMP defined");
#endif

  assert(first <= last && "Invalid iterator range: first must be <= last");

  constexpr bool is_ascending = RadixTraits::sort_order == radix_sort_order::ascending;
  std::size_t const size = static_cast<std::size_t>(last - first);

  // 1. Special case: boolean elements use a dedicated O(n) partition routine.
  if constexpr (std::same_as<std::iter_value_t<RandIter>, bool>) {
    if constexpr (RadixTraits::execution_policy == radix_execution_policy::par) {
      // OpenMP builds partition in parallel; non-OpenMP builds fall back to
      // std::partition inside the parallel-policy overload.
      sort_bool<RandIter, !is_ascending>(std::execution::par, first, last);
    } else if (size <= 16 * 1024) {
      std::partition(first, last, [](bool x) { return x == !is_ascending; });
    } else {
      sort_bool<RandIter, !is_ascending>(std::execution::seq, first, last);
    }
  } else {
    static_assert(
        !(RadixTraits::bits_per_pass == 16U &&
          sizeof(typename RadixTraits::uint_t) == 1U),
        "Do not set radix_sort_options.bits_per_pass = radix_bits_per_pass::bits16 (two-byte) for one-byte data!");

    static_assert(
        !(RadixTraits::sort_stability == radix_sort_stability::unstable &&
          RadixTraits::sort_strategy == radix_sort_strategy::lsd),
        "Unstable sort is only implemented for MSD radix sort.");

    // 2. Small-array fallback: insertion sort avoids radix-sort overhead.
    if (size <= kRadixSortThreshold) [[unlikely]] {
      // Use projection as key extractor; compare according to sort_order.
      insertion_sort(first, last, [proj = std::move(proj)](auto const &a, auto const &b) {
        if constexpr (is_ascending) {
          return proj(a) < proj(b);
        } else {
          return proj(b) < proj(a);
        }
      });
      return;
    }

    // 3. Regular path: Dispatch to the selected strategy
    //    (LSD/seq or LSD/par or MSD/seq or MSD/par).
    radix_sort_impl_dispatcher<RadixTraits, RandIter, Projection>::sort(std::to_address(first), size, std::move(proj), std::forward<Args>(args)...);
  }
}
} // namespace radix_sort_detail

///< Public API

/**
 * @brief Radix sort a range `[first, last)` with full control over
 *                options, allocator, and key projection.
 *
 * @details
 * This is the most general overload. It accepts a `radix_sort_options` template
 * argument, an allocator for temporary storage, and an arbitrary `KeyMap`
 * that projects each element to an arithmetic key (integral or floating‑point).
 *
 * The function automatically handles reverse iterators by swapping the
 * sort order and passing the underlying base iterators to the internal
 * implementation.
 *
 * @tparam RadixOptions  Compile‑time sorting options (see `radix_sort_options`).
 * @tparam RandIter      Contiguous random-access iterator type. Reverse
 *                      iterators of contiguous iterators and bool proxy ranges
 *                      (e.g. `std::vector<bool>` / `std::deque<bool>`) are also
 *                      supported.
 * @tparam KeyMap        A callable `value_t -> arithmetic` (default: identity).
 * @tparam Allocator     Allocator type (must satisfy `radix_sort_allocator`;
 *                      its `pointer` may be a fancy pointer). Fancy pointers
 *                      must be default-constructible, comparable to `{}`, and
 *                      support `std::to_address`.
 * @param first          Inclusive start of the range.
 * @param last           Exclusive end of the range.
 * @param key_map         Key extraction functor.
 * @param allocator      Allocator instance for the temporary element buffer.
 *                      Histogram scratch storage uses the hybrid allocator.
 *
 * @example
 * @code
 *   struct Item { double score; int id; };
 *   std::vector<Item> items = ...;
 *   constexpr radix_sort_options opts{
 *       .sort_strategy = radix_sort_strategy::msd,
 *       .sort_order = radix_sort_order::descending};
 *   stdex::stable_radix_sort<opts>(items.begin(), items.end());
 * @endcode
 */
template <
    radix_sort_options RadixOptions,
    radix_sort_detail::radix_sort_iterator RandIter,
    radix_sort_detail::arithmetic_key_map<std::iter_value_t<RandIter>> KeyMap = radix_key_identity_fn,
    radix_sort_detail::radix_sort_allocator_for<std::iter_value_t<RandIter>> Allocator = std::allocator<std::iter_value_t<RandIter>>>
constexpr void stable_radix_sort(RandIter first, RandIter last, KeyMap key_map = {}, Allocator const &allocator = {})
{
  using value_t = std::iter_value_t<RandIter>;

  // Construct the projection functor that maps value -> unsigned key.
  auto projection = radix_sort_detail::radix_uint_projection.template
                    operator()<RadixOptions.nans_pos_handling>(std::in_place_type<value_t>, std::move(key_map));

  // Reverse iterators invert semantic order, so adjust the options before
  // passing the underlying base iterators to the implementation.
  constexpr auto adjusted_options = [] {
    radix_sort_options opts = RadixOptions;
    opts.sort_stability     = radix_sort_stability::stable;
    opts.sort_order         = radix_sort_detail::radix_real_sort_order<RandIter, RadixOptions.sort_order>::value;
    return opts;
  }();

  using radix_traits = radix_sort_detail::radix_sort_traits<adjusted_options, value_t, KeyMap>;

  // If the iterator is a reverse_iterator, unwrap to base and swap first/last.
  if constexpr (radix_sort_detail::is_reverse_iterator_v<RandIter>) {
    radix_sort_detail::radix_sort_impl<radix_traits>(last.base(), first.base(), std::move(projection), allocator);
  } else {
    radix_sort_detail::radix_sort_impl<radix_traits>(first, last, std::move(projection), allocator);
  }
}

/**
 * @brief Radix sort using a caller-provided temporary buffer.
 *
 * @details
 * The caller owns `sort_buffer`; the sort does not allocate its element
 * scratch storage. The buffer is reused as the radix sort's alternate array,
 * so it must contain exactly one element per input element. Histogram storage
 * remains managed internally.
 *
 * @note When `value_t` is not trivially default constructible, `sort_buffer`
 *       must refer to raw uninitialized storage; the sort constructs and
 *       destroys the temporary elements through the allocator adapter.
 *
 * @tparam RadixOptions  Compile-time sorting options.
 * @tparam RandIter      Contiguous random-access iterator type.
 * @tparam KeyMap        A callable `value_t -> arithmetic` (default: identity).
 * @param first          Inclusive start of the range.
 * @param last           Exclusive end of the range.
 * @param sort_buffer    Caller-provided temporary buffer; its size must equal
 *                       `std::distance(first, last)`.
 * @param key_map        Key extraction functor.
 */
template <
    radix_sort_options RadixOptions,
    radix_sort_detail::radix_sort_iterator RandIter,
    radix_sort_detail::arithmetic_key_map<std::iter_value_t<RandIter>> KeyMap = radix_key_identity_fn>
constexpr void stable_radix_sort(RandIter first, RandIter last, KeyMap key_map, std::span<std::iter_value_t<RandIter>> sort_buffer)
{
  using value_t = std::iter_value_t<RandIter>;
  assert(sort_buffer.size() == static_cast<std::size_t>(std::distance(first, last)));
  radix_sort_detail::fixed_buffer_allocator<value_t> allocator {
    sort_buffer.data(), sort_buffer.size()
  };
  stable_radix_sort<RadixOptions>(first, last, std::move(key_map), allocator);
}

/**
 * @brief Radix sort with default options and defaulted allocator.
 *
 * @details
 * The simplest entry point: sorts `[first, last)` in ascending order
 * using LSD radix sort with 8‑bit chunks and all other options at their
 * defaults. This overload is ideal for quick, generic use.
 *
 * @tparam RandIter  Contiguous random-access iterator type (see the general
 *                   overload for the supported special cases).
 * @tparam KeyMap    A callable `value_t -> arithmetic` (default: identity).
 * @param first      Inclusive start of the range.
 * @param last       Exclusive end of the range.
 * @param key_map    Key extraction functor.
 */
template <
    radix_sort_detail::radix_sort_iterator RandIter,
    radix_sort_detail::arithmetic_key_map<std::iter_value_t<RandIter>> KeyMap        = radix_key_identity_fn,
    radix_sort_detail::radix_sort_allocator_for<std::iter_value_t<RandIter>> Allocator = std::allocator<std::iter_value_t<RandIter>>>
constexpr void stable_radix_sort(RandIter first, RandIter last, KeyMap key_map = {}, Allocator const &allocator = {})
{
  constexpr radix_sort_options options {};
  stable_radix_sort<options>(first, last, std::move(key_map), allocator);
}

/**
 * @brief In-place unstable radix sort of `[first, last)` with full option control.
 *
 * @details
 * Forces `msd` + `unstable`, using the in-place MSD dispatcher: no element
 * buffer is allocated, partitioning uses cycle permutation on the input range,
 * and only the per-pass histogram (bounded by `histogram_stack_threshold_bytes`)
 * is allocated. Small or digit-exhausted buckets fall back to `std::sort`.
 *
 * Equal keys are **not** guaranteed to keep their relative order.
 * Reverse iterators are handled transparently (base iterators + inverted order).
 *
 * @tparam RadixOptions  Compile-time options. `sort_strategy` / `sort_stability`
 *                       are overridden to `msd` / `unstable`; order, NaN
 *                       handling, `bits_per_pass`, fallback threshold,
 *                       histogram thresholds and `execution_policy` are honored.
 * @tparam RandIter      Contiguous random-access iterator (reverse and bool
 *                       proxy ranges supported).
 * @tparam KeyMap        Callable `value_t -> arithmetic` (default: identity).
 * @param first          Inclusive start.
 * @param last           Exclusive end.
 * @param key_map        Key extraction functor.
 *
 * @warning Mutates `[first, last)` in place; existing iterators/pointers into
 *          the range remain valid locations but now refer to different elements.
 */
template <
    radix_sort_options RadixOptions,
    radix_sort_detail::radix_sort_iterator RandIter,
    radix_sort_detail::arithmetic_key_map<std::iter_value_t<RandIter>> KeyMap = radix_key_identity_fn>
constexpr void unstable_radix_sort(RandIter first, RandIter last, KeyMap key_map = {})
{
  using value_t = std::iter_value_t<RandIter>;

  auto projection = radix_sort_detail::radix_uint_projection.template
                    operator()<RadixOptions.nans_pos_handling>(std::in_place_type<value_t>, std::move(key_map));

  constexpr auto adjusted_options = [] {
    radix_sort_options opts = RadixOptions;
    opts.sort_strategy      = radix_sort_strategy::msd;
    opts.sort_stability     = radix_sort_stability::unstable;
    opts.sort_order         = radix_sort_detail::radix_real_sort_order<RandIter, RadixOptions.sort_order>::value;
    return opts;
  }();

  using radix_traits = radix_sort_detail::radix_sort_traits<adjusted_options, value_t, KeyMap>;

  if constexpr (radix_sort_detail::is_reverse_iterator_v<RandIter>) {
    radix_sort_detail::radix_sort_impl<radix_traits>(last.base(), first.base(), std::move(projection));
  } else {
    radix_sort_detail::radix_sort_impl<radix_traits>(first, last, std::move(projection));
  }
}

/**
 * @brief In-place unstable radix sort of `[first, last)` with default options.
 *
 * @details
 * Equivalent to `unstable_radix_sort<radix_sort_options{}>(...)`: in-place
 * MSD, ascending, 8-bit passes, sequential. Equal keys are **not** guaranteed
 * to keep their relative order — use `stable_radix_sort` if stability matters.
 *
 * @tparam RandIter      Contiguous random-access iterator.
 * @tparam KeyMap        Callable `value_t -> arithmetic` (default: identity).
 * @param first          Inclusive start.
 * @param last           Exclusive end.
 * @param key_map        Key extraction functor.
 */
template <
    radix_sort_detail::radix_sort_iterator RandIter,
    radix_sort_detail::arithmetic_key_map<std::iter_value_t<RandIter>> KeyMap = radix_key_identity_fn>
constexpr void unstable_radix_sort(RandIter first, RandIter last, KeyMap key_map = {})
{
  constexpr radix_sort_options options {};
  unstable_radix_sort<options>(first, last, std::move(key_map));
}
} // namespace stdex

#pragma pop_macro("RADIX_SORT_ALWAYS_INLINE")
#pragma pop_macro("RADIX_SORT_RESTRICT")
