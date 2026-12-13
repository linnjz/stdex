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

#include <cassert> // assert
#include <cstddef> // std::size_t, std::max_align_t
#include <cstdint> // std::uint32_t, uintptr_t
#include <cstdlib> // std::malloc, std::free
#include <cstring> // std::memcpy
#include <limits>  // std::numeric_limits

#if defined(_MSC_VER)
#  include <malloc.h> // _alloca
#endif

/** @brief Stack threshold in bytes used by `HYBRID_ALLOC`. */
#ifndef HYBRID_ALLOC_DEFAULT_THRESHOLD
#  define HYBRID_ALLOC_DEFAULT_THRESHOLD 1024
#endif

/** @brief Upper bound in bytes on the alignment the stack path accepts. */
#ifndef HYBRID_ALLOC_MAX_STACK_ALIGNMENT
#  define HYBRID_ALLOC_MAX_STACK_ALIGNMENT 4096
#endif

/** @brief Enables the freed-marker check in `hybrid_free` when non-zero. */
#ifndef HYBRID_ALLOC_DOUBLE_FREE_CHECK
#  define HYBRID_ALLOC_DOUBLE_FREE_CHECK 1
#endif

namespace stdex
{
namespace hybrid_alloc_detail
{
/// @brief Alignment guaranteed by `std::malloc`; the minimum a request gets.
inline constexpr std::size_t kHybridMaxAlign = alignof(std::max_align_t);

/// @brief Bookkeeping block stored immediately before the payload.
///
/// The block sits `sizeof(hybrid_alloc_header)` bytes before the returned
/// pointer, so `get_hybrid_alloc_header` recovers it without extra state.
struct alignas(kHybridMaxAlign) hybrid_alloc_header
{
  std::uint32_t marker;   ///< Origin and state of this allocation.
  void *raw_ptr;          ///< Heap base passed to `std::free`; null for stack.
  std::size_t alloc_size; ///< Total size including header and padding.
  std::size_t alignment;  ///< Alignment applied to the payload.
};

/// @brief Byte size of `hybrid_alloc_header`; a multiple of `kHybridMaxAlign`.
inline constexpr std::size_t kHybridAllocHeaderSize = sizeof(hybrid_alloc_header);

static_assert(kHybridAllocHeaderSize % kHybridMaxAlign == 0, "hybrid_alloc_header size must be multiple of max_align_t");

// -----------------------------------------------------------------------------
// Allocation markers
// -----------------------------------------------------------------------------

/// @brief Stack storage from a `HYBRID_ALLOC` request.
inline constexpr std::uint32_t kAllocStackMarker        = 0xCC'CC;

/// @brief Heap storage from a `HYBRID_ALLOC` request.
inline constexpr std::uint32_t kAllocHeapMarker         = 0xDD'DD;

/// @brief Stack storage from a `HYBRID_ALIGNED_ALLOC` request.
inline constexpr std::uint32_t kAlignedAllocStackMarker = 0xEE'EE;

/// @brief Heap storage from a `HYBRID_ALIGNED_ALLOC` request.
inline constexpr std::uint32_t kAlignedAllocHeapMarker  = 0xFF'FF;

/// @brief Tombstone written into a released heap block.
inline constexpr std::uint32_t kAllocFreedHeapMarker    = 0xDE'AD;

/// @brief Tombstone written into a released stack block.
inline constexpr std::uint32_t kAllocFreedStackMarker   = 0xBE'EF;

/// @brief Returns true when `marker` denotes live stack storage.
inline constexpr bool is_stack_marker(std::uint32_t marker) noexcept
{
  return marker == kAllocStackMarker || marker == kAlignedAllocStackMarker;
}

/// @brief Returns true when `marker` denotes live heap storage.
inline constexpr bool is_heap_marker(std::uint32_t marker) noexcept
{
  return marker == kAllocHeapMarker || marker == kAlignedAllocHeapMarker;
}

/// @brief Returns true when `marker` denotes storage that was already released.
inline constexpr bool is_freed_marker(std::uint32_t marker) noexcept
{
  return marker == kAllocFreedHeapMarker || marker == kAllocFreedStackMarker;
}

// -----------------------------------------------------------------------------
// Size computation
// -----------------------------------------------------------------------------

/// @brief Raises an alignment below `kHybridMaxAlign` up to it.
///
/// A single lower bound keeps the placement arithmetic in `init_hybrid_alloc`
/// uniform and guarantees the payload meets the fundamental alignment.
inline constexpr std::size_t normalize_alignment(std::size_t alignment) noexcept
{
  return alignment < kHybridMaxAlign ? kHybridMaxAlign : alignment;
}

/// @brief Returns true when `alignment` is a non-zero power of two.
inline constexpr bool is_valid_alignment(std::size_t alignment) noexcept
{
  return alignment && !(alignment & (alignment - 1));
}

/// @brief Computes the total bytes needed for one hybrid allocation.
///
/// The result covers the payload, the header, and `alignment - 1` bytes of
/// padding for aligning the payload. The alignment is normalized first, so the
/// padding is reserved even for requests below `kHybridMaxAlign`.
///
/// @param size Payload size in bytes.
/// @param alignment Requested alignment; must be a power of two.
/// @param total Receives the total size on success.
/// @return true on success, false when `alignment` is invalid or the total
///         would overflow `std::size_t`.
inline constexpr bool total_size(std::size_t size, std::size_t alignment, std::size_t *total) noexcept
{
  if (!is_valid_alignment(alignment)) return false;

  alignment = normalize_alignment(alignment);

  std::size_t const padding = alignment - 1;
  if (size > std::numeric_limits<std::size_t>::max() - kHybridAllocHeaderSize - padding) {
    return false;
  }

  *total = size + kHybridAllocHeaderSize + padding;
  return true;
}

/// @brief Returns the total size, or 0 when `total_size` rejects the request.
///
/// The MSVC expansions need a value expression for the `_alloca` operand,
/// where a success flag cannot be tested.
inline constexpr std::size_t total_size_or_zero(std::size_t size, std::size_t alignment) noexcept
{
  std::size_t total = 0;
  total_size(size, alignment, &total);
  return total;
}

/// @brief Returns true when `size` fits `threshold` and the sizing succeeds.
///
/// The threshold is compared against the payload size, not the padded total.
inline bool is_use_stack(std::size_t size, std::size_t threshold, std::size_t alignment) noexcept
{
  std::size_t total;
  return size <= threshold && total_size(size, alignment, &total);
}

/// @brief Asserts that the stack path stays within the alignment limit.
///
/// `alloca` cannot honor an unbounded alignment, so exceeding
/// `HYBRID_ALLOC_MAX_STACK_ALIGNMENT` is reported by a debug assertion rather
/// than by a runtime failure.
inline void check_stack_alignment(std::size_t alignment) noexcept
{
  (void) alignment; // assert() compiles out under NDEBUG
  assert(normalize_alignment(alignment) <= HYBRID_ALLOC_MAX_STACK_ALIGNMENT && "hybrid allocation stack alignment is too large");
}

// -----------------------------------------------------------------------------
// Header management
// -----------------------------------------------------------------------------

/// @brief Writes the header behind `raw` and returns the aligned payload.
///
/// `raw` must have room for the header plus `alignment - 1` bytes of padding,
/// which is what `total_size` reserves. `free_ptr` is null for stack storage
/// and the heap base pointer otherwise.
///
/// @param raw Start of the reserved block; null yields null.
/// @param alignment Requested alignment, normalized before use.
/// @param marker Origin and state recorded in the header.
/// @param free_ptr Pointer handed to `std::free`, or null for stack storage.
/// @param alloc_size Total size recorded in the header.
/// @return Payload pointer, or null when `raw` is null.
inline void *init_hybrid_alloc(
    void *raw,
    std::size_t alignment,
    std::uint32_t marker,
    void *free_ptr,
    std::size_t alloc_size) noexcept
{
  if (raw == nullptr) return nullptr;

  std::size_t const normalized_alignment = normalize_alignment(alignment);
  assert(is_valid_alignment(alignment));

  auto *base = static_cast<unsigned char *>(raw) + kHybridAllocHeaderSize;
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  auto *user = reinterpret_cast<unsigned char *>(
      (reinterpret_cast<uintptr_t>(base) + normalized_alignment - 1) &
      ~(normalized_alignment - 1));
  auto *header       = reinterpret_cast<hybrid_alloc_header *>(user - kHybridAllocHeaderSize);
  header->marker     = marker;
  header->raw_ptr    = free_ptr;
  header->alloc_size = alloc_size;
  header->alignment  = normalized_alignment;
  return user;
}

/// @brief Initializes a stack block, recording no heap base pointer.
inline void *init_stack_alloc(void *raw, std::size_t alignment, std::uint32_t marker, std::size_t alloc_size) noexcept
{
  return init_hybrid_alloc(raw, alignment, marker, nullptr, alloc_size);
}

/// @brief Allocates `total` bytes and initializes the header.
///
/// `total` already covers header and padding, as produced by `total_size`.
///
/// @param total Block size in bytes.
/// @param alignment Requested alignment, normalized before use.
/// @param marker Origin and state recorded in the header.
/// @return Payload pointer, or null when `std::malloc` fails.
inline void *init_heap_alloc_with_total(std::size_t total, std::size_t alignment, std::uint32_t marker) noexcept
{
  void *raw = std::malloc(total);
  return init_hybrid_alloc(raw, alignment, marker, raw, total);
}

/// @brief Computes the padded total, then allocates the block on the heap.
///
/// @param size Payload size in bytes.
/// @param alignment Requested alignment; must be a power of two.
/// @param marker Origin and state recorded in the header.
/// @return Payload pointer, or null on invalid alignment, overflow, or
///         allocation failure.
inline void *init_heap_alloc(std::size_t size, std::size_t alignment, std::uint32_t marker) noexcept
{
  std::size_t total;
  if (!total_size(size, alignment, &total)) return nullptr;

  return init_heap_alloc_with_total(total, alignment, marker);
}

/// @brief Returns the header stored in front of a payload pointer.
inline hybrid_alloc_header *get_hybrid_alloc_header(void *ptr) noexcept
{
  return reinterpret_cast<hybrid_alloc_header *>(
      static_cast<unsigned char *>(ptr) - kHybridAllocHeaderSize);
}

/// @brief Const overload returning the header in front of a read-only payload.
inline hybrid_alloc_header const *get_hybrid_alloc_header(void const *ptr) noexcept
{
  return reinterpret_cast<hybrid_alloc_header const *>(
      static_cast<unsigned char const *>(ptr) - kHybridAllocHeaderSize);
}

} // namespace hybrid_alloc_detail

/**
 * @brief Releases storage returned by a `HYBRID_ALLOC*` macro.
 *
 * @details
 * Nothing is freed for a stack block; the header marker is rewritten so a
 * second pass trips the double-free assertion. A heap block is released with
 * `std::free` through the base pointer kept in the header.
 *
 * @param ptr Pointer returned by a `HYBRID_ALLOC*` macro, or null.
 * @pre The behavior is undefined if `ptr` is neither null nor live storage
 *      returned by a `HYBRID_ALLOC*` macro.
 *
 * @note The marker write happens when `HYBRID_ALLOC_DOUBLE_FREE_CHECK` is
 *       non-zero; the assertion that reads it is compiled out under `NDEBUG`.
 */
inline void hybrid_free(void *ptr) noexcept
{
  if (ptr == nullptr) return;

  auto *header      = hybrid_alloc_detail::get_hybrid_alloc_header(ptr);
  auto const marker = header->marker;
#if HYBRID_ALLOC_DOUBLE_FREE_CHECK
  assert(!hybrid_alloc_detail::is_freed_marker(marker) && "hybrid allocation was already freed");
#endif

  if (hybrid_alloc_detail::is_heap_marker(marker)) {
#if HYBRID_ALLOC_DOUBLE_FREE_CHECK
    header->marker = hybrid_alloc_detail::kAllocFreedHeapMarker;
#endif
    std::free(header->raw_ptr);
    return;
  }

  assert(hybrid_alloc_detail::is_stack_marker(marker) && "invalid hybrid allocation marker");
#if HYBRID_ALLOC_DOUBLE_FREE_CHECK
  header->marker = hybrid_alloc_detail::kAllocFreedStackMarker;
#endif
}

/**
 * @brief Returns the recorded total size, including header and padding.
 *
 * @param ptr Pointer returned by a `HYBRID_ALLOC*` macro, or null.
 * @return Recorded block size in bytes, or 0 when `ptr` is null.
 * @pre The behavior is undefined if `ptr` is neither null nor live storage
 *      returned by a `HYBRID_ALLOC*` macro.
 */
inline std::size_t hybrid_get_total_size(void const *ptr) noexcept
{
  if (ptr == nullptr) return 0;
  return hybrid_alloc_detail::get_hybrid_alloc_header(ptr)->alloc_size;
}

/**
 * @brief Returns a heap-backed copy of a hybrid allocation.
 *
 * @details
 * A heap block is returned unchanged, so ownership stays with the caller. A
 * stack block is copied into a fresh heap block with the same alignment and
 * the matching heap marker; the stack block itself stays in place and remains
 * a no-op for `hybrid_free`.
 *
 * @param ptr Pointer returned by a `HYBRID_ALLOC*` macro, or null.
 * @param size Payload bytes to copy; the alignment is taken from the header.
 * @return A heap-backed pointer on success, `ptr` unchanged when it already
 *         refers to a heap block, or null when the copy cannot be allocated.
 * @pre `size` does not exceed the payload size of `ptr`; the behavior is
 *      undefined otherwise.
 * 
 * @warning
 * The copy must be released with `hybrid_free`; passing it to
 * `std::free` bypasses the header check.
 */
inline void *hybrid_mark_persistent(void *ptr, std::size_t size) noexcept
{
  if (ptr == nullptr) return nullptr;

  auto *header      = hybrid_alloc_detail::get_hybrid_alloc_header(ptr);
  auto const marker = header->marker;
#if HYBRID_ALLOC_DOUBLE_FREE_CHECK
  assert(!hybrid_alloc_detail::is_freed_marker(marker) && "hybrid allocation was already freed");
#endif

  if (hybrid_alloc_detail::is_heap_marker(marker)) {
    return ptr;
  }

  assert(hybrid_alloc_detail::is_stack_marker(marker) && "invalid hybrid allocation marker");

  auto const heap_marker = marker == hybrid_alloc_detail::kAlignedAllocStackMarker
                             ? hybrid_alloc_detail::kAlignedAllocHeapMarker
                             : hybrid_alloc_detail::kAllocHeapMarker;

  void *persistent = hybrid_alloc_detail::init_heap_alloc(size, header->alignment, heap_marker);
  if (persistent == nullptr) return nullptr;

  std::memcpy(persistent, ptr, size);
  return persistent;
}

} // namespace stdex

/**
 * @brief Allocates `size` bytes on the stack when it fits `threshold`.
 *
 * @details
 * The result is released with `hybrid_free`, which frees heap blocks and
 * ignores stack blocks. The GNU and Clang expansions evaluate each argument
 * once; the MSVC expansion repeats `size` up to three times, so pass
 * expressions without side effects there.
 *
 * @param size Payload size in bytes.
 * @param threshold Stack limit in bytes; a larger request goes to the heap.
 * @return Pointer to the payload, or null when the request is invalid or the
 *         heap allocation fails.
 * 
 * @warning
 * The stack path allocates in the caller's frame, so the pointer dangles once
 * the enclosing function returns. Use `hybrid_mark_persistent` to keep the bytes.
 */
#if defined(__GNUC__) || defined(__clang__)
#  define HYBRID_ALLOC_THRESHOLD(size, threshold)                                             \
    __extension__({                                                                           \
      std::size_t const stdex_hybrid_size      = (size);                                      \
      std::size_t const stdex_hybrid_threshold = (threshold);                                 \
      std::size_t const stdex_hybrid_alignment = stdex::hybrid_alloc_detail::kHybridMaxAlign; \
      std::size_t stdex_hybrid_total           = 0;                                           \
      void *stdex_hybrid_result                = nullptr;                                     \
      if (stdex::hybrid_alloc_detail::total_size(                                             \
              stdex_hybrid_size,                                                              \
              stdex_hybrid_alignment,                                                         \
              &stdex_hybrid_total)) {                                                         \
        if (stdex_hybrid_size <= stdex_hybrid_threshold) {                                    \
          stdex::hybrid_alloc_detail::check_stack_alignment(stdex_hybrid_alignment);          \
          stdex_hybrid_result = stdex::hybrid_alloc_detail::init_stack_alloc(                 \
              __builtin_alloca(stdex_hybrid_total),                                           \
              stdex_hybrid_alignment,                                                         \
              stdex::hybrid_alloc_detail::kAllocStackMarker,                                  \
              stdex_hybrid_total);                                                            \
        } else {                                                                              \
          stdex_hybrid_result = stdex::hybrid_alloc_detail::init_heap_alloc_with_total(       \
              stdex_hybrid_total,                                                             \
              stdex_hybrid_alignment,                                                         \
              stdex::hybrid_alloc_detail::kAllocHeapMarker);                                  \
        }                                                                                     \
      }                                                                                       \
      stdex_hybrid_result;                                                                    \
    })
#elif defined(_MSC_VER)
#  define HYBRID_ALLOC_THRESHOLD(size, threshold)                              \
    (stdex::hybrid_alloc_detail::is_use_stack(                                 \
         (size), (threshold), stdex::hybrid_alloc_detail::kHybridMaxAlign)     \
         ? (stdex::hybrid_alloc_detail::check_stack_alignment(                 \
                stdex::hybrid_alloc_detail::kHybridMaxAlign),                  \
            stdex::hybrid_alloc_detail::init_stack_alloc(                      \
                _alloca(                                                       \
                    stdex::hybrid_alloc_detail::total_size_or_zero(            \
                        (size), stdex::hybrid_alloc_detail::kHybridMaxAlign)), \
                stdex::hybrid_alloc_detail::kHybridMaxAlign,                   \
                stdex::hybrid_alloc_detail::kAllocStackMarker,                 \
                stdex::hybrid_alloc_detail::total_size_or_zero(                \
                    (size), stdex::hybrid_alloc_detail::kHybridMaxAlign)))     \
         : stdex::hybrid_alloc_detail::init_heap_alloc(                        \
               (size), stdex::hybrid_alloc_detail::kHybridMaxAlign,            \
               stdex::hybrid_alloc_detail::kAllocHeapMarker))
#else
#  error "HYBRID_ALLOC_THRESHOLD is not available for this compiler"
#endif

/**
 * @brief Allocates `size` bytes with `HYBRID_ALLOC_DEFAULT_THRESHOLD`.
 *
 * @param size Payload size in bytes.
 * @return Pointer compatible with `hybrid_free`, or null on failure.
 * @see HYBRID_ALLOC_THRESHOLD
 */
#define HYBRID_ALLOC(size) HYBRID_ALLOC_THRESHOLD(size, HYBRID_ALLOC_DEFAULT_THRESHOLD)

/**
 * @brief Allocates with an explicit alignment and stack threshold.
 *
 * @details
 * The alignment is raised to at least `kHybridMaxAlign` before the block is
 * laid out. The stack path also requires the alignment to fit
 * `HYBRID_ALLOC_MAX_STACK_ALIGNMENT`; a larger value trips a debug assertion.
 *
 * @param size Payload size in bytes.
 * @param alignment Requested alignment; must be a power of two.
 * @param threshold Stack limit in bytes; a larger request goes to the heap.
 * @return Pointer compatible with `hybrid_free`, or null when the request is
 *         rejected or the heap allocation fails.
 * 
 * @warning
 * The stack path allocates in the caller's frame, so the pointer dangles once
 * the enclosing function returns. Use `hybrid_mark_persistent` to keep the bytes.
 */
#if defined(__GNUC__) || defined(__clang__)
#  define HYBRID_ALIGNED_ALLOC_THRESHOLD(size, alignment, threshold)                    \
    __extension__({                                                                     \
      std::size_t const stdex_hybrid_size      = (size);                                \
      std::size_t const stdex_hybrid_threshold = (threshold);                           \
      std::size_t const stdex_hybrid_alignment = (alignment);                           \
      std::size_t stdex_hybrid_total           = 0;                                     \
      void *stdex_hybrid_result                = nullptr;                               \
      if (stdex::hybrid_alloc_detail::total_size(                                       \
              stdex_hybrid_size,                                                        \
              stdex_hybrid_alignment,                                                   \
              &stdex_hybrid_total)) {                                                   \
        if (stdex_hybrid_size <= stdex_hybrid_threshold) {                              \
          stdex::hybrid_alloc_detail::check_stack_alignment(stdex_hybrid_alignment);    \
          stdex_hybrid_result = stdex::hybrid_alloc_detail::init_stack_alloc(           \
              __builtin_alloca(stdex_hybrid_total),                                     \
              stdex_hybrid_alignment,                                                   \
              stdex::hybrid_alloc_detail::kAlignedAllocStackMarker,                     \
              stdex_hybrid_total);                                                      \
        } else {                                                                        \
          stdex_hybrid_result = stdex::hybrid_alloc_detail::init_heap_alloc_with_total( \
              stdex_hybrid_total,                                                       \
              stdex_hybrid_alignment,                                                   \
              stdex::hybrid_alloc_detail::kAlignedAllocHeapMarker);                     \
        }                                                                               \
      }                                                                                 \
      stdex_hybrid_result;                                                              \
    })
#elif defined(_MSC_VER)
#  define HYBRID_ALIGNED_ALLOC_THRESHOLD(size, alignment, threshold)                \
    (stdex::hybrid_alloc_detail::is_use_stack((size), (threshold), (alignment))     \
         ? stdex::hybrid_alloc_detail::init_stack_alloc(                            \
               (stdex::hybrid_alloc_detail::check_stack_alignment((alignment)),     \
                _alloca(                                                            \
                    stdex::hybrid_alloc_detail::total_size_or_zero(                 \
                        (size), (alignment)))),                                     \
               (alignment),                                                         \
               stdex::hybrid_alloc_detail::kAlignedAllocStackMarker,                \
               stdex::hybrid_alloc_detail::total_size_or_zero((size), (alignment))) \
         : stdex::hybrid_alloc_detail::init_heap_alloc(                             \
               (size), (alignment), stdex::hybrid_alloc_detail::kAlignedAllocHeapMarker))
#else
#  error "HYBRID_ALIGNED_ALLOC_THRESHOLD is not available for this compiler"
#endif

/**
 * @brief Allocates with an explicit alignment and the default threshold.
 *
 * @param size Payload size in bytes.
 * @param alignment Requested alignment; must be a power of two.
 * @return Pointer compatible with `hybrid_free`, or null on failure.
 * @see HYBRID_ALIGNED_ALLOC_THRESHOLD
 */
#define HYBRID_ALIGNED_ALLOC(size, alignment) HYBRID_ALIGNED_ALLOC_THRESHOLD(size, alignment, HYBRID_ALLOC_DEFAULT_THRESHOLD)
