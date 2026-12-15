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

#include <algorithm>        // std::min
#include <bit>              // std::popcount
#include <cassert>          // assert
#include <concepts>         // std::convertible_to, std::unsigned_integral
#include <cstddef>          // std::ptrdiff_t, std::size_t
#include <cstdint>          // std::uint32_t, std::uint64_t
#include <cstring>          // std::memmove, std::memset
#include <initializer_list> // std::initializer_list
#include <iosfwd>           // std::basic_istream, std::basic_ostream
#include <istream>          // std::basic_istream::sentry (extraction below)
#include <iterator>         // std::input_iterator, std::reverse_iterator
#include <ostream>          // string inserter used by the insertion operator below
#include <limits>           // std::numeric_limits
#include <memory>           // std::allocator
#include <ranges>           // std::from_range_t, std::ranges::input_range, std::ranges::range_reference_t, std::ranges::range_value_t
#include <string>           // std::basic_string, std::char_traits
#include <string_view>      // std::basic_string_view
#include <type_traits>      // std::remove_cv_t, std::remove_cvref_t
#include <utility>          // std::forward
#include <version>          // __cpp_lib_containers_ranges, __cpp_lib_define_static

#if defined(__cpp_lib_define_static)
#  include <meta>            // std::define_static_array
#  include <span>            // std::span
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64) || (defined(_M_IX86) && _M_IX86_FP >= 2))
#  include <immintrin.h> // MSVC: every intrinsic is usable without /arch; dispatch is the caller's job
#  include <intrin.h>    // MSVC: __cpuid/__cpuidex/_xgetbv for runtime dispatch
#elif defined(__AVX2__)
#  include <immintrin.h> // _mm256_*: AVX2 target implies SSSE3 shuffle
#else
#  if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (_M_IX86_FP >= 2)
#    include <emmintrin.h> // _mm_*: x64 always provides SSE2
#  endif
#  if defined(__SSSE3__)
#    include <tmmintrin.h> // _mm_shuffle_epi8
#  endif
#endif
#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN)
#  include <arm_neon.h> // vld1q_u8, vceqq_u8, vcntq_u8
#endif

// https://learn.microsoft.com/en-us/cpp/build/reference/arch-x64
// https://learn.microsoft.com/en-us/cpp/preprocessor/predefined-macros
// MSVC never defines __SSE3__/__SSSE3__/__SSE4_* (not even with /arch:SSE4.2;
// only __AVX__/__AVX2__ exist, and only with /arch:AVX or /arch:AVX2), so code
// below that needs SSSE3/AVX2 selects its path at run time on MSVC x86/x64.
// Clang(-cl) and clang-based compilers also define _MSC_VER/_M_X64 on Windows
// but, unlike MSVC, reject intrinsics whose target feature is not enabled at
// compile time ("requires target feature 'avx2'"); they are excluded here and
// keep the __AVX2__/__SSSE3__ compile-time paths (their runtime-dispatch
// spelling would be __attribute__((target(...))), deliberately not used here).

#pragma push_macro("STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH")
#undef STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH

#if defined(_MSC_VER) && !defined(__clang__) \
    && (defined(_M_X64) || defined(_M_AMD64) || (defined(_M_IX86) && _M_IX86_FP >= 2))
/**
 * @brief Whether the x86/x64 MSVC build selects SSSE3/AVX2 at run time.
 */
#  define STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH 1
#endif

#include "containers_detail/synth_three_way.hpp"
#include "containers_detail/throw_helpers.hpp"
#include "inline_storage.hpp"

namespace stdex
{
// -----------------------------------------------------------------------------
// Block Mode Tag
// -----------------------------------------------------------------------------

/**
 * @brief Tag selecting the block-wise overloads.
 *
 * Untagged overloads are bit-wise by default; passing `from_blocks` makes
 * sizes, positions, and iterator elements count whole `Block` words.
 */
struct from_blocks_t
{
  explicit constexpr from_blocks_t() noexcept = default;
};

inline constexpr from_blocks_t from_blocks {};

template <std::unsigned_integral Block, std::size_t N, class Allocator>
class inlined_bitset;

// -----------------------------------------------------------------------------
// Bitset Detail
// -----------------------------------------------------------------------------

namespace bitset_detail
{
template <class Block, bool Const>
class block_iterator;

/// @brief Character types accepted by the string constructors.
///
/// `std::char_traits` has no primary definition, so the constructors are
/// constrained explicitly. Without this, overload resolution for a
/// bool-iterator range also considers the `CharT const *` constructor with
/// `CharT = bool` and instantiates `std::basic_string<bool>`.
template <class CharT>
concept character_type =
    std::same_as<CharT, char> ||
    std::same_as<CharT, wchar_t> ||
    std::same_as<CharT, char8_t> ||
    std::same_as<CharT, char16_t> ||
    std::same_as<CharT, char32_t>;

/// @brief Proxy for one mutable bit in a packed block.
///
/// Only mutable iteration materialises one; const iteration yields plain
/// `bool`, because bits are not addressable.
template <class Block>
struct bit_reference
{
  using block_type = Block;
  using size_type  = std::size_t;

  static constexpr size_type bits_per_block = static_cast<size_type>(std::numeric_limits<block_type>::digits);

private:
  template <class, bool>
  friend class block_iterator;
  template <std::unsigned_integral, std::size_t, class>
  friend class ::stdex::inlined_bitset;

  constexpr bit_reference(block_type *block, size_type bit_pos) noexcept
      : block_ { block }
      , single_bit_mask_ { static_cast<block_type>(block_type { 1 } << (bit_pos % bits_per_block)) }
  {
  }

public:
  constexpr bit_reference(bit_reference const &) noexcept = default;
  constexpr bit_reference(bit_reference &&) noexcept      = default;
  constexpr ~bit_reference() noexcept                     = default;

  constexpr bit_reference &operator= (bit_reference const &other) noexcept { return *this = static_cast<bool>(other); }
  constexpr bit_reference &operator= (bit_reference &&other) noexcept { return *this = static_cast<bool>(other); }

  constexpr bit_reference &operator= (bool value) noexcept
  {
    if (value) {
      *block_ |= single_bit_mask_;
    } else {
      *block_ &= static_cast<block_type>(~single_bit_mask_);
    }
    return *this;
  }

  constexpr bit_reference &operator&= (bool val) noexcept
  {
    if (!val) {
      *block_ &= static_cast<block_type>(~single_bit_mask_);
    }
    return *this;
  }

  constexpr bit_reference &operator|= (bool val) noexcept
  {
    if (val) {
      *block_ |= single_bit_mask_;
    }
    return *this;
  }

  constexpr bit_reference &operator^= (bool val) noexcept
  {
    if (val) {
      *block_ ^= single_bit_mask_;
    }
    return *this;
  }

  constexpr bit_reference &operator-= (bool val) noexcept
  {
    return *this &= static_cast<bool>(!val);
  }

  [[nodiscard]] constexpr operator bool() const noexcept { return (*block_ & single_bit_mask_) != block_type { 0 }; }

  [[nodiscard]] constexpr bool operator~() const noexcept { return (*block_ & single_bit_mask_) == block_type { 0 }; }

  constexpr bit_reference &set() noexcept
  {
    *block_ |= single_bit_mask_;
    return *this;
  }

  constexpr bit_reference &reset() noexcept
  {
    *block_ &= static_cast<block_type>(~single_bit_mask_);
    return *this;
  }

  constexpr bit_reference &flip() noexcept
  {
    *block_ ^= single_bit_mask_;
    return *this;
  }

  constexpr bit_reference &assign(bool value) noexcept { return *this = value; }

  constexpr void operator& () = delete;

  friend constexpr void swap(bit_reference lhs, bit_reference rhs) noexcept
  {
    bool const tmp = static_cast<bool>(lhs);
    lhs            = static_cast<bool>(rhs);
    rhs            = tmp;
  }

  friend constexpr void swap(bit_reference lhs, bool &rhs) noexcept
  {
    bool const tmp = static_cast<bool>(lhs);
    lhs            = rhs;
    rhs            = tmp;
  }

  friend constexpr void swap(bool &lhs, bit_reference rhs) noexcept
  {
    bool const tmp = lhs;
    lhs            = static_cast<bool>(rhs);
    rhs            = tmp;
  }

private:
  block_type *block_;
  block_type single_bit_mask_;
};

/// @brief Random-access iterator over bits, shared by the bitset and its view.
template <class Block, bool Const>
class block_iterator
{
public:
  using block_type        = Block;
  using block_pointer     = std::conditional_t<Const, block_type const *, block_type *>;
  using iterator_category = std::random_access_iterator_tag;
  using iterator_concept  = std::random_access_iterator_tag;
  using value_type        = bool;
  using difference_type   = std::ptrdiff_t;
  using pointer           = void;
  using reference         = std::conditional_t<Const, bool, bit_reference<block_type>>;

  static constexpr std::size_t bits_per_block = static_cast<std::size_t>(std::numeric_limits<block_type>::digits);

  constexpr block_iterator() noexcept = default;

  template <bool OtherConst>
  requires (Const && !OtherConst)
  constexpr block_iterator(block_iterator<block_type, OtherConst> const &other) noexcept
      : blocks_ { other.blocks_ }
      , pos_ { other.pos_ }
  {
  }

  [[nodiscard]] constexpr reference operator* () const noexcept
  {
    if constexpr (Const) {
      std::size_t const block_index = static_cast<std::size_t>(pos_) / bits_per_block;
      std::size_t const bit_index   = static_cast<std::size_t>(pos_) % bits_per_block;
      return static_cast<bool>((blocks_[block_index] >> bit_index) & block_type { 1 });
    } else {
      return reference(blocks_ + pos_ / bits_per_block, pos_);
    }
  }

  [[nodiscard]] constexpr reference operator[] (difference_type n) const noexcept { return *(*this + n); }

  constexpr block_iterator &operator++ () noexcept
  {
    ++pos_;
    return *this;
  }

  constexpr block_iterator operator++ (int) noexcept
  {
    block_iterator tmp = *this;
    ++pos_;
    return tmp;
  }

  constexpr block_iterator &operator-- () noexcept
  {
    --pos_;
    return *this;
  }

  constexpr block_iterator operator-- (int) noexcept
  {
    block_iterator tmp = *this;
    --pos_;
    return tmp;
  }

  constexpr block_iterator &operator+= (difference_type n) noexcept
  {
    pos_ = static_cast<std::size_t>(static_cast<difference_type>(pos_) + n);
    return *this;
  }

  constexpr block_iterator &operator-= (difference_type n) noexcept { return *this += -n; }

  [[nodiscard]] friend constexpr block_iterator operator+ (block_iterator it, difference_type n) noexcept
  {
    it += n;
    return it;
  }

  [[nodiscard]] friend constexpr block_iterator operator+ (difference_type n, block_iterator it) noexcept { return it + n; }

  [[nodiscard]] friend constexpr block_iterator operator- (block_iterator it, difference_type n) noexcept
  {
    it -= n;
    return it;
  }

  [[nodiscard]] friend constexpr difference_type operator- (block_iterator const &lhs, block_iterator const &rhs) noexcept
  {
    return static_cast<difference_type>(lhs.pos_) - static_cast<difference_type>(rhs.pos_);
  }

  constexpr bool operator== (block_iterator const &) const noexcept  = default;
  constexpr auto operator<=> (block_iterator const &) const noexcept = default;

private:
  template <std::unsigned_integral, std::size_t, class>
  friend class ::stdex::inlined_bitset;

  template <class, bool>
  friend class block_iterator;

  constexpr block_iterator(block_pointer blocks, std::size_t pos) noexcept
      : blocks_ { blocks }
      , pos_ { pos }
  {
  }

  block_pointer blocks_ = nullptr;
  std::size_t pos_      = 0;
};

} // namespace bitset_detail

/**
 * @brief Bitset with inline block storage and a heap fallback.
 *
 * @details
 * Bits are packed into `Block` words. Up to `N` blocks live inside the object;
 * larger bitsets allocate from `Allocator`. Besides the `std::bitset`
 * interface, overloads tagged with `from_blocks` work in whole words, and
 * `block_begin()` / `const_view` expose the raw blocks.
 *
 * @tparam Block Word type; an unsigned integral with a power-of-two width.
 * @tparam N Number of `Block` words stored inline; zero disables inline
 *         storage.
 * @tparam Allocator Allocator for heap-allocated blocks.
 */
template <std::unsigned_integral Block = std::uint64_t, std::size_t N = 0, class Allocator = std::allocator<Block>>
class inlined_bitset : private inline_storage<Block, N, Allocator>
{
  using base = inline_storage<Block, N, Allocator>;

public:
  class const_view;

  using block_type = typename base::value_type;
  using value_type = bool;
  using typename base::allocator_traits;
  using typename base::allocator_type;

  using typename base::const_pointer;
  using typename base::difference_type;
  using typename base::pointer;
  using typename base::size_type;

  using reference       = bitset_detail::bit_reference<block_type>;
  using const_reference = bool;
  using iterator        = bitset_detail::block_iterator<block_type, false>;
  using const_iterator  = bitset_detail::block_iterator<block_type, true>;

  using reverse_iterator       = std::reverse_iterator<iterator>;
  using const_reverse_iterator = std::reverse_iterator<const_iterator>;

  using block_iterator               = typename base::iterator;
  using block_const_iterator         = typename base::const_iterator;
  using block_reverse_iterator       = typename base::reverse_iterator;
  using block_const_reverse_iterator = typename base::const_reverse_iterator;

  using base::inline_capacity;

  static constexpr size_type bits_per_block = std::numeric_limits<block_type>::digits;
  static_assert(std::has_single_bit(bits_per_block), "bits_per_block must be a power of two.");
  static constexpr size_type npos = static_cast<size_type>(-1);

private:
  using base::allocate_unchecked_;
  using base::append_uncounted_range_;
  using base::assign_counted_range_;
  using base::assign_range_;
  using base::assign_uncounted_range_;
  using base::construct_elements_unchecked_;
  using base::construct_heap_n_unchecked_;
  using base::destroy_element_unchecked_;
  using base::destroy_elements_unchecked_;
  using base::emplace_one_at_back_;
  using base::get_flag_;
  using base::insert_counted_range_;
  using base::insert_range_;
  using base::insert_uncounted_range_;
  using base::max_size_;
  using base::promote_to_heap_;
  using base::set_size_;
  using base::throw_length_error_;
  using base::try_construct_stack_n_unchecked_;

  using base::copy_assignment_from_;
  using base::copy_construct_from_;
  using base::move_assignment_from_;
  using base::move_construct_from_;

  // ---------------------------------------------------------------------------
  // Iterator Construction
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr block_iterator make_block_iterator_(size_type const block_pos) noexcept
  {
    block_type *const blocks = data();
    return block_iterator(blocks == nullptr ? nullptr : blocks + block_pos);
  }

  static constexpr const_iterator make_const_iterator_(block_type const *blocks, size_type pos) noexcept
  {
    return const_iterator(blocks, pos);
  }

  // ---------------------------------------------------------------------------
  // Block Arithmetic
  // ---------------------------------------------------------------------------

  static constexpr size_type blocks_for_bits_(size_type bit_count) noexcept
  {
    return bit_count / bits_per_block + (bit_count % bits_per_block != 0);
  }

  static constexpr size_type checked_block_count_(size_type block_count, allocator_type const &alloc)
  {
    if (block_count > max_size_(alloc) / bits_per_block) {
      throw_overflow_error_();
    }
    return block_count;
  }

  static constexpr block_type bit_mask_(size_type bit_pos) noexcept
  {
    return static_cast<block_type>(block_type { 1 } << (bit_pos % bits_per_block));
  }

  static constexpr block_type low_bits_mask_(size_type n) noexcept
  {
    return static_cast<block_type>((block_type { 1 } << n) - block_type { 1 });
  }

  constexpr void clear_tail_bits_(size_type nbits, size_type nblocks) noexcept
  {
    if (size_type const r = nbits % bits_per_block; r != 0) {
      data()[nblocks - 1] &= low_bits_mask_(r);
    }
  }

  constexpr void clear_tail_bits_(size_type nbits) noexcept
  {
    clear_tail_bits_(nbits, blocks_for_bits_(nbits));
  }

  // ---------------------------------------------------------------------------
  // Block Operations
  // ---------------------------------------------------------------------------

  /**
   * @brief Whether block storage can be moved and filled as raw bytes.
   *
   * @details
   * A block is trivially copyable (guaranteed by the `unsigned_integral`
   * constraint) and the allocator injects no construct/destroy side effects,
   * so bulk moves and fills match the allocator-aware element path. A custom
   * allocator selects the element-wise slow path wherever this flag gates a
   * fast path.
   */
  static constexpr bool block_bitwise_ops_ =
      !has_custom_construct<allocator_type, block_type *, block_type> &&
      !has_custom_destroy<allocator_type, block_type *>;

  static constexpr void fill_blocks_unchecked_(block_type *const dst, size_type const count, block_type const value) noexcept
  {
    if (count == size_type {}) [[unlikely]] return;
    if (!std::is_constant_evaluated()) {
      if (value == block_type { 0 }) {
        std::memset(static_cast<void *>(dst), 0, static_cast<std::size_t>(count) * sizeof(block_type));
        return;
      }
      // bool's object representation is {0, 1}; memset(0xFF) could forge an
      // invalid bool, so only integral blocks take the all-ones memset.
      if constexpr (!std::is_same_v<block_type, bool>) {
        if (value == static_cast<block_type>(~block_type { 0 })) {
          std::memset(static_cast<void *>(dst), 0xFF, static_cast<std::size_t>(count) * sizeof(block_type));
          return;
        }
      }
    }
    std::fill_n(dst, count, value);
  }

  /**
   * @brief Writes `count` bools from `first` into bits [pos, pos + count).
   *
   * @details
   * Only those bits are touched: prefix and suffix bits of the boundary blocks
   * are preserved. The source is read bit by bit but stored one block at a
   * time, so the write side stays word-granular instead of doing a per-bit
   * read-modify-write.
   */
  template <class InIt>
  constexpr void write_bits_unchecked_(size_type pos, InIt first, size_type const count)
  {
    block_type *const blocks = data();
    size_type bit            = pos;
    size_type remaining      = count;
    while (remaining != 0) {
      size_type const bi      = bit / bits_per_block;
      size_type const off     = bit % bits_per_block;
      size_type const n       = (std::min) (bits_per_block - off, remaining);
      block_type value        = block_type { 0 };
      for (size_type k = 0; k < n; ++k, ++first) {
        value |= static_cast<block_type>(static_cast<block_type>(static_cast<bool>(*first)) << (off + k));
      }
      block_type const low  = (n == bits_per_block) ? static_cast<block_type>(~block_type { 0 })
                                                    : static_cast<block_type>((block_type { 1 } << n) - block_type { 1 });
      block_type const mask = static_cast<block_type>(low << off);
      blocks[bi]            = static_cast<block_type>((blocks[bi] & static_cast<block_type>(~mask)) | value);
      bit += n;
      remaining -= n;
    }
  }

  /**
   * @brief Shifts bits [pos, old_bits) right by `shift` bits.
   *
   * @details
   * Storage must already have room for `new_blocks`; blocks past `old_blocks`
   * read as zero. Iterating downward keeps each read ahead of its write, so
   * source and destination may overlap. The low `pos % bits_per_block` bits of
   * the first block belong to the untouched prefix and are restored after the
   * shift.
   */
  static constexpr void shift_bits_right_(block_type *const blocks,
                                          size_type const pos,
                                          size_type const old_bits,
                                          size_type const new_blocks,
                                          size_type const shift) noexcept
  {
    size_type const first_block   = pos / bits_per_block;
    size_type const first_offset  = pos % bits_per_block;
    size_type const old_blocks    = blocks_for_bits_(old_bits);
    size_type const block_shift   = shift / bits_per_block;
    size_type const bit_shift     = shift % bits_per_block;
    block_type const prefix_mask  = first_offset == 0 ? block_type { 0 } : low_bits_mask_(first_offset);
    block_type const prefix       = static_cast<block_type>(blocks[first_block] & prefix_mask);

    if (bit_shift == 0) {
      if (block_shift != 0) {
        std::move_backward(blocks + first_block, blocks + old_blocks, blocks + old_blocks + block_shift);
      }
      blocks[first_block] = static_cast<block_type>((blocks[first_block] & static_cast<block_type>(~prefix_mask)) | prefix);
      return;
    }

    for (size_type dst = new_blocks; dst-- > first_block;) {
      block_type value {};
      if (dst >= block_shift) {
        size_type const src = dst - block_shift;
        if (src < old_blocks) {
          value = blocks[src];
        }
        value = static_cast<block_type>(value << bit_shift);
        if (src > 0 && src - 1 < old_blocks) {
          value = static_cast<block_type>(value | (blocks[src - 1] >> (bits_per_block - bit_shift)));
        }
      }
      blocks[dst] = value;
    }
    blocks[first_block] = static_cast<block_type>((blocks[first_block] & static_cast<block_type>(~prefix_mask)) | prefix);
  }

  /**
   * @brief Shifts bits [first, old_bits) left by `shift` bits.
   *
   * Used by `erase()`. Iterating upward keeps each read ahead of its write;
   * the untouched prefix of the first block is restored afterwards.
   */
  static constexpr void shift_bits_left_(block_type *const blocks,
                                         size_type const first,
                                         size_type const old_bits,
                                         size_type const new_blocks,
                                         size_type const shift) noexcept
  {
    size_type const first_block  = first / bits_per_block;
    size_type const first_offset = first % bits_per_block;
    size_type const old_blocks   = blocks_for_bits_(old_bits);
    size_type const block_shift  = shift / bits_per_block;
    size_type const bit_shift    = shift % bits_per_block;
    block_type const prefix_mask = first_offset == 0 ? block_type { 0 } : low_bits_mask_(first_offset);
    block_type const prefix      = static_cast<block_type>(blocks[first_block] & prefix_mask);

    if (bit_shift == 0) {
      if (block_shift != 0) {
        std::move(blocks + first_block + block_shift, blocks + old_blocks, blocks + first_block);
      }
      blocks[first_block] = static_cast<block_type>((blocks[first_block] & static_cast<block_type>(~prefix_mask)) | prefix);
      return;
    }

    for (size_type dst = first_block; dst < new_blocks; ++dst) {
      size_type const src = dst + block_shift;
      block_type value    = src < old_blocks ? blocks[src] : block_type { 0 };
      value               = static_cast<block_type>(value >> bit_shift);
      if (src + 1 < old_blocks) {
        value = static_cast<block_type>(value | (blocks[src + 1] << (bits_per_block - bit_shift)));
      }
      blocks[dst] = value;
    }
    blocks[first_block] = static_cast<block_type>((blocks[first_block] & static_cast<block_type>(~prefix_mask)) | prefix);
  }

private:

  // ---------------------------------------------------------------------------
  // SIMD Byte Kernels
  // ---------------------------------------------------------------------------

  // OR/AND/popcount summation are width-agnostic, so the hot loops run over
  // the raw byte stream (`block_count * sizeof(block_type)`); only tail
  // masking and bit deposit depend on `bits_per_block`. Every load is
  // unaligned: stack storage carries only `alignof(block_type)` alignment.
  //
  // Each kernel keeps the scalar loop for `std::is_constant_evaluated()`
  // (intrinsics are not constant expressions) and for targets without the ISA
  // extension, so any/all/count stay `constexpr` and pack keeps its throw.

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN)
  // NEON has no movemask: fold the 16 high bits with pairwise adds
  static int neon_movemask_(uint8x16_t v) noexcept
  {
    static constexpr unsigned char weights[16] = {
      1u << 0, 1u << 1, 1u << 2, 1u << 3, 1u << 4, 1u << 5, 1u << 6, 1u << 7,
      1u << 0, 1u << 1, 1u << 2, 1u << 3, 1u << 4, 1u << 5, 1u << 6, 1u << 7,
    };
    uint8x16_t const weighted = vandq_u8(vld1q_u8(weights), v);
    uint8x8x2_t const zipped  = vzip_u8(vget_low_u8(weighted), vget_high_u8(weighted));
    uint16x8_t const combined = vreinterpretq_u16_u8(vcombine_u8(zipped.val[0], zipped.val[1]));
#  if defined(__ARM_ARCH_ISA_A64)
    return static_cast<int>(vaddvq_u16(combined));
#  else
    std::uint64x2_t const summed = vpaddlq_u32(vpaddlq_u16(combined));
    return static_cast<int>(vgetq_lane_u64(summed, 0) + vgetq_lane_u64(summed, 1));
#  endif
  }
#endif

  // Bit j of a movemask addresses ascending byte j, while block bit
  // (rel + W-1-j) addresses ascending char s+j: the ones mask needs a bit
  // reversal per chunk.
  static constexpr unsigned reverse_bits16_(unsigned v) noexcept
  {
    v = ((v & 0x55'55u) << 1u) | ((v >> 1u) & 0x55'55u);
    v = ((v & 0x33'33u) << 2u) | ((v >> 2u) & 0x33'33u);
    v = ((v & 0x0F'0Fu) << 4u) | ((v >> 4u) & 0x0F'0Fu);
    // v lives in a 32-bit lane: mask the byte swap down to 16 bits.
    return ((v << 8u) & 0xFF'00u) | ((v >> 8u) & 0x00'FFu);
  }

  static constexpr std::uint32_t reverse_bits32_(std::uint32_t v) noexcept
  {
    v = ((v & 0x55'55'55'55u) << 1u) | ((v >> 1u) & 0x55'55'55'55u);
    v = ((v & 0x33'33'33'33u) << 2u) | ((v >> 2u) & 0x33'33'33'33u);
    v = ((v & 0x0F'0F'0F'0Fu) << 4u) | ((v >> 4u) & 0x0F'0F'0F'0Fu);
    v = ((v & 0x00'FF'00'FFu) << 8u) | ((v >> 8u) & 0x00'FF'00'FFu);
    return (v << 16u) | (v >> 16u);
  }

#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (_M_IX86_FP >= 2)
  // Loads 16 chars, throws on any char outside {zero, one}, and reports the
  // ones mask (bit j set iff byte j equals one).
  static void pack16_sse_(unsigned char const *s, unsigned char zero, unsigned char one, unsigned &ones)
  {
    __m128i const v   = _mm_loadu_si128(reinterpret_cast<__m128i const *>(s));
    __m128i const z   = _mm_set1_epi8(static_cast<char>(zero));
    __m128i const o   = _mm_set1_epi8(static_cast<char>(one));
    unsigned const mz = static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, z)));
    unsigned const mo = static_cast<unsigned>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, o)));
    if (((mz | mo) & 0xFF'FFu) != 0xFF'FFu) throw_invalid_argument_();
    ones = mo & 0xFF'FFu;
  }
#endif

#if defined(__AVX2__)
  static void pack32_avx2_(unsigned char const *s, unsigned char zero, unsigned char one, std::uint32_t &ones)
  {
    __m256i const v   = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(s));
    __m256i const z   = _mm256_set1_epi8(static_cast<char>(zero));
    __m256i const o   = _mm256_set1_epi8(static_cast<char>(one));
    std::uint32_t const mz = static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, z)));
    std::uint32_t const mo = static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, o)));
    if ((mz | mo) != 0xFF'FF'FF'FFu) throw_invalid_argument_();
    ones = mo;
  }
#endif

#if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN)
  static void pack16_neon_(unsigned char const *s, unsigned char zero, unsigned char one, unsigned &ones)
  {
    uint8x16_t const v  = vld1q_u8(s);
    uint8x16_t const mz = vceqq_u8(v, vdupq_n_u8(zero));
    uint8x16_t const mo = vceqq_u8(v, vdupq_n_u8(one));
    if ((static_cast<unsigned>(neon_movemask_(vorrq_u8(mz, mo))) & 0xFF'FFu) != 0xFF'FFu) throw_invalid_argument_();
    ones = static_cast<unsigned>(neon_movemask_(mo)) & 0xFF'FFu;
  }
#endif

  static constexpr bool any_blocks_scalar_(block_type const *blocks, size_type nblocks) noexcept
  {
    // Padding is always zero, so the tail block needs no masking: nonzero
    // anywhere (full or tail) implies a set bit.
    for (size_type i = 0; i < nblocks; ++i) {
      if (blocks[i] != block_type { 0 }) return true;
    }
    return false;
  }

  static constexpr bool any_blocks_(block_type const *blocks, size_type nblocks) noexcept
  {
    if (nblocks == 0) return false;
    if (!std::is_constant_evaluated()) {
      // Below ~256B the SIMD setup (gate math, broadcasts, movemasks) costs
      // more than the scalar scan it replaces (measured break-even ~150-200B on
      // MSVC/AVX2; 256B leaves margin); stay scalar.
      if (nblocks * static_cast<size_type>(sizeof(block_type)) < size_type { 256 }) {
        return any_blocks_scalar_(blocks, nblocks);
      }
      // Scalar peek at the first block: early-true inputs return without
      // paying any SIMD setup. The full scan below resumes past it.
      if (blocks[0] != block_type { 0 }) return true;
      ++blocks;
      --nblocks;
      if (nblocks == 0) return false;
#if defined(__AVX2__)
      unsigned char const *b = reinterpret_cast<unsigned char const *>(blocks);
      size_type n            = nblocks * static_cast<size_type>(sizeof(block_type));
      __m256i const zero256  = _mm256_setzero_si256();
      __m128i const zero128  = _mm_setzero_si128();
      while (n >= size_type { 32 }) {
        __m256i const v = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(b));
        if (static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero256))) != 0xFF'FF'FF'FFu) {
          return true;
        }
        b += 32;
        n -= size_type { 32 };
      }
      while (n >= size_type { 16 }) {
        __m128i const v = _mm_loadu_si128(reinterpret_cast<__m128i const *>(b));
        if (static_cast<std::uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero128))) != 0xFF'FFu) {
          return true;
        }
        b += 16;
        n -= size_type { 16 };
      }
      for (size_type i = 0; i < n; ++i) {
        if (b[i] != 0) return true;
      }
      return false;
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (_M_IX86_FP >= 2)
      unsigned char const *b = reinterpret_cast<unsigned char const *>(blocks);
      size_type n            = nblocks * static_cast<size_type>(sizeof(block_type));
      __m128i const zero     = _mm_setzero_si128();
      while (n >= size_type { 16 }) {
        __m128i const v = _mm_loadu_si128(reinterpret_cast<__m128i const *>(b));
        if (static_cast<std::uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, zero))) != 0xFF'FFu) {
          return true;
        }
        b += 16;
        n -= size_type { 16 };
      }
      for (size_type i = 0; i < n; ++i) {
        if (b[i] != 0) return true;
      }
      return false;
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN)
      unsigned char const *b = reinterpret_cast<unsigned char const *>(blocks);
      size_type n            = nblocks * static_cast<size_type>(sizeof(block_type));
      uint8x16_t const zero  = vdupq_n_u8(0);
      while (n >= size_type { 16 }) {
        if ((static_cast<unsigned>(neon_movemask_(vceqq_u8(vld1q_u8(b), zero))) & 0xFF'FFu) != 0xFF'FFu) {
          return true;
        }
        b += 16;
        n -= size_type { 16 };
      }
      for (size_type i = 0; i < n; ++i) {
        if (b[i] != 0) return true;
      }
      return false;
#else
      return any_blocks_scalar_(blocks, nblocks);
#endif
    }
    return any_blocks_scalar_(blocks, nblocks);
  }

  static constexpr bool all_blocks_(block_type const *blocks, size_type bit_size) noexcept
  {
    size_type const orig_full = bit_size / bits_per_block;
    size_type full            = orig_full;
    block_type const *p       = blocks;
    if (!std::is_constant_evaluated()) {
      // Sub-vector inputs stay scalar (all wins from 64B up, measured).
      // The gate implies orig_full >= 1, so p[0] below is a whole block and
      // the scalar peek is exact; the scan resumes past it (p[full] still
      // addresses the original tail block for the masked check at the end).
      if (orig_full * static_cast<size_type>(sizeof(block_type)) >= size_type { 64 }) {
        if (p[0] != static_cast<block_type>(~block_type { 0 })) return false;
        ++p;
        --full;
#if defined(__AVX2__)
        // Early exit per chunk keeps the sparse-false case as cheap as scalar.
        unsigned char const *b = reinterpret_cast<unsigned char const *>(p);
        size_type n            = full * static_cast<size_type>(sizeof(block_type));
        __m256i const all256   = _mm256_set1_epi8(static_cast<char>(0xFF));
        while (n >= size_type { 32 }) {
          __m256i const v = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(b));
          if (static_cast<std::uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, all256))) != 0xFF'FF'FF'FFu) {
            return false;
          }
          b += 32;
          n -= size_type { 32 };
        }
        // Drained 32B chunks may leave a 16B remainder; SSE2 is always present.
        __m128i const all128 = _mm_set1_epi8(static_cast<char>(0xFF));
        while (n >= size_type { 16 }) {
          __m128i const v = _mm_loadu_si128(reinterpret_cast<__m128i const *>(b));
          if (static_cast<std::uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, all128))) != 0xFF'FFu) return false;
          b += 16;
          n -= size_type { 16 };
        }
        size_type const consumed = (full * static_cast<size_type>(sizeof(block_type)) - n) / static_cast<size_type>(sizeof(block_type));
        p += consumed;
        full -= consumed;
#elif defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (_M_IX86_FP >= 2)
        unsigned char const *b = reinterpret_cast<unsigned char const *>(p);
        size_type n            = full * static_cast<size_type>(sizeof(block_type));
        __m128i const all      = _mm_set1_epi8(static_cast<char>(0xFF));
        while (n >= size_type { 16 }) {
          __m128i const v = _mm_loadu_si128(reinterpret_cast<__m128i const *>(b));
          if (static_cast<std::uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(v, all))) != 0xFF'FFu) return false;
          b += 16;
          n -= size_type { 16 };
        }
        size_type const consumed = (full * static_cast<size_type>(sizeof(block_type)) - n) / static_cast<size_type>(sizeof(block_type));
        p += consumed;
        full -= consumed;
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN)
        unsigned char const *b = reinterpret_cast<unsigned char const *>(p);
        size_type n            = full * static_cast<size_type>(sizeof(block_type));
        uint8x16_t const all   = vdupq_n_u8(0xFFu);
        while (n >= size_type { 16 }) {
          if ((static_cast<unsigned>(neon_movemask_(vceqq_u8(vld1q_u8(b), all))) & 0xFF'FFu) != 0xFF'FFu) return false;
          b += 16;
          n -= size_type { 16 };
        }
        size_type const consumed = (full * static_cast<size_type>(sizeof(block_type)) - n) / static_cast<size_type>(sizeof(block_type));
        p += consumed;
        full -= consumed;
#endif
      }
    }
    for (size_type i = 0; i < full; ++i) {
      if (p[i] != static_cast<block_type>(~block_type { 0 })) return false;
    }
    if (size_type const r = bit_size % bits_per_block; r != 0) {
      if ((p[full] & low_bits_mask_(r)) != low_bits_mask_(r)) return false;
    }
    return true;
  }

#if defined(STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH)
  // MSVC exposes no SSSE3/AVX2 step through __isa_available (its enum is
  // X86/SSE2/SSE42/AVX/ENFSTRG/AVX2/AVX512 only), so probe CPUID directly.
  // Cached process-wide; both helpers run before any vector instruction.
  static bool ssse3_available_() noexcept
  {
    // CPUID.1:ECX bit 9. No extended CPU/OS state involved, exact.
    static int const ecx = [] {
      int info[4] {};
      __cpuid(info, 1);
      return info[2];
    }();
    return (ecx & 0x2'00) != 0;
  }

  static bool avx2_available_() noexcept
  {
    // CPU gate (CPUID.1 ECX[27]=XSAVE, [28]=AVX; CPUID.7 EBX[5]=AVX2) plus OS
    // gate (XCR0[2:1]: XMM+YMM saved), mirroring the CRT initialization.
    static bool const available = [] {
      int info[4] {};
      __cpuid(info, 1);
      if ((info[2] & 0x18'00'00'00) != 0x18'00'00'00) return false;
      if ((_xgetbv(0) & 0x6u) != 0x6u) return false;
      __cpuidex(info, 7, 0);
      return (info[1] & 0x20) != 0;
    }();
    return available;
  }
#endif

#if defined(__AVX2__) || defined(__SSSE3__) || defined(STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH) || \
    ((defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN) && defined(__ARM_ARCH_ISA_A64))
  // Nibble-shuffle popcount over whole-block bytes; the caller keeps the masked
  // tail scalar. AVX2 implies SSSE3 on GCC/Clang (signalled via __AVX2__); on
  // MSVC neither macro ever appears (default /O2), so the widest available
  // width is picked at run time (see ssse3/avx2_available_ above).
#  if defined(__AVX2__) || defined(STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH)
  // Drains 32B chunks, advancing (b, n); the horizontal sum is the caller's.
  static void count_shuffle32_(unsigned char const *&b, size_type &n, __m256i &acc) noexcept
  {
    __m256i const lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    __m256i const low = _mm256_set1_epi8(0x0F);
    __m256i const z   = _mm256_setzero_si256();
    acc               = _mm256_setzero_si256();
    while (n >= size_type { 32 }) {
      __m256i const v = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(b));
      __m256i const c = _mm256_add_epi8(
          _mm256_shuffle_epi8(lut, _mm256_and_si256(v, low)),
          _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v, 4), low)));
      acc             = _mm256_add_epi64(acc, _mm256_sad_epu8(c, z));
      b += 32;
      n -= size_type { 32 };
    }
    // The runtime-dispatch build around here is SSE2 codegen with inline VEX;
    // close the upper lane so later legacy-SSE code pays no transition stall.
    _mm256_zeroupper();
  }

  static size_type horiz_sum256_(__m256i acc) noexcept
  {
    alignas(32) std::uint64_t lanes[4] {};
    _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), acc);
    return static_cast<size_type>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
  }
#  endif
#  if defined(__AVX2__) || defined(__SSSE3__) || defined(STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH)
  // Drains 16B chunks, advancing (b, n); the horizontal sum is the caller's.
  static void count_shuffle16_(unsigned char const *&b, size_type &n, __m128i &acc) noexcept
  {
    __m128i const lut = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    __m128i const low = _mm_set1_epi8(0x0F);
    __m128i const z   = _mm_setzero_si128();
    acc               = _mm_setzero_si128();
    while (n >= size_type { 16 }) {
      __m128i const v = _mm_loadu_si128(reinterpret_cast<__m128i const *>(b));
      __m128i const c = _mm_add_epi8(
          _mm_shuffle_epi8(lut, _mm_and_si128(v, low)),
          _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(v, 4), low)));
      acc             = _mm_add_epi64(acc, _mm_sad_epu8(c, z));
      b += 16;
      n -= size_type { 16 };
    }
  }

  static size_type horiz_sum128_(__m128i acc) noexcept
  {
    alignas(16) std::uint64_t lanes[2] {};
    _mm_store_si128(reinterpret_cast<__m128i *>(lanes), acc);
    return static_cast<size_type>(lanes[0] + lanes[1]);
  }
#  endif

  static size_type count_full_bytes_(unsigned char const *b, size_type n) noexcept
  {
    size_type total = size_type { 0 };
#  if defined(__AVX2__)
    {
      __m256i acc;
      count_shuffle32_(b, n, acc);
      total += horiz_sum256_(acc);
    }
    {
      __m128i acc;
      count_shuffle16_(b, n, acc);
      total += horiz_sum128_(acc);
    }
#  elif defined(STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH)
    if (avx2_available_()) {
      __m256i acc;
      count_shuffle32_(b, n, acc);
      total += horiz_sum256_(acc);
    }
    if (ssse3_available_()) {
      __m128i acc;
      count_shuffle16_(b, n, acc);
      total += horiz_sum128_(acc);
    }
#  elif defined(__SSSE3__)
    {
      __m128i acc;
      count_shuffle16_(b, n, acc);
      total += horiz_sum128_(acc);
    }
#  endif
#  if (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN) && defined(__ARM_ARCH_ISA_A64)
    while (n >= size_type { 16 }) {
      total += static_cast<size_type>(vaddlvq_u8(vcntq_u8(vld1q_u8(b))));
      b += 16;
      n -= size_type { 16 };
    }
#  endif
    for (size_type i = 0; i < n; ++i) {
      total += static_cast<size_type>(std::popcount(b[i]));
    }
    return total;
  }
#endif

  static constexpr size_type count_blocks_(block_type const *blocks, size_type bit_size) noexcept
  {
    size_type const full = bit_size / bits_per_block;
    size_type total      = size_type { 0 };
    if (!std::is_constant_evaluated()) {
#if defined(__AVX2__) || defined(__SSSE3__) || defined(STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH) || \
    ((defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN) && defined(__ARM_ARCH_ISA_A64))
      // Same sub-vector gate idea as any_blocks_, but count's shuffle setup
      // plus the horizontal lane sum break even later (~150-200B measured);
      // gate 256B.
      if (full * static_cast<size_type>(sizeof(block_type)) >= size_type { 256 }) {
        total = count_full_bytes_(reinterpret_cast<unsigned char const *>(blocks), full * static_cast<size_type>(sizeof(block_type)));
      } else {
        for (size_type i = 0; i < full; ++i) {
          total += static_cast<size_type>(std::popcount(blocks[i]));
        }
      }
#else
      for (size_type i = 0; i < full; ++i) {
        total += static_cast<size_type>(std::popcount(blocks[i]));
      }
#endif
    } else {
      for (size_type i = 0; i < full; ++i) {
        total += static_cast<size_type>(std::popcount(blocks[i]));
      }
    }
    if (size_type const r = bit_size % bits_per_block; r != 0) {
      total += static_cast<size_type>(std::popcount(static_cast<block_type>(blocks[full] & low_bits_mask_(r))));
    }
    return total;
  }

 public:

  // ---------------------------------------------------------------------------
  // Special member functions
  // ---------------------------------------------------------------------------

  constexpr inlined_bitset() noexcept : base { allocator_type {} }  { }

  constexpr inlined_bitset(inlined_bitset const &other)
      : base { allocator_traits::select_on_container_copy_construction(other.get_allocator()) }
  {
    copy_construct_from_(other);
    bit_size_ = other.bit_size_;
  }

  constexpr inlined_bitset(inlined_bitset const &other, allocator_type const &alloc)
      : base { alloc }
  {
    copy_construct_from_(other);
    bit_size_ = other.bit_size_;
  }

  constexpr inlined_bitset(inlined_bitset &&other) noexcept(noexcept(move_construct_from_(std::move(other))))
      : base { std::move(other.alloc_) }
  {
    if (move_construct_from_(std::move(other)) == base::move_outcome::heap_steal) {
      bit_size_ = std::exchange(other.bit_size_, size_type {});
    } else {
      bit_size_ = other.bit_size_;
    }
  }

  constexpr inlined_bitset(inlined_bitset &&other, allocator_type const &alloc)
      : base { alloc }
  {
    if (move_construct_from_(std::move(other), alloc) == base::move_outcome::heap_steal) {
      bit_size_ = std::exchange(other.bit_size_, size_type {});
    } else {
      bit_size_ = other.bit_size_;
    }
  }

  constexpr inlined_bitset &operator= (inlined_bitset const &other)
  {
    copy_assignment_from_(other);
    bit_size_ = other.bit_size_;
    return *this;
  }

  constexpr inlined_bitset &operator= (inlined_bitset &&other)
  {
    if (move_assignment_from_(std::move(other)) == base::move_outcome::heap_steal) {
      bit_size_ = std::exchange(other.bit_size_, size_type {});
    } else {
      bit_size_ = other.bit_size_;
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr explicit inlined_bitset(allocator_type const &alloc)  : base { alloc }  { }

  constexpr explicit inlined_bitset(size_type nbits, allocator_type const &alloc = allocator_type {})
      : base { blocks_for_bits_(nbits), alloc }
      , bit_size_ { nbits }
  {
  }

  constexpr inlined_bitset(from_blocks_t, size_type nblocks, allocator_type const &alloc = allocator_type {})
      : base { checked_block_count_(nblocks, alloc), alloc }
      , bit_size_ { nblocks * bits_per_block }
  {
  }

  constexpr inlined_bitset(size_type nbits, bool init_val, allocator_type const &alloc = allocator_type {})
      : base { blocks_for_bits_(nbits), block_type { 0 } - static_cast<block_type>(init_val), alloc }
      , bit_size_ { nbits }
  {
    if (init_val) clear_tail_bits_(nbits, block_count());
  }

  constexpr inlined_bitset(from_blocks_t, size_type nblocks, block_type init_val, allocator_type const &alloc = allocator_type {})
      : base { checked_block_count_(nblocks, alloc), init_val, alloc }
      , bit_size_ { nblocks * bits_per_block }
  {
  }

private:

  // ---------------------------------------------------------------------------
  // Bit Constructor Backends
  // ---------------------------------------------------------------------------

  template <std::input_iterator InputIt>
  requires std::convertible_to<std::iter_reference_t<InputIt>, bool>
  static constexpr block_type pack_bits_to_block_(InputIt &src, size_type const nbits_in_block)
  {
    block_type block {};
    for (size_type b = 0; b < nbits_in_block; ++b, ++src) {
      block |= static_cast<block_type>(static_cast<bool>(*src)) << b;
    }
    return block;
  }

  template <std::input_iterator InputIt>
  requires std::convertible_to<std::iter_reference_t<InputIt>, bool>
  constexpr bool try_construct_stack_from_bits_unchecked_(InputIt src, size_type nbits)
  {
    if constexpr (inline_capacity == 0) {
      return false;
    } else {
      size_type const nblocks = blocks_for_bits_(nbits);
      if (nblocks > inline_capacity) return false;

      // Stack union members are not operator-new-backed, so P0593 implicit
      // creation does not apply: always construct_at (folds to a store below).
      //
      // TODO
      // Maybe in C++26: once std::start_lifetime is available, we can begin the
      // lifetime of the union's block storage directly and enable a fast path
      // mirroring the heap branch, skipping explicit construction.
      uninitialized_backout<block_type *> block_guard { this->stack_.elements_ };
      size_type const full_blocks = nbits / bits_per_block;
      size_type const tail_bits   = nbits % bits_per_block;
      for (size_type b = 0; b < full_blocks; ++b) {
        block_guard.emplace_back(pack_bits_to_block_(src, bits_per_block));
      }
      if (tail_bits != 0) {
        block_guard.emplace_back(pack_bits_to_block_(src, tail_bits));
      }
      block_guard.release();

      set_size_(nblocks, base::stack_flag);
      bit_size_ = nbits;
      return true;
    }
  }

  template <std::input_iterator InputIt>
  requires std::convertible_to<std::iter_reference_t<InputIt>, bool>
  constexpr void construct_heap_from_bits_unchecked_(InputIt src, size_type nbits)
  {
    size_type const nblocks = blocks_for_bits_(nbits);
    auto [new_block, new_capacity] = allocate_unchecked_(nblocks);
    typename base::allocation_guard alloc_guard { new_block, new_capacity, this->alloc_ };
    block_type *const raw_new_block = std::to_address(new_block);

    size_type const full_blocks = nbits / bits_per_block;
    size_type const tail_bits   = nbits % bits_per_block;

    // P0593R6 fast path: implicit-lifetime Block in allocate() storage
    // needs no explicit construct at run time with a default allocator.
    if ((!has_custom_construct<allocator_type, block_type *, block_type>) && !std::is_constant_evaluated()) {
      for (size_type b = 0; b < full_blocks; ++b) {
        raw_new_block[b] = pack_bits_to_block_(src, bits_per_block);
      }
      if (tail_bits != 0) {
        raw_new_block[full_blocks] = pack_bits_to_block_(src, tail_bits);
      }
    } else {
      // General path: custom allocator construct, and constant evaluation.
      // RAII backout rolls back the constructed prefix if *src throws.
      uninitialized_backout_al<allocator_type, block_type *> block_guard { raw_new_block, this->alloc_ };
      for (size_type b = 0; b < full_blocks; ++b) {
        block_guard.emplace_back(pack_bits_to_block_(src, bits_per_block));
      }
      if (tail_bits != 0) {
        block_guard.emplace_back(pack_bits_to_block_(src, tail_bits));
      }
      (void) block_guard.release();
    }
    alloc_guard.dismiss();

    this->heap_.elements_ptr_ = new_block;
    this->heap_.capacity_     = new_capacity;
    set_size_(nblocks, base::heap_flag);
    bit_size_ = nbits;
  }

  // ---------------------------------------------------------------------------
  // String Constructor Backends
  // ---------------------------------------------------------------------------

  template <class CharT, class Traits>
  static constexpr block_type pack_string_to_block_(
      std::basic_string_view<CharT, Traits> str,
      typename std::basic_string_view<CharT, Traits>::size_type pos,
      typename std::basic_string_view<CharT, Traits>::size_type len,
      size_type const block_index,
      CharT const zero,
      CharT const one)
  {
    using view_size = typename std::basic_string_view<CharT, Traits>::size_type;
    block_type value {};
    size_type const lo = block_index * bits_per_block;
    size_type const hi = (std::min) (lo + bits_per_block, static_cast<size_type>(len));
    size_type i        = lo;
    // Chars arrive last-char-first (bit 0 is the string tail), so each chunk is
    // validated with a parallel compare and deposited with a bit reversal.
    if constexpr (sizeof(CharT) == 1 && bits_per_block >= 16) {
      if (!std::is_constant_evaluated()) {
        unsigned char const *const bytes = reinterpret_cast<unsigned char const *>(str.data());
        unsigned char const z            = static_cast<unsigned char>(zero);
        unsigned char const o            = static_cast<unsigned char>(one);
        size_type const pos_size         = static_cast<size_type>(pos);
        size_type const len_size         = static_cast<size_type>(len);
#if defined(__AVX2__)
        for (; i + size_type { 32 } <= hi; i += size_type { 32 }) {
          std::uint32_t ones = 0;
          pack32_avx2_(bytes + (pos_size + (len_size - (i + size_type { 32 }))), z, o, ones);
          value |= static_cast<block_type>(static_cast<block_type>(reverse_bits32_(ones)) << (i - lo));
        }
#endif
#if defined(__AVX2__) || defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (_M_IX86_FP >= 2)
        for (; i + size_type { 16 } <= hi; i += size_type { 16 }) {
          unsigned ones = 0;
          pack16_sse_(bytes + (pos_size + (len_size - (i + size_type { 16 }))), z, o, ones);
          value |= static_cast<block_type>(static_cast<block_type>(reverse_bits16_(ones)) << (i - lo));
        }
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && !defined(__ARM_BIG_ENDIAN)
        for (; i + size_type { 16 } <= hi; i += size_type { 16 }) {
          unsigned ones = 0;
          pack16_neon_(bytes + (pos_size + (len_size - (i + size_type { 16 }))), z, o, ones);
          value |= static_cast<block_type>(static_cast<block_type>(reverse_bits16_(ones)) << (i - lo));
        }
#endif
      }
    }
    for (; i < hi; ++i) {
      view_size const k = static_cast<view_size>(i);
      CharT const c     = str[pos + (len - view_size { 1 } - k)];
      if (c != zero && c != one) throw_invalid_argument_();
      value |= static_cast<block_type>(static_cast<block_type>(c == one) << (i - lo));
    }
    return value;
  }

  template <class CharT, class Traits>
  constexpr bool try_construct_stack_from_string_unchecked_(
      std::basic_string_view<CharT, Traits> str,
      typename std::basic_string_view<CharT, Traits>::size_type pos,
      typename std::basic_string_view<CharT, Traits>::size_type len,
      CharT const zero,
      CharT const one)
  {
    if constexpr (inline_capacity == 0) {
      return false;
    } else {
      size_type const nbits   = static_cast<size_type>(len);
      size_type const nblocks = blocks_for_bits_(nbits);
      if (nblocks > inline_capacity) return false;

      uninitialized_backout<block_type *> block_guard { this->stack_.elements_ };
      for (size_type b = 0; b < nblocks; ++b) {
        block_guard.emplace_back(pack_string_to_block_(str, pos, len, b, zero, one));
      }
      (void) block_guard.release();

      set_size_(nblocks, base::stack_flag);
      bit_size_ = nbits;
      return true;
    }
  }

  template <class CharT, class Traits>
  constexpr void construct_heap_from_string_unchecked_(
      std::basic_string_view<CharT, Traits> str,
      typename std::basic_string_view<CharT, Traits>::size_type pos,
      typename std::basic_string_view<CharT, Traits>::size_type len,
      CharT const zero,
      CharT const one)
  {
    size_type const nbits   = static_cast<size_type>(len);
    size_type const nblocks = blocks_for_bits_(nbits);
    auto [new_block, new_capacity] = allocate_unchecked_(nblocks);
    typename base::allocation_guard alloc_guard { new_block, new_capacity, this->alloc_ };
    block_type *const raw_new_block = std::to_address(new_block);

    // Fast path stays throw-safe without a backout: pack throws during the
    // value computation strictly before its block's store, so the stored
    // prefix holds whole implicitly-created trivial objects needing no
    // destruction, and alloc_guard frees the block on unwind.
    if ((!has_custom_construct<allocator_type, block_type *, block_type>) && !std::is_constant_evaluated()) {
      for (size_type b = 0; b < nblocks; ++b) {
        raw_new_block[b] = pack_string_to_block_(str, pos, len, b, zero, one);
      }
    } else {
      uninitialized_backout_al<allocator_type, block_type *> block_guard { raw_new_block, this->alloc_ };
      for (size_type b = 0; b < nblocks; ++b) {
        block_guard.emplace_back(pack_string_to_block_(str, pos, len, b, zero, one));
      }
      (void) block_guard.release();
    }
    alloc_guard.dismiss();

    this->heap_.elements_ptr_ = new_block;
    this->heap_.capacity_     = new_capacity;
    set_size_(nblocks, base::heap_flag);
    bit_size_ = nbits;
  }

public:

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> InSent>
  requires std::convertible_to<std::iter_reference_t<InputIt>, bool>
  constexpr inlined_bitset(InputIt first, InSent last, allocator_type const &alloc = allocator_type {})
      : base { alloc }
  {
    if constexpr (std::forward_iterator<InputIt>) {
      auto const nbits = static_cast<size_type>(std::ranges::distance(first, last));
      if (nbits > max_size()) [[unlikely]] throw_length_error_();
      if (nbits == 0) [[unlikely]] return;

      if constexpr (inline_capacity != 0) {
        if (try_construct_stack_from_bits_unchecked_(first, nbits)) return;
        promote_to_heap_();
      }
      construct_heap_from_bits_unchecked_(first, nbits);
    } else {
      for (; first != last; ++first) {
        push_back(static_cast<bool>(*first));
      }
    }
  }

  template <class T>
  requires std::convertible_to<std::remove_cv_t<T>, bool>
  constexpr inlined_bitset(std::initializer_list<T> ilist, allocator_type const &alloc = allocator_type {})
      : inlined_bitset { ilist.begin(), ilist.end(), alloc }
  {
  }

#if defined(__cpp_lib_containers_ranges)
  template <std::ranges::input_range Rng>
  requires std::convertible_to<std::ranges::range_reference_t<Rng>, bool>
  constexpr inlined_bitset(std::from_range_t, Rng &&range, allocator_type const &alloc = allocator_type {})
      : inlined_bitset { std::ranges::begin(std::forward<Rng>(range)), std::ranges::end(std::forward<Rng>(range)), alloc }
  {
  }
#endif

  template <std::input_iterator InputIt, std::sentinel_for<InputIt> InSent>
  requires std::unsigned_integral<std::remove_cvref_t<std::iter_value_t<InputIt>>>
        && std::convertible_to<std::iter_reference_t<InputIt>, block_type>
  constexpr inlined_bitset(from_blocks_t, InputIt first, InSent last, allocator_type const &alloc = allocator_type {})
      : base { alloc }
  {
    if constexpr (std::forward_iterator<InputIt>) {
      auto const n = static_cast<size_type>(std::ranges::distance(first, last));
      if (checked_block_count_(n, alloc) == 0) [[unlikely]] return;

      if constexpr (inline_capacity != 0) {
        if (try_construct_stack_n_unchecked_(n, first, last)) {
          bit_size_ = n * bits_per_block;
          return;
        }
        promote_to_heap_();
      }
      construct_heap_n_unchecked_(n, first, last);
      bit_size_ = n * bits_per_block;
    } else {
      append_uncounted_range_(first, last);
      bit_size_ = block_count() * bits_per_block;
    }
  }

  template <std::unsigned_integral T>
  requires std::convertible_to<T, block_type>
  constexpr inlined_bitset(from_blocks_t, std::initializer_list<T> ilist, allocator_type const &alloc = allocator_type {})
      : inlined_bitset { from_blocks, ilist.begin(), ilist.end(), alloc }
  {
  }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::unsigned_integral<std::remove_cvref_t<std::ranges::range_value_t<Rng>>>
        && std::convertible_to<std::ranges::range_reference_t<Rng>, block_type>
  constexpr inlined_bitset(from_blocks_t, Rng &&range, allocator_type const &alloc = allocator_type {})
      : inlined_bitset { from_blocks, std::ranges::begin(std::forward<Rng>(range)), std::ranges::end(std::forward<Rng>(range)), alloc }
  {
  }
#endif

  template <class CharT, class Traits>
  constexpr explicit inlined_bitset(
      std::basic_string_view<CharT, Traits> str,
      typename std::basic_string_view<CharT, Traits>::size_type pos = 0,
      typename std::basic_string_view<CharT, Traits>::size_type n   = std::basic_string_view<CharT, Traits>::npos,
      CharT zero                                                    = CharT('0'),
      CharT one                                                     = CharT('1'),
      allocator_type const &alloc                                   = allocator_type {})
      : base { alloc }
  {
    using view_size = typename std::basic_string_view<CharT, Traits>::size_type;
    if (pos > str.size()) throw_out_of_range_();

    view_size const len = (std::min) (n, str.size() - pos);
    if (len > static_cast<view_size>(max_size())) throw_length_error_();
    if (len == 0) return;

    if constexpr (inline_capacity != 0) {
      if (try_construct_stack_from_string_unchecked_(str, pos, len, zero, one)) return;
      promote_to_heap_();
    }
    construct_heap_from_string_unchecked_(str, pos, len, zero, one);
  }

  template <class CharT, class Traits, class StrAlloc>
  constexpr explicit inlined_bitset(
      std::basic_string<CharT, Traits, StrAlloc> const &str,
      typename std::basic_string<CharT, Traits, StrAlloc>::size_type pos = 0,
      typename std::basic_string<CharT, Traits, StrAlloc>::size_type n   = std::basic_string<CharT, Traits, StrAlloc>::npos,
      CharT zero                                                         = CharT('0'),
      CharT one                                                          = CharT('1'),
      allocator_type const &alloc                                        = allocator_type {})
      : inlined_bitset { std::basic_string_view<CharT, Traits> { str.data(), str.size() }, pos, n, zero, one, alloc }
  {
  }

  template <class CharT, class Traits = std::char_traits<CharT>>
  requires bitset_detail::character_type<CharT>
  constexpr explicit inlined_bitset(
      CharT const *str,
      typename std::basic_string_view<CharT, Traits>::size_type pos = 0,
      typename std::basic_string_view<CharT, Traits>::size_type n   = std::basic_string_view<CharT, Traits>::npos,
      CharT zero                                                    = CharT('0'),
      CharT one                                                     = CharT('1'),
      allocator_type const &alloc                                   = allocator_type {})
      : inlined_bitset { std::basic_string_view<CharT, Traits> { str, Traits::length(str) }, pos, n, zero, one, alloc }
  {
  }

  // ---------------------------------------------------------------------------
  // Assignment
  // ---------------------------------------------------------------------------

  template <class T>
  requires std::same_as<T, bool>
  constexpr inlined_bitset &operator= (std::initializer_list<T> list)
  {
    assign(list.begin(), list.end());
    return *this;
  }

  template <std::unsigned_integral T>
  requires (!std::same_as<T, bool>)
  constexpr inlined_bitset &operator= (std::initializer_list<T> list)
  {
    assign(from_blocks, list.begin(), list.end());
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Iterators
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr iterator begin() noexcept { return iterator(data(), size_type { 0 }); }
  [[nodiscard]] constexpr const_iterator begin() const noexcept { return const_iterator(data(), size_type { 0 }); }
  [[nodiscard]] constexpr iterator end() noexcept { return iterator(data(), bit_size_); }
  [[nodiscard]] constexpr const_iterator end() const noexcept { return const_iterator(data(), bit_size_); }
  [[nodiscard]] constexpr reverse_iterator rbegin() noexcept { return reverse_iterator(end()); }
  [[nodiscard]] constexpr const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
  [[nodiscard]] constexpr reverse_iterator rend() noexcept { return reverse_iterator(begin()); }
  [[nodiscard]] constexpr const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }
  [[nodiscard]] constexpr const_iterator cbegin() const noexcept { return begin(); }
  [[nodiscard]] constexpr const_iterator cend() const noexcept { return end(); }
  [[nodiscard]] constexpr const_reverse_iterator crbegin() const noexcept { return rbegin(); }
  [[nodiscard]] constexpr const_reverse_iterator crend() const noexcept { return rend(); }

  // ---------------------------------------------------------------------------
  // Block Iterators
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr block_iterator block_begin() noexcept { return base::begin(); }
  [[nodiscard]] constexpr block_const_iterator block_begin() const noexcept { return base::begin(); }
  [[nodiscard]] constexpr block_iterator block_end() noexcept { return base::end(); }
  [[nodiscard]] constexpr block_const_iterator block_end() const noexcept { return base::end(); }
  [[nodiscard]] constexpr block_reverse_iterator block_rbegin() noexcept { return base::rbegin(); }
  [[nodiscard]] constexpr block_const_reverse_iterator block_rbegin() const noexcept { return base::rbegin(); }
  [[nodiscard]] constexpr block_reverse_iterator block_rend() noexcept { return base::rend(); }
  [[nodiscard]] constexpr block_const_reverse_iterator block_rend() const noexcept { return base::rend(); }
  [[nodiscard]] constexpr block_const_iterator block_cbegin() const noexcept { return base::cbegin(); }
  [[nodiscard]] constexpr block_const_iterator block_cend() const noexcept { return base::cend(); }
  [[nodiscard]] constexpr block_const_reverse_iterator block_crbegin() const noexcept { return base::crbegin(); }
  [[nodiscard]] constexpr block_const_reverse_iterator block_crend() const noexcept { return base::crend(); }

public:

  // ---------------------------------------------------------------------------
  // Storage Interface
  // ---------------------------------------------------------------------------

  using base::data;
  using base::get_allocator;

  using base::is_heap;
  using base::is_stack;

  using base::shrink_to_fit;

  // ---------------------------------------------------------------------------
  // Capacity
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr size_type block_count() const noexcept { return base::size(); }
  [[nodiscard]] constexpr size_type block_capacity() const noexcept { return base::capacity(); }
  [[nodiscard]] constexpr size_type block_max_size() const noexcept { return base::max_size(); }

  [[nodiscard]] constexpr bool empty() const noexcept { return bit_size_ == 0; }
  [[nodiscard]] constexpr size_type size() const noexcept { return bit_size_; }
  [[nodiscard]] constexpr size_type capacity() const noexcept { return block_capacity() * bits_per_block; }
  [[nodiscard]] constexpr size_type max_size() const noexcept
  {
    size_type const max_blocks   = block_max_size();
    constexpr size_type max_bits = std::numeric_limits<size_type>::max();

    return max_blocks > (max_bits / bits_per_block) ? max_bits : max_blocks * bits_per_block;
  }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr reference operator[] (size_type pos) noexcept
  {
    return reference(data() + pos / bits_per_block, pos);
  }

  [[nodiscard]] constexpr bool operator[] (size_type pos) const noexcept { return as_const_view()[pos]; }

  [[nodiscard]] constexpr reference at(size_type pos)
  {
    if (pos >= bit_size_) throw_out_of_range_();
    return reference(data() + pos / bits_per_block, pos);
  }
  [[nodiscard]] constexpr bool at(size_type pos) const { return as_const_view().at(pos); }

  [[nodiscard]] constexpr reference front() noexcept { return reference(data(), size_type { 0 }); }
  [[nodiscard]] constexpr bool front() const noexcept { return as_const_view().front(); }

  [[nodiscard]] constexpr reference back() noexcept
  {
    return reference(data() + (bit_size_ - 1) / bits_per_block, bit_size_ - 1);
  }
  [[nodiscard]] constexpr bool back() const noexcept { return as_const_view().back(); }

  [[nodiscard]] constexpr bool test(size_type pos) const { return as_const_view().test(pos); }
  [[nodiscard]] constexpr bool test_set(size_type pos, bool value = true)
  {
    if (pos >= bit_size_) throw_out_of_range_();
    block_type *const block = data() + pos / bits_per_block;
    block_type const mask   = bit_mask_(pos);
    bool const old          = (*block & mask) != 0;
    if (value) {
      *block |= mask;
    } else {
      *block &= static_cast<block_type>(~mask);
    }
    return old;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr bool all() const noexcept { return as_const_view().all(); }
  [[nodiscard]] constexpr bool any() const noexcept { return as_const_view().any(); }
  [[nodiscard]] constexpr bool none() const noexcept { return as_const_view().none(); }
  [[nodiscard]] constexpr size_type count() const noexcept { return as_const_view().count(); }

private:

  // ---------------------------------------------------------------------------
  // Range Operations
  // ---------------------------------------------------------------------------

  enum class range_op { set_bits, clear_bits, flip_bits };

  /**
   * @brief Applies `Op` over bits [pos, pos + len).
   *
   * @details
   * Requires `pos + len <= bit_size_`; `len == 0` is a no-op. Only the two
   * boundary blocks need per-bit masking. The interior is fully covered, so
   * set/clear there collapse to a single block fill instead of a per-block
   * OR/AND loop.
   */
  template <range_op Op>
  constexpr void apply_range_unchecked_(size_type const pos, size_type const len) noexcept
  {
    if (len == 0) [[unlikely]] return;
    block_type *const blocks    = data();
    size_type const first       = pos / bits_per_block;
    size_type const last        = (pos + len - 1) / bits_per_block;
    size_type const first_shift = pos % bits_per_block;
    size_type const last_r      = (pos + len) % bits_per_block;
    block_type const all_ones   = static_cast<block_type>(~block_type { 0 });
    block_type const first_mask = static_cast<block_type>(all_ones << first_shift);
    auto const apply_one        = [](block_type &block, block_type const mask) constexpr noexcept {
      if constexpr (Op == range_op::set_bits) {
        block |= mask;
      } else if constexpr (Op == range_op::clear_bits) {
        block &= static_cast<block_type>(~mask);
      } else {
        block ^= mask;
      }
    };
    if (first == last) {
      apply_one(blocks[first], last_r == 0 ? first_mask : static_cast<block_type>(first_mask & low_bits_mask_(last_r)));
      return;
    }
    apply_one(blocks[first], first_mask);
    if constexpr (Op == range_op::flip_bits) {
      for (size_type i = first + 1; i < last; ++i) {
        blocks[i] = static_cast<block_type>(~blocks[i]);
      }
    } else {
      fill_blocks_unchecked_(blocks + first + 1, last - first - 1,
                             Op == range_op::set_bits ? all_ones : block_type { 0 });
    }
    apply_one(blocks[last], last_r == 0 ? all_ones : low_bits_mask_(last_r));
  }

public:

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  constexpr inlined_bitset &set() noexcept
  {
    size_type const n = block_count();
    if (n == 0) [[unlikely]] return *this;
    block_type *const blocks  = data();
    block_type const all_ones = static_cast<block_type>(~block_type { 0 });
    if (size_type const r = bit_size_ % bits_per_block; r != 0) {
      fill_blocks_unchecked_(blocks, n - 1, all_ones);
      blocks[n - 1] = low_bits_mask_(r);
    } else {
      fill_blocks_unchecked_(blocks, n, all_ones);
    }
    return *this;
  }

  constexpr inlined_bitset &set(size_type pos, bool value)
  {
    if (pos >= bit_size_) throw_out_of_range_();
    (*this)[pos] = value;
    return *this;
  }

  constexpr inlined_bitset &set(size_type pos, size_type len, bool value)
  {
    if (pos > bit_size_ || len > bit_size_ - pos) throw_out_of_range_();

    if (value) {
      apply_range_unchecked_<range_op::set_bits>(pos, len);
    } else {
      apply_range_unchecked_<range_op::clear_bits>(pos, len);
    }
    return *this;
  }

  constexpr inlined_bitset &reset() noexcept
  {
    fill_blocks_unchecked_(data(), block_count(), block_type { 0 });
    return *this;
  }

  constexpr inlined_bitset &reset(size_type pos)
  {
    if (pos >= bit_size_) throw_out_of_range_();
    (*this)[pos].reset();
    return *this;
  }

  constexpr inlined_bitset &reset(size_type pos, size_type len)
  {
    if (pos > bit_size_ || len > bit_size_ - pos) throw_out_of_range_();
    apply_range_unchecked_<range_op::clear_bits>(pos, len);
    return *this;
  }

  constexpr inlined_bitset &flip() noexcept
  {
    size_type const n = block_count();
    if (n == 0) [[unlikely]] return *this;

    block_type *const blocks = data();
    for (size_type i = 0; i < n - 1; ++i) {
      blocks[i] = static_cast<block_type>(~blocks[i]);
    }

    size_type const r = bit_size_ % bits_per_block;
    blocks[n - 1]     = (r == 0) ? static_cast<block_type>(~blocks[n - 1])
                                 : static_cast<block_type>(~blocks[n - 1] & low_bits_mask_(r));
    return *this;
  }

  constexpr inlined_bitset &flip(size_type pos)
  {
    if (pos >= bit_size_) throw_out_of_range_();
    (*this)[pos].flip();
    return *this;
  }

  constexpr inlined_bitset &flip(size_type pos, size_type len)
  {
    if (pos > bit_size_ || len > bit_size_ - pos) throw_out_of_range_();
    apply_range_unchecked_<range_op::flip_bits>(pos, len);
    return *this;
  }

  template <class... Args>
  requires std::constructible_from<bool, Args...>
  constexpr iterator emplace(size_type pos, Args &&...args)
  {
    return insert(pos, bool(std::forward<Args>(args)...));
  }

  template <class... Args>
  requires std::constructible_from<bool, Args...>
  constexpr reference emplace_back(Args &&...args)
  {
    push_back(bool(std::forward<Args>(args)...));
    return back();
  }

  constexpr void push_back(bool value)
  {
    if (bit_size_ >= max_size()) [[unlikely]] throw_length_error_();
    if (bit_size_ % bits_per_block == 0) {
      emplace_one_at_back_(block_type { 0 });
    }
    (*this)[bit_size_] = value;
    ++bit_size_;
  }

  constexpr void pop_back() noexcept
  {
    if (empty()) [[unlikely]] return;

    --bit_size_;
    if (bit_size_ % bits_per_block != 0) {
      (*this)[bit_size_].reset();
    } else {
      destroy_element_unchecked_(data() + block_count() - 1);
      set_size_(block_count() - 1, get_flag_());
    }
  }

  constexpr void clear() noexcept
  {
    base::clear();
    bit_size_ = size_type {};
  }

  constexpr void reserve(size_type bit_capacity)
  {
    if (bit_capacity > max_size()) [[unlikely]] throw_length_error_();
    base::reserve(blocks_for_bits_(bit_capacity));
  }

  constexpr void resize(size_type bit_count, bool value = false)
  {
    if (bit_count > max_size()) [[unlikely]] throw_length_error_();

    size_type const old_bits   = bit_size_;
    size_type const old_blocks = block_count();
    size_type const new_blocks = blocks_for_bits_(bit_count);
    if (bit_count == old_bits) return;

    if (size_type const old_r = old_bits % bits_per_block; bit_count > old_bits && value && old_r != 0) {
      // Bits [old_bits, new tail start) live in the old tail block, which the
      // block-granular growth below never touches; OR them in now. Padding is
      // always zero, so growing with false needs no corresponding clear.
      size_type const new_r    = bit_count % bits_per_block;
      size_type const fill_end = (new_blocks == old_blocks && new_r != 0) ? new_r : bits_per_block;
      data()[old_blocks - 1] |= static_cast<block_type>(((block_type { 1 } << (fill_end - old_r)) - block_type { 1 }) << old_r);
    }

    base::resize(new_blocks, block_type { 0 } - static_cast<block_type>(value));

    // The new tail block may carry ones past bit_count (fill with true sets the
    // whole block; trimming exposes stale bits); mask them off so padding stays
    // zero and whole-block comparison stays valid.
    clear_tail_bits_(bit_count, new_blocks);

    bit_size_ = bit_count;
  }

  constexpr void append(std::initializer_list<bool> bits) { (void) insert(size(), bits); }

  template <std::input_iterator InputIt>
  requires std::convertible_to<std::iter_reference_t<InputIt>, bool>
  constexpr void append(InputIt first, InputIt last) { (void) insert(size(), first, last); }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::convertible_to<std::ranges::range_reference_t<Rng>, bool>
  constexpr void append_range(Rng &&rng) { (void) insert_range(size(), std::forward<Rng>(rng)); }
#endif

  constexpr iterator insert(size_type pos, bool value) { return insert(pos, size_type { 1 }, value); }

  constexpr iterator insert(size_type pos, size_type count, bool value)
  {
    assert(pos <= bit_size_ && "insert position out of range");
    if (count == 0) [[unlikely]] return iterator(data(), pos);
    size_type const old_bits = bit_size_;
    if (count > max_size() - old_bits) [[unlikely]] throw_length_error_();
    if (pos % bits_per_block == 0 && count % bits_per_block == 0) {
      // Whole blocks: block-level fill-insert, no bit surgery.
      (void) insert(from_blocks, pos / bits_per_block, count / bits_per_block,
                    value ? static_cast<block_type>(~block_type { 0 }) : block_type { 0 });
      return iterator(data(), pos);
    }

    size_type const new_bits   = old_bits + count;
    size_type const new_blocks = blocks_for_bits_(new_bits);
    // Grow first (zero-filled): the shift can then read zeros past the old
    // tail without a per-block branch. Only the block array moves here; the
    // bit count is published after the shift so the fill range is valid.
    base::resize(new_blocks, block_type { 0 });
    if (pos < old_bits) {
      shift_bits_right_(data(), pos, old_bits, new_blocks, count);
    }
    bit_size_ = new_bits;
    if (value) {
      set(pos, count, true);
    } else {
      reset(pos, count);
    }
    clear_tail_bits_(new_bits, new_blocks);
    return iterator(data(), pos);
  }

  template <std::input_iterator InIt, std::sentinel_for<InIt> InSent>
  requires std::convertible_to<std::iter_reference_t<InIt>, bool>
  constexpr iterator insert(size_type pos, InIt first, InSent last)
  {
    assert(pos <= bit_size_ && "insert position out of range");
    size_type const old_size = bit_size_;
    if constexpr (std::forward_iterator<InIt>) {
      auto const count = static_cast<size_type>(std::ranges::distance(first, last));
      if (count > max_size() - old_size) [[unlikely]] throw_length_error_();
      if (!std::is_constant_evaluated()) {
        // Block-level fast path: grow once, shift the [pos, old) tail right by
        // `count` (word-granular via shift_bits_right_), then pack the source
        // into the vacated gap. Replaces per-bit push_back + bit-wise rotate.
        if (count == 0) [[unlikely]] return iterator(data(), pos);
        size_type const new_bits   = old_size + count;
        size_type const new_blocks = blocks_for_bits_(new_bits);
        base::resize(new_blocks, block_type { 0 });
        if (pos < old_size) {
          shift_bits_right_(data(), pos, old_size, new_blocks, count);
        }
        bit_size_ = new_bits;
        write_bits_unchecked_(pos, first, count);
        clear_tail_bits_(new_bits, new_blocks);
        return iterator(data(), pos);
      }
    }
    // Fallback (input iterators, or constant evaluation): append-then-rotate.
    for (; first != last; ++first) {
      push_back(static_cast<bool>(*first));
    }
    std::rotate(begin() + static_cast<difference_type>(pos), begin() + static_cast<difference_type>(old_size), end());
    return iterator(data(), pos);
  }

  constexpr iterator insert(size_type pos, std::initializer_list<bool> ilist)
  {
    return insert(pos, ilist.begin(), ilist.end());
  }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::convertible_to<std::ranges::range_reference_t<Rng>, bool>
  constexpr iterator insert_range(size_type pos, Rng &&range)
  {
    return insert(pos, std::ranges::begin(std::forward<Rng>(range)), std::ranges::end(std::forward<Rng>(range)));
  }
#endif

  constexpr void assign(size_type bit_count, bool value)
  {
    if (bit_count > max_size()) [[unlikely]] throw_length_error_();
    size_type const old_bits = bit_size_;
    // resize grows with value (old-tail OR included) and masks the new tail;
    // only the kept prefix still holds stale bits.
    resize(bit_count, value);
    // NOTE: `set` takes (pos, len, value); `reset` takes (pos, len) - a
    // two-arg `set` call would reinterpret `len` as the bit value.
    if (value) {
      set(size_type { 0 }, (std::min) (old_bits, bit_count), true);
    } else {
      reset(size_type { 0 }, (std::min) (old_bits, bit_count));
    }
  }

  constexpr void assign(std::initializer_list<bool> ilist) { assign(ilist.begin(), ilist.end()); }

  template <std::input_iterator InIt, std::sentinel_for<InIt> InSent>
  requires std::convertible_to<std::iter_reference_t<InIt>, bool>
  constexpr void assign(InIt first, InSent last)
  {
    size_type nbits = size_type { 0 };
    if constexpr (std::forward_iterator<InIt>) {
      nbits = static_cast<size_type>(std::ranges::distance(first, last));
      if (nbits > max_size()) [[unlikely]] throw_length_error_();
      if (!std::is_constant_evaluated()) {
        // Block-level fast path: resize once, then pack the whole source in.
        size_type const new_blocks = blocks_for_bits_(nbits);
        base::resize(new_blocks, block_type { 0 });
        bit_size_ = nbits;
        write_bits_unchecked_(size_type { 0 }, first, nbits);
        clear_tail_bits_(nbits, new_blocks);
        return;
      }
    }
    iterator cur = begin();
    for (iterator const old_end = end(); first != last && cur != old_end; ++first, ++cur) {
      *cur = static_cast<bool>(*first);
    }
    if (first == last) {
      resize(static_cast<size_type>(cur - begin()));
    } else {
      reserve(nbits);
      for (; first != last; ++first) {
        push_back(static_cast<bool>(*first));
      }
    }
  }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::convertible_to<std::ranges::range_reference_t<Rng>, bool>
  constexpr void assign_range(Rng &&range)
  {
    assign(std::ranges::begin(std::forward<Rng>(range)), std::ranges::end(std::forward<Rng>(range)));
  }
#endif

  constexpr iterator erase(size_type pos) noexcept { return erase(pos, pos + 1); }

  constexpr iterator erase(size_type first, size_type last) noexcept
  {
    assert(first <= last && "erase range must not be inverted");
    assert(last <= bit_size_ && "erase range out of bounds");
    if (first == last) [[unlikely]] return iterator(data(), first);
    if (first % bits_per_block == 0 && last % bits_per_block == 0) {
      // Whole blocks: block-level erase moves storage, no bit surgery.
      (void) erase(from_blocks, first / bits_per_block, last / bits_per_block);
      return iterator(data(), first);
    }
    size_type const count      = last - first;
    size_type const old_bits   = bit_size_;
    size_type const old_blocks = block_count();
    size_type const new_bits   = old_bits - count;
    size_type const new_blocks = blocks_for_bits_(new_bits);
    // Block-level left shift; every read stays ahead of its write.
    shift_bits_left_(data(), first, old_bits, new_blocks, count);
    // Trim the tail (pop_back shape, range-sized): destroy surplus blocks and
    // mask the new partial tail so padding stays zero.
    destroy_elements_unchecked_(data() + new_blocks, old_blocks - new_blocks);
    set_size_(new_blocks, get_flag_());
    clear_tail_bits_(new_bits, new_blocks);
    bit_size_ = new_bits;
    return iterator(data(), first);
  }

public:

  // ---------------------------------------------------------------------------
  // Block-wise Modifiers
  // ---------------------------------------------------------------------------

  constexpr void resize(from_blocks_t, size_type nblocks, block_type value = block_type {})
  {
    if (nblocks > max_size() / bits_per_block) [[unlikely]] throw_overflow_error_();
    base::resize(nblocks, value);
    bit_size_ = nblocks * bits_per_block;
  }

  constexpr void append(from_blocks_t, block_type block) { (void) insert(from_blocks, block_count(), block); }

  template <std::input_iterator InputIt>
  requires std::unsigned_integral<std::remove_cvref_t<std::iter_value_t<InputIt>>>
        && std::convertible_to<std::iter_reference_t<InputIt>, block_type>
  constexpr void append(from_blocks_t, InputIt first, InputIt last)
  {
    (void) insert(from_blocks, block_count(), first, last);
  }

  template <std::unsigned_integral T>
  requires std::convertible_to<T, block_type>
  constexpr void append(from_blocks_t, std::initializer_list<T> blocks)
  {
    (void) insert(from_blocks, block_count(), blocks);
  }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::unsigned_integral<std::remove_cvref_t<std::ranges::range_value_t<Rng>>>
        && std::convertible_to<std::ranges::range_reference_t<Rng>, block_type>
  constexpr void append_range(from_blocks_t, Rng &&rng)
  {
    (void) insert_range(from_blocks, block_count(), std::forward<Rng>(rng));
  }
#endif

  constexpr block_iterator insert(from_blocks_t, size_type block_pos, block_type block)
  {
    return insert(from_blocks, block_pos, size_type { 1 }, block);
  }

  constexpr block_iterator insert(from_blocks_t, size_type block_pos, size_type count, block_type value)
  {
    assert(block_pos <= this->block_count() && "insert position out of range");
    if (count == 0) [[unlikely]] return make_block_iterator_(block_pos);
    size_type const old_count = this->block_count();
    if (count > max_size() / bits_per_block - old_count) [[unlikely]] throw_overflow_error_();
    size_type const tail = old_count - block_pos;
    if constexpr (block_bitwise_ops_) {
      if (!std::is_constant_evaluated()) {
        // Shift the tail right by `count` blocks (memmove absorbs the overlap),
        // then stamp the vacated gap. Equivalent to append-then-rotate, but a
        // single bulk move instead of O(n) element swaps.
        base::resize(old_count + count, block_type { 0 });
        block_type *const blocks = data();
        std::memmove(static_cast<void *>(blocks + block_pos + count),
                     static_cast<void *>(blocks + block_pos),
                     static_cast<std::size_t>(tail) * sizeof(block_type));
        fill_blocks_unchecked_(blocks + block_pos, count, value);
        bit_size_ += count * bits_per_block;
        return make_block_iterator_(block_pos);
      }
    }
    // Append-then-rotate fallback (constant evaluation, or a custom allocator):
    // resize fills the tail with value, rotate slides it into the gap.
    base::resize(old_count + count, value);
    std::rotate(data() + block_pos, data() + old_count, data() + old_count + count);
    bit_size_ += count * bits_per_block;
    return make_block_iterator_(block_pos);
  }

  template <std::input_iterator InIt, std::sentinel_for<InIt> InSent>
  requires std::unsigned_integral<std::remove_cvref_t<std::iter_value_t<InIt>>>
        && std::convertible_to<std::iter_reference_t<InIt>, block_type>
  constexpr block_iterator insert(from_blocks_t, size_type block_pos, InIt first, InSent last)
  {
    assert(block_pos <= block_count() && "insert position out of range");
    size_type const old_count = block_count();
    if constexpr (std::forward_iterator<InIt>) {
      size_type const count = static_cast<size_type>(std::ranges::distance(first, last));
      if (count > max_size() / bits_per_block - old_count) [[unlikely]] throw_overflow_error_();
    }
    insert_range_(block_pos, first, last);
    size_type const new_count = block_count();
    if constexpr (!std::forward_iterator<InIt>) {
      if (new_count > max_size() / bits_per_block) [[unlikely]] throw_overflow_error_();
    }
    // Post-op delta: no upfront distance needed, single-pass sources stay valid.
    bit_size_ += (new_count - old_count) * bits_per_block;
    return make_block_iterator_(block_pos);
  }

  template <std::unsigned_integral T>
  requires std::convertible_to<T, block_type>
  constexpr block_iterator insert(from_blocks_t, size_type block_pos, std::initializer_list<T> ilist)
  {
    return insert(from_blocks, block_pos, ilist.begin(), ilist.end());
  }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::unsigned_integral<std::remove_cvref_t<std::ranges::range_value_t<Rng>>>
        && std::convertible_to<std::ranges::range_reference_t<Rng>, block_type>
  constexpr block_iterator insert_range(from_blocks_t, size_type block_pos, Rng &&range)
  {
    return insert(from_blocks, block_pos, std::ranges::begin(std::forward<Rng>(range)), std::ranges::end(std::forward<Rng>(range)));
  }
#endif

  constexpr void assign(from_blocks_t, size_type count, block_type value)
  {
    if (count > max_size() / bits_per_block) [[unlikely]] throw_overflow_error_();
    if (count > block_capacity()) {
      base::clear();
      base::resize(count, value);
    } else {
      size_type const old_count = block_count();
      base::resize(count, value);
      std::fill_n(data(), (std::min) (old_count, count), value);
    }
    bit_size_ = count * bits_per_block;
  }

  template <std::input_iterator InIt, std::sentinel_for<InIt> InSent>
  requires std::unsigned_integral<std::remove_cvref_t<std::iter_value_t<InIt>>>
        && std::convertible_to<std::iter_reference_t<InIt>, block_type>
  constexpr void assign(from_blocks_t, InIt first, InSent last)
  {
    if constexpr (std::forward_iterator<InIt>) {
      size_type const count = static_cast<size_type>(std::ranges::distance(first, last));
      if (count > max_size() / bits_per_block) [[unlikely]] throw_overflow_error_();
    }
    assign_range_(first, last);
    if constexpr (!std::forward_iterator<InIt>) {
      if (block_count() > max_size() / bits_per_block) [[unlikely]] throw_overflow_error_();
    }
    bit_size_ = block_count() * bits_per_block;
  }

  template <std::unsigned_integral T>
  requires std::convertible_to<T, block_type>
  constexpr void assign(from_blocks_t, std::initializer_list<T> ilist)
  {
    assign(from_blocks, ilist.begin(), ilist.end());
  }

#if defined(__cpp_lib_ranges)
  template <std::ranges::input_range Rng>
  requires std::unsigned_integral<std::remove_cvref_t<std::ranges::range_value_t<Rng>>>
        && std::convertible_to<std::ranges::range_reference_t<Rng>, block_type>
  constexpr void assign_range(from_blocks_t, Rng &&range)
  {
    assign(from_blocks, std::ranges::begin(std::forward<Rng>(range)), std::ranges::end(std::forward<Rng>(range)));
  }
#endif

  constexpr block_iterator erase(from_blocks_t, size_type pos) noexcept
  {
    return erase(from_blocks, pos, pos + 1);
  }

  constexpr block_iterator erase(from_blocks_t, size_type first, size_type last) noexcept
  {
    assert(first <= last && last <= block_count() && "erase range out of bounds");
    if (first != last) {
      block_type *const blocks  = data();
      size_type const old_count = block_count();
      size_type const removed   = last - first;
      // The final block may be partial: erasing through it leaves only the
      // block-aligned prefix, not a full block of removed bits.
      size_type const new_bits = last == old_count ? first * bits_per_block : bit_size_ - removed * bits_per_block;
      std::move(blocks + last, blocks + old_count, blocks + first);
      destroy_elements_unchecked_(blocks + old_count - removed, removed);
      set_size_(old_count - removed, get_flag_());
      bit_size_ = new_bits;
    }
    return make_block_iterator_(first);
  }

public:

  // ---------------------------------------------------------------------------
  // Conversions
  // ---------------------------------------------------------------------------

  template <class CharT = char, class Traits = std::char_traits<CharT>, class StrAlloc = std::allocator<CharT>>
  [[nodiscard]] constexpr auto to_string(CharT zero = CharT('0'), CharT one = CharT('1')) const
      -> std::basic_string<CharT, Traits, StrAlloc>
  {
    return as_const_view().template to_string<CharT, Traits, StrAlloc>(zero, one);
  }

  [[nodiscard]] constexpr unsigned long to_ulong() const { return as_const_view().to_ulong(); }
  [[nodiscard]] constexpr unsigned long long to_ullong() const { return as_const_view().to_ullong(); }

  // ---------------------------------------------------------------------------
  // Set Relations
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr bool is_subset_of(inlined_bitset const &other) const { return as_const_view().is_subset_of(other.as_const_view()); }
  [[nodiscard]] constexpr bool is_proper_subset_of(inlined_bitset const &other) const { return as_const_view().is_proper_subset_of(other.as_const_view()); }
  [[nodiscard]] constexpr bool intersects(inlined_bitset const &other) const { return as_const_view().intersects(other.as_const_view()); }

  // ---------------------------------------------------------------------------
  // Lookup
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr size_type find_first() const noexcept { return as_const_view().find_first(); }
  [[nodiscard]] constexpr size_type find_next(size_type prev) const noexcept { return as_const_view().find_next(prev); }
  [[nodiscard]] constexpr size_type find_last() const noexcept { return as_const_view().find_last(); }
  [[nodiscard]] constexpr size_type find_prev(size_type next) const noexcept { return as_const_view().find_prev(next); }
  [[nodiscard]] constexpr size_type find_first_zero() const noexcept { return as_const_view().find_first_zero(); }
  [[nodiscard]] constexpr size_type find_next_zero(size_type prev) const noexcept { return as_const_view().find_next_zero(prev); }
  [[nodiscard]] constexpr size_type find_last_zero() const noexcept { return as_const_view().find_last_zero(); }
  [[nodiscard]] constexpr size_type find_prev_zero(size_type next) const noexcept { return as_const_view().find_prev_zero(next); }

public:

  // ---------------------------------------------------------------------------
  // Operators
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr inlined_bitset operator~ () const
  {
    inlined_bitset result(*this);
    result.flip();
    return result;
  }

  [[nodiscard]] constexpr inlined_bitset operator<< (size_type n) const
  {
    inlined_bitset result(*this);
    result <<= n;
    return result;
  }

  [[nodiscard]] constexpr inlined_bitset operator>> (size_type n) const
  {
    inlined_bitset result(*this);
    result >>= n;
    return result;
  }

  constexpr inlined_bitset &operator<<= (size_type n)
  {
    if (empty() || n == 0) [[unlikely]] return *this;
    if (n >= bit_size_) {
      reset();
      return *this;
    }
    block_type *const blocks   = data();
    size_type const nblocks     = block_count();
    size_type const word_shift  = n / bits_per_block;
    size_type const bit_shift   = n % bits_per_block;
    if (word_shift != 0) {
      for (size_type i = nblocks; i-- > word_shift;) {
        blocks[i] = blocks[i - word_shift];
      }
      std::fill_n(blocks, word_shift, block_type { 0 });
    }
    if (bit_shift != 0) {
      for (size_type i = nblocks - 1; i > 0; --i) {
        blocks[i] = static_cast<block_type>((blocks[i] << bit_shift) | (blocks[i - 1] >> (bits_per_block - bit_shift)));
      }
      blocks[0] = static_cast<block_type>(blocks[0] << bit_shift);
    }
    // Left shift pushes ones into the tail padding.
    clear_tail_bits_(bit_size_);
    return *this;
  }

  constexpr inlined_bitset &operator>>= (size_type n)
  {
    if (empty() || n == 0) [[unlikely]] return *this;
    if (n >= bit_size_) {
      reset();
      return *this;
    }
    block_type *const blocks   = data();
    size_type const nblocks     = block_count();
    size_type const word_shift  = n / bits_per_block;
    size_type const bit_shift   = n % bits_per_block;
    if (bit_shift != 0) {
      for (size_type i = 0; i + 1 < nblocks; ++i) {
        blocks[i] = static_cast<block_type>((blocks[i] >> bit_shift) | (blocks[i + 1] << (bits_per_block - bit_shift)));
      }
      blocks[nblocks - 1] = static_cast<block_type>(blocks[nblocks - 1] >> bit_shift);
    }
    if (word_shift != 0) {
      for (size_type i = 0; i + word_shift < nblocks; ++i) {
        blocks[i] = blocks[i + word_shift];
      }
      std::fill_n(blocks + nblocks - word_shift, word_shift, block_type { 0 });
    }
    // Right shift only introduces zeros at the top: padding stays zero.
    return *this;
  }

  constexpr inlined_bitset &operator&= (inlined_bitset const &other)
  {
    if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
    block_type *const blocks    = data();
    block_type const *const rhs = other.data();
    size_type const n           = block_count();
    for (size_type i = 0; i < n; ++i) {
      blocks[i] = static_cast<block_type>(blocks[i] & rhs[i]);
    }
    return *this;
  }

  constexpr inlined_bitset &operator|= (inlined_bitset const &other)
  {
    if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
    block_type *const blocks    = data();
    block_type const *const rhs = other.data();
    size_type const n           = block_count();
    for (size_type i = 0; i < n; ++i) {
      blocks[i] = static_cast<block_type>(blocks[i] | rhs[i]);
    }
    return *this;
  }

  constexpr inlined_bitset &operator^= (inlined_bitset const &other)
  {
    if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
    block_type *const blocks    = data();
    block_type const *const rhs = other.data();
    size_type const n           = block_count();
    for (size_type i = 0; i < n; ++i) {
      blocks[i] = static_cast<block_type>(blocks[i] ^ rhs[i]);
    }
    return *this;
  }

  constexpr inlined_bitset &operator-= (inlined_bitset const &other)
  {
    if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
    block_type *const blocks    = data();
    block_type const *const rhs = other.data();
    size_type const n           = block_count();
    for (size_type i = 0; i < n; ++i) {
      blocks[i] = static_cast<block_type>(blocks[i] & static_cast<block_type>(~rhs[i]));
    }
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Swap and Equality
  // ---------------------------------------------------------------------------

  constexpr void swap(inlined_bitset &other) noexcept(noexcept(std::declval<base &>().swap(std::declval<base &>())))
  {
    base::swap(other);
    std::ranges::swap(bit_size_, other.bit_size_);
  }

  friend constexpr void swap(inlined_bitset &lhs, inlined_bitset &rhs) noexcept(noexcept(lhs.swap(rhs)))
  {
    lhs.swap(rhs);
  }

  friend constexpr bool operator== (inlined_bitset const &lhs, inlined_bitset const &rhs) noexcept
  {
    if (lhs.bit_size_ != rhs.bit_size_) return false;
    return lhs.storage_equal_(rhs);
  }

  [[nodiscard]] friend constexpr auto operator<=> (inlined_bitset const &lhs, inlined_bitset const &rhs)
  requires requires (value_type const &a, value_type const &b) { containers_detail::synth_three_way(a, b); }
  {
    return std::lexicographical_compare_three_way(lhs.begin(), lhs.end(), rhs.begin(), rhs.end(),
                                                  containers_detail::synth_three_way);
  }

public:
  /**
   * @brief Non-owning read-only view over a packed block array.
   *
   * It stores only what a query needs (block pointer, block count, bit count),
   * so the owning container delegates its whole const surface here and
   * `freeze()` materialises one over static storage.
   */
  class const_view
  {
  public:
    using block_type      = typename inlined_bitset::block_type;
    using value_type      = bool;
    using size_type       = typename inlined_bitset::size_type;
    using difference_type = typename inlined_bitset::difference_type;
    using reference       = bool; // read-only view: no bit proxy
    using const_reference = bool;
    using pointer         = block_type const *;
    using const_pointer   = block_type const *;

    using const_iterator         = typename inlined_bitset::const_iterator;
    using const_reverse_iterator = std::reverse_iterator<const_iterator>;
    using iterator               = const_iterator;
    using reverse_iterator       = const_reverse_iterator;

    using block_const_iterator         = block_type const *;
    using block_const_reverse_iterator = std::reverse_iterator<block_const_iterator>;
    using block_iterator               = block_const_iterator;
    using block_reverse_iterator       = block_const_reverse_iterator;

    static constexpr size_type bits_per_block = inlined_bitset::bits_per_block;
    static constexpr size_type npos           = inlined_bitset::npos;

    // -------------------------------------------------------------------------
    // Construction
    // -------------------------------------------------------------------------

    constexpr const_view() noexcept = default;

    constexpr const_view(const_pointer data_arg, size_type size_arg, size_type bit_size) noexcept
        : data_ { data_arg }
        , size_ { size_arg }
        , bit_size_ { bit_size }
    {
    }

    constexpr const_view(std::span<block_type const> rospan, size_type bit_size) noexcept
        : data_ { rospan.data() }
        , size_ { rospan.size() }
        , bit_size_ { bit_size }
    {
    }

    // -------------------------------------------------------------------------
    // Storage Access
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr const_pointer data() const noexcept { return data_; }
    [[nodiscard]] constexpr size_type block_count() const noexcept { return size_; }
    [[nodiscard]] constexpr size_type size() const noexcept { return bit_size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return bit_size_ == 0; }

    // -------------------------------------------------------------------------
    // Iterators
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr const_iterator begin() const noexcept { return inlined_bitset::make_const_iterator_(data_, size_type { 0 }); }
    [[nodiscard]] constexpr const_iterator end() const noexcept { return inlined_bitset::make_const_iterator_(data_, bit_size_); }
    [[nodiscard]] constexpr const_iterator cbegin() const noexcept { return begin(); }
    [[nodiscard]] constexpr const_iterator cend() const noexcept { return end(); }
    [[nodiscard]] constexpr const_reverse_iterator rbegin() const noexcept { return const_reverse_iterator(end()); }
    [[nodiscard]] constexpr const_reverse_iterator rend() const noexcept { return const_reverse_iterator(begin()); }
    [[nodiscard]] constexpr const_reverse_iterator crbegin() const noexcept { return rbegin(); }
    [[nodiscard]] constexpr const_reverse_iterator crend() const noexcept { return rend(); }

    // -------------------------------------------------------------------------
    // Block Iterators
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr block_const_iterator block_begin() const noexcept { return data_; }
    [[nodiscard]] constexpr block_const_iterator block_end() const noexcept { return data_ + size_; }
    [[nodiscard]] constexpr block_const_iterator block_cbegin() const noexcept { return block_begin(); }
    [[nodiscard]] constexpr block_const_iterator block_cend() const noexcept { return block_end(); }
    [[nodiscard]] constexpr block_const_reverse_iterator block_rbegin() const noexcept { return block_const_reverse_iterator(block_end()); }
    [[nodiscard]] constexpr block_const_reverse_iterator block_rend() const noexcept { return block_const_reverse_iterator(block_begin()); }
    [[nodiscard]] constexpr block_const_reverse_iterator block_crbegin() const noexcept { return block_rbegin(); }
    [[nodiscard]] constexpr block_const_reverse_iterator block_crend() const noexcept { return block_rend(); }

    // -------------------------------------------------------------------------
    // Element access
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr bool operator[] (size_type pos) const noexcept
    {
      size_type const block_index = pos / bits_per_block;
      size_type const bit_index   = pos % bits_per_block;
      return static_cast<bool>((data_[block_index] >> bit_index) & block_type { 1 });
    }

    [[nodiscard]] constexpr bool at(size_type pos) const
    {
      if (pos >= bit_size_) [[unlikely]] throw_out_of_range_();
      return (*this)[pos];
    }

    [[nodiscard]] constexpr bool front() const noexcept { return (data_[0] & block_type { 1 }) != 0; }
    [[nodiscard]] constexpr bool back() const noexcept { return (*this)[bit_size_ - 1]; }

    [[nodiscard]] constexpr bool test(size_type pos) const
    {
      if (pos >= bit_size_) [[unlikely]] throw_out_of_range_();
      return (*this)[pos];
    }

    // -------------------------------------------------------------------------
    // Observers
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr bool all() const noexcept { return all_blocks_(data_, bit_size_); }
    [[nodiscard]] constexpr bool any() const noexcept { return any_blocks_(data_, size_); }
    [[nodiscard]] constexpr bool none() const noexcept { return !any(); }
    [[nodiscard]] constexpr size_type count() const noexcept { return count_blocks_(data_, bit_size_); }

    // -------------------------------------------------------------------------
    // Lookup
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr size_type find_first() const noexcept
    {
      for (size_type i = 0; i < size_; ++i) {
        if (block_type const w = data_[i]; w != block_type { 0 }) {
          return i * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_next(size_type prev) const noexcept
    {
      if (prev == npos) [[unlikely]] return npos;
      size_type const from = prev + 1;
      if (from >= bit_size_) [[unlikely]] return npos;
      size_type const first = from / bits_per_block;
      size_type const shift = from % bits_per_block;
      if (block_type const w = static_cast<block_type>(data_[first] & static_cast<block_type>(static_cast<block_type>(~block_type { 0 }) << shift));
          w != block_type { 0 }) {
        return first * bits_per_block + static_cast<size_type>(std::countr_zero(w));
      }
      for (size_type i = first + 1; i < size_; ++i) {
        if (block_type const w = data_[i]; w != block_type { 0 }) {
          return i * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_last() const noexcept
    {
      for (size_type n = size_; n-- > 0;) {
        if (block_type const w = data_[n]; w != block_type { 0 }) {
          return n * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(w)));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_prev(size_type next) const noexcept
    {
      size_type const bound = next <= bit_size_ ? next : bit_size_;
      if (bound == 0) [[unlikely]] return npos;
      size_type const last = bound - 1;
      size_type const bl   = last / bits_per_block;
      size_type const keep = last - bl * bits_per_block + 1;
      block_type w         = data_[bl];
      if (keep != bits_per_block) {
        w = static_cast<block_type>(w & low_bits_mask_(keep));
      }
      if (w != block_type { 0 }) {
        return bl * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(w)));
      }
      for (size_type i = bl; i-- > 0;) {
        if (block_type const u = data_[i]; u != block_type { 0 }) {
          return i * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(u)));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_first_zero() const noexcept
    {
      size_type const full = bit_size_ / bits_per_block;
      for (size_type i = 0; i < full; ++i) {
        if (block_type const w = static_cast<block_type>(~data_[i]); w != block_type { 0 }) {
          return i * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      if (size_type const r = bit_size_ % bits_per_block; r != 0) {
        if (block_type const w = static_cast<block_type>(~data_[full] & low_bits_mask_(r)); w != block_type { 0 }) {
          return full * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_next_zero(size_type prev) const noexcept
    {
      if (prev == npos) [[unlikely]] return npos;
      size_type const from = prev + 1;
      if (from >= bit_size_) [[unlikely]] return npos;
      size_type const full  = bit_size_ / bits_per_block;
      size_type const first = from / bits_per_block;
      size_type const shift = from % bits_per_block;
      {
        block_type mask = static_cast<block_type>(static_cast<block_type>(~block_type { 0 }) << shift);
        if (first >= full) {
          mask = static_cast<block_type>(mask & low_bits_mask_(bit_size_ - full * bits_per_block));
        }
        if (block_type const w = static_cast<block_type>(~data_[first] & mask); w != block_type { 0 }) {
          return first * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      for (size_type i = first + 1; i < full; ++i) {
        if (block_type const w = static_cast<block_type>(~data_[i]); w != block_type { 0 }) {
          return i * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      if (size_type const r = bit_size_ % bits_per_block; r != 0 && first < full) {
        if (block_type const w = static_cast<block_type>(~data_[full] & low_bits_mask_(r)); w != block_type { 0 }) {
          return full * bits_per_block + static_cast<size_type>(std::countr_zero(w));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_last_zero() const noexcept
    {
      size_type const full = bit_size_ / bits_per_block;
      if (size_type const r = bit_size_ % bits_per_block; r != 0) {
        if (block_type const w = static_cast<block_type>(~data_[full] & low_bits_mask_(r)); w != block_type { 0 }) {
          return full * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(w)));
        }
      }
      for (size_type i = full; i-- > 0;) {
        if (block_type const w = static_cast<block_type>(~data_[i]); w != block_type { 0 }) {
          return i * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(w)));
        }
      }
      return npos;
    }

    [[nodiscard]] constexpr size_type find_prev_zero(size_type next) const noexcept
    {
      size_type const bound = next <= bit_size_ ? next : bit_size_;
      if (bound == 0) [[unlikely]] return npos;
      size_type const last = bound - 1;
      size_type const bl   = last / bits_per_block;
      size_type const keep = last - bl * bits_per_block + 1;
      block_type w         = static_cast<block_type>(~data_[bl]);
      if (keep != bits_per_block) {
        w = static_cast<block_type>(w & low_bits_mask_(keep));
      }
      if (w != block_type { 0 }) {
        return bl * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(w)));
      }
      for (size_type i = bl; i-- > 0;) {
        if (block_type const u = static_cast<block_type>(~data_[i]); u != block_type { 0 }) {
          return i * bits_per_block + (bits_per_block - 1 - static_cast<size_type>(std::countl_zero(u)));
        }
      }
      return npos;
    }

    // -------------------------------------------------------------------------
    // Conversions
    // -------------------------------------------------------------------------

    template <class CharT = char, class Traits = std::char_traits<CharT>, class StrAlloc = std::allocator<CharT>>
    [[nodiscard]] constexpr std::basic_string<CharT, Traits, StrAlloc> to_string(CharT zero = CharT('0'), CharT one = CharT('1')) const
    {
      size_type const len = bit_size_;
      std::basic_string<CharT, Traits, StrAlloc> str(static_cast<typename std::basic_string<CharT, Traits, StrAlloc>::size_type>(len), zero);
      for (size_type i = 0; i < size_; ++i) {
        if (block_type const w = data_[i]; w != block_type { 0 }) {
          block_type mask       = block_type { 1 };
          size_type const limit = (i == size_ - 1) ? len - i * bits_per_block : bits_per_block;
          for (size_type j = 0; j < limit; ++j) {
            if ((w & mask) != block_type { 0 }) {
              Traits::assign(str[len - (i * bits_per_block + j + 1)], one);
            }
            mask = static_cast<block_type>(mask << 1);
          }
        }
      }
      return str;
    }

    [[nodiscard]] constexpr unsigned long to_ulong() const
    {
      if (empty()) [[unlikely]] return 0;
      constexpr size_type width = static_cast<size_type>(std::numeric_limits<unsigned long>::digits);
      if (find_next(width - 1) != npos) [[unlikely]] throw_overflow_error_();
      unsigned long result        = 0;
      size_type const result_bits = (std::min)(width, bit_size_);
      for (size_type i = 0; i <= (result_bits - 1) / bits_per_block; ++i) {
        result |= static_cast<unsigned long>(data_[i]) << (i * bits_per_block);
      }
      return result;
    }

    [[nodiscard]] constexpr unsigned long long to_ullong() const
    {
      if (empty()) [[unlikely]] return 0;
      constexpr size_type width = static_cast<size_type>(std::numeric_limits<unsigned long long>::digits);
      if (find_next(width - 1) != npos) [[unlikely]] throw_overflow_error_();
      unsigned long long result   = 0;
      size_type const result_bits = (std::min)(width, bit_size_);
      for (size_type i = 0; i <= (result_bits - 1) / bits_per_block; ++i) {
        result |= static_cast<unsigned long long>(data_[i]) << (i * bits_per_block);
      }
      return result;
    }

    // -------------------------------------------------------------------------
    // Set Relations
    // -------------------------------------------------------------------------

    [[nodiscard]] constexpr bool is_subset_of(const_view const &other) const
    {
      if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
      for (size_type i = 0; i < size_; ++i) {
        if ((data_[i] & static_cast<block_type>(~other.data_[i])) != block_type { 0 }) return false;
      }
      return true;
    }

    [[nodiscard]] constexpr bool is_proper_subset_of(const_view const &other) const
    {
      if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
      block_type missing {};
      for (size_type i = 0; i < size_; ++i) {
        block_type const a = data_[i];
        block_type const b = other.data_[i];
        if ((a & static_cast<block_type>(~b)) != block_type { 0 }) return false;
        missing |= static_cast<block_type>(~a) & b;
      }
      return missing != block_type { 0 };
    }

    [[nodiscard]] constexpr bool intersects(const_view const &other) const
    {
      if (bit_size_ != other.bit_size_) [[unlikely]] throw_size_mismatch_();
      for (size_type i = 0; i < size_; ++i) {
        if ((data_[i] & other.data_[i]) != block_type { 0 }) return true;
      }
      return false;
    }

  private:
    const_pointer data_ = nullptr;
    size_type size_     = 0;
    size_type bit_size_ = 0;
  };

  // ---------------------------------------------------------------------------
  // Views
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr const_view as_const_view() const noexcept
  {
    return const_view { data(), block_count(), bit_size_ };
  }

#if defined(__cpp_lib_define_static)
  /** @brief Returns a view over the blocks copied into static storage. */
  [[nodiscard]] static consteval const_view freeze(inlined_bitset const &src)
  {
    static_assert(std::is_structural_v<block_type>,
                  "inlined_bitset freeze(): block_type must be a structural type (P3491 std::define_static_array)");
    auto const baked = std::define_static_array(std::span<block_type const>(src.data(), src.data() + src.block_count()));
    return const_view { baked, src.size() };
  }
#endif

private:
  [[noreturn]] static void throw_overflow_error_() { containers_detail::throw_overflow_error("overflow in arithmetic type."); }
  [[noreturn]] static void throw_out_of_range_() { containers_detail::throw_out_of_range("invalid bitset position"); }
  [[noreturn]] static void throw_invalid_argument_() { containers_detail::throw_invalid_argument("invalid bitset char"); }
  [[noreturn]] static void throw_size_mismatch_() { containers_detail::throw_invalid_argument("bitset size mismatch"); }

private:
  size_type bit_size_ {};
};

// ---------------------------------------------------------------------------
// Non-member functions: operations
// ---------------------------------------------------------------------------

template <std::unsigned_integral Block, std::size_t N, class Allocator>
[[nodiscard]] constexpr inlined_bitset<Block, N, Allocator> operator& (inlined_bitset<Block, N, Allocator> const &lhs,
                                                                       inlined_bitset<Block, N, Allocator> const &rhs)
{
  inlined_bitset<Block, N, Allocator> result(lhs);
  result &= rhs;
  return result;
}

template <std::unsigned_integral Block, std::size_t N, class Allocator>
[[nodiscard]] constexpr inlined_bitset<Block, N, Allocator> operator| (inlined_bitset<Block, N, Allocator> const &lhs,
                                                                       inlined_bitset<Block, N, Allocator> const &rhs)
{
  inlined_bitset<Block, N, Allocator> result(lhs);
  result |= rhs;
  return result;
}

template <std::unsigned_integral Block, std::size_t N, class Allocator>
[[nodiscard]] constexpr inlined_bitset<Block, N, Allocator> operator^ (inlined_bitset<Block, N, Allocator> const &lhs,
                                                                       inlined_bitset<Block, N, Allocator> const &rhs)
{
  inlined_bitset<Block, N, Allocator> result(lhs);
  result ^= rhs;
  return result;
}

template <std::unsigned_integral Block, std::size_t N, class Allocator>
[[nodiscard]] constexpr inlined_bitset<Block, N, Allocator> operator- (inlined_bitset<Block, N, Allocator> const &lhs,
                                                                       inlined_bitset<Block, N, Allocator> const &rhs)
{
  inlined_bitset<Block, N, Allocator> result(lhs);
  result -= rhs;
  return result;
}

template <class CharT, class Traits, std::unsigned_integral Block, std::size_t N, class Allocator>
std::basic_ostream<CharT, Traits> &operator<< (std::basic_ostream<CharT, Traits> &os, inlined_bitset<Block, N, Allocator> const &bitset)
{
  std::ctype<CharT> const &ct = std::use_facet<std::ctype<CharT>>(os.getloc());
  CharT const zero            = ct.widen('0');
  CharT const one             = ct.widen('1');

  auto const str = bitset.template to_string<CharT, Traits>(zero, one);
  return os << str;
}

template <class CharT, class Traits, std::unsigned_integral Block, std::size_t N, class Allocator>
std::basic_istream<CharT, Traits> &operator>> (std::basic_istream<CharT, Traits> &is, inlined_bitset<Block, N, Allocator> &bitset)
{
  using istream_type = std::basic_istream<CharT, Traits>;

  typename istream_type::sentry const ok(is);
  if (!ok) return is;

  typename istream_type::iostate state = istream_type::goodbit;
  try {
    std::ctype<CharT> const &ct = std::use_facet<std::ctype<CharT>>(is.getloc());
    CharT const zero            = ct.widen('0');
    CharT const one             = ct.widen('1');

    std::basic_string<CharT, Traits> str;
    auto *const buf                = is.rdbuf();
    typename Traits::int_type meta = buf->sgetc();
    for (;;) {
      if (Traits::eq_int_type(Traits::eof(), meta)) {
        state |= istream_type::eofbit;
        break;
      }
      CharT const ch = Traits::to_char_type(meta);
      if (ch != zero && ch != one) {
        break;
      }
      str.push_back(ch);
      meta = buf->snextc();
    }

    if (str.empty()) {
      state |= istream_type::failbit;
      bitset.clear();
    } else {
      bitset = inlined_bitset<Block, N, Allocator> { str, 0, str.size(), zero, one, bitset.get_allocator() };
    }
  } catch (...) {
    state |= istream_type::badbit;
  }

  is.setstate(state);
  return is;
}

} // namespace stdex

// -----------------------------------------------------------------------------
// PMR aliases
// -----------------------------------------------------------------------------

#include <memory_resource>

namespace stdex::pmr
{
/** @brief `inlined_bitset` using `std::pmr::polymorphic_allocator`. */
template <std::unsigned_integral Block = std::uint64_t, std::size_t N = 0>
using inlined_bitset = stdex::inlined_bitset<Block, N, std::pmr::polymorphic_allocator<Block>>;
} // namespace stdex::pmr

#if defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L
#  include <format>

// -----------------------------------------------------------------------------
// std::formatter Specialization
// -----------------------------------------------------------------------------

namespace std
{
template <class Block, std::size_t N, class Allocator>
inline constexpr range_format format_kind<stdex::inlined_bitset<Block, N, Allocator>> = range_format::sequence;

/**
 * @brief Formatter for the mutable bit proxy.
 *
 * The standard range formatter checks `formattable<range_reference_t<R>>`, so
 * the proxy needs its own formatter.
 */
template <class Block, class CharT>
requires std::same_as<CharT, char> || std::same_as<CharT, wchar_t>
struct formatter<stdex::bitset_detail::bit_reference<Block>, CharT>
{
  template <class ParseContext>
  constexpr typename ParseContext::iterator parse(ParseContext &context)
  {
    return underlying_.parse(context);
  }

  template <class FormatContext>
  typename FormatContext::iterator format(stdex::bitset_detail::bit_reference<Block> const &value,
                                          FormatContext &context) const
  {
    return underlying_.format(static_cast<bool>(value), context);
  }

private:
  formatter<bool, CharT> underlying_;
};
} // namespace std

#endif // defined(__cpp_lib_format) && __cpp_lib_format >= 202110L && defined(__cpp_lib_format_ranges) && __cpp_lib_format_ranges >= 202207L

#pragma pop_macro("STDEX_MSVC_RT_INSTRUCTION_SET_ARCHITECTURE_DISPATCH")
