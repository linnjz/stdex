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

#ifndef STDEX_ENUMS_NAME_MODE
#  define STDEX_ENUMS_NAME_MODE 0
#endif

#if STDEX_ENUMS_NAME_MODE < 0 || STDEX_ENUMS_NAME_MODE > 2
#  error "STDEX_ENUMS_NAME_MODE must be 0, 1, or 2"
#endif

#include <algorithm>        // std::sort
#include <array>            // std::array
#include <bit>              // std::has_single_bit, std::popcount
#include <cassert>          // assert
#include <concepts>         // std::assignable_from, std::invocable
#include <cstddef>          // std::ptrdiff_t, std::size_t
#include <cstdint>          // std::uint32_t
#include <cstdlib>          // std::abort
#include <format>           // std::formatter
#include <functional>       // std::equal_to, std::invoke
#include <initializer_list> // std::initializer_list
#include <ios>              // std::ios_base, std::streamsize
#include <istream>          // std::basic_istream
#include <meta>             // std::define_static_*, std::meta::*
#include <ostream>          // std::basic_ostream
#include <ranges>           // std::views::filter, std::views::iota
#include <string>           // std::basic_string, std::string, std::to_string
#include <string_view>      // std::string_view
#include <type_traits>      // std::*_t, std::is_*
#include <utility>          // std::forward, std::move, std::to_underlying

#if STDEX_ENUMS_NAME_MODE != 0
#  include <span>   // std::span
#  include <vector> // std::vector
#endif

#include "fixed_string.hpp"
#include "optional.hpp"

namespace stdex
{

// -----------------------------------------------------------------------------
// Enumeration concepts
// -----------------------------------------------------------------------------

template <class E>
concept enumeration = std::is_enum_v<E>;

template <class E>
concept scoped_enumeration = std::is_scoped_enum_v<E>;

template <class E>
concept unscoped_enumeration = std::is_enum_v<E> && !std::is_scoped_enum_v<E>;

template <class E>
concept underlying_signed_enumeration = std::is_enum_v<E> && std::is_signed_v<std::underlying_type_t<E>>;

template <class E>
concept underlying_unsigned_enumeration = std::is_enum_v<E> && std::is_unsigned_v<std::underlying_type_t<E>>;

namespace enums
{

// -----------------------------------------------------------------------------
// Reflected metadata
// -----------------------------------------------------------------------------

/** @brief One reflected enumerator together with its unqualified name. */
template <enumeration E>
struct entry
{
  E value;               ///< Enumerator value.
  std::string_view name; ///< Unqualified name in static storage.
};

namespace detail
{
/// @brief Maps an enum's underlying type to an unsigned type of the same
/// width.
///
/// `std::make_unsigned_t` is ill-formed for bool, but bool is a valid enum
/// underlying type. `unsigned char` covers the same value range, which is all
/// the offset and flag arithmetic below needs.
template <class T>
struct unsigned_underlying
{
  using type = std::make_unsigned_t<T>;
};

template <>
struct unsigned_underlying<bool>
{
  using type = unsigned char;
};

template <class T>
[[nodiscard]] std::string integral_to_string(T value)
{
  static_assert(std::is_integral_v<T>);
  if constexpr (std::is_signed_v<T>) {
    return std::to_string(static_cast<long long>(value));
  } else {
    return std::to_string(static_cast<unsigned long long>(value));
  }
}

template <class Traits, class T>
void write_integral(std::basic_ostream<char, Traits> &os, T value)
{
  static_assert(std::is_integral_v<T>);
  if constexpr (std::is_signed_v<T>) {
    os << static_cast<long long>(value);
  } else {
    os << static_cast<unsigned long long>(value);
  }
}

[[nodiscard]] constexpr char ascii_to_lower(char c) noexcept
{
  return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

struct case_insensitive_equal
{
  [[nodiscard]] constexpr bool operator() (std::string_view lhs, std::string_view rhs) const noexcept
  {
    if (lhs.size() != rhs.size()) return false;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
      if (ascii_to_lower(lhs[i]) != ascii_to_lower(rhs[i])) return false;
    }
    return true;
  }
};

#if STDEX_ENUMS_NAME_MODE != 0
namespace qualified
{
/// @brief Joined scope chain and the offsets that address every requested
///        name depth within one stored full name.
///
/// `prefix` is build-time state: the final metadata keeps only the full-name
/// blob, whose entries already begin with this prefix.
struct scope_info
{
  std::string prefix; ///< Outer-to-inner segments joined by `"::"`.

  ///< Suffix start for each scope depth.
  ///< `offsets[d]` starts the suffix with `d` trailing scopes; `offsets[0]` is
  ///< the enumerator name itself.
  std::vector<std::size_t> offsets;

  std::size_t depth = 0; ///< Number of scope segments in `prefix`.
};

/// @brief Truncates at the first template `[with ...]` note and rewrites libstdc++/libc++
///         inline namespaces (`std::__cxx11::`, `std::__1::`) to `std::`.
///
/// @param text Diagnostic spelling to normalize.
/// @return Normalized spelling.
///
/// @todo Adapt to GCC, Clang, and MSVC. The `[with ...]` suffix and the
///       `std::__cxx11::` / `std::__1::` spellings are library- and
///       compiler-specific. As of GCC 16.2, only the upstream nightly reflection
///       implementation is supported.
consteval std::string normalize(std::string_view text)
{
  if (auto const pos = text.find(" [with "); pos != std::string_view::npos) {
    text = text.substr(0, pos);
  }

  std::string result;
  result.reserve(text.size());
  while (!text.empty()) {
    if (text.starts_with("std::__cxx11::")) {
      result += "std::";
      text.remove_prefix(14);
    } else if (text.starts_with("std::__1::")) {
      result += "std::";
      text.remove_prefix(10);
    } else {
      result += text.front();
      text.remove_prefix(1);
    }
  }
  return result;
}

/// @brief Tests whether a diagnostic spelling denotes a lambda closure or its
///        call operator.
///
/// @param spelling Diagnostic spelling to inspect.
/// @return True when the spelling contains `<lambda` or `lambda at`.
///
/// @todo Adapt to GCC, Clang, and MSVC. `<lambda` and `lambda at` are GCC and
///       Clang diagnostic spellings; MSVC uses a different form. As of GCC 16.2,
///       only the upstream nightly reflection implementation is supported.
consteval bool is_lambda_spelling(std::string_view spelling)
{
  return spelling.find("<lambda") != std::string_view::npos ||
         spelling.find("lambda at") != std::string_view::npos;
}

/// @brief Builds a structural `return name(args) cv ref noexcept` segment for
///        a named function.
///
/// @param entity Function or function-template specialization to describe.
/// @return Segment; constructors and destructors use their display spelling.
///
/// @todo Adapt to GCC, Clang, and MSVC. Function signatures are reconstructed
///       from display strings, which differ across compilers in calling
///       conventions, elaborated type keywords, template arguments, and
///       constructor/destructor spelling. As of GCC 16.2, only the upstream nightly
///       reflection implementation is supported.
consteval std::string function_segment(std::meta::info entity)
{
  if (std::meta::is_constructor(entity) || std::meta::is_destructor(entity)) {
    return normalize(std::meta::display_string_of(entity));
  }

  std::string result = normalize(std::meta::display_string_of(std::meta::return_type_of(entity)));
  result += ' ';
  result += std::meta::identifier_of(entity);
  result += '(';

  bool first = true;
  for (auto parameter : std::meta::parameters_of(entity)) {
    if (!first) result += ", ";
    first = false;
    result += normalize(std::meta::display_string_of(std::meta::type_of(parameter)));
  }
  if (std::meta::is_vararg_function(entity)) {
    if (!first) result += ", ";
    result += "...";
  }
  result += ')';

  if (std::meta::is_const(entity)) result += " const";
  if (std::meta::is_volatile(entity)) result += " volatile";
  if (std::meta::is_lvalue_reference_qualified(entity))
    result += " &";
  else if (std::meta::is_rvalue_reference_qualified(entity))
    result += " &&";
  if (std::meta::is_noexcept(entity)) result += " noexcept";
  return result;
}

/// @brief Builds a `name<arg, ...>` segment for a template specialization.
///
/// @param entity Specialization on the parent chain.
/// @return Segment with each template argument normalized.
///
/// @todo Adapt to GCC, Clang, and MSVC. Template-argument display strings and
///       the reflection queries for alias and member templates differ across
///       implementations. As of GCC 16.2, only the upstream nightly reflection
///       implementation is supported.
consteval std::string template_segment(std::meta::info entity)
{
  auto const template_entity = std::meta::template_of(entity);
  std::string result         = std::meta::has_identifier(template_entity)
                                 ? std::string(std::meta::identifier_of(template_entity))
                                 : normalize(std::meta::display_string_of(entity));
  result += '<';

  bool first = true;
  for (auto argument : std::meta::template_arguments_of(entity)) {
    if (!first) result += ", ";
    first = false;
    result += normalize(std::meta::display_string_of(argument));
  }
  result += '>';
  return result;
}

#if STDEX_ENUMS_NAME_MODE == 2
/// @brief Returns the mode 2 canonical segment for one entity on the parent
///        chain.
///
/// @param entity Namespace, type, function, or other reflected entity.
/// @return Identifier or structured segment; anonymous scopes/types use
///         `{...-anonymous}` placeholders, lambda call operators are skipped,
///         and other entities use their normalized display spelling.
///
/// @todo Adapt to GCC, Clang, and MSVC. The lambda and anonymous-class
///       branches rely on GCC 16.2 reflection behavior and diagnostic spellings,
///       including the struct/class discriminator. As of GCC 16.2, only the upstream
///       nightly reflection implementation is supported. Owner: LinnJz.
///       Tracking: P2996.
consteval std::string canonical_segment(std::meta::info entity)
{
  if (std::meta::is_namespace(entity)) {
    if (!std::meta::has_parent(entity)) return {};
    return std::meta::has_identifier(entity)
             ? std::string(std::meta::identifier_of(entity))
             : std::string("{namespace-anonymous}");
  }

  if (std::meta::is_function(entity)) {
    // GCC 16.2 exposes the lambda call operator as an unidentified function
    // and its closure type as an unidentified class. Keeping only the
    // closure yields one segment per lambda without merging nested lambdas.
    if (!std::meta::has_identifier(entity)) {
      auto const spelling = std::meta::display_string_of(entity);
      if (is_lambda_spelling(spelling)) return {};
      return normalize(spelling);
    }
    return function_segment(entity);
  }

  if (!std::meta::is_type(entity)) {
    return normalize(std::meta::display_string_of(entity));
  }

  if (std::meta::is_enum_type(entity)) {
    return std::meta::has_identifier(entity)
             ? std::string(std::meta::identifier_of(entity))
             : std::string("{enum-anonymous}");
  }

  if (std::meta::is_union_type(entity)) {
    if (std::meta::has_template_arguments(entity)) return template_segment(entity);
    return std::meta::has_identifier(entity)
             ? std::string(std::meta::identifier_of(entity))
             : std::string("{union-anonymous}");
  }

  if (std::meta::is_class_type(entity)) {
    if (!std::meta::has_identifier(entity)) {
      auto const spelling = std::meta::display_string_of(entity);
      if (is_lambda_spelling(spelling)) return "{lambda-anonymous}";

      if (!std::meta::has_template_arguments(entity)) {
        // Reflection cannot observe the struct/class keyword; the diagnostic
        // spelling is the only available discriminator.
        return spelling.find("struct") != std::string_view::npos
                 ? "{struct-anonymous}"
                 : "{class-anonymous}";
      }
      return template_segment(entity);
    }

    if (std::meta::has_template_arguments(entity)) {
      return template_segment(entity);
    }
    return std::string(std::meta::identifier_of(entity));
  }

  return normalize(std::meta::display_string_of(entity));
}

#else
/// @brief Returns the final `::` component of a diagnostic spelling.
///
/// Diagnostic spellings already contain the enclosing path; only the final
/// component belongs in a joined scope chain.
///
/// @param spelling Full diagnostic spelling.
/// @return View into `spelling` after the last `::`, or all of it when no
///         separator exists.
///
/// @todo Adapt to GCC, Clang, and MSVC. Splitting on the last `::` assumes the
///       compiler's diagnostic spelling; MSVC and template arguments may require a
///       dedicated parser. As of GCC 16.2, only the upstream nightly reflection
///       implementation is supported.
consteval std::string_view last_display_segment(std::string_view spelling) noexcept
{
  auto const separator = spelling.rfind("::");
  return separator == std::string_view::npos ? spelling : spelling.substr(separator + 2);
}

/// @brief Returns the mode 1 segment for one entity on the parent chain.
///
/// @param entity Namespace, type, function, or other reflected entity.
/// @return Identifier or structured segment; anonymous scopes and types use
///         the last display component, lambda call operators are skipped, and other
///         anonymous functions and non-type entities use their normalized display
///         spelling.
///
/// @todo Adapt to GCC, Clang, and MSVC. This mode-1 path parses compiler
///       diagnostic spellings for anonymous scopes/types and lambdas. As of GCC
///       16.2, only the upstream nightly reflection implementation is supported.
consteval std::string display_segment(std::meta::info entity)
{
  if (std::meta::is_namespace(entity)) {
    if (!std::meta::has_parent(entity)) return {};
    return std::meta::has_identifier(entity)
             ? std::string(std::meta::identifier_of(entity))
             : std::string(last_display_segment(std::meta::display_string_of(entity)));
  }

  if (std::meta::is_function(entity)) {
    if (!std::meta::has_identifier(entity)) {
      auto const spelling = std::meta::display_string_of(entity);
      if (is_lambda_spelling(spelling)) return {};
      return normalize(spelling);
    }
    return function_segment(entity);
  }

  if (!std::meta::is_type(entity)) {
    return normalize(std::meta::display_string_of(entity));
  }

  if (std::meta::is_enum_type(entity) || std::meta::is_union_type(entity) ||
      std::meta::is_class_type(entity)) {
    if (!std::meta::has_identifier(entity)) {
      auto const spelling = std::meta::display_string_of(entity);
      if (std::meta::is_class_type(entity) && is_lambda_spelling(spelling)) {
        return std::string(last_display_segment(spelling));
      }
      if (std::meta::has_template_arguments(entity)) return template_segment(entity);
      return std::string(last_display_segment(spelling));
    }

    if (std::meta::has_template_arguments(entity)) {
      return template_segment(entity);
    }
    return std::string(std::meta::identifier_of(entity));
  }

  return normalize(std::meta::display_string_of(entity));
}

#endif // STDEX_ENUMS_NAME_MODE == 2

/// @brief Walks `E`'s parent chain once and builds the joined scope prefix plus
///        the per-depth suffix offsets.
///
/// @tparam E Enum type whose declaration context is described.
/// @return Scope info where `offsets[0]` is the unqualified-name offset and
///         `offsets[depth]` is zero.
///
/// @todo Adapt to GCC, Clang, and MSVC. Parent-chain termination and the
///       representation of global, anonymous, and local scopes differ across
///       implementations; the reflection facilities used by this path are also
///       compiler-specific. As of GCC 16.2, only the upstream nightly reflection
///       implementation is supported.
template <enumeration E>
consteval scope_info make_scope_info()
{
  std::vector<std::string> segments;
  segments.reserve(8);

  std::size_t total = 0;
  for (auto entity = ^^E;; entity = std::meta::parent_of(entity)) {
    if (!(std::meta::is_namespace(entity) && !std::meta::has_parent(entity))) {
#if STDEX_ENUMS_NAME_MODE == 2
      auto segment = canonical_segment(entity);
#else
      auto segment = display_segment(entity);
#endif
      if (!segment.empty()) {
        total += segment.size();
        segments.push_back(std::move(segment));
      }
    }
    if (!std::meta::has_parent(entity)) break;
  }

  scope_info info;
  info.depth = segments.size();
  info.offsets.resize(info.depth + 1);
  if (info.depth > 1) total += 2 * (info.depth - 1);
  info.prefix.reserve(total);

  for (std::size_t i = 0; i < info.depth; ++i) {
    info.offsets[info.depth - i] = info.prefix.size();
    info.prefix += segments[info.depth - 1 - i];
    if (i + 1 < info.depth) info.prefix += "::";
  }
  info.offsets[0] = info.prefix.size() + 2;
  return info;
}
} // namespace qualified
#endif
} // namespace detail

/**
 * @brief ASCII-only case-insensitive name matcher for `from_string` and `contains`.
 */
inline constexpr detail::case_insensitive_equal case_insensitive {};

/**
 * @brief Reflected metadata for an enum type `E`.
 *
 * @details
 * All metadata is computed once by a `consteval` lambda and stored in
 * `static constexpr` arrays, so every accessor is constant-evaluable and
 * allocation-free. `values` keeps declaration order; `min` and `max` compare
 * the underlying integers, while `front` and `back` follow declaration order.
 *
 * @tparam E The enum type to reflect.
 */
template <enumeration E>
struct traits
{
  using enum_type       = E;
  using underlying_type = std::underlying_type_t<E>;
  using unsigned_type   = typename detail::unsigned_underlying<underlying_type>::type;

private:
  /// Reflected enumerators in declaration order.
  static constexpr auto enumerators_ = std::define_static_array(std::meta::enumerators_of(^^E));

public:
  /// Number of reflected enumerators.
  static constexpr std::size_t count = enumerators_.size();

private:
  /// Derived metadata, computed once during constant evaluation.
  static constexpr auto data_ = [] consteval noexcept {
    struct data_type
    {
      std::array<E, count> values {};  ///< Values in declaration order.

      ///< Stored name views: unqualified in mode 0; full names including the
      ///< scope chain in modes 1 and 2. Use `name(i)` for the unqualified view.
      std::array<std::string_view, count> names {};

      ///< Declaration-order indices of single-bit enumerators; only the first
      ///< `single_bit_count` entries are meaningful.
      std::array<std::size_t, count> single_bit_indices {};

      std::size_t single_bit_count = 0;  ///< Single-bit values seen so far.
#if STDEX_ENUMS_NAME_MODE != 0
      std::span<std::size_t const> scope_offsets {};  ///< Offsets per depth.
      std::size_t scope_depth        = 0;  ///< Scope segments in the name.
      std::size_t unqualified_offset = 0;  ///< Offset of the unqualified name.
#endif
      E min {};  ///< Smallest value; `E{}` when empty.
      E max {};  ///< Largest value; `E{}` when empty.
      E front {};  ///< First in declaration order.
      E back {};  ///< Last in declaration order.
      unsigned_type bitmask {};  ///< OR of every reflected enumerator.
      bool has_duplicates = false;  ///< Two enumerators share a value.
      bool has_zero       = false;  ///< Zero is one of the enumerators.
      bool is_contiguous  = false;  ///< Unique consecutive range; non-empty.
      bool is_flags       = false;  ///< Single-bit basis spans every value.
    } d;

    unsigned_type single_bit_mask {};

#if STDEX_ENUMS_NAME_MODE != 0
    auto const scope = [] consteval -> detail::qualified::scope_info {
      if constexpr (count > 0) {
        return detail::qualified::make_scope_info<E>();
      } else {
        return {};
      }
    }();
    std::size_t const unqualified_offset = scope.prefix.size() + 2;
    [[maybe_unused]] std::size_t blob_size = count * unqualified_offset;
#endif

    template for (constexpr auto I : std::views::iota(0zu, count))
    {
      constexpr E value = std::meta::extract<E>(enumerators_[I]);

      d.values[I] = value;
#if STDEX_ENUMS_NAME_MODE == 0
      d.names[I] = std::meta::identifier_of(enumerators_[I]);
#endif

      auto const bits = static_cast<unsigned_type>(std::to_underlying(value));
      d.bitmask |= bits;
      d.has_zero = d.has_zero || bits == unsigned_type { 0 };
      if (std::has_single_bit(bits)) {
        single_bit_mask |= bits;
        d.single_bit_indices[d.single_bit_count++] = I;
      }

      if constexpr (I == 0) {
        d.min = d.max = value;
      } else {
        auto const raw = std::to_underlying(value);
        if (raw < std::to_underlying(d.min)) d.min = value;
        if (raw > std::to_underlying(d.max)) d.max = value;
      }

      // The declaration-order array is already populated up to I; a linear
      // scan avoids a second pass over the reflected enumerators.
      for (std::size_t J = 0; J < I; ++J) {
        if (d.values[J] == value) {
          d.has_duplicates = true;
          break;
        }
      }

#if STDEX_ENUMS_NAME_MODE != 0
      blob_size += std::meta::identifier_of(enumerators_[I]).size();
#endif
    }

#if STDEX_ENUMS_NAME_MODE != 0
    if constexpr (count > 0) {
      std::string blob;
      blob.reserve(blob_size);

      template for (constexpr auto I : std::views::iota(0zu, count))
      {
        blob += scope.prefix;
        blob += "::";
        blob += std::meta::identifier_of(enumerators_[I]);
      }

      char const *base = std::define_static_string(blob);

      // Every full name is contiguous; a running offset keeps the view
      // construction allocation-free without a per-enumerator offset array.
      std::size_t offset = 0;
      template for (constexpr auto I : std::views::iota(0zu, count))
      {
        constexpr auto identifier = std::meta::identifier_of(enumerators_[I]);
        d.names[I]                = std::string_view {
          base + offset,
          unqualified_offset + identifier.size()
        };
        offset += unqualified_offset + identifier.size();
      }

      d.unqualified_offset = unqualified_offset;
      d.scope_depth        = scope.depth;

      auto const &static_offsets = std::define_static_array(scope.offsets);
      d.scope_offsets            = std::span<std::size_t const> {
        static_offsets.data(), static_offsets.size()
      };
    }
#endif

    if constexpr (count > 0) {
      d.front = d.values.front();
      d.back  = d.values.back();

      // Work in the unsigned counterpart so the difference is well-defined
      // for signed underlying types as well; the arithmetic is modulo 2^N,
      // which preserves the exact distance for min <= max.
      auto const lo = static_cast<unsigned_type>(std::to_underlying(d.min));
      auto const hi = static_cast<unsigned_type>(std::to_underlying(d.max));

      d.is_contiguous = !d.has_duplicates &&
                        static_cast<unsigned_type>((hi - lo) + unsigned_type { 1 }) == static_cast<unsigned_type>(count);

      // A flag enum needs a non-empty basis of single-bit enumerators; any
      // other enumerator must be exactly a combination of that basis. This
      // accepts common `all = read | write | exec` aliases while rejecting
      // arbitrary sparse values such as `{2, 3}` where bit 0 has no name.
      // d.bitmask already ORs every enumerator, so one mask test replaces the
      // former second pass over d.values.
      d.is_flags = !d.has_duplicates && single_bit_mask != unsigned_type { 0 } &&
                   (d.bitmask & static_cast<unsigned_type>(~single_bit_mask)) == unsigned_type { 0 };
    }

    return d;
  }();

public:
  static constexpr bool has_zero = data_.has_zero;
  static constexpr bool has_duplicates = data_.has_duplicates;
  static constexpr bool is_contiguous = data_.is_contiguous;
  static constexpr bool is_flags = data_.is_flags;

  static constexpr E min = data_.min;
  static constexpr E max = data_.max;
  static constexpr E front = data_.front;
  static constexpr E back = data_.back;

  static constexpr unsigned_type bitmask = data_.bitmask;

  static constexpr std::size_t single_bit_count = data_.single_bit_count;

  static constexpr auto const values = data_.values;
  static constexpr auto const names = data_.names;
  static constexpr auto const single_bit_indices = data_.single_bit_indices;

  [[nodiscard]] static constexpr std::string_view name(std::size_t i) noexcept
  {
#if STDEX_ENUMS_NAME_MODE == 0
    return names[i];
#else
    return { names[i].data() + data_.unqualified_offset, names[i].size() - data_.unqualified_offset };
#endif
  }

  /**
   * @brief Full name truncated to the last depth scope segments; depth is
   *        clamped.
   *
   * In mode 0 this returns `name(i)` because no qualified names are stored.
   *
   * @param i Declaration-order enumerator index.
   * @param depth Number of scope segments to keep.
   */
  [[nodiscard]] static constexpr std::string_view qualified_name(std::size_t i, std::size_t depth) noexcept
  {
#if STDEX_ENUMS_NAME_MODE == 0
    (void) depth;
    return name(i);
#else
    auto const clamped = depth < data_.scope_depth ? depth : data_.scope_depth;
    auto const offset  = data_.scope_offsets[clamped];
    return { names[i].data() + offset, names[i].size() - offset };
#endif
  }
};

/** @brief Per-enum flag basis test used by `flag_enumeration`. */
template <enumeration E>
inline constexpr bool is_flag_enum_v = traits<E>::is_flags;

/** @brief Enumeration whose reflected values form a flag bit basis. */
template <class E>
concept flag_enumeration = enumeration<E> && is_flag_enum_v<E>;

// -----------------------------------------------------------------------------
// Flag sets
// -----------------------------------------------------------------------------

/**
 * @brief Type-safe bit set over a reflected flag enum.
 *
 * @details
 * The value type is distinct from `E`, so `read | write` cannot silently
 * become an unrelated integer. Storage is the unsigned counterpart of the
 * enum's underlying type (`unsigned char` for `bool`): the width is never
 * reduced to `int`, and every operation stays well-defined for signed
 * underlying types.
 *
 * Unknown bits are preserved by `from_underlying` and `from_bits` so values
 * arriving from serialization can be checked with `valid()` instead of being
 * truncated.
 *
 * @tparam E Flag enum type; every value must be a combination of single-bit
 *         enumerators.
 */
template <flag_enumeration E>
class flags
{
public:
  using enum_type       = E;
  using underlying_type = std::underlying_type_t<E>;
  using unsigned_type   = typename detail::unsigned_underlying<underlying_type>::type;

  // ---------------------------------------------------------------------------
  // Construction
  // ---------------------------------------------------------------------------

  constexpr flags() noexcept = default;

  /**
   * @brief Implicit conversion from the enum type.
   *
   * Intentionally implicit to keep QFlags-style construction and compound
   * assignment terse; the destination type is still `flags<E>`, never `E`.
   */
  constexpr flags(E value) noexcept
      : bits_ { static_cast<unsigned_type>(std::to_underlying(value)) }
  {
  }

  constexpr flags(std::initializer_list<E> values) noexcept
  {
    for (auto const value : values) {
      bits_ |= static_cast<unsigned_type>(std::to_underlying(value));
    }
  }

  [[nodiscard]] static constexpr flags none() noexcept { return {}; }
  [[nodiscard]] static constexpr flags all() noexcept { return from_bits(traits<E>::bitmask); }

  [[nodiscard]] static constexpr flags from_underlying(underlying_type value) noexcept
  {
    return from_bits(static_cast<unsigned_type>(value));
  }

  [[nodiscard]] static constexpr flags from_bits(unsigned_type bits) noexcept
  {
    flags result;
    result.bits_ = bits;
    return result;
  }

  // ---------------------------------------------------------------------------
  // Observers
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr underlying_type to_underlying() const noexcept
  {
    return static_cast<underlying_type>(bits_);
  }

  [[nodiscard]] constexpr unsigned_type bits() const noexcept { return bits_; }

  [[nodiscard]] constexpr bool valid() const noexcept
  {
    auto const unknown_mask = static_cast<unsigned_type>(~traits<E>::bitmask);
    return (bits_ & unknown_mask) == unsigned_type { 0 };
  }

  [[nodiscard]] constexpr flags normalized() const noexcept
  {
    return from_bits(static_cast<unsigned_type>(bits_ & traits<E>::bitmask));
  }

  // ---------------------------------------------------------------------------
  // Capacity
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr bool empty() const noexcept { return bits_ == unsigned_type { 0 }; }
  [[nodiscard]] constexpr bool any() const noexcept { return !empty(); }
  [[nodiscard]] constexpr bool is_zero() const noexcept { return empty(); }
  [[nodiscard]] constexpr explicit operator bool() const noexcept { return !empty(); }

  [[nodiscard]] constexpr std::size_t count() const noexcept
  {
    return static_cast<std::size_t>(std::popcount(bits_));
  }

  // ---------------------------------------------------------------------------
  // Element access
  // ---------------------------------------------------------------------------

  [[nodiscard]] constexpr bool test(E flag) const noexcept
  {
    auto const mask = static_cast<unsigned_type>(std::to_underlying(flag));
    return (bits_ & mask) == mask;
  }

  [[nodiscard]] constexpr bool test(flags set) const noexcept
  {
    return (bits_ & set.bits_) == set.bits_;
  }

  [[nodiscard]] constexpr bool test_any(E flag) const noexcept
  {
    return (bits_ & static_cast<unsigned_type>(std::to_underlying(flag))) != unsigned_type { 0 };
  }

  [[nodiscard]] constexpr bool test_any(flags set) const noexcept
  {
    return (bits_ & set.bits_) != unsigned_type { 0 };
  }

  // ---------------------------------------------------------------------------
  // Modifiers
  // ---------------------------------------------------------------------------

  constexpr flags &set(E flag, bool value = true) noexcept
  {
    if (value) {
      bits_ |= static_cast<unsigned_type>(std::to_underlying(flag));
    } else {
      bits_ &= static_cast<unsigned_type>(~static_cast<unsigned_type>(std::to_underlying(flag)));
    }
    return *this;
  }

  constexpr flags &reset(E flag) noexcept { return set(flag, false); }

  constexpr flags &flip(E flag) noexcept
  {
    bits_ ^= static_cast<unsigned_type>(std::to_underlying(flag));
    return *this;
  }

  constexpr flags &set() noexcept
  {
    bits_ = traits<E>::bitmask;
    return *this;
  }

  constexpr flags &reset() noexcept
  {
    bits_ = unsigned_type { 0 };
    return *this;
  }

  constexpr flags &flip() noexcept
  {
    bits_ = static_cast<unsigned_type>(traits<E>::bitmask & static_cast<unsigned_type>(~bits_));
    return *this;
  }

  constexpr flags &operator|= (flags rhs) noexcept
  {
    bits_ |= rhs.bits_;
    return *this;
  }

  constexpr flags &operator&= (flags rhs) noexcept
  {
    bits_ &= rhs.bits_;
    return *this;
  }

  constexpr flags &operator^= (flags rhs) noexcept
  {
    bits_ ^= rhs.bits_;
    return *this;
  }

  // ---------------------------------------------------------------------------
  // Non-member functions
  // ---------------------------------------------------------------------------

  [[nodiscard]] friend constexpr flags operator| (flags lhs, flags rhs) noexcept
  {
    return from_bits(static_cast<unsigned_type>(lhs.bits_ | rhs.bits_));
  }

  [[nodiscard]] friend constexpr flags operator& (flags lhs, flags rhs) noexcept
  {
    return from_bits(static_cast<unsigned_type>(lhs.bits_ & rhs.bits_));
  }

  [[nodiscard]] friend constexpr flags operator^ (flags lhs, flags rhs) noexcept
  {
    return from_bits(static_cast<unsigned_type>(lhs.bits_ ^ rhs.bits_));
  }

  /**
   * @brief Complement within the reflected bitmask, not within the storage
   *        width.
   *
   * `~flags<E>(E::read)` is every known flag except `read`, and the result is
   * always valid.
   */
  [[nodiscard]] friend constexpr flags operator~(flags value) noexcept
  {
    return from_bits(static_cast<unsigned_type>(traits<E>::bitmask & static_cast<unsigned_type>(~value.bits_)));
  }

  friend constexpr bool operator== (flags const &, flags const &) noexcept = default;

private:
  unsigned_type bits_ {};
};

namespace detail
{
/// @brief Exact unqualified name for a flag set, or an empty view when the set
///        has no single named enumerator.
template <flag_enumeration E>
[[nodiscard]] constexpr std::string_view exact_flag_name(flags<E> value) noexcept
{
  if (!value.valid()) return {};
  using unsigned_type = typename flags<E>::unsigned_type;
  auto const bits     = value.bits();
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    auto const entry_bits = static_cast<unsigned_type>(std::to_underlying(traits<E>::values[i]));
    if (entry_bits == bits) return traits<E>::name(i);
  }
  return {};
}
} // namespace detail

/**
 * @brief Builds a flag set from one or more enumerators.
 *
 * @details
 * Reflection cannot inject `operator|(E, E)` into `E`'s namespace without a
 * macro, so this is the macro-free spelling for `E::read | E::write`.
 *
 * @param first First enumerator.
 * @param rest Remaining enumerators to OR in.
 *
 * @return The union of every argument.
 */
template <flag_enumeration E, class... Es>
requires (std::same_as<std::remove_cvref_t<Es>, E> && ...)
[[nodiscard]] constexpr flags<E> make_flags(E first, Es... rest) noexcept
{
  flags<E> result { first };
  (result.set(rest), ...);
  return result;
}

// -----------------------------------------------------------------------------
// String conversion
// -----------------------------------------------------------------------------

/**
 * @brief Returns the unqualified enumerator name.
 *
 * @details
 * Returns an empty view when `value` is not one of the reflected enumerators
 * (including empty enums). With duplicate values the first declaration wins.
 *
 * @param value The enumerator to name.
 *
 * @return The unqualified name, or an empty view when `value` is not
 * reflected.
 */
template <enumeration E>
[[nodiscard]] constexpr std::string_view to_string(E value) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (traits<E>::values[i] == value) return traits<E>::name(i);
  }
  return {};
}

/**
 * @brief Returns the enumerator name qualified by @p scoped_depth enclosing
 *        scopes.
 *
 * @details
 * Available when `STDEX_ENUMS_NAME_MODE` is non-zero. Depth 0 yields the
 * enumerator alone, depth 1 prepends the enum name, and each further level
 * prepends the next enclosing namespace, type, or function. The depth is
 * clamped to the available scope count, so a sufficiently large value yields
 * the full declaration chain.
 *
 * Scopes come from the enumerator's declaration context rather than the
 * caller's spelling, so namespace and type aliases are reported under their
 * real names. Mode 2 emits canonical segments with `{...-anonymous}`
 * placeholders; mode 1 uses the same structured segments but derives
 * anonymous entities from the compiler's display spelling. The chain is
 * diagnostic, not necessarily a valid qualified-id.
 *
 * With duplicate values the first declaration wins. Unknown values and empty
 * enums yield an empty view. The result points into static storage and
 * remains valid.
 *
 * @param value The enumerator to name.
 * @param scoped_depth Number of enclosing scopes to include.
 *
 * @return The qualified name, or an empty view when `value` is not reflected.
 */
template <enumeration E>
// The sizeof term keeps the constraint dependent in mode 0; a non-dependent
// false constraint would make the program ill-formed, no diagnostic required.
requires (STDEX_ENUMS_NAME_MODE != 0 && sizeof(E) > 0)
[[nodiscard]] constexpr std::string_view to_qualified_string(E value, std::size_t scoped_depth = 0) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (traits<E>::values[i] == value) return traits<E>::qualified_name(i, scoped_depth);
  }
  return {};
}

/**
 * @brief Returns the unqualified reflected name, or `fallback` when `value` is
 *        not a reflected enumerator.
 *
 * @param value The enumerator to name.
 * @param fallback Value returned when `value` is not reflected.
 *
 * @return The unqualified name, or `fallback`.
 */
template <enumeration E>
[[nodiscard]] constexpr std::string_view to_string_or(E value, std::string_view fallback) noexcept
{
  auto const name = to_string<E>(value);
  return name.empty() ? fallback : name;
}

/**
 * @brief Returns the compile-time name as a structural `fixed_string`.
 *
 * @details
 * Suitable for use as a non-type template parameter. Unlike `to_string`, the
 * result owns its characters and has a length encoded in its type. The name
 * is unqualified in every mode.
 *
 * @tparam E The enum type.
 * @tparam Value The enumerator value to name.
 *
 * @return The unqualified name as a `fixed_string` of matching length.
 */
template <enumeration E, E Value>
[[nodiscard]] consteval auto to_fixed_string() noexcept
{
  constexpr std::string_view name = []() consteval {
    for (std::size_t i = 0; i < traits<E>::count; ++i) {
      if (traits<E>::values[i] == Value) return traits<E>::name(i);
    }
    return std::string_view {};
  }();
  static_assert(!name.empty(), "to_fixed_string: value must be a reflected enumerator");
  return stdex::fixed_string<name.size()>(name.begin(), name.end());
}

/**
 * @brief Unqualified enumerator name as a compile-time `fixed_string`.
 *
 * @tparam E The enum type.
 * @tparam Value The enumerator value.
 */
template <enumeration E, E Value>
inline constexpr auto fixed_name = to_fixed_string<E, Value>();

// -----------------------------------------------------------------------------
// Flag formatting
// -----------------------------------------------------------------------------

/**
 * @brief Formats a flag set as a string.
 *
 * @details
 * Uses an unqualified exact enumerator name when possible (including a named
 * zero or `all` alias), otherwise unqualified single-bit enumerator names
 * joined by `separator`.
 *
 * @tparam E The flag enum type.
 * @param value The flag set to format.
 * @param separator Character joining single-bit names (default `'|'`).
 *
 * @return The formatted set, or an empty string when the set contains an
 *         unknown bit, is empty without an exact name, or has no complete
 *         decomposition.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr std::string format_flags(flags<E> value, char separator = '|')
{
  using unsigned_type = typename flags<E>::unsigned_type;

  if (!value.valid()) return {};
  if (auto const name = detail::exact_flag_name(value); !name.empty()) {
    return std::string(name);
  }

  auto const bits = value.bits();
  if (bits == unsigned_type { 0 }) return {};

  std::string result;
  auto remaining = bits;
  for (std::size_t i = 0; i < traits<E>::single_bit_count; ++i) {
    auto const index      = traits<E>::single_bit_indices[i];
    auto const entry_bits = static_cast<unsigned_type>(std::to_underlying(traits<E>::values[index]));
    if ((remaining & entry_bits) == unsigned_type { 0 }) continue;

    if (!result.empty()) result.push_back(separator);
    auto const name = traits<E>::name(index);
    result.append(name.data(), name.size());
    remaining &= static_cast<unsigned_type>(~entry_bits);
  }

  if (remaining != unsigned_type { 0 }) return {};
  return result;
}

/**
 * @brief Returns the flag decomposition, or `fallback` when `format_flags`
 *        would return an empty string.
 *
 * @details
 * An empty `format_flags` result means unknown bits, an unnamed empty set, or
 * an incomplete decomposition.
 *
 * @tparam E The flag enum type.
 * @param value The flag set to format.
 * @param fallback Value returned when decomposition fails.
 * @param separator Character joining single-bit names (default `'|'`).
 *
 * @return The formatted set, or `fallback`.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr std::string format_flags_or(flags<E> value, std::string_view fallback, char separator = '|')
{
  auto result = format_flags(value, separator);
  return result.empty() ? std::string(fallback) : result;
}

// -----------------------------------------------------------------------------
// Parsing and lookup
// -----------------------------------------------------------------------------

/**
 * @brief Looks up an enumerator by exact, case-sensitive name.
 *
 * @details
 * Matches the unqualified names from `traits<E>::name(i)`. With duplicate
 * values the first declaration wins.
 *
 * @tparam E The enum type.
 * @param name Enumerator name to look up.
 *
 * @return The matching enumerator, or `stdex::nullopt`.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> from_string(std::string_view name) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (traits<E>::name(i) == name) return traits<E>::values[i];
  }
  return stdex::nullopt;
}

/**
 * @brief Looks up an enumerator with a user-supplied matcher.
 *
 * @details
 * `pred(input_name, candidate_name)` is expected to return true on a match;
 * `candidate_name` is the unqualified name from `name(i)`.
 *
 * @tparam E The enum type.
 * @tparam Pred Matcher callable taking two `std::string_view` arguments.
 * @param name Name to look up.
 * @param pred Matcher predicate.
 *
 * @return The first matching enumerator, or `stdex::nullopt`.
 */
template <enumeration E, class Pred>
requires std::predicate<Pred, std::string_view, std::string_view>
[[nodiscard]] constexpr stdex::optional<E> from_string(std::string_view name, Pred pred)
    noexcept(std::is_nothrow_invocable_v<Pred &, std::string_view, std::string_view>)
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (std::invoke(pred, name, traits<E>::name(i))) return traits<E>::values[i];
  }
  return stdex::nullopt;
}

/**
 * @brief Looks up an enumerator from a `fixed_string` non-type template
 *        parameter at compile time.
 *
 * @tparam E The enum type.
 * @tparam Name Enumerator name as a `fixed_string`.
 *
 * @return The matching enumerator, or `stdex::nullopt`.
 */
template <enumeration E, stdex::fixed_string Name>
[[nodiscard]] constexpr stdex::optional<E> from_string() noexcept
{
  return from_string<E>(Name.view());
}

/**
 * @brief Accepts a runtime `fixed_string` for name lookup.
 *
 * @details
 * The `std::string_view` overload also accepts `fixed_string` implicitly, but
 * this keeps the intended API explicit.
 *
 * @tparam E The enum type.
 * @tparam N Length of the `fixed_string`.
 * @param name Name to look up.
 *
 * @return The matching enumerator, or `stdex::nullopt`.
 */
template <enumeration E, std::size_t N>
[[nodiscard]] constexpr stdex::optional<E> from_string(stdex::fixed_string<N> name) noexcept
{
  return from_string<E>(name.view());
}

/**
 * @brief Parses separator-delimited unqualified enumerator names into a flag set.
 *
 * @details
 * The separator is required so the one-argument overload above remains the
 * exact enum-value lookup rather than silently changing its return type.
 * `pred(input_name, candidate_name)` may be supplied to customize matching,
 * where `candidate_name` is the unqualified name from `name(i)`.
 *
 * @tparam E The flag enum type.
 * @tparam Pred Matcher callable taking two `std::string_view` arguments.
 * @param text Separator-delimited names to parse.
 * @param separator Delimiter between names.
 * @param pred Matcher predicate.
 *
 * @return The parsed set, or `stdex::nullopt` when any token is unmatched.
 */
template <flag_enumeration E, class Pred>
requires std::predicate<Pred, std::string_view, std::string_view>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(std::string_view text, char separator, Pred pred)
    noexcept(std::is_nothrow_invocable_v<Pred &, std::string_view, std::string_view>)
{
  flags<E> result;
  std::size_t position = 0;

  while (position <= text.size()) {
    auto const next  = text.find(separator, position);
    auto const token = text.substr(position, next == std::string_view::npos ? std::string_view::npos : next - position);

    bool matched = false;
    for (std::size_t i = 0; i < traits<E>::count; ++i) {
      if (std::invoke(pred, token, traits<E>::name(i))) {
        result.set(traits<E>::values[i]);
        matched = true;
        break;
      }
    }
    if (!matched) return stdex::nullopt;

    if (next == std::string_view::npos) break;
    position = next + 1;
  }

  return result;
}

/**
 * @brief Parses separator-delimited unqualified names into a flag set, using
 *        exact matching.
 *
 * @tparam E The flag enum type.
 * @param text Names to parse.
 * @param separator Delimiter between names.
 *
 * @return The parsed set, or `stdex::nullopt` when any token is unmatched.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(std::string_view text, char separator) noexcept
{
  return from_string<E>(text, separator, std::equal_to<> {});
}

/**
 * @brief Parses flag names from a `fixed_string` non-type template parameter.
 *
 * @tparam E The flag enum type.
 * @tparam Text Names as a `fixed_string`.
 * @param separator Delimiter between names.
 *
 * @return The parsed set, or `stdex::nullopt` when any token is unmatched.
 */
template <flag_enumeration E, stdex::fixed_string Text>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(char separator) noexcept
{
  return from_string<E>(Text.view(), separator);
}

/**
 * @brief Parses flag names from a runtime `fixed_string`.
 *
 * @tparam E The flag enum type.
 * @tparam N Length of the `fixed_string`.
 * @param text Names to parse.
 * @param separator Delimiter between names.
 *
 * @return The parsed set, or `stdex::nullopt` when any token is unmatched.
 */
template <flag_enumeration E, std::size_t N>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(stdex::fixed_string<N> text, char separator) noexcept
{
  return from_string<E>(text.view(), separator);
}

/**
 * @brief Finds the enumerator with the given underlying value.
 *
 * @details
 * With duplicate values the first declaration wins.
 * @tparam E The enum type.
 * @param value Underlying integer value to look up.
 *
 * @return The matching enumerator, or `stdex::nullopt`.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> from_underlying(std::underlying_type_t<E> value) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (std::to_underlying(traits<E>::values[i]) == value) return traits<E>::values[i];
  }
  return stdex::nullopt;
}

/**
 * @brief Yields every entry whose underlying value equals `value`, in
 *        declaration order.
 *
 * @details
 * Returns a non-owning view over the static metadata; no allocation. The
 * filter runs over the value column so only matching rows project into
 * `entry<E>`.
 *
 * @tparam E The enum type.
 * @param value Underlying integer value to match.
 *
 * @return A view of matching `entry<E>` objects.
 */
template <enumeration E>
[[nodiscard]] constexpr auto from_underlying_all(std::underlying_type_t<E> value) noexcept
{
  return std::views::iota(std::size_t { 0 }, traits<E>::count) |
         std::views::filter([value](std::size_t i) noexcept {
            return std::to_underlying(traits<E>::values[i]) == value;
         }) |
         std::views::transform([](std::size_t i) noexcept {
            return entry<E> { traits<E>::values[i], traits<E>::name(i) };
         });
}

/**
 * @brief Maps a declaration-order index to its enumerator.
 *
 * @tparam E The enum type.
 * @param i Zero-based declaration-order index.
 *
 * @return The enumerator at `i`, or `stdex::nullopt` when `i` is out of range.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> from_index(std::size_t i) noexcept
{
  if (i < traits<E>::count) return traits<E>::values[i];
  return stdex::nullopt;
}

/**
 * @brief Maps an enumerator to its declaration-order index.
 *
 * @details
 * With duplicate values the first declaration wins.
 * @tparam E The enum type.
 * @param value The enumerator to locate.
 *
 * @return The index, or `stdex::nullopt` when `value` is not reflected.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<std::size_t> to_index(E value) noexcept
{
  for (std::size_t i = 0uz; i < traits<E>::count; ++i) {
    if (traits<E>::values[i] == value) return i;
  }
  return stdex::nullopt;
}

/**
 * @brief Returns true when `value` is one of the reflected enumerators.
 *
 * @tparam E The enum type.
 * @param value The enumerator to test.
 */
template <enumeration E>
[[nodiscard]] constexpr bool contains(E value) noexcept
{
  return to_index<E>(value).has_value();
}

/**
 * @brief Returns true when `value` is one of the reflected underlying values.
 *
 * @tparam E The enum type.
 * @param value Underlying integer to test.
 */
template <enumeration E>
[[nodiscard]] constexpr bool contains(std::underlying_type_t<E> value) noexcept
{
  return from_underlying<E>(value).has_value();
}

/**
 * @brief Returns true when `name` is one of the unqualified reflected
 *        enumerator names.
 *
 * @tparam E The enum type.
 * @param name Name to test.
 */
template <enumeration E>
[[nodiscard]] constexpr bool contains(std::string_view name) noexcept
{
  return from_string<E>(name).has_value();
}

/**
 * @brief Returns true when `name` matches an unqualified enumerator under `pred`.
 *
 * @tparam E The enum type.
 * @tparam Pred Matcher callable taking two `std::string_view` arguments.
 * @param name Name to test.
 * @param pred Matcher predicate.
 */
template <enumeration E, class Pred>
requires std::predicate<Pred, std::string_view, std::string_view>
[[nodiscard]] constexpr bool contains(std::string_view name, Pred pred)
    noexcept(std::is_nothrow_invocable_v<Pred &, std::string_view, std::string_view>)
{
  return from_string<E>(name, std::move(pred)).has_value();
}

/**
 * @brief Returns true when every bit of `flag` is set in `value`.
 *
 * @tparam E The flag enum type.
 * @param value The flag set.
 * @param flag The flag whose bits must all be set.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr bool contains(flags<E> value, E flag) noexcept
{
  return value.test(flag);
}

/**
 * @brief Returns true when every bit of `subset` is set in `value`.
 *
 * @tparam E The flag enum type.
 * @param value The flag set.
 * @param subset The flag set whose bits must all be set.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr bool contains(flags<E> value, flags<E> subset) noexcept
{
  return value.test(subset);
}

// -----------------------------------------------------------------------------
// Navigation
// -----------------------------------------------------------------------------

/**
 * @brief Returns the number of declaration-order steps separating `from` and `to`.
 *
 * @details
 * Returns the absolute distance. Values are located with `to_index`, so
 * duplicate values use the first declaration.
 *
 * @tparam E The enum type.
 * @param from Starting enumerator.
 * @param to Ending enumerator.
 *
 * @return The absolute distance, or `stdex::nullopt` when either endpoint is
 * not reflected.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<std::size_t> distance(E from, E to) noexcept
{
  auto const from_index_value = to_index<E>(from);
  auto const to_index_value   = to_index<E>(to);
  if (!from_index_value || !to_index_value) {
    return stdex::nullopt;
  }
  return *from_index_value < *to_index_value ? *to_index_value - *from_index_value
                                             : *from_index_value - *to_index_value;
}

namespace detail
{
/// @brief Direction folded into `shift` and `cyclic_shift`.
enum class direction
{
  backward, ///< Toward `front()`.
  forward   ///< Toward `back()`.
};

/// @brief Shared bounded shift used by `prev` and `next`.
///
/// Positive @p n moves toward `back()` when `D` is `direction::forward`,
/// otherwise toward `front()`; negative @p n reverses that. `D` is a template
/// parameter so the direction test folds away entirely.
template <enumeration E, direction D>
[[nodiscard]] constexpr stdex::optional<E> shift(E value, std::ptrdiff_t n) noexcept
{
  auto const index = to_index<E>(value);
  if (!index) return stdex::nullopt;

  std::size_t const n_count = traits<E>::count;
  if (n >= std::ptrdiff_t { 0 }) {
    auto const step = static_cast<std::size_t>(n);
    if constexpr (D == direction::forward) {
      if (step >= n_count - *index) return stdex::nullopt;
      return traits<E>::values[*index + step];
    } else {
      if (step > *index) return stdex::nullopt;
      return traits<E>::values[*index - step];
    }
  }

  // Negate without overflowing at PTRDIFF_MIN.
  auto const step = static_cast<std::size_t>(-(n + 1)) + 1;
  if constexpr (D == direction::forward) {
    if (step > *index) return stdex::nullopt;
    return traits<E>::values[*index - step];
  } else {
    if (step >= n_count - *index) return stdex::nullopt;
    return traits<E>::values[*index + step];
  }
}

/// @brief Shared cyclic shift used by `cyclic_prev` and `cyclic_next`.
///
/// The step is reduced modulo the enumerator count, so any distance wraps
/// around the declaration-order ring.
template <enumeration E, direction D>
[[nodiscard]] constexpr E cyclic_shift(E value, std::ptrdiff_t n) noexcept
{
  static_assert(traits<E>::count > 0, "cyclic movement requires at least one enumerator");
  auto const index = to_index<E>(value);
  assert(index.has_value() && "value must be a reflected enumerator");
  if (!index) return value;

  std::size_t const n_count = traits<E>::count;

  auto step = n % static_cast<std::ptrdiff_t>(n_count);
  if (step < 0) {
    step += static_cast<std::ptrdiff_t>(n_count);
  }
  auto const offset = static_cast<std::size_t>(step);
  if constexpr (D == direction::forward) {
    return traits<E>::values[(*index + offset) % n_count];
  } else {
    return traits<E>::values[(n_count + *index - offset) % n_count];
  }
}
} // namespace detail

/**
 * @brief Bounded movement backward in declaration order.
 *
 * @details
 * A negative @p n moves in the opposite direction.
 *
 * @tparam E The enum type.
 * @param value Starting enumerator.
 * @param n Number of steps (default 1).
 *
 * @return The target enumerator, or `stdex::nullopt` when `value` is not
 *         reflected or the step would leave the declaration-order range.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> prev(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::shift<E, detail::direction::backward>(value, n);
}

/**
 * @brief Bounded movement forward in declaration order.
 *
 * @details
 * A negative @p n moves in the opposite direction.
 *
 * @tparam E The enum type.
 * @param value Starting enumerator.
 * @param n Number of steps (default 1).
 *
 * @return The target enumerator, or `stdex::nullopt` when `value` is not
 *         reflected or the step would leave the declaration-order range.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> next(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::shift<E, detail::direction::forward>(value, n);
}

/**
 * @brief Cyclic movement backward in declaration order.
 *
 * @details
 * A negative @p n moves in the opposite direction. The input must be a
 * reflected enumerator and the enum must not be empty.
 *
 * @tparam E The enum type.
 * @param value Starting enumerator.
 * @param n Number of steps (default 1).
 *
 * @return The target enumerator.
 */
template <enumeration E>
[[nodiscard]] constexpr E cyclic_prev(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::cyclic_shift<E, detail::direction::backward>(value, n);
}

/**
 * @brief Cyclic movement forward in declaration order.
 *
 * @details
 * A negative @p n moves in the opposite direction. The input must be a
 * reflected enumerator and the enum must not be empty.
 *
 * @tparam E The enum type.
 * @param value Starting enumerator.
 * @param n Number of steps (default 1).
 *
 * @return The target enumerator.
 */
template <enumeration E>
[[nodiscard]] constexpr E cyclic_next(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::cyclic_shift<E, detail::direction::forward>(value, n);
}

// -----------------------------------------------------------------------------
// Iteration
// -----------------------------------------------------------------------------

/**
 * @brief Visits every reflected enumerator in declaration order.
 *
 * @tparam E The enum type.
 * @tparam F Visitor callable taking an enumerator `E`.
 * @param f Visitor invoked once per enumerator.
 */
template <enumeration E, class F>
requires std::invocable<F, E>
constexpr void for_each(F &&f)
{
  for (auto const value : traits<E>::values) {
    std::invoke(f, value);
  }
}

/**
 * @brief Visits the reflected enumerator matching `value`.
 *
 * @details
 * The visitor receives a `std::integral_constant<E, V>`, so overloads can
 * distinguish enumerators at compile time; a visitor taking `E` by value
 * still works through the implicit conversion. The result type is deduced
 * from the first enumerator; every branch must be convertible to it, or is
 * discarded when the result is `void`.
 *
 * @tparam E The enum type.
 * @tparam Visitor Visitor callable.
 * @param vis Visitor invoked with the matching `std::integral_constant`.
 * @param value Enumerator to locate.
 *
 * @return The visitor result for the matching enumerator.
 *
 * @warning Calls `std::abort()` when `value` is not a reflected enumerator.
 */
template <enumeration E, class Visitor>
constexpr decltype(auto) visit(Visitor &&vis, E value)
{
  static_assert(traits<E>::count > 0, "visit requires at least one enumerator");

  using result_type = std::invoke_result_t<Visitor &, std::integral_constant<E, traits<E>::values[0]>>;
  template for (constexpr auto I : std::views::iota(0zu, traits<E>::count))
  {
    if (value == traits<E>::values[I]) {
      if constexpr (std::is_void_v<result_type>) {
        std::invoke(vis, std::integral_constant<E, traits<E>::values[I]> {});
        return;
      } else {
        return static_cast<result_type>(std::invoke(vis, std::integral_constant<E, traits<E>::values[I]> {}));
      }
    }
  }

  assert(false && "visit: value must be a reflected enumerator");
  std::abort();
}

/**
 * @brief Visits the reflected enumerator matching `value`, with an explicit
 *        return type `R`.
 *
 * @tparam R Explicit result type; `void` discards the visitor result.
 * @tparam E The enum type.
 * @tparam Visitor Visitor callable.
 * @param vis Visitor invoked with the matching `std::integral_constant`.
 * @param value Enumerator to locate.
 *
 * @return The visitor result converted to `R`.
 */
template <class R, enumeration E, class Visitor>
constexpr R visit(Visitor &&vis, E value)
{
  if constexpr (std::is_void_v<R>) {
    stdex::enums::visit(std::forward<Visitor>(vis), value);
  } else {
    return static_cast<R>(stdex::enums::visit(std::forward<Visitor>(vis), value));
  }
}
} // namespace enums
} // namespace stdex

// -----------------------------------------------------------------------------
// Stream and format support
// -----------------------------------------------------------------------------

namespace std
{
template <class Traits, stdex::enumeration E>
std::basic_ostream<char, Traits> &operator<< (std::basic_ostream<char, Traits> &os, E value)
{
  std::string_view const name = stdex::enums::to_string<E>(value);
  if (!name.empty()) {
    os.write(name.data(), static_cast<std::streamsize>(name.size()));
    return os;
  }

  stdex::enums::detail::write_integral(os, std::to_underlying(value));
  return os;
}

template <class Traits, class E>
requires stdex::enums::flag_enumeration<E>
std::basic_ostream<char, Traits> &operator<< (std::basic_ostream<char, Traits> &os, stdex::enums::flags<E> value)
{
  if (auto const name = stdex::enums::detail::exact_flag_name(value); !name.empty()) {
    os.write(name.data(), static_cast<std::streamsize>(name.size()));
    return os;
  }

  auto const name = stdex::enums::format_flags(value);
  if (!name.empty()) {
    os.write(name.data(), static_cast<std::streamsize>(name.size()));
    return os;
  }

  stdex::enums::detail::write_integral(os, value.to_underlying());
  return os;
}

template <class Traits, stdex::enumeration E>
requires std::assignable_from<E &, E>
std::basic_istream<char, Traits> &operator>> (std::basic_istream<char, Traits> &is, E &value)
{
  std::basic_string<char, Traits> token;
  if (is >> token) {
    if (auto parsed = stdex::enums::from_string<E>(std::string_view(token.data(), token.size()))) {
      value = *parsed;
    } else {
      is.setstate(std::ios_base::failbit);
    }
  }
  return is;
}

template <class Traits, class E>
requires stdex::enums::flag_enumeration<E>
std::basic_istream<char, Traits> &operator>> (std::basic_istream<char, Traits> &is, stdex::enums::flags<E> &value)
{
  std::basic_string<char, Traits> token;
  if (is >> token) {
    if (auto parsed = stdex::enums::from_string<E>(std::string_view(token.data(), token.size()), '|')) {
      value = *parsed;
    } else {
      is.setstate(std::ios_base::failbit);
    }
  }
  return is;
}

template <stdex::enumeration E>
struct formatter<E> : formatter<string_view>
{
  template <class FormatContext>
  auto format(E value, FormatContext &ctx) const
  {
    if (auto const name = stdex::enums::to_string<E>(value); !name.empty()) {
      return formatter<string_view>::format(name, ctx);
    }
    auto const text = stdex::enums::detail::integral_to_string(std::to_underlying(value));
    return formatter<string_view>::format(text, ctx);
  }
};

template <stdex::enums::flag_enumeration E>
struct formatter<stdex::enums::flags<E>> : formatter<string_view>
{
  template <class FormatContext>
  auto format(stdex::enums::flags<E> value, FormatContext &ctx) const
  {
    if (auto const name = stdex::enums::detail::exact_flag_name(value); !name.empty()) {
      return formatter<string_view>::format(name, ctx);
    }
    auto text = stdex::enums::format_flags(value);
    if (text.empty()) {
      text = stdex::enums::detail::integral_to_string(value.to_underlying());
    }
    return formatter<string_view>::format(text, ctx);
  }
};
} // namespace std

