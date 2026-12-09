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

#include <algorithm>        // std::sort
#include <array>            // std::array
#include <bit>              // std::has_single_bit, std::popcount
#include <cassert>          // assert
#include <concepts>         // std::assignable_from, std::invocable, std::predicate, std::same_as
#include <cstddef>          // std::ptrdiff_t, std::size_t
#include <cstdint>          // std::uint32_t
#include <cstdlib>          // std::abort
#include <format>           // std::formatter
#include <functional>       // std::equal_to, std::invoke
#include <initializer_list> // std::initializer_list
#include <ios>              // std::ios_base, std::streamsize
#include <istream>          // std::basic_istream
#include <meta>             // std::define_static_string, std::meta::*
#include <ostream>          // std::basic_ostream
#include <ranges>           // std::views::filter, std::views::iota
#include <string>           // std::basic_string, std::string, std::to_string
#include <string_view>      // std::string_view
#include <type_traits>      // std::integral_constant, std::invoke_result_t, std::is_*
#include <utility>          // std::forward, std::move, std::to_underlying

#include "fixed_string.hpp"
#include "optional.hpp"

namespace stdex
{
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
template <enumeration E>
struct entry
{
  E value;
  std::string_view name;
};

namespace detail
{
/// std::make_unsigned_t is ill-formed for bool, but bool is a valid enum
/// underlying type.  unsigned char covers the same value range, which is all
/// the offset/flag arithmetic below needs.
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
} // namespace detail

inline constexpr detail::case_insensitive_equal case_insensitive {};

/**
 * @brief Reflected metadata for an enum type E.
 */
template <enumeration E>
struct traits
{
  using enum_type       = E;
  using underlying_type = std::underlying_type_t<E>;
  using unsigned_type   = typename detail::unsigned_underlying<underlying_type>::type;

private:
  static constexpr auto enumerators = std::define_static_array(std::meta::enumerators_of(^^E));

public:
  /// Number of reflected enumerators.
  static constexpr std::size_t count = enumerators.size();

private:
  static constexpr auto data_ = [] consteval noexcept {
    struct data_type
    {
      std::array<E, count> values {};
      std::array<std::string_view, count> names {};
      std::array<std::size_t, count> single_bit_indices {};
      std::size_t single_bit_count = 0;
      E min {};
      E max {};
      E front {};
      E back {};
      unsigned_type bitmask {};
      bool has_duplicates = false;
      bool has_zero       = false;
      bool is_contiguous  = false;
      bool is_flags       = false;
    } d;

    unsigned_type single_bit_mask {};

    template for (constexpr auto I : std::views::iota(0zu, count))
    {
      constexpr E value               = std::meta::extract<E>(enumerators[I]);
      constexpr std::string_view name = std::meta::identifier_of(enumerators[I]);

      d.values[I] = value;
      d.names[I]  = name;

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

      /// The declaration-order array is already populated up to I; a linear
      /// scan avoids a second pass over the reflected enumerators.
      for (std::size_t J = 0; J < I; ++J) {
        if (d.values[J] == value) {
          d.has_duplicates = true;
          break;
        }
      }
    }

    if constexpr (count > 0) {
      d.front = d.values.front();
      d.back  = d.values.back();

      /// Work in the unsigned counterpart so the difference is well-defined
      /// for signed underlying types as well; the arithmetic is modulo 2^N,
      /// which preserves the exact distance for min <= max.
      auto const lo = static_cast<unsigned_type>(std::to_underlying(d.min));
      auto const hi = static_cast<unsigned_type>(std::to_underlying(d.max));

      d.is_contiguous = !d.has_duplicates &&
                        static_cast<unsigned_type>((hi - lo) + unsigned_type { 1 }) == static_cast<unsigned_type>(count);

      /// A flag enum needs a non-empty basis of single-bit enumerators; any
      /// other enumerator must be exactly a combination of that basis.  This
      /// accepts common `all = read | write | exec` aliases while rejecting
      /// arbitrary sparse values such as `{2, 3}` where bit 0 has no name.
      /// d.bitmask already ORs every enumerator, so one mask test replaces the
      /// former second pass over d.values.
      d.is_flags = !d.has_duplicates && single_bit_mask != unsigned_type { 0 } &&
                   (d.bitmask & static_cast<unsigned_type>(~single_bit_mask)) == unsigned_type { 0 };
    }

    return d;
  }();

public:
  /// True when zero is one of the reflected enumerators.
  static constexpr bool has_zero = data_.has_zero;
  /// True when two enumerators share the same value (red = 0, blue = 0).
  static constexpr bool has_duplicates = data_.has_duplicates;
  /// True when the distinct values form one consecutive integer range
  /// (red = 0, blue = 1, green = 2).  Declaration order is irrelevant.
  static constexpr bool is_contiguous = data_.is_contiguous;
  /// True when the enumerators contain a single-bit basis and every value is
  /// a combination of those bits (0, 1, 2, 4, 8… plus aliases such as
  /// read | write).  Duplicate values disqualify; a value of zero is allowed;
  /// an empty enum is not a flag enum.
  static constexpr bool is_flags = data_.is_flags;

  /// Smallest reflected value by underlying integer comparison, or E{} when
  /// the enum is empty.
  static constexpr E min = data_.min;
  /// Largest reflected value by underlying integer comparison, or E{} when
  /// the enum is empty.
  static constexpr E max = data_.max;
  /// First reflected enumerator in declaration order, or E{} when the enum is
  /// empty.
  static constexpr E front = data_.front;
  /// Last reflected enumerator in declaration order, or E{} when the enum is
  /// empty.
  static constexpr E back = data_.back;

  /// OR of every reflected enumerator, in the enum's unsigned storage type.
  static constexpr unsigned_type bitmask = data_.bitmask;

  /// Number of reflected enumerators whose value has exactly one bit set.
  static constexpr std::size_t single_bit_count = data_.single_bit_count;

  static constexpr auto const values             = data_.values;
  static constexpr auto const names              = data_.names;
  static constexpr auto const single_bit_indices = data_.single_bit_indices;
};

template <enumeration E>
inline constexpr bool is_flag_enum = traits<E>::is_flags;

template <class E>
concept flag_enumeration = enumeration<E> && is_flag_enum<E>;

/**
 * @brief Type-safe bit set over a reflected flag enum.
 *
 * @details The value type is distinct from E, so `read | write` cannot
 *          silently become an unrelated integer.  Storage is the unsigned
 *          counterpart of the enum's underlying type (unsigned char for bool):
 *          the width is never reduced to int, and every operation stays
 *          well-defined for signed underlying types.
 *          Unknown bits are preserved by from_underlying/from_bits so values
 *          arriving from serialization can be checked with valid() instead of
 *          being truncated.
 */
template <flag_enumeration E>
class flags
{
public:
  using enum_type       = E;
  using underlying_type = std::underlying_type_t<E>;
  using unsigned_type   = typename detail::unsigned_underlying<underlying_type>::type;

  constexpr flags() noexcept = default;

  /// Intentionally implicit to keep QFlags-style construction and compound
  /// assignment terse; the destination type is still flags<E>, never E.
  constexpr flags(E value) noexcept
      : bits_ { to_bits(value) }
  {
  }

  constexpr flags(std::initializer_list<E> values) noexcept
  {
    for (auto const value : values) {
      bits_ |= to_bits(value);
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

  [[nodiscard]] constexpr underlying_type to_underlying() const noexcept
  {
    return static_cast<underlying_type>(bits_);
  }

  [[nodiscard]] constexpr unsigned_type bits() const noexcept { return bits_; }

  [[nodiscard]] constexpr bool empty() const noexcept { return bits_ == unsigned_type { 0 }; }
  [[nodiscard]] constexpr bool any() const noexcept { return !empty(); }
  [[nodiscard]] constexpr bool is_zero() const noexcept { return empty(); }
  [[nodiscard]] constexpr explicit operator bool() const noexcept { return !empty(); }

  [[nodiscard]] constexpr std::size_t count() const noexcept
  {
    return static_cast<std::size_t>(std::popcount(bits_));
  }

  /// True when every bit of flag is present.  A zero flag is contained in
  /// every set by the empty-set convention; test_any always rejects it.
  [[nodiscard]] constexpr bool test(E flag) const noexcept
  {
    auto const mask = to_bits(flag);
    return (bits_ & mask) == mask;
  }

  [[nodiscard]] constexpr bool test(flags set) const noexcept
  {
    return (bits_ & set.bits_) == set.bits_;
  }

  [[nodiscard]] constexpr bool test_any(E flag) const noexcept
  {
    return (bits_ & to_bits(flag)) != unsigned_type { 0 };
  }

  [[nodiscard]] constexpr bool test_any(flags set) const noexcept
  {
    return (bits_ & set.bits_) != unsigned_type { 0 };
  }

  /// False when the value contains bits that no reflected enumerator covers.
  [[nodiscard]] constexpr bool valid() const noexcept
  {
    auto const unknown_mask = static_cast<unsigned_type>(~traits<E>::bitmask);
    return (bits_ & unknown_mask) == unsigned_type { 0 };
  }

  /// Drops unknown bits while preserving every reflected flag.
  [[nodiscard]] constexpr flags normalized() const noexcept
  {
    return from_bits(static_cast<unsigned_type>(bits_ & traits<E>::bitmask));
  }

  constexpr flags &set(E flag, bool value = true) noexcept
  {
    if (value) {
      bits_ |= to_bits(flag);
    } else {
      bits_ &= static_cast<unsigned_type>(~to_bits(flag));
    }
    return *this;
  }

  constexpr flags &reset(E flag) noexcept { return set(flag, false); }

  constexpr flags &flip(E flag) noexcept
  {
    bits_ ^= to_bits(flag);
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

  /// Complement within the reflected bitmask, not within the storage width:
  /// `~flags<E>(E::read)` is every known flag except read and is always valid.
  [[nodiscard]] friend constexpr flags operator~ (flags value) noexcept
  {
    return from_bits(static_cast<unsigned_type>(traits<E>::bitmask & static_cast<unsigned_type>(~value.bits_)));
  }

  friend constexpr bool operator== (flags const &, flags const &) noexcept = default;

private:
  [[nodiscard]] static constexpr unsigned_type to_bits(E value) noexcept
  {
    return static_cast<unsigned_type>(std::to_underlying(value));
  }

  unsigned_type bits_ {};
};

namespace detail
{
template <flag_enumeration E>
[[nodiscard]] constexpr std::string_view exact_flag_name(flags<E> value) noexcept
{
  if (!value.valid()) return {};
  using unsigned_type = typename flags<E>::unsigned_type;
  auto const bits     = value.bits();
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    auto const entry_bits = static_cast<unsigned_type>(std::to_underlying(traits<E>::values[i]));
    if (entry_bits == bits) return traits<E>::names[i];
  }
  return {};
}
} // namespace detail

/**
 * @brief Builds a flag set from one or more enumerators.
 *
 * @details Reflection cannot inject `operator|(E, E)` into E's namespace
 *          without a macro, so this is the macro-free spelling for
 *          `E::read | E::write`.
 * @param first  First enumerator.
 * @param rest   Remaining enumerators to OR in.
 */
template <flag_enumeration E, class... Es>
requires (std::same_as<std::remove_cvref_t<Es>, E> && ...)
[[nodiscard]] constexpr flags<E> make_flags(E first, Es... rest) noexcept
{
  flags<E> result { first };
  (result.set(rest), ...);
  return result;
}

/**
 * @brief Returns the unqualified enumerator name.
 *
 * @details Returns an empty view when value is not one of the reflected
 *          enumerators (including empty enums).
 * @param value  The enumerator to name.
 */
template <enumeration E>
[[nodiscard]] constexpr std::string_view to_string(E value) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (traits<E>::values[i] == value) return traits<E>::names[i];
  }
  return {};
}

/**
 * @brief Returns the enumerator name qualified by @p scoped_depth enclosing
 *        scopes.
 *
 * @details Depth 0 yields the enumerator alone, depth 1 prepends the enum
 *          name, and each further level prepends the next enclosing namespace,
 *          class, or function.  The depth is clamped to the available scope
 *          count, so a sufficiently large value yields the full declaration
 *          chain.  Scopes come from the enumerator's declaration context
 *          rather than the caller's spelling, so namespace and type aliases
 *          are reported under their real names.  Locally declared enums still
 *          expose their full chain; function scopes follow the compiler's
 *          diagnostic spelling (e.g. "f(int)") and are not necessarily valid
 *          qualified-ids.  Unknown values and empty enums yield an empty view.
 *          The result points into static storage and remains valid.
 * @param value         The enumerator to name.
 * @param scoped_depth  Number of enclosing scopes to include.
 */
template <enumeration E>
[[nodiscard]] constexpr std::string_view to_qualified_string(E value, std::size_t scoped_depth = 0) noexcept;

/**
 * @brief Returns the reflected name, or fallback when value is not a
 *        reflected enumerator.
 * 
 * @param value     The enumerator to name.
 * @param fallback  Value returned when value is not reflected.
 */
template <enumeration E>
[[nodiscard]] constexpr std::string_view to_string_or(E value, std::string_view fallback) noexcept
{
  auto const name = to_string<E>(value);
  return name.empty() ? fallback : name;
}

/**
 * @brief Compile-time name as a structural fixed_string.
 *
 * @details Suitable for use as a non-type template parameter. Unlike
 *          to_string, the result owns its characters and has a length
 *          encoded in its type.
 * @tparam E      The enum type.
 * @tparam Value  The enumerator value to name.
 */
template <enumeration E, E Value>
[[nodiscard]] consteval auto to_fixed_string() noexcept
{
  constexpr std::string_view name = []() consteval {
    for (std::size_t i = 0; i < traits<E>::count; ++i) {
      if (traits<E>::values[i] == Value) return traits<E>::names[i];
    }
    return std::string_view {};
  }();
  static_assert(!name.empty(), "to_fixed_string: value must be a reflected enumerator");
  return stdex::fixed_string<name.size()>(name.begin(), name.end());
}

/**
 * @brief The compile-time fixed-string name of an enumerator.
 * 
 * @tparam E      The enum type.
 * @tparam Value  The enumerator value.
 */
template <enumeration E, E Value>
inline constexpr auto fixed_name = to_fixed_string<E, Value>();

/**
 * @brief Formats a flag set as a string.
 *
 * @details Uses an exact enumerator name when possible (including a named
 *          zero or `all` alias), otherwise single-bit enumerator names
 *          joined by separator. Returns an empty string when the set
 *          contains an unknown bit, is empty without an exact name, or has
 *          no complete decomposition.
 * @tparam E        The flag enum type.
 * @param value     The flag set to format.
 * @param separator  Character joining single-bit names (default '|').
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
    auto const name = traits<E>::names[index];
    result.append(name.data(), name.size());
    remaining &= static_cast<unsigned_type>(~entry_bits);
  }

  if (remaining != unsigned_type { 0 }) return {};
  return result;
}

/**
 * @brief Returns the flag decomposition, or fallback when format_flags would
 *        return an empty string (unknown bits, an unnamed empty set, or an
 *        incomplete decomposition).
 * @tparam E         The flag enum type.
 * @param value      The flag set to format.
 * @param fallback   Value returned when decomposition fails.
 * @param separator  Character joining single-bit names (default '|').
 */
template <flag_enumeration E>
[[nodiscard]] constexpr std::string format_flags_or(flags<E> value, std::string_view fallback, char separator = '|')
{
  auto result = format_flags(value, separator);
  return result.empty() ? std::string(fallback) : result;
}

/**
 * @brief Exact, case-sensitive name lookup.
 *
 * @details Matches the unqualified names in traits<E>::names.  With duplicate
 *          values the first declaration wins.
 * @tparam E    The enum type.
 * @param name  Enumerator name to look up.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> from_string(std::string_view name) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (traits<E>::names[i] == name) return traits<E>::values[i];
  }
  return stdex::nullopt;
}

/**
 * @brief Name lookup with a user matcher.
 *
 * @details pred(input_name, candidate_name) is expected to return true on a
 *          match.
 * @tparam E     The enum type.
 * @tparam Pred  Matcher callable taking two string_view arguments.
 * @param name   Name to look up.
 * @param pred   Matcher predicate.
 */
template <enumeration E, class Pred>
requires std::predicate<Pred, std::string_view, std::string_view>
[[nodiscard]] constexpr stdex::optional<E> from_string(std::string_view name, Pred pred)
    noexcept(std::is_nothrow_invocable_v<Pred &, std::string_view, std::string_view>)
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (std::invoke(pred, name, traits<E>::names[i])) return traits<E>::values[i];
  }
  return stdex::nullopt;
}

/**
 * @brief Compile-time name lookup via a fixed_string NTTP.
 * @tparam E     The enum type.
 * @tparam Name  Enumerator name as a fixed_string NTTP.
 */
template <enumeration E, stdex::fixed_string Name>
[[nodiscard]] constexpr stdex::optional<E> from_string() noexcept
{
  return from_string<E>(Name.view());
}

/**
 * @brief Runtime fixed_string overload for name lookup.
 *
 * @details The string_view overload also accepts fixed_string implicitly,
 *          but this keeps the intended API explicit.
 * @tparam E    The enum type.
 * @tparam N    Length of the fixed_string.
 * @param name  Name to look up.
 */
template <enumeration E, std::size_t N>
[[nodiscard]] constexpr stdex::optional<E> from_string(stdex::fixed_string<N> name) noexcept
{
  return from_string<E>(name.view());
}

/**
 * @brief Parses separator-delimited enumerator names into a flag set.
 *
 * @details The separator is required so the one-argument overload above
 *          remains the exact enum-value lookup rather than silently changing
 *          its return type. pred(input_name, candidate_name) may be supplied
 *          to customize matching.
 * @tparam E     The flag enum type.
 * @tparam Pred  Matcher callable taking two string_view arguments.
 * @param text   Separator-delimited names to parse.
 * @param separator  Delimiter between names.
 * @param pred    Matcher predicate.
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
      if (std::invoke(pred, token, traits<E>::names[i])) {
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
 * @brief Parses separator-delimited names into a flag set (exact matching).
 * 
 * @tparam E     The flag enum type.
 * @param text   Names to parse.
 * @param separator  Delimiter between names.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(std::string_view text, char separator) noexcept
{
  return from_string<E>(text, separator, std::equal_to<> {});
}

/**
 * @brief Compile-time flag-name parsing via a fixed_string NTTP.
 * 
 * @tparam E     The flag enum type.
 * @tparam Text  Names as a fixed_string NTTP.
 * @param separator  Delimiter between names.
 */
template <flag_enumeration E, stdex::fixed_string Text>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(char separator) noexcept
{
  return from_string<E>(Text.view(), separator);
}

/**
 * @brief Runtime fixed_string overload for flag-name parsing.
 * 
 * @tparam E    The flag enum type.
 * @tparam N    Length of the fixed_string.
 * @param text  Names to parse.
 * @param separator  Delimiter between names.
 */
template <flag_enumeration E, std::size_t N>
[[nodiscard]] constexpr stdex::optional<flags<E>> from_string(stdex::fixed_string<N> text, char separator) noexcept
{
  return from_string<E>(text.view(), separator);
}

/**
 * @brief Integer lookup: finds the enumerator with the given underlying value.
 *
 * @details With duplicate values the first declaration wins.
 * @tparam E     The enum type.
 * @param value  Underlying integer value to look up.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> from_underlying(std::underlying_type_t<E> value) noexcept
{
  for (std::size_t i = 0; i < traits<E>::count; ++i) {
    if (std::to_underlying(traits<E>::values[i]) == value) return traits<E>::values[i];
  }
  return stdex::nullopt;
}

///**
// * @brief All entries whose underlying value equals value, in declaration
// *        order.
// *
// * @details Returns a non-owning view over the static metadata; no
// *          allocation.  The filter runs over the value column so only the
// *          matching rows project into `entry<E>`.
// * @tparam E     The enum type.
// * @param value  Underlying integer value to match.
// */
//template <enumeration E>
//[[nodiscard]] constexpr auto from_underlying_all(std::underlying_type_t<E> value) noexcept
//{
//  return std::views::iota(std::size_t { 0 }, traits<E>::count) |
//         std::views::filter([value](std::size_t i) noexcept {
//            return std::to_underlying(traits<E>::values[i]) == value;
//         }) |
//         std::views::transform(&detail::entry_at<E>);
//}

/**
 * @brief Declaration-order index -> enumerator.
 * 
 * @tparam E  The enum type.
 * @param i   Zero-based declaration-order index.
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> from_index(std::size_t i) noexcept
{
  if (i < traits<E>::count) return traits<E>::values[i];
  return stdex::nullopt;
}

/**
 * @brief Enumerator -> declaration-order index.
 *
 * @details With duplicate values the first declaration wins.
 * @tparam E     The enum type.
 * @param value  The enumerator to locate.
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
 * @brief True when value is one of the reflected enumerators.
 * 
 * @tparam E     The enum type.
 * @param value  The enumerator to test.
 */
template <enumeration E>
[[nodiscard]] constexpr bool contains(E value) noexcept
{
  return to_index<E>(value).has_value();
}

/**
 * @brief True when value is one of the reflected underlying values.
 * 
 * @tparam E     The enum type.
 * @param value  Underlying integer to test.
 */
template <enumeration E>
[[nodiscard]] constexpr bool contains(std::underlying_type_t<E> value) noexcept
{
  return from_underlying<E>(value).has_value();
}

/**
 * @brief True when name is one of the reflected enumerator names.
 * 
 * @tparam E    The enum type.
 * @param name  Name to test.
 */
template <enumeration E>
[[nodiscard]] constexpr bool contains(std::string_view name) noexcept
{
  return from_string<E>(name).has_value();
}

/**
 * @brief True when name matches an enumerator under the given matcher.
 * 
 * @tparam E     The enum type.
 * @tparam Pred  Matcher callable taking two string_view arguments.
 * @param name   Name to test.
 * @param pred   Matcher predicate.
 */
template <enumeration E, class Pred>
requires std::predicate<Pred, std::string_view, std::string_view>
[[nodiscard]] constexpr bool contains(std::string_view name, Pred pred)
    noexcept(std::is_nothrow_invocable_v<Pred &, std::string_view, std::string_view>)
{
  return from_string<E>(name, std::move(pred)).has_value();
}

/**
 * @brief True when every bit of flag is set in value.
 * 
 * @tparam E     The flag enum type.
 * @param value  The flag set.
 * @param flag   The flag whose bits must all be set.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr bool contains(flags<E> value, E flag) noexcept
{
  return value.test(flag);
}

/**
 * @brief True when every bit of subset is set in value.
 * 
 * @tparam E      The flag enum type.
 * @param value   The flag set.
 * @param subset  The flag set whose bits must all be set.
 */
template <flag_enumeration E>
[[nodiscard]] constexpr bool contains(flags<E> value, flags<E> subset) noexcept
{
  return value.test(subset);
}

/**
 * @brief Number of declaration-order steps separating from and to (absolute
 *        value).
 *
 * @details Returns nullopt when either endpoint is not a reflected
 *          enumerator.
 * @tparam E    The enum type.
 * @param from  Starting enumerator.
 * @param to    Ending enumerator.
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
enum class direction
{
  backward,
  forward
};

/// Shared bounded shift used by prev/next.  Positive n moves toward back()
/// when D is direction::forward, otherwise toward front(); negative n
/// reverses that.  D is a template parameter so the direction test folds
/// away entirely.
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
 * @brief Bounded movement in declaration order.
 *
 * @details n < 0 moves in the opposite direction. Returns nullopt when value
 *          is not reflected or the step would leave the declaration-order
 *          range.
 * @tparam E     The enum type.
 * @param value  Starting enumerator.
 * @param n      Number of steps (default 1).
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> prev(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::shift<E, detail::direction::backward>(value, n);
}

/**
 * @brief Bounded movement forward in declaration order.
 *
 * @details n < 0 moves in the opposite direction. Returns nullopt when value
 *          is not reflected or the step would leave the declaration-order
 *          range.
 * @tparam E     The enum type.
 * @param value  Starting enumerator.
 * @param n      Number of steps (default 1).
 */
template <enumeration E>
[[nodiscard]] constexpr stdex::optional<E> next(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::shift<E, detail::direction::forward>(value, n);
}

/**
 * @brief Cyclic movement backward in declaration order.
 *
 * @details n < 0 moves in the opposite direction. The input must be a
 *          reflected enumerator and the enum must not be empty.
 * @tparam E     The enum type.
 * @param value  Starting enumerator.
 * @param n      Number of steps (default 1).
 */
template <enumeration E>
[[nodiscard]] constexpr E cyclic_prev(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::cyclic_shift<E, detail::direction::backward>(value, n);
}

/**
 * @brief Cyclic movement forward in declaration order.
 *
 * @details n < 0 moves in the opposite direction. The input must be a
 *          reflected enumerator and the enum must not be empty.
 * @tparam E     The enum type.
 * @param value  Starting enumerator.
 * @param n      Number of steps (default 1).
 */
template <enumeration E>
[[nodiscard]] constexpr E cyclic_next(E value, std::ptrdiff_t n = 1) noexcept
{
  return detail::cyclic_shift<E, detail::direction::forward>(value, n);
}

/**
 * @brief Visits every reflected enumerator in declaration order.
 * 
 * @tparam E   The enum type.
 * @tparam F   Visitor callable taking an enumerator E.
 * @param f    Visitor invoked once per enumerator.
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
 * @brief Visits the reflected enumerator matching value.
 *
 * @details The visitor receives an integral_constant<E, V>, so overloads can
 *          distinguish enumerators at compile time; a visitor taking E by
 *          value still works through the implicit conversion. The result type
 *          is deduced from the first enumerator; every branch must be
 *          convertible to it (or is discarded when it is void). Calls
 *          std::abort() if value is not a reflected enumerator.
 * @tparam E        The enum type.
 * @tparam Visitor  Visitor callable.
 * @param vis       Visitor invoked with the matching integral_constant.
 * @param value     Enumerator to locate.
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
 * @brief Visits the reflected enumerator matching value, with an explicit
 *        return type R.
 * 
 * @tparam R        Explicit result type.
 * @tparam E        The enum type.
 * @tparam Visitor  Visitor callable.
 * @param vis       Visitor invoked with the matching integral_constant.
 * @param value     Enumerator to locate.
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

