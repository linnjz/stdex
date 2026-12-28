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

// test_enums.cpp
//
// Acceptance for stdex::enums: reflected traits, string lookup, compile-time
// names, flag sets, formatting, stream I/O, traversal, visit, and the
// qualified-name surface.  tests/CMakeLists.txt builds this translation unit
// twice: STDEX_ENUMS_NAME_MODE=2 (canonical qualified names) and the default
// mode 0 (unqualified compatibility).  The same source is also valid with
// STDEX_ENUMS_NAME_MODE=1 (diagnostic-spelling qualified names).
//
// traits<E>::name(i) always yields the unqualified name; traits<E>::names[i]
// stores unqualified names in mode 0 and full qualified names in modes 1/2.

#include <cstddef>
#include <cstdio>
#include <format>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "enums.hpp"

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
} // namespace

namespace test_ns
{
enum class color
{
  red,
  green,
  blue
};

enum class perm : unsigned
{
  none  = 0,
  read  = 1,
  write = 2,
  all   = 3
};

enum class bits : unsigned
{
  none  = 0,
  read  = 1,
  write = 2
};

enum class sparse : unsigned
{
  a = 3,
  b = 8
};

enum class duplicates : int
{
  first  = 1,
  second = 1,
  third  = 2
};

enum class signed_values : int
{
  neg  = -2,
  zero = 0,
  pos  = 3
};

enum class empty
{
};

enum class bool_enum : bool
{
  no  = false,
  yes = true
};

struct holder
{
  enum class inner
  {
    one,
    two
  };
};
} // namespace test_ns

enum legacy
{
  alpha,
  beta
};

using test_ns::bits;
using test_ns::bool_enum;
using test_ns::color;
using test_ns::duplicates;
using test_ns::empty;
using test_ns::holder;
using test_ns::perm;
using test_ns::signed_values;
using test_ns::sparse;

namespace
{
void test_concepts_and_entry()
{
  SECTION("concepts and entry");

  static_assert(stdex::enumeration<color>);
  static_assert(!stdex::enumeration<int>);
  static_assert(stdex::scoped_enumeration<color>);
  static_assert(!stdex::unscoped_enumeration<color>);
  static_assert(stdex::unscoped_enumeration<legacy>);
  static_assert(stdex::underlying_signed_enumeration<signed_values>);
  static_assert(!stdex::underlying_signed_enumeration<perm>);
  static_assert(stdex::underlying_unsigned_enumeration<perm>);
  static_assert(!stdex::underlying_unsigned_enumeration<signed_values>);

  static_assert(stdex::enums::is_flag_enum_v<perm>);
  static_assert(stdex::enums::is_flag_enum_v<bits>);
  static_assert(stdex::enums::is_flag_enum_v<color>);
  static_assert(stdex::enums::is_flag_enum_v<bool_enum>);
  static_assert(!stdex::enums::is_flag_enum_v<sparse>);
  static_assert(!stdex::enums::is_flag_enum_v<duplicates>);
  static_assert(!stdex::enums::is_flag_enum_v<signed_values>);
  static_assert(!stdex::enums::is_flag_enum_v<empty>);
  static_assert(stdex::enums::flag_enumeration<perm>);
  static_assert(!stdex::enums::flag_enumeration<sparse>);

  constexpr stdex::enums::entry<color> entry { color::green, "green" };
  static_assert(entry.value == color::green);
  static_assert(entry.name == "green");
}

template <class E>
void test_traits_common()
{
  using traits = stdex::enums::traits<E>;

  static_assert(std::is_same_v<typename traits::enum_type, E>);
  static_assert(std::is_same_v<typename traits::underlying_type, std::underlying_type_t<E>>);
  static_assert(traits::count == traits::values.size());
  static_assert(traits::count == traits::names.size());
  static_assert(traits::single_bit_count <= traits::count);
}

void test_traits()
{
  SECTION("traits");
  using color_traits     = stdex::enums::traits<color>;
  using perm_traits      = stdex::enums::traits<perm>;
  using bits_traits      = stdex::enums::traits<bits>;
  using sparse_traits    = stdex::enums::traits<sparse>;
  using duplicate_traits = stdex::enums::traits<duplicates>;
  using signed_traits    = stdex::enums::traits<signed_values>;
  using empty_traits     = stdex::enums::traits<empty>;
  using bool_traits      = stdex::enums::traits<bool_enum>;
  using inner_traits     = stdex::enums::traits<holder::inner>;

  test_traits_common<color>();
  test_traits_common<perm>();
  test_traits_common<empty>();

  static_assert(std::is_same_v<typename stdex::enums::traits<perm>::underlying_type, unsigned>);
  static_assert(std::is_same_v<typename stdex::enums::traits<perm>::unsigned_type, unsigned>);
  static_assert(std::is_same_v<typename stdex::enums::traits<signed_values>::underlying_type, int>);
  static_assert(std::is_same_v<typename stdex::enums::traits<signed_values>::unsigned_type, unsigned>);
  static_assert(std::is_same_v<typename stdex::enums::traits<bool_enum>::underlying_type, bool>);
  static_assert(std::is_same_v<typename stdex::enums::traits<bool_enum>::unsigned_type, unsigned char>);

  static_assert(color_traits::count == 3);
  static_assert(color_traits::values[0] == color::red);
  static_assert(color_traits::values[1] == color::green);
  static_assert(color_traits::values[2] == color::blue);
  static_assert(color_traits::name(0) == "red");
  static_assert(color_traits::name(1) == "green");
  static_assert(color_traits::name(2) == "blue");
  static_assert(inner_traits::name(0) == "one");
  static_assert(inner_traits::name(1) == "two");
  static_assert(stdex::enums::traits<legacy>::name(0) == "alpha");

#if STDEX_ENUMS_NAME_MODE == 0
  static_assert(color_traits::names[0] == "red");
  static_assert(color_traits::names[1] == "green");
  static_assert(color_traits::names[2] == "blue");
  static_assert(inner_traits::names[0] == "one");
  static_assert(inner_traits::names[1] == "two");
  static_assert(stdex::enums::traits<legacy>::names[0] == "alpha");
  static_assert(color_traits::qualified_name(0, 0) == "red");
  static_assert(color_traits::qualified_name(0, 1000) == "red");
#else
  static_assert(color_traits::names[0] == "test_ns::color::red");
  static_assert(color_traits::names[1] == "test_ns::color::green");
  static_assert(color_traits::names[2] == "test_ns::color::blue");
  static_assert(inner_traits::names[0] == "test_ns::holder::inner::one");
  static_assert(inner_traits::names[1] == "test_ns::holder::inner::two");
  static_assert(stdex::enums::traits<legacy>::names[0] == "legacy::alpha");
  static_assert(color_traits::qualified_name(0, 0) == "red");
  static_assert(color_traits::qualified_name(0, 1) == "color::red");
  static_assert(color_traits::qualified_name(0, 2) == "test_ns::color::red");
  static_assert(color_traits::qualified_name(0, 1000) == "test_ns::color::red");
  static_assert(inner_traits::qualified_name(0, 1) == "inner::one");
  static_assert(inner_traits::qualified_name(0, 2) == "holder::inner::one");
  static_assert(inner_traits::qualified_name(0, 1000) == "test_ns::holder::inner::one");
#endif

  static_assert(color_traits::has_zero);
  static_assert(perm_traits::has_zero);
  static_assert(signed_traits::has_zero);
  static_assert(bool_traits::has_zero);
  static_assert(!duplicate_traits::has_zero);
  static_assert(!sparse_traits::has_zero);
  static_assert(!empty_traits::has_zero);

  static_assert(!color_traits::has_duplicates);
  static_assert(duplicate_traits::has_duplicates);

  static_assert(color_traits::is_contiguous);
  static_assert(perm_traits::is_contiguous);
  static_assert(bool_traits::is_contiguous);
  static_assert(!signed_traits::is_contiguous);
  static_assert(!sparse_traits::is_contiguous);
  static_assert(!duplicate_traits::is_contiguous);
  static_assert(!empty_traits::is_contiguous);

  static_assert(perm_traits::is_flags);
  static_assert(bits_traits::is_flags);
  static_assert(sparse_traits::is_flags == false);
  static_assert(!duplicate_traits::is_flags);
  static_assert(!signed_traits::is_flags);
  static_assert(!empty_traits::is_flags);

  static_assert(color_traits::min == color::red);
  static_assert(color_traits::max == color::blue);
  static_assert(color_traits::front == color::red);
  static_assert(color_traits::back == color::blue);
  static_assert(signed_traits::min == signed_values::neg);
  static_assert(signed_traits::max == signed_values::pos);
  static_assert(signed_traits::front == signed_values::neg);
  static_assert(signed_traits::back == signed_values::pos);
  static_assert(duplicate_traits::min == duplicates::first);
  static_assert(duplicate_traits::max == duplicates::third);
  static_assert(duplicate_traits::front == duplicates::first);
  static_assert(duplicate_traits::back == duplicates::third);
  static_assert(empty_traits::min == empty {});
  static_assert(empty_traits::max == empty {});
  static_assert(empty_traits::front == empty {});
  static_assert(empty_traits::back == empty {});

  static_assert(color_traits::bitmask == 3u);
  static_assert(perm_traits::bitmask == 3u);
  static_assert(bits_traits::bitmask == 3u);
  static_assert(sparse_traits::bitmask == 11u);
  static_assert(bool_traits::bitmask == 1u);
  static_assert(empty_traits::bitmask == 0u);

  static_assert(color_traits::single_bit_count == 2);
  static_assert(perm_traits::single_bit_count == 2);
  static_assert(sparse_traits::single_bit_count == 1);
  static_assert(signed_traits::single_bit_count == 0);
  static_assert(duplicate_traits::single_bit_count == 3);
  static_assert(empty_traits::single_bit_count == 0);

  static_assert(color_traits::single_bit_indices[0] == 1);
  static_assert(color_traits::single_bit_indices[1] == 2);
  static_assert(perm_traits::single_bit_indices[0] == 1);
  static_assert(perm_traits::single_bit_indices[1] == 2);
  static_assert(sparse_traits::single_bit_indices[0] == 1);
  static_assert(duplicate_traits::single_bit_indices[0] == 0);
  static_assert(duplicate_traits::single_bit_indices[1] == 1);
  static_assert(duplicate_traits::single_bit_indices[2] == 2);

  static_assert(empty_traits::values.size() == 0);
  static_assert(empty_traits::names.size() == 0);
}

void test_strings()
{
  SECTION("strings");

  CHECK(stdex::enums::to_string(color::red) == "red");
  CHECK(stdex::enums::to_string(color::green) == "green");
  CHECK(stdex::enums::to_string(color::blue) == "blue");
  CHECK(stdex::enums::to_string(signed_values::neg) == "neg");
  CHECK(stdex::enums::to_string(holder::inner::two) == "two");
  CHECK(stdex::enums::to_string(legacy::beta) == "beta");
  CHECK(stdex::enums::to_string(static_cast<color>(42)).empty());
  CHECK(stdex::enums::to_string(empty {}).empty());
  CHECK(stdex::enums::to_string(duplicates::second) == "first");

  CHECK(stdex::enums::to_string_or(color::blue, "?") == "blue");
  CHECK(stdex::enums::to_string_or(static_cast<color>(42), "?") == "?");
  CHECK(stdex::enums::to_string_or(empty {}, "?") == "?");
  CHECK(stdex::enums::to_string_or(duplicates::second, "?") == "first");

  static_assert(stdex::enums::to_fixed_string<color, color::red>().view() == "red");
  static_assert(stdex::enums::to_fixed_string<color, color::blue>().view() == "blue");
  static_assert(stdex::enums::to_fixed_string<duplicates, duplicates::second>().view() == "first");
  static_assert(stdex::enums::fixed_name<color, color::green>.view() == "green");
  static_assert(std::is_same_v<std::remove_cv_t<decltype(stdex::enums::fixed_name<color, color::red>)>,
                               stdex::fixed_string<3>>);

  CHECK(stdex::enums::from_string<color>("red").value_or(color::blue) == color::red);
  CHECK(stdex::enums::from_string<color>("green").value_or(color::red) == color::green);
  CHECK(!stdex::enums::from_string<color>("GREEN").has_value());
  CHECK(!stdex::enums::from_string<color>("test_ns::color::green").has_value());
  CHECK(!stdex::enums::from_string<color>("").has_value());
  CHECK(stdex::enums::from_string<color>("GREEN", stdex::enums::case_insensitive)
          .value_or(color::red) == color::green);
  CHECK(stdex::enums::from_string<color>(
          "GREEN", [](std::string_view input, std::string_view candidate) {
            return input == "GREEN" && candidate == "green";
          })
          .value_or(color::red) == color::green);
  CHECK(stdex::enums::from_string<color, "blue">().value_or(color::red) == color::blue);
  CHECK(!stdex::enums::from_string<color, "purple">().has_value());

  constexpr stdex::fixed_string<5> green_text { "green" };
  CHECK(stdex::enums::from_string<color>(green_text).value_or(color::red) == color::green);

  CHECK(stdex::enums::contains<color>(color::green));
  CHECK(!stdex::enums::contains<color>(static_cast<color>(42)));
  CHECK(stdex::enums::contains<color>(1));
  CHECK(!stdex::enums::contains<color>(42));
  CHECK(stdex::enums::contains<color>("blue"));
  CHECK(!stdex::enums::contains<color>("test_ns::color::blue"));
  CHECK(!stdex::enums::contains<color>("BLUE"));
  CHECK(stdex::enums::contains<color>("BLUE", stdex::enums::case_insensitive));
  CHECK(!stdex::enums::contains<color>("purple"));
  CHECK(stdex::enums::contains<color>(
          "blue", [](std::string_view lhs, std::string_view rhs) { return lhs == rhs; }));
  CHECK(stdex::enums::contains<duplicates>(duplicates::second));
  CHECK(!stdex::enums::contains<duplicates>(static_cast<duplicates>(99)));
}

void test_flags()
{
  SECTION("flags");

  static_assert(std::is_same_v<typename stdex::enums::flags<perm>::enum_type, perm>);
  static_assert(std::is_same_v<typename stdex::enums::flags<perm>::underlying_type, unsigned>);
  static_assert(std::is_same_v<typename stdex::enums::flags<perm>::unsigned_type, unsigned>);

  constexpr stdex::enums::flags<perm> none {};
  static_assert(none.empty());
  static_assert(!none.any());
  static_assert(none.is_zero());
  static_assert(!static_cast<bool>(none));
  static_assert(none.count() == 0);
  static_assert(none.bits() == 0);
  static_assert(none.to_underlying() == 0);
  static_assert(none.valid());
  static_assert(none == stdex::enums::flags<perm>::none());

  constexpr stdex::enums::flags<perm> read { perm::read };
  static_assert(!read.empty());
  static_assert(read.any());
  static_assert(!read.is_zero());
  static_assert(static_cast<bool>(read));
  static_assert(read.count() == 1);
  static_assert(read.bits() == 1u);
  static_assert(read.to_underlying() == 1u);
  static_assert(read.valid());

  constexpr auto all = stdex::enums::flags<perm>::all();
  static_assert(all.bits() == 3u);
  static_assert(all.count() == 2);
  static_assert(stdex::enums::flags<perm>::from_underlying(2).bits() == 2u);
  static_assert(stdex::enums::flags<perm>::from_bits(3).valid());
  static_assert(!stdex::enums::flags<perm>::from_bits(8).valid());
  static_assert(stdex::enums::flags<perm>::from_bits(8).bits() == 8u);

  constexpr auto rw = stdex::enums::make_flags(perm::read, perm::write);
  static_assert(rw == all);
  static_assert(stdex::enums::make_flags(perm::read).bits() == 1u);
  static_assert(stdex::enums::make_flags(bits::read, bits::write).bits() == 3u);

  stdex::enums::flags<perm> initialized { perm::read, perm::write };
  CHECK(initialized == all);

  stdex::enums::flags<perm> assigned = perm::read;
  CHECK(assigned == read);
  assigned |= stdex::enums::flags<perm> { perm::write };
  CHECK(assigned == all);
  assigned &= stdex::enums::flags<perm> { perm::write };
  CHECK(assigned == stdex::enums::flags<perm> { perm::write });
  assigned ^= stdex::enums::flags<perm> { perm::read };
  CHECK(assigned == all);

  CHECK((stdex::enums::flags<perm> { perm::read } | stdex::enums::flags<perm> { perm::write }) == all);
  CHECK((all & stdex::enums::flags<perm> { perm::read }) == read);
  CHECK((all ^ stdex::enums::flags<perm> { perm::read }) == stdex::enums::flags<perm> { perm::write });
  CHECK((~read) == stdex::enums::flags<perm> { perm::write });
  CHECK((~all).empty());
  CHECK((~none) == all);

  static_assert(all.test(perm::read));
  static_assert(all.test(perm::all));
  static_assert(!read.test(perm::write));
  static_assert(all.test(stdex::enums::flags<perm> { perm::read }));
  static_assert(!read.test(all));
  static_assert(all.test(stdex::enums::flags<perm>::none()));
  static_assert(all.test_any(perm::read));
  static_assert(!none.test_any(perm::read));
  static_assert(read.test_any(all));
  static_assert(!none.test_any(stdex::enums::flags<perm>::none()));
  static_assert(all.test(perm::none));
  static_assert(!all.test_any(perm::none));

  static_assert(stdex::enums::contains(all, perm::read));
  static_assert(stdex::enums::contains(all, stdex::enums::flags<perm> { perm::read }));
  static_assert(stdex::enums::contains(all, stdex::enums::flags<perm>::none()));
  static_assert(!stdex::enums::contains(read, all));

  auto set = stdex::enums::flags<perm>::none();
  set.set(perm::read);
  CHECK(set == read);
  set.set(perm::read, false);
  CHECK(set.empty());
  set.set(perm::write).set(perm::read);
  CHECK(set == all);
  set.reset(perm::read);
  CHECK(set == stdex::enums::flags<perm> { perm::write });
  set.flip(perm::read);
  CHECK(set == all);
  set.flip(perm::read);
  CHECK(set == stdex::enums::flags<perm> { perm::write });

  auto full = stdex::enums::flags<perm>::from_bits(0xFu);
  full.set();
  CHECK(full == all);
  full.reset();
  CHECK(full.empty());
  full.set();
  full.flip();
  CHECK(full.empty());

  auto normalized = stdex::enums::flags<perm>::from_bits(0xFu).normalized();
  CHECK(normalized == all);
  CHECK(normalized.valid());
  CHECK(stdex::enums::flags<perm>::from_bits(8).count() == 1);
}

void test_format_flags()
{
  SECTION("format flags");

  CHECK(stdex::enums::format_flags(stdex::enums::flags<perm>::all()) == "all");
  CHECK(stdex::enums::format_flags(stdex::enums::flags<perm>::none()) == "none");
  CHECK(stdex::enums::format_flags(stdex::enums::flags<perm> { perm::read }) == "read");
  CHECK(stdex::enums::format_flags(stdex::enums::make_flags(bits::read, bits::write)) == "read|write");
  CHECK(stdex::enums::format_flags(stdex::enums::make_flags(bits::read, bits::write), ',') == "read,write");
  CHECK(stdex::enums::format_flags(stdex::enums::flags<perm>::from_bits(8)).empty());
  CHECK(stdex::enums::format_flags(stdex::enums::flags<bits>::from_bits(8)).empty());
  CHECK(stdex::enums::format_flags_or(stdex::enums::flags<perm>::from_bits(8), "?") == "?");
  CHECK(stdex::enums::format_flags_or(stdex::enums::make_flags(bits::read, bits::write), "?", ',')
        == "read,write");
  CHECK(stdex::enums::format_flags_or(stdex::enums::flags<perm>::none(), "?") == "none");
}

void test_parse_flags()
{
  SECTION("parse flags");

  auto const rw = stdex::enums::make_flags(bits::read, bits::write);
  auto const parsed = stdex::enums::from_string<bits>("read|write", '|');
  CHECK(parsed.has_value());
  CHECK(parsed.has_value() && *parsed == rw);
  CHECK(stdex::enums::from_string<bits>("none", '|').has_value());
  CHECK(stdex::enums::from_string<bits>("none", '|').value_or(rw) == stdex::enums::flags<bits>::none());
  CHECK(!stdex::enums::from_string<bits>("read|nope", '|').has_value());
  CHECK(!stdex::enums::from_string<bits>("", '|').has_value());
  CHECK(!stdex::enums::from_string<bits>("read|", '|').has_value());

  auto const insensitive = stdex::enums::from_string<bits>("READ|WRITE", '|', stdex::enums::case_insensitive);
  CHECK(insensitive.has_value());
  CHECK(insensitive.has_value() && *insensitive == rw);

  auto const custom = stdex::enums::from_string<bits>(
    "read|write", '|', [](std::string_view lhs, std::string_view rhs) { return lhs == rhs; });
  CHECK(custom.has_value());
  CHECK(custom.has_value() && *custom == rw);

  auto const compile_time = stdex::enums::from_string<bits, "read|write">('|');
  CHECK(compile_time.has_value());
  CHECK(compile_time.has_value() && *compile_time == rw);

  constexpr stdex::fixed_string<10> text { "read|write" };
  auto const runtime = stdex::enums::from_string<bits>(text, '|');
  CHECK(runtime.has_value());
  CHECK(runtime.has_value() && *runtime == rw);
}

void test_lookup()
{
  SECTION("lookup");

  CHECK(stdex::enums::from_underlying<color>(0).value_or(color::blue) == color::red);
  CHECK(stdex::enums::from_underlying<color>(1).value_or(color::red) == color::green);
  CHECK(stdex::enums::from_underlying<color>(2).value_or(color::red) == color::blue);
  CHECK(!stdex::enums::from_underlying<color>(42).has_value());
  CHECK(stdex::enums::from_underlying<duplicates>(1).value_or(duplicates::third) == duplicates::first);
  CHECK(stdex::enums::from_underlying<signed_values>(-2).value_or(signed_values::zero) == signed_values::neg);
  CHECK(stdex::enums::from_underlying<bool_enum>(true).value_or(bool_enum::no) == bool_enum::yes);

  CHECK(stdex::enums::from_index<color>(0).value_or(color::blue) == color::red);
  CHECK(stdex::enums::from_index<color>(1).value_or(color::red) == color::green);
  CHECK(stdex::enums::from_index<color>(2).value_or(color::red) == color::blue);
  CHECK(!stdex::enums::from_index<color>(3).has_value());
  CHECK(!stdex::enums::from_index<empty>(0).has_value());

  CHECK(stdex::enums::to_index<color>(color::red).value_or(99) == 0);
  CHECK(stdex::enums::to_index<color>(color::green).value_or(99) == 1);
  CHECK(stdex::enums::to_index<color>(color::blue).value_or(99) == 2);
  CHECK(!stdex::enums::to_index<color>(static_cast<color>(42)).has_value());
  CHECK(stdex::enums::to_index<duplicates>(duplicates::second).value_or(99) == 0);
  CHECK(!stdex::enums::to_index<empty>(empty {}).has_value());

  CHECK(stdex::enums::distance(color::red, color::blue).value_or(99) == 2);
  CHECK(stdex::enums::distance(color::blue, color::red).value_or(99) == 2);
  CHECK(stdex::enums::distance(color::green, color::green).value_or(99) == 0);
  CHECK(!stdex::enums::distance(color::red, static_cast<color>(42)).has_value());
  CHECK(stdex::enums::distance(duplicates::second, duplicates::third).value_or(99) == 2);
}

void test_traversal()
{
  SECTION("traversal");

  CHECK(stdex::enums::next(color::red).value_or(color::blue) == color::green);
  CHECK(stdex::enums::prev(color::blue).value_or(color::red) == color::green);
  CHECK(!stdex::enums::next(color::blue).has_value());
  CHECK(!stdex::enums::prev(color::red).has_value());
  CHECK(stdex::enums::next(color::red, 2).value_or(color::blue) == color::blue);
  CHECK(!stdex::enums::next(color::red, 3).has_value());
  CHECK(stdex::enums::prev(color::blue, 2).value_or(color::blue) == color::red);
  CHECK(stdex::enums::next(color::green, 0).value_or(color::red) == color::green);
  CHECK(stdex::enums::prev(color::green, 0).value_or(color::red) == color::green);
  CHECK(!stdex::enums::next(color::red, -1).has_value());
  CHECK(!stdex::enums::prev(color::blue, -1).has_value());
  CHECK(stdex::enums::prev(color::green, -1).value_or(color::red) == color::blue);
  CHECK(stdex::enums::next(color::green, -1).value_or(color::blue) == color::red);
  CHECK(!stdex::enums::next(static_cast<color>(42)).has_value());
  CHECK(!stdex::enums::prev(static_cast<color>(42)).has_value());
  CHECK(!stdex::enums::next(empty {}).has_value());
  CHECK(!stdex::enums::prev(empty {}).has_value());

  CHECK(stdex::enums::cyclic_next(color::blue) == color::red);
  CHECK(stdex::enums::cyclic_prev(color::red) == color::blue);
  CHECK(stdex::enums::cyclic_next(color::green, 2) == color::red);
  CHECK(stdex::enums::cyclic_prev(color::green, 2) == color::blue);
  CHECK(stdex::enums::cyclic_next(color::green, -1) == color::red);
  CHECK(stdex::enums::cyclic_prev(color::green, -1) == color::blue);
  CHECK(stdex::enums::cyclic_next(color::red, 0) == color::red);
  CHECK(stdex::enums::cyclic_next(color::red, 6) == color::red);
  CHECK(stdex::enums::cyclic_prev(color::red, 6) == color::red);
}

void test_for_each_and_visit()
{
  SECTION("for_each and visit");

  std::vector<color> order;
  stdex::enums::for_each<color>([&](color value) { order.push_back(value); });
  CHECK(order.size() == 3);
  CHECK(order.size() == 3 && order[0] == color::red && order[1] == color::green && order[2] == color::blue);

  std::vector<std::string_view> names;
  stdex::enums::for_each<color>([&](color value) { names.push_back(stdex::enums::to_string(value)); });
  CHECK(names.size() == 3);
  CHECK(names.size() == 3 && names[0] == "red" && names[1] == "green" && names[2] == "blue");

  std::size_t empty_count = 0;
  stdex::enums::for_each<empty>([&](empty) { ++empty_count; });
  CHECK(empty_count == 0);

  auto const selected = stdex::enums::visit(
    [](auto value) -> std::string_view {
      if constexpr (decltype(value)::value == color::green) {
        return "green";
      } else if constexpr (decltype(value)::value == color::blue) {
        return "blue";
      } else {
        return "red";
      }
    },
    color::green);
  CHECK(selected == "green");

  auto const visited_value = stdex::enums::visit(
    [](color value) { return value == color::blue; }, color::blue);
  CHECK(visited_value);

  auto const underlying = stdex::enums::visit<int>(
    [](auto value) { return static_cast<int>(std::to_underlying(decltype(value)::value)); },
    color::blue);
  CHECK(underlying == 2);

  bool void_visited = false;
  stdex::enums::visit<void>(
    [&](auto value) {
      void_visited = true;
      CHECK(decltype(value)::value == color::blue);
    },
    color::blue);
  CHECK(void_visited);

  int implicit_void_calls = 0;
  stdex::enums::visit([&](auto) { ++implicit_void_calls; }, color::red);
  CHECK(implicit_void_calls == 1);
}

void test_format_and_streams()
{
  SECTION("format and streams");

  CHECK(std::format("{}", color::green) == "green");
  CHECK(std::format("{}", static_cast<color>(42)) == "42");
  CHECK(std::format("{}", signed_values::neg) == "neg");
  CHECK(std::format("{}", static_cast<signed_values>(-1)) == "-1");
  CHECK(std::format("{}", stdex::enums::flags<perm>::all()) == "all");
  CHECK(std::format("{}", stdex::enums::make_flags(bits::read, bits::write)) == "read|write");
  CHECK(std::format("{}", stdex::enums::flags<perm>::from_bits(8)) == "8");

  std::ostringstream os;
  os << color::green;
  CHECK(os.str() == "green");
  os.str("");
  os << static_cast<color>(42);
  CHECK(os.str() == "42");
  os.str("");
  os << signed_values::neg;
  CHECK(os.str() == "neg");
  os.str("");
  os << static_cast<signed_values>(-1);
  CHECK(os.str() == "-1");
  os.str("");
  os << stdex::enums::flags<perm>::all();
  CHECK(os.str() == "all");
  os.str("");
  os << stdex::enums::make_flags(bits::read, bits::write);
  CHECK(os.str() == "read|write");
  os.str("");
  os << stdex::enums::flags<perm>::from_bits(8);
  CHECK(os.str() == "8");

  std::istringstream is("blue");
  color parsed_color = color::red;
  is >> parsed_color;
  CHECK(!is.fail());
  CHECK(parsed_color == color::blue);

  std::istringstream bad("purple");
  color unchanged_color = color::green;
  bad >> unchanged_color;
  CHECK(bad.fail());
  CHECK(unchanged_color == color::green);

  std::istringstream qualified_bad("test_ns::color::blue");
  color qualified_unchanged = color::red;
  qualified_bad >> qualified_unchanged;
  CHECK(qualified_bad.fail());
  CHECK(qualified_unchanged == color::red);

  std::istringstream fis("read|write");
  stdex::enums::flags<bits> parsed_flags;
  fis >> parsed_flags;
  CHECK(!fis.fail());
  CHECK(parsed_flags == stdex::enums::make_flags(bits::read, bits::write));

  std::istringstream fbad("read|nope");
  stdex::enums::flags<bits> unchanged_flags = bits::none;
  fbad >> unchanged_flags;
  CHECK(fbad.fail());
  CHECK(unchanged_flags == stdex::enums::flags<bits>::none());
}
} // namespace

#if STDEX_ENUMS_NAME_MODE == 2
constexpr std::size_t count_occurrences(std::string_view text, std::string_view needle) noexcept
{
  std::size_t count = 0;
  for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string_view::npos; pos += needle.size()) {
    ++count;
  }
  return count;
}
#endif

template <class E>
void verify_qualified();

namespace ns
{
namespace
{
template <class T, class A = std::allocator<T>>
struct s
{
  struct
  {
    void foo(int, double) const noexcept
    {
      auto lambda = [] {
        union
        {
          enum
          {
            red
          } color;
        } u;
        verify_qualified<decltype(u.color)>();
        return u;
      };
      lambda();
    }
  } m;
};
} // namespace
} // namespace ns

template <class E>
void verify_qualified()
{
  static_assert(stdex::enums::traits<E>::count == 1);
  static_assert(stdex::enums::traits<E>::name(0) == "red");

#if STDEX_ENUMS_NAME_MODE == 2
  using stdex::enums::to_qualified_string;
  using traits = stdex::enums::traits<E>;

  constexpr std::string_view depth0 = to_qualified_string(E::red, 0);
  constexpr std::string_view depth1 = to_qualified_string(E::red, 1);
  constexpr std::string_view depth2 = to_qualified_string(E::red, 2);
  constexpr std::string_view depth3 = to_qualified_string(E::red, 3);
  constexpr std::string_view depth4 = to_qualified_string(E::red, 4);
  constexpr std::string_view depth5 = to_qualified_string(E::red, 5);
  constexpr std::string_view depth6 = to_qualified_string(E::red, 6);
  constexpr std::string_view depth7 = to_qualified_string(E::red, 7);
  constexpr std::string_view full   = to_qualified_string(E::red, 8);

  static_assert(depth0 == "red");
  static_assert(depth1 == "{enum-anonymous}::red");
  static_assert(depth2 == "{union-anonymous}::{enum-anonymous}::red");
  static_assert(depth3 == "{lambda-anonymous}::{union-anonymous}::{enum-anonymous}::red");
  static_assert(depth4 ==
                "void foo(int, double) const noexcept::{lambda-anonymous}::{union-anonymous}::{enum-anonymous}::red");
  static_assert(depth5 ==
                "{struct-anonymous}::void foo(int, double) const noexcept::{lambda-anonymous}::{union-anonymous}::{enum-anonymous}::red");
  static_assert(depth6 ==
                "s<int, std::allocator<int>>::{struct-anonymous}::void foo(int, double) const noexcept::{lambda-anonymous}::{union-anonymous}::{enum-anonymous}::red");
  static_assert(depth7 ==
                "{namespace-anonymous}::s<int, std::allocator<int>>::{struct-anonymous}::void foo(int, double) const noexcept::{lambda-anonymous}::{union-anonymous}::{enum-anonymous}::red");
  static_assert(full ==
                "ns::{namespace-anonymous}::s<int, std::allocator<int>>::{struct-anonymous}::void foo(int, double) const noexcept::{lambda-anonymous}::{union-anonymous}::{enum-anonymous}::red");

  static_assert(to_qualified_string(E::red, 1000) == full);
  static_assert(traits::names[0] == full);
  static_assert(traits::qualified_name(0, 0) == "red");
  static_assert(traits::qualified_name(0, 1000) == full);
  static_assert(count_occurrences(full, "{lambda-anonymous}") == 1);
  static_assert(full.find("[with ") == std::string_view::npos);
  static_assert(!full.starts_with("::"));
  static_assert(to_qualified_string(static_cast<E>(99)).empty());
#elif STDEX_ENUMS_NAME_MODE == 0
  static_assert(stdex::enums::traits<E>::names[0] == "red");
#endif
}

namespace
{
void test_qualified_named()
{
#if STDEX_ENUMS_NAME_MODE != 0
  SECTION("qualified named enums");
  using stdex::enums::to_qualified_string;
  using stdex::enums::traits;

  static_assert(to_qualified_string(color::red, 0) == "red");
  static_assert(to_qualified_string(color::red, 1) == "color::red");
  static_assert(to_qualified_string(color::red, 2) == "test_ns::color::red");
  static_assert(to_qualified_string(color::red, 1000) == "test_ns::color::red");

  CHECK(to_qualified_string(color::green, 2) == "test_ns::color::green");
  CHECK(traits<color>::names[0] == "test_ns::color::red");
  CHECK(traits<color>::name(0) == "red");
  CHECK(traits<color>::qualified_name(0, 1) == "color::red");

  auto const full = traits<color>::names[0];
  auto const leaf = traits<color>::name(0);
  CHECK(leaf.data() >= full.data());
  CHECK(leaf.data() + leaf.size() == full.data() + full.size());

  CHECK(to_qualified_string(test_ns::holder::inner::one, 0) == "one");
  CHECK(to_qualified_string(test_ns::holder::inner::one, 1) == "inner::one");
  CHECK(to_qualified_string(test_ns::holder::inner::one, 2) == "holder::inner::one");
  CHECK(to_qualified_string(test_ns::holder::inner::one, 1000) == "test_ns::holder::inner::one");

  CHECK(to_qualified_string(alpha, 1) == "legacy::alpha");
  CHECK(to_qualified_string(alpha, 1000) == "legacy::alpha");
  CHECK(traits<legacy>::names[0] == "legacy::alpha");
  CHECK(!traits<legacy>::names[0].starts_with("::"));

  CHECK(to_qualified_string(static_cast<color>(99)).empty());
#endif
}

template <class E>
concept has_qualified_name = requires(E value) {
  stdex::enums::to_qualified_string(value);
};

void test_mode_zero()
{
#if STDEX_ENUMS_NAME_MODE == 0
  SECTION("mode 0 surface");
  static_assert(!has_qualified_name<color>);
  static_assert(stdex::enums::traits<color>::names[0] == "red");
  static_assert(stdex::enums::traits<color>::name(0) == "red");
  CHECK(stdex::enums::traits<color>::qualified_name(0, 1000) == "red");
#else
  static_assert(has_qualified_name<color>);
#endif
}

#if STDEX_ENUMS_NAME_MODE != 0
std::string_view g_saved_view;

void save_qualified_view()
{
  g_saved_view = stdex::enums::to_qualified_string(color::green, 1000);
}

void test_static_storage()
{
  SECTION("static storage");
  save_qualified_view();
  CHECK(g_saved_view == "test_ns::color::green");
  CHECK(g_saved_view.data() == stdex::enums::traits<color>::names[1].data());
}
#endif
} // namespace

int main()
{
  test_concepts_and_entry();
  test_traits();
  test_strings();
  test_flags();
  test_format_flags();
  test_parse_flags();
  test_lookup();
  test_traversal();
  test_for_each_and_visit();
  test_format_and_streams();
  test_qualified_named();
  test_mode_zero();

#if STDEX_ENUMS_NAME_MODE != 0
  test_static_storage();
#endif

  ns::s<int> const s;
  s.m.foo(int {}, double {});

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
