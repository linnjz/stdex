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

// test_constant_wrapper.cpp
//
// Acceptance for stdex::constant_wrapper / stdex::cw (P2781R9):
//   - value_type / type / value and implicit conversion;
//   - array and string-literal NTTPs (via the cw_fixed_value carrier);
//   - every overloadable operator, including call, index and pseudo-mutators;
//   - SFINAE conditions and short-circuit preservation for && / ||;
//   - interoperability with std::integral_constant and ADL through the
//     wrapped type's namespace;
//   - preservation of constant-expression capability across function calls.

#include <array>
#include <compare>
#include <cstddef>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "constant_wrapper.hpp"

namespace
{
int g_pass = 0;
int g_fail = 0;

#define CHECK(...)                                                                    \
  do {                                                                                \
    if (__VA_ARGS__) {                                                                \
      ++g_pass;                                                                       \
    } else {                                                                          \
      ++g_fail;                                                                       \
      std::fprintf(stderr, "  [FAIL] %s:%d  %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
    }                                                                                 \
  } while (0)

#define SECTION(name) std::printf("\n=== %s ===\n", name)

template <class T>
using bare = std::remove_cvref_t<T>;

// ---------------------------------------------------------------------------
// Types used by the compile-time checks.
// ---------------------------------------------------------------------------

struct point
{
  int x;
  int y;

  friend constexpr bool operator== (point const &, point const &) = default;
};

struct ordering
{
  int value;

  [[maybe_unused]] friend constexpr auto operator<=> (ordering const &, ordering const &) = default;
  [[maybe_unused]] friend constexpr bool operator== (ordering const &, ordering const &)  = default;
};

struct ordered
{
  int value;

  [[maybe_unused]] friend constexpr ordering operator<=> (ordered const &lhs, ordered const &rhs) { return { lhs.value - rhs.value }; }

  [[maybe_unused]] friend constexpr bool operator== (ordered const &, ordered const &) = default;
};

struct logical
{
  bool value;

  [[maybe_unused]] friend constexpr logical operator&& (logical lhs, logical rhs) { return { lhs.value && rhs.value }; }

  [[maybe_unused]] friend constexpr logical operator|| (logical lhs, logical rhs) { return { lhs.value || rhs.value }; }

  [[maybe_unused]] friend constexpr bool operator== (logical const &, logical const &) = default;
};

struct functor
{
  constexpr int operator() (int a, int b) const { return a + b; }
};

struct indexable
{
  int data[3];

  constexpr int operator[] (int index) const { return data[index]; }

  [[maybe_unused]] friend constexpr bool operator== (indexable const &, indexable const &) = default;
};

struct member_holder
{
  int value;
  int other;
};

struct weirdo
{
  constexpr int operator++ () const { return 1; }

  constexpr int operator++ (int) const { return 2; }

  constexpr int operator-- () const { return 3; }

  constexpr int operator-- (int) const { return 4; }
};

struct expression
{
  int tag;

  friend constexpr bool operator== (expression const &, expression const &) = default;
};

struct variable
{
  int id;

  friend constexpr expression operator+= (variable lhs, variable rhs) { return { lhs.id + rhs.id }; }
};

namespace adl_probe
{
struct token
{
  char value;
};

inline std::ostream &operator<< (std::ostream &os, token const &t)
{
  return os << t.value;
}
} // namespace adl_probe

// ---------------------------------------------------------------------------
// Core type properties.
// ---------------------------------------------------------------------------

static_assert(std::is_same_v<stdex::constant_wrapper<42>::value_type, int>);
static_assert(std::is_same_v<stdex::constant_wrapper<42>::type, stdex::constant_wrapper<42>>);
static_assert(std::is_same_v<decltype(stdex::constant_wrapper<42>::value), int const &>);
static_assert(stdex::constant_wrapper<42>::value == 42);

static_assert(std::is_same_v<decltype(stdex::cw<42>), stdex::constant_wrapper<42> const>);
static_assert(std::is_same_v<stdex::constant_wrapper<42>, stdex::constant_wrapper<42, int>>);
static_assert(std::is_empty_v<stdex::constant_wrapper<42>>);
static_assert(std::is_trivially_copyable_v<stdex::constant_wrapper<42>>);
static_assert(std::is_default_constructible_v<stdex::constant_wrapper<42>>);
static_assert(std::is_convertible_v<stdex::constant_wrapper<42>, int>);
static_assert(std::is_convertible_v<stdex::constant_wrapper<42>, long>);
static_assert(noexcept(static_cast<int>(stdex::cw<42>)));

constexpr int forty_two = 42;
static_assert(std::is_same_v<stdex::constant_wrapper<&forty_two>::value_type, int const *>);
static_assert(*stdex::cw<&forty_two> == 42);

// ---------------------------------------------------------------------------
// Array and string-literal NTTPs.
// ---------------------------------------------------------------------------

static_assert(std::is_same_v<decltype(stdex::cw<"foo">), stdex::constant_wrapper<"foo"> const>);
static_assert(std::is_same_v<stdex::constant_wrapper<"foo">::value_type, char const[4]>);
static_assert(std::is_same_v<decltype(stdex::constant_wrapper<"foo">::value), char const (&)[4]>);
static_assert(stdex::constant_wrapper<"foo">::value[0] == 'f');
static_assert(stdex::constant_wrapper<"foo">::value[3] == '\0');

constexpr int numbers[3] = { 1, 2, 3 };
static_assert(std::is_same_v<stdex::constant_wrapper<numbers>::value_type, int const[3]>);
static_assert(stdex::cw<numbers>.value[1] == 2);
static_assert(stdex::cw<numbers>[stdex::cw<2>] == 3);

constexpr std::array<int, 3> std_array { 1, 2, 3 };
static_assert(stdex::cw<std_array>[stdex::cw<1>] == 2);

constexpr auto &literal_ref = static_cast<char const (&)[4]>(stdex::cw<"foo">);
static_assert(literal_ref[1] == 'o');
static_assert(stdex::cw<"foo"> == stdex::cw<"foo">);

template <stdex::constant_wrapper<42> W>
struct wrapped_constant
{
  static constexpr int value = W.value;
};

static_assert(wrapped_constant<stdex::cw<42>>::value == 42);

// ---------------------------------------------------------------------------
// Unary operators.
// ---------------------------------------------------------------------------

static_assert(+stdex::cw<5> == 5);
static_assert(-stdex::cw<5> == -5);
static_assert(~stdex::cw<0> == ~0);
static_assert(!stdex::cw<false>);
static_assert(stdex::cw<true>);

static_assert(std::is_same_v<decltype(-stdex::cw<5>), stdex::constant_wrapper<-5>>);
static_assert(noexcept(-stdex::cw<5>));

template <class T>
concept has_unary_minus = requires (T t) { -t; };
static_assert(has_unary_minus<decltype(stdex::cw<5>)>);
static_assert(!has_unary_minus<decltype(stdex::cw<"foo">)>);

constexpr auto address_of_value = &stdex::cw<42>;
static_assert(*address_of_value.value == 42);

// ---------------------------------------------------------------------------
// Binary arithmetic, bitwise and shift operators.
// ---------------------------------------------------------------------------

static_assert(stdex::cw<5> + stdex::cw<3> == 8);
static_assert(stdex::cw < 5 > -stdex::cw<3> == 2);
static_assert(stdex::cw<5> * stdex::cw<3> == 15);
static_assert(stdex::cw<6> / stdex::cw<3> == 2);
static_assert(stdex::cw<7> % stdex::cw<3> == 1);
static_assert((stdex::cw<1> << stdex::cw<3>) == 8);
static_assert((stdex::cw<8> >> stdex::cw<2>) == 2);
static_assert((stdex::cw<6> & stdex::cw<3>) == 2);
static_assert((stdex::cw<6> | stdex::cw<3>) == 7);
static_assert((stdex::cw<6> ^ stdex::cw<3>) == 5);

static_assert(std::is_same_v<decltype(stdex::cw<42> - stdex::cw<13u>), stdex::constant_wrapper<29u>>);
static_assert(std::is_same_v<decltype(stdex::cw<42> + stdex::cw<13>), stdex::constant_wrapper<55>>);
static_assert(std::is_same_v<decltype(stdex::cw<1.5> + stdex::cw<2.5>), stdex::constant_wrapper<4.0>>);
static_assert(noexcept(stdex::cw<1> + stdex::cw<2>));

template <class T>
concept has_plus = requires (T lhs, T rhs) { lhs + rhs; };
static_assert(has_plus<decltype(stdex::cw<1>)>);
static_assert(!has_plus<decltype(stdex::cw<point { 1, 2 }>)>);

// ---------------------------------------------------------------------------
// Comparisons.
// ---------------------------------------------------------------------------

static_assert(stdex::cw<1> == stdex::cw<1>);
static_assert(stdex::cw<1> != stdex::cw<2>);
static_assert(stdex::cw<1> < stdex::cw<2>);
static_assert(stdex::cw<1> <= stdex::cw<1>);
static_assert(stdex::cw<2> > stdex::cw<1>);
static_assert(stdex::cw<2> >= stdex::cw<2>);

static_assert(std::is_same_v<decltype(stdex::cw<1> == stdex::cw<2>), stdex::constant_wrapper<false>>);
static_assert(stdex::cw<ordered { 1 }> <=> stdex::cw<ordered { 2 }> == ordering { -1 });
static_assert((stdex::cw<1> <=> stdex::cw<2>) == std::strong_ordering::less);

static_assert(stdex::cw<point { 1, 2 }> == stdex::cw<point { 1, 2 }>);
static_assert(stdex::cw<point { 1, 2 }> != stdex::cw<point { 2, 1 }>);

// ---------------------------------------------------------------------------
// && and ||: only overloaded when the operands are not bool-convertible.
// ---------------------------------------------------------------------------

static_assert(stdex::cw<true> && stdex::cw<true>);
static_assert(!(stdex::cw<true> && stdex::cw<false>) );
static_assert(stdex::cw<false> || stdex::cw<true>);
static_assert(std::is_same_v<decltype(stdex::cw<true> && stdex::cw<true>), bool>);
static_assert(std::is_same_v<decltype(stdex::cw<false> || stdex::cw<true>), bool>);

static_assert(std::is_same_v<decltype(stdex::cw<logical { true }> && stdex::cw<logical { true }>), stdex::constant_wrapper<logical { true }>>);
static_assert((stdex::cw<logical { true }> && stdex::cw<logical { false }>) .value == logical { false });
static_assert((stdex::cw<logical { false }> || stdex::cw<logical { true }>) .value == logical { true });

// Regression test for P2781R9 [6]: user-defined operator&& must not suppress
// short-circuiting of the built-in operator for bool-convertible operands.
struct empty_range
{
  constexpr int *begin() const { return nullptr; }

  struct sentinel
  {
    [[maybe_unused]] friend constexpr auto operator== (int *, sentinel) { return stdex::cw<true>; }

    friend constexpr auto operator!= (int *, sentinel) { return stdex::cw<false>; }
  };

  constexpr sentinel end() const { return {}; }
};

inline constexpr auto true_predicate = [](int) { return stdex::cw<true>; };

template <class Range, class Predicate>
constexpr auto find_if(Range &&range, Predicate predicate)
{
  auto it = range.begin();
  while (it != range.end() && predicate(*it)) {
    ++it;
  }
  return it;
}

static_assert(find_if(empty_range {}, true_predicate) == nullptr);

// ---------------------------------------------------------------------------
// operator->*, operator() and operator[].
// ---------------------------------------------------------------------------

inline constexpr member_holder holder { 42, 7 };
inline constexpr auto member_pointer = stdex::cw<&member_holder::value>;
inline constexpr auto object_pointer = stdex::cw<&holder>;
static_assert((object_pointer->*member_pointer).value == 42);
static_assert((std::integral_constant<member_holder const *, &holder> {}->*member_pointer).value == 42);
static_assert((object_pointer->*std::integral_constant<int member_holder::*, &member_holder::value> {}).value == 42);

enum class color
{
  red,
  green,
  blue
};
static_assert(stdex::cw<color::green> == stdex::cw<color::green>);
static_assert(stdex::cw<color::green> != stdex::cw<color::blue>);

static_assert(stdex::cw<functor {}>(stdex::cw<20>, stdex::cw<22>) == 42);
static_assert(std::is_same_v<decltype(stdex::cw<functor {}>(stdex::cw<20>, stdex::cw<22>)), stdex::constant_wrapper<42>>);

struct nullary_functor
{
  constexpr int operator() () const { return 42; }
};

static_assert(stdex::cw<nullary_functor {}>() == 42);

struct array_functor
{
  char data[3];

  constexpr bool operator() (char value) const { return data[0] == value; }
};

static_assert(stdex::cw<array_functor {
                  { 'a', 'b', 'c' }
}>(stdex::cw<'a'>));

constexpr int add(int lhs, int rhs)
{
  return lhs + rhs;
}

static_assert(stdex::cw<&add>(stdex::cw<20>, stdex::cw<22>) == 42);

static_assert(stdex::cw<"hello">[stdex::cw<0>] == 'h');
static_assert(stdex::cw<"hello">[stdex::cw<4>] == 'o');
static_assert(stdex::cw<indexable {
                  { 1, 2, 3 }
}>[stdex::cw<2>] == 3);

template <class T>
concept has_arrow_star = requires (T t) { t->*t; };
static_assert(!has_arrow_star<decltype(stdex::cw<1>)>);

// ---------------------------------------------------------------------------
// Pseudo-mutators.
// ---------------------------------------------------------------------------

static_assert(++stdex::cw<41> == 42);
static_assert((stdex::cw<41> ++) == 41);
static_assert(--stdex::cw<41> == 40);
static_assert((stdex::cw<41> --) == 41);

static_assert((stdex::cw<41> += stdex::cw<1>) == 42);
static_assert((stdex::cw<41> -= stdex::cw<1>) == 40);
static_assert((stdex::cw<41> *= stdex::cw<2>) == 82);
static_assert((stdex::cw<42> /= stdex::cw<2>) == 21);
static_assert((stdex::cw<41> %= stdex::cw<2>) == 1);
static_assert((stdex::cw<6> &= stdex::cw<3>) == 2);
static_assert((stdex::cw<6> |= stdex::cw<3>) == 7);
static_assert((stdex::cw<6> ^= stdex::cw<3>) == 5);
static_assert((stdex::cw<1> <<= stdex::cw<3>) == 8);
static_assert((stdex::cw<8> >>= stdex::cw<2>) == 2);

static_assert(++stdex::cw<weirdo {}> == 1);
static_assert(stdex::cw<weirdo {}> ++== 2);
static_assert(--stdex::cw<weirdo {}> == 3);
static_assert(stdex::cw<weirdo {}> --== 4);
static_assert((stdex::cw<variable { 1 }> += stdex::cw<variable { 2 }>) .value == expression { 3 });

static_assert((stdex::cw<41> = stdex::cw<42>) == 42);
static_assert((stdex::cw<point { 1, 2 }> = stdex::cw<point { 3, 4 }>) .value == point { 3, 4 });
static_assert((stdex::cw<41> = std::integral_constant<int, 42> {}) == 42);

template <class T>
concept has_assignment = requires (T t) { t = stdex::cw<1>; };
static_assert(has_assignment<decltype(stdex::cw<41>)>);
static_assert(!has_assignment<decltype(stdex::cw<"foo">)>);

// ---------------------------------------------------------------------------
// std::integral_constant interoperability.
// ---------------------------------------------------------------------------

static_assert(stdex::cw<42> + std::integral_constant<int, 1> {} == 43);
static_assert(std::integral_constant<int, 42> {} - stdex::cw<13> == 29);
static_assert(stdex::cw<42> == std::integral_constant<int, 42> {});
static_assert(std::integral_constant<int, 42> {} == stdex::cw<42>);
static_assert(stdex::cw<&add>(std::integral_constant<int, 20> {}, std::integral_constant<int, 22> {}) == 42);
static_assert(stdex::cw<"hello">[std::integral_constant<int, 1> {}] == 'e');
static_assert((stdex::cw<41> += std::integral_constant<int, 1> {}) == 42);

struct value_member
{
  static constexpr int value = 42;
};

static_assert(value_member {} - stdex::cw<42> == 0);
static_assert(stdex::cw<42> == value_member {});

struct my_complex
{
  float re;
  float im;
};

static_assert(std::is_same_v<decltype(stdex::cw<my_complex { 1.f, 2.f }>), stdex::constant_wrapper<my_complex { 1.f, 2.f }> const>);

// ---------------------------------------------------------------------------
// The second template parameter enables ADL on the wrapped type.
// ---------------------------------------------------------------------------

static_assert(std::is_same_v<stdex::constant_wrapper<adl_probe::token { 'x' }, adl_probe::token>, bare<decltype(stdex::cw<adl_probe::token { 'x' }>)>>);

// ---------------------------------------------------------------------------
// Values stay constant expressions through ordinary function parameters.
// ---------------------------------------------------------------------------

constexpr auto initial_phase(auto quantity_1, auto quantity_2)
{
  return quantity_1 + quantity_2;
}

constexpr auto middle_phase(auto tbd)
{
  return tbd;
}

constexpr auto final_phase(auto gathered, auto available)
{
  return gathered == available;
}

static_assert(final_phase(middle_phase(initial_phase(stdex::cw<42>, stdex::cw<13>)), stdex::cw<55>));

constexpr auto same_value(auto lhs, auto rhs)
{
  if constexpr (lhs == rhs) {
    return true;
  } else {
    return false;
  }
}

static_assert(same_value(stdex::cw<42>, stdex::cw<42>));
static_assert(!same_value(stdex::cw<42>, stdex::cw<43>));

constexpr int twice(int value)
{
  return 2 * value;
}

static_assert(twice(stdex::cw<21>) == 42);

// `operator,` is deleted for constant wrappers; the built-in comma must not
// silently win.
template <class L, class R>
concept has_comma = requires (L lhs, R rhs) { (lhs, rhs); };
static_assert(!has_comma<decltype(stdex::cw<1>), decltype(stdex::cw<2>)>);

// ---------------------------------------------------------------------------
// Runtime checks: conversions, streaming and ADL.
// ---------------------------------------------------------------------------

void test_conversions()
{
  SECTION("conversions");

  constexpr stdex::constant_wrapper<42> wrapped {};
  constexpr int as_int = wrapped;
  static_assert(as_int == 42);
  CHECK(as_int == 42);

  long as_long = stdex::cw<42>;
  CHECK(as_long == 42L);

  constexpr auto &array = static_cast<char const(&)[4]>(stdex::cw<"foo">);
  CHECK(std::string(array) == "foo");

  std::string_view view = stdex::cw<"foo">.value;
  CHECK(view == "foo");
}

void test_streaming()
{
  SECTION("streaming / ADL");

  std::ostringstream literal_stream;
  literal_stream << stdex::cw<"foo">;
  CHECK(literal_stream.str() == "foo");

  std::ostringstream token_stream;
  token_stream << stdex::cw<adl_probe::token { 'x' }>;
  CHECK(token_stream.str() == "x");
}

void test_runtime_values()
{
  SECTION("runtime values");

  auto increment = ++stdex::cw<41>;
  CHECK(increment == 42);

  auto sum = stdex::cw<20> + stdex::cw<22>;
  CHECK(sum == 42);

  auto indexed = stdex::cw<"hello">[stdex::cw<1>];
  CHECK(indexed == 'e');

  CHECK((object_pointer->*member_pointer).value == 42);
}

void test_runtime_operators()
{
  SECTION("runtime operators");

  point p = stdex::cw<point { 1, 2 }>;
  CHECK(p == point { 1, 2 });

  CHECK((stdex::cw<ordered { 1 }> <=> stdex::cw<ordered { 2 }>) == ordering { -1 });
  CHECK((stdex::cw<ordered { 1 }> <=> stdex::cw<ordered { 1 }>) == ordering { 0 });
  CHECK(stdex::cw<point { 3, 4 }> == stdex::cw<point { 3, 4 }>);
  CHECK(stdex::cw<indexable {
            { 1, 2, 3 }
  }>[stdex::cw<1>] == 2);

  CHECK((stdex::cw<logical { true }> && stdex::cw<logical { true }>) .value == logical { true });
  CHECK((stdex::cw<logical { true }> && stdex::cw<logical { false }>) .value == logical { false });
  CHECK((stdex::cw<logical { false }> || stdex::cw<logical { true }>) .value == logical { true });

  CHECK(find_if(empty_range {}, true_predicate) == nullptr);
}
} // namespace

int main()
{
  test_conversions();
  test_streaming();
  test_runtime_values();
  test_runtime_operators();

  std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}


