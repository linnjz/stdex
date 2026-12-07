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

// test_expected.cpp
//
// Acceptance for stdex::expected<T, E> and expected<void, E>: construction,
// observers, value_or / error_or / value_or_else, monadic operations,
// comparison, swap, randomized operations against a small model, and the
// strong guarantee of value<->error transitions.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>
#include <utility>

#include "expected.hpp"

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

using stdex::bad_expected_access;
using stdex::expected;
using stdex::unexpect;
using stdex::unexpected;

using void_expected = expected<void, int>;

std::uint64_t g_state = 0xF00D'F00D'1234'5678ULL;

std::uint64_t next_rand() noexcept
{
  std::uint64_t z = (g_state += 0x9E37'79B9'7F4A'7C15ULL);
  z               = (z ^ (z >> 30U)) * 0xBF'58'47'6D'1C'E4'E5'B9ULL;
  z               = (z ^ (z >> 27U)) * 0x94'D0'49'BB'13'31'11'EBULL;
  return z ^ (z >> 31U);
}

int next_range(int lo, int hi) noexcept
{
  return lo + static_cast<int>(next_rand() % static_cast<std::uint64_t>(hi - lo + 1));
}

// Copy construction / copy assignment may throw; move is noexcept.
struct throwing_type
{
  inline static bool throw_copy = false;
  inline static int live        = 0;

  int value;

  explicit throwing_type(int v = 0)
      : value(v)
  {
    ++live;
  }

  throwing_type(throwing_type const &other)
      : value(other.value)
  {
    if (throw_copy) {
      throw 1;
    }
    ++live;
  }

  throwing_type(throwing_type &&other) noexcept
      : value(other.value)
  {
    ++live;
  }

  throwing_type &operator= (throwing_type const &other)
  {
    if (throw_copy) {
      throw 1;
    }
    value = other.value;
    return *this;
  }

  throwing_type &operator= (throwing_type &&other) noexcept
  {
    value = other.value;
    return *this;
  }

  ~throwing_type() { --live; }
};

// Move construction is potentially-throwing (not noexcept): such T/E must make
// expected<T,E> NOT assignable, so the "never valueless" invariant is preserved.
struct throwing_move_type
{
  int value;
  explicit throwing_move_type(int v = 0) : value(v) {}
  throwing_move_type(throwing_move_type const &other) : value(other.value) {}                 // non-trivial copy
  throwing_move_type(throwing_move_type &&other) noexcept(false) : value(other.value) {}      // throwing move
  throwing_move_type &operator= (throwing_move_type const &other)
  {
    value = other.value;
    return *this;
  }
  throwing_move_type &operator= (throwing_move_type &&) = default;
};

static_assert(!std::is_nothrow_move_constructible_v<throwing_move_type>);
static_assert(std::is_copy_constructible_v<expected<throwing_move_type, throwing_move_type>>);
static_assert(!std::is_copy_assignable_v<expected<throwing_move_type, throwing_move_type>>);
static_assert(!std::is_move_assignable_v<expected<throwing_move_type, throwing_move_type>>);

// Non-copyable error: only error_or() and the noexcept observers may be used;
// value() requires E to be copy constructible ([expected.void.obs]/6).
struct move_only_error
{
  int value;
  explicit move_only_error(int v = 0)
      : value(v)
  {
  }
  move_only_error(move_only_error const &)                 = delete;
  move_only_error &operator= (move_only_error const &)     = delete;
  move_only_error(move_only_error &&) noexcept             = default;
  move_only_error &operator= (move_only_error &&) noexcept = default;
};

// Only invocable with a mutable lvalue error; the const& overloads must lose.
struct lvalue_or_else_callable
{
  expected<int, std::string> operator() (std::string &e) const
  {
    return expected<int, std::string>(static_cast<int>(e.size()));
  }
};

struct lvalue_transform_error_callable
{
  int operator() (std::string &e) const { return static_cast<int>(e.size()); }
};

struct const_rvalue_or_else_callable
{
  expected<int, std::string> operator() (std::string const &&e) const
  {
    return expected<int, std::string>(static_cast<int>(e.size()));
  }
};

struct const_rvalue_transform_error_callable
{
  int operator() (std::string const &&e) const { return static_cast<int>(e.size()); }
};

struct dual_value_or_else_callable
{
  int operator() () const { return 1; }
  int operator() (std::string const &e) const { return static_cast<int>(e.size()); }
};

static_assert(std::is_same_v<expected<int, std::string>::value_type, int>);
static_assert(std::is_same_v<expected<int, std::string>::error_type, std::string>);
static_assert(std::is_same_v<expected<int, std::string>::unexpected_type, unexpected<std::string>>);
static_assert(std::is_same_v<expected<int, std::string>::rebind<long>, expected<long, std::string>>);
static_assert(std::is_same_v<expected<void, int>::value_type, void>);
static_assert(std::is_same_v<expected<const void, int>::value_type, const void>);
static_assert(std::is_same_v<expected<volatile void, int>::value_type, volatile void>);
static_assert(std::is_trivially_destructible_v<expected<int, int>>);
static_assert(std::is_copy_constructible_v<expected<std::string, int>>);

// P3379: the unexpected comparison must be constrained, not a hard error.
template <class E>
concept expected_unexpected_comparable =
    requires (expected<int, E> const &e, unexpected<int> const &u) { e == u; };
template <class E>
concept unexpected_expected_comparable =
    requires (expected<int, E> const &e, unexpected<int> const &u) { u == e; };
static_assert(!expected_unexpected_comparable<throwing_move_type>);
static_assert(!unexpected_expected_comparable<throwing_move_type>);

constexpr int expected_constexpr()
{
  expected<int, int> v(5);
  expected<int, int> u(unexpect, 7);
  return *v + u.error() + u.value_or(3);
}
static_assert(expected_constexpr() == 5 + 7 + 3);

static void test_construction()
{
  SECTION("expected: construction / observers");
  expected<int, std::string> e;
  CHECK(e.has_value() && *e == 0);

  expected<int, std::string> e2(5);
  CHECK(*e2 == 5);
  expected<int, std::string> e3(unexpected<std::string>("err"));
  CHECK(!e3 && e3.error() == "err");
  expected<int, std::string> e4(std::in_place, 7);
  CHECK(*e4 == 7);
  expected<int, std::string> e5(unexpect, "bad");
  CHECK(!e5 && e5.error() == "bad");

  e4.emplace(9);
  CHECK(*e4 == 9);

  expected<std::string, int> es(std::in_place, "hi");
  CHECK(es->size() == 2);
}

static void test_value_and_error()
{
  SECTION("expected: value() / error() / value_or / error_or / value_or_else");
  expected<int, std::string> ev(unexpected<std::string>("E"));
  expected<int, std::string> ok(4);
  CHECK(ev.value_or(42) == 42);
  CHECK(ok.error_or(std::string("none")) == "none");
  CHECK(ev.error_or(std::string("none")) == "E");

  bool called = false;
  CHECK(ok.value_or_else([&](std::string const &) { called = true; return 0; }) == 4);
  CHECK(!called);
  CHECK(ev.value_or_else([](std::string const &s) { return static_cast<int>(s.size()); }) == 1);

  // value_or_construct (P3413R0): construct the fallback from ctor args, lazily.
  CHECK(expected<int, std::string>(3).value_or_construct(9) == 3);
  CHECK(expected<int, std::string>(unexpect, std::string("x")).value_or_construct(9) == 9);
  CHECK(expected<std::string, int>(std::string("v")).value_or_construct("z") == "v");
  CHECK(expected<std::string, int>(unexpect, 1).value_or_construct(3u, 'y') == "yyy");
  CHECK(expected<std::string, int>(unexpect, 1).value_or_construct({'o', 'k'}) == "ok");
  CHECK(std::move(ok).value_or_construct(7) == 4); // ok holds 4 -> moved out

  bool caught = false;
  try {
    (void) ev.value();
  } catch (bad_expected_access<std::string> const &ex) {
    caught = (ex.error() == "E");
  }
  CHECK(caught);

  bool caught_base = false;
  try {
    (void) ev.value();
  } catch (bad_expected_access<void> const &) {
    caught_base = true;
  }
  CHECK(caught_base);

  ok = unexpected<std::string>("x");
  CHECK(!ok && ok.error() == "x");
  CHECK(ok.has_error());
  ok = 3;
  CHECK(ok.has_value() && !ok.has_error() && *ok == 3);
}

static void test_monadic()
{
  SECTION("expected: and_then / transform / transform_error / or_else");
  expected<int, std::string> m(4);
  expected<int, std::string> ev(unexpected<std::string>("E"));
  CHECK(*m.and_then([](int x) { return expected<int, std::string>(x * 2); }) == 8);
  CHECK(!ev.and_then([](int x) { return expected<int, std::string>(x * 2); }).has_value());
  CHECK(*m.transform([](int x) { return std::to_string(x); }) == "4");
  CHECK(*m.transform_error([](std::string const &s) { return static_cast<int>(s.size()); }) == 4);
  CHECK(!static_cast<bool>(ev.transform_error([](std::string const &s) { return static_cast<int>(s.size()); })));
  CHECK(*ev.or_else([](std::string const &) { return expected<int, std::string>(99); }) == 99);
}

static void test_comparison_swap()
{
  SECTION("expected: comparison / swap");
  expected<int, int> a(1);
  expected<int, int> b(2);
  expected<int, int> c(unexpect, 5);
  expected<int, int> d(unexpect, 6);
  CHECK(a == a && a != b && c != d && a != c);
  CHECK(a == 1 && 1 == a);
  CHECK(c == unexpected<int>(5));
  CHECK(unexpected<int>(5) == c);

  expected<int, int> s1(1);
  expected<int, int> s2(unexpect, 9);
  swap(s1, s2);
  CHECK(!s1.has_value() && s1.error() == 9 && s2.has_value() && *s2 == 1);
}

static void test_void_expected()
{
  SECTION("expected<void, E>: success / error / monadic");
  void_expected v1;
  CHECK(v1.has_value());
  CHECK(!v1.has_error());
  v1.value();
  void_expected v2(unexpect, 7);
  CHECK(!v2 && v2.error() == 7);
  CHECK(v2.has_error());
  v2.emplace();
  CHECK(v2.has_value());
  v2 = unexpected<int>(9);
  CHECK(!v2 && v2.error() == 9);
  v2 = void_expected();
  CHECK(v2.has_value());
  CHECK(v2.error_or(3) == 3);
  CHECK(*void_expected().transform([] { return 5; }) == 5);
  CHECK(!void_expected(unexpect, 3).and_then([] { return expected<int, int>(1); }).has_value());
  CHECK(void_expected() == void_expected());
  CHECK(void_expected(unexpect, 2) == unexpected<int>(2));
  CHECK(void_expected(unexpect, 2).transform_error([](int e) { return e + 1; }).error() == 3);
  CHECK(void_expected(unexpect, 2).or_else([](int const &) { return void_expected(); }).has_value());
}

static void test_move_only_error()
{
  SECTION("expected: move-only error type");
  // error_or() && and the noexcept observers only require movability.
  expected<void, move_only_error> verr(unexpect, 7);
  CHECK(std::move(verr).error_or(move_only_error(3)).value == 7);

  expected<void, move_only_error> vok;
  CHECK(std::move(vok).error_or(move_only_error(3)).value == 3);

  expected<int, move_only_error> terr(unexpect, 5);
  CHECK(std::move(terr).error().value == 5);
}

static void test_lvalue_callables()
{
  SECTION("expected: lvalue-only / const-rvalue-only callables");
  expected<int, std::string> e(unexpect, "abc");
  CHECK(*e.or_else(lvalue_or_else_callable {}) == 3);
  CHECK(e.transform_error(lvalue_transform_error_callable {}).error() == 3);
  CHECK(!e.has_value() && e.error() == "abc");

  CHECK(*std::move(std::as_const(e)).or_else(const_rvalue_or_else_callable {}) == 3);
  CHECK(std::move(std::as_const(e)).transform_error(const_rvalue_transform_error_callable {}).error() == 3);

  expected<void, std::string> ve(unexpect, "abcd");
  CHECK(ve.or_else([](std::string &s) { return expected<void, std::string>(unexpect, s.substr(0, 2)); }).error() == "ab");
  CHECK(ve.transform_error([](std::string &s) { return static_cast<int>(s.size()); }).error() == 4);
  CHECK(std::move(std::as_const(ve)).or_else([](std::string const &&) { return expected<void, std::string>(); }).has_value());
  CHECK(std::move(std::as_const(ve)).transform_error([](std::string const &&s) { return static_cast<int>(s.size()); }).error() == 4);

  // Both forms are invocable: the error-fed form wins (no overload ambiguity).
  CHECK(expected<int, std::string>(unexpect, "abc").value_or_else(dual_value_or_else_callable {}) == 3);
}

static void test_cv_void_expected()
{
  SECTION("expected: cv void partial specialization");
  expected<const void, int> v;
  CHECK(v.has_value());

  expected<const void, int> e(unexpect, 4);
  CHECK(!e.has_value() && e.error() == 4);
  CHECK(std::move(e).error_or(7) == 4);
  CHECK(e.transform_error([](int x) { return x + 1; }).error() == 5);

  expected<const void, int> cvfrom = expected<void, int>(unexpect, 6);
  CHECK(!cvfrom.has_value() && cvfrom.error() == 6);
  expected<void, int> vfrom = expected<const void, int>(unexpect, 8);
  CHECK(!vfrom.has_value() && vfrom.error() == 8);
  CHECK(expected<const void, int>() == expected<void, int>());

  expected<const void, int> oe(unexpect, 1);
  CHECK(oe.or_else([](int &) { return expected<const void, int>(); }).has_value());

  expected<const void, int> s1(unexpect, 1);
  expected<const void, int> s2(unexpect, 2);
  swap(s1, s2);
  CHECK(s1.error() == 2 && s2.error() == 1);

  expected<volatile void, int> vv;
  CHECK(vv.has_value());
  vv = unexpected<int>(3);
  CHECK(!vv.has_value() && vv.error() == 3);
}

static void test_standard_parity()
{
  SECTION("expected: cross-type convert / heterogeneous == / nullary value_or_else");
  expected<long, std::string> from_val = expected<int, std::string>(5);
  CHECK(from_val.has_value() && *from_val == 5L);
  expected<long, std::string> from_err = expected<int, std::string>(unexpect, "e");
  CHECK(!from_err && from_err.error() == "e");
  expected<void, long> vfrom = expected<void, int>(unexpect, 3);
  CHECK(!vfrom.has_value() && vfrom.error() == 3L);

  CHECK(expected<int, std::string>(1) == expected<long, std::string>(1L));
  CHECK(expected<int, std::string>(unexpect, "x") == expected<long, std::string>(unexpect, std::string("x")));

  CHECK(expected<int, std::string>(unexpect, "e").value_or_else([] { return 7; }) == 7);
  bool called = false;
  CHECK(expected<int, std::string>(3).value_or_else([&] {
    called = true;
    return 7;
  }) == 3);
  CHECK(!called);
}

struct expected_model
{
  bool has_value { true };
  int value { 0 };
  int error { 0 };
};

void check_expected(expected<int, int> const &e, expected_model const &m)
{
  CHECK(e.has_value() == m.has_value);
  if (m.has_value) {
    CHECK(*e == m.value);
  } else {
    CHECK(e.error() == m.error);
  }
}

static void test_fuzz_expected()
{
  SECTION("expected: randomized operations against model");
  expected<int, int> a;
  expected<int, int> b;
  expected_model ma;
  expected_model mb;

  for (int step = 0; step < 20000; ++step) {
    switch (next_rand() % 6U) {
      case 0: {
        int const v = next_range(-100, 100);
        a           = v;
        ma          = expected_model { true, v, 0 };
        break;
      }
      case 1: {
        int const e = next_range(-100, 100);
        a           = unexpected<int>(e);
        ma          = expected_model { false, 0, e };
        break;
      }
      case 2: {
        int const v = next_range(-100, 100);
        a.emplace(v);
        ma = expected_model { true, v, 0 };
        break;
      }
      case 3:
        a  = b;
        ma = mb;
        break;
      case 4:
        a.swap(b);
        std::swap(ma, mb);
        break;
      default: {
        int const dflt = next_range(-100, 100);
        CHECK(a.value_or(dflt) == (ma.has_value ? ma.value : dflt));
        CHECK(a.error_or(dflt) == (ma.has_value ? dflt : ma.error));
        break;
      }
    }
    check_expected(a, ma);
    check_expected(b, mb);
  }
}

static void test_exception_safety()
{
  SECTION("expected: strong guarantee on value<->error transitions");
  CHECK(throwing_type::live == 0);

  {
    throwing_type::throw_copy = true;
    expected<throwing_type, throwing_type> te(std::in_place, 1);
    unexpected<throwing_type> bad(std::in_place, 2);
    bool threw = false;
    try {
      te = bad; // value -> error by copy; throws before the value is destroyed
    } catch (int) {
      threw = true;
    }
    CHECK(threw && te.has_value() && te->value == 1);
    CHECK(throwing_type::live == 2);
    throwing_type::throw_copy = false;
  }
  CHECK(throwing_type::live == 0);

  {
    throwing_type::throw_copy = true;
    expected<throwing_type, throwing_type> te(unexpect, 1);
    expected<throwing_type, throwing_type> val(std::in_place, 2);
    bool threw = false;
    try {
      te = val; // error -> value by copy; throws before the error is destroyed
    } catch (int) {
      threw = true;
    }
    CHECK(threw && !te.has_value() && te.error().value == 1);
    CHECK(throwing_type::live == 2);
    throwing_type::throw_copy = false;
  }
  CHECK(throwing_type::live == 0);

  {
    expected<throwing_type, int> e(std::in_place, 5);
    CHECK(e.has_value() && throwing_type::live == 1);
    e = unexpected<int>(2);
    CHECK(!e.has_value() && e.error() == 2);
    CHECK(throwing_type::live == 0);
  }
  CHECK(throwing_type::live == 0);
}

} // namespace

int main()
{
  test_construction();
  test_value_and_error();
  test_monadic();
  test_comparison_swap();
  test_void_expected();
  test_move_only_error();
  test_lvalue_callables();
  test_cv_void_expected();
  test_standard_parity();
  test_fuzz_expected();
  test_exception_safety();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
