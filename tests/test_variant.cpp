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

// test_variant.cpp
//
// Acceptance for stdex::variant: traits, constexpr use, P0608 converting
// construction, observers, visitation (member / multi / explicit result),
// match/overloaded, comparison, hashing, swap, randomized operations mirrored
// against std::variant, and the assignment / valueless_by_exception semantics.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "variant.hpp"

static int g_pass = 0;
static int g_fail = 0;

// Variadic so template-id commas (e.g. variant<int, std::string>) inside a
// condition do not split macro arguments.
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

using stdex::bad_variant_access;
using stdex::get;
using stdex::get_if;
using stdex::holds_alternative;
using stdex::monostate;
using stdex::variant;
using stdex::variant_npos;

static std::uint64_t g_state = 0x5EED'1234'9ABC'DEF0ULL;

static std::uint64_t next_rand() noexcept
{
  std::uint64_t z = (g_state += 0x9E37'79B9'7F4A'7C15ULL);
  z               = (z ^ (z >> 30U)) * 0xBF'58'47'6D'1C'E4'E5'B9ULL;
  z               = (z ^ (z >> 27U)) * 0x94'D0'49'BB'13'31'11'EBULL;
  return z ^ (z >> 31U);
}

static std::size_t next_below(std::size_t n) noexcept { return static_cast<std::size_t>(next_rand() % n); }

static int next_range(int lo, int hi) noexcept
{
  return lo + static_cast<int>(next_below(static_cast<std::size_t>(hi - lo + 1)));
}

static std::string random_string()
{
  std::size_t const length = next_below(8);
  std::string out;
  out.reserve(length);
  for (std::size_t k = 0; k < length; ++k) {
    out.push_back(static_cast<char>('a' + next_below(26)));
  }
  return out;
}

// Copy construction / copy assignment may throw; move is noexcept.
struct throwing_type
{
  inline static bool throw_copy = false;
  inline static bool throw_ctor = false;
  inline static int live        = 0;

  int value;

  explicit throwing_type(int v = 0)
      : value(v)
  {
    if (throw_ctor) {
      throw 1;
    }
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

static_assert(stdex::variant_size_v<variant<int, std::string>> == 2);
static_assert(stdex::variant_size_v<variant<int, std::string> const> == 2);
static_assert(std::is_same_v<stdex::variant_alternative_t<0, variant<int, double>>, int>);
static_assert(std::is_same_v<stdex::variant_alternative_t<1, variant<int, double>>, double>);
static_assert(std::is_same_v<stdex::variant_alternative_t<0, variant<int, double> const>, int const>);
static_assert(std::is_trivially_copyable_v<variant<int, double>>);
static_assert(!std::is_trivially_copyable_v<variant<int, std::string>>);
static_assert(!std::is_constructible_v<variant<int, int>, int>);
static_assert(monostate {} == monostate {});
static_assert((monostate {} <=> monostate {}) == 0);
static_assert(stdex::overloaded { [](int) { return 1; }, [](double) { return 2; } }(3.0) == 2);

constexpr int variant_constexpr()
{
  variant<int, long> v(std::in_place_index<1>, 7L);
  int const a = static_cast<int>(get<1>(v));
  int const b = static_cast<int>(v.index());
  variant<monostate, int> w;
  return a + b + (holds_alternative<monostate>(w) ? 1 : 0);
}
static_assert(variant_constexpr() == 7 + 1 + 1);

static void test_construction()
{
  SECTION("variant: default / converting (P0608) / in_place");
  variant<int, std::string> v;
  CHECK(v.index() == 0 && get<0>(v) == 0);

  variant<int, double> n = 3;
  CHECK(n.index() == 0);
  variant<int, double> d = 2.5;
  CHECK(d.index() == 1);
  variant<bool, std::string> bs = "hi"; // bool excluded -> string
  CHECK(bs.index() == 1);
  variant<std::string, bool> sb = "hi";
  CHECK(sb.index() == 0);
  variant<float, long, double> fl = 0; // narrowing rejects float/double -> long
  CHECK(fl.index() == 1);

  variant<int, std::string> ip(std::in_place_index<0>, 42);
  CHECK(get<0>(ip) == 42);
  variant<int, std::string> it(std::in_place_type<std::string>, "abc");
  CHECK(get<std::string>(it) == "abc");
  variant<std::vector<int>> iv(std::in_place_index<0>, { 1, 2, 3 });
  CHECK(iv.index() == 0);
  CHECK(get<0>(iv).size() == 3);
}

static void test_observers()
{
  SECTION("variant: observers / emplace / converting assignment");
  variant<int, std::string> o = std::string("x");
  CHECK(o.index() == 1 && !o.valueless_by_exception());
  CHECK(holds_alternative<std::string>(o));
  CHECK(!holds_alternative<int>(o));
  CHECK(get_if<int>(&o) == nullptr);
  CHECK(get_if<std::string>(&o) != nullptr);
  CHECK(*get_if<std::string>(&o) == "x");
  CHECK(get<std::string>(o) == "x");

  o.emplace<0>(9);
  CHECK(o.index() == 0 && get<int>(o) == 9);
  o = std::string("y");
  CHECK(o.index() == 1 && get<1>(o) == "y");
  o.emplace<std::string>("z");
  CHECK(get<std::string>(o) == "z");

  variant<int, std::string> m1 = 5;
  variant<int, std::string> m2 = std::string("abc");
  m1                           = m2;
  CHECK(m1.index() == 1 && get<1>(m1) == "abc");
  variant<int, std::string> m3;
  m3 = std::move(m2);
  CHECK(m3.index() == 1 && get<1>(m3) == "abc");
}

static void test_visitation()
{
  SECTION("variant: visit / match / overloaded / make_visitor");
  variant<int, std::string> o = std::string("x");
  CHECK(stdex::visit([](auto const &) { return 7; }, o) == 7);
  CHECK(o.visit([](auto const &) { return 8; }) == 8);

  variant<int, double> a(std::in_place_index<0>, 1);
  variant<int, double> b(std::in_place_index<1>, 2.0);
  CHECK(stdex::visit([](auto, auto) { return 9; }, a, b) == 9);
  CHECK(stdex::visit<int>([](auto const &) { return 11L; }, o) == 11);

  auto listener = stdex::overloaded { [](int) { return 1; }, [](std::string const &) { return 2; } };
  CHECK(stdex::visit(listener, o) == 2);
  auto maker = stdex::make_visitor([](int) { return 10; }, [](std::string const &) { return 20; });
  CHECK(stdex::visit(maker, o) == 20);
  CHECK(stdex::match(o, [](int) { return 100; }, [](std::string const &) { return 200; }) == 200);

  variant<int, std::string> m = 7;
  CHECK(stdex::match(m, [](int i) { return i + 1; }, [](std::string const &) { return 0; }) == 8);
}

static void test_compare_hash_swap()
{
  SECTION("variant: comparison / hash / swap");
  variant<int, std::string> p = 1;
  variant<int, std::string> q = 2;
  CHECK(p == p && p != q && p < q && (p <=> q) < 0);
  CHECK(p != variant<int, std::string>(std::string("1")));

  std::hash<variant<int, std::string>> hasher;
  variant<int, std::string> p2 = 1;
  CHECK(hasher(p) == hasher(p2));
  std::hash<monostate> mono_hasher;
  CHECK(mono_hasher(monostate {}) == mono_hasher(monostate {}));

  variant<int, std::string> s1 = 1;
  variant<int, std::string> s2 = std::string("z");
  s1.swap(s2);
  CHECK(s1.index() == 1 && s2.index() == 0);
  swap(s1, s2);
  CHECK(s1.index() == 0 && s2.index() == 1);

  bool threw = false;
  try {
    (void) get<0>(s2);
  } catch (bad_variant_access const &) {
    threw = true;
  }
  CHECK(threw);
}

using model_variant = std::variant<int, std::string, double>;

static bool mirror_equal(variant<int, std::string, double> const &a, model_variant const &b)
{
  if (a.index() != b.index()) {
    return false;
  }
  switch (a.index()) {
    case 0: return stdex::get<0>(a) == std::get<0>(b);
    case 1: return stdex::get<1>(a) == std::get<1>(b);
    case 2: return stdex::get<2>(a) == std::get<2>(b);
    default: return false;
  }
}

static void test_fuzz_variant()
{
  SECTION("variant: randomized operations mirrored against std::variant");
  variant<int, std::string, double> a;
  variant<int, std::string, double> b;
  model_variant ma;
  model_variant mb;

  for (int step = 0; step < 20000; ++step) {
    switch (next_below(5)) {
      case 0: {
        int const v = next_range(-100, 100);
        a           = v;
        ma          = v;
        break;
      }
      case 1: {
        std::string s = random_string();
        a             = s;
        ma            = s;
        break;
      }
      case 2: {
        double const v = static_cast<double>(next_range(-100, 100)) + 0.5;
        a              = v;
        ma             = v;
        break;
      }
      case 3:
        a  = b;
        ma = mb;
        break;
      default:
        a.swap(b);
        ma.swap(mb);
        break;
    }
    CHECK(mirror_equal(a, ma));
    CHECK(mirror_equal(b, mb));
    if (a == b) {
      std::hash<variant<int, std::string, double>> h;
      CHECK(h(a) == h(b));
    }
  }
}

static void test_exception_safety()
{
  SECTION("variant: strong guarantee / valueless_by_exception");
  CHECK(throwing_type::live == 0);

  {
    throwing_type::throw_copy = true;
    variant<int, throwing_type> a2(std::in_place_index<0>, 1);
    variant<int, throwing_type> b2(std::in_place_index<1>, 2);
    bool threw = false;
    try {
      a2 = b2; // copy-assign to another alternative; copy throws -> unchanged
    } catch (int) {
      threw = true;
    }
    CHECK(threw);
    CHECK(!a2.valueless_by_exception() && a2.index() == 0);
    CHECK(throwing_type::live == 1);
    throwing_type::throw_copy = false;
  }
  CHECK(throwing_type::live == 0);

  {
    variant<throwing_type, int> vv(std::in_place_index<0>, 1);
    throwing_type::throw_ctor = true;
    bool threw                = false;
    try {
      vv.emplace<0>(9);
    } catch (int) {
      threw = true;
    }
    throwing_type::throw_ctor = false;
    CHECK(threw && vv.valueless_by_exception());
    CHECK(vv.index() == variant_npos);
    CHECK(get_if<0>(&vv) == nullptr);

    bool visit_threw = false;
    try {
      (void) stdex::visit([](auto const &) { return 0; }, vv);
    } catch (bad_variant_access const &) {
      visit_threw = true;
    }
    CHECK(visit_threw);

    bool get_threw = false;
    try {
      (void) get<0>(vv);
    } catch (bad_variant_access const &) {
      get_threw = true;
    }
    CHECK(get_threw);
  }
  CHECK(throwing_type::live == 0);
}

int main()
{
  test_construction();
  test_observers();
  test_visitation();
  test_compare_hash_swap();
  test_fuzz_variant();
  test_exception_safety();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
