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

// test_optional.cpp
//
// Acceptance for stdex::optional: the primary template, the optional<T&>
// specialization (P2988), the opt-in sentinel niche, value_or / value_or_else,
// monadic operations, comparison, hashing, range support, randomized
// operations against std::optional, and exception safety.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "optional.hpp"

// Opt-in sentinel niche: optional<niche_handle> stores the value directly and
// uses niche_handle::invalid as the disengaged marker.
enum class niche_handle : int
{
  invalid = -1,
  a       = 0,
  b       = 1
};

template <>
struct stdex::optional_niche<niche_handle>
{
  static constexpr bool enabled            = true;
  static constexpr niche_handle disengaged = niche_handle::invalid;
};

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

using stdex::bad_optional_access;
using stdex::nullopt;
using stdex::optional;

using niche_optional = optional<niche_handle>;

std::uint64_t g_state = 0x0DDB'A11'5EED'0001ULL;

std::uint64_t next_rand() noexcept
{
  std::uint64_t z = (g_state += 0x9E37'79B9'7F4A'7C15ULL);
  z               = (z ^ (z >> 30U)) * 0xBF'58'47'6D'1C'E4'E5'B9ULL;
  z               = (z ^ (z >> 27U)) * 0x94'D0'49'BB'13'31'11'EBULL;
  return z ^ (z >> 31U);
}

std::size_t next_below(std::size_t n) noexcept { return static_cast<std::size_t>(next_rand() % n); }

int next_range(int lo, int hi) noexcept
{
  return lo + static_cast<int>(next_below(static_cast<std::size_t>(hi - lo + 1)));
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

static_assert(std::is_same_v<optional<int>::value_type, int>);
static_assert(std::is_trivially_copyable_v<optional<int>>);
static_assert(std::is_trivially_destructible_v<optional<int>>);
static_assert(sizeof(optional<char>) == 2);
static_assert(!std::is_trivially_copyable_v<optional<std::string>>);
static_assert(std::is_copy_constructible_v<optional<std::string>>);
static_assert(std::is_move_assignable_v<optional<std::string>>);
static_assert(sizeof(optional<int &>) == sizeof(int *));
static_assert(std::is_trivially_copyable_v<optional<int &>>);
static_assert(sizeof(niche_optional) == sizeof(niche_handle));
static_assert(sizeof(niche_optional) < sizeof(std::optional<niche_handle>));

constexpr int optional_constexpr()
{
  optional<int> o;
  bool const empty = !o.has_value();
  o                = 5;
  int const a      = *o;
  o.emplace(7);
  int const b = o.value();
  o.reset();
  optional<int> q = 9;
  int const c     = q.value_or(0);
  return (empty ? 1 : 0) + a + b + (o.has_value() ? 1 : 0) + c;
}
static_assert(optional_constexpr() == 1 + 5 + 7 + 9);

constexpr int optional_ref_constexpr()
{
  int x = 5;
  optional<int &> o;
  bool const empty = !o.has_value();
  o                = x;
  *o               = 10;
  o.reset();
  return (empty ? 1 : 0) + x + (o.has_value() ? 1 : 0);
}
static_assert(optional_ref_constexpr() == 1 + 10);

constexpr bool niche_constexpr()
{
  niche_optional o;
  if (o.has_value()) {
    return false;
  }
  o = niche_handle::b;
  if (!o.has_value() || *o != niche_handle::b) {
    return false;
  }
  o.reset();
  return !o.has_value();
}
static_assert(niche_constexpr());

static void test_primary_lifecycle()
{
  SECTION("optional: construction / copy / move / swap / value");
  optional<std::string> a;
  CHECK(!a);
  a = std::string("hi");
  CHECK(a && *a == "hi");
  a.emplace(std::size_t { 3 }, 'x');
  CHECK(*a == "xxx");

  optional<std::string> b = a;
  CHECK(b == a);
  optional<std::string> c;
  c = b;
  CHECK(c == b);
  c = nullopt;
  CHECK(!c);

  bool threw = false;
  try {
    (void) c.value();
  } catch (bad_optional_access const &) {
    threw = true;
  }
  CHECK(threw);

  optional<std::string> d = std::string("d");
  optional<std::string> e = std::string("e");
  d.swap(e);
  CHECK(*d == "e" && *e == "d");
  optional<std::string> f = std::move(d);
  CHECK(*f == "e");
}

static void test_value_or_and_else()
{
  SECTION("optional: value_or / value_or_else (lazy)");
  optional<int> engaged  = 5;
  optional<int> empty;
  CHECK(engaged.value_or(9) == 5);
  CHECK(empty.value_or(9) == 9);

  bool called = false;
  CHECK(engaged.value_or_else([&] { called = true; return 9; }) == 5);
  CHECK(!called);
  CHECK(empty.value_or_else([&] { called = true; return 9; }) == 9);
  CHECK(called);

  CHECK(optional<std::string>(std::string("z")).value_or("w") == "z");

  // value_or_construct (P3413R0): construct the fallback from ctor args, lazily.
  CHECK(engaged.value_or_construct(9) == 5);
  CHECK(empty.value_or_construct(9) == 9);
  CHECK(optional<std::string>().value_or_construct(3u, 'x') == "xxx");
  CHECK(optional<std::string>(std::string("k")).value_or_construct("z") == "k");
  CHECK(optional<std::string>().value_or_construct({'o', 'k'}) == "ok");
  CHECK(std::move(empty).value_or_construct(7) == 7);
  {
    // Engaged path must not construct the fallback arguments (laziness).
    struct probe
    {
      bool *flag;
      explicit probe(bool *f)
          : flag(f)
      {
        *flag = true;
      }
    };
    bool built = false;
    optional<probe> engaged_probe(probe { &built });
    built = false;
    (void) engaged_probe.value_or_construct(&built);
    CHECK(!built);
    optional<probe> empty_probe;
    (void) empty_probe.value_or_construct(&built);
    CHECK(built);
  }
}

static void test_monadic()
{
  SECTION("optional: and_then / transform / or_else");
  optional<int> n = 7;
  auto str        = n.transform([](int v) { return std::to_string(v); });
  CHECK(str.has_value() && *str == "7");
  auto doubled = n.and_then([](int v) { return optional<int>(v * 2); });
  CHECK(doubled.has_value() && *doubled == 14);
  auto recovered = optional<int>(nullopt).or_else([] { return optional<int>(11); });
  CHECK(recovered.has_value() && *recovered == 11);
}

static void test_reference()
{
  SECTION("optional<T&>: rebind / write-through / monadic / covariance");
  int z              = 1;
  optional<int &> rz = z;
  *rz                = 5;
  CHECK(z == 5);
  rz.reset();
  CHECK(!rz);

  bool threw = false;
  try {
    (void) rz.value();
  } catch (bad_optional_access const &) {
    threw = true;
  }
  CHECK(threw);

  int m              = 1;
  int nn             = 2;
  optional<int &> om = m;
  optional<int &> on = nn;
  om.swap(on);
  CHECK(*om == 2 && *on == 1);
  CHECK(om == 2);
  CHECK(om.value_or(0) == 2);

  auto scaled = om.and_then([](int &v) { return optional<int>(v * 10); });
  CHECK(scaled.has_value() && *scaled == 20);

  int x                    = 3;
  optional<int &> r        = x;
  CHECK(r.value_or_else([] { return 7; }) == 3);
  optional<int &> r2;
  CHECK(r2.value_or_else([] { return 7; }) == 7);

  auto ref_out = r.transform([](int &v) -> int & { return v; });
  static_assert(std::is_same_v<decltype(ref_out), optional<int &>>);
  CHECK(ref_out.has_value() && std::addressof(*ref_out) == std::addressof(x));
  auto val_out = r.transform([](int &v) { return v + 1; });
  CHECK(val_out.has_value() && *val_out == 4);

  struct base
  {
    int b = 1;
  };
  struct derived : base
  {
    int d = 2;
  };
  derived dd;
  optional<derived &> od = dd;
  optional<base &> ob    = od;
  CHECK(ob.has_value() && std::addressof(*ob) == static_cast<base *>(&dd));

  // cross-type converting construction from optional<U> (lvalue/rvalue), P2988
  static_assert(std::is_constructible_v<optional<base &>, optional<derived> &>);
  static_assert(std::is_constructible_v<optional<base &>, optional<derived> &&>);
  optional<derived> odv = dd;
  optional<base &> obv  = std::move(odv);
  CHECK(obv.has_value() && std::addressof(*obv) == static_cast<base *>(std::addressof(*odv)));
}

static void test_niche()
{
  SECTION("optional_niche: sentinel-backed optional");
  niche_optional o;
  CHECK(!o.has_value() && !o);
  o = niche_handle::a;
  CHECK(o.has_value() && *o == niche_handle::a);
  o.emplace(niche_handle::b);
  CHECK(o.value() == niche_handle::b);

  niche_optional p = o;
  CHECK(p == o);
  niche_optional q;
  q = p;
  CHECK(q == niche_handle::b);
  q.reset();
  CHECK(!q.has_value());
  CHECK(q.value_or(niche_handle::a) == niche_handle::a);
  CHECK(q.value_or_else([] { return niche_handle::b; }) == niche_handle::b);

  o.swap(q);
  CHECK(!o.has_value() && q.has_value() && q.value() == niche_handle::b);

  bool threw = false;
  try {
    (void) o.value();
  } catch (bad_optional_access const &) {
    threw = true;
  }
  CHECK(threw);
}

static void test_compare_hash()
{
  SECTION("optional: comparison / hashing / range-for");
  CHECK(nullopt == optional<int> {});
  CHECK(nullopt < optional<int>(1));
  CHECK((optional<int>(1) <=> nullopt) > 0);
  CHECK(optional<int>(1) == 1);
  CHECK(3 == optional<int>(3));

  std::hash<optional<int>> int_hasher;
  CHECK(int_hasher(optional<int>(5)) == int_hasher(optional<int>(5)));
  stdex::hash<optional<int>> stdex_hasher;
  CHECK(stdex_hasher(optional<int>(5)) == stdex_hasher(optional<int>(5)));
  CHECK(stdex_hasher(optional<int>()) == stdex_hasher(optional<int>()));

  optional<int> r = 7;
  int sum         = 0;
  for (int v : r) {
    sum += v;
  }
  CHECK(sum == 7);
  optional<int> empty_r;
  for (int v : empty_r) {
    (void) v;
    sum += 100;
  }
  CHECK(sum == 7);
}

static void test_converting()
{
  SECTION("optional: converting construction / assignment");
  optional<int> io  = 3;
  optional<long> lo = io;
  CHECK(lo && *lo == 3L);
  optional<long> la;
  la = io;
  CHECK(la && *la == 3L);
  optional<int> ia2;
  ia2 = 7;
  CHECK(ia2 && *ia2 == 7);

  auto made = stdex::make_optional(42);
  static_assert(std::is_same_v<decltype(made), optional<int>>);
  optional deduced = 3.5;
  static_assert(std::is_same_v<decltype(deduced), optional<double>>);

  struct point
  {
    int x;
    int y;
  };
  optional<point> op = point { 1, 2 };
  CHECK(op->x == 1 && op->y == 2);
  optional<std::vector<int>> ov;
  ov.emplace({ 1, 2, 3 });
  CHECK(ov->size() == 3);
}

static void test_fuzz_optional()
{
  SECTION("optional: randomized operations against std::optional");
  optional<int> a;
  optional<int> b;
  std::optional<int> ma;
  std::optional<int> mb;

  for (int step = 0; step < 20000; ++step) {
    switch (next_below(6)) {
      case 0: {
        int const v = next_range(-100, 100);
        a           = v;
        ma          = v;
        break;
      }
      case 1:
        a.reset();
        ma.reset();
        break;
      case 2:
        a  = b;
        ma = mb;
        break;
      case 3:
        a.swap(b);
        ma.swap(mb);
        break;
      case 4: {
        int const dflt = next_range(-100, 100);
        CHECK(a.value_or(dflt) == ma.value_or(dflt));
        break;
      }
      default: {
        int const v = next_range(-100, 100);
        b           = v;
        mb          = v;
        break;
      }
    }
    CHECK(a.has_value() == ma.has_value());
    if (a.has_value()) {
      CHECK(*a == *ma);
    }
    CHECK(b.has_value() == mb.has_value());
    if (b.has_value()) {
      CHECK(*b == *mb);
    }
  }
}

static void test_fuzz_reference()
{
  SECTION("optional<T&>: randomized rebinding");
  int cells[8] = { 10, 11, 12, 13, 14, 15, 16, 17 };
  optional<int &> ra;
  int *model = nullptr;

  for (int step = 0; step < 20000; ++step) {
    if (next_below(3) == 0) {
      ra.reset();
      model = nullptr;
    } else {
      int &cell = cells[next_below(8)];
      ra        = cell;
      model     = std::addressof(cell);
    }
    CHECK(ra.has_value() == (model != nullptr));
    if (ra.has_value()) {
      CHECK(std::addressof(*ra) == model);
      *ra += 1;
      CHECK(*model == *ra);
    }
  }
}

static void test_exception_safety()
{
  SECTION("optional: exception safety of engaging a disengaged optional");
  CHECK(throwing_type::live == 0);

  {
    optional<throwing_type> source(std::in_place, 1);
    optional<throwing_type> target;
    CHECK(throwing_type::live == 1);
    throwing_type::throw_copy = true;
    bool threw                = false;
    try {
      target = source; // construction into the disengaged target throws
    } catch (int) {
      threw = true;
    }
    throwing_type::throw_copy = false;
    CHECK(threw);
    CHECK(!target.has_value());
    CHECK(throwing_type::live == 1);
  }
  CHECK(throwing_type::live == 0);

  {
    optional<throwing_type> empty;
    bool threw = false;
    try {
      (void) empty.value();
    } catch (bad_optional_access const &) {
      threw = true;
    }
    CHECK(threw);
    CHECK(!empty.has_value());
  }

  {
    optional<throwing_type> o(std::in_place, 2);
    CHECK(throwing_type::live == 1);
    o.reset();
    CHECK(throwing_type::live == 0);
  }
  CHECK(throwing_type::live == 0);
}

} // namespace

int main()
{
  test_primary_lifecycle();
  test_value_or_and_else();
  test_monadic();
  test_reference();
  test_niche();
  test_compare_hash();
  test_converting();
  test_fuzz_optional();
  test_fuzz_reference();
  test_exception_safety();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
