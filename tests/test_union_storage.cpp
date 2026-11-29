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

// test_union_storage.cpp
//
// Acceptance for stdex::union_storage and its niche engines:
// layout / triviality, element access, whole-object copy/move/assign/swap,
// randomized operation sequences against a reference model, and the
// exception-safety of throwing constructors and assignment.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "union_storage.hpp"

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

using stdex::default_storage_policy;
using stdex::optional_storage_t;
using stdex::pointer_niche_policy;
using stdex::pointer_niche_storage;
using stdex::storage_for;
using stdex::union_storage;
using stdex::union_storage_detail::sentinel_storage;

std::uint64_t g_state = 0x9E37'79B9'7F4A'7C15ULL;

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
  inline static int live        = 0;
  inline static bool throw_copy = false;
  inline static bool throw_ctor = false;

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

static_assert(union_storage<int, double>::size() == 2);
static_assert(union_storage<int, double>::npos == 2);
static_assert(sizeof(union_storage<char>) == 2);
static_assert(alignof(union_storage<char, double>) == alignof(double));
static_assert(std::is_same_v<union_storage<int, double>::alternative_type<0>, int>);
static_assert(std::is_same_v<union_storage<int, double>::alternative_type<1>, double>);
static_assert(std::is_trivially_copyable_v<union_storage<int, double>>);
static_assert(std::is_trivially_destructible_v<union_storage<int, double>>);
static_assert(!std::is_trivially_copyable_v<union_storage<int, std::string>>);
static_assert(!std::is_trivially_destructible_v<union_storage<int, std::string>>);
static_assert(std::is_copy_constructible_v<union_storage<int, std::string>>);
static_assert(std::is_move_assignable_v<union_storage<int, std::string>>);
static_assert(union_storage<int, double>::traits::all_trivially_copy_constructible);
static_assert(!union_storage<int, std::string>::traits::all_trivially_copy_constructible);
static_assert(std::is_same_v<storage_for<pointer_niche_policy, int &>, pointer_niche_storage<int &>>);
static_assert(std::is_same_v<storage_for<default_storage_policy, int &>, union_storage<int &>>);
static_assert(sizeof(pointer_niche_storage<int &>) == sizeof(int *));
static_assert(std::is_trivially_copyable_v<pointer_niche_storage<int &>>);
static_assert(std::is_same_v<optional_storage_t<niche_handle>, sentinel_storage<niche_handle>>);
static_assert(std::is_same_v<optional_storage_t<int>, union_storage<int>>);

constexpr int storage_constexpr()
{
  union_storage<int, double, long> s;
  bool const empty = s.valueless();
  s.template emplace<0>(42);
  int const a = s.get<0>();
  s.template emplace<1>(2.5);
  double const b = s.get<1>();
  s.template emplace<2>(7L);
  long const c = s.get<2>();
  s.template destroy<2>();
  return (empty ? 1 : 0) + a + static_cast<int>(b) + static_cast<int>(c) + (s.valueless() ? 1 : 0);
}
static_assert(storage_constexpr() == 1 + 42 + 2 + 7 + 1);

constexpr int pointer_niche_constexpr()
{
  int x = 5;
  int y = 9;
  pointer_niche_storage<int &> r;
  bool const empty = r.valueless();
  r.template emplace<0>(x);
  r.template get<0>() = 11;
  bool const engaged = r.has_value();
  r.template emplace<0>(y);
  r.template get<0>() = 20;
  r.template destroy<0>();
  return (empty ? 1 : 0) + (engaged ? 1 : 0) + (r.valueless() ? 1 : 0) + x + y;
}
static_assert(pointer_niche_constexpr() == 3 + 11 + 20);

constexpr int sentinel_niche_constexpr()
{
  sentinel_storage<niche_handle> s;
  bool const empty0 = s.valueless();
  s.emplace<0>(niche_handle::a);
  bool const has = s.has_value() && s.get<0>() == niche_handle::a;
  s.destroy<0>();
  return (empty0 ? 1 : 0) + (has ? 1 : 0) + (s.valueless() ? 1 : 0);
}
static_assert(sentinel_niche_constexpr() == 3);

static void test_engine_access()
{
  SECTION("union_storage: construction / access / switching");
  union_storage<int, double, long> s;
  CHECK(s.valueless());
  s.emplace<0>(42);
  CHECK(s.index() == 0);
  CHECK(s.get<0>() == 42);
  s.get<0>() = 43;
  CHECK(s.get<0>() == 43);
  s.emplace<1>(2.5);
  CHECK(s.index() == 1);
  CHECK(s.get<1>() == 2.5);
  s.emplace<2>(7L);
  CHECK(s.index() == 2);
  CHECK(s.get<2>() == 7L);
  s.destroy<2>();
  CHECK(s.valueless());
}

static void test_engine_copy_move()
{
  SECTION("union_storage: copy / move / assign / swap");
  using storage = union_storage<int, std::string>;

  storage source;
  source.emplace<1>(std::string("hello"));

  storage copied;
  copied.copy_construct_from(source);
  CHECK(copied.index() == 1);
  CHECK(copied.get<1>() == "hello");

  storage moved;
  moved.move_construct_from(std::move(copied));
  CHECK(moved.index() == 1);
  CHECK(moved.get<1>() == "hello");

  storage target;
  target.emplace<0>(7);
  target.copy_assign_from(source);
  CHECK(target.index() == 1);
  CHECK(target.get<1>() == "hello");

  storage same;
  same.emplace<1>(std::string("world"));
  same.copy_assign_from(source);
  CHECK(same.get<1>() == "hello");

  storage left;
  left.emplace<0>(3);
  storage right;
  right.emplace<1>(std::string("z"));
  left.swap(right);
  CHECK(left.index() == 1);
  CHECK(left.get<1>() == "z");
  CHECK(right.index() == 0);
  CHECK(right.get<0>() == 3);

  storage empty;
  target.copy_assign_from(empty);
  CHECK(target.valueless());
  target.destroy_active();
  CHECK(target.valueless());
}

static void test_pointer_niche()
{
  SECTION("pointer_niche_storage: rebind and write-through");
  int x = 1;
  int y = 2;
  pointer_niche_storage<int &> r;
  CHECK(r.valueless());
  r.emplace<0>(x);
  r.get<0>() = 10;
  CHECK(x == 10);
  r.emplace<0>(y);
  r.get<0>() = 20;
  CHECK(y == 20);
  CHECK(x == 10);
}

static void test_sentinel_niche()
{
  SECTION("sentinel_storage: has_value / emplace / swap");
  sentinel_storage<niche_handle> a;
  CHECK(a.valueless());
  a.emplace<0>(niche_handle::b);
  CHECK(a.has_value());
  CHECK(a.get<0>() == niche_handle::b);
  sentinel_storage<niche_handle> b;
  a.swap(b);
  CHECK(a.valueless());
  CHECK(b.has_value() && b.get<0>() == niche_handle::b);
}

struct engine_model
{
  std::size_t index { 3 }; // 3 == valueless for union_storage<int, string, double>
  int i { 0 };
  std::string s {};
  double d { 0.0 };
};

using fuzz_storage = union_storage<int, std::string, double>;

void check_engine(fuzz_storage const &u, engine_model const &m)
{
  CHECK(u.index() == m.index);
  switch (m.index) {
    case 0: CHECK(u.get<0>() == m.i); break;
    case 1: CHECK(u.get<1>() == m.s); break;
    case 2: CHECK(u.get<2>() == m.d); break;
    default: CHECK(u.valueless()); break;
  }
}

std::string random_string()
{
  std::size_t const length = next_below(9);
  std::string out;
  out.reserve(length);
  for (std::size_t k = 0; k < length; ++k) {
    out.push_back(static_cast<char>('a' + next_below(26)));
  }
  return out;
}

static void test_fuzz_engine()
{
  SECTION("union_storage: randomized operations against model");
  fuzz_storage a;
  fuzz_storage b;
  engine_model ma;
  engine_model mb;

  for (int step = 0; step < 20000; ++step) {
    switch (next_below(6)) {
      case 0: {
        int const v = next_range(-100, 100);
        a.emplace<0>(v);
        ma = engine_model { 0, v, {}, 0.0 };
        break;
      }
      case 1: {
        std::string s = random_string();
        a.emplace<1>(s);
        ma = engine_model { 1, 0, s, 0.0 };
        break;
      }
      case 2: {
        double const v = static_cast<double>(next_range(-100, 100)) + 0.25;
        a.emplace<2>(v);
        ma = engine_model { 2, 0, {}, v };
        break;
      }
      case 3:
        a.destroy_active();
        ma = engine_model {};
        break;
      case 4:
        a.copy_assign_from(b);
        ma = mb;
        break;
      default:
        a.swap(b);
        std::swap(ma, mb);
        break;
    }
    check_engine(a, ma);
    check_engine(b, mb);
  }
}

static void test_exception_safety()
{
  SECTION("union_storage: exception safety (no leak, atomic transitions)");
  using storage = union_storage<throwing_type, std::string>;
  CHECK(throwing_type::live == 0);

  {
    storage s;
    s.emplace<0>(1);
    CHECK(s.index() == 0);
    CHECK(throwing_type::live == 1);
    throwing_type::throw_ctor = true;
    bool threw                = false;
    try {
      s.emplace<0>(2);
    } catch (int) {
      threw = true;
    }
    throwing_type::throw_ctor = false;
    CHECK(threw);
    CHECK(s.valueless());
    CHECK(throwing_type::live == 0);
  }
  CHECK(throwing_type::live == 0);

  {
    storage source;
    source.emplace<0>(7);
    storage target;
    target.emplace<0>(8);
    CHECK(throwing_type::live == 2);
    throwing_type::throw_copy = true;
    bool threw                = false;
    try {
      target.copy_assign_from(source); // same index: assignment throws, tag unchanged
    } catch (int) {
      threw = true;
    }
    throwing_type::throw_copy = false;
    CHECK(threw);
    CHECK(target.index() == 0);
    CHECK(throwing_type::live == 2);
  }
  CHECK(throwing_type::live == 0);

  {
    storage source;
    source.emplace<0>(5);
    storage target;
    throwing_type::throw_copy = true;
    bool threw                = false;
    try {
      target.copy_construct_from(source); // construction throws: target stays valueless
    } catch (int) {
      threw = true;
    }
    throwing_type::throw_copy = false;
    CHECK(threw);
    CHECK(target.valueless());
    CHECK(throwing_type::live == 1);
  }
  CHECK(throwing_type::live == 0);
}

} // namespace

int main()
{
  test_engine_access();
  test_engine_copy_move();
  test_pointer_niche();
  test_sentinel_niche();
  test_fuzz_engine();
  test_exception_safety();

  std::printf("\n===============================\n");
  std::printf("PASS: %d   FAIL: %d\n", g_pass, g_fail);
  std::printf("===============================\n");
  return g_fail == 0 ? 0 : 1;
}
