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

// test_functional.cpp
//
// Acceptance tests for stdex::move_only_function (P0288), stdex::copyable_function
// (P2548) and stdex::function_ref (P0792/P3948/P3961).
//
// The test is intentionally written as a self-contained executable so the same
// translation unit can be built with MSVC, GCC and Clang under -std=c++20.
// Sections cover:
//   - compile-time API/constraint checks for all signature specializations;
//   - construction, assignment, invocation, swap and empty-state semantics;
//   - cv/ref/noexcept-qualified invocation matrix;
//   - SBO and heap lifetime management / exception safety (white box);
//   - CTAD and constant_wrapper paths for function_ref;
//   - cross-specialization function_ref conversion semantics;
//   - model-based assignment/ invocation sequences (black box).

#include <cstddef>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "functional.hpp"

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

int free_add(int x) noexcept
{
  return x + 1;
}

int free_sub(int x)
{
  return x - 1;
}

int free_first(int x, int y)
{
  return x * 10 + y;
}

struct move_only_callable
{
  int value;

  explicit move_only_callable(int v)
      : value(v)
  {
  }

  move_only_callable(move_only_callable &&) noexcept             = default;
  move_only_callable &operator= (move_only_callable &&) noexcept = default;
  move_only_callable(move_only_callable const &)                 = delete;
  move_only_callable &operator= (move_only_callable const &)     = delete;

  int operator() (int x) { return value + x; }
};

struct copy_only_callable
{
  int value;

  explicit copy_only_callable(int v)
      : value(v)
  {
  }

  copy_only_callable(copy_only_callable const &)             = default;
  copy_only_callable &operator= (copy_only_callable const &) = default;

  int operator() (int x) const { return value + x; }
};

struct const_callable
{
  int value;

  int operator() (int x) const { return value + x; }
};

struct lvalue_callable
{
  int operator() (int x) & { return x + 10; }
};

struct rvalue_callable
{
  int operator() (int x) && { return x + 20; }
};

struct const_lvalue_callable
{
  int operator() (int x) const & { return x + 30; }
};

struct const_rvalue_callable
{
  int operator() (int x) const && { return x + 40; }
};

struct init_list_callable
{
  int sum = 0;

  init_list_callable(std::initializer_list<int> il)
  {
    for (int x : il) {
      sum += x;
    }
  }

  int operator() (int x) const { return sum + x; }
};

struct big_callable
{
  int value;
  char padding[64] {};

  explicit big_callable(int v)
      : value(v)
  {
  }

  big_callable(big_callable const &)     = default;
  big_callable(big_callable &&) noexcept = default;

  int operator() (int x) const { return value + x; }
};

struct member_holder
{
  int data = 4;

  int method(int x) const noexcept { return data + x; }

  int plain(int x) const { return data + x; }
};

struct overloaded_pointer_callable
{
  int operator() (int *) const { return 100; }

  int operator() (int const *) const { return 200; }
};

void call_function_pointer(void (*p)())
{
  p();
}

int g_function_pointer_calls = 0;

void function_pointer_target()
{
  ++g_function_pointer_calls;
}

int add1(int x) { return x + 1; }
int add2(int x) { return x + 2; }
int add3(int x) { return x + 3; }
short short_add1(int x) { return static_cast<short>(x + 1); }
int sub1(int x) noexcept { return x - 1; }
int sub2(int x) noexcept { return x - 2; }
int zero() { return 0; }

int global_sink = 0;
void sink(int x) { global_sink = x; }

int &identity_ref(int &x) { return x; }

int source_a() { return 1; }
int source_b() { return 2; }

struct Functor
{
  int bias = 0;
  int operator()(int x) const { return x + bias; }
};

struct MutableFunctor
{
  int calls = 0;
  int operator()(int x) { return x + ++calls; }
};

struct ConstnessProbe
{
  int operator()() { return 1; }
  int operator()() const noexcept { return 2; }
};

struct Widget
{
  int value = 0;
  int add(int x) noexcept
  {
    value += x;
    return value;
  }
  int get() const noexcept { return value;
  }
};

struct Point
{
  int x;
};

int weighted(Point &p, int k) noexcept { return p.x * k; }
int weighted_ptr(Point *p, int k) noexcept { return p->x * k; }
int apply1(int (*fn)(int), int x) noexcept { return fn(x); }

constexpr int answer() noexcept { return 42; }

constexpr int square(int x) noexcept { return x * x; }
int plainfn(int x) { return x * 10; }

struct Plus3
{
  constexpr int operator()(int x) const noexcept { return x + 3; }
};
constexpr Plus3 plus3_obj {};

struct ConstProbe
{
  int mut() { return 11; }
  int c() const { return 12; }
};

struct IntConstNoexcept
{
  int operator()(int x) const noexcept { return x; }
};

struct Lref
{
  int twice(int x) & noexcept { return 2 * x; }
  int plus1(int x) & { return x + 1; }
};

struct VolWidget
{
  int value = 0;
  int get() volatile { return value; }
  int get_cv() const volatile & noexcept { return value; }
};

struct tracked
{
  inline static int live        = 0;
  inline static bool throw_copy = false;
  int value;
  char padding[40] {};

  explicit tracked(int v)
      : value(v)
  {
    ++live;
  }

  tracked(tracked const &other)
      : value(other.value)
  {
    if (throw_copy) {
      throw std::runtime_error("copy");
    }
    ++live;
  }

  tracked(tracked &&other) noexcept
      : value(other.value)
  {
    ++live;
  }

  tracked &operator= (tracked const &) = default;
  tracked &operator= (tracked &&)      = default;

  ~tracked() { --live; }

  int operator() (int x) const { return value + x; }
};

struct small_throwing
{
  inline static bool throw_copy = false;
  inline static int live        = 0;
  int value;

  explicit small_throwing(int v)
      : value(v)
  {
    ++live;
  }

  small_throwing(small_throwing const &other)
      : value(other.value)
  {
    if (throw_copy) {
      throw std::runtime_error("small copy");
    }
    ++live;
  }

  small_throwing(small_throwing &&other) noexcept
      : value(other.value)
  {
    ++live;
  }

  ~small_throwing() { --live; }

  int operator() (int x) const { return value + x; }
};

struct small_tracked
{
  inline static int live = 0;
  int value;

  explicit small_tracked(int v)
      : value(v)
  {
    ++live;
  }

  small_tracked(small_tracked const &other)
      : value(other.value)
  {
    ++live;
  }

  small_tracked(small_tracked &&other) noexcept
      : value(other.value)
  {
    ++live;
  }

  ~small_tracked() { --live; }

  int operator() (int x) const { return value + x; }
};

// Compile-time checks: every cv/ref/noexcept specialization must exist.
using M0  = stdex::move_only_function<int(int)>;
using M1  = stdex::move_only_function<int(int) noexcept>;
using M2  = stdex::move_only_function<int(int) &>;
using M3  = stdex::move_only_function<int(int) & noexcept>;
using M4  = stdex::move_only_function<int(int) &&>;
using M5  = stdex::move_only_function<int(int) && noexcept>;
using M6  = stdex::move_only_function<int(int) const>;
using M7  = stdex::move_only_function<int(int) const noexcept>;
using M8  = stdex::move_only_function<int(int) const &>;
using M9  = stdex::move_only_function<int(int) const & noexcept>;
using M10 = stdex::move_only_function<int(int) const &&>;
using M11 = stdex::move_only_function<int(int) const && noexcept>;

using C0  = stdex::copyable_function<int(int)>;
using C1  = stdex::copyable_function<int(int) noexcept>;
using C2  = stdex::copyable_function<int(int) &>;
using C3  = stdex::copyable_function<int(int) & noexcept>;
using C4  = stdex::copyable_function<int(int) &&>;
using C5  = stdex::copyable_function<int(int) && noexcept>;
using C6  = stdex::copyable_function<int(int) const>;
using C7  = stdex::copyable_function<int(int) const noexcept>;
using C8  = stdex::copyable_function<int(int) const &>;
using C9  = stdex::copyable_function<int(int) const & noexcept>;
using C10 = stdex::copyable_function<int(int) const &&>;
using C11 = stdex::copyable_function<int(int) const && noexcept>;

using R0 = stdex::function_ref<int(int)>;
using R1 = stdex::function_ref<int(int) noexcept>;
using R2 = stdex::function_ref<int(int) const>;
using R3 = stdex::function_ref<int(int) const noexcept>;

static_assert(std::is_class_v<M0> && std::is_class_v<M1> && std::is_class_v<M2> && std::is_class_v<M3>);
static_assert(std::is_class_v<M4> && std::is_class_v<M5> && std::is_class_v<M6> && std::is_class_v<M7>);
static_assert(std::is_class_v<M8> && std::is_class_v<M9> && std::is_class_v<M10> && std::is_class_v<M11>);
static_assert(std::is_class_v<C0> && std::is_class_v<C1> && std::is_class_v<C2> && std::is_class_v<C3>);
static_assert(std::is_class_v<C4> && std::is_class_v<C5> && std::is_class_v<C6> && std::is_class_v<C7>);
static_assert(std::is_class_v<C8> && std::is_class_v<C9> && std::is_class_v<C10> && std::is_class_v<C11>);
static_assert(std::is_class_v<R0> && std::is_class_v<R1> && std::is_class_v<R2> && std::is_class_v<R3>);

static_assert(std::is_move_constructible_v<M0>);
static_assert(!std::is_copy_constructible_v<M0>);
static_assert(std::is_nothrow_move_constructible_v<M0>);
static_assert(std::is_copy_constructible_v<C0>);
static_assert(std::is_nothrow_move_constructible_v<C0>);
static_assert(std::is_same_v<M0::result_type, int>);
static_assert(std::is_same_v<C0::result_type, int>);
static_assert(std::is_trivially_copyable_v<R0>);
static_assert(sizeof(R0) == 2 * sizeof(void *));
static_assert(!std::is_default_constructible_v<R0>);

// F3: is_copy_constructible is a Mandate, not a Constraint; the trait sees the
// constructor as viable even though instantiation must diagnose the violation.
static_assert(std::is_constructible_v<C0, move_only_callable>);
static_assert(!std::is_assignable_v<M0 &, int>);
static_assert(!std::is_assignable_v<C0 &, int>);

// F1: member-pointer deduction guides only accept the standard 8 forms.
static_assert(std::is_same_v<
              decltype(stdex::function_ref(stdex::cw<&member_holder::method>, std::declval<member_holder &>())),
              stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<
              decltype(stdex::function_ref(stdex::cw<&member_holder::plain>, std::declval<member_holder &>())),
              stdex::function_ref<int(int)>>);
static_assert(std::is_same_v<
              decltype(stdex::function_ref(stdex::cw<&member_holder::data>, std::declval<member_holder &>())),
              stdex::function_ref<int &() noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(free_add)), stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&free_add>)), stdex::function_ref<int(int) noexcept>>);

// P3961R1 assignment conversion directions.
static_assert(std::is_assignable_v<stdex::function_ref<int(int)> &, stdex::function_ref<int(int) noexcept>>);
static_assert(!std::is_assignable_v<stdex::function_ref<int(int) noexcept> &, stdex::function_ref<int(int)>>);
static_assert(std::is_assignable_v<stdex::function_ref<int(int)> &, stdex::function_ref<int(int) const>>);
static_assert(!std::is_assignable_v<stdex::function_ref<int(int) const> &, stdex::function_ref<int(int)>>);

// function_ref type properties (mirroring function_ref_test.cpp)
using fr_plain       = stdex::function_ref<int(int)>;
using fr_const       = stdex::function_ref<int(int) const>;
using fr_noex        = stdex::function_ref<int(int) noexcept>;
using fr_const_noex  = stdex::function_ref<int(int) const noexcept>;

static_assert(std::is_trivially_copyable_v<fr_plain>);
static_assert(std::is_trivially_copyable_v<fr_const>);
static_assert(std::is_trivially_copyable_v<fr_noex>);
static_assert(std::is_trivially_copyable_v<fr_const_noex>);

static_assert(std::is_copy_constructible_v<fr_plain>);
static_assert(std::is_copy_assignable_v<fr_plain>);
static_assert(std::is_copy_constructible_v<fr_const>);
static_assert(std::is_copy_assignable_v<fr_const>);

static_assert(std::is_nothrow_copy_constructible_v<fr_plain>);
static_assert(std::is_nothrow_copy_assignable_v<fr_plain>);
static_assert(std::is_trivially_copy_constructible_v<fr_plain>);
static_assert(std::is_trivially_copy_assignable_v<fr_plain>);
static_assert(std::is_trivially_destructible_v<fr_plain>);

static_assert(!std::is_default_constructible_v<fr_plain>);
static_assert(!std::is_default_constructible_v<fr_const>);
static_assert(!std::is_default_constructible_v<fr_noex>);
static_assert(!std::is_default_constructible_v<fr_const_noex>);

static_assert(!std::is_constructible_v<fr_plain, int>);
static_assert(!std::is_constructible_v<fr_plain, void (*)()>);
static_assert(!std::is_constructible_v<fr_plain, int*>);          // not invocable
static_assert(!std::is_constructible_v<fr_plain, int (*)(int, int)>);

static_assert(std::is_constructible_v<fr_plain, int (*)(int)>);
static_assert(std::is_constructible_v<fr_plain, int (&)(int)>);
static_assert(std::is_constructible_v<fr_plain, Functor &>);
static_assert(std::is_constructible_v<fr_plain, MutableFunctor &>);
static_assert(!std::is_constructible_v<fr_const, MutableFunctor &>);

static_assert(std::is_constructible_v<fr_noex, decltype(sub1) &>);
static_assert(!std::is_constructible_v<fr_noex, decltype(add1) &>);
static_assert(std::is_constructible_v<fr_plain, decltype(sub1) &>);

// member pointers cannot go through the F&& constructor
static_assert(!std::is_constructible_v<fr_plain, int Widget::*>);
static_assert(!std::is_constructible_v<fr_plain, int (Widget::*)(int)>);

// assignment rules
static_assert(std::is_assignable_v<fr_plain &, fr_plain>);
static_assert(std::is_assignable_v<fr_plain &, int (*)(int)>);
static_assert(!std::is_assignable_v<fr_plain &, int>);
static_assert(!std::is_assignable_v<fr_plain &, Functor &>);
static_assert(std::is_assignable_v<fr_plain &, decltype(stdex::cw<&square>)>);

// conversions between function_ref specializations
static_assert(std::is_constructible_v<fr_const, fr_plain>);
static_assert(std::is_constructible_v<fr_plain, fr_const>);
static_assert(std::is_constructible_v<fr_plain, fr_noex>);
static_assert(!std::is_constructible_v<fr_noex, fr_plain>);
static_assert(std::is_constructible_v<fr_const_noex, fr_noex>);
static_assert(std::is_constructible_v<fr_noex, fr_const_noex>);

static_assert(!std::is_assignable_v<fr_const &, fr_plain>);
static_assert(std::is_assignable_v<fr_plain &, fr_const>);
static_assert(std::is_nothrow_assignable_v<fr_plain &, fr_const>);
static_assert(std::is_assignable_v<fr_noex &, fr_const_noex>);
static_assert(!std::is_assignable_v<fr_const_noex &, fr_noex>);
static_assert(std::is_constructible_v<stdex::function_ref<long(int)>, fr_plain>);

// noexcept of operator()
static_assert(!noexcept(std::declval<fr_plain &>()(1)));
static_assert(noexcept(std::declval<fr_noex &>()(1)));
static_assert(!noexcept(std::declval<fr_const &>()(1)));
static_assert(noexcept(std::declval<fr_const_noex &>()(1)));

// deduction guides
static_assert(std::is_same_v<decltype(stdex::function_ref(add1)), stdex::function_ref<int(int)>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(&add1)), stdex::function_ref<int(int)>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&square>)),
                             stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&sub1>)),
                             stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&Widget::add>, std::declval<Widget &>())),
                             stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&Widget::get>, std::declval<Widget &>())),
                             stdex::function_ref<int() noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&Point::x>, std::declval<Point &>())),
                             stdex::function_ref<int &() noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&Point::x>, std::declval<Point *>())),
                             stdex::function_ref<int &() noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&weighted>, std::declval<Point &>())),
                             stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&weighted_ptr>, std::declval<Point *>())),
                             stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&Lref::twice>, std::declval<Lref &>())),
                             stdex::function_ref<int(int) noexcept>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&Lref::plus1>, std::declval<Lref &>())),
                             stdex::function_ref<int(int)>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&VolWidget::get>, std::declval<VolWidget &>())),
                             stdex::function_ref<int()>>);
static_assert(std::is_same_v<decltype(stdex::function_ref(stdex::cw<&VolWidget::get_cv>, std::declval<VolWidget &>())),
                             stdex::function_ref<int() noexcept>>);

// rvalue objects cannot be bound by the constant_wrapper object constructor
static_assert(!std::is_constructible_v<stdex::function_ref<int(int) noexcept>,
                                       decltype(stdex::cw<&Widget::add>),
                                       Widget &&>);
// ... but they can be bound through the pointer constructor
static_assert(std::is_constructible_v<stdex::function_ref<int(int) noexcept>,
                                      decltype(stdex::cw<&Widget::add>),
                                      Widget *>);

// constant_wrapper constructors are needed for member pointers
static_assert(std::is_constructible_v<stdex::function_ref<int(Widget &)>, decltype(stdex::cw<&Widget::get>)>);

// defaulted copy operations are constexpr
constexpr int constexpr_copy_and_assign()
{
  stdex::function_ref<int(int) noexcept> a(stdex::cw<&square>);
  stdex::function_ref<int(int) noexcept> b(stdex::cw<&square>);
  a = b;
  stdex::function_ref<int(int) noexcept> c = a;
  (void)c;
  return 0;
}
static_assert(constexpr_copy_and_assign() == 0);

void test_move_only_function()
{
  SECTION("move_only_function: empty state, move-only targets and assignment");
  M0 empty;
  CHECK(!empty);
  CHECK(!static_cast<bool>(empty));
  M0 nullPtr(nullptr);
  CHECK(!nullPtr);

  int (*nullFunction)(int) = nullptr;
  M0 nullFunctionWrapper(nullFunction);
  CHECK(!nullFunctionWrapper);

  using member_signature                      = stdex::move_only_function<int(member_holder &, int)>;
  int (member_holder::*nullMember)(int) const = nullptr;
  member_signature nullMemberWrapper(nullMember);
  CHECK(!nullMemberWrapper);

  M0 first = move_only_callable(10);
  CHECK(first(5) == 15);
  CHECK(static_cast<bool>(first));

  M0 second = std::move(first);
  CHECK(!first);
  CHECK(second(1) == 11);

  first = move_only_callable(20);
  CHECK(first(2) == 22);
  first = nullptr;
  CHECK(!first);

  M0 assigned = free_add;
  CHECK(assigned(3) == 4);
  assigned = &free_sub;
  CHECK(assigned(3) == 2);

  const_callable constObj { 100 };
  M0 refWrapper = std::ref(constObj);
  CHECK(refWrapper(1) == 101);

  M0 inPlace(std::in_place_type<move_only_callable>, 30);
  CHECK(inPlace(1) == 31);
  M0 initializerList(std::in_place_type<init_list_callable>, { 1, 2, 3 });
  CHECK(initializerList(4) == 10);

  using member_function_type = stdex::move_only_function<int(member_holder &, int)>;
  member_holder memberObject;
  member_function_type memberFunction(&member_holder::method);
  CHECK(memberFunction(memberObject, 3) == 7);
  M0 swapLeft  = &free_add;
  M0 swapRight = &free_sub;
  swap(swapLeft, swapRight);
  CHECK(swapLeft(1) == 0);
  CHECK(swapRight(1) == 2);
  CHECK(swapLeft != nullptr);
  CHECK(nullptr != swapLeft);

  M0 selfMove       = &free_add;
  M0 &selfMoveAlias = selfMove;
  selfMove          = std::move(selfMoveAlias);
  CHECK(selfMove(1) == 2);

  SECTION("move_only_function: cv/ref/noexcept invocation matrix");
  M0 m0 = [](int x) { return x + 1; };
  CHECK(m0(1) == 2);
  M1 m1 = [](int x) noexcept { return x + 2; };
  CHECK(m1(1) == 3);
  M2 m2 = lvalue_callable {};
  CHECK(m2(1) == 11);
  M3 m3 = [](int x) noexcept { return x + 12; };
  CHECK(m3(1) == 13);
  M4 m4 = rvalue_callable {};
  CHECK(std::move(m4)(1) == 21);
  M5 m5 = [](int x) noexcept { return x + 22; };
  CHECK(std::move(m5)(1) == 23);
  M6 m6 = const_callable { 30 };
  CHECK(m6(1) == 31);
  M7 m7 = [](int x) noexcept { return x + 32; };
  CHECK(m7(1) == 33);
  M8 m8 = const_lvalue_callable {};
  CHECK(m8(1) == 31);
  M9 m9 = [](int x) noexcept { return x + 42; };
  CHECK(m9(1) == 43);
  M10 m10 = const_rvalue_callable {};
  CHECK(std::move(m10)(1) == 41);
  M11 m11 = [](int x) noexcept { return x + 52; };
  CHECK(std::move(m11)(1) == 53);
}

struct ref_mutator
{
  void operator() (int &x) const noexcept { ++x; }
};

void test_void_and_reference_arguments()
{
  SECTION("void return and reference arguments");
  stdex::move_only_function<void(int &)> moveFn = ref_mutator {};
  int moveValue                                 = 1;
  moveFn(moveValue);
  CHECK(moveValue == 2);

  stdex::copyable_function<void(int &)> copyFn = ref_mutator {};
  int copyValue                                = 1;
  copyFn(copyValue);
  CHECK(copyValue == 2);

  ref_mutator mutator;
  stdex::function_ref<void(int &)> refFn = mutator;
  int refValue                           = 1;
  refFn(refValue);
  CHECK(refValue == 2);
}

void test_copyable_function()
{
  SECTION("copyable_function: copy, move, assignment and empty state");
  C0 empty;
  CHECK(!empty);
  C0 nullPtr(nullptr);
  CHECK(!nullPtr);

  C0 first = copy_only_callable(10);
  CHECK(first(1) == 11);
  C0 second = first;
  CHECK(second(1) == 11);
  C0 third = std::move(first);
  CHECK(third(1) == 11);
  CHECK(!first);

  second = third;
  CHECK(second(2) == 12);
  second = copy_only_callable(20);
  CHECK(second(3) == 23);
  second = nullptr;
  CHECK(!second);

  C0 emptySource;
  C0 copyOfEmpty = emptySource;
  CHECK(!copyOfEmpty);

  C0 big = big_callable(30);
  CHECK(big(1) == 31);
  C0 bigCopy = big;
  CHECK(bigCopy(2) == 32);

  C0 initializerList(std::in_place_type<init_list_callable>, { 4, 5 });
  CHECK(initializerList(1) == 10);

  using copy_member_function_type = stdex::copyable_function<int(member_holder &, int)>;
  member_holder copyMemberObject;
  copy_member_function_type copyMemberFunction(&member_holder::method);
  CHECK(copyMemberFunction(copyMemberObject, 4) == 8);
  C0 swapLeft  = &free_add;
  C0 swapRight = &free_sub;
  swap(swapLeft, swapRight);
  CHECK(swapLeft(1) == 0);
  CHECK(swapRight(1) == 2);

  C0 selfMove       = &free_add;
  C0 &selfMoveAlias = selfMove;
  selfMove          = std::move(selfMoveAlias);
  CHECK(selfMove(1) == 2);

  SECTION("copyable_function: cv/ref/noexcept invocation matrix");
  C0 c0 = [](int x) { return x + 1; };
  CHECK(c0(1) == 2);
  C1 c1 = [](int x) noexcept { return x + 2; };
  CHECK(c1(1) == 3);
  C2 c2 = lvalue_callable {};
  CHECK(c2(1) == 11);
  C3 c3 = [](int x) noexcept { return x + 12; };
  CHECK(c3(1) == 13);
  C4 c4 = rvalue_callable {};
  CHECK(std::move(c4)(1) == 21);
  C5 c5 = [](int x) noexcept { return x + 22; };
  CHECK(std::move(c5)(1) == 23);
  C6 c6 = const_callable { 30 };
  CHECK(c6(1) == 31);
  C7 c7 = [](int x) noexcept { return x + 32; };
  CHECK(c7(1) == 33);
  C8 c8 = const_lvalue_callable {};
  CHECK(c8(1) == 31);
  C9 c9 = [](int x) noexcept { return x + 42; };
  CHECK(c9(1) == 43);
  C10 c10 = const_rvalue_callable {};
  CHECK(std::move(c10)(1) == 41);
  C11 c11 = [](int x) noexcept { return x + 52; };
  CHECK(std::move(c11)(1) == 53);

  SECTION("copyable_function: lifetime and copy exception safety");
  CHECK(tracked::live == 0);
  {
    C0 a = tracked(1);
    CHECK(tracked::live == 1);
    C0 b = a;
    CHECK(tracked::live == 2);
    b = a;
    CHECK(tracked::live == 2);
    C0 c = std::move(a);
    CHECK(tracked::live == 2);
    c = tracked(3);
    CHECK(tracked::live == 2);
    c = nullptr;
    CHECK(tracked::live == 1);
    b = nullptr;
    CHECK(tracked::live == 0);
  }
  CHECK(tracked::live == 0);

  {
    tracked::throw_copy = true;
    C0 a                = tracked(1);
    C0 b                = tracked(2);
    bool threw          = false;
    try {
      b = a;
    } catch (std::runtime_error const &) {
      threw = true;
    }
    CHECK(threw);
    CHECK(b(1) == 3);
    tracked::throw_copy = false;
  }
  CHECK(tracked::live == 0);

  CHECK(small_tracked::live == 0);
  {
    C0 a = small_tracked(2);
    CHECK(small_tracked::live == 1);
    C0 b = a;
    CHECK(small_tracked::live == 2);
    b = a;
    CHECK(small_tracked::live == 2);
    b = nullptr;
    a = nullptr;
    CHECK(small_tracked::live == 0);
  }
  CHECK(small_tracked::live == 0);

  CHECK(small_throwing::live == 0);
  {
    small_throwing::throw_copy = true;
    C0 a                       = small_throwing(1);
    C0 b                       = small_throwing(2);
    bool threw                 = false;
    try {
      b = a;
    } catch (std::runtime_error const &) {
      threw = true;
    }
    CHECK(threw);
    CHECK(b(1) == 3);
    small_throwing::throw_copy = false;
  }
  CHECK(small_throwing::live == 0);
}

void test_function_ref()
{
  SECTION("function_ref: function pointers, function objects and CTAD");
  R0 f = free_add;
  CHECK(f(1) == 2);
  f = &free_sub;
  CHECK(f(1) == 0);

  const_callable object { 7 };
  R0 objectRef = object;
  CHECK(objectRef(1) == 8);

  int captured  = 5;
  auto closure  = [&captured](int x) { return x + captured; };
  R0 closureRef = closure;
  CHECK(closureRef(1) == 6);

  R1 noexceptRef = free_add;
  CHECK(noexceptRef(1) == 2);

  const_callable constObject { 9 };
  R2 constRef = constObject;
  CHECK(constRef(1) == 10);
  auto noexceptCallable = [](int x) noexcept { return x + 11; };
  R3 constNoexceptRef   = noexceptCallable;
  CHECK(constNoexceptRef(1) == 12);

  int (*pointerVariable)(int) = free_add;
  R0 pointerVariableRef       = pointerVariable;
  pointerVariable             = free_sub;
  CHECK(pointerVariableRef(5) == 6);
  R1 explicitFunctionPointer(&free_add);
  CHECK(explicitFunctionPointer(6) == 7);
  auto deducedPointer = stdex::function_ref(free_add);
  static_assert(std::is_same_v<decltype(deducedPointer), stdex::function_ref<int(int) noexcept>>);
  CHECK(deducedPointer(2) == 3);

  SECTION("function_ref: constant_wrapper paths and member pointers");
  member_holder holder;
  R0 memberRef(stdex::cw<&member_holder::method>, holder);
  CHECK(memberRef(5) == 9);
  R0 memberPointerRef(stdex::cw<&member_holder::method>, &holder);
  CHECK(memberPointerRef(6) == 10);

  stdex::function_ref<int &()> dataRef(stdex::cw<&member_holder::data>, holder);
  CHECK(&dataRef() == &holder.data);
  dataRef() = 42;
  CHECK(holder.data == 42);

  stdex::function_ref<int() const> constDataRef(stdex::cw<&member_holder::data>, &holder);
  CHECK(constDataRef() == 42);
  stdex::function_ref<int(int) const> constMethodRef(stdex::cw<&member_holder::method>, &holder);
  CHECK(constMethodRef(1) == 43);

  int overloadValue          = 5;
  int const *overloadPointer = &overloadValue;
  stdex::function_ref<int()> overloadRef(stdex::cw<overloaded_pointer_callable {}>, overloadPointer);
  CHECK(overloadRef() == 200);

  stdex::function_ref<void()> functionPointerRef(stdex::cw<&call_function_pointer>, function_pointer_target);
  functionPointerRef();
  CHECK(g_function_pointer_calls == 1);

  int boundValue = 4;
  stdex::function_ref<int(int)> firstArgRef(stdex::cw<&free_first>, boundValue);
  CHECK(firstArgRef(3) == 43);

  auto cwDeduced = stdex::function_ref(stdex::cw<&member_holder::method>, holder);
  static_assert(std::is_same_v<decltype(cwDeduced), stdex::function_ref<int(int) noexcept>>);
  CHECK(cwDeduced(1) == 43);

  auto functionPtrCw = stdex::function_ref(stdex::cw<&free_add>);
  CHECK(functionPtrCw(8) == 9);

  SECTION("function_ref: copying, assignment and cross-specialization conversion");
  R0 copy = f;
  CHECK(copy(1) == 0);
  copy = f;
  CHECK(copy(2) == 1);

  R0 cross = f;
  {
    R1 source = free_add;
    cross     = source;
  }
  CHECK(cross(10) == 11);

  R1 noexceptTarget    = free_add;
  R0 nonNoexceptTarget = noexceptTarget;
  CHECK(nonNoexceptTarget(2) == 3);

  // Conversion from a const-target reference to a non-const-target reference
  // is allowed; the reverse direction is rejected by the deleted assignment.
  const_callable constSourceObject { 20 };
  R2 constSource = constSourceObject;
  R0 fromConst   = constSource;
  CHECK(fromConst(2) == 22);

  SECTION("function_ref: black-box assignment sequences");
  auto plusTwo    = [](int x) { return x + 2; };
  auto timesThree = [](int x) { return x * 3; };
  R0 sequence     = free_add;
  CHECK(sequence(1) == 2);
  R0 plusRef = plusTwo;
  sequence   = plusRef;
  CHECK(sequence(2) == 4);
  R0 timesRef = timesThree;
  sequence    = timesRef;
  CHECK(sequence(3) == 9);
  sequence = &free_sub;
  CHECK(sequence(4) == 3);
}

void test_lwg_4255_and_black_box()
{
  SECTION("move_only_function: empty copyable_function remains empty (LWG 4255)");
  stdex::copyable_function<int(int)> emptyCopyable;
  M0 fromEmpty(emptyCopyable);
  CHECK(!fromEmpty);

  stdex::copyable_function<int(int)> nonEmptyCopyable = free_add;
  M0 fromNonEmpty(nonEmptyCopyable);
  CHECK(fromNonEmpty(1) == 2);

  SECTION("black-box: repeated assignment/invocation sequence");
  M0 moveSequence;
  C0 copySequence;
  int callCount = 0;
  auto counting = [&callCount](int x) { ++callCount; return x + 5; };
  for (int i = 0; i < 8; ++i) {
    switch (i % 4) {
    case 0 :
      moveSequence = free_add;
      CHECK(moveSequence(i) == i + 1);
      copySequence = free_add;
      CHECK(copySequence(i) == i + 1);
      break;
    case 1 :
      moveSequence = counting;
      CHECK(moveSequence(i) == i + 5);
      copySequence = counting;
      CHECK(copySequence(i) == i + 5);
      break;
    case 2 :
      moveSequence = move_only_callable(i);
      CHECK(moveSequence(1) == i + 1);
      copySequence = copy_only_callable(i);
      CHECK(copySequence(1) == i + 1);
      break;
    default :
      moveSequence = nullptr;
      copySequence = nullptr;
      CHECK(!moveSequence);
      CHECK(!copySequence);
      break;
    }
  }
  CHECK(callCount == 4);
}

void test_function_ref_runtime_surface()
{
  SECTION("function_ref: basic function calls");
  {
    stdex::function_ref<int(int)> f(add1);
    CHECK(f(1) == 2);

    int (*p)(int) = add2;
    stdex::function_ref<int(int)> g(p);
    CHECK(g(1) == 3);

    stdex::function_ref<int(int)> h(&add3);
    CHECK(h(1) == 4);
  }

  SECTION("function_ref: function objects");
  {
    Functor functor { 5 };
    stdex::function_ref<int(int)> f(functor);
    CHECK(f(1) == 6);
    functor.bias = 20;
    CHECK(f(1) == 21);

    MutableFunctor mut;
    stdex::function_ref<int(int)> m(mut);
    CHECK(m(1) == 2);
    CHECK(m(1) == 3);
    CHECK(mut.calls == 2);

    ConstnessProbe probe;
    stdex::function_ref<int()> p(probe);
    stdex::function_ref<int() const> q(probe);
    CHECK(p() == 1);
    CHECK(q() == 2);
  }

  SECTION("function_ref: return conversions and special results");
  {
    stdex::function_ref<int(int)> f(short_add1);
    CHECK(f(1) == 2);

    stdex::function_ref<void(int)> v(sink);
    v(42);
    CHECK(global_sink == 42);

    stdex::function_ref<void()> d(zero);
    d();

    int x = 3;
    stdex::function_ref<int &(int &)> r(identity_ref);
    CHECK(&r(x) == &x);
  }

  SECTION("function_ref: noexcept specializations");
  {
    stdex::function_ref<int(int) noexcept> f(sub1);
    CHECK(f(10) == 9);
    CHECK(noexcept(f(10)));

    stdex::function_ref<int(int) const noexcept> g(IntConstNoexcept {});
    CHECK(g(3) == 3);
  }

  SECTION("function_ref: constant_wrapper nullary constructor");
  {
    stdex::function_ref<int(int) noexcept> f(stdex::cw<&square>);
    CHECK(f(6) == 36);

    constexpr stdex::function_ref<int(int) noexcept> cf(stdex::cw<&square>);
    CHECK(cf(7) == 49);

    constinit static stdex::function_ref<int(int) noexcept> sf(stdex::cw<&square>);
    (void)sf;

    stdex::function_ref<int(int) noexcept> lf(stdex::cw<plus3_obj>);
    CHECK(lf(4) == 7);

    stdex::function_ref<int(stdex::constant_wrapper<2>)> nf(stdex::cw<&plainfn>);
    CHECK(nf(stdex::cw<2>) == 20);

    constexpr stdex::function_ref<int(int)> ncf(stdex::cw<&plainfn>);
    CHECK(ncf(3) == 30);

    Widget w;
    stdex::function_ref<int(Widget &) noexcept> mf(stdex::cw<&Widget::get>);
    CHECK(mf(w) == 0);

    // an empty argument pack is exempt from the constant-invocation mandate
    stdex::function_ref<int() noexcept> nf0(stdex::cw<&answer>);
    CHECK(nf0() == 42);

    stdex::function_ref<int(int) noexcept> fnp(stdex::cw<&apply1>, &add1);
    CHECK(fnp(4) == 5);

    auto cwv = stdex::cw<&square>;
    stdex::function_ref<int(int) noexcept> from_lvalue_cw(cwv);
    CHECK(from_lvalue_cw(5) == 25);
  }

  SECTION("function_ref: constant_wrapper object constructor");
  {
    Widget w;
    stdex::function_ref<int(int) noexcept> f(stdex::cw<&Widget::add>, w);
    CHECK(f(5) == 5);
    CHECK(f(5) == 10);

    stdex::function_ref<int() const noexcept> g(stdex::cw<&Widget::get>, w);
    CHECK(g() == 10);

    Widget w2;
    stdex::function_ref<int() const noexcept> gp(stdex::cw<&Widget::get>, &w2);
    CHECK(gp() == 0);

    Widget wa { 1 };
    Widget wb { 2 };
    Widget *wp = &wa;
    stdex::function_ref<int() const noexcept> lv(stdex::cw<&Widget::get>, wp);
    CHECK(lv() == 1);
    wp = &wb;
    CHECK(lv() == 2);

    int (*fp)(int) = add1;
    stdex::function_ref<int(int) const noexcept> fpf(stdex::cw<&apply1>, fp);
    CHECK(fpf(5) == 6);
    fp = add2;
    CHECK(fpf(5) == 7);

    stdex::function_ref<int(int) const noexcept> by_name(stdex::cw<&apply1>, add1);
    CHECK(by_name(5) == 6);

    stdex::function_ref<int() const noexcept> rv(stdex::cw<&Widget::get>, &wa);
    CHECK(rv() == 1);

    ConstProbe probe;
    stdex::function_ref<int()> cm(stdex::cw<&ConstProbe::mut>, probe);
    CHECK(cm() == 11);
    stdex::function_ref<int() const> cc(stdex::cw<&ConstProbe::c>, probe);
    CHECK(cc() == 12);

    VolWidget vw { 7 };
    stdex::function_ref<int()> vf(stdex::cw<&VolWidget::get>, vw);
    CHECK(vf() == 7);
    stdex::function_ref<int() noexcept> vcf(stdex::cw<&VolWidget::get_cv>, vw);
    CHECK(vcf() == 7);
  }

  SECTION("function_ref: constant_wrapper pointer constructor");
  {
    Widget w;
    stdex::function_ref<int(int) noexcept> f(stdex::cw<&Widget::add>, &w);
    CHECK(f(1) == 1);
    CHECK(f(2) == 3);

    Point p { 7 };
    stdex::function_ref<int &() noexcept> m(stdex::cw<&Point::x>, &p);
    CHECK(&m() == &p.x);
    m() = 9;
    CHECK(p.x == 9);

    stdex::function_ref<int(int) noexcept> fp(stdex::cw<&weighted_ptr>, &p);
    CHECK(fp(3) == 27);
  }

  SECTION("function_ref: CTAD");
  {
    Point p { 2 };
    auto obj = stdex::function_ref(stdex::cw<&Point::x>, p);
    static_assert(std::is_same_v<decltype(obj), stdex::function_ref<int &() noexcept>>);
    CHECK(&obj() == &p.x);

    auto ptr = stdex::function_ref(stdex::cw<&Point::x>, &p);
    static_assert(std::is_same_v<decltype(ptr), stdex::function_ref<int &() noexcept>>);
    CHECK(&ptr() == &p.x);

    Widget w;
    auto mf = stdex::function_ref(stdex::cw<&Widget::add>, w);
    static_assert(std::is_same_v<decltype(mf), stdex::function_ref<int(int) noexcept>>);
    CHECK(mf(1) == 1);

    auto fn = stdex::function_ref(stdex::cw<&weighted>, p);
    static_assert(std::is_same_v<decltype(fn), stdex::function_ref<int(int) noexcept>>);
    CHECK(fn(2) == 4);

    auto fnp = stdex::function_ref(stdex::cw<&weighted_ptr>, &p);
    static_assert(std::is_same_v<decltype(fnp), stdex::function_ref<int(int) noexcept>>);
    CHECK(fnp(2) == 4);

    Point p1 { 3 };
    Point p2 { 4 };
    Point *pp = &p1;
    auto lvptr = stdex::function_ref(stdex::cw<&weighted_ptr>, pp);
    static_assert(std::is_same_v<decltype(lvptr), stdex::function_ref<int(int) noexcept>>);
    CHECK(lvptr(2) == 6);
    pp = &p2;
    CHECK(lvptr(2) == 6);

    Lref lr;
    auto lref = stdex::function_ref(stdex::cw<&Lref::twice>, lr);
    static_assert(std::is_same_v<decltype(lref), stdex::function_ref<int(int) noexcept>>);
    CHECK(lref(4) == 8);

    auto lref2 = stdex::function_ref(stdex::cw<&Lref::plus1>, lr);
    static_assert(std::is_same_v<decltype(lref2), stdex::function_ref<int(int)>>);
    CHECK(lref2(4) == 5);

    auto plain = stdex::function_ref(add1);
    static_assert(std::is_same_v<decltype(plain), stdex::function_ref<int(int)>>);
    CHECK(plain(1) == 2);
  }

  SECTION("function_ref: assignment");
  {
    stdex::function_ref<int(int)> a(add1);
    stdex::function_ref<int(int)> b(add2);
    a = b;
    CHECK(a(1) == 3);

    a = &add3;
    CHECK(a(1) == 4);

    a = stdex::cw<&add1>;
    CHECK(a(1) == 2);

    stdex::function_ref<int(int)> s(add1);
    stdex::function_ref<int(int) const> t(add2);
    t = &add1;
    CHECK(t(1) == 2);

    stdex::function_ref<int(int)> p(add1);
    stdex::function_ref<int(int) const> q(add2);
    p = q; // non-const target from const source copies the thunk
    CHECK(p(1) == 3);
    q = &add3;
    CHECK(p(1) == 3);
  }

  SECTION("function_ref: P3961 const source to non-const target");
  {
    stdex::function_ref<int(int) const> src(add1);
    stdex::function_ref<int(int)> dst(src);
    CHECK(dst(1) == 2);
    src = &add2;
    CHECK(src(1) == 3);
    CHECK(dst(1) == 2); // copied before the reassignment
  }

  SECTION("function_ref: P3961 noexcept to potentially-throwing");
  {
    stdex::function_ref<int(int) noexcept> src(sub1);
    stdex::function_ref<int(int)> dst(src);
    CHECK(dst(10) == 9);
    src = &sub2;
    CHECK(src(10) == 8);
    CHECK(dst(10) == 9);
  }

  SECTION("function_ref: P3961 incompatible signature stores address of source");
  {
    stdex::function_ref<int(int)> src(add1);
    stdex::function_ref<int(int)> same(add2);

    stdex::function_ref<int(long)> wide(src); // different ArgTypes: must indirect
    CHECK(wide(10) == 11);
    src = same;
    CHECK(wide(10) == 12);

    stdex::function_ref<int()> nsrc(source_a);
    stdex::function_ref<int() const> wide_const(nsrc); // const target cannot skip: indirect
    CHECK(wide_const() == 1);
    nsrc = &source_b;
    CHECK(wide_const() == 2);

    stdex::function_ref<int() const> csrc(source_a);
    stdex::function_ref<int()> narrow(csrc); // non-const target from const source: thunk copy
    CHECK(narrow() == 1);
    csrc = &source_b;
    CHECK(narrow() == 1);
  }

  SECTION("function_ref: const/noexcept call correctness");
  {
    stdex::function_ref<int(int)> src(add1);
    stdex::function_ref<int(int) const> c(src);
    CHECK(c(5) == 6);

    stdex::function_ref<int(int)> nc(c);
    CHECK(nc(5) == 6);
  }
}

void test_layout_and_compile_time_surface()
{
  CHECK(sizeof(M0) == 4 * sizeof(void *));
  CHECK(sizeof(C0) == 4 * sizeof(void *));
  CHECK(sizeof(R0) == 2 * sizeof(void *));
  CHECK(std::is_nothrow_move_constructible_v<M0>);
  CHECK(std::is_nothrow_move_constructible_v<C0>);
  CHECK(std::is_trivially_copyable_v<R0>);
  CHECK(!std::is_default_constructible_v<R0>);

  SECTION("constant_wrapper surface");
  static_assert(stdex::cw<42>.value == 42);
  static_assert(std::is_same_v<stdex::constant_wrapper<42>::value_type, int>);
  CHECK(stdex::constant_wrapper<&free_add> {}.value == &free_add);
}
} // namespace

int main()
{
  std::printf("stdex::functional test suite\n");
  test_move_only_function();
  test_void_and_reference_arguments();
  test_copyable_function();
  test_function_ref();
  test_function_ref_runtime_surface();
  test_lwg_4255_and_black_box();
  test_layout_and_compile_time_surface();

  std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
