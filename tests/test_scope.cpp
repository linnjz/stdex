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

// test_scope.cpp
//
// Acceptance for stdex::scope (P0052R10, Library Fundamentals TS v3):
// scope_exit / scope_fail / scope_success, unique_resource and
// make_unique_resource_checked.
//
// The file is split into:
//   * unit tests      - one component at a time, public behaviour only;
//   * black-box tests - realistic RAII / transaction scenarios using only the
//                       documented interface;
//   * white-box tests - layout, type-trait surface, detail helpers and internal
//                       invariants that the specification pins down.

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "scope.hpp"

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

// -------------------------------------------------------------------------
// Test doubles
// -------------------------------------------------------------------------

struct counting_fn
{
  int *calls = nullptr;

  void operator()() const noexcept { ++*calls; }
};

struct noexcept_fn
{
  void operator()() const noexcept { }
};

struct throwing_exit_fn
{
  int *calls = nullptr;

  void operator()() const
  {
    ++*calls;
    throw 7;
  }
};

// Copy construction throws: used to check the "call f() when storing the exit
// function throws" rule.
struct throwing_copy_fn
{
  int *calls = nullptr;

  explicit throwing_copy_fn(int *c) noexcept
      : calls(c)
  {
  }

  throwing_copy_fn(throwing_copy_fn const &) { throw 1; }
  throwing_copy_fn(throwing_copy_fn &&)            = delete;
  throwing_copy_fn &operator=(throwing_copy_fn const &) = delete;
  throwing_copy_fn &operator=(throwing_copy_fn &&)      = delete;

  void operator()() const noexcept { ++*calls; }
};

// Copy-only callable: its move constructor is deleted, so moving the guard must
// copy the callable instead.
struct copy_only_fn
{
  int *calls = nullptr;

  explicit copy_only_fn(int *c) noexcept
      : calls(c)
  {
  }

  copy_only_fn(copy_only_fn const &other) noexcept
      : calls(other.calls)
  {
  }

  copy_only_fn(copy_only_fn &&)            = delete;
  copy_only_fn &operator=(copy_only_fn const &) = delete;
  copy_only_fn &operator=(copy_only_fn &&)      = delete;

  void operator()() const noexcept { ++*calls; }
};

// Move-only callable with a noexcept move constructor.
struct move_only_fn
{
  int *calls = nullptr;

  explicit move_only_fn(int *c) noexcept
      : calls(c)
  {
  }

  move_only_fn(move_only_fn const &) = delete;
  move_only_fn(move_only_fn &&other) noexcept
      : calls(other.calls)
  {
    other.calls = nullptr;
  }
  move_only_fn &operator=(move_only_fn const &) = delete;
  move_only_fn &operator=(move_only_fn &&)      = delete;

  void operator()() const noexcept
  {
    if (calls != nullptr) {
      ++*calls;
    }
  }
};

struct delete_int
{
  int *deleted = nullptr;

  void operator()(int *p) const noexcept
  {
    ++*deleted;
    delete p;
  }
};

// Copy-only deleter: moving a unique_resource must copy it, not move it.
struct copy_only_delete_int
{
  int *deleted = nullptr;

  copy_only_delete_int() = default;

  explicit copy_only_delete_int(int *d) noexcept
      : deleted(d)
  {
  }

  copy_only_delete_int(copy_only_delete_int const &) noexcept = default;
  copy_only_delete_int(copy_only_delete_int &&)               = delete;
  copy_only_delete_int &operator=(copy_only_delete_int const &) = delete;
  copy_only_delete_int &operator=(copy_only_delete_int &&)      = delete;

  void operator()(int *p) const noexcept
  {
    ++*deleted;
    delete p;
  }
};

struct ref_deleter
{
  int *calls = nullptr;

  void operator()(int &value) const noexcept
  {
    ++*calls;
    ++value;
  }
};

struct throwing_deleter
{
  int *calls = nullptr;

  explicit throwing_deleter(int *c) noexcept
      : calls(c)
  {
  }

  throwing_deleter(throwing_deleter const &) { throw 1; }
  throwing_deleter(throwing_deleter &&)            = delete;
  throwing_deleter &operator=(throwing_deleter const &) = delete;
  throwing_deleter &operator=(throwing_deleter &&)      = delete;

  void operator()(int *p) const noexcept
  {
    ++*calls;
    delete p;
  }
};

struct handle_arg
{
  int value = 0;
};

// Resource whose construction from handle_arg always throws.
struct throwing_resource
{
  explicit throwing_resource(handle_arg const &) { throw 1; }
};

struct handle_deleter
{
  int *calls = nullptr;

  template <class T>
  void operator()(T const &) const noexcept
  {
    ++*calls;
  }
};

// Resource with a throwing copy constructor, used for the factory's
// "invalid handle must not reach the deleter" contract.
struct throwing_handle
{
  int value = 0;

  explicit throwing_handle(int v) noexcept
      : value(v)
  {
  }

  throwing_handle(throwing_handle const &) { throw 1; }
  throwing_handle &operator=(throwing_handle const &) = delete;

  bool operator==(throwing_handle const &other) const noexcept { return value == other.value; }
};

struct throwing_handle_deleter
{
  int *calls = nullptr;

  void operator()(throwing_handle const &) const noexcept { ++*calls; }
};

struct move_only_handle
{
  int *value = nullptr;

  explicit move_only_handle(int *v) noexcept
      : value(v)
  {
  }

  move_only_handle(move_only_handle const &)            = delete;
  move_only_handle &operator=(move_only_handle const &) = delete;

  move_only_handle(move_only_handle &&other) noexcept
      : value(other.value)
  {
    other.value = nullptr;
  }

  ~move_only_handle() = default;
};

struct move_only_handle_deleter
{
  int *calls = nullptr;

  void operator()(move_only_handle &handle) const noexcept
  {
    ++*calls;
    delete handle.value;
    handle.value = nullptr;
  }
};

struct deleter_args
{
  int *calls = nullptr;

  void operator()(int *p) const noexcept
  {
    ++*calls;
    delete p;
  }
};

// Movable construction throws: moving the unique_resource must dispose of the
// resource that was already moved out of the source.
struct throwing_move_deleter
{
  int *calls = nullptr;

  explicit throwing_move_deleter(deleter_args args) noexcept
      : calls(args.calls)
  {
  }

  throwing_move_deleter(throwing_move_deleter const &) { throw 1; }
  throwing_move_deleter(throwing_move_deleter &&) { throw 1; }
  throwing_move_deleter &operator=(throwing_move_deleter const &) = delete;
  throwing_move_deleter &operator=(throwing_move_deleter &&)      = delete;

  void operator()(int *p) const noexcept
  {
    ++*calls;
    delete p;
  }
};

// Copy-only resource: unique_resource's move constructor must copy it.
struct copy_only_resource
{
  int *value = nullptr;

  explicit copy_only_resource(int *v) noexcept
      : value(v)
  {
  }

  copy_only_resource(copy_only_resource const &other) noexcept
      : value(other.value)
  {
  }

  copy_only_resource(copy_only_resource &&)            = delete;
  copy_only_resource &operator=(copy_only_resource const &) = delete;
  copy_only_resource &operator=(copy_only_resource &&)      = delete;
};

struct copy_only_resource_deleter
{
  int *calls = nullptr;

  void operator()(copy_only_resource &resource) const noexcept
  {
    ++*calls;
    delete resource.value;
    resource.value = nullptr;
  }
};

// Assignment always throws, to exercise reset(RR&&)'s cleanup path.
struct throwing_assign_resource
{
  int value = 0;

  explicit throwing_assign_resource(int v) noexcept
      : value(v)
  {
  }

  throwing_assign_resource(throwing_assign_resource const &) noexcept = default;
  throwing_assign_resource(throwing_assign_resource &&) noexcept      = default;

  throwing_assign_resource &operator=(throwing_assign_resource const &) { throw 1; }
  throwing_assign_resource &operator=(throwing_assign_resource &&) { throw 1; }
};

struct throwing_assign_deleter
{
  int *calls = nullptr;

  void operator()(throwing_assign_resource const &) const noexcept { ++*calls; }
};

int g_free_calls = 0;

void free_action() noexcept { ++g_free_calls; }

// -------------------------------------------------------------------------
// Unit tests
// -------------------------------------------------------------------------

void test_scope_exit_unit()
{
  SECTION("unit: scope_exit");

  {
    int calls = 0;
    {
      stdex::scope_exit guard(counting_fn {&calls});
    }
    CHECK(calls == 1);
  }

  {
    int calls = 0;
    try {
      stdex::scope_exit guard(counting_fn {&calls});
      throw std::runtime_error("unwind");
    } catch (std::runtime_error const &) {
    }
    CHECK(calls == 1);
  }

  {
    int calls = 0;
    {
      stdex::scope_exit guard(counting_fn {&calls});
      guard.release();
      guard.release(); // idempotent
    }
    CHECK(calls == 0);
  }

  // active()/set_active() extensions.
  {
    int calls = 0;
    {
      stdex::scope_exit guard(counting_fn {&calls});
      CHECK(guard.active());
      guard.set_active(false);
      CHECK(!guard.active());
    }
    CHECK(calls == 0);

    {
      stdex::scope_exit guard(counting_fn {&calls});
      guard.release();
      CHECK(!guard.active());
      guard.set_active(true);
      CHECK(guard.active());
    }
    CHECK(calls == 1);
  }

  {
    int calls = 0;
    {
      stdex::scope_exit first(counting_fn {&calls});
      stdex::scope_exit second(std::move(first));
    }
    CHECK(calls == 1);
  }

  {
    int calls = 0;
    {
      stdex::scope_exit<move_only_fn> first(move_only_fn {&calls});
      stdex::scope_exit<move_only_fn> second(std::move(first));
    }
    CHECK(calls == 1);
  }

  {
    int calls = 0;
    copy_only_fn source {&calls};
    {
      stdex::scope_exit<copy_only_fn> first(source);
      stdex::scope_exit<copy_only_fn> second(std::move(first));
    }
    CHECK(calls == 1);
  }

  // Storing the exit function throws -> f() must still be called.
  {
    int calls = 0;
    bool caught = false;
    throwing_copy_fn source {&calls};
    try {
      stdex::scope_exit<throwing_copy_fn> guard(source);
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 1);
  }

  // A moved-from guard is inactive even if its callable is still alive.
  {
    int calls = 0;
    {
      stdex::scope_exit guard(counting_fn {&calls});
      stdex::scope_exit other(std::move(guard));
      guard.release(); // safe on inactive guard
    }
    CHECK(calls == 1);
  }

  // Function pointer callable and argument deduction from a function name.
  {
    g_free_calls = 0;
    {
      stdex::scope_exit guard(&free_action);
    }
    CHECK(g_free_calls == 1);
  }
}

void test_scope_fail_unit()
{
  SECTION("unit: scope_fail");

  {
    int calls = 0;
    {
      stdex::scope_fail guard(counting_fn {&calls});
    }
    CHECK(calls == 0);
  }

  // active()/set_active() extensions.
  {
    int calls = 0;
    try {
      stdex::scope_fail guard(counting_fn {&calls});
      CHECK(guard.active());
      guard.set_active(false);
      throw 1;
    } catch (int) {
    }
    CHECK(calls == 0);
  }

  {
    int calls = 0;
    try {
      stdex::scope_fail guard(counting_fn {&calls});
      throw std::runtime_error("unwind");
    } catch (std::runtime_error const &) {
    }
    CHECK(calls == 1);
  }

  {
    int calls = 0;
    try {
      stdex::scope_fail guard(counting_fn {&calls});
      guard.release();
      throw 3;
    } catch (int) {
    }
    CHECK(calls == 0);
  }

  {
    int calls = 0;
    {
      stdex::scope_fail first(counting_fn {&calls});
      stdex::scope_fail second(std::move(first));
    }
    CHECK(calls == 0);

    calls = 0;
    try {
      stdex::scope_fail first(counting_fn {&calls});
      stdex::scope_fail second(std::move(first));
      throw 4;
    } catch (int) {
    }
    CHECK(calls == 1);
  }

  // Storing the exit function throws -> f() must still be called.
  {
    int calls = 0;
    bool caught = false;
    throwing_copy_fn source {&calls};
    try {
      stdex::scope_fail<throwing_copy_fn> guard(source);
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 1);
  }
}

void test_scope_success_unit()
{
  SECTION("unit: scope_success");

  {
    int calls = 0;
    {
      stdex::scope_success guard(counting_fn {&calls});
    }
    CHECK(calls == 1);
  }

  // active()/set_active() extensions.
  {
    int calls = 0;
    {
      stdex::scope_success guard(counting_fn {&calls});
      CHECK(guard.active());
      guard.set_active(false);
      CHECK(!guard.active());
    }
    CHECK(calls == 0);
  }

  {
    int calls = 0;
    try {
      stdex::scope_success guard(counting_fn {&calls});
      throw std::runtime_error("unwind");
    } catch (std::runtime_error const &) {
    }
    CHECK(calls == 0);
  }

  {
    int calls = 0;
    {
      stdex::scope_success guard(counting_fn {&calls});
      guard.release();
    }
    CHECK(calls == 0);
  }

  // scope_success is the only guard whose destructor may throw.
  {
    int calls = 0;
    int caught = 0;
    try {
      stdex::scope_success guard(throwing_exit_fn {&calls});
    } catch (int value) {
      caught = value;
    }
    CHECK(caught == 7);
    CHECK(calls == 1);
  }

  // Storing the exit function throws -> f() must NOT be called.
  {
    int calls = 0;
    bool caught = false;
    throwing_copy_fn source {&calls};
    try {
      stdex::scope_success<throwing_copy_fn> guard(source);
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 0);
  }

  // A guard constructed while an exception is already in flight still compares
  // against its own snapshot.
  {
    int calls = 0;
    try {
      throw 1;
    } catch (int) {
      stdex::scope_success guard(counting_fn {&calls});
      // No new exception: destructor runs while the catch handler is active.
    }
    CHECK(calls == 1);
  }
}

void test_unique_resource_unit()
{
  SECTION("unit: unique_resource");

  // Basic ownership.
  {
    int deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> resource(new int(5), delete_int {&deleted});
      CHECK(resource.get() != nullptr);
      CHECK(*resource == 5);
      CHECK(*resource.operator->() == 5);
      CHECK(resource.get_deleter().deleted == &deleted);
      CHECK(resource.owns());
      CHECK(static_cast<bool>(resource));
    }
    CHECK(deleted == 1);
  }

  // Default construction is disarmed.
  {
    int deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> resource;
      CHECK(resource.get() == nullptr);
    }
    CHECK(deleted == 0);
  }

  // release() keeps the handle value but relinquishes ownership.
  {
    int deleted = 0;
    int *raw = nullptr;
    {
      stdex::unique_resource<int *, delete_int> resource(new int(6), delete_int {&deleted});
      raw = resource.get();
      resource.release();
      CHECK(resource.get() == raw);
      CHECK(!resource.owns());
      CHECK(!static_cast<bool>(resource));
    }
    CHECK(deleted == 0);
    delete raw;
  }

  // reset() disposes the current resource exactly once.
  {
    int deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> resource(new int(7), delete_int {&deleted});
      resource.reset();
      CHECK(deleted == 1);
      resource.reset(); // already disarmed, no second call
    }
    CHECK(deleted == 1);
  }

  // reset(RR&&) adopts a new resource.
  {
    int deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> resource(new int(8), delete_int {&deleted});
      resource.reset(new int(9));
      CHECK(deleted == 1);
      CHECK(*resource == 9);
    }
    CHECK(deleted == 2);
  }

  // Move construction transfers ownership.
  {
    int deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> source(new int(10), delete_int {&deleted});
      stdex::unique_resource<int *, delete_int> target(std::move(source));
      CHECK(target.get() != nullptr);
    }
    CHECK(deleted == 1);
  }

  // Move construction copies a deleter that is only copy constructible.
  {
    int deleted = 0;
    copy_only_delete_int deleter {&deleted};
    {
      stdex::unique_resource<int *, copy_only_delete_int> source(new int(20), deleter);
      stdex::unique_resource<int *, copy_only_delete_int> target(std::move(source));
      CHECK(target.get() != nullptr);
    }
    CHECK(deleted == 1);
  }

  // Move construction copies a resource that is only copy constructible.
  {
    int deleted = 0;
    {
      copy_only_resource source_handle(new int(21));
      stdex::unique_resource<copy_only_resource, copy_only_resource_deleter> source(
          source_handle, copy_only_resource_deleter {&deleted});
      stdex::unique_resource<copy_only_resource, copy_only_resource_deleter> target(std::move(source));
      CHECK(target.get().value != nullptr);
    }
    CHECK(deleted == 1);
  }

  // If moving the deleter throws, the already-moved resource is disposed of.
  {
    int deleted = 0;
    bool caught = false;
    stdex::unique_resource<int *, throwing_move_deleter> source(new int(22), deleter_args {&deleted});
    try {
      stdex::unique_resource<int *, throwing_move_deleter> target(std::move(source));
      (void)target;
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(deleted == 1);
  }

  // If assigning a new resource throws, deleter(r) disposes of the argument.
  {
    int calls = 0;
    {
      stdex::unique_resource<throwing_assign_resource, throwing_assign_deleter> resource(
          throwing_assign_resource {1}, throwing_assign_deleter {&calls});
      bool caught = false;
      try {
        resource.reset(throwing_assign_resource {2});
      } catch (int) {
        caught = true;
      }
      CHECK(caught);
      CHECK(calls == 2); // old resource on reset(), rejected argument in the catch
    }
    CHECK(calls == 2);
  }

  // Move assignment releases the target's old resource and takes over.
  {
    int first_deleted = 0;
    int second_deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> first(new int(11), delete_int {&first_deleted});
      stdex::unique_resource<int *, delete_int> second(new int(12), delete_int {&second_deleted});
      first = std::move(second);
      CHECK(first_deleted == 1);
      CHECK(*first == 12);
    }
    CHECK(first_deleted == 1);
    CHECK(second_deleted == 1);
  }

  // swap() extension.
  {
    int first_deleted = 0;
    int second_deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> first(new int(23), delete_int {&first_deleted});
      stdex::unique_resource<int *, delete_int> second(new int(24), delete_int {&second_deleted});
      first.swap(second);
      CHECK(*first == 24);
      CHECK(*second == 23);
    }
    CHECK(first_deleted == 1);
    CHECK(second_deleted == 1);
  }

  // Self-move-assignment must leave the object usable.
  {
    int deleted = 0;
    {
      stdex::unique_resource<int *, delete_int> resource(new int(13), delete_int {&deleted});
      stdex::unique_resource<int *, delete_int> &alias = resource;
      resource                                          = std::move(alias);
      CHECK(resource.get() != nullptr);
      CHECK(*resource == 13);
    }
    CHECK(deleted == 1);
  }

  // Reference resource: stored as reference_wrapper, deleter sees T&.
  {
    int value = 0;
    int calls = 0;
    {
      stdex::unique_resource<int &, ref_deleter> resource(value, ref_deleter {&calls});
      CHECK(&resource.get() == &value);
      resource.get() = 21;
    }
    CHECK(calls == 1);
    CHECK(value == 22);
  }

  // Reference resource: reset(RR&&) rebinds the wrapper.
  {
    int first = 0;
    int second = 0;
    int calls = 0;
    {
      stdex::unique_resource<int &, ref_deleter> resource(first, ref_deleter {&calls});
      resource.reset(second);
      CHECK(&resource.get() == &second);
      CHECK(calls == 1);
    }
    CHECK(calls == 2);
  }

  // Move-only resource handle.
  {
    int calls = 0;
    {
      stdex::unique_resource<move_only_handle, move_only_handle_deleter> resource(
          move_only_handle {new int(14)}, move_only_handle_deleter {&calls});
      stdex::unique_resource<move_only_handle, move_only_handle_deleter> target(std::move(resource));
      CHECK(target.get().value != nullptr);
    }
    CHECK(calls == 1);
  }

  // Resource construction throws -> d(r) disposes the argument.
  {
    int calls = 0;
    bool caught = false;
    try {
      stdex::unique_resource<throwing_resource, handle_deleter> resource(handle_arg {1},
                                                                        handle_deleter {&calls});
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 1);
  }

  // Deleter construction throws -> d(RESOURCE) disposes the constructed resource.
  {
    int calls = 0;
    bool caught = false;
    throwing_deleter deleter {&calls};
    try {
      stdex::unique_resource<int *, throwing_deleter> resource(new int(15), deleter);
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 1);
  }
}

void test_make_unique_resource_checked_unit()
{
  SECTION("unit: make_unique_resource_checked");

  {
    int deleted = 0;
    {
      auto resource = stdex::make_unique_resource_checked(new int(16), nullptr, delete_int {&deleted});
      CHECK(resource.get() != nullptr);
      CHECK(*resource == 16);
    }
    CHECK(deleted == 1);
  }

  {
    int deleted = 0;
    {
      auto resource = stdex::make_unique_resource_checked(static_cast<int *>(nullptr), nullptr,
                                                          delete_int {&deleted});
      CHECK(resource.get() == nullptr);
    }
    CHECK(deleted == 0);
  }

  // Invalid handle + throwing resource copy -> the deleter must not be called.
  {
    int calls = 0;
    bool caught = false;
    try {
      auto resource = stdex::make_unique_resource_checked(throwing_handle {0}, throwing_handle {0},
                                                          throwing_handle_deleter {&calls});
      (void)resource;
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 0);
  }

  // Valid handle + throwing resource copy -> the deleter is called.
  {
    int calls = 0;
    bool caught = false;
    try {
      auto resource = stdex::make_unique_resource_checked(throwing_handle {1}, throwing_handle {0},
                                                          throwing_handle_deleter {&calls});
      (void)resource;
    } catch (int) {
      caught = true;
    }
    CHECK(caught);
    CHECK(calls == 1);
  }
}

// -------------------------------------------------------------------------
// Black-box tests: use only the published interface to model real scenarios.
// -------------------------------------------------------------------------

void test_black_box()
{
  SECTION("black-box: transaction commit / rollback");

  int committed = 0;
  int rolled_back = 0;

  auto attempt = [&](bool succeed) {
    stdex::scope_success on_success([&] { ++committed; });
    stdex::scope_fail on_failure([&] { ++rolled_back; });
    if (!succeed) {
      throw std::runtime_error("transaction failed");
    }
  };

  attempt(true);

  bool caught = false;
  try {
    attempt(false);
  } catch (std::runtime_error const &) {
    caught = true;
  }

  CHECK(caught);
  CHECK(committed == 1);
  CHECK(rolled_back == 1);

  SECTION("black-box: cleanup order is reverse construction order");

  int order[3] = {0, 0, 0};
  int next = 0;
  {
    stdex::scope_exit first([&] { order[next++] = 1; });
    stdex::scope_exit second([&] { order[next++] = 2; });
    stdex::scope_exit third([&] { order[next++] = 3; });
  }
  CHECK(next == 3);
  CHECK(order[0] == 3);
  CHECK(order[1] == 2);
  CHECK(order[2] == 1);

  SECTION("black-box: guarded raw handle");

  int closed = 0;
  {
    int *handle = new int(17);
    stdex::unique_resource<int *, delete_int> guard(handle, delete_int {&closed});

    int *observed = guard.get();
    CHECK(observed == handle);
    CHECK(*guard == 17);
  }
  CHECK(closed == 1);

  SECTION("black-box: conditional ownership via invalid sentinel");

  int deleted = 0;
  auto open = [&](bool valid) {
    return stdex::make_unique_resource_checked(valid ? new int(18) : nullptr, nullptr,
                                               delete_int {&deleted});
  };

  {
    auto resource = open(true);
    CHECK(resource.get() != nullptr);
  }
  CHECK(deleted == 1);

  {
    auto resource = open(false);
    CHECK(resource.get() == nullptr);
  }
  CHECK(deleted == 1);

  SECTION("black-box: guard object returned from a factory");

  int calls = 0;
  {
    auto guard = [](int *count) {
      return stdex::scope_exit<counting_fn>(counting_fn {count});
    }(&calls);
    (void)guard;
  }
  CHECK(calls == 1);
}

// -------------------------------------------------------------------------
// White-box tests: layout, type-trait surface and detail-level invariants.
// -------------------------------------------------------------------------

void test_white_box()
{
  SECTION("white-box: compile-time surface");

  using exit_fn_guard  = stdex::scope_exit<void (*)()>;
  using fail_fn_guard  = stdex::scope_fail<void (*)()>;
  using success_fn_guard = stdex::scope_success<noexcept_fn>;

  static_assert(!std::is_copy_constructible_v<exit_fn_guard>);
  static_assert(!std::is_copy_assignable_v<exit_fn_guard>);
  static_assert(!std::is_move_assignable_v<exit_fn_guard>);
  static_assert(std::is_nothrow_move_constructible_v<exit_fn_guard>);
  static_assert(std::is_nothrow_move_constructible_v<stdex::scope_exit<copy_only_fn>>);
  static_assert(std::is_nothrow_destructible_v<exit_fn_guard>);
  static_assert(std::is_nothrow_destructible_v<fail_fn_guard>);
  static_assert(std::is_nothrow_destructible_v<success_fn_guard>);
  static_assert(std::is_nothrow_destructible_v<stdex::scope_exit<throwing_exit_fn>>);
  static_assert(std::is_nothrow_destructible_v<stdex::scope_fail<throwing_exit_fn>>);
  static_assert(!std::is_nothrow_destructible_v<stdex::scope_success<throwing_exit_fn>>);
  static_assert(!std::is_default_constructible_v<exit_fn_guard>);

  using int_resource = stdex::unique_resource<int *, delete_int>;
  static_assert(std::is_same_v<int_resource::resource_type, int *>);
  static_assert(std::is_same_v<int_resource::deleter_type, delete_int>);
  static_assert(std::is_default_constructible_v<int_resource>);
  static_assert(!std::is_copy_constructible_v<int_resource>);
  static_assert(!std::is_copy_assignable_v<int_resource>);
  static_assert(std::is_move_constructible_v<int_resource>);
  static_assert(std::is_move_assignable_v<int_resource>);
  static_assert(std::is_same_v<decltype(std::declval<int_resource &>().operator->()), int *>);
  static_assert(std::is_same_v<decltype(*std::declval<int_resource &>()), int &>);
  static_assert(std::is_same_v<decltype(std::declval<int_resource const &>().get()), int *const &>);
  static_assert(std::is_same_v<decltype(std::declval<int_resource const &>().get_deleter()),
                               delete_int const &>);
  static_assert(!std::is_default_constructible_v<stdex::unique_resource<int &, ref_deleter>>);

  // Detail trait: rvalue when the construction is noexcept, lvalue otherwise.
  static_assert(std::is_same_v<stdex::scope_detail::move_or_copy_construct_t<int, int>, int &&>);
  static_assert(
      std::is_same_v<stdex::scope_detail::move_or_copy_construct_t<copy_only_fn, copy_only_fn>,
                     copy_only_fn &>);

  SECTION("white-box: object layout");

  // A function pointer plus the active flag.
  CHECK(sizeof(exit_fn_guard) == 2 * sizeof(void *));
  // Empty callable and no bookkeeping beyond the flag.
  CHECK(sizeof(stdex::scope_exit<noexcept_fn>) <= 2);

  SECTION("white-box: invariants after release / reset");

  {
    int deleted = 0;
    stdex::unique_resource<int *, delete_int> resource(new int(19), delete_int {&deleted});
    int *raw = resource.get();

    resource.release();
    CHECK(resource.get() == raw); // release() must not clear the handle
    resource.release();
    CHECK(resource.get() == raw);

    resource.reset(); // disarmed: no deleter call
    CHECK(deleted == 0);

    delete raw;
  }
}

} // namespace

int main()
{
  std::printf("stdex::scope test suite\n");

  test_scope_exit_unit();
  test_scope_fail_unit();
  test_scope_success_unit();
  test_unique_resource_unit();
  test_make_unique_resource_checked_unit();
  test_black_box();
  test_white_box();

  std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
