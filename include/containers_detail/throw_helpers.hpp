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

#include <cstdlib>   // std::abort
#include <stdexcept> // std::bad_alloc, std::invalid_argument, std::length_error,
                     // std::logic_error, std::out_of_range, std::overflow_error,
                     // std::runtime_error
#include <utility>   // std::forward

namespace stdex::containers_detail
{
/**
 * @brief Throws `Exception` built from @p args, or aborts when exceptions are off.
 *
 * @details
 * Every container check in this library funnels its failure through here, so
 * the exceptions-off policy exists once instead of in each header. Keeping the
 * policy in one place is what makes the otherwise throw-only paths (`at()`,
 * capacity overflows) compile under `-fno-exceptions`; a header that throws
 * directly bypasses the `#if` and breaks that build mode.
 *
 * @tparam Exception Exception type to construct.
 * @tparam Args      Constructor argument types.
 * @param args       Arguments forwarded to `Exception`'s constructor.
 */
template <class Exception, class... Args>
[[noreturn]] inline void throw_exception(Args &&...args)
{
#if defined(__cpp_exceptions) || defined(__EXCEPTIONS) || defined(_CPPUNWIND)
  throw Exception(std::forward<Args>(args)...);
#else
  ((void) args, ...);
  std::abort();
#endif
}

[[noreturn]] inline void throw_out_of_range(char const *what)
{
  throw_exception<std::out_of_range>(what);
}

[[noreturn]] inline void throw_index_out_of_range(char const *what = "index out of range")
{
  throw_out_of_range(what);
}

[[noreturn]] inline void throw_key_not_found(char const *what = "key not found")
{
  throw_out_of_range(what);
}

[[noreturn]] inline void throw_length_error(char const *what)
{
  throw_exception<std::length_error>(what);
}

[[noreturn]] inline void throw_logic_error(char const *what)
{
  throw_exception<std::logic_error>(what);
}

[[noreturn]] inline void throw_bad_alloc()
{
  throw_exception<std::bad_alloc>();
}

[[noreturn]] inline void throw_invalid_argument(char const *what)
{
  throw_exception<std::invalid_argument>(what);
}

[[noreturn]] inline void throw_overflow_error(char const *what)
{
  throw_exception<std::overflow_error>(what);
}

[[noreturn]] inline void throw_runtime_error(char const *what)
{
  throw_exception<std::runtime_error>(what);
}
} // namespace stdex::containers_detail
