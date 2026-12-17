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

// test_runtime.hpp
//
// Suppress blocking interactive dialogs in the test process.
//
// CI and coding agents cannot click MessageBox dialogs: once a process blocks
// on one, the runner can only kill it after a timeout and loses the failure
// reason. Worse, "hung" and "failed" are indistinguishable from the exit code.
//
// Three dialog paths must be handled:
//   1. Unhandled SEH / loader failures -> WER "stopped working" dialog,
//      suppressed by SetErrorMode.
//   2. CRT assertions (_ASSERT, _STL_VERIFY, checked iterators) -> "Debug
//      Assertion Failed!" dialog, raised by _CrtDbgReport; SetErrorMode has no
//      effect on this path, so the report mode must be redirected.
//   3. Invalid CRT parameters -> UCRT default handler invokes Watson/fail-fast;
//      installing an aborting invalid-parameter handler keeps diagnostics on
//      stderr and the exit code deterministic.
//
// When a handled failure occurs, diagnostics go to stderr and the process
// terminates with abort's exit code (3 on MSVC).

#ifndef STDEX_TEST_RUNTIME_HPP
#define STDEX_TEST_RUNTIME_HPP

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <crtdbg.h>
#  include <cstdint>
#  include <cstdio>
#  include <cstdlib>
#  include <cwchar>
#  include <windows.h>
#endif

#if defined(_WIN32)
namespace stdex::test::detail
{
/// @brief Writes assertion text to stderr and stops the CRT's default handling.
///
/// Returning non-zero for `_CRT_ASSERT` reports the event as handled so no
/// default message box is shown. Other report types fall through to the CRT's
/// stderr redirect to avoid touching stdio on a corrupted heap.
inline int __cdecl crt_report_hook(int report_type, char *message, int *)
{
  if (report_type != _CRT_ASSERT) {
    return 0;
  }
  if (message != nullptr) {
    std::fputs(message, stderr);
    std::fflush(stderr);
  }
  return 1;
}

/// @brief Reports an invalid CRT parameter to stderr and terminates the process.
inline void __cdecl invalid_parameter_handler(wchar_t const *expr, wchar_t const *func, wchar_t const *file, unsigned line, std::uintptr_t)
{
  if (expr && func && file) {
    std::fwprintf(stderr, L"Invalid parameter in %ls (%ls:%u): %ls\n", func, file, line, expr);
  } else {
    std::fputs("Invalid parameter detected\n", stderr);
  }
  std::fflush(stderr);
  std::abort();
}
} // namespace stdex::test::detail
#endif

namespace stdex::test
{
/// @brief Disables interactive Windows error, CRT assertion, and invalid-parameter dialogs.
///
/// Idempotent: repeated calls install the handlers once. On non-Windows builds
/// this function does nothing.
inline void disable_interactive_dialogs() noexcept
{
#if defined(_WIN32)
  static bool const once = []() noexcept {
    // Path 1: SEH / WER. SEM_NOGPFAULTERRORBOX covers only this path.
    ::SetErrorMode(::GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);

    // Path 2: route assertion, error, and warning reports to stderr so none of
    // them raises a dialog (heap corruption reports arrive as _CRT_ERROR).
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_ERROR, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ERROR, _CRTDBG_FILE_STDERR);
    _CrtSetReportMode(_CRT_WARN, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_WARN, _CRTDBG_FILE_STDERR);

    // Clear the abort/retry/ignore dialog flags and WER fault reporting.
    ::_set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);

    // Path 3: invalid CRT parameters. Abort through the normal path rather than
    // letting the UCRT default handler fail fast.
    ::_set_invalid_parameter_handler(&detail::invalid_parameter_handler);

    // A report hook writes assertion text explicitly and marks the report as
    // handled, suppressing any default CRT handling for _CRT_ASSERT.
    _CrtSetReportHook2(_CRT_RPTHOOK_INSTALL, &detail::crt_report_hook);
    return true;
  }();
  (void) once;
#endif
}
} // namespace stdex::test

#endif // STDEX_TEST_RUNTIME_HPP
