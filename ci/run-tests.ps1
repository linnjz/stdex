#Requires -Version 7.0
<#
.SYNOPSIS
  CI default entry point: build and run the complete test suite.

.DESCRIPTION
  Configures with BUILD_TESTING=ON, builds every target and runs all tests via
  ctest. This is the script the GitHub Actions test matrix calls. For a single
  test, a filter, or a build-only run, use run-step.ps1 instead.

  -Include/-Exclude narrow both the build and the ctest run; excluded tests are
  never compiled. The CI workflow uses this to leave out tests that are known
  not to compile strictly yet, instead of hard-coding them in the script.

.PARAMETER Compiler
  msvc or clang-cl on Windows, gcc or clang elsewhere.

.PARAMETER CxxStandard
  C++ standard passed as CMAKE_CXX_STANDARD (e.g. 20, 23, 26).

.PARAMETER Defines
  Preprocessor macros, ';' or ',' separated, e.g. "FOO=1;BAR".

.PARAMETER ExtraCxxFlags
  Raw extra compiler flags appended to CMAKE_CXX_FLAGS.

.PARAMETER Config
  Build type: Debug, Release, RelWithDebInfo, MinSizeRel.

.PARAMETER BuildDir
  Override the build directory (default out/ci/<compiler>-cxx<std>-<config>).
  A relative path is resolved against the repository root.

.PARAMETER Jobs
  Parallel build/test jobs.

.PARAMETER Include
  ctest -R regex selecting the tests to build and run. Empty means everything
  that -Exclude leaves in.

.PARAMETER Exclude
  ctest -E regex excluding tests from both the build and the run. A regex that
  matches nothing is an error.

.PARAMETER TestTimeout
  Per-test timeout in seconds (ctest --timeout). 0 disables it.

.PARAMETER WarningsAsErrors
  Also make MSVC-like compilers fail on warnings (/WX). GCC/Clang already use
  -Werror.

.PARAMETER Fresh
  Delete the build directory before configuring (restricted to <repo>/out).

.PARAMETER Relaxed
  Add -w (or /w) to suppress warnings and neutralise -Werror.

.EXAMPLE
  ./ci/run-tests.ps1 -Compiler msvc -CxxStandard 23

.EXAMPLE
  ./ci/run-tests.ps1 -Compiler clang -CxxStandard 26 -Defines "FOO=1;BAR"

.EXAMPLE
  ./ci/run-tests.ps1 -Compiler gcc -Exclude '^test_btree$'
#>
[CmdletBinding()]
param(
  [ValidateSet('msvc', 'clang-cl', 'clang', 'gcc')]
  [string]$Compiler = $(if ($IsWindows) { 'msvc' } else { 'gcc' }),
  [string]$CxxStandard = '23',
  [string]$Defines = '',
  [string]$ExtraCxxFlags = '',
  [ValidateSet('Debug', 'Release', 'RelWithDebInfo', 'MinSizeRel')]
  [string]$Config = 'Debug',
  [string]$BuildDir = '',
  [int]$Jobs = 8,
  [Alias('Filter')]
  [string]$Include = '',
  [string]$Exclude = '',
  [ValidateRange(0, 86400)]
  [int]$TestTimeout = 300,
  [switch]$WarningsAsErrors,
  [switch]$Fresh,
  [switch]$Relaxed
)

# Delegating keeps one implementation of configure/build/ctest. The parameters
# are forwarded only when the caller supplied them so run-step's defaults apply.
& (Join-Path $PSScriptRoot 'run-step.ps1') @PSBoundParameters
exit $LASTEXITCODE
