#Requires -Version 7.0
<#
.SYNOPSIS
  One atomic build-and-test step for a single compiler.

.DESCRIPTION
  Configures with BUILD_TESTING=ON, builds (all targets, the selected tests or
  one -Target) and runs ctest. Use this for a single test target, a single
  compiler check, or as the building block behind run-tests.ps1. It does not
  run benchmarks.

  The full suite belongs in run-tests.ps1; benchmark compile/link verification
  belongs in run-bench.ps1.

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
  A relative path is resolved against the repository root, not the caller's
  working directory.

.PARAMETER Jobs
  Parallel build/test jobs.

.PARAMETER Target
  Build only this CMake target. When -Include is omitted, ctest is narrowed to
  the test whose name equals the target (the scaffold names tests after their
  target).

.PARAMETER Include
  ctest -R regex used to select tests (alias: -Filter). Only the matching test
  targets are built, so a filtered run never compiles the rest of the suite.
  A regex that matches nothing is an error.

.PARAMETER Exclude
  ctest -E regex used to exclude tests (e.g. '^test_btree$'). Excluded tests
  are not built either. A regex that matches nothing is an error, so a typo
  cannot silently turn into "run everything".

.PARAMETER TestTimeout
  Per-test timeout in seconds (ctest --timeout). 0 disables it.

.PARAMETER WarningsAsErrors
  Treat compiler warnings as errors. GCC/Clang already compile with -Werror;
  for MSVC-like compilers this appends /WX after the scaffold's /WX-.

.PARAMETER Fresh
  Delete the build directory before configuring. Refuses to delete anything
  outside <repo>/out.

.PARAMETER TestOnly
  Skip configure and build and run ctest against an existing build tree.

.PARAMETER SkipRun
  Build but do not run ctest.

.PARAMETER ConfigureOnly
  Stop after CMake configure.

.PARAMETER Relaxed
  Add -w (or /w) to suppress warnings and neutralise -Werror.

.EXAMPLE
  ./ci/run-step.ps1 -Compiler msvc -Target test_btree

.EXAMPLE
  ./ci/run-step.ps1 -Compiler msvc -Exclude '^test_btree$'

.EXAMPLE
  ./ci/run-step.ps1 -Compiler clang -CxxStandard 23 -Include "inplace|bitset"

.EXAMPLE
  ./ci/run-step.ps1 -Compiler gcc -CxxStandard 23 -SkipRun

.EXAMPLE
  ./ci/run-step.ps1 -Compiler gcc -TestOnly -Exclude '^test_btree$'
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
  [string]$Target = '',
  [Alias('Filter')]
  [string]$Include = '',
  [string]$Exclude = '',
  [ValidateRange(0, 86400)]
  [int]$TestTimeout = 300,
  [switch]$WarningsAsErrors,
  [switch]$Fresh,
  [switch]$TestOnly,
  [switch]$SkipRun,
  [switch]$ConfigureOnly,
  [switch]$Relaxed
)

. (Join-Path $PSScriptRoot 'ci-common.ps1')

if ($Fresh -and $TestOnly) { throw "-Fresh and -TestOnly are mutually exclusive." }
if ($TestOnly -and $SkipRun) { throw "-TestOnly and -SkipRun leave nothing to do." }
if ($ConfigureOnly -and $TestOnly) { throw "-ConfigureOnly and -TestOnly are mutually exclusive." }
if ($Relaxed -and $WarningsAsErrors) { throw "-Relaxed and -WarningsAsErrors are contradictory." }

$repo = Get-CiRepoRoot
$BuildDir = Resolve-CiBuildDir -Repo $repo -Kind tests -Compiler $Compiler `
  -CxxStandard $CxxStandard -Config $Config -BuildDir $BuildDir

if ($Fresh) {
  Reset-CiBuildDir -Repo $repo -BuildDir $BuildDir
}

if (-not $TestOnly) {
  Invoke-CiConfigure -Repo $repo -BuildDir $BuildDir -Compiler $Compiler `
    -CxxStandard $CxxStandard -Config $Config -Defines $Defines `
    -ExtraCxxFlags $ExtraCxxFlags -BuildTesting $true -Relaxed:$Relaxed `
    -WarningsAsErrors:$WarningsAsErrors

  if ($ConfigureOnly) {
    Write-Host "configure-only requested; done." -ForegroundColor Yellow
    exit 0
  }
}

if ($Target -and -not $SkipRun -and $Exclude -and $Target -cmatch $Exclude) {
  throw "-Target '$Target' is excluded by -Exclude '$Exclude'."
}

# Test names are needed to validate filters and to map a selection onto build
# targets. A build-only run without filters does not need to touch ctest.
$wantsTests = (-not $SkipRun) -or $Include -or $Exclude
$selection = $null
if ($wantsTests) {
  $allTests = @(Get-CiTestNames -BuildDir $BuildDir)
  if ($allTests.Count -eq 0) {
    throw "No tests are registered in '$BuildDir'; was BUILD_TESTING=ON?"
  }

  if ($Include -or $Exclude) {
    $selection = Select-CiTests -AllTests $allTests -Include $Include -Exclude $Exclude
    $summary = "$($selection.Selected.Count) of $($allTests.Count) test(s) selected"
    if ($selection.Excluded.Count -gt 0) {
      $summary += "; excluded: $($selection.Excluded -join ', ')"
    }
    Write-Host "== tests: $summary ==" -ForegroundColor Cyan
  }
}

$explicitTarget = $Target
if (-not $TestOnly) {
  $buildTargets = @()
  if ($Target) {
    $buildTargets = @($Target)
  } elseif ($selection) {
    $buildTargets = @(Resolve-CiTestTargets -BuildDir $BuildDir -Tests $selection.Selected)
  }
  Invoke-CiBuild -BuildDir $BuildDir -Config $Config -Jobs $Jobs -Target $buildTargets
} else {
  Write-Host "== test-only: skipping configure and build ==" -ForegroundColor Yellow
}

if ($SkipRun) {
  Write-Host "skip-run requested; done." -ForegroundColor Yellow
  exit 0
}

# When -Target names a test, narrow ctest to that exact name. An explicit
# -Include wins because it is the caller's own selection.
$effectiveFilter = $Include
if (-not $effectiveFilter -and $explicitTarget) {
  $effectiveFilter = "^$([regex]::Escape($explicitTarget))$"
}

Invoke-CiCtest -BuildDir $BuildDir -Config $Config -Jobs $Jobs `
  -Filter $effectiveFilter -Exclude $Exclude -TestTimeout $TestTimeout
exit 0
