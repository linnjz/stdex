#Requires -Version 7.0
<#
.SYNOPSIS
  Verify that the benchmarks compile and link; never execute them.

.DESCRIPTION
  Configures with BUILD_TESTING=OFF, requires that at least one bench_* target
  was generated, builds all targets (or one -Target) and exits. Running
  benchmarks is deliberately out of scope: timing on CI runners is noise.

  Google Benchmark must be discoverable (benchmark::benchmark and
  benchmark::benchmark_main). Set VCPKG_ROOT or point CMAKE_PREFIX_PATH at a
  benchmark installation. If it is missing, benchmarks/CMakeLists.txt skips the
  whole directory, so this script fails loudly instead of reporting a vacuous
  success; pass -AllowMissing to accept that case.

.PARAMETER Compiler
  msvc or clang-cl on Windows, gcc or clang elsewhere.

.PARAMETER CxxStandard
  C++ standard passed as CMAKE_CXX_STANDARD (e.g. 20, 23, 26).

.PARAMETER Defines
  Preprocessor macros, ';' or ',' separated, e.g. "FOO=1;BAR".

.PARAMETER ExtraCxxFlags
  Raw extra compiler flags appended to CMAKE_CXX_FLAGS.

.PARAMETER Config
  Build type: Debug, Release, RelWithDebInfo, MinSizeRel. Defaults to Release
  because benchmarks are only meaningful optimised.

.PARAMETER BuildDir
  Override the build directory (default out/ci/bench-<compiler>-cxx<std>-<config>).
  A relative path is resolved against the repository root.

.PARAMETER Jobs
  Parallel build jobs.

.PARAMETER Target
  Build a single benchmark target (must start with bench_). When omitted, every
  target is built.

.PARAMETER Relaxed
  Add -w (or /w) to suppress warnings and neutralise -Werror.

.PARAMETER AllowMissing
  Exit successfully when Google Benchmark is absent and no bench_* target was
  generated.

.EXAMPLE
  ./ci/run-bench.ps1 -Compiler msvc

.EXAMPLE
  ./ci/run-bench.ps1 -Compiler gcc -CxxStandard 23 -Target bench_hash
#>
[CmdletBinding()]
param(
  [ValidateSet('msvc', 'clang-cl', 'clang', 'gcc')]
  [string]$Compiler = $(if ($IsWindows) { 'msvc' } else { 'gcc' }),
  [string]$CxxStandard = '23',
  [string]$Defines = '',
  [string]$ExtraCxxFlags = '',
  [ValidateSet('Debug', 'Release', 'RelWithDebInfo', 'MinSizeRel')]
  [string]$Config = 'Release',
  [string]$BuildDir = '',
  [int]$Jobs = 8,
  [string]$Target = '',
  [switch]$Relaxed,
  [switch]$AllowMissing
)

. (Join-Path $PSScriptRoot 'ci-common.ps1')

$repo = Get-CiRepoRoot
$BuildDir = Resolve-CiBuildDir -Repo $repo -Kind bench -Compiler $Compiler `
  -CxxStandard $CxxStandard -Config $Config -BuildDir $BuildDir

Invoke-CiConfigure -Repo $repo -BuildDir $BuildDir -Compiler $Compiler `
  -CxxStandard $CxxStandard -Config $Config -Defines $Defines `
  -ExtraCxxFlags $ExtraCxxFlags -BuildTesting $false -Relaxed:$Relaxed

# ``<name>.exe`` entries are Ninja file targets, not the buildable target.
$targets = @(Get-CiBuildTargets -BuildDir $BuildDir | Where-Object { $_ -notlike '*.exe' })

if ($Target) {
  if ($Target -notlike 'bench_*') {
    throw "run-bench only verifies benchmark targets; '$Target' does not start with 'bench_'."
  }
  if ($Target -notin $targets) {
    throw ("Benchmark target '$Target' was not generated. Either Google Benchmark " +
      "was not found (set VCPKG_ROOT or CMAKE_PREFIX_PATH to a benchmark " +
      "installation) or this target's optional dependencies (Boost/Abseil/frozen) " +
      "are missing.")
  }
}
else {
  $benchTargets = @($targets | Where-Object { $_ -like 'bench_*' })
  if ($benchTargets.Count -eq 0) {
    $message = ("No bench_* target was generated. Google Benchmark was not " +
      "found: set VCPKG_ROOT or CMAKE_PREFIX_PATH to a benchmark installation " +
      "(benchmarkConfig.cmake).")
    if ($AllowMissing) {
      Write-Warning "$message Nothing to verify."
      exit 0
    }
    throw $message
  }
}

Invoke-CiBuild -BuildDir $BuildDir -Config $Config -Jobs $Jobs -Target $Target
Write-Host "Benchmarks compiled and linked successfully; they were not executed." -ForegroundColor Green
exit 0
