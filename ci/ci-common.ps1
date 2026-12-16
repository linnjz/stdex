#Requires -Version 7.0
<#
.SYNOPSIS
  Shared implementation for the ci/*.ps1 entry points. Not meant to be run
  directly; dot-source it.

.DESCRIPTION
  Keeps configure/build/test argument handling in one place so run-step.ps1,
  run-tests.ps1 and run-bench.ps1 cannot drift apart. Every helper throws on a
  failing native command so an uncaught error fails the invoking CI step.
#>

$ErrorActionPreference = 'Stop'

function Get-CiRepoRoot {
  (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
}

function Resolve-CiCompiler {
  param(
    [Parameter(Mandatory)]
    [ValidateSet('msvc', 'clang-cl', 'clang', 'gcc')]
    [string]$Compiler
  )

  if ($IsWindows -and $Compiler -eq 'gcc') {
    throw "Compiler 'gcc' (MinGW) is not supported on Windows; use msvc or clang-cl."
  }
  if (-not $IsWindows -and $Compiler -in @('msvc', 'clang-cl')) {
    throw "Compiler '$Compiler' requires Windows; use gcc or clang."
  }

  $table = @{
    'msvc'     = @{ C = 'cl.exe';       Cxx = 'cl.exe';       MsvcLike = $true }
    'clang-cl' = @{ C = 'clang-cl.exe'; Cxx = 'clang-cl.exe'; MsvcLike = $true }
    'clang'    = @{ C = 'clang';        Cxx = 'clang++';      MsvcLike = $false }
    'gcc'      = @{ C = 'gcc';          Cxx = 'g++';          MsvcLike = $false }
  }
  [pscustomobject]$table[$Compiler]
}

function Assert-CiToolchain {
  param(
    [Parameter(Mandatory)]
    [ValidateSet('msvc', 'clang-cl', 'clang', 'gcc')]
    [string]$Compiler
  )

  $info = Resolve-CiCompiler -Compiler $Compiler

  if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw "cmake was not found on PATH; install CMake 3.30 or newer."
  }
  $versionOutput = & cmake --version
  if ($LASTEXITCODE -ne 0 -or -not $versionOutput) {
    throw 'Could not run cmake --version.'
  }
  $versionLine = @($versionOutput)[0]
  if ($versionLine -notmatch '(\d+\.\d+(?:\.\d+)?)') {
    throw "Could not determine the CMake version from '$versionLine'."
  }
  $version = [version]$Matches[1]
  if ($version -lt [version]'3.30') {
    throw "CMake $version is too old; this project requires CMake 3.30 or newer."
  }

  if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
    throw "ninja was not found on PATH; the configure step uses the Ninja generator."
  }

  foreach ($exe in @($info.C, $info.Cxx)) {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
      throw "Compiler executable '$exe' was not found on PATH for -Compiler $Compiler."
    }
  }

  # cl.exe can be on PATH from a bare toolchain install while the developer
  # environment (SDK/CRT include and library roots) is not initialised; CMake's
  # failure in that state is much harder to read than this check.
  if ($info.MsvcLike -and (-not $env:INCLUDE -or -not $env:LIB)) {
    throw ("MSVC environment is not initialised (INCLUDE/LIB are empty). Run inside a " +
      "Visual Studio developer environment, e.g. the x64 Native Tools prompt or vcvars64.bat.")
  }

  $info
}

function ConvertTo-CiDefineFlags {
  param(
    [string]$Defines = '',
    [bool]$MsvcLike = $false
  )

  if (-not $Defines) { return '' }
  $prefix = if ($MsvcLike) { '/D' } else { '-D' }
  (($Defines -split '[;,]') |
      ForEach-Object { $_.Trim() } |
      Where-Object { $_ } |
      ForEach-Object { "$prefix$_" }) -join ' '
}

function Get-CiDefaultBuildDir {
  param(
    [Parameter(Mandatory)][string]$Repo,
    [ValidateSet('tests', 'bench')][string]$Kind = 'tests',
    [Parameter(Mandatory)][string]$Compiler,
    [Parameter(Mandatory)][string]$CxxStandard,
    [Parameter(Mandatory)][string]$Config
  )

  # Separate trees per mode: toggling BUILD_TESTING in one directory re-runs
  # configure and leaves stale targets behind, which confuses target discovery.
  $name = if ($Kind -eq 'bench') {
    "bench-$Compiler-cxx$CxxStandard-$Config"
  } else {
    "$Compiler-cxx$CxxStandard-$Config"
  }
  Join-Path $Repo "out/ci/$name"
}

function Resolve-CiBuildDir {
  param(
    [Parameter(Mandatory)][string]$Repo,
    [ValidateSet('tests', 'bench')][string]$Kind = 'tests',
    [Parameter(Mandatory)][string]$Compiler,
    [Parameter(Mandatory)][string]$CxxStandard,
    [Parameter(Mandatory)][string]$Config,
    [string]$BuildDir = ''
  )

  if (-not $BuildDir) {
    return Get-CiDefaultBuildDir -Repo $Repo -Kind $Kind -Compiler $Compiler `
      -CxxStandard $CxxStandard -Config $Config
  }

  # A relative -BuildDir is anchored at the repository, not at the caller's
  # working directory, so the same invocation behaves identically from anywhere.
  if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $Repo $BuildDir }
}

function Reset-CiBuildDir {
  param(
    [Parameter(Mandatory)][string]$Repo,
    [Parameter(Mandatory)][string]$BuildDir
  )

  # -Fresh deletes recursively; refuse anything that is not below <repo>/out so
  # a typo (or an absolute path aimed elsewhere) cannot wipe unrelated data.
  $full = [IO.Path]::GetFullPath($BuildDir)
  $outRoot = [IO.Path]::GetFullPath((Join-Path $Repo 'out'))
  $prefix = $outRoot.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
  if (-not $full.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "-Fresh refuses to delete '$full' because it is outside '$outRoot'."
  }

  if (Test-Path -LiteralPath $full) {
    Write-Host "== fresh: removing $full ==" -ForegroundColor Yellow
    Remove-Item -LiteralPath $full -Recurse -Force
  }
}

function Write-CiCommand {
  param(
    [Parameter(Mandatory)][string]$FilePath,
    [Parameter(Mandatory)][AllowEmptyCollection()][string[]]$Arguments
  )

  # Echo the effective command line so a CI log is enough to reproduce a run.
  $rendered = foreach ($arg in $Arguments) {
    if ($arg -match '\s') { '"' + $arg + '"' } else { $arg }
  }
  Write-Host "+ $FilePath $($rendered -join ' ')" -ForegroundColor DarkGray
}

function Invoke-CiNativeCommand {
  param(
    [Parameter(Mandatory)][string]$FilePath,
    [Parameter(Mandatory)][AllowEmptyCollection()][string[]]$Arguments,
    [Parameter(Mandatory)][string]$FailureMessage
  )

  Write-CiCommand -FilePath $FilePath -Arguments $Arguments
  & $FilePath @Arguments
  if ($LASTEXITCODE -ne 0) {
    throw "$FailureMessage (exit $LASTEXITCODE)"
  }
}

function Invoke-CiConfigure {
  param(
    [Parameter(Mandatory)][string]$Repo,
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][string]$Compiler,
    [Parameter(Mandatory)][string]$CxxStandard,
    [Parameter(Mandatory)][string]$Config,
    [string]$Defines = '',
    [string]$ExtraCxxFlags = '',
    [bool]$BuildTesting = $true,
    [switch]$Relaxed,
    [switch]$WarningsAsErrors
  )

  if ($Relaxed -and $WarningsAsErrors) {
    throw "-Relaxed and -WarningsAsErrors are contradictory."
  }

  $info = Assert-CiToolchain -Compiler $Compiler
  $defFlags = ConvertTo-CiDefineFlags -Defines $Defines -MsvcLike $info.MsvcLike
  $cxxFlags = (@($defFlags, $ExtraCxxFlags) | Where-Object { $_ }) -join ' '

  # Relaxed mode silences the scaffold's -Werror so the suite can be run while
  # unrelated files still carry warnings; strict remains the default.
  if ($Relaxed) {
    $warnOff = if ($info.MsvcLike) { '/w' } else { '-w' }
    $cxxFlags = (@($cxxFlags, $warnOff) | Where-Object { $_ }) -join ' '
  }

  $env:BUILD_MODE = $Config.ToLowerInvariant()

  $cmakeArgs = @(
    '-S', $Repo, '-B', $BuildDir, '-G', 'Ninja',
    "-DCMAKE_BUILD_TYPE=$Config",
    "-DCMAKE_C_COMPILER=$($info.C)",
    "-DCMAKE_CXX_COMPILER=$($info.Cxx)",
    '-DCMAKE_C_STANDARD=23', '-DCMAKE_C_STANDARD_REQUIRED=ON', '-DCMAKE_C_EXTENSIONS=OFF',
    "-DCMAKE_CXX_STANDARD=$CxxStandard", '-DCMAKE_CXX_STANDARD_REQUIRED=ON', '-DCMAKE_CXX_EXTENSIONS=OFF',
    '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DCMAKE_FIND_PACKAGE_PREFER_CONFIG=ON',
    "-DBUILD_TESTING=$(if ($BuildTesting) { 'ON' } else { 'OFF' })",
    "-DCMAKE_CXX_FLAGS=$cxxFlags"
  )
  if ($info.MsvcLike) {
    $cmakeArgs += '-DMSVC_RUNTIME_MODE=MD'
  }
  # MSVC-like scaffold flags carry /WX-, which wins over any earlier /WX.
  # CMAKE_COMPILE_WARNING_AS_ERROR appends -WX after the target options, so it
  # is the only supported way to make MSVC treat warnings as errors. GCC/Clang
  # already compile with -Werror, so the switch is a no-op there.
  if ($WarningsAsErrors -and $info.MsvcLike) {
    $cmakeArgs += '-DCMAKE_COMPILE_WARNING_AS_ERROR=ON'
  }

  Write-Host "== configure: $Compiler, C++$CxxStandard, $Config, BUILD_TESTING=$(if ($BuildTesting) { 'ON' } else { 'OFF' }) ==" -ForegroundColor Cyan
  Invoke-CiNativeCommand -FilePath 'cmake' -Arguments $cmakeArgs -FailureMessage 'CMake configure failed'
}

function Invoke-CiBuild {
  param(
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][string]$Config,
    [int]$Jobs = 8,
    [string[]]$Target = @()
  )

  $Target = @($Target | Where-Object { $_ })
  $buildArgs = @('--build', $BuildDir, '--config', $Config, '-j', "$Jobs")
  if ($Target.Count -gt 0) { $buildArgs += '--target'; $buildArgs += $Target }

  $what = if ($Target.Count -eq 1) {
    "target '$($Target[0])'"
  } elseif ($Target.Count -gt 1) {
    "$($Target.Count) targets"
  } else {
    'all targets'
  }
  Write-Host "== build: $what ==" -ForegroundColor Cyan
  Invoke-CiNativeCommand -FilePath 'cmake' -Arguments $buildArgs -FailureMessage 'Build failed'
}

function Invoke-CiCtest {
  param(
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][string]$Config,
    [int]$Jobs = 8,
    [string]$Filter = '',
    [string]$Exclude = '',
    [int]$TestTimeout = 0
  )

  # --no-tests=error makes a typo in -Filter/-Exclude fail instead of reporting
  # success after running nothing.
  $ctestArgs = @(
    '--test-dir', $BuildDir,
    '--build-config', $Config,
    '--output-on-failure',
    '--no-tests=error',
    '-j', "$Jobs"
  )
  if ($Filter) { $ctestArgs += @('-R', $Filter) }
  if ($Exclude) { $ctestArgs += @('-E', $Exclude) }
  if ($TestTimeout -gt 0) { $ctestArgs += @('--timeout', "$TestTimeout") }

  $label = @(
    if ($Filter) { "-R $Filter" }
    if ($Exclude) { "-E $Exclude" }
  ) -join ' '
  Write-Host "== ctest$(if ($label) { " $label" }) ==" -ForegroundColor Cyan
  Invoke-CiNativeCommand -FilePath 'ctest' -Arguments $ctestArgs -FailureMessage 'ctest failed'
}

function Get-CiBuildTargets {
  param(
    [Parameter(Mandatory)][string]$BuildDir
  )

  # Ninja's built-in ``help`` target lists every primary target. Lines that
  # start with a bare name are real targets; paths and file rules are skipped.
  $output = & cmake --build $BuildDir --target help 2>&1
  if ($LASTEXITCODE -ne 0) { throw "Could not list build targets (exit $LASTEXITCODE)" }

  foreach ($line in $output) {
    if ($line -match '^([A-Za-z0-9_][A-Za-z0-9_.+-]*):\s') { $Matches[1] }
  }
}

function Get-CiTestNames {
  param(
    [Parameter(Mandatory)][string]$BuildDir
  )

  $output = & ctest --test-dir $BuildDir -N 2>&1
  if ($LASTEXITCODE -ne 0) {
    throw "Could not list tests in '$BuildDir' (exit $LASTEXITCODE)."
  }

  foreach ($line in $output) {
    if ($line -match '^\s*Test\s+#\d+:\s+(.+?)\s*$') { $Matches[1] }
  }
}

function Select-CiTests {
  param(
    [Parameter(Mandatory)][AllowEmptyCollection()][string[]]$AllTests,
    [string]$Include = '',
    [string]$Exclude = ''
  )

  $selected = @($AllTests)
  $excluded = @()

  if ($Include) {
    $selected = @($selected | Where-Object { $_ -cmatch $Include })
    if ($selected.Count -eq 0) {
      throw "-Include '$Include' matched none of the $($AllTests.Count) test(s); check the regex."
    }
  }

  if ($Exclude) {
    # A filter that matches nothing is almost always a typo; silently ignoring
    # it would run (and report on) more tests than the caller asked for.
    $excluded = @($AllTests | Where-Object { $_ -cmatch $Exclude })
    if ($excluded.Count -eq 0) {
      throw "-Exclude '$Exclude' matched none of the $($AllTests.Count) test(s); check the regex."
    }
    $selected = @($selected | Where-Object { $_ -cnotmatch $Exclude })
  }

  if ($selected.Count -eq 0) {
    throw 'The include/exclude combination selected no tests.'
  }

  [pscustomobject]@{
    Selected = $selected
    Excluded = $excluded
  }
}

function Resolve-CiTestTargets {
  param(
    [Parameter(Mandatory)][string]$BuildDir,
    [Parameter(Mandatory)][AllowEmptyCollection()][string[]]$Tests
  )

  $known = @(Get-CiBuildTargets -BuildDir $BuildDir | Where-Object { $_ -notlike '*.exe' })
  $missing = @($Tests | Where-Object { $_ -notin $known })
  if ($missing.Count -gt 0) {
    throw ("No build target matches these selected tests: $($missing -join ', '). " +
      "The scripts assume each test is named after its target; build such tests with -Target.")
  }

  $Tests
}
