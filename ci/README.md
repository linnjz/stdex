# CI: build & test entry points

Three PowerShell 7 scripts, each with one job:

| Script | BUILD_TESTING | Runs tests | Purpose |
|---|---|---|---|
| `run-bench.ps1` | `OFF` | never | Prove the benchmarks compile and link |
| `run-tests.ps1` | `ON` | all (or `-Include`/`-Exclude`) | CI default entry: the suite |
| `run-step.ps1` | `ON` | optional (`-SkipRun`, `-Include`, `-Exclude`, `-TestOnly`) | One atomic step: a single test, a filtered subset, or a build-only check |

All three share `ci-common.ps1` (configure/build/ctest argument handling), so
compiler mapping, macro translation and build-directory layout cannot drift.

Every entry point echoes the effective `cmake`/`ctest` command line and
preflights `cmake >= 3.30`, `ninja`, the compiler executable and (for MSVC-like
compilers) `INCLUDE`/`LIB`, so a broken environment fails with one readable
message instead of a wall of CMake output.

## Compilers

| Platform | `-Compiler` | Notes |
|---|---|---|
| Windows | `msvc`, `clang-cl` | run inside a VS developer environment (INCLUDE/LIB/PATH), e.g. the "x64 Native Tools" prompt or `ilammy/msvc-dev-cmd` |
| Linux / WSL | `gcc`, `clang` | `cmake`, `ninja`, compiler on PATH |

The default is `msvc` on Windows and `gcc` elsewhere. `gcc` on Windows is
rejected; `msvc`/`clang-cl` outside Windows is rejected.

All entry points require PowerShell 7 (`pwsh`). GitHub's Ubuntu runners ship
it; a bare WSL distro usually does not, so install it first with
`sudo apt-get install -y powershell`.

## run-bench.ps1 — compile/link check only

```powershell
# all benchmark targets, Release, never executed
./ci/run-bench.ps1 -Compiler msvc

# one target on Linux
./ci/run-bench.ps1 -Compiler gcc -CxxStandard 23 -Target bench_hash
```

Google Benchmark (`benchmark::benchmark`, `benchmark::benchmark_main`) must be
discoverable through `VCPKG_ROOT` or `CMAKE_PREFIX_PATH` (any `benchmarkConfig.cmake`).
Without it `benchmarks/CMakeLists.txt` silently skips the directory, so this
script **fails** when no `bench_*` target was generated rather than reporting a
vacuous success. `-AllowMissing` opts out. Builds go to
`out/ci/bench-<compiler>-cxx<std>-<config>` so toggling `BUILD_TESTING` never
reuses a test tree.

## run-tests.ps1 — the suite (CI default)

```powershell
./ci/run-tests.ps1 -Compiler msvc -CxxStandard 23
./ci/run-tests.ps1 -Compiler clang -CxxStandard 26 -Defines "FOO=1;BAR"

# same suite minus one test (not built, not run)
./ci/run-tests.ps1 -Compiler gcc -Exclude '^test_btree$'

# only the tests you care about
./ci/run-tests.ps1 -Compiler msvc -Include 'hash|bitset'
```

`-Include` (alias `-Filter`) and `-Exclude` apply to **both** the build and
`ctest`: a selected subset is built, the rest is never compiled. A filter that
matches nothing is an error rather than a silent full run.

## run-step.ps1 — one atomic step

```powershell
# single test target (builds only it; ctest is narrowed to the same name)
./ci/run-step.ps1 -Compiler msvc -Target test_btree

# regex subset, exclude, build-only, configure-only, relaxed warnings
./ci/run-step.ps1 -Compiler clang -Include "inplace|bitset"
./ci/run-step.ps1 -Compiler msvc -Exclude '^test_btree$'
./ci/run-step.ps1 -Compiler gcc -SkipRun
./ci/run-step.ps1 -Compiler msvc -ConfigureOnly
./ci/run-step.ps1 -Compiler gcc -Relaxed

# rerun tests against an existing tree, or start from a clean tree
./ci/run-step.ps1 -Compiler gcc -TestOnly -Exclude '^test_btree$'
./ci/run-step.ps1 -Compiler msvc -Fresh
```

When `-Include`/`-Exclude` are used, the script prints which tests were
selected and which were excluded. All scripts then run `ctest` with
`--no-tests=error`, so whatever survives the filters must still be a real,
non-empty test set.

## Parameters

Common: `-Compiler`, `-CxxStandard`, `-Defines`, `-ExtraCxxFlags`,
`-Config Debug|Release|RelWithDebInfo|MinSizeRel`, `-BuildDir`, `-Jobs`,
`-TestTimeout` (default 300 s, `0` disables), `-WarningsAsErrors`, `-Fresh`,
`-Relaxed`.

Script-specific:

- `run-step.ps1`: `-Target`, `-Include` (alias `-Filter`), `-Exclude`,
  `-SkipRun`, `-ConfigureOnly`, `-TestOnly`
- `run-tests.ps1`: `-Include` (alias `-Filter`), `-Exclude`
- `run-bench.ps1`: `-Target`, `-AllowMissing`

`-Relaxed` adds `-w` (`/w` for MSVC-like) to neutralise the scaffold's strict
`-Werror`. Strict is the default; use it only as a fallback when unrelated
warnings reappear.

`-WarningsAsErrors` tightens the other direction: GCC/Clang already compile
with `-Werror`, and for MSVC-like compilers it appends `/WX` **after** the
scaffold's `/WX-`, which is the only position cl.exe honours.

`-Fresh` deletes the build tree before configuring and refuses any path outside
`<repo>/out`. Relative `-BuildDir` values are resolved against the repository
root, not the caller's working directory.

## Notes

- C++ standard is passed as `CMAKE_CXX_STANDARD`; the `stdex` target asks for
  `cxx_std_23`, so usable values are **23 and above** (e.g. `26` on toolchains
  that support it).
- Preprocessor macros are translated per driver: `/D` for `msvc`/`clang-cl`,
  `-D` for `gcc`/`clang`.
- Build directory defaults to `out/ci/<compiler>-cxx<std>-<config>`.
- Some targets are conditionally built by CMake itself (e.g. `test_field_variant`
  only when the compiler supports P2996 reflection; `test_property` Qt off by
  default, `bench_hash_table` without Boost/Abseil), so a missing target is
  expected rather than an error.
- GitHub Actions: `.github/workflows/ci.yml` runs the full test matrix (Windows
  msvc + clang-cl, Linux gcc + clang on C++23) plus a Linux benchmark
  compile/link job. `cxx_version` and `defines` are `workflow_dispatch` inputs.
