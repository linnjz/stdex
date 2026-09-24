include(BenchmarkSupport)

scaffold_find_vcpkg_benchmark(_stdex_benchmark_found)
if(NOT _stdex_benchmark_found)
    message(WARNING
        "Skipping stdex benchmarks: vcpkg Google Benchmark (targets "
        "benchmark::benchmark and benchmark::benchmark_main) was not found. "
        "Set VCPKG_ROOT and install the 'benchmark' port.")
    return()
endif()

FindVcpkgPackage(boost_unordered LINKAGE STATIC CONFIG QUIET)
FindVcpkgPackage(absl LINKAGE STATIC CONFIG QUIET)

if(NOT TARGET Boost::unordered OR NOT TARGET absl::flat_hash_map)
    message(WARNING
        "Skipping stdex benchmarks: Boost.Unordered or Abseil was not found.")
    return()
endif()

function(stdex_add_bench target source)
    cmake_parse_arguments(PARSE_ARGV 2 ARG "OWN_MAIN" "" "INCLUDES;LIBS")

    if(ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "stdex_add_bench(${target}): unknown arguments: ${ARG_UNPARSED_ARGUMENTS}")
    endif()

    if(ARG_OWN_MAIN)
        add_executable(${target} "${source}")
        target_include_directories(${target} PRIVATE
            $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}>
            "${CMAKE_SOURCE_DIR}/include"
            ${ARG_INCLUDES}
        )
        target_link_libraries(${target} PRIVATE
            benchmark::benchmark
            stdex
            ${ARG_LIBS}
        )
        scaffold_configure_target(${target})

        # The OWN_MAIN path skips scaffold_add_benchmark(), which is the only
        # place that copies benchmark.dll next to the binary for dynamic vcpkg
        # builds; without this the exe fails to start with a missing DLL.
        if(WIN32 AND SCAFFOLD_BENCHMARK_VCPKG_LINKAGE STREQUAL "DYNAMIC")
            CopyTargetDependentLibs(${target} "benchmark"
                "${VCPKG_DYNAMIC_BIN_PATH}" "${VCPKG_DYNAMIC_DEBUG_BIN_PATH}")
        endif()
    else()
        scaffold_add_benchmark(${target}
            SOURCES "${source}"
            INCLUDES "${CMAKE_SOURCE_DIR}/include" ${ARG_INCLUDES}
            LIBS stdex ${ARG_LIBS}
        )
    endif()
endfunction()

# bench_stable_radix_sort.cpp provides its own BENCHMARK_MAIN().
stdex_add_bench(bench_stable_radix_sort bench_stable_radix_sort.cpp
    OWN_MAIN
)

stdex_add_bench(bench_hash_table bench_hash_table.cpp
    INCLUDES "${CMAKE_SOURCE_DIR}/include/unordered_flat_detail"
    LIBS Boost::unordered absl::flat_hash_map
)
