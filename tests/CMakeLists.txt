include(TestSupport)

function(stdex_add_test target)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "" "INCLUDES;LIBS;ARGS")

    if(NOT ARG_UNPARSED_ARGUMENTS)
        message(FATAL_ERROR
            "stdex_add_test(${target}): at least one source is required")
    endif()

    scaffold_add_test(${target}
        SOURCES ${ARG_UNPARSED_ARGUMENTS}
        INCLUDES "${CMAKE_SOURCE_DIR}/include" ${ARG_INCLUDES}
        LIBS stdex ${ARG_LIBS}
        ARGS ${ARG_ARGS}
    )

    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${target} PRIVATE "-Wno-error=#warnings")
    endif()
endfunction()

stdex_add_test(test_radix_sort test_radix_sort.cpp)
stdex_add_test(test_sort test_sort.cpp)
stdex_add_test(test_hybrid_alloc test_hybrid_alloc.cpp)

# field_variant.hpp requires C++26 reflection (P2996: <meta>,
# define_static_array). Enable the test whenever the current compiler can
# actually compile that, instead of leaving the source permanently detached
# from the test suite.
include(CheckCXXSourceCompiles)
include(CMakePushCheckState)

cmake_push_check_state(RESET)
if(MSVC OR CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(CMAKE_REQUIRED_FLAGS "/std:c++latest")
else()
    set(CMAKE_REQUIRED_FLAGS "-std=c++26")
endif()
check_cxx_source_compiles([=[
#include <meta>
struct field_variant_probe { int a; };
constexpr auto members = std::define_static_array(
    std::meta::nonstatic_data_members_of(
        ^^field_variant_probe, std::meta::access_context::unchecked()));
static_assert(members.size() == 1);
int main() { return 0; }
]=] STDEX_HAS_P2996_REFLECTION)
cmake_pop_check_state()

if(STDEX_HAS_P2996_REFLECTION)
    stdex_add_test(test_field_variant test_field_variant.cpp)
    target_compile_features(test_field_variant PRIVATE cxx_std_26)

    # The same source is built twice: canonical qualified names (mode 2) and
    # the default unqualified mode.  Separate TUs are required because the
    # mode macro changes traits<E>'s static data layout.
    stdex_add_test(test_enums test_enums.cpp)
    target_compile_features(test_enums PRIVATE cxx_std_26)
    target_compile_definitions(test_enums PRIVATE STDEX_ENUMS_NAME_MODE=2)

    stdex_add_test(test_enums_mode0 test_enums.cpp)
    target_compile_features(test_enums_mode0 PRIVATE cxx_std_26)
else()
    message(STATUS
        "Skipping test_field_variant, test_enums, and test_enums_mode0: compiler does not provide P2996 reflection")
endif()

# Detail dir: public headers and this TU include sibling detail headers by
# bare filename (upstream layout), so it must be on the include path.
stdex_add_test(test_hash_table test_hash_table.cpp
    INCLUDES "${CMAKE_SOURCE_DIR}/include/unordered_flat_detail"
)

stdex_add_test(test_hash test_hash.cpp)
stdex_add_test(test_ptrhash test_ptrhash.cpp)
stdex_add_test(test_minimal_perfect_hash test_minimal_perfect_hash.cpp)

stdex_add_test(test_inplace_vector test_inplace_vector.cpp)
stdex_add_test(test_inplace_array test_inplace_array.cpp)

stdex_add_test(test_inline_storage test_inline_storage.cpp)
stdex_add_test(test_inlined_bitset test_inlined_bitset.cpp)
stdex_add_test(test_inlined_vector test_inlined_vector.cpp)

stdex_add_test(test_bit test_bit.cpp)
stdex_add_test(test_fastmod test_fastmod.cpp)
stdex_add_test(test_int128 test_int128.cpp)
stdex_add_test(test_fancy_pointer_iterator test_fancy_pointer_iterator.cpp)

stdex_add_test(test_constant_wrapper test_constant_wrapper.cpp)
stdex_add_test(test_functional test_functional.cpp)

stdex_add_test(test_union_storage test_union_storage.cpp)
stdex_add_test(test_btree test_btree.cpp)
stdex_add_test(test_variant test_variant.cpp)
stdex_add_test(test_optional test_optional.cpp)
stdex_add_test(test_expected test_expected.cpp)
stdex_add_test(test_scope test_scope.cpp)

stdex_add_test(test_uninitialized_algorithms test_uninitialized_algorithms.cpp)
stdex_add_test(test_uninitialized_buffer test_uninitialized_buffer.cpp)

# LinnSingleton lives outside include/ and its cross-TU / short-macro checks
# need several translation units.
find_package(Threads REQUIRED)
stdex_add_test(test_singleton
    macro/test_singleton.cpp
    macro/test_singleton_short_macros.cpp
    macro/test_singleton_cross_tu_a.cpp
    macro/test_singleton_cross_tu_b.cpp
    INCLUDES "${CMAKE_SOURCE_DIR}/marco"
    LIBS Threads::Threads
)

option(STDEX_ENABLE_QT "Enable Qt-dependent tests (test_property)" OFF)
if(STDEX_ENABLE_QT)
    set(CMAKE_AUTOMOC ON)
    list(APPEND CMAKE_PREFIX_PATH "E:/Qt/6.6.2/msvc2019_64") # Set your Qt library path

    find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Core)
    find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Core)

    stdex_add_test(test_property
        macro/test_property.cpp
        INCLUDES "${CMAKE_SOURCE_DIR}/marco"
        LIBS Qt${QT_VERSION_MAJOR}::Core
    )
else()
    stdex_add_test(test_property
        macro/test_property.cpp
        INCLUDES "${CMAKE_SOURCE_DIR}/marco"
    )
endif()
