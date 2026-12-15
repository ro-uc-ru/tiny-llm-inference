# tiny-llm-inference — build description.
#
# CMake thinks in *targets* (a library, an executable) and each target carries its own
# properties: sources, include directories, compile flags, libraries it links against.
# PUBLIC properties travel to whoever links the target; PRIVATE ones stay inside it.

# 3.28: FetchContent_Declare(... SYSTEM) needs 3.25, and the presets file uses schema 6.
cmake_minimum_required(VERSION 3.28)

project(tiny_llm
    VERSION 0.1.0
    DESCRIPTION "A small LLM inference engine in modern C++"
    LANGUAGES CXX)

# --- Language -----------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)  # fail instead of silently falling back to C++20
set(CMAKE_CXX_EXTENSIONS OFF)        # -std=c++23, not -std=gnu++23

# Writes build/<preset>/compile_commands.json: the exact command for every .cpp,
# which is what clangd reads to give the same diagnostics as the compiler.
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The project uses no C++20 modules. Without this, CMake scans every .cpp for them when the
# compiler is gcc 14 with C++23, and writes gcc-only flags (-fmodules-ts, -fmodule-mapper,
# -fdeps-format) into compile_commands.json, which clangd rejects. Apple Clang never scans.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# --- Options (set from CMakePresets.json, or -D on the command line) ----------------------

option(ENGINE_SANITIZE "Build everything with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENGINE_BUILD_TESTS "Build the GoogleTest suite" ON)

# Sanitizers apply to *every* target, GoogleTest included: mixing instrumented and
# uninstrumented code that shares containers gives false positives.
if(ENGINE_SANITIZE)
    add_compile_options(
        -fsanitize=address,undefined
        -fno-sanitize-recover=undefined  # UBSan aborts on the first report, so ctest sees a failure
        -fno-omit-frame-pointer)         # readable stack traces in the reports
    add_link_options(-fsanitize=address,undefined)
endif()

# --- OpenMP -------------------------------------------------------------------------------

# OpenMP splits loops among threads with `#pragma omp`. It is required everywhere, CI
# included: without it gcc warns about every such pragma (-Wunknown-pragmas), which -Werror
# turns into an error, and the threaded code would never run under the tests.
#
# Apple Clang understands OpenMP but has no runtime of its own: tell FindOpenMP where
# Homebrew's libomp lives. On Linux the runtime is in the system paths (gcc brings libgomp;
# clang needs the libomp-18-dev package).
if(APPLE AND NOT DEFINED OpenMP_ROOT)
    set(OpenMP_ROOT /opt/homebrew/opt/libomp)
endif()
find_package(OpenMP REQUIRED)

# --- Warning policy -----------------------------------------------------------------------

# An INTERFACE library has no sources: it only carries properties. Linking it gives a
# target these flags, so the policy lives here once and applies only to *our* code
# (never to GoogleTest, which is not written for -Wold-style-cast).
add_library(tiny_llm_warnings INTERFACE)
target_compile_options(tiny_llm_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Werror
    -Wshadow
    -Wconversion -Wsign-conversion
    -Wold-style-cast
    -Wnon-virtual-dtor
    -Woverloaded-virtual
    # Doxygen comments: @param names must match the parameters. Clang only: gcc has no
    # -Wdocumentation and rejects unknown -W options with an error.
    $<$<CXX_COMPILER_ID:Clang,AppleClang>:-Wdocumentation>)

# --- The engine library -------------------------------------------------------------------

add_library(tiny_llm
    src/version.cpp
    src/config.cpp
    src/mapped_file.cpp
    src/check.cpp
    src/tensor.cpp
    src/weights.cpp
    src/kernels.cpp
    src/quantized.cpp
    src/run_state.cpp
    src/transformer.cpp
    src/sampler.cpp
    src/tokenizer.cpp
    src/options.cpp)

# PUBLIC: our own sources and anyone who links tiny_llm can #include <tiny_llm/...>.
target_include_directories(tiny_llm PUBLIC include)

# PRIVATE: only version.cpp needs to know the number; it is not part of the API.
target_compile_definitions(tiny_llm PRIVATE TINY_LLM_VERSION="${PROJECT_VERSION}")

# PRIVATE: matmul_parallel uses OpenMP inside kernels.cpp; it is how the library is built, not
# part of its interface. A static library still passes the runtime on to whoever links it.
target_link_libraries(tiny_llm PRIVATE OpenMP::OpenMP_CXX tiny_llm_warnings)

# --- The command-line program -------------------------------------------------------------

# The target needs its own name (tiny_llm is the library), but the binary is still called
# tiny_llm: the library file is libtiny_llm.a, so they do not collide.
add_executable(tiny_llm_cli apps/tiny_llm.cpp)
set_target_properties(tiny_llm_cli PROPERTIES OUTPUT_NAME tiny_llm)
target_link_libraries(tiny_llm_cli PRIVATE tiny_llm tiny_llm_warnings)

# --- The benchmark bench --------------------------------------------------------------------

# The bench kernels (triad, the FMA chains, the square matmuls; the NEON and parallel matvecs
# moved to the engine in block 3, step 7) are a small library of their own, so that both the bench program and the tests can link them. Their headers are
# included as "bench/kernels.hpp", hence the repository root as include directory.
add_library(tiny_llm_bench_kernels bench/kernels.cpp)
target_include_directories(tiny_llm_bench_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
# OpenMP::OpenMP_CXX compiles nothing: it carries the flag that turns the pragmas on and the
# runtime library. PRIVATE: how kernels.cpp is compiled is not part of its interface.
target_link_libraries(tiny_llm_bench_kernels
    PUBLIC tiny_llm
    PRIVATE OpenMP::OpenMP_CXX tiny_llm_warnings)

# Measure only with the release preset: under debug-asan it would measure the sanitizers.
# The bench links OpenMP itself because main.cpp calls omp_get_max_threads().
add_executable(tiny_llm_bench bench/main.cpp bench/harness.cpp)
target_link_libraries(tiny_llm_bench PRIVATE tiny_llm_bench_kernels OpenMP::OpenMP_CXX tiny_llm_warnings)

# --- Tests --------------------------------------------------------------------------------

if(ENGINE_BUILD_TESTS)
    enable_testing()

    # FetchContent downloads and builds GoogleTest as part of our build, pinned to a
    # release and checked against its hash. SYSTEM makes its headers -isystem, so its
    # code never trips our warnings.
    include(FetchContent)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz
        URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
        SYSTEM)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_executable(tiny_llm_tests
        tests/version_test.cpp
        tests/config_test.cpp
        tests/mapped_file_test.cpp
        tests/check_test.cpp
        tests/tensor_test.cpp
        tests/weights_test.cpp
        tests/kernels_test.cpp
        tests/run_state_test.cpp
        tests/transformer_test.cpp
        tests/sampler_test.cpp
        tests/tokenizer_test.cpp
        tests/options_test.cpp
        tests/bench_kernels_test.cpp
        tests/quantized_test.cpp)

    # gtest_main provides main(); the test files only hold TEST(...) blocks.
    target_link_libraries(tiny_llm_tests PRIVATE tiny_llm tiny_llm_bench_kernels tiny_llm_warnings GTest::gtest_main)

    # Asks the test binary for its list of tests after building it, so ctest sees each
    # TEST(...) as a separate test instead of one big executable.
    include(GoogleTest)
    gtest_discover_tests(tiny_llm_tests)
endif()
