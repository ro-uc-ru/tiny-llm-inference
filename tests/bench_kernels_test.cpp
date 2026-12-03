#include <gtest/gtest.h>

#include <bench/kernels.hpp>
#include <vector>

namespace {
/** Tolerance for float comparisons. */
constexpr float tolerance = 1e-5f;

/** @brief The toy example worked out by hand: 1 + 2 * 10 = 21, and so on. */
TEST(BenchKernels, TriadToyExample) {
    const std::vector<float> first = {1, 2, 3, 4};
    const std::vector<float> second = {10, 20, 30, 40};
    std::vector<float> output(4);
    tiny_llm::bench::triad(output, first, second, 2.0F);
    EXPECT_NEAR(output[0], 21, tolerance);
    EXPECT_NEAR(output[1], 42, tolerance);
    EXPECT_NEAR(output[2], 63, tolerance);
    EXPECT_NEAR(output[3], 84, tolerance);
}

/** @brief Whatever output held before is replaced, not accumulated. */
TEST(BenchKernels, TriadOverwritesOutput) {
    const std::vector<float> first{1.0F, 2.0F};
    const std::vector<float> second{10.0F, 20.0F};
    std::vector<float> output{100.0F, 100.0F};

    tiny_llm::bench::triad(output, first, second, 2.0F);

    EXPECT_NEAR(output[0], 21.0F, tolerance);
    EXPECT_NEAR(output[1], 42.0F, tolerance);
}

/** @brief A first of the wrong size is a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, TriadRejectsFirstOfDifferentSize) {
    const std::vector<float> first{1.0F};
    const std::vector<float> second{10.0F, 20.0F};
    std::vector<float> output(2);

    EXPECT_DEATH(tiny_llm::bench::triad(output, first, second, 2.0F),
                 "output with size 2 must be the same size as first with size 1");
}

/** @brief A second of the wrong size is a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, TriadRejectsSecondOfDifferentSize) {
    const std::vector<float> first{1.0F, 2.0F};
    const std::vector<float> second{10.0F};
    std::vector<float> output(2);

    EXPECT_DEATH(tiny_llm::bench::triad(output, first, second, 2.0F),
                 "output with size 2 must be the same size as second with size 1");
}

} // namespace
