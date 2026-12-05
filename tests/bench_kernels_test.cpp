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

/** @brief With no iterations the chain returns its starting value, 1. */
TEST(BenchKernels, FmaChain1ZeroIterationsReturnsStart) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_1(0), 1.0F, tolerance);
}

/** @brief The toy example by hand: 1 -> 1 * 0.5 + 0.25 = 0.75 -> 0.75 * 0.5 + 0.25 = 0.625. */
TEST(BenchKernels, FmaChain1TwoIterationsByHand) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_1(1), 0.75F, tolerance);
    EXPECT_NEAR(tiny_llm::bench::fma_chain_1(2), 0.625F, tolerance);
}

/** @brief After many iterations the chain sits at its fixed point, 0.25 / (1 - 0.5) = 0.5. */
TEST(BenchKernels, FmaChain1ConvergesToFixedPoint) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_1(1000), 0.5F, tolerance);
}

/** @brief Four chains start at 1, 2, 3 and 4: with no iterations the sum is 10. */
TEST(BenchKernels, FmaChain4ZeroIterationsReturnsSumOfStarts) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_4(0), 10.0F, tolerance);
}

/** @brief One iteration by hand: 0.75 + 1.25 + 1.75 + 2.25 = 6. */
TEST(BenchKernels, FmaChain4OneIterationByHand) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_4(1), 6.0F, tolerance);
}

/** @brief After many iterations each of the four chains sits at 0.5: the sum is 2. */
TEST(BenchKernels, FmaChain4ConvergesToFixedPoint) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_4(1000), 2.0F, tolerance);
}

/** @brief Every chain, with n accumulators, sums n * 0.5 at the fixed point. */
TEST(BenchKernels, FmaChainsConvergeToHalfTheirAccumulatorCount) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_2(1000), 1.0F, tolerance);
    EXPECT_NEAR(tiny_llm::bench::fma_chain_8(1000), 4.0F, tolerance);
    EXPECT_NEAR(tiny_llm::bench::fma_chain_16(1000), 8.0F, tolerance);
}

} // namespace
