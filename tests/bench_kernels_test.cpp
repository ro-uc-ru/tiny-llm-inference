#include <tiny_llm/kernels.hpp>
#include <tiny_llm/tensor.hpp>

#include <gtest/gtest.h>

#include <array>
#include <bench/kernels.hpp>
#include <cmath>
#include <span>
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

/**
 * @brief EXPECT_NEAR on every element, with a tolerance that grows with the expected value.
 *
 * The tolerance is relative_tolerance * (|expected| + 1): the + 1 keeps it above zero when
 * the expected value is zero. The sizes must match (ASSERT_EQ).
 *
 * @param expected The reference values.
 * @param actual The values to check.
 * @param relative_tolerance The admitted error per unit of the expected value.
 */
void expect_matrices_near(std::span<const float> expected, std::span<const float> actual,
                          float relative_tolerance) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t index = 0; index < expected.size(); index++) {
        EXPECT_NEAR(actual[index], expected[index],
                    relative_tolerance * (std::abs(expected[index]) + 1.0F))
            << "at index " << index;
    }
}

/** The toy example: [[1, 2], [3, 4]] and [[5, 6], [7, 8]], row after row. */
const std::vector<float> toy_left{1.0F, 2.0F, 3.0F, 4.0F};
/** The right matrix of the toy example. */
const std::vector<float> toy_right{5.0F, 6.0F, 7.0F, 8.0F};
/** Their product, worked out by hand: 1 * 5 + 2 * 7 = 19, and so on. */
const std::vector<float> toy_product{19.0F, 22.0F, 43.0F, 50.0F};

/** @brief The toy example by hand: [[1, 2], [3, 4]] · [[5, 6], [7, 8]] = [[19, 22], [43, 50]]. */
TEST(BenchKernels, MatmulNaiveToyExample) {
    std::vector<float> result(4);
    tiny_llm::bench::matmul_naive(result, toy_left, toy_right, 2);
    expect_matrices_near(toy_product, result, tolerance);
}

/** @brief The same toy example with the ikj order. */
TEST(BenchKernels, MatmulIkjToyExample) {
    std::vector<float> result(4);
    tiny_llm::bench::matmul_ikj(result, toy_left, toy_right, 2);
    expect_matrices_near(toy_product, result, tolerance);
}

/** @brief ikj sets result to zero first: a result full of 100 still gives the toy example. */
TEST(BenchKernels, MatmulIkjOverwritesResult) {
    // Whatever result held must not leak into the product, as happens when the bench calls
    // the version twice in a row.
    std::vector<float> result(4, 100.0F);
    tiny_llm::bench::matmul_ikj(result, toy_left, toy_right, 2);
    expect_matrices_near(toy_product, result, tolerance);
}

/** @brief A left of the wrong size is a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, MatmulNaiveRejectsLeftOfWrongSize) {
    const std::vector<float> short_left{1.0F, 2.0F, 3.0F};
    std::vector<float> result(4);
    EXPECT_DEATH(tiny_llm::bench::matmul_naive(result, short_left, toy_right, 2),
                 "left has 3 values, a 2 x 2 matrix needs 4");
}

/** @brief The same check in ikj. */
TEST(BenchKernelsDeathTest, MatmulIkjRejectsLeftOfWrongSize) {
    const std::vector<float> short_left{1.0F, 2.0F, 3.0F};
    std::vector<float> result(4);
    EXPECT_DEATH(tiny_llm::bench::matmul_ikj(result, short_left, toy_right, 2),
                 "left has 3 values, a 2 x 2 matrix needs 4");
}

/** @brief With size 2 and period 4: -0.5, -0.25, 0, 0.25. */
TEST(BenchKernels, PatternMatrixByHand) {
    const std::vector<float> expected{-0.5F, -0.25F, 0.0F, 0.25F};
    expect_matrices_near(expected, tiny_llm::bench::pattern_matrix(2, 4), tolerance);
}

/** @brief ikj gives the same product as the naive version on 256 × 256 pattern matrices. */
TEST(BenchKernels, MatmulIkjMatchesNaive) {
    constexpr std::size_t size = 256;
    // Relative: the values reach about ±20 at this size, and the order of the sums may change
    // in later versions.
    constexpr float relative_tolerance = 1e-4F;

    const std::vector<float> left = tiny_llm::bench::pattern_matrix(size, 17);
    const std::vector<float> right = tiny_llm::bench::pattern_matrix(size, 13);
    std::vector<float> naive_result(size * size);
    std::vector<float> ikj_result(size * size);

    tiny_llm::bench::matmul_naive(naive_result, left, right, size);
    tiny_llm::bench::matmul_ikj(ikj_result, left, right, size);

    expect_matrices_near(naive_result, ikj_result, relative_tolerance);
}

} // namespace

#if defined(__ARM_NEON)
/** @brief The toy example: 10 ones against 10 twos. Two groups of 4 give 16, the tail 4 more. */
TEST(BenchKernels, DotNeon1ToyExample) {
    const std::vector<float> left(10, 1.0F);
    const std::vector<float> right(10, 2.0F);
    EXPECT_NEAR(tiny_llm::bench::dot_neon_1(left, right), 20.0F, tolerance);
}

/** @brief Spans of different sizes are a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, DotNeon1RejectsDifferentSizes) {
    const std::vector<float> left(10, 1.0F);
    const std::vector<float> right(9, 2.0F);
    EXPECT_DEATH(static_cast<void>(tiny_llm::bench::dot_neon_1(left, right)), "left has 10 values");
}

// --- Step 5: dot_neon and matmul_neon. ---

namespace {
/**
 * @brief `size` values that are not all equal, from a pattern of period `period`.
 *
 * value[index] = (index % period) / period - 0.5: signed and different for two periods, so a
 * lane or an element added in the wrong place changes the result.
 */
std::vector<float> pattern_vector(std::size_t size, std::size_t period) {
    std::vector<float> values(size);
    for (std::size_t index = 0; index < size; index++) {
        values[index] = static_cast<float>(index % period) / static_cast<float>(period) - 0.5F;
    }
    return values;
}
} // namespace

/** @brief The toy example: 10 ones against 10 twos = 20. No turn of 16: all of it is tail. */
TEST(BenchKernels, DotNeonToyExampleTen) {
    const std::vector<float> left(10, 1.0F);
    const std::vector<float> right(10, 2.0F);
    EXPECT_NEAR(tiny_llm::bench::dot_neon(left, right), 20.0F, tolerance);
}

/** @brief 16 ones against 16 twos = 32: exactly one turn, empty tail. */
TEST(BenchKernels, DotNeonSixteenHasNoTail) {
    const std::vector<float> left(16, 1.0F);
    const std::vector<float> right(16, 2.0F);
    EXPECT_NEAR(tiny_llm::bench::dot_neon(left, right), 32.0F, tolerance);
}

/** @brief 17 ones against 17 twos = 34: one turn (32) and a tail of one element (2). */
TEST(BenchKernels, DotNeonSeventeenHasTailOfOne) {
    const std::vector<float> left(17, 1.0F);
    const std::vector<float> right(17, 2.0F);
    EXPECT_NEAR(tiny_llm::bench::dot_neon(left, right), 34.0F, tolerance);
}

/** @brief 2048 values against a scalar loop written here; the order changes, hence 1e-3. */
TEST(BenchKernels, DotNeonMatchesScalarLoopAt2048) {
    constexpr std::size_t size = 2048;
    const std::vector<float> left = pattern_vector(size, 17);
    const std::vector<float> right = pattern_vector(size, 13);

    // The reference: a plain loop in double, so its own rounding does not count.
    double reference = 0.0;
    for (std::size_t index = 0; index < size; index++) {
        reference += static_cast<double>(left[index]) * static_cast<double>(right[index]);
    }

    EXPECT_NEAR(tiny_llm::bench::dot_neon(left, right), reference, 1e-3);
}

/** @brief Spans of different sizes are a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, DotNeonRejectsDifferentSizes) {
    const std::vector<float> left(10, 1.0F);
    const std::vector<float> right(9, 2.0F);
    EXPECT_DEATH(static_cast<void>(tiny_llm::bench::dot_neon(left, right)), "left has 10 values");
}

/** @brief matmul_neon against the engine's tiny_llm::matmul on a 2 × 17 Tensor. */
TEST(BenchKernels, MatmulNeonMatchesEngineMatmul) {
    // 2 rows of 17: each row is one turn of 16 and a tail of 1.
    const std::vector<float> weight_values = pattern_vector(2 * 17, 7);
    const tiny_llm::Tensor weights{weight_values, {2, 17}};
    const std::vector<float> input = pattern_vector(17, 5);

    std::vector<float> engine_output(2);
    std::vector<float> neon_output(2);
    tiny_llm::matmul(engine_output, weights, input);
    tiny_llm::bench::matmul_neon(neon_output, weights, input);

    for (std::size_t row = 0; row < 2; row++) {
        EXPECT_NEAR(neon_output[row], engine_output[row], tolerance) << "row " << row;
    }
}

/** @brief An output of the wrong size is a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, MatmulNeonRejectsWrongOutputSize) {
    const std::vector<float> weight_values(2 * 17, 1.0F);
    const tiny_llm::Tensor weights{weight_values, {2, 17}};
    const std::vector<float> input(17, 1.0F);
    std::vector<float> output(3);

    EXPECT_DEATH(tiny_llm::bench::matmul_neon(output, weights, input),
                 "output has 3 values, weights has 2 rows");
}

/** @brief No iteration: 4 lanes of 1 + 2 + ... + 16 = 136 each, 4 * 136 = 544. */
TEST(BenchKernels, FmaChainNeon16ZeroIterationsReturnsSumOfStarts) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_neon_16(0), 544.0F, tolerance);
}

/** @brief One iteration: each value v becomes 0.5 v + 0.25, so 4 * (68 + 16 * 0.25) = 288. */
TEST(BenchKernels, FmaChainNeon16OneIterationByHand) {
    EXPECT_NEAR(tiny_llm::bench::fma_chain_neon_16(1), 288.0F, tolerance);
}

/**
 * @brief The toy of step 6: 10 rows of 17, so with 4 threads the split is 3, 3, 2, 2. Each row
 *        is summed by one thread in matmul_neon's order: the outputs are equal, bit for bit.
 */
TEST(BenchKernels, MatmulParallelMatchesMatmulNeonOnTenRows) {
    const std::vector<float> weight_values = pattern_vector(10 * 17, 7);
    const tiny_llm::Tensor weights{weight_values, {10, 17}};
    const std::vector<float> input = pattern_vector(17, 5);

    std::vector<float> neon_output(10);
    std::vector<float> parallel_output(10);
    tiny_llm::bench::matmul_neon(neon_output, weights, input);
    tiny_llm::bench::matmul_parallel(parallel_output, weights, input);

    // EXPECT_EQ, not EXPECT_NEAR: same rows, same order of the sums, so the same bits.
    for (std::size_t row = 0; row < 10; row++) {
        EXPECT_EQ(parallel_output[row], neon_output[row]) << "row " << row;
    }
}

/** @brief The size of the bench: 2048 × 2048, with the default thread count. */
TEST(BenchKernels, MatmulParallelMatchesMatmulNeonAt2048) {
    constexpr std::size_t size = 2048;
    const std::vector<float> weight_values = pattern_vector(size * size, 17);
    const tiny_llm::Tensor weights{weight_values, {size, size}};
    const std::vector<float> input = pattern_vector(size, 13);

    std::vector<float> neon_output(size);
    std::vector<float> parallel_output(size);
    tiny_llm::bench::matmul_neon(neon_output, weights, input);
    tiny_llm::bench::matmul_parallel(parallel_output, weights, input);

    for (std::size_t row = 0; row < size; row++) {
        EXPECT_EQ(parallel_output[row], neon_output[row]) << "row " << row;
    }
}

/** @brief An output of the wrong size is a bug in the caller: the check aborts. */
TEST(BenchKernelsDeathTest, MatmulParallelRejectsWrongOutputSize) {
    const std::vector<float> weight_values(2 * 17, 1.0F);
    const tiny_llm::Tensor weights{weight_values, {2, 17}};
    const std::vector<float> input(17, 1.0F);
    std::vector<float> output(3);

    EXPECT_DEATH(tiny_llm::bench::matmul_parallel(output, weights, input),
                 "output has 3 values, weights has 2 rows");
}
#endif // defined(__ARM_NEON)
