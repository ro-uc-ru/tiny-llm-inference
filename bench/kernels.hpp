#pragma once

#include <tiny_llm/tensor.hpp>

#include <cstddef>
#include <span>
#include <vector>

namespace tiny_llm::bench {

/**
 * @brief STREAM triad: output[index] = first[index] + scale * second[index].
 *
 * Reads two floats and writes one per element: 12 bytes, the count used to turn the time
 * into GB/s. The three spans must have the same size (checked).
 * The elements are split among OpenMP threads (OMP_NUM_THREADS); each thread writes its own
 * block of `output`.
 *
 * @param output Where the result is written.
 * @param first The array that is added as is.
 * @param second The array that is scaled.
 * @param scale The factor applied to `second`.
 */
void triad(std::span<float> output, std::span<const float> first, std::span<const float> second,
           float scale);

/**
 * @brief Runs `iteration_count` dependent FMAs on one accumulator, in registers only.
 *
 * Each iteration does accumulator = accumulator * factor + addend: one FMA, 2 FLOP. Every FMA
 * waits for the one before, so the time measures the FMA latency.
 *
 * @param iteration_count How many FMAs the chain runs.
 * @return The final accumulator, so that the compiler cannot delete the loop.
 */
[[nodiscard]] float fma_chain_1(std::size_t iteration_count);

/**
 * @brief The same as fma_chain_1 with 2 independent accumulators, summed at the end.
 *
 * @param iteration_count How many FMAs each accumulator runs.
 * @return The sum of the final accumulators.
 */
[[nodiscard]] float fma_chain_2(std::size_t iteration_count);

/**
 * @brief The same as fma_chain_1 with 4 independent accumulators, summed at the end.
 *
 * @param iteration_count How many FMAs each accumulator runs.
 * @return The sum of the final accumulators.
 */
[[nodiscard]] float fma_chain_4(std::size_t iteration_count);

/**
 * @brief The same as fma_chain_1 with 8 independent accumulators, summed at the end.
 *
 * @param iteration_count How many FMAs each accumulator runs.
 * @return The sum of the final accumulators.
 */
[[nodiscard]] float fma_chain_8(std::size_t iteration_count);

/**
 * @brief The same as fma_chain_1 with 16 independent accumulators, summed at the end.
 *
 * @param iteration_count How many FMAs each accumulator runs.
 * @return The sum of the final accumulators.
 */
[[nodiscard]] float fma_chain_16(std::size_t iteration_count);

/**
 * @brief result = left · right, loops in ijk order. The reference for every other version.
 *
 * Square matrices, row-major: element (row, column) is at `row * size + column`. Each
 * result element is summed whole in the inner loop. The three spans must hold
 * `size * size` floats (checked).
 *
 * @param result Where the product is written; whatever it held is overwritten.
 * @param left The left matrix.
 * @param right The right matrix.
 * @param size The number of rows and columns of every matrix.
 */
void matmul_naive(std::span<float> result, std::span<const float> left,
                  std::span<const float> right, std::size_t size);

/**
 * @brief The same product, loops in ikj order: the inner loop walks rows of right and result.
 *
 * Sets result to zero first, then accumulates left[row, inner] * row `inner` of right into
 * row `row` of result. The three spans must hold `size * size` floats (checked).
 *
 * @param result Where the product is written; whatever it held is overwritten.
 * @param left The left matrix.
 * @param right The right matrix.
 * @param size The number of rows and columns of every matrix.
 */
void matmul_ikj(std::span<float> result, std::span<const float> left, std::span<const float> right,
                std::size_t size);

/**
 * @brief A size × size matrix with value[index] = (index % period) / period - 0.5.
 *
 * Deterministic inputs for the tests and the bench: signed, nonzero on average, and different
 * for two different periods.
 *
 * @param size The number of rows and columns.
 * @param period How many values the pattern takes before it repeats; at least 1.
 * @return The `size * size` values, row after row.
 */
[[nodiscard]] std::vector<float> pattern_matrix(std::size_t size, std::size_t period);

// NEON exists only on ARM. The Linux CI runs on x86, where <arm_neon.h> does not exist, so
// everything that uses it is compiled only when the compiler targets ARM.
#if defined(__ARM_NEON)

/**
 * @brief Dot product of `left` and `right` with NEON, one accumulator of 4 lanes.
 *
 * The first contact with the intrinsics: 4 floats per FMA, but every FMA waits for the one
 * before, the same chain as fma_chain_1. The last `size % 4` elements, the tail, are added
 * one by one. The two spans must have the same size (checked).
 *
 * @param left The first vector.
 * @param right The second vector.
 * @return The sum of left[index] * right[index].
 */
[[nodiscard]] float dot_neon_1(std::span<const float> left, std::span<const float> right);

/**
 * @brief Dot product with NEON, 4 independent accumulators of 4 lanes: 16 floats per turn.
 *
 * The accumulators are added together at the end, then their lanes; the last `size % 16`
 * elements are added one by one. The two spans must have the same size (checked).
 *
 * @param left The first vector.
 * @param right The second vector.
 * @return The sum of left[index] * right[index], in a different order than a plain loop.
 */
[[nodiscard]] float dot_neon(std::span<const float> left, std::span<const float> right);

/**
 * @brief output[row] = dot_neon(weights.row(row), input), for every row of weights.
 *
 * The same contract as tiny_llm::matmul: output has weights.rows() values and input has
 * weights.columns() (both checked).
 *
 * @param output Where the result is written, one value per row.
 * @param weights The matrix, a view of rows × columns floats.
 * @param input The vector, one value per column.
 */
void matmul_neon(std::span<float> output, const Tensor& weights, std::span<const float> input);

/**
 * @brief fma_chain_16 with NEON: 16 independent accumulators of 4 lanes, summed at the end.
 *
 * Every lane starts at its accumulator's number (1 to 16) and runs the same FMA as the scalar
 * chains. Each iteration runs 16 vfmaq_f32: 16 × 4 FMA, 128 FLOP. It measures the compute
 * ceiling of one core with NEON, the one the roofline draws.
 *
 * @param iteration_count How many vfmaq_f32 each accumulator runs.
 * @return The sum of every lane of every accumulator.
 */
[[nodiscard]] float fma_chain_neon_16(std::size_t iteration_count);

/**
 * @brief matmul_neon with the rows split among OpenMP threads.
 *
 * Each row is computed by one thread, in the same order as matmul_neon, so the output is the
 * same bit for bit whatever the thread count (OMP_NUM_THREADS). Same contract as matmul_neon
 * (checked).
 *
 * @param output Where the result is written, one value per row.
 * @param weights The matrix, a view of rows × columns floats.
 * @param input The vector, one value per column.
 */
void matmul_parallel(std::span<float> output, const Tensor& weights, std::span<const float> input);

#endif // defined(__ARM_NEON)

} // namespace tiny_llm::bench
