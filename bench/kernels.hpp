#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace tiny_llm::bench {

/**
 * @brief STREAM triad: output[index] = first[index] + scale * second[index].
 *
 * Reads two floats and writes one per element: 12 bytes, the count used to turn the time
 * into GB/s. The three spans must have the same size (checked).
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
void matmul_ikj(std::span<float> result, std::span<const float> left,
                std::span<const float> right, std::size_t size);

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

} // namespace tiny_llm::bench
