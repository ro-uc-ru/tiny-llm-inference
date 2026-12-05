#pragma once

#include <cstddef>
#include <span>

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

} // namespace tiny_llm::bench
