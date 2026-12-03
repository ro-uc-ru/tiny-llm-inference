#pragma once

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

} // namespace tiny_llm::bench
