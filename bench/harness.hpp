#pragma once

#include <cstddef>
#include <functional>

namespace tiny_llm::bench {

/**
 * @brief Calls `work` `repetitions` times and returns the mean time of one call, in seconds.
 *
 * The mean, not the minimum: the noise of a single call is spread over all of them. The
 * caller should touch its arrays before measuring (for example, by building them with
 * `std::vector(n, value)`), so that no call pays the first page faults.
 *
 * `work` is a `std::function<void()>`: anything that can be called with no arguments, such
 * as a lambda that captures the arrays it works on. The harness does not know what it
 * measures. Whoever passes `work` must use its result afterwards, or the compiler may
 * delete the work being measured.
 *
 * @param work The code to measure.
 * @param repetitions How many times to call it; at least 1.
 * @return The mean time of one call, in seconds.
 */
[[nodiscard]] double mean_seconds(const std::function<void()>& work, std::size_t repetitions);

} // namespace tiny_llm::bench
