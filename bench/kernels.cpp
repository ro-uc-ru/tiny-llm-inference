#include <tiny_llm/check.hpp>

#include <array>
#include <bench/kernels.hpp>
#include <cstddef>
#include <format>

namespace {
/** Multiplies every accumulator on each iteration of the FMA chains. */
constexpr float fma_factor = 0.5F;
/**
 * Added after the multiplication. The chains converge to the fixed point
 * fma_addend / (1 - fma_factor) = 0.5, which no accumulator may start at: the compiler would see
 * that its value never changes and delete its chain.
 */
constexpr float fma_addend = 0.25F;
} // namespace

namespace tiny_llm::bench {
void triad(std::span<float> output, std::span<const float> first, std::span<const float> second,
           float scale) {
    TINY_LLM_CHECK(output.size() == first.size(),
                   std::format("output with size {} must be the same size as first with size {}",
                               output.size(), first.size()));
    TINY_LLM_CHECK(output.size() == second.size(),
                   std::format("output with size {} must be the same size as second with size {}",
                               output.size(), second.size()));

    for (std::size_t value = 0; value < output.size(); value++) {
        output[value] = first[value] + scale * second[value];
    }
}

float fma_chain_1(std::size_t iteration_count) {
    // Starts at 1, away from the fixed point 0.5.
    float accumulator = 1.0F;
    for (std::size_t iteration = 0; iteration < iteration_count; iteration++) {
        // One expression, so clang fuses the multiply and the add into one fmadd.
        accumulator = accumulator * fma_factor + fma_addend;
    }
    return accumulator;
}

float fma_chain_2(std::size_t iteration_count) {
    constexpr std::size_t accumulator_count = 2;
    std::array<float, accumulator_count> accumulators{};

    // Fill the box first: accumulator number index starts at index + 1, away from 0.5.
    for (std::size_t index = 0; index < accumulators.size(); index++) {
        accumulators[index] = static_cast<float>(index + 1);
    }

    // Iterations outside, accumulators inside: each iteration advances every chain by one FMA,
    // so the chains are in flight at the same time.
    for (std::size_t iteration = 0; iteration < iteration_count; iteration++) {
        for (std::size_t index = 0; index < accumulators.size(); index++) {
            accumulators[index] = accumulators[index] * fma_factor + fma_addend;
        }
    }

    float total = 0.0F;
    for (auto value : accumulators) {
        total += value;
    }
    return total;
}
float fma_chain_4(std::size_t iteration_count) {
    constexpr std::size_t accumulator_count = 4;
    std::array<float, accumulator_count> accumulators{};

    for (std::size_t index = 0; index < accumulators.size(); index++) {
        accumulators[index] = static_cast<float>(index + 1);
    }

    for (std::size_t iteration = 0; iteration < iteration_count; iteration++) {
        for (std::size_t index = 0; index < accumulators.size(); index++) {
            accumulators[index] = accumulators[index] * fma_factor + fma_addend;
        }
    }

    float total = 0.0F;
    for (auto value : accumulators) {
        total += value;
    }
    return total;
}

float fma_chain_8(std::size_t iteration_count) {
    constexpr std::size_t accumulator_count = 8;
    std::array<float, accumulator_count> accumulators{};

    for (std::size_t index = 0; index < accumulators.size(); index++) {
        accumulators[index] = static_cast<float>(index + 1);
    }

    for (std::size_t iteration = 0; iteration < iteration_count; iteration++) {
        for (std::size_t index = 0; index < accumulators.size(); index++) {
            accumulators[index] = accumulators[index] * fma_factor + fma_addend;
        }
    }

    float total = 0.0F;
    for (auto value : accumulators) {
        total += value;
    }
    return total;
}

float fma_chain_16(std::size_t iteration_count) {
    constexpr std::size_t accumulator_count = 16;
    std::array<float, accumulator_count> accumulators{};

    for (std::size_t index = 0; index < accumulators.size(); index++) {
        accumulators[index] = static_cast<float>(index + 1);
    }

    for (std::size_t iteration = 0; iteration < iteration_count; iteration++) {
        for (std::size_t index = 0; index < accumulators.size(); index++) {
            accumulators[index] = accumulators[index] * fma_factor + fma_addend;
        }
    }

    float total = 0.0F;
    for (auto value : accumulators) {
        total += value;
    }
    return total;
}
} // namespace tiny_llm::bench
