#include <tiny_llm/check.hpp>

#include <array>
#include <bench/kernels.hpp>
#include <cstddef>
#include <format>
#include <span>
#include <string_view>
#include <vector>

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
namespace {
/**
 * @brief Aborts unless `matrix` holds exactly `size * size` floats.
 *
 * @param matrix The span to check.
 * @param name Its parameter name, for the message.
 * @param size The number of rows and columns it should have.
 */
void check_square(std::span<const float> matrix, std::string_view name, std::size_t size) {
    TINY_LLM_CHECK(matrix.size() == size * size,
                   std::format("{} has {} values, a {} x {} matrix needs {}", name, matrix.size(),
                               size, size, size * size));
}
} // namespace

void matmul_naive(std::span<float> result, std::span<const float> left,
                  std::span<const float> right, std::size_t size) {
    check_square(result, "result", size);
    check_square(left, "left", size);
    check_square(right, "right", size);

    for (std::size_t row = 0; row < size; row++) {
        for (std::size_t column = 0; column < size; column++) {
            // The whole dot product of row `row` of left and column `column` of right. The
            // inner loop jumps `size` floats in right on every turn.
            float sum = 0.0F;
            for (std::size_t inner = 0; inner < size; inner++) {
                sum += left[row * size + inner] * right[inner * size + column];
            }
            result[row * size + column] = sum;
        }
    }
}

void matmul_ikj(std::span<float> result, std::span<const float> left,
                std::span<const float> right, std::size_t size) {
    check_square(result, "result", size);
    check_square(left, "left", size);
    check_square(right, "right", size);

    // The loops below accumulate with +=, and the bench calls this 10 times in a row.
    for (float& value : result) {
        value = 0.0F;
    }

    for (std::size_t row = 0; row < size; row++) {
        for (std::size_t inner = 0; inner < size; inner++) {
            // Read once, used for the whole row: the inner loop only walks contiguous floats.
            const float left_value = left[row * size + inner];
            for (std::size_t column = 0; column < size; column++) {
                result[row * size + column] += left_value * right[inner * size + column];
            }
        }
    }
}

std::vector<float> pattern_matrix(std::size_t size, std::size_t period) {
    TINY_LLM_CHECK(period != 0, "period must be at least 1");
    std::vector<float> pattern(size * size);
    for (std::size_t index = 0; index < size * size; index++) {
        pattern[index] = static_cast<float>(index % period) / static_cast<float>(period) - 0.5F;
    }
    return pattern;
}
} // namespace tiny_llm::bench
