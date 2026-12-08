#include <tiny_llm/check.hpp>

#include <array>
#include <bench/kernels.hpp>
#include <cstddef>
#include <format>
#include <span>
#include <string_view>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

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
#pragma omp parallel for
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

void matmul_ikj(std::span<float> result, std::span<const float> left, std::span<const float> right,
                std::size_t size) {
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
#if defined(__ARM_NEON)

float dot_neon_1(std::span<const float> left, std::span<const float> right) {
    TINY_LLM_CHECK(left.size() == right.size(),
                   std::format("left has {} values, right has {}", left.size(), right.size()));

    // Intrinsics take raw pointers: from here on, staying inside the spans is my job.
    const float* const left_values = left.data();
    const float* const right_values = right.data();
    const std::size_t size = left.size();

    // 4 lanes, all 0.0.
    float32x4_t accumulator = vdupq_n_f32(0.0F);

    // Whole groups of 4. `index + 4 <= size`, not `index < size`: the last load reads
    // elements index .. index + 3, and all four must exist.
    std::size_t index = 0;
    for (; index + 4 <= size; index += 4) {
        const float32x4_t left_lanes = vld1q_f32(left_values + index);
        const float32x4_t right_lanes = vld1q_f32(right_values + index);
        // accumulator[lane] += left_lanes[lane] * right_lanes[lane], one fmla.4s.
        accumulator = vfmaq_f32(accumulator, left_lanes, right_lanes);
    }

    // The 4 lanes into one float.
    float sum = vaddvq_f32(accumulator);

    // The tail: the 0 to 3 elements the groups of 4 left behind.
    for (; index < size; index++) {
        sum += left_values[index] * right_values[index];
    }
    return sum;
}

float dot_neon(std::span<const float> left, std::span<const float> right) {
    TINY_LLM_CHECK(left.size() == right.size(),
                   std::format("left has {} values, right has {}", left.size(), right.size()));

    const float* const left_values = left.data();
    const float* const right_values = right.data();
    const std::size_t size = left.size();

    // 4 independent chains: no vfmaq_f32 of a turn waits for another of the same turn.
    float32x4_t accumulator_0 = vdupq_n_f32(0.0F);
    float32x4_t accumulator_1 = vdupq_n_f32(0.0F);
    float32x4_t accumulator_2 = vdupq_n_f32(0.0F);
    float32x4_t accumulator_3 = vdupq_n_f32(0.0F);

    // Whole turns of 16: the last load of a turn reads index + 12 .. index + 15.
    std::size_t index = 0;
    for (; index + 16 <= size; index += 16) {
        // Accumulator a takes elements index + 4a .. index + 4a + 3.
        accumulator_0 = vfmaq_f32(accumulator_0, vld1q_f32(left_values + index),
                                  vld1q_f32(right_values + index));
        accumulator_1 = vfmaq_f32(accumulator_1, vld1q_f32(left_values + index + 4),
                                  vld1q_f32(right_values + index + 4));
        accumulator_2 = vfmaq_f32(accumulator_2, vld1q_f32(left_values + index + 8),
                                  vld1q_f32(right_values + index + 8));
        accumulator_3 = vfmaq_f32(accumulator_3, vld1q_f32(left_values + index + 12),
                                  vld1q_f32(right_values + index + 12));
    }

    // The 4 accumulators into one, in pairs: (0 + 1) + (2 + 3), lane by lane.
    const float32x4_t accumulator_01 = vaddq_f32(accumulator_0, accumulator_1);
    const float32x4_t accumulator_23 = vaddq_f32(accumulator_2, accumulator_3);
    float sum = vaddvq_f32(vaddq_f32(accumulator_01, accumulator_23));

    // The tail: the 0 to 15 elements the turns of 16 left behind.
    for (; index < size; index++) {
        sum += left_values[index] * right_values[index];
    }
    return sum;
}

void matmul_neon(std::span<float> output, const Tensor& weights, std::span<const float> input) {
    // The same contract and messages as tiny_llm::matmul.
    TINY_LLM_CHECK(
        output.size() == weights.rows(),
        std::format("output has {} values, weights has {} rows", output.size(), weights.rows()));
    TINY_LLM_CHECK(input.size() == weights.columns(),
                   std::format("input has {} values, weights has {} columns", input.size(),
                               weights.columns()));

    // One dot product per row, as in the engine; only the inner loop changes.
    for (std::size_t row = 0; row < weights.rows(); row++) {
        output[row] = dot_neon(weights.row(row), input);
    }
}

float fma_chain_neon_16(std::size_t iteration_count) {
    constexpr std::size_t accumulator_count = 16;
    std::array<float32x4_t, accumulator_count> accumulators{};
    for (std::size_t index = 0; index < accumulators.size(); index++) {
        accumulators[index] = vdupq_n_f32(static_cast<float>(index + 1));
    }

    // The same factor and addend in the 4 lanes.
    const float32x4_t factor = vdupq_n_f32(fma_factor);
    const float32x4_t addend = vdupq_n_f32(fma_addend);
    for (std::size_t iteration = 0; iteration < iteration_count; iteration++) {
        for (std::size_t index = 0; index < accumulators.size(); index++) {
            // vfmaq_f32(a, b, c) = a + b * c: addend + accumulator * factor, as in fma_chain_16.
            accumulators[index] = vfmaq_f32(addend, accumulators[index], factor);
        }
    }

    float total = 0.0F;
    for (const float32x4_t value : accumulators) {
        total += vaddvq_f32(value);
    }
    return total;
}

void matmul_parallel(std::span<float> output, const Tensor& weights, std::span<const float> input) {
    // The same contract and messages as matmul_neon, checked before the parallel region.
    TINY_LLM_CHECK(
        output.size() == weights.rows(),
        std::format("output has {} values, weights has {} rows", output.size(), weights.rows()));
    TINY_LLM_CHECK(input.size() == weights.columns(),
                   std::format("input has {} values, weights has {} columns", input.size(),
                               weights.columns()));

    // Each row is one dot_neon, written by one thread: no two threads touch the same output.
#pragma omp parallel for
    for (std::size_t row = 0; row < weights.rows(); row++) {
        output[row] = dot_neon(weights.row(row), input);
    }
}

#endif // defined(__ARM_NEON)
} // namespace tiny_llm::bench
