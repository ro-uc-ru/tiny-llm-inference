#include <tiny_llm/check.hpp>
#include <tiny_llm/kernels.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <span>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace tiny_llm {
namespace {

/**
 * @brief The SiLU activation (also called swish): `value * sigmoid(value)`.
 *
 * Internal to this file: the unnamed namespace gives it internal linkage, like `static` in C,
 * so it cannot clash with another `silu` elsewhere in the program.
 *
 * @param value Any finite float.
 * @return `value / (1 + e^-value)`.
 */
float silu(float value) {
  return value / (1.0f + std::exp(-value));
}

} // namespace

void add_in_place(std::span<float> accumulator, std::span<const float> addend) {
  TINY_LLM_CHECK(
      accumulator.size() == addend.size(),
      std::format("accumulator has {} values, addend has {}", accumulator.size(), addend.size()));
  for (std::size_t index = 0; index < accumulator.size(); index++) {
    accumulator[index] += addend[index];
  }
}

void swiglu(std::span<float> hidden, std::span<const float> gate) {
  TINY_LLM_CHECK(hidden.size() == gate.size(),
                 std::format("hidden has {} values, gate has {}", hidden.size(), gate.size()));
  for (std::size_t index = 0; index < hidden.size(); index++) {
    hidden[index] = silu(hidden[index]) * gate[index];
  }
}

void rmsnorm(std::span<float> output, std::span<const float> input, std::span<const float> weight) {
  TINY_LLM_CHECK(!input.empty(), "input is empty: the mean would divide by zero");
  TINY_LLM_CHECK(output.size() == input.size() && weight.size() == input.size(),
                 std::format("output has {} values, input has {}, weight has {}", output.size(),
                             input.size(), weight.size()));

  float sum_of_squares = 0.0f;
  for (auto value : input) {
    sum_of_squares += value * value;
  }
  // Epsilon goes inside the root, after the mean, so the root is never zero.
  const float root_mean_square =
      std::sqrt(sum_of_squares / static_cast<float>(input.size()) + rmsnorm_epsilon);
  // One division here, then a multiplication per element instead of a division.
  const float inverse_root_mean_square = 1.0f / root_mean_square;

  for (std::size_t index = 0; index < output.size(); index++) {
    output[index] = weight[index] * input[index] * inverse_root_mean_square;
  }
}

void matmul(std::span<float> output, const Tensor& weights, std::span<const float> input) {
  TINY_LLM_CHECK(
      output.size() == weights.rows(),
      std::format("output has {} values, weights has {} rows", output.size(), weights.rows()));
  TINY_LLM_CHECK(
      input.size() == weights.columns(),
      std::format("input has {} values, weights has {} columns", input.size(), weights.columns()));

  // One dot product per row: the row of weights against the whole input.
  for (std::size_t row_index = 0; row_index < weights.rows(); row_index++) {
    const std::span<const float> row = weights.row(row_index);
    float sum = 0.0f;
    for (std::size_t column_index = 0; column_index < input.size(); column_index++) {
      sum += row[column_index] * input[column_index];
    }
    output[row_index] = sum;
  }
}

void dispatch_matmul(MatmulVersion version, std::span<float> output, const Tensor& weights,
                     std::span<const float> input) {
  // One case per value and no default: if a version is added, -Wswitch points here.
  // No size checks: the function each case calls makes them.
  switch (version) {
    case MatmulVersion::baseline:
      matmul(output, weights, input);
      return;
    #if defined(__ARM_NEON)
    case MatmulVersion::neon:
      matmul_neon(output, weights, input);
      return;
    case MatmulVersion::parallel:
      matmul_parallel(output, weights, input);
      return;
    #else
    // Both cases stay written, or -Wswitch would stop the build here. parse_matmul_version
    // rejects them on this CPU, so getting here is a bug. The first label falls into the second
    // on purpose: nothing between them.
    case MatmulVersion::neon:
    case MatmulVersion::parallel:
      TINY_LLM_CHECK(false, "this matmul version needs NEON");
      return;
    #endif
  }
}

void softmax(std::span<float> values) {
  TINY_LLM_CHECK(!values.empty(), "values is empty, softmax makes no sense when there is no value");
  const float max_value = *std::max_element(values.begin(), values.end());

  // Each exponential is computed once and stored in place; the second loop only divides.
  float exponential_sum = 0.0f;
  for (auto& value : values) {
    value = std::exp(value - max_value);
    exponential_sum += value;
  }
  for (auto& value : values) {
    value /= exponential_sum;
  }
}

void rotate_rope(std::span<float> vector, std::size_t position, std::size_t head_size) {
  TINY_LLM_CHECK(head_size > 0 && head_size % 2 == 0,
                 std::format("head size must be even and positive, got {}", head_size));
  TINY_LLM_CHECK(vector.size() % head_size == 0,
                 std::format("vector has {} values, not a whole number of heads of {}",
                             vector.size(), head_size));

  const std::size_t head_count = vector.size() / head_size;
  const float position_as_float = static_cast<float>(position);
  const float head_size_as_float = static_cast<float>(head_size);

  for (std::size_t head_index = 0; head_index < head_count; head_index++) {
    const std::size_t head_start = head_index * head_size;
    for (std::size_t pair_index = 0; pair_index < head_size / 2; pair_index++) {
      // theta depends on the pair inside the head, not on its place in the vector.
      const float exponent = -2.0f * static_cast<float>(pair_index) / head_size_as_float;
      const float theta = std::pow(10000.0f, exponent);
      const float angle = position_as_float * theta;
      const float cosine = std::cos(angle);
      const float sine = std::sin(angle);

      // Read both values before writing: the second one needs the first unrotated.
      const std::size_t even_index = head_start + 2 * pair_index;
      const std::size_t odd_index = even_index + 1;
      const float even_value = vector[even_index];
      const float odd_value = vector[odd_index];
      vector[even_index] = even_value * cosine - odd_value * sine;
      vector[odd_index] = even_value * sine + odd_value * cosine;
    }
  }
}

void attend(std::span<float> output, std::span<const float> query, std::span<const float> keys,
            std::span<const float> values, std::span<float> scores, std::size_t position_count,
            std::size_t kv_stride) {
  const std::size_t head_size = query.size();
  TINY_LLM_CHECK(position_count > 0, "position_count is 0: there is nothing to attend to");
  TINY_LLM_CHECK(output.size() == head_size,
                 std::format("output has {} values, query has {}", output.size(), head_size));
  TINY_LLM_CHECK(head_size <= kv_stride,
                 std::format("kv_stride {} is shorter than one head of {}", kv_stride, head_size));
  TINY_LLM_CHECK(scores.size() >= position_count,
                 std::format("scores has {} values, {} positions need one each", scores.size(),
                             position_count));
  // The last position needs only one head, not a whole stride.
  const std::size_t floats_needed = (position_count - 1) * kv_stride + head_size;
  TINY_LLM_CHECK(keys.size() >= floats_needed && values.size() >= floats_needed,
                 std::format("keys has {} and values {} floats, {} positions need {}", keys.size(),
                             values.size(), position_count, floats_needed));

  // Only the first position_count scores belong to this call; the rest of the buffer is
  // left as it is and must not enter the softmax.
  const std::span<float> used_scores = scores.subspan(0, position_count);
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_size));

  // 1. One score per position: the query against the key of that position.
  for (std::size_t position = 0; position < position_count; position++) {
    const std::span<const float> key = keys.subspan(position * kv_stride, head_size);
    float dot_product = 0.0f;
    for (std::size_t index = 0; index < head_size; index++) {
      dot_product += query[index] * key[index];
    }
    used_scores[position] = dot_product * scale;
  }

  // 2. Scores into weights that add up to 1.
  softmax(used_scores);

  // 3. The output is the mix of the values, each one weighted by its position's score.
  for (auto& value : output) {
    value = 0.0f;
  }
  for (std::size_t position = 0; position < position_count; position++) {
    const std::span<const float> value = values.subspan(position * kv_stride, head_size);
    for (std::size_t index = 0; index < head_size; index++) {
      output[index] += used_scores[position] * value[index];
    }
  }
}

#if defined(__ARM_NEON)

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
    accumulator_0 =
        vfmaq_f32(accumulator_0, vld1q_f32(left_values + index), vld1q_f32(right_values + index));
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
  TINY_LLM_CHECK(
      input.size() == weights.columns(),
      std::format("input has {} values, weights has {} columns", input.size(), weights.columns()));

  // One dot product per row, as in the engine; only the inner loop changes.
  for (std::size_t row = 0; row < weights.rows(); row++) {
    output[row] = dot_neon(weights.row(row), input);
  }
}

void matmul_parallel(std::span<float> output, const Tensor& weights, std::span<const float> input) {
  // The same contract and messages as matmul_neon, checked before the parallel region.
  TINY_LLM_CHECK(
      output.size() == weights.rows(),
      std::format("output has {} values, weights has {} rows", output.size(), weights.rows()));
  TINY_LLM_CHECK(
      input.size() == weights.columns(),
      std::format("input has {} values, weights has {} columns", input.size(), weights.columns()));

  // Each row is one dot_neon, written by one thread: no two threads touch the same output.
#pragma omp parallel for
  for (std::size_t row = 0; row < weights.rows(); row++) {
    output[row] = dot_neon(weights.row(row), input);
  }
}

#endif // defined(__ARM_NEON)

} // namespace tiny_llm
