#include <tiny_llm/check.hpp>
#include <tiny_llm/quantized.hpp>

#include <cstddef>
#include <cstdint>
#include <format>
#include <span>

// vdotq_s32 is not basic NEON: it needs the dotprod extension (ARMv8.2). Apple Silicon has it;
// gcc on Linux ARM targets ARMv8.0 by default, which does not.
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace tiny_llm {

QuantizedWeights quantize_weights(const Weights& weights) {
  const std::size_t layer_count = weights.query_projection.size();
  QuantizedWeights quantized;
  quantized.query_projection.reserve(layer_count);
  quantized.key_projection.reserve(layer_count);
  quantized.value_projection.reserve(layer_count);
  quantized.attention_output.reserve(layer_count);
  quantized.feed_forward_hidden.reserve(layer_count);
  quantized.feed_forward_output.reserve(layer_count);
  quantized.feed_forward_gate.reserve(layer_count);

  for (std::size_t layer = 0; layer < layer_count; layer++) {
    quantized.query_projection.push_back(quantize<64>(weights.query_projection[layer]));
    quantized.key_projection.push_back(quantize<64>(weights.key_projection[layer]));
    quantized.value_projection.push_back(quantize<64>(weights.value_projection[layer]));
    quantized.attention_output.push_back(quantize<64>(weights.attention_output[layer]));
    quantized.feed_forward_hidden.push_back(quantize<64>(weights.feed_forward_hidden[layer]));
    quantized.feed_forward_output.push_back(quantize<64>(weights.feed_forward_output[layer]));
    quantized.feed_forward_gate.push_back(quantize<64>(weights.feed_forward_gate[layer]));
  }
  // A copy of its own even when it shares data with the embedding (stories110M).
  quantized.classifier = quantize<64>(weights.classifier);
  return quantized;
}

void dispatch_matmul(MatmulVersion version, std::span<float> output, const Int8Tensor& weights,
                     const Int8Tensor& activation) {
  // One case per value and no default, as the fp32 dispatch_matmul: -Wswitch watches it.
  switch (version) {
    case MatmulVersion::baseline:
      matmul(output, weights, activation);
      return;
    #if defined(__ARM_FEATURE_DOTPROD)
    case MatmulVersion::neon:
      matmul_int8_neon(output, weights, activation);
      return;
    case MatmulVersion::parallel:
      matmul_int8_parallel(output, weights, activation);
      return;
    #else
    // parse_options rejects -q int8 with neon or parallel without dotprod: getting here is a bug.
    case MatmulVersion::neon:
    case MatmulVersion::parallel:
      TINY_LLM_CHECK(false, "this matmul version needs dotprod");
      return;
    #endif
  }
}

#if defined(__ARM_FEATURE_DOTPROD)

std::int32_t dot_int8(std::span<const std::int8_t> left, std::span<const std::int8_t> right) {
  TINY_LLM_CHECK(left.size() == right.size(),
                 std::format("left has {} values, right has {}", left.size(), right.size()));
  TINY_LLM_CHECK(left.size() % 16 == 0,
                 std::format("{} values are not a whole number of turns of 16", left.size()));

  const std::int8_t* const left_values = left.data();
  const std::int8_t* const right_values = right.data();

  // Each vdotq_s32 adds 16 products: 4 per lane, lane l takes elements 4l .. 4l + 3.
  int32x4_t accumulator = vdupq_n_s32(0);
  for (std::size_t index = 0; index < left.size(); index += 16) {
    accumulator =
        vdotq_s32(accumulator, vld1q_s8(left_values + index), vld1q_s8(right_values + index));
  }
  // The 4 lanes into one int32. Exact: integers, no rounding.
  return vaddvq_s32(accumulator);
}

namespace {

/** @brief The size checks of the template matmul, before any row is computed. */
void check_int8_matmul(std::span<float> output, const Int8Tensor& weights,
                       const Int8Tensor& activation) {
  TINY_LLM_CHECK(activation.rows == 1,
                 std::format("activation has {} rows, it must have 1", activation.rows));
  TINY_LLM_CHECK(activation.columns == weights.columns,
                 std::format("activation has {} columns, weights have {}", activation.columns,
                             weights.columns));
  TINY_LLM_CHECK(
      output.size() == weights.rows,
      std::format("output has {} values, weights have {} rows", output.size(), weights.rows));
  TINY_LLM_CHECK(weights.columns % 64 == 0,
                 std::format("{} columns are not a whole number of groups of 64", weights.columns));
  TINY_LLM_CHECK(weights.values.size() == weights.rows * weights.columns &&
                     weights.scales.size() == weights.rows * weights.columns / 64,
                 "weights: values or scales do not match rows, columns and group size");
  TINY_LLM_CHECK(activation.values.size() == activation.columns &&
                     activation.scales.size() == activation.columns / 64,
                 "activation: values or scales do not match columns and group size");
}

/**
 * @brief One output row: the template matmul's row, with dot_int8 for each group.
 *
 * Same order of sums as the template, so the result is the same, bit for bit.
 */
float int8_row(const Int8Tensor& weights, const Int8Tensor& activation, std::size_t row) {
  constexpr std::size_t group_size = 64;
  const std::size_t groups_per_row = weights.columns / group_size;
  const std::size_t row_start = row * weights.columns;
  const std::span<const std::int8_t> weight_values{weights.values};
  const std::span<const std::int8_t> activation_values{activation.values};

  float row_sum = 0.0F;
  for (std::size_t group = 0; group < groups_per_row; group++) {
    const std::size_t group_start = group * group_size;
    const std::int32_t group_sum =
        dot_int8(weight_values.subspan(row_start + group_start, group_size),
                 activation_values.subspan(group_start, group_size));
    const float weight_scale = weights.scales[row * groups_per_row + group];
    const float activation_scale = activation.scales[group];
    row_sum += static_cast<float>(group_sum) * weight_scale * activation_scale;
  }
  return row_sum;
}

} // namespace

void matmul_int8_neon(std::span<float> output, const Int8Tensor& weights,
                      const Int8Tensor& activation) {
  check_int8_matmul(output, weights, activation);
  for (std::size_t row = 0; row < weights.rows; row++) {
    output[row] = int8_row(weights, activation, row);
  }
}

void matmul_int8_parallel(std::span<float> output, const Int8Tensor& weights,
                          const Int8Tensor& activation) {
  // Checked before the parallel region, as matmul_parallel.
  check_int8_matmul(output, weights, activation);
  // Each row is written by one thread: no two threads touch the same output.
#pragma omp parallel for
  for (std::size_t row = 0; row < weights.rows; row++) {
    output[row] = int8_row(weights, activation, row);
  }
}

#endif // defined(__ARM_FEATURE_DOTPROD)

} // namespace tiny_llm
