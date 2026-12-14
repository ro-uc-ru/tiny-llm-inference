#pragma once

#include <tiny_llm/check.hpp>
#include <tiny_llm/kernels.hpp> // MatmulVersion, for the int8 dispatch_matmul
#include <tiny_llm/tensor.hpp>
#include <tiny_llm/weights.hpp>

#include <algorithm> // std::clamp, std::max
#include <cmath>     // std::round, std::fabs
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

namespace tiny_llm {
/**
 * @brief The weight format of the engine, chosen with -q.
 *
 * fp32 multiplies the views of the mapped file; int8 quantizes the matrices once, at load time,
 * and multiplies them with every activation quantized the same way.
 */
enum class WeightFormat {
  fp32, /**< The weights as stored in the checkpoint. The default. */
  int8, /**< Int8Group<64>, as runq.c: about a quarter of the bytes per token. */
};

/**
 * @brief Plain fp32 as a quantization format: one value per element and a scale of 1.0 each.
 *
 * Only for the tests, to run the same matmul template on floats. With group_size = 1 it stores
 * one scale per value, which doubles the memory: the fp32 engine keeps using Tensor.
 */
struct F32 {
  using element_type = float;                  /**< Each stored value. */
  using accumulator_type = float;              /**< Where the products of a group are added up. */
  static constexpr std::size_t group_size = 1; /**< One scale (1.0) per value: tests only. */
};

/**
 * @brief Symmetric int8 quantization with one float scale per group of GroupSize values.
 *
 * value ≈ quantized · scale, with scale = max |value| / 127 over the group, as in runq.c
 * (GroupSize = 64) and llama.cpp's Q8_0 (32, with an fp16 scale).
 *
 * @tparam GroupSize Values per scale. Part of the type, so the compiler knows it in the loops.
 */
template <std::size_t GroupSize> struct Int8Group {
  using element_type = std::int8_t;      /**< Each stored value, in [-127, 127]. */
  using accumulator_type = std::int32_t; /**< 64 products of 127 · 127 do not fit in 16 bits. */
  static constexpr std::size_t group_size = GroupSize; /**< Values per scale. */
};

/**
 * @brief What a type needs to be a quantization format for QuantizedTensor and matmul.
 *
 * Only types and constants, no data: the element type, the accumulator type and the group size.
 */
template <typename Format>
concept QuantFormat = requires {
  typename Format::element_type;
  typename Format::accumulator_type;
  { Format::group_size } -> std::convertible_to<std::size_t>;
};

/**
 * @brief A quantized matrix: rows × columns values, row-major, one scale per group.
 *
 * Owns its data. The scales of the whole matrix are one flat array, scale `index / group_size`
 * for value `index`: a group never crosses rows because columns is a multiple of group_size.
 * An activation is a QuantizedTensor with one row.
 *
 * @tparam Format The quantization format, e.g. Int8Group<64> or F32.
 */
template <QuantFormat Format> struct QuantizedTensor {
  std::vector<typename Format::element_type> values; /**< rows · columns values, row by row. */
  std::vector<float> scales;                         /**< rows · columns / group_size scales. */
  std::size_t rows = 0;                              /**< Number of rows. */
  std::size_t columns = 0; /**< Values per row; a multiple of group_size. */
};

/** @brief The int8 format of the engine: one float scale per 64 values, as runq.c. */
using Int8Tensor = QuantizedTensor<Int8Group<64>>;

/**
 * @brief Matrix-vector product of quantized weights by a quantized activation.
 *
 * output[row] = sum over groups of weight_scale · activation_scale · (integer product of the
 * group), the formula of runq.c's matmul. The products of a group are added in
 * Format::accumulator_type, and each group sum is turned to float once, with its two scales.
 *
 * Sizes that do not match are a bug in the caller and abort with TINY_LLM_CHECK.
 *
 * @param output One value per row of weights; overwritten.
 * @param weights rows × columns quantized values.
 * @param activation One row of columns quantized values, with the same group size.
 */
template <QuantFormat Format>
void matmul(std::span<float> output, const QuantizedTensor<Format>& weights,
            const QuantizedTensor<Format>& activation) {
  // 1. Sizes. Any mismatch is a bug in the caller, so it aborts (TINY_LLM_CHECK).
  constexpr std::size_t group_size = Format::group_size;
  TINY_LLM_CHECK(activation.rows == 1,
                 std::format("activation has {} rows, it must have 1", activation.rows));
  TINY_LLM_CHECK(activation.columns == weights.columns,
                 std::format("activation has {} columns, weights have {}", activation.columns,
                             weights.columns));
  TINY_LLM_CHECK(
      output.size() == weights.rows,
      std::format("output has {} values, weights have {} rows", output.size(), weights.rows));
  TINY_LLM_CHECK(weights.columns % group_size == 0,
                 std::format("{} columns are not a whole number of groups of {}", weights.columns,
                             group_size));
  TINY_LLM_CHECK(weights.values.size() == weights.rows * weights.columns &&
                     weights.scales.size() == weights.rows * weights.columns / group_size,
                 "weights: values or scales do not match rows, columns and group size");
  TINY_LLM_CHECK(activation.values.size() == activation.columns &&
                     activation.scales.size() == activation.columns / group_size,
                 "activation: values or scales do not match columns and group size");

  // 2. The accumulator type of the format: std::int32_t for Int8Group, float for F32.
  using Accumulator = typename Format::accumulator_type;
  const std::size_t groups_per_row = weights.columns / group_size;

  // 3. and 4. For each row, the products of each group are added in Accumulator, and each
  // group sum becomes float once, times its two scales.
  for (std::size_t row = 0; row < weights.rows; row++) {
    const std::size_t row_start = row * weights.columns;
    float row_sum = 0.0F;
    for (std::size_t group = 0; group < groups_per_row; group++) {
      const std::size_t group_start = group * group_size;
      Accumulator group_sum = 0;
      for (std::size_t index_in_group = 0; index_in_group < group_size; index_in_group++) {
        const std::size_t column = group_start + index_in_group;
        group_sum += static_cast<Accumulator>(weights.values[row_start + column]) *
                     static_cast<Accumulator>(activation.values[column]);
      }
      const float weight_scale = weights.scales[row * groups_per_row + group];
      const float activation_scale = activation.scales[group];
      row_sum += static_cast<float>(group_sum) * weight_scale * activation_scale;
    }
    output[row] = row_sum;
  }
}

/**
 * @brief Quantizes one group: writes its scale and its GroupSize int8 values.
 *
 * scale = max |value| / 127, and each value becomes round(value / scale), clamped to
 * [-127, 127]. A group of zeros gets scale 0 and zeros, written here (not left to resize, which
 * keeps old values when a reused buffer shrinks). Rounds with std::round (ties away from zero),
 * as runq.c and llama.cpp do; NumPy's np.round takes ties to the even neighbour instead.
 *
 * @tparam GroupSize Values per scale.
 * @param group_values      The GroupSize values of the group.
 * @param quantized_values  Where its GroupSize int8 values go; overwritten.
 * @param scale             Where its scale goes; overwritten.
 */
template <std::size_t GroupSize>
void quantize_group(std::span<const float> group_values, std::span<std::int8_t> quantized_values,
                    float& scale) {
  // Step 2. The largest absolute value of the group, and the scale.
  float max_abs = 0.0F;
  for (std::size_t index_in_group = 0; index_in_group < GroupSize; index_in_group++) {
    max_abs = std::max(max_abs, std::fabs(group_values[index_in_group]));
  }
  if (max_abs == 0.0F) {
    // A group of zeros: 0 / 0 would be nan, and casting nan to int8 is undefined behaviour.
    scale = 0.0F;
    for (std::size_t index_in_group = 0; index_in_group < GroupSize; index_in_group++) {
      quantized_values[index_in_group] = 0;
    }
    return;
  }
  scale = max_abs / 127.0F;

  // Step 3. Each value: divide, round (not truncate), clamp, cast.
  for (std::size_t index_in_group = 0; index_in_group < GroupSize; index_in_group++) {
    const float quotient = group_values[index_in_group] / scale;
    quantized_values[index_in_group] =
        static_cast<std::int8_t>(std::clamp(std::round(quotient), -127.0F, 127.0F));
  }
}

/**
 * @brief Quantizes every group of `weights` symmetrically: scale = max |value| / 127, and each
 * value becomes round(value / scale), clamped to [-127, 127].
 *
 * The matrix is walked as one flat run of values, row after row: a group never crosses rows
 * because columns is a multiple of GroupSize. A group of zeros gets scale 0 and zeros.
 *
 * Example: a 1 × 6 Tensor [0.5, -1.0, 0.25, 0, 0, 0] with GroupSize 3 gives values
 * {64, -127, 32, 0, 0, 0} and scales {1/127, 0}.
 *
 * @tparam GroupSize Values per scale.
 * @param weights A rows × columns matrix; columns must be a multiple of GroupSize (checked).
 * @return The quantized matrix, with its own values and scales.
 */
template <std::size_t GroupSize>
[[nodiscard]] QuantizedTensor<Int8Group<GroupSize>> quantize(const Tensor& weights) {
  // Step 0. A group must not cross rows.
  TINY_LLM_CHECK(weights.columns() % GroupSize == 0,
                 std::format("{} columns are not a whole number of groups of {}", weights.columns(),
                             GroupSize));

  // Step 1. The input as one run of values (NumPy's reshape(-1)), and the output.
  const std::span<const float> weight_values = weights.data();
  const std::size_t group_count = weight_values.size() / GroupSize;
  QuantizedTensor<Int8Group<GroupSize>> result;
  result.rows = weights.rows();
  result.columns = weights.columns();
  result.values.resize(weight_values.size());
  result.scales.resize(group_count);

  // Steps 2 and 3, group by group. Group `group` starts at group * GroupSize.
  const std::span<std::int8_t> result_values{result.values};
  for (std::size_t group = 0; group < group_count; group++) {
    const std::size_t group_start = group * GroupSize;
    quantize_group<GroupSize>(weight_values.subspan(group_start, GroupSize),
                              result_values.subspan(group_start, GroupSize), result.scales[group]);
  }

  // Step 4. Moved to the caller, not copied.
  return result;
}

/**
 * @brief Quantizes `values` into `output` as one row, as quantize does with each group.
 *
 * Reuses the buffers of `output`: resize keeps their capacity, so once `output` has held the
 * longest activation, no later call allocates.
 *
 * @tparam GroupSize Values per scale.
 * @param values The activation; its size must be a multiple of GroupSize (checked).
 * @param output Overwritten: rows 1, columns values.size(), its values and scales.
 */
template <std::size_t GroupSize>
void quantize_activation(std::span<const float> values,
                         QuantizedTensor<Int8Group<GroupSize>>& output) {
  // Step 0.
  TINY_LLM_CHECK(
      values.size() % GroupSize == 0,
      std::format("{} values are not a whole number of groups of {}", values.size(), GroupSize));

  // Step 1. Reuse output: resize keeps the capacity, and quantize_group overwrites every value
  // and every scale, so nothing from the previous activation survives.
  const std::size_t group_count = values.size() / GroupSize;
  output.rows = 1;
  output.columns = values.size();
  output.values.resize(values.size());
  output.scales.resize(group_count);

  // Steps 2 and 3.
  const std::span<std::int8_t> output_values{output.values};
  for (std::size_t group = 0; group < group_count; group++) {
    const std::size_t group_start = group * GroupSize;
    quantize_group<GroupSize>(values.subspan(group_start, GroupSize),
                              output_values.subspan(group_start, GroupSize), output.scales[group]);
  }
}

/**
 * @brief The layer matrices and the classifier in int8, group 64. Owns ≈ 1.1 GB for TinyLlama.
 *
 * The embedding and the norms are not here: they stay as views of the mapped file (Weights).
 */
struct QuantizedWeights {
  std::vector<Int8Tensor> query_projection;    /**< One per layer, as in Weights. */
  std::vector<Int8Tensor> key_projection;      /**< One per layer. */
  std::vector<Int8Tensor> value_projection;    /**< One per layer. */
  std::vector<Int8Tensor> attention_output;    /**< One per layer. */
  std::vector<Int8Tensor> feed_forward_hidden; /**< w1, one per layer. */
  std::vector<Int8Tensor> feed_forward_output; /**< w2, one per layer. */
  std::vector<Int8Tensor> feed_forward_gate;   /**< w3, one per layer. */
  Int8Tensor classifier; /**< A copy of its own, even when Weights shares it with the embedding. */
};

/**
 * @brief quantize<64> on every matrix of `weights`, layer by layer.
 *
 * Reads every page of the mapped file once (4.1 GB for TinyLlama).
 *
 * @param weights The fp32 views; not modified.
 * @return The int8 matrices, owned.
 */
[[nodiscard]] QuantizedWeights quantize_weights(const Weights& weights);

/**
 * @brief Picks the int8 matmul: the template (baseline), dot_int8 (neon) or dot_int8 with
 * threads (parallel).
 *
 * neon and parallel without dotprod are a bug in the caller (parse_options rejects them) and
 * abort with TINY_LLM_CHECK, as the fp32 dispatch_matmul does without NEON.
 *
 * @param version Which matmul.
 * @param output One value per row of weights; overwritten.
 * @param weights rows × columns int8 values.
 * @param activation One row of columns int8 values.
 */
void dispatch_matmul(MatmulVersion version, std::span<float> output, const Int8Tensor& weights,
                     const Int8Tensor& activation);

// vdotq_s32 needs the dotprod extension, not just NEON: the gcc-arm CI job has NEON only.
#if defined(__ARM_FEATURE_DOTPROD)

/**
 * @brief Dot product of int8 values with vdotq_s32: 16 products per instruction, added into
 * 4 int32 lanes, and the lanes added at the end.
 *
 * Example: left 1, 2, …, 16 and right 16 twos give lanes 20, 52, 84, 116 and 272.
 *
 * @param left  int8 values; a multiple of 16 (checked): no tail.
 * @param right As many int8 values as left (checked).
 * @return The sum of the products, exact.
 */
[[nodiscard]] std::int32_t dot_int8(std::span<const std::int8_t> left,
                                    std::span<const std::int8_t> right);

/**
 * @brief The template matmul for Int8Tensor, with dot_int8 for each group of 64.
 *
 * Same checks and same order of sums as the template: the result is exactly the same.
 *
 * @param output One value per row of weights; overwritten.
 * @param weights rows × columns int8 values.
 * @param activation One row of columns int8 values.
 */
void matmul_int8_neon(std::span<float> output, const Int8Tensor& weights,
                      const Int8Tensor& activation);

/**
 * @brief matmul_int8_neon with the rows split among OpenMP threads; each row is written by one.
 *
 * @param output One value per row of weights; overwritten.
 * @param weights rows × columns int8 values.
 * @param activation One row of columns int8 values.
 */
void matmul_int8_parallel(std::span<float> output, const Int8Tensor& weights,
                          const Int8Tensor& activation);

#endif // defined(__ARM_FEATURE_DOTPROD)
} // namespace tiny_llm
