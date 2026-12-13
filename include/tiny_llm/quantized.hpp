#pragma once

#include <tiny_llm/check.hpp>

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <vector>

namespace tiny_llm {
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
} // namespace tiny_llm
