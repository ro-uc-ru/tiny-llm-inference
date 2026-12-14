#include <tiny_llm/config.hpp>
#include <tiny_llm/mapped_file.hpp>
#include <tiny_llm/quantized.hpp>
#include <tiny_llm/tensor.hpp>
#include <tiny_llm/weights.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace {

/**
 * Tolerance for float comparisons. The expected values are rounded to 6 decimals in Python
 * (step 2 of block 4), so the tolerance must be somewhat larger than that rounding.
 */
constexpr float tolerance = 1e-5F;

/**
 * @brief The toy row of steps 1 and 2 in Int8Group<2>: 1.259843, as producto_int8.py.
 *
 * Weights [0.5, -1.0, 0.25, 0.5] and activation [1.0, 0.25, 2.0, 1.0], quantized by hand:
 * group products 4064 and 16256, times their two scales, 0.251969 + 1.007874.
 */
TEST(QuantizedMatmul, Int8ToyRow) {
  tiny_llm::QuantizedTensor<tiny_llm::Int8Group<2>> weights;
  weights.values = {64, -127, 64, 127};
  weights.scales = {1.0F / 127, 0.5F / 127};
  weights.rows = 1;
  weights.columns = 4;

  tiny_llm::QuantizedTensor<tiny_llm::Int8Group<2>> activation;
  activation.values = {127, 32, 127, 64};
  activation.scales = {1.0F / 127, 2.0F / 127};
  activation.rows = 1;
  activation.columns = 4;

  std::array<float, 1> output{};
  tiny_llm::matmul(std::span<float>{output}, weights, activation);

  EXPECT_NEAR(output[0], 1.259843F, tolerance);
}

/** @brief The same row in F32, every scale 1.0: the exact float product, 1.25. */
TEST(QuantizedMatmul, F32ToyRow) {
  tiny_llm::QuantizedTensor<tiny_llm::F32> weights;
  weights.values = {0.5F, -1.0F, 0.25F, 0.5F};
  weights.scales = {1.0F, 1.0F, 1.0F, 1.0F};
  weights.rows = 1;
  weights.columns = 4;

  tiny_llm::QuantizedTensor<tiny_llm::F32> activation;
  activation.values = {1.0F, 0.25F, 2.0F, 1.0F};
  activation.scales = {1.0F, 1.0F, 1.0F, 1.0F};
  activation.rows = 1;
  activation.columns = 4;

  std::array<float, 1> output{};
  tiny_llm::matmul(std::span<float>{output}, weights, activation);

  EXPECT_NEAR(output[0], 1.25F, tolerance);
}

/**
 * @brief Weights with 4 columns and an activation with 2 are a bug in the caller: abort.
 *
 * Only checks that it dies, not the message, so any wording of the check is fine.
 */
TEST(QuantizedMatmulDeathTest, ColumnsMismatch) {
  tiny_llm::QuantizedTensor<tiny_llm::Int8Group<2>> weights;
  weights.values = {64, -127, 64, 127};
  weights.scales = {1.0F / 127, 0.5F / 127};
  weights.rows = 1;
  weights.columns = 4;

  tiny_llm::QuantizedTensor<tiny_llm::Int8Group<2>> activation;
  activation.values = {127, 32};
  activation.scales = {1.0F / 127};
  activation.rows = 1;
  activation.columns = 2;

  std::array<float, 1> output{};
  EXPECT_DEATH(tiny_llm::matmul(std::span<float>{output}, weights, activation), "");
}

// --- Block 4, step 4: quantize, quantize_activation, dot_int8 and the int8 matmuls.

/**
 * @brief The toy of step 1 in two groups of 3: [0.5, -1.0, 0.25, 0, 0, 0] gives values
 * {64, -127, 32, 0, 0, 0} and scales {1/127, 0}. The second group is all zeros (decision 5).
 */
TEST(Quantize, ToyTwoGroups) {
  const std::array<float, 6> data{0.5F, -1.0F, 0.25F, 0.0F, 0.0F, 0.0F};
  const tiny_llm::Tensor toy{std::span<const float>{data}, {1, 6}};

  const auto quantized = tiny_llm::quantize<3>(toy);

  EXPECT_EQ(quantized.rows, 1U);
  EXPECT_EQ(quantized.columns, 6U);
  EXPECT_EQ(quantized.values, (std::vector<std::int8_t>{64, -127, 32, 0, 0, 0}));
  ASSERT_EQ(quantized.scales.size(), 2U);
  EXPECT_FLOAT_EQ(quantized.scales[0], 1.0F / 127);
  EXPECT_EQ(quantized.scales[1], 0.0F);
}

/**
 * @brief query_projection[0] of TinyLlama with quantize<64>: sum of the int8 −73 794 (as
 * std::int64_t), sum of their absolute values 97 263 450, first eight
 * {-7, -11, -34, -65, -13, -13, 4, -14}, first scale 0.00021626630. Skipped unless
 * TINY_LLM_TINYLLAMA_PATH points to tinyllama.bin.
 */
TEST(QuantizeModel, TinyLlamaFirstQueryProjection) {
  const char* model_path = std::getenv("TINY_LLM_TINYLLAMA_PATH");
  if (model_path == nullptr) {
    GTEST_SKIP() << "TINY_LLM_TINYLLAMA_PATH is not set";
  }
  const tiny_llm::MappedFile file{model_path};
  const tiny_llm::Config config = tiny_llm::parse_config(file.bytes());
  const tiny_llm::Weights weights = tiny_llm::map_weights(file.bytes(), config);

  const auto quantized = tiny_llm::quantize<64>(weights.query_projection[0]);

  // Reference: cuantizar.py of step 1 with ties away from zero, as std::round.
  std::int64_t sum = 0;
  std::int64_t sum_of_absolute_values = 0;
  for (const std::int8_t value : quantized.values) {
    sum += value;
    sum_of_absolute_values += value < 0 ? -value : value;
  }
  EXPECT_EQ(sum, -73794);
  EXPECT_EQ(sum_of_absolute_values, 97263450);
  EXPECT_EQ(std::vector<std::int8_t>(quantized.values.begin(), quantized.values.begin() + 8),
            (std::vector<std::int8_t>{-7, -11, -34, -65, -13, -13, 4, -14}));
  EXPECT_FLOAT_EQ(quantized.scales[0], 0.00021626630F);
}

/** @brief Columns that are not a multiple of the group size are a bug: quantize aborts. */
TEST(QuantizeDeathTest, ColumnsNotAMultipleOfTheGroup) {
  const std::array<float, 4> data{1.0F, 2.0F, 3.0F, 4.0F};
  const tiny_llm::Tensor tensor{std::span<const float>{data}, {1, 4}};
  EXPECT_DEATH(static_cast<void>(tiny_llm::quantize<3>(tensor)), "");
}

/**
 * @brief quantize_activation gives the same values and scales as quantize on a one-row Tensor,
 * and rows 1 and columns values.size().
 */
TEST(QuantizeActivation, SameAsQuantizeOnOneRow) {
  const std::array<float, 6> data{0.5F, -1.0F, 0.25F, 0.0F, 0.0F, 0.0F};
  const tiny_llm::Tensor tensor{std::span<const float>{data}, {1, 6}};
  const auto expected = tiny_llm::quantize<3>(tensor);

  tiny_llm::QuantizedTensor<tiny_llm::Int8Group<3>> output;
  tiny_llm::quantize_activation<3>(std::span<const float>{data}, output);

  EXPECT_EQ(output.rows, expected.rows);
  EXPECT_EQ(output.columns, expected.columns);
  EXPECT_EQ(output.values, expected.values);
  EXPECT_EQ(output.scales, expected.scales);
}

/**
 * @brief The same output reused: first 6 values, then 3. Sizes, rows and columns follow the
 * last call.
 */
TEST(QuantizeActivation, ReusesTheOutput) {
  const std::array<float, 6> toy{0.5F, -1.0F, 0.25F, 0.0F, 0.0F, 0.0F};
  const std::array<float, 3> zeros{0.0F, 0.0F, 0.0F};

  tiny_llm::QuantizedTensor<tiny_llm::Int8Group<3>> output;
  tiny_llm::quantize_activation<3>(std::span<const float>{toy}, output);
  tiny_llm::quantize_activation<3>(std::span<const float>{zeros}, output);

  // A group of zeros that relied on resize would keep 64, -127, 32 from the first call.
  EXPECT_EQ(output.rows, 1U);
  EXPECT_EQ(output.columns, 3U);
  EXPECT_EQ(output.values, (std::vector<std::int8_t>{0, 0, 0}));
  EXPECT_EQ(output.scales, (std::vector<float>{0.0F}));
}

#if defined(__ARM_FEATURE_DOTPROD)

/** @brief left 1, 2, …, 16 and right 16 twos: 272. */
TEST(DotInt8, Toy) {
  std::array<std::int8_t, 16> left{};
  std::array<std::int8_t, 16> right{};
  for (std::size_t index = 0; index < left.size(); index++) {
    left[index] = static_cast<std::int8_t>(index + 1);
    right[index] = 2;
  }
  EXPECT_EQ(tiny_llm::dot_int8(left, right), 272);
}

/** @brief 64 values: the same as a scalar loop that adds the products in std::int32_t. */
TEST(DotInt8, SameAsTheScalarLoop) {
  // left goes -127, -123, …, 125 and right the same reversed: the largest products included.
  std::array<std::int8_t, 64> left{};
  std::array<std::int8_t, 64> right{};
  for (std::size_t index = 0; index < left.size(); index++) {
    left[index] = static_cast<std::int8_t>(static_cast<int>(index) * 4 - 127);
    right[left.size() - 1 - index] = left[index];
  }
  left[10] = 127;
  right[10] = 127;
  left[20] = -127;
  right[20] = 127;

  std::int32_t expected = 0;
  for (std::size_t index = 0; index < left.size(); index++) {
    expected += static_cast<std::int32_t>(left[index]) * static_cast<std::int32_t>(right[index]);
  }
  EXPECT_EQ(tiny_llm::dot_int8(left, right), expected);
}

/**
 * @brief matmul_int8_neon and matmul_int8_parallel give exactly (EXPECT_EQ) the template
 * matmul, on a matrix of several rows and several groups of 64.
 */
TEST(MatmulInt8, NeonAndParallelSameAsTheTemplate) {
  constexpr std::size_t rows = 3;
  constexpr std::size_t columns = 128; // 2 groups of 64 per row

  tiny_llm::Int8Tensor weights;
  weights.rows = rows;
  weights.columns = columns;
  for (std::size_t index = 0; index < rows * columns; index++) {
    weights.values.push_back(static_cast<std::int8_t>(static_cast<int>(index * 37 % 255) - 127));
  }
  weights.scales = {0.01F, 0.02F, 0.003F, 0.5F, 0.07F, 0.011F};

  tiny_llm::Int8Tensor activation;
  activation.rows = 1;
  activation.columns = columns;
  for (std::size_t index = 0; index < columns; index++) {
    activation.values.push_back(static_cast<std::int8_t>(static_cast<int>(index * 11 % 255) - 127));
  }
  activation.scales = {0.25F, 0.0625F};

  std::array<float, rows> from_template{};
  std::array<float, rows> from_neon{};
  std::array<float, rows> from_parallel{};
  tiny_llm::matmul(std::span<float>{from_template}, weights, activation);
  tiny_llm::matmul_int8_neon(std::span<float>{from_neon}, weights, activation);
  tiny_llm::matmul_int8_parallel(std::span<float>{from_parallel}, weights, activation);

  // Same sums in the same order: the same bits, not just close.
  for (std::size_t row = 0; row < rows; row++) {
    EXPECT_EQ(from_neon[row], from_template[row]) << "row " << row;
    EXPECT_EQ(from_parallel[row], from_template[row]) << "row " << row;
  }
}

#endif // defined(__ARM_FEATURE_DOTPROD)

} // namespace
