#include <tiny_llm/quantized.hpp>

#include <gtest/gtest.h>

#include <array>
#include <span>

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

} // namespace
