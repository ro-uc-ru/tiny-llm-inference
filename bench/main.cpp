#include <bench/harness.hpp>
#include <array>
#include <bench/kernels.hpp>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <print>
#include <span>
#include <string_view>
#include <tiny_llm/kernels.hpp>
#include <tiny_llm/tensor.hpp>
#include <vector>

namespace {

/**
 * @brief Measures the memory bandwidth with triad and prints the mean time and the GB/s.
 *
 * Three arrays of 512 MiB, far larger than the caches, so the data has to come from memory.
 *
 * @return 0 on success, 1 if triad gave a wrong result.
 */
int run_triad() {
    constexpr std::size_t element_count = 134217728;
    constexpr std::size_t repetitions = 10;

    // Parentheses, not braces: {element_count, 1.0F} would mean a vector of two values.
    const std::vector<float> first(element_count, 1.0f);
    const std::vector<float> second(element_count, 2.0F);
    std::vector<float> output(element_count);

    const double seconds = tiny_llm::bench::mean_seconds(
        [&] { tiny_llm::bench::triad(output, first, second, 3.0F); }, repetitions);

    // 1 + 3 * 2 = 7. Reading output also keeps the compiler from deleting the measured work.
    if (output[element_count - 1] != 7.0F) {
        std::println(stderr, "triad: wrong result");
        return 1;
    }

    // 12 bytes per element: two floats read and one written.
    const double bytes = static_cast<double>(element_count) * 12.0;
    const double gigabytes_per_second = bytes / (seconds * 1e9);

    std::println("triad: {:.4f} s, {:.1f} GB/s", seconds, gigabytes_per_second);
    return 0;
}

/**
 * @brief Times the same loop twice: with its result used, and with its result ignored.
 *
 * @return Always 0.
 */
int run_dead_loop() {
    constexpr std::size_t element_count = 16777216;
    constexpr std::size_t repetitions = 10;

    const std::vector<float> first(element_count, 1.0F);
    const std::vector<float> second(element_count, 0.5F);

    float used_sum = 0.0F;
    const double used_seconds = tiny_llm::bench::mean_seconds(
        [&] {
            float sum = 0.0F;
            for (std::size_t index = 0; index < first.size(); index++) {
                sum += first[index] * second[index];
            }
            // The sum leaves the lambda and is printed, so the loop has to run.
            used_sum = sum;
        },
        repetitions);

    const double unused_seconds = tiny_llm::bench::mean_seconds(
        [&] {
            float sum = 0.0F;
            for (std::size_t index = 0; index < first.size(); index++) {
                sum += first[index] * second[index];
            }
            // Silences the unused warning without using the value: -O3 deletes the loop.
            static_cast<void>(sum);
        },
        repetitions);

    std::println("used: {:.3f} ms (sum = {})", used_seconds * 1e3, used_sum);
    std::println("unused: {:.3f} ms", unused_seconds * 1e3);
    return 0;
}

/**
 * @brief Times one FMA chain and prints its mean time and its GFLOP/s.
 *
 * @param name The name printed in front of the result.
 * @param chain The chain to time: any function that takes an iteration count and returns a float.
 * @param accumulator_count How many independent accumulators the chain has, to count the FLOP.
 */
void report_fma_chain(std::string_view name, const std::function<float(std::size_t)>& chain,
                      std::size_t accumulator_count) {
    constexpr std::size_t iteration_count = 200000000;
    constexpr std::size_t repetitions = 10;

    float result = 0.0F;
    const double seconds =
        tiny_llm::bench::mean_seconds([&] { result = chain(iteration_count); }, repetitions);

    // 2 FLOP (a multiply and an add) per FMA, one FMA per accumulator and iteration.
    const double flop = 2.0 * static_cast<double>(iteration_count) *
                        static_cast<double>(accumulator_count);
    const double gigaflop_per_second = flop / (seconds * 1e9);

    // Printing the result is what keeps the compiler from deleting the chain.
    std::println("{}: {:.4f} s, {:.2f} GFLOP/s (result = {})", name, seconds, gigaflop_per_second,
                 result);
}

/**
 * @brief Measures the compute ceiling: the FMA chains with 1, 2, 4, 8 and 16 accumulators,
 *        and, on ARM, the NEON chain with 16.
 *
 * @return Always 0.
 */
int run_fma_chains() {
    report_fma_chain("fma_chain_1", tiny_llm::bench::fma_chain_1, 1);
    report_fma_chain("fma_chain_2", tiny_llm::bench::fma_chain_2, 2);
    report_fma_chain("fma_chain_4", tiny_llm::bench::fma_chain_4, 4);
    report_fma_chain("fma_chain_8", tiny_llm::bench::fma_chain_8, 8);
    report_fma_chain("fma_chain_16", tiny_llm::bench::fma_chain_16, 16);
#if defined(__ARM_NEON)
    // 16 accumulators of 4 lanes: 64 FMA per iteration, so it counts as 64 accumulators.
    report_fma_chain("fma_chain_neon_16", tiny_llm::bench::fma_chain_neon_16, 64);
#endif
    return 0;
}
/** The type of every matmul version: (result, left, right, size). */
using MatmulFunction = std::function<void(std::span<float>, std::span<const float>,
                                          std::span<const float>, std::size_t)>;

/**
 * @brief Times one matmul version at one size and prints seconds, GFLOP/s and the intensity.
 *
 * left is pattern_matrix(size, 17) and right is pattern_matrix(size, 13). FLOP = 2 * size³;
 * the intensity printed is size / 6 FLOP/byte (12 * size² bytes moved at least once).
 *
 * @param name The name printed in front of the result.
 * @param matmul The version to time.
 * @param size The number of rows and columns of every matrix.
 */
void report_matmul(std::string_view name, const MatmulFunction& matmul, std::size_t size) {
    constexpr std::size_t repetitions = 10;

    const std::vector<float> left = tiny_llm::bench::pattern_matrix(size, 17);
    const std::vector<float> right = tiny_llm::bench::pattern_matrix(size, 13);
    std::vector<float> result(size * size);

    const double seconds =
        tiny_llm::bench::mean_seconds([&] { matmul(result, left, right, size); }, repetitions);

    // One FMA, 2 FLOP, for every (row, column, inner).
    const double size_as_double = static_cast<double>(size);
    const double flop = 2.0 * size_as_double * size_as_double * size_as_double;
    const double gigaflop_per_second = flop / (seconds * 1e9);
    // 2 size³ FLOP over 12 size² bytes (three matrices of 4-byte floats, each moved once).
    const double intensity = size_as_double / 6.0;

    // Printing result[0] is what keeps the compiler from deleting the product.
    std::println("{} N = {}: {:.4f} s, {:.2f} GFLOP/s, I = {:.1f} (result[0] = {})", name, size,
                 seconds, gigaflop_per_second, intensity, result[0]);
}

/**
 * @brief Measures every matmul version at N = 256, 512 and 1024.
 *
 * @return Always 0.
 */
int run_matmul() {
    // A std::array of size_t: a braced list {256, 512, 1024} would be ints, and
    // -Wsign-conversion rejects turning them into size_t.
    constexpr std::array<std::size_t, 3> sizes{256, 512, 1024};
    for (const std::size_t size : sizes) {
        report_matmul("naive", tiny_llm::bench::matmul_naive, size);
        report_matmul("ikj", tiny_llm::bench::matmul_ikj, size);
    }
    return 0;
}

/**
 * @brief Times the engine's matmul, a matvec, on a 2048 × 2048 Tensor and prints its GFLOP/s.
 *
 * It is the kernel of the engine as it is: the baseline that step 7 improves.
 *
 * @return Always 0.
 */
int run_matvec() {
    constexpr std::size_t size = 2048;
    constexpr std::size_t repetitions = 50;

    // The vector owns the values; the Tensor is only a view of them, so it is built after.
    const std::vector<float> weight_values = tiny_llm::bench::pattern_matrix(size, 17);
    const tiny_llm::Tensor weights(weight_values, std::array<std::size_t, 2>{size, size});
    // Parentheses: `size` values of 0.5, not a vector of two values.
    const std::vector<float> input(size, 0.5F);
    std::vector<float> output(size);

    const double seconds = tiny_llm::bench::mean_seconds(
        [&] { tiny_llm::matmul(output, weights, input); }, repetitions);

    // One FMA, 2 FLOP, per weight; 4 bytes per weight read, so the intensity is 0.5.
    const double flop = 2.0 * static_cast<double>(size) * static_cast<double>(size);
    const double gigaflop_per_second = flop / (seconds * 1e9);

    // Printing an output value keeps the compiler from deleting the measured work.
    std::println("matvec {} x {}: {:.5f} s, {:.2f} GFLOP/s, I = 0.5 (output[7] = {})", size,
                 size, seconds, gigaflop_per_second, output[7]);
    return 0;
}
#if defined(__ARM_NEON)
/**
 * @brief Times the matvec of run_matvec with the engine's matmul, dot_neon_1 and matmul_neon.
 *
 * The same 2048 × 2048 Tensor and input as `matvec`, so the lines can be compared with it.
 *
 * @return Always 0.
 */
int run_neon() {
    constexpr std::size_t size = 2048;
    constexpr std::size_t repetitions = 50;

    const std::vector<float> weight_values = tiny_llm::bench::pattern_matrix(size, 17);
    const tiny_llm::Tensor weights(weight_values, std::array<std::size_t, 2>{size, size});
    const std::vector<float> input(size, 0.5F);
    std::vector<float> output(size);

    // One FMA, 2 FLOP, per weight, as in run_matvec.
    const double flop = 2.0 * static_cast<double>(size) * static_cast<double>(size);
    const auto report = [&](std::string_view name, double seconds) {
        std::println("{:<14} {:.5f} s, {:.2f} GFLOP/s (output[7] = {})", name, seconds,
                     flop / (seconds * 1e9), output[7]);
    };

    report("engine matmul", tiny_llm::bench::mean_seconds(
                                [&] { tiny_llm::matmul(output, weights, input); }, repetitions));

    // dot_neon_1 has no matmul of its own: the row loop is written here.
    report("dot_neon_1", tiny_llm::bench::mean_seconds(
                             [&] {
                                 for (std::size_t row = 0; row < size; row++) {
                                     output[row] =
                                         tiny_llm::bench::dot_neon_1(weights.row(row), input);
                                 }
                             },
                             repetitions));

    report("matmul_neon", tiny_llm::bench::mean_seconds(
                              [&] { tiny_llm::bench::matmul_neon(output, weights, input); },
                              repetitions));
    return 0;
}
#endif // defined(__ARM_NEON)
} // namespace

/**
 * @brief Runs the benchmark named on the command line: `triad`, `dead-loop`, `fma`, `matmul`,
 *        `matvec` or `neon` (ARM only).
 *
 * @param argument_count The number of command-line arguments, program name included.
 * @param arguments The arguments, as C passes them.
 * @return What the benchmark returns, or 1 for a usage error.
 */
int main(int argument_count, char* arguments[]) {

    if (argument_count == 2) {
        const std::string_view command = arguments[1];
        if (command == "triad") {
            return run_triad();
        }
        if (command == "dead-loop") {
            return run_dead_loop();
        }
        if (command == "fma") {
            return run_fma_chains();
        }
        if (command == "matmul") {
            return run_matmul();
        }
        if (command == "matvec") {
            return run_matvec();
        }
#if defined(__ARM_NEON)
        if (command == "neon") {
            return run_neon();
        }
#endif
    }

    std::println(stderr, "usage: tiny_llm_bench triad|dead-loop|fma|matmul|matvec|neon");
    return 1;
}
