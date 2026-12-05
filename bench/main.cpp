#include <bench/harness.hpp>
#include <bench/kernels.hpp>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <print>
#include <string_view>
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
 * @brief Measures the compute ceiling: the FMA chains with 1, 2, 4, 8 and 16 accumulators.
 *
 * @return Always 0.
 */
int run_fma_chains() {
    report_fma_chain("fma_chain_1", tiny_llm::bench::fma_chain_1, 1);
    report_fma_chain("fma_chain_2", tiny_llm::bench::fma_chain_2, 2);
    report_fma_chain("fma_chain_4", tiny_llm::bench::fma_chain_4, 4);
    report_fma_chain("fma_chain_8", tiny_llm::bench::fma_chain_8, 8);
    report_fma_chain("fma_chain_16", tiny_llm::bench::fma_chain_16, 16);
    return 0;
}
} // namespace

/**
 * @brief Runs the benchmark named on the command line: `triad`, `dead-loop` or `fma`.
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
    }

    std::println(stderr, "usage: tiny_llm_bench triad|dead-loop|fma");
    return 1;
}
