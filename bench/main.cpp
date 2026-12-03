#include <bench/harness.hpp>
#include <bench/kernels.hpp>
#include <cstddef>
#include <cstdio>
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
} // namespace

/**
 * @brief Runs the benchmark named on the command line: `triad` or `dead-loop`.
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
    }

    std::println(stderr, "usage: tiny_llm_bench triad|dead-loop");
    return 1;
}
