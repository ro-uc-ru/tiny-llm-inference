#include <tiny_llm/check.hpp>

#include <bench/harness.hpp>
#include <chrono>
#include <string_view>

namespace tiny_llm::bench {

double mean_seconds(const std::function<void()>& work, std::size_t repetitions) {
    TINY_LLM_CHECK(repetitions > 0, std::string_view{"mean_seconds needs at least one repetition"});

    double total = 0.0;
    for (std::size_t repetition = 0; repetition < repetitions; ++repetition) {
        const auto start = std::chrono::steady_clock::now();
        work();
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        total += elapsed.count();
    }
    return total / static_cast<double>(repetitions);
}

} // namespace tiny_llm::bench
