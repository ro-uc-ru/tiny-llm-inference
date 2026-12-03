#include <tiny_llm/check.hpp>

#include <bench/kernels.hpp>
#include <cstddef>
#include <format>

namespace tiny_llm::bench {
void triad(std::span<float> output, std::span<const float> first, std::span<const float> second,
           float scale) {
    TINY_LLM_CHECK(output.size() == first.size(),
                   std::format("output with size {} must be the same size as first with size {}",
                               output.size(), first.size()));
    TINY_LLM_CHECK(output.size() == second.size(),
                   std::format("output with size {} must be the same size as second with size {}",
                               output.size(), second.size()));

    for (std::size_t value = 0; value < output.size(); value++) {
        output[value] = first[value] + scale * second[value];
    }
}
} // namespace tiny_llm::bench