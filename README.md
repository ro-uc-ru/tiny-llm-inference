# tiny-llm-inference

A small LLM inference engine in modern C++ (C++23), written from scratch to understand where the time goes when a transformer generates a token on a CPU, and how to make it faster.

It loads [llama2.c](https://github.com/karpathy/llama2.c) checkpoints, generates the same text as `run.c`, and runs TinyLlama 1.1B on an Apple M4 at 2 tokens/s with a plain matmul, 17 with NEON and OpenMP, and 57 with int8 weights (4 threads).

## What it does

- Maps the checkpoint with `mmap` and reads the fp32 weights in place, without copying them.
- Runs the full Llama 2 forward pass (RMSNorm, RoPE, grouped-query attention with a KV cache, SwiGLU), with a BPE tokenizer and temperature / top-p sampling.
- Produces the same text as llama2.c's `run.c` in fp32, with every matmul version.
- Chooses the matrix-vector product at run time: `baseline` (portable C++), `neon` (NEON intrinsics) or `parallel` (NEON and OpenMP threads).
- Optionally quantizes weights and activations to int8, in groups of 64 values with one scale each, using the ARM `dotprod` instructions.

It does text completion only: no chat mode, no batching, no GPU.

## Building

You need CMake 3.28 or later, Ninja, OpenMP and a C++23 compiler with `<print>`. It is developed with Apple Clang 21; CI uses clang 18 and gcc 14.

On macOS with Apple Silicon:

```bash
brew install cmake ninja libomp
```

Then, on any platform:

```bash
cmake --preset release
cmake --build --preset release
```

The binary is `build/release/tiny_llm`. The first configure downloads GoogleTest.

The `neon` and `parallel` versions need an ARM CPU; on x86 only `baseline` is available. On ARM Linux, combining them with int8 also needs `dotprod`: set `CXXFLAGS=-march=armv8.2-a+dotprod` before the first configure.

## Running

Download a small model and the tokenizer (about 440 MB):

```bash
mkdir -p models
curl -L -o models/stories110M.bin https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
curl -L -o models/tokenizer.bin https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
```

Generate text:

```bash
./build/release/tiny_llm models/stories110M.bin -z models/tokenizer.bin -i "Once upon a time" -t 0 -k parallel -q int8
```

The text goes to stdout and the speed, in tokens/s, to stderr. TinyLlama 1.1B works too, once exported to the llama2.c format with that project's `export.py`.

| Flag | Meaning | Default |
| --- | --- | --- |
| `-t` | Temperature; 0 always picks the most likely token | 1.0 |
| `-p` | Top-p (nucleus) sampling | 0.9 |
| `-n` | Positions to run, prompt included; 0 means the whole context | 256 |
| `-s` | Random seed; 0 means take it from the clock | 0 |
| `-i` | Prompt | empty |
| `-z` | Tokenizer file | `tokenizer.bin` |
| `-k` | Matmul version: `baseline`, `neon` or `parallel` | `baseline` |
| `-q` | Weight format: `fp32` or `int8` | `fp32` |
| `-l` | Write the logits of every position to this file | none |

`OMP_NUM_THREADS` sets the number of threads that `parallel` uses.

## Results

Measured in December 2026 on a Mac mini with an Apple M4 (4 performance and 6 efficiency cores, 16 GB), CPU only, release build, temperature 0.

### Decode speed by matmul version (fp32)

| Version | Threads | stories110M (tok/s) | TinyLlama 1.1B (tok/s) |
| --- | --- | --- | --- |
| `baseline` | 1 | 22.3 | 2.0 |
| `neon` | 1 | 127.4 | 14.1 |
| `parallel` | 4 | 132.0 | 17.0 |
| `parallel` | 10 | 135.8 | 22.7 |

Profiling the baseline on stories110M shows 98 % of the time in the matmul. NEON brings most of the gain. Threads help TinyLlama further, up to the point where memory cannot deliver its 4 GB of weights per token any faster; on stories110M they add almost nothing.

### int8 against llama.cpp

TinyLlama 1.1B, 4 threads, 128 decoded tokens. llama.cpp is Homebrew's 0.9.0 (build 12110), with its GPU backend off.

| Engine | tok/s | Weights read per token | Weight bandwidth | Memory footprint |
| --- | --- | --- | --- | --- |
| This engine, fp32 | 16.8 | 4.14 GB | 69.6 GB/s | 0.10 GB |
| This engine, int8 | 56.8 | 1.10 GB | 62.4 GB/s | 1.20 GB |
| llama.cpp, Q8_0 | 63.8 | 1.10 GB | 70.1 GB/s | 1.20 GB |

- int8 reads 3.8 times fewer bytes than fp32 and runs 3.4 times faster.
- llama.cpp is 12 % faster with the same number of bytes. Its kernel processes four rows per pass, while this one processes one.
- The fp32 footprint leaves out the memory-mapped weights, which the system can drop and read again. The int8 weights are a copy made at load time, from the fp32 checkpoint.

### What int8 costs in quality

stories110M, 20 prompts, 128 positions each, int8 against fp32:

- Given the same input, both pick the same most likely token at 99.45 % of the positions (98.44 % for the worst prompt).
- Generating freely, 17 of the 20 texts match for at least the first 32 tokens, and 10 match to the end.
- In the 10 that diverge, int8 picked fp32's second choice at a near tie.

### Roofline

![Roofline of one Apple M4 core, with the matmul versions measured on it](bench/roofline.png)

On one core, the engine's original 2048 × 2048 matrix-vector product reaches 4.4 GFLOP/s. The NEON version reaches 37.4, which is the limit set by the measured memory bandwidth (74 GB/s).

## Reproducing the measurements

Build the `release` preset first; the Python scripts run with [uv](https://docs.astral.sh/uv/).

```bash
./build/release/tiny_llm_bench neon
```

`tiny_llm_bench` takes one benchmark name: `triad`, `dead-loop`, `fma`, `matmul`, `matvec`, `neon` or `threads`. `neon` and `threads` exist only on ARM.

```bash
uv run bench/quality.py --models-directory models
```

`bench/quality.py` compares int8 with fp32 and `bench/decode_versions.py` measures tokens/s for each matmul version. The second takes the folder as `--models-dir` and, by default, also expects TinyLlama there as `tinyllama.bin`; add `--models stories110M` to skip it.

## Tests and CI

```bash
cmake --preset debug-asan
cmake --build --preset debug-asan
ctest --preset debug-asan
```

This preset builds with AddressSanitizer and UndefinedBehaviorSanitizer. The tests generate their own small files, so they need no model. A few extra tests run against real models when `TINY_LLM_MODEL_PATH` (stories110M), `TINY_LLM_TINYLLAMA_PATH` and `TINY_LLM_TOKENIZER_PATH` are set; otherwise they are skipped.

CI runs the same preset on Linux with clang 18 and gcc 14 on x86, and with gcc 14 on ARM, where the NEON code is tested. It also checks the formatting with clang-format.

## Design principles

- **Explicit ownership.** Every buffer has exactly one owner. The fp32 weights belong to the memory-mapped file; everything else looks at them through views.
- **Two error styles.** Broken invariants (bugs) abort through an always-on check; environment errors (a missing or truncated file) throw an exception that is caught once in `main`. See [docs/error-handling.md](docs/error-handling.md).
- **No warning is harmless.** Strict warnings are errors, and development builds run under the sanitizers.

## Layout

```text
apps/               the tiny_llm command-line program
include/tiny_llm/   public headers
src/                implementation of the engine
bench/              benchmark program, roofline, speed and quality scripts
tests/              GoogleTest tests
docs/               design notes
.github/workflows/  CI
```

## Acknowledgements

The checkpoint format and the reference implementation come from Andrej Karpathy's [llama2.c](https://github.com/karpathy/llama2.c). The int8 format follows its `runq.c`, and the speed reference is [llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

[MIT](LICENSE).
