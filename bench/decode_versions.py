"""Measures the decode speed of the engine with each matmul version, next to the memory ceiling.

Runs `tiny_llm` with temperature 0 on each model, once per (version, thread count) and
repetition, reads the tok/s the engine prints to stderr and prints one Markdown table per model.

Run from anywhere, after `cmake --build --preset release`:
    python3 bench/decode_versions.py
    python3 bench/decode_versions.py --repetitions 1 --models stories110M
"""

import argparse
import os
import subprocess
from pathlib import Path

REPOSITORY_ROOT: Path = Path(__file__).resolve().parent.parent

# The release build: under debug-asan it would measure the sanitizers.
ENGINE_PATH: Path = REPOSITORY_ROOT / "build" / "release" / "tiny_llm"

# Where the llama2.c checkpoints and tokenizer live (outside the repository, never versioned).
DEFAULT_MODELS_DIRECTORY: Path = Path.home() / "projects" / "external-code-ai-systems-journey" / "llama2.c"

TOKENIZER_FILE_NAME: str = "tokenizer.bin"

# Model name -> (checkpoint file name, positions to generate). TinyLlama gets fewer: with the
# baseline matmul it runs at about 2 tok/s.
MODELS: dict[str, tuple[str, int]] = {
    "stories110M": ("stories110M.bin", 256),
    "TinyLlama": ("tinyllama.bin", 40),
}

# (matmul version, OMP_NUM_THREADS). Only parallel uses the threads; parallel also runs with all
# 10 cores, to see what the efficiency cores add (block 3, step 6).
RUNS: list[tuple[str, int]] = [
    ("baseline", 4),
    ("neon", 4),
    ("parallel", 4),
    ("parallel", 10),
]

# Copied by hand from block 3, step 6: triad with 4 threads, ≈ 90 GB/s. Triad moves 16 bytes per
# element, not the 12 it counts (write-allocate), so the bytes really read reach ≈ 123 GB/s. The
# decode only reads weights, so its ceiling is closer to the second.
TRIAD_BANDWIDTH_GB_PER_SECOND: float = 90.0
READ_BANDWIDTH_GB_PER_SECOND: float = 123.0

# The line the engine prints to stderr after generating, as run.c does.
TOKENS_PER_SECOND_PREFIX: str = "achieved tok/s: "


def measure_tokens_per_second(
    checkpoint_path: Path, tokenizer_path: Path, steps: int, version: str, thread_count: int
) -> float:
    """Runs the engine once and returns the tok/s it reports.

    The engine starts its timer after position 0, so paging in the mapped weights is not counted.
    """
    environment: dict[str, str] = {**os.environ, "OMP_NUM_THREADS": str(thread_count)}
    command: list[str] = [
        str(ENGINE_PATH),
        str(checkpoint_path),
        "-z", str(tokenizer_path),
        "-t", "0",
        "-n", str(steps),
        "-k", version,
    ]
    result = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
    for line in result.stderr.splitlines():
        if line.startswith(TOKENS_PER_SECOND_PREFIX):
            return float(line.removeprefix(TOKENS_PER_SECOND_PREFIX))
    raise RuntimeError(f"no tok/s line in the output of {' '.join(command)}:\n{result.stderr}")


def ceiling_tokens_per_second(checkpoint_path: Path, bandwidth_gb_per_second: float) -> float:
    """The tok/s if every token only had to read all the weights once at this bandwidth.

    The checkpoint size stands for the bytes of weights per token: the header is 28 bytes, and
    the KV cache read per token is small next to the weights.
    """
    bytes_per_token: int = checkpoint_path.stat().st_size
    return bandwidth_gb_per_second * 1e9 / bytes_per_token


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIRECTORY)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    arguments = parser.parse_args()

    if not ENGINE_PATH.exists():
        raise SystemExit(f"{ENGINE_PATH} does not exist: cmake --build --preset release")
    tokenizer_path: Path = arguments.models_dir / TOKENIZER_FILE_NAME

    for model_name in arguments.models:
        checkpoint_file_name, steps = MODELS[model_name]
        checkpoint_path: Path = arguments.models_dir / checkpoint_file_name
        read_ceiling: float = ceiling_tokens_per_second(checkpoint_path, READ_BANDWIDTH_GB_PER_SECOND)
        triad_ceiling: float = ceiling_tokens_per_second(checkpoint_path, TRIAD_BANDWIDTH_GB_PER_SECOND)

        print(f"\n### {model_name}: {checkpoint_path.stat().st_size / 1e9:.2f} GB per token, -n {steps}\n")
        print(
            f"Memory ceiling: {triad_ceiling:.1f} tok/s at {TRIAD_BANDWIDTH_GB_PER_SECOND:.0f} GB/s"
            f" (triad), {read_ceiling:.1f} tok/s at {READ_BANDWIDTH_GB_PER_SECOND:.0f} GB/s (read only).\n"
        )
        print("| Version | Threads | Runs (tok/s) | Mean (tok/s) | % of read ceiling |")
        print("| --- | --- | --- | --- | --- |")
        for version, thread_count in RUNS:
            measurements: list[float] = [
                measure_tokens_per_second(checkpoint_path, tokenizer_path, steps, version, thread_count)
                for _ in range(arguments.repetitions)
            ]
            mean: float = sum(measurements) / len(measurements)
            runs_text: str = ", ".join(f"{value:.1f}" for value in measurements)
            print(
                f"| {version} | {thread_count} | {runs_text} | {mean:.1f} |"
                f" {100 * mean / read_ceiling:.0f} % |",
                flush=True,
            )


if __name__ == "__main__":
    main()
