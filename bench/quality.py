# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Measures how much quality int8 loses against fp32, on the same 20 prompts.

For each prompt in bench/quality_prompts.txt, runs `tiny_llm` with temperature 0 and `-l`
(the engine writes one record per position: the input token as int32, then vocab_size float32
logits) and computes three measures:

1. Free generation, fp32 and int8 each on its own text: how many generated tokens are equal
   before the two texts diverge.
2. Fixed input: fp32's text is given as the prompt to both formats, so both see the same tokens
   at every position. Top-1 agreement: the fraction of positions where both pick the same token.
3. On the same fixed input: the largest and the mean absolute difference between the logits.

Positions are compared only while both files have the same input token, which with the fixed
input covers the whole prompt. Logits files go to a temporary directory and are deleted.

Run from the repository root, after `cmake --build --preset release`:
    uv run bench/quality.py
    uv run bench/quality.py --model TinyLlama --steps 64
"""

import argparse
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPOSITORY_ROOT: Path = Path(__file__).resolve().parent.parent

# The release build: under debug-asan it would be many times slower, with the same logits.
ENGINE_PATH: Path = REPOSITORY_ROOT / "build" / "release" / "tiny_llm"

PROMPTS_PATH: Path = REPOSITORY_ROOT / "bench" / "quality_prompts.txt"

# Where the llama2.c checkpoints and tokenizer live (outside the repository, never versioned).
DEFAULT_MODELS_DIRECTORY: Path = (
    Path.home() / "projects" / "external-code-ai-systems-journey" / "llama2.c"
)

TOKENIZER_FILE_NAME: str = "tokenizer.bin"

MODEL_FILE_NAMES: dict[str, str] = {
    "stories110M": "stories110M.bin",
    "TinyLlama": "tinyllama.bin",
}

# The begin token: position 0 of every run, and what decode strips the leading space after.
BEGIN_TOKEN: int = 1

# The checkpoint header: seven int32, the sixth is vocab_size (negative when the classifier
# is not shared with the embedding table, which only changes the sign).
CONFIG_FORMAT: str = "<7i"
VOCAB_SIZE_INDEX: int = 5

# The prediction the guide asks for: same text over the first this many generated tokens.
SAME_TEXT_TOKENS: int = 32

# Byte tokens are written <0x0A> in tokenizer.bin; decode turns them into the byte itself.
BYTE_TOKEN_PATTERN: re.Pattern[bytes] = re.compile(rb"^<0x([0-9A-F]{2})>$")


@dataclass
class Divergence:
    """Where free generation first differs, with what each format preferred there."""

    context: str  # the last generated tokens both formats share, as text
    fp32_first: tuple[str, float]  # fp32's most likely token and its logit
    fp32_second: tuple[str, float]  # fp32's second most likely token and its logit
    int8_first: tuple[str, float]  # int8's most likely token and its logit


@dataclass
class PromptResult:
    """The three measures for one prompt."""

    prompt: str
    equal_tokens: int  # generated tokens equal before divergence
    # Generated tokens fp32 produced: the most equal_tokens can be.
    generated_tokens: int
    top1_agreement: float  # fraction of fixed-input positions with the same top-1
    max_difference: float  # largest |fp32 − int8| over every logit of every position
    mean_difference: float  # mean |fp32 − int8| over every logit of every position
    compared_positions: int  # positions the fixed-input measures cover
    divergence: Divergence | None  # None when the texts never differ


def read_vocab_size(checkpoint_path: Path) -> int:
    """Reads vocab_size from the checkpoint header."""
    with checkpoint_path.open("rb") as checkpoint:
        header = struct.unpack(
            CONFIG_FORMAT, checkpoint.read(struct.calcsize(CONFIG_FORMAT))
        )
    return abs(header[VOCAB_SIZE_INDEX])


def read_vocabulary(tokenizer_path: Path, vocab_size: int) -> list[bytes]:
    """Reads the text of each token: an int32 max length, then per token a float32 score,
    an int32 length and that many bytes. The scores are not needed here."""
    vocabulary: list[bytes] = []
    with tokenizer_path.open("rb") as tokenizer:
        tokenizer.read(4)  # max_token_length
        for _ in range(vocab_size):
            tokenizer.read(4)  # score
            (length,) = struct.unpack("<i", tokenizer.read(4))
            vocabulary.append(tokenizer.read(length))
    return vocabulary


def decode(vocabulary: list[bytes], previous_token: int, token: int) -> bytes:
    """The bytes of `token`, with the engine's two rules: no leading space right after the
    begin token, and <0xNN> tokens are the byte NN."""
    piece = vocabulary[token]
    if previous_token == BEGIN_TOKEN and piece.startswith(b" "):
        piece = piece[1:]
    byte_match = BYTE_TOKEN_PATTERN.match(piece)
    if byte_match is not None:
        return bytes([int(byte_match.group(1), 16)])
    return piece


def run_engine(
    engine_path: Path,
    model_path: Path,
    tokenizer_path: Path,
    prompt: str,
    weight_format: str,
    matmul_version: str,
    steps: int,
    logits_path: Path,
) -> str:
    """Runs the engine with temperature 0 and -l; returns stdout without its final newline."""
    command = [
        str(engine_path), str(model_path),
        "-z", str(tokenizer_path),
        "-i", prompt,
        "-t", "0",
        "-n", str(steps),
        "-k", matmul_version,
        "-q", weight_format,
        "-l", str(logits_path),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command)} exited with {result.returncode}:\n"
            f"{result.stderr.decode('utf-8', errors='replace')}"
        )
    # surrogateescape: a byte that is not valid UTF-8 survives the trip back into argv.
    return result.stdout.decode("utf-8", errors="surrogateescape").removesuffix("\n")


def read_logits(path: Path, vocab_size: int) -> np.ndarray:
    """Reads the logits file: one record per position, the input token then the logits."""
    record = np.dtype([("token", "<i4"), ("logits", "<f4", (vocab_size,))])
    if path.stat().st_size % record.itemsize != 0:
        raise ValueError(
            f"{path}: {path.stat().st_size} bytes is not a whole number of "
            f"{record.itemsize}-byte records"
        )
    return np.fromfile(path, dtype=record)


def shared_prefix(first: np.ndarray, second: np.ndarray) -> int:
    """How many positions, from the start, have the same input token in both files."""
    length = min(len(first), len(second))
    different = np.nonzero(first["token"][:length] != second["token"][:length])[0]
    return int(different[0]) if len(different) > 0 else length


def prompt_positions(vocabulary: list[bytes], tokens: np.ndarray, prompt: str) -> int:
    """Positions taken by the prompt: the begin token plus the tokens whose text covers it."""
    prompt_length = len(prompt.encode("utf-8", errors="surrogateescape"))
    covered = 0
    position = 1
    while covered < prompt_length and position < len(tokens):
        covered += len(
            decode(vocabulary, int(tokens[position - 1]), int(tokens[position]))
        )
        position += 1
    return position


def compare(first: np.ndarray, second: np.ndarray) -> tuple[float, float, float, int]:
    """Top-1 agreement, max and mean absolute logit difference over the shared positions."""
    positions = shared_prefix(first, second)
    first_logits = first["logits"][:positions].astype(np.float64)
    second_logits = second["logits"][:positions].astype(np.float64)
    same_top1 = np.argmax(first_logits, axis=1) == np.argmax(second_logits, axis=1)
    difference = np.abs(first_logits - second_logits)
    return (
        float(same_top1.mean()),
        float(difference.max()),
        float(difference.mean()),
        positions,
    )


def describe_divergence(
    vocabulary: list[bytes],
    fp32_rows: np.ndarray,
    int8_rows: np.ndarray,
    first_generated: int,
    divergence_position: int,
) -> Divergence:
    """What each format preferred at the last position both computed from the same input."""
    row = divergence_position - 1
    fp32_logits = fp32_rows["logits"][row]
    int8_logits = int8_rows["logits"][row]
    fp32_order = np.argsort(fp32_logits)[::-1]
    int8_best = int(np.argmax(int8_logits))
    previous = int(fp32_rows["token"][row])

    def piece(token: int) -> str:
        return decode(vocabulary, previous, token).decode("utf-8", errors="replace")

    tokens = [int(token) for token in fp32_rows["token"][:divergence_position]]
    context_start = max(first_generated, divergence_position - 8)
    context = b"".join(
        decode(vocabulary, tokens[position - 1], tokens[position])
        for position in range(context_start, divergence_position)
    ).decode("utf-8", errors="replace")
    return Divergence(
        context=context,
        fp32_first=(piece(int(fp32_order[0])), float(fp32_logits[fp32_order[0]])),
        fp32_second=(piece(int(fp32_order[1])), float(fp32_logits[fp32_order[1]])),
        int8_first=(piece(int8_best), float(int8_logits[int8_best])),
    )


def measure_prompt(
    prompt: str,
    arguments: argparse.Namespace,
    model_path: Path,
    tokenizer_path: Path,
    vocab_size: int,
    vocabulary: list[bytes],
    directory: Path,
) -> PromptResult:
    """The free run and the fixed-input run of one prompt, in both formats."""

    def run(run_prompt: str, weight_format: str, name: str) -> tuple[str, np.ndarray]:
        logits_path = directory / f"{name}-{weight_format}.bin"
        text = run_engine(
            arguments.engine,
            model_path,
            tokenizer_path,
            run_prompt,
            weight_format,
            arguments.matmul_version,
            arguments.steps,
            logits_path,
        )
        rows = read_logits(logits_path, vocab_size)
        logits_path.unlink()
        return text, rows

    # 1. Free generation: each format continues the prompt on its own.
    fp32_text, fp32_free = run(prompt, "fp32", "free")
    _, int8_free = run(prompt, "int8", "free")
    first_generated = prompt_positions(vocabulary, fp32_free["token"], prompt)
    divergence_position = shared_prefix(fp32_free, int8_free)
    # One may also end earlier than the other, with the begin token.
    texts_differ = divergence_position < max(len(fp32_free), len(int8_free))
    divergence = (
        describe_divergence(
            vocabulary, fp32_free, int8_free, first_generated, divergence_position
        )
        if texts_differ and divergence_position > first_generated
        else None
    )

    # 2 and 3. Fixed input: fp32's whole text (it starts with the prompt) as the prompt of both.
    _, fp32_fixed = run(fp32_text, "fp32", "fixed")
    _, int8_fixed = run(fp32_text, "int8", "fixed")
    top1, max_difference, mean_difference, positions = compare(fp32_fixed, int8_fixed)

    return PromptResult(
        prompt=prompt,
        equal_tokens=max(0, divergence_position - first_generated),
        generated_tokens=max(0, len(fp32_free) - first_generated),
        top1_agreement=top1,
        max_difference=max_difference,
        mean_difference=mean_difference,
        compared_positions=positions,
        divergence=divergence,
    )


def print_tables(model: str, results: list[PromptResult]) -> None:
    """One row per prompt, then the summary, both in Markdown."""
    print(f"\n### {model}: fp32 frente a int8, temperatura 0\n")
    print("| Entrada | Tokens iguales | Top-1 | Dif. máx. | Dif. media | Posiciones |")
    print("| --- | --- | --- | --- | --- | --- |")
    for result in results:
        print(
            f"| {result.prompt} | {result.equal_tokens} de {result.generated_tokens} "
            f"| {result.top1_agreement:.3f} | {result.max_difference:.3f} "
            f"| {result.mean_difference:.4f} | {result.compared_positions} |"
        )

    equal_tokens = np.array([result.equal_tokens for result in results])
    top1 = np.array([result.top1_agreement for result in results])
    same_text = sum(
        result.equal_tokens >= min(SAME_TEXT_TOKENS, result.generated_tokens)
        for result in results
    )
    print("\n| Medida | Media | Peor |")
    print("| --- | --- | --- |")
    print(
        f"| Tokens iguales hasta divergir | {equal_tokens.mean():.1f} | {equal_tokens.min()} |"
    )
    print(f"| Top-1 con la entrada fija | {top1.mean():.4f} | {top1.min():.4f} |")
    print(
        f"| Dif. de logits máxima | {np.mean([r.max_difference for r in results]):.3f} "
        f"| {max(r.max_difference for r in results):.3f} |"
    )
    print(
        f"| Dif. de logits media | {np.mean([r.mean_difference for r in results]):.4f} "
        f"| {max(r.mean_difference for r in results):.4f} |"
    )
    print(
        f"\nMismo texto en los primeros {SAME_TEXT_TOKENS} tokens: {same_text} de {len(results)}"
    )

    diverged = [result for result in results if result.divergence is not None]
    if diverged:
        # The point of the guide's toy example: int8 changes the text where fp32 hesitates.
        print("\n| Entrada | Tras | fp32: primero y segundo | Margen | int8 elige |")
        print("| --- | --- | --- | --- | --- |")
        for result in sorted(diverged, key=lambda result: result.equal_tokens):
            found = result.divergence
            assert found is not None
            print(
                f"| {result.prompt} | {result.equal_tokens} "
                f"| {found.fp32_first[0]!r} / {found.fp32_second[0]!r} "
                f"| {found.fp32_first[1] - found.fp32_second[1]:.3f} "
                f"| {found.int8_first[0]!r} |"
            )

        earliest = min(diverged, key=lambda result: result.equal_tokens)
        divergence = earliest.divergence
        assert divergence is not None
        margin = divergence.fp32_first[1] - divergence.fp32_second[1]
        print(
            f"\nDivergencia más temprana: «{earliest.prompt}», tras {earliest.equal_tokens} tokens"
        )
        print(f"  contexto: …{divergence.context!r}")
        print(
            f"  fp32: {divergence.fp32_first[0]!r} {divergence.fp32_first[1]:.3f}, "
            f"segundo {divergence.fp32_second[0]!r} {divergence.fp32_second[1]:.3f} "
            f"(margen {margin:.3f})"
        )
        print(f"  int8: {divergence.int8_first[0]!r} {divergence.int8_first[1]:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", choices=sorted(MODEL_FILE_NAMES), default="stories110M"
    )
    parser.add_argument("--steps", type=int, default=128, help="positions per run (-n)")
    parser.add_argument(
        "--matmul-version", default="parallel", help="-k for both formats"
    )
    parser.add_argument("--engine", type=Path, default=ENGINE_PATH)
    parser.add_argument(
        "--models-directory", type=Path, default=DEFAULT_MODELS_DIRECTORY
    )
    parser.add_argument("--prompts", type=Path, default=PROMPTS_PATH)
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N prompts"
    )
    arguments = parser.parse_args()

    model_path = arguments.models_directory / MODEL_FILE_NAMES[arguments.model]
    tokenizer_path = arguments.models_directory / TOKENIZER_FILE_NAME
    vocab_size = read_vocab_size(model_path)
    vocabulary = read_vocabulary(tokenizer_path, vocab_size)
    prompts = [
        line for line in arguments.prompts.read_text().splitlines() if line.strip()
    ]
    prompts = prompts[: arguments.limit]

    results: list[PromptResult] = []
    with tempfile.TemporaryDirectory() as directory:
        for index, prompt in enumerate(prompts, start=1):
            print(f"[{index}/{len(prompts)}] {prompt}", flush=True)
            results.append(
                measure_prompt(
                    prompt,
                    arguments,
                    model_path,
                    tokenizer_path,
                    vocab_size,
                    vocabulary,
                    Path(directory),
                )
            )
    print_tables(arguments.model, results)


if __name__ == "__main__":
    main()
