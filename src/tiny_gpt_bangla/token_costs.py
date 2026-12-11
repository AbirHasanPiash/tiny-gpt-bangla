"""Measure what the same sentences cost in tokens, in English and in Bangla.

uv run --env-file .env python -m tiny_gpt_bangla.token_costs
Tokenizers that need a key are skipped when the key is missing.
"""

import argparse
import json
import os
import random
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import tiktoken

from tiny_gpt_bangla.bpe import BPETokenizer

CountTokens = Callable[[str], int]


def bootstrap_ratio(
    english: list[int], bangla: list[int], resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% bootstrap interval for total Bangla tokens / total English tokens."""
    rng = random.Random(seed)
    indices = range(len(english))
    ratios = []
    for _ in range(resamples):
        sample = rng.choices(indices, k=len(english))
        ratios.append(sum(bangla[i] for i in sample) / sum(english[i] for i in sample))
    ratios.sort()
    return ratios[int(0.025 * resamples)], ratios[int(0.975 * resamples)]


@dataclass(frozen=True)
class Row:
    name: str
    english_mean: float
    bangla_mean: float
    ratio: float
    low: float
    high: float


def measure(name: str, count: CountTokens, pairs: list[dict[str, str]]) -> Row:
    english = [count(pair["en"]) for pair in pairs]
    bangla = [count(pair["bn"]) for pair in pairs]
    low, high = bootstrap_ratio(english, bangla)
    return Row(
        name,
        statistics.fmean(english),
        statistics.fmean(bangla),
        sum(bangla) / sum(english),
        low,
        high,
    )


def my_bpe(path: Path) -> CountTokens:
    tokenizer = BPETokenizer.load(path)
    return lambda text: len(tokenizer.encode(text))


def openai_o200k() -> CountTokens:
    encoding = tiktoken.get_encoding("o200k_base")
    return lambda text: len(encoding.encode(text))


def without_wrapper(count: CountTokens) -> CountTokens:
    """Remove the fixed tokens an API adds to every request, so only the text is counted.

    A token-counting API counts a whole request, not just the text. Claude adds a message
    wrapper, and gemini-4-hydrogen counts the one-letter text "a" as 35 tokens. Left in,
    the same overhead lands on both languages and pulls the Bangla / English ratio toward 1.
    """
    wrapper = count("a") - 1
    return lambda text: count(text) - wrapper


def gemini(model: str) -> CountTokens:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return without_wrapper(
        lambda text: client.models.count_tokens(model=model, contents=text).total_tokens
    )


def claude(model: str) -> CountTokens:
    from anthropic import Anthropic

    client = Anthropic()

    def count(text: str) -> int:
        messages = [{"role": "user", "content": text}]
        return client.messages.count_tokens(model=model, messages=messages).input_tokens

    return without_wrapper(count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pairs", type=Path, default=Path("data/sentence_pairs.jsonl"))
    parser.add_argument("--bpe", type=Path, default=Path("runs/bpe.json"))
    parser.add_argument("--out", type=Path, default=Path("evals/token_costs.md"))
    parser.add_argument("--gemini-model", default="gemini-4-hydrogen")
    parser.add_argument("--claude-model", default="claude-haiku-5-5")
    args = parser.parse_args()

    with args.pairs.open(encoding="utf-8") as file:
        pairs = [json.loads(line) for line in file]

    tokenizers: dict[str, CountTokens] = {
        "my BPE (trained on mixed text)": my_bpe(args.bpe),
        "OpenAI o200k_base": openai_o200k(),
    }
    if os.getenv("GEMINI_API_KEY"):
        tokenizers[args.gemini_model] = gemini(args.gemini_model)
    if os.getenv("ANTHROPIC_API_KEY"):
        tokenizers[args.claude_model] = claude(args.claude_model)

    lines = [
        f"Sentences: {len(pairs)} English/Bangla pairs from FLORES. Intervals: 95% bootstrap.",
        "API counts exclude the fixed tokens each request adds, so only the sentence is counted.",
        "",
        "| Tokenizer | English tokens/sentence | Bangla tokens/sentence | Bangla / English | 95% CI |",
        "|---|---|---|---|---|",
    ]
    for name, count in tokenizers.items():
        row = measure(name, count, pairs)
        lines.append(
            f"| {row.name} | {row.english_mean:.1f} | {row.bangla_mean:.1f} "
            f"| {row.ratio:.2f}x | {row.low:.2f}-{row.high:.2f} |"
        )
    report = "\n".join(lines) + "\n"
    args.out.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
