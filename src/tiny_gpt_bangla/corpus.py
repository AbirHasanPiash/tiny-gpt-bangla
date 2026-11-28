"""Download the small text sources P0 needs into data/, which git ignores.

uv run python -m tiny_gpt_bangla.corpus
"""

import argparse
import json
import random
import unicodedata
from pathlib import Path

import httpx

SHAKESPEARE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
ROWS_API = "https://datasets-server.huggingface.co/rows"


def nfc(text: str) -> str:
    """Normalise to NFC, so the same visible Bangla word always has the same code points."""
    return unicodedata.normalize("NFC", text)


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    """One page (at most 100 rows) from Hugging Face's dataset viewer API."""
    params = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    }
    response = httpx.get(ROWS_API, params=params, timeout=60)
    response.raise_for_status()
    return [item["row"] for item in response.json()["rows"]]


def download_shakespeare(path: Path) -> None:
    response = httpx.get(SHAKESPEARE, timeout=60, follow_redirects=True)
    response.raise_for_status()
    path.write_text(response.text, encoding="utf-8")


def download_wikipedia(lang: str, chars: int, path: Path) -> None:
    """Collect `chars` characters of Wikipedia (CC BY-SA), at most 4,000 from each article."""
    collected: list[str] = []
    total = offset = 0
    while total < chars:
        rows = fetch_rows("wikimedia/wikipedia", f"20231101.{lang}", "train", offset, 100)
        if not rows:
            break
        offset += len(rows)
        for row in rows:
            body = nfc(row["text"])[:4000]
            collected.append(body)
            total += len(body)
    path.write_text("\n\n".join(collected), encoding="utf-8")


def download_sentence_pairs(count: int, seed: int, path: Path) -> None:
    """Professionally translated English/Bangla pairs from FLORES (CC BY-SA 4.0)."""
    rows: list[dict] = []
    for offset in range(0, 900, 100):
        rows += fetch_rows("mteb/flores", "default", "dev", offset, 100)
    pairs = [
        {"en": nfc(row["eng_Latn"]), "bn": nfc(row["ben_Beng"])}
        for row in rows
        if row["eng_Latn"] and row["ben_Beng"]
    ]
    random.Random(seed).shuffle(pairs)
    with path.open("w", encoding="utf-8") as file:
        for pair in pairs[:count]:
            file.write(json.dumps(pair, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("data"))
    parser.add_argument("--wiki-chars", type=int, default=1_000_000)
    args = parser.parse_args()
    args.dir.mkdir(exist_ok=True)
    download_shakespeare(args.dir / "shakespeare.txt")
    download_wikipedia("bn", args.wiki_chars, args.dir / "wiki_bn.txt")
    download_wikipedia("en", args.wiki_chars, args.dir / "wiki_en.txt")
    download_sentence_pairs(200, seed=42, path=args.dir / "sentence_pairs.jsonl")
    mixed = "\n\n".join(
        (args.dir / name).read_text(encoding="utf-8") for name in ("wiki_bn.txt", "wiki_en.txt")
    )
    (args.dir / "mixed.txt").write_text(mixed, encoding="utf-8")
    for path in sorted(args.dir.iterdir()):
        print(f"{path.name:24} {path.stat().st_size / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()
