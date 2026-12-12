"""The two opening cards of the demo video: what Bangla costs in tokens, as HTML pages.

uv run python -m tiny_gpt_bangla.cards
A browser shapes Bangla text correctly and a terminal may not, so this part of the demo is a
page. Every number comes from evals/token_costs.md and the files in data/ and runs/. Render
each page to a 1080 x 1080 picture with a headless browser.
"""

import argparse
import html
import json
import math
import unicodedata
from collections.abc import Callable
from pathlib import Path

import tiktoken

from tiny_gpt_bangla.bpe import BPETokenizer

REPO = "github.com/AbirHasanPiash/tiny-gpt-bangla"
Ratio = tuple[str, float, float, float]  # tokenizer, Bangla / English, 95% low, 95% high

STYLE = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: 1080px; height: 1080px; overflow: hidden; }
body {
  display: flex; flex-direction: column; gap: 30px; padding: 84px 84px 72px;
  background: #fff; color: #15201b;
  font-family: -apple-system, "Helvetica Neue", Arial, "Kohinoor Bangla", "Bangla Sangam MN",
    sans-serif;
}
.eyebrow { font-size: 22px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
  color: #00875f; }
h1 { font-size: 62px; line-height: 1.08; letter-spacing: -.02em; }
h2 { font-size: 44px; line-height: 1.12; letter-spacing: -.015em; }
.sub, .quote { font-size: 28px; line-height: 1.38; color: #3d4a44; }
.bars { position: relative; display: grid; gap: 44px; margin: 26px 0 34px; }
.row { display: grid; grid-template-columns: 250px 1fr; gap: 18px; align-items: center; }
.name b { display: block; font-size: 36px; }
.name code { font: 21px ui-monospace, "SF Mono", Menlo, monospace; color: #5b6b63; }
.track { position: relative; height: 66px; margin-right: 130px; }
.bar { position: absolute; top: 6px; left: 0; height: 54px; border-radius: 7px;
  background: #2f6fdb; }
.bar.mine { background: #00875f; }
.ci { position: absolute; top: 31px; height: 4px; background: #15201b; }
.val { position: absolute; top: 6px; font-size: 40px; font-weight: 700; line-height: 54px;
  white-space: nowrap; }
.one { position: absolute; top: -14px; bottom: -34px;
  left: calc(268px + (100% - 398px) * var(--one)); border-left: 2px dashed #9aa8a1; }
.one span { position: absolute; bottom: 0; left: 8px; font-size: 22px; color: #5b6b63;
  white-space: nowrap; }
.foot { margin-top: auto; display: flex; justify-content: space-between; gap: 24px;
  font-size: 21px; line-height: 1.4; color: #5b6b63; }
.label { font-size: 20px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: #5b6b63; margin-bottom: 6px; }
.chips { font-size: 32px; line-height: 1.7; }
.tok { display: inline-block; margin-right: 2px; padding: 0 7px; border-radius: 6px;
  background: #dfe8fb; line-height: 1.45; }
.tok:nth-child(even) { background: #f6e2bf; }
.tok.e { margin-right: 18px; }
"""


def read_ratios(path: Path) -> list[Ratio]:
    """(tokenizer, Bangla / English, low, high) from token_costs.md, largest ratio first."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 5 and cells[3].endswith("x"):
            low, high = (float(value) for value in cells[4].split("-"))
            rows.append((cells[0], float(cells[3][:-1]), low, high))
    return sorted(rows, key=lambda row: row[1], reverse=True)


def label(name: str, vocab_size: int) -> tuple[str, str]:
    """A short provider name, and the exact model or encoding underneath it."""
    if name.startswith("my BPE"):
        return "Mine", f"{vocab_size:,}-token BPE"
    if name.startswith("OpenAI "):
        return "OpenAI", name.removeprefix("OpenAI ")
    for provider in ("Claude", "Gemini"):
        if name.lower().startswith(provider.lower()):
            return provider, name
    return name, ""


def typical_pair(
    pairs: list[dict[str, str]], count: Callable[[str], int], max_chars: int
) -> dict[str, str]:
    """The short pair whose Bangla / English ratio is closest to the ratio over all pairs.

    Picked by a rule rather than by eye, so the example can't be a flattering one.
    """
    overall = sum(count(p["bn"]) for p in pairs) / sum(count(p["en"]) for p in pairs)
    short = [p for p in pairs if len(p["en"]) <= max_chars]
    return min(short, key=lambda p: abs(count(p["bn"]) / count(p["en"]) - overall))


def chips(pieces: list[str]) -> str:
    """One chip per token.

    The last token of a word gets a gap after it, so a word cut into several tokens shows as
    chips that touch. A token that starts with a vowel sign gets a dotted circle in front,
    the usual way to write a sign on its own.
    """
    spans = []
    for i, piece in enumerate(pieces):
        text = piece.strip(" ")
        if not text:
            text = "\u2423"  # a token that is only a space
        elif unicodedata.category(text[0]).startswith("M"):
            text = "\u25cc" + text
        ends_word = i + 1 < len(pieces) and pieces[i + 1].startswith(" ")
        kind = "tok e" if ends_word else "tok"
        spans.append(f'<span class="{kind}">{html.escape(text)}</span>')
    return "".join(spans)


def page(title: str, body: str) -> str:
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>{STYLE}</style></head>"
        f"<body>{body}</body></html>\n"
    )


def card_one(ratios: list[Ratio], vocab_size: int, pairs: int) -> str:
    """The result: Bangla / English for every tokenizer, with its 95% interval."""
    scale = math.ceil(max(high for *_, high in ratios) * 2) / 2
    worst = max(ratio for name, ratio, _, _ in ratios if not name.startswith("my BPE"))
    rows = []
    for name, ratio, low, high in ratios:
        provider, model = label(name, vocab_size)
        mine = " mine" if name.startswith("my BPE") else ""
        rows.append(
            f'<div class="row"><div class="name"><b>{html.escape(provider)}</b>'
            f"<code>{html.escape(model)}</code></div>"
            f'<div class="track"><div class="bar{mine}" style="width:{ratio / scale:.2%}"></div>'
            f'<div class="ci" style="left:{low / scale:.2%};width:{(high - low) / scale:.2%}">'
            f'</div><div class="val" style="left:calc({high / scale:.2%} + 14px)">'
            f"{ratio:.2f}&times;</div></div></div>"
        )
    body = (
        '<p class="eyebrow">tiny-gpt-bangla &middot; what Bangla costs in tokens</p>'
        f"<h1>The same sentence takes up to {worst:.1f}&times; as many tokens in Bangla.</h1>"
        f'<p class="sub">Bangla tokens &divide; English tokens, for the same {pairs} '
        "professionally translated sentences (FLORES). Thin lines: 95% intervals.</p>"
        f'<div class="bars" style="--one:{1 / scale:.4f}">{"".join(rows)}'
        '<div class="one"><span>1.0 = no gap</span></div></div>'
        f'<p class="foot"><span>Measured by the code in the repo</span><span>{REPO}</span></p>'
    )
    return page("What Bangla costs in tokens", body)


def card_two(english: str, rows: list[tuple[str, str, list[str]]], note: str) -> str:
    """One typical pair, token by token. Each row is (language, tokenizer, tokens)."""
    blocks = "".join(
        f'<div><p class="label">{html.escape(language)} &middot; {html.escape(tokenizer)} '
        f'&middot; {len(pieces)} tokens</p><p class="chips">{chips(pieces)}</p></div>'
        for language, tokenizer, pieces in rows
    )
    body = (
        '<p class="eyebrow">Why &middot; one typical pair</p>'
        "<h2>OpenAI's tokenizer cuts many Bangla words into pieces. Mine, trained on "
        "Bangla, keeps more of them whole.</h2>"
        f'<p class="quote">&ldquo;{html.escape(english)}&rdquo;</p>'
        f'{blocks}<p class="foot"><span>{note}</span></p>'
    )
    return page("One typical pair, token by token", body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--costs", type=Path, default=Path("evals/token_costs.md"))
    parser.add_argument("--pairs", type=Path, default=Path("data/sentence_pairs.jsonl"))
    parser.add_argument("--bpe", type=Path, default=Path("runs/bpe.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--max-chars", type=int, default=60, help="longest English sentence")
    args = parser.parse_args()

    with args.pairs.open(encoding="utf-8") as file:
        pairs = [json.loads(line) for line in file]
    encoding = tiktoken.get_encoding("o200k_base")
    bpe = BPETokenizer.load(args.bpe)
    vocab_size = 256 + len(bpe.merges)

    def o200k(text: str) -> list[str]:
        ids = encoding.encode(text)
        return [encoding.decode_single_token_bytes(i).decode("utf-8", "replace") for i in ids]

    def mine(text: str) -> list[str]:
        return [bpe.decode([i]) for i in bpe.encode(text)]

    def count(text: str) -> int:
        return len(encoding.encode(text))

    pair = typical_pair(pairs, count, args.max_chars)
    overall = sum(count(p["bn"]) for p in pairs) / sum(count(p["en"]) for p in pairs)
    rows = [
        ("English", "OpenAI o200k_base", o200k(pair["en"])),
        ("Bangla", "OpenAI o200k_base", o200k(pair["bn"])),
        ("Bangla", f"my {vocab_size:,}-token BPE", mine(pair["bn"])),
    ]
    note = (
        "Touching chips: one word cut into several tokens. Picked by rule: the short pair "
        f"whose ratio ({count(pair['bn']) / count(pair['en']):.2f}&times;) is closest to the "
        f"average ({overall:.2f}&times;). For the English, mine needs {len(mine(pair['en']))} "
        f"tokens to OpenAI's {count(pair['en'])}."
    )

    args.out.mkdir(parents=True, exist_ok=True)
    first, second = args.out / "card1.html", args.out / "card2.html"
    first.write_text(card_one(read_ratios(args.costs), vocab_size, len(pairs)), "utf-8")
    second.write_text(card_two(pair["en"], rows, note), "utf-8")
    print(f"Wrote {first} and {second}")


if __name__ == "__main__":
    main()
