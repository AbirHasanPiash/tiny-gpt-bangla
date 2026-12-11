"""A byte-pair-encoding tokenizer, from "Let's build the GPT Tokenizer", made Bangla-aware."""

import argparse
import heapq
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import regex

# Tokens never cross these boundaries. Like GPT-2, a piece keeps its leading space, so " the"
# is learned as one unit instead of paying for a separate space token before every word.
# GPT-2's pattern uses \p{L}+ for words, and that cuts a Bangla word at every vowel sign,
# because vowel signs are marks (\p{M}), not letters. So marks are included here.
PIECES = regex.compile(r" ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{M}\p{N}]+|\s+")

Pair = tuple[int, int]


def merge(ids: list[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`, left to right."""
    merged: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2
        else:
            merged.append(ids[i])
            i += 1
    return merged


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[Pair, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._cache: dict[str, list[int]] = {}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn `vocab_size - 256` merges from text.

        The video's version rescans the whole text for every merge. This one works on the
        distinct pieces of text with their counts, and only touches pieces that contain
        the pair being merged, so a few thousand merges on 2 MB take seconds.
        """
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")
        piece_counts = Counter(PIECES.findall(text))
        pieces = [list(piece.encode("utf-8")) for piece in piece_counts]
        counts = list(piece_counts.values())

        pair_counts: Counter[Pair] = Counter()
        where: defaultdict[Pair, set[int]] = defaultdict(set)
        for index, ids in enumerate(pieces):
            for pair in pairwise(ids):
                pair_counts[pair] += counts[index]
                where[pair].add(index)

        # A max-heap with lazy deletion: stale entries are skipped when popped.
        heap = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(heap)

        for new_id in range(256, vocab_size):
            best = None
            while heap:
                negative_count, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -negative_count:
                    best = pair
                    break
            if best is None or pair_counts[best] < 2:
                break  # nothing left that is worth merging

            changed: set[Pair] = set()
            for index in sorted(where.pop(best)):
                old = pieces[index]
                if not any(pair == best for pair in pairwise(old)):
                    continue
                count = counts[index]
                for pair in pairwise(old):
                    pair_counts[pair] -= count
                    changed.add(pair)
                new = merge(old, best, new_id)
                pieces[index] = new
                for pair in pairwise(new):
                    pair_counts[pair] += count
                    where[pair].add(index)
                    changed.add(pair)

            pair_counts.pop(best, None)
            for pair in changed:
                count = pair_counts.get(pair, 0)
                if count > 0:
                    heapq.heappush(heap, (-count, pair))
                else:
                    pair_counts.pop(pair, None)

            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            if verbose and (new_id - 255) % 500 == 0:
                print(f"merge {new_id - 255}: {self.vocab[new_id]!r}")
        self._cache.clear()

    def _encode_piece(self, piece: str) -> list[int]:
        if piece in self._cache:
            return self._cache[piece]
        ids = list(piece.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the merge that was learned earliest, exactly as training did.
            pair = min(pairwise(ids), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [token for piece in PIECES.findall(text) for token in self._encode_piece(piece)]

    def decode(self, ids: list[int]) -> str:
        # "replace" because a token boundary can fall inside a multi-byte character.
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        rows = [[a, b, new_id] for (a, b), new_id in self.merges.items()]
        path.write_text(json.dumps({"merges": rows}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BPETokenizer:
        tokenizer = cls()
        for a, b, new_id in json.loads(path.read_text(encoding="utf-8"))["merges"]:
            tokenizer.merges[(a, b)] = new_id
            tokenizer.vocab[new_id] = tokenizer.vocab[a] + tokenizer.vocab[b]
        return tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BPE tokenizer on one text file.")
    parser.add_argument("--text", type=Path, default=Path("data/mixed.txt"))
    parser.add_argument("--vocab-size", type=int, default=20_000)
    parser.add_argument("--out", type=Path, default=Path("runs/bpe.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = BPETokenizer()
    tokenizer.train(args.text.read_text(encoding="utf-8"), args.vocab_size, verbose=True)
    tokenizer.save(args.out)
    print(f"{len(tokenizer.merges)} merges saved to {args.out}")


if __name__ == "__main__":
    main()
