"""Character-level text data: the vocabulary, the train/validation split and random batches."""

from pathlib import Path

import torch
from torch import Tensor


class CharCodec:
    """Maps each distinct character to an integer, and back."""

    def __init__(self, chars: list[str]) -> None:
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> CharCodec:
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def load_splits(path: Path, codec: CharCodec | None = None) -> tuple[Tensor, Tensor, CharCodec]:
    """Read a text file and split it 90/10 into train and validation tensors."""
    text = path.read_text(encoding="utf-8")
    codec = codec or CharCodec.from_text(text)
    data = torch.tensor(codec.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], codec


def get_batch(data: Tensor, batch_size: int, block_size: int, device: str) -> tuple[Tensor, Tensor]:
    """Random snippets (x) and the same snippets shifted one character right (y)."""
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
