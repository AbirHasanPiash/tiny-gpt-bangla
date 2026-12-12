"""The demo must print exactly what the model generates."""

import pytest
import torch

from tiny_gpt_bangla.demo import same_start, stream
from tiny_gpt_bangla.model import GPT, GPTConfig, generate

CFG = GPTConfig(vocab_size=20, block_size=16, n_embd=24, n_head=3, n_layer=2, dropout=0.0)
CHARS = [chr(ord("a") + i) for i in range(20)]


def make_model() -> GPT:
    torch.manual_seed(7)
    return GPT(CFG).eval()


def test_same_start() -> None:
    assert same_start([1, 2, 3, 4], [1, 2, 9, 4]) == 2
    assert same_start([1, 2], [1, 2, 3]) == 2
    assert same_start([], [1]) == 0


def test_stream_prints_what_generate_returns(capsys: pytest.CaptureFixture[str]) -> None:
    model = make_model()
    ids, speed = stream(model, CHARS, use_cache=True, new_tokens=30, seed=3)
    assert capsys.readouterr().out == "".join(CHARS[i] for i in ids) + "\n"
    torch.manual_seed(3)
    out = generate(model, torch.zeros((1, 1), dtype=torch.long), 30, temperature=0.8)
    assert ids == out[0, 1:].tolist()
    assert speed > 0


def test_the_cache_does_not_change_the_text_within_one_window() -> None:
    model = make_model()
    window = CFG.block_size
    plain, _ = stream(model, CHARS, use_cache=False, new_tokens=window, seed=5, temperature=0)
    cached, _ = stream(model, CHARS, use_cache=True, new_tokens=window, seed=5, temperature=0)
    assert same_start(plain, cached) == window
