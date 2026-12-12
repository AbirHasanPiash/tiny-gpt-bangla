"""The properties a correct GPT must have, checked on a tiny model on the CPU."""

import torch

from tiny_gpt_bangla.model import GPT, GPTConfig, generate, sample_next

CFG = GPTConfig(vocab_size=20, block_size=16, n_embd=24, n_head=3, n_layer=2, dropout=0.0)


def make_model() -> GPT:
    torch.manual_seed(7)
    return GPT(CFG).eval()


def test_output_shape_and_loss() -> None:
    model = make_model()
    idx = torch.randint(0, 20, (4, 10))
    logits, loss, _ = model(idx, idx)
    assert logits.shape == (4, 10, 20)
    assert loss is not None
    # An untrained model is close to guessing uniformly: loss near ln(vocab_size).
    assert abs(loss.item() - torch.log(torch.tensor(20.0)).item()) < 0.5


def test_a_token_cannot_see_the_future() -> None:
    model = make_model()
    idx = torch.randint(0, 20, (1, 12))
    changed = idx.clone()
    changed[0, 8:] = (changed[0, 8:] + 1) % 20
    before, _, _ = model(idx)
    after, _, _ = model(changed)
    assert torch.equal(before[0, :8], after[0, :8])
    assert not torch.equal(before[0, 8:], after[0, 8:])


def test_cache_gives_the_same_logits_as_a_full_forward_pass() -> None:
    model = make_model()
    idx = torch.randint(0, 20, (1, 12))
    full, _, _ = model(idx)
    logits, _, past = model(idx[:, :5])
    for i in range(5, 12):
        logits, _, past = model(idx[:, i : i + 1], past=past)
        assert torch.allclose(logits[0, -1], full[0, i], atol=1e-5)


def test_cached_and_uncached_generation_match_within_the_window() -> None:
    model = make_model()
    start = torch.tensor([[1, 2, 3]])
    plain = generate(model, start, 13, use_cache=False, temperature=0)
    cached = generate(model, start, 13, use_cache=True, temperature=0)
    assert plain.tolist() == cached.tolist()


def test_generation_keeps_going_past_the_window() -> None:
    model = make_model()
    out = generate(model, torch.tensor([[0]]), 50, use_cache=True, temperature=0.8)
    assert out.shape == (1, 51)


def test_top_k_only_samples_the_k_best() -> None:
    logits = torch.tensor([[5.0, 4.0, 3.0, -9.0, -9.0]])
    picks = {sample_next(logits, top_k=2).item() for _ in range(200)}
    assert picks <= {0, 1}


def test_top_p_keeps_only_enough_tokens_and_never_none() -> None:
    logits = torch.tensor([[10.0, 0.0, 0.0]])
    assert {sample_next(logits, top_p=0.9).item() for _ in range(200)} == {0}
    assert sample_next(torch.tensor([[1.0, 1.0]]), top_p=0.0001).item() in {0, 1}


def test_zero_temperature_is_greedy() -> None:
    assert sample_next(torch.tensor([[0.0, 3.0, 1.0]]), temperature=0).item() == 1


def test_on_token_streams_every_new_token_in_order() -> None:
    model = make_model()
    seen: list[int] = []
    out = generate(model, torch.tensor([[1, 2, 3]]), 20, temperature=0, on_token=seen.append)
    assert seen == out[0, 3:].tolist()
