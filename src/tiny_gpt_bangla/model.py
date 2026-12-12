"""A small character-level GPT with a KV cache, in the shape "Let's build GPT" builds it."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# cache[block][head] = (keys, values) for every token seen so far.
KVCache = list[list[tuple[Tensor, Tensor]]]


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 256  # the longest context the model can look at
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2


class Head(nn.Module):
    """One head of masked self-attention."""

    def __init__(self, cfg: GPTConfig, head_size: int) -> None:
        super().__init__()
        self.key = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        new_tokens = x.shape[1]
        q = self.query(x)  # (batch, new_tokens, head_size)
        k = self.key(x)
        v = self.value(x)
        if past is not None:  # old keys and values are reused, never recomputed
            k = torch.cat((past[0], k), dim=1)
            v = torch.cat((past[1], v), dim=1)
        total = k.shape[1]
        # Rows are the new tokens asking; columns are every token that can answer.
        # Dividing by sqrt(head_size) stops softmax from collapsing onto one token.
        weights = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        mask = self.tril[total - new_tokens : total, :total]
        weights = weights.masked_fill(mask == 0, float("-inf"))
        weights = self.dropout(F.softmax(weights, dim=-1))
        return weights @ v, (k, v)


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.heads = nn.ModuleList(Head(cfg, head_size) for _ in range(cfg.n_head))
        self.proj = nn.Linear(head_size * cfg.n_head, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(
        self, x: Tensor, past: list[tuple[Tensor, Tensor]] | None = None
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        results = [head(x, None if past is None else past[i]) for i, head in enumerate(self.heads)]
        out = torch.cat([output for output, _ in results], dim=-1)
        return self.dropout(self.proj(out)), [kv for _, kv in results]


class FeedForward(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Block(nn.Module):
    """Communication (attention) followed by computation (feed-forward)."""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.attention = MultiHeadAttention(cfg)
        self.feed_forward = FeedForward(cfg)
        self.norm1 = nn.LayerNorm(cfg.n_embd)
        self.norm2 = nn.LayerNorm(cfg.n_embd)

    def forward(
        self, x: Tensor, past: list[tuple[Tensor, Tensor]] | None = None
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        attended, kv = self.attention(self.norm1(x), past)
        x = x + attended
        x = x + self.feed_forward(self.norm2(x))
        return x, kv


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.final_norm = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, idx: Tensor, targets: Tensor | None = None, past: KVCache | None = None
    ) -> tuple[Tensor, Tensor | None, KVCache]:
        start = cached_length(past)
        positions = torch.arange(start, start + idx.shape[1], device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        new_past: KVCache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if past is None else past[i])
            new_past.append(kv)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, new_past


def cached_length(past: KVCache | None) -> int:
    """How many tokens the cache already holds."""
    return 0 if past is None else past[0][0][0].shape[1]


def sample_next(
    logits: Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> Tensor:
    """Pick the next token from the logits of the last position. Shape: (batch, 1)."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth_best = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
        logits = logits.masked_fill(logits < kth_best, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        # Drop a token only if the tokens before it already cover top_p.
        # The most likely token has nothing before it, so it can never be dropped.
        drop = probs.cumsum(dim=-1) - probs >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


@torch.no_grad()
def generate(
    model: GPT,
    idx: Tensor,
    max_new_tokens: int,
    *,
    use_cache: bool = True,
    on_token: Callable[[int], None] | None = None,
    **sampling: Any,
) -> Tensor:
    """Extend idx by max_new_tokens tokens, with or without the KV cache.

    on_token, if given, receives each new token id (of the first sequence) as soon as it is
    sampled: the way a streaming API sends text before the answer is finished.
    """
    was_training = model.training
    model.eval()
    block_size = model.cfg.block_size
    past: KVCache | None = None
    for _ in range(max_new_tokens):
        if use_cache:
            if cached_length(past) >= block_size:
                # The window is full. A learned position embedding can't slide, because
                # every cached token would change position. Rebuild from the newest half.
                past = None
                context = idx[:, -block_size // 2 :]
            elif past is None:
                context = idx[:, -block_size:]
            else:
                context = idx[:, -1:]
            logits, _, past = model(context, past=past)
        else:
            logits, _, _ = model(idx[:, -block_size:])
        next_token = sample_next(logits[:, -1, :], **sampling)
        idx = torch.cat((idx, next_token), dim=1)
        if on_token is not None:
            on_token(int(next_token[0, 0]))
    model.train(was_training)
    return idx
