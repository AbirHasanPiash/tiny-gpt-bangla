# Tiny GPT from scratch

[![CI](https://github.com/AbirHasanPiash/tiny-gpt-bangla/actions/workflows/ci.yml/badge.svg)](https://github.com/AbirHasanPiash/tiny-gpt-bangla/actions/workflows/ci.yml)

A character-level GPT with a KV cache in PyTorch and a byte-pair-encoding tokenizer, both written
from scratch, plus a measurement of what Bangla costs in tokens compared with English on four
tokenizers.

Write-up: [What I now understand about attention and the KV cache](notes/attention-and-kv-cache.md)

## Demo

https://github.com/user-attachments/assets/36171ca5-c3b3-4bb9-b05d-3160494629c7

## Problem

LLM APIs bill, rate-limit and cut off by tokens, and most tokenizers learned mostly from English.
So the same message in Bangla can cost more and fit less into a context window, and how much more
depends on the tokenizer. This repo measures it. Building a small GPT from scratch shows what those
tokens go through: attention, and the KV cache that makes generation fast.

## Results

### What Bangla costs in tokens

200 English/Bangla sentence pairs from FLORES, professionally translated, so both sides say the
same thing. Measured on 11 Dec 2026, with 95% bootstrap intervals.

| Tokenizer | English tokens/sentence | Bangla tokens/sentence | Bangla / English | 95% CI |
|---|---|---|---|---|
| My BPE (20,000 tokens, Bangla + English Wikipedia) | 32.3 | 31.7 | 0.98× | 0.96–1.00 |
| OpenAI `o200k_base` | 26.1 | 44.6 | 1.71× | 1.67–1.75 |
| Gemini `gemini-4-hydrogen` | 26.2 | 39.3 | 1.50× | 1.47–1.54 |
| Claude `claude-haiku-5-5` | 41.0 | 110.3 | 2.69× | 2.62–2.76 |

The Gemini and Claude rows come from each provider's token-counting endpoint, minus the fixed
tokens each request adds. Raw output: [evals/token_costs.md](evals/token_costs.md).

### The GPT

| Measurement | Result |
|---|---|
| Data | Tiny Shakespeare: 1.1M characters, 65-character vocabulary, 90/10 train/validation split |
| Model | 10.79M parameters: 6 layers, 6 heads, 384 dimensions, 256-character context |
| Training | 5,000 steps, batch 64, AdamW at 3e-4, dropout 0.2: 83 minutes on an Apple M4 GPU (MPS) |
| Validation loss | 1.48 at its lowest (step 3,000), 1.56 at step 5,000 |
| Training loss at step 5,000 | 0.86 |

![Training and validation loss by step](docs/loss.png)

A sample from the trained model (temperature 0.8, top-k 40):

```text
DUKE VINCENTIO:
We are content to see your honour, in good Lord Angelo
matter maid your doing to pay your true.

ISABELLA:
And believe me:
I have heard your coming with speedy, and I'll stay.
```

### The KV cache

Generating 600 tokens, batch 1, median of 3 runs, on an Apple M4 with 16 GB. Expect some variation
with whatever else the machine is running.

| Device | No cache | KV cache | Speed-up |
|---|---|---|---|
| CPU | 110 tokens/s | 500 tokens/s | 4.5× |
| GPU (MPS) | 128 tokens/s | 174 tokens/s | 1.4× |

### What the numbers say

- **The Bangla token tax comes from the tokenizer, not the language.** For the same meaning, Bangla
  needs 1.50× to 2.69× the tokens of English on the three production tokenizers, and 0.98× on a
  small tokenizer trained on both languages. Claude's tokenizer spends 110 tokens on an average
  Bangla sentence, close to one per character. Providers charge the same per token in every
  language, so the ratio goes straight into the bill and into how much text fits in a context
  window.
- **A small vocabulary can't win everywhere.** My tokenizer's English (32.3 tokens/sentence) is
  worse than `o200k_base`'s (26.1). It has 20,000 tokens against about 200,000, and it spends them
  evenly on both languages.
- **The cache helps most where arithmetic is the cost.** It made generation 4.5× faster on the CPU
  but only 1.4× on the GPU, and with the cache the CPU beat the GPU, 500 to 174 tokens/s. One new
  token per step is too little work to cover the GPU's fixed cost per operation. Without the cache
  every step reprocesses up to 256 tokens, and the GPU edges ahead.

## Architecture

| File | What it does |
|---|---|
| `src/tiny_gpt_bangla/corpus.py` | Downloads Tiny Shakespeare, Bangla and English Wikipedia, and 200 FLORES pairs; normalises text to NFC |
| `src/tiny_gpt_bangla/data.py` | Character vocabulary, 90/10 split, random training batches |
| `src/tiny_gpt_bangla/model.py` | The GPT (masked multi-head self-attention, feed-forward, residuals, layer norm), the KV cache, and temperature, top-k and top-p sampling |
| `src/tiny_gpt_bangla/train.py` | Training loop; writes the metrics, the checkpoint, the loss chart and a sample |
| `src/tiny_gpt_bangla/speed.py` | Tokens per second with and without the cache, on the CPU and the GPU |
| `src/tiny_gpt_bangla/bpe.py` | Byte-level BPE, trained on 2.3M characters of Bangla and English Wikipedia. Its split pattern keeps Bangla vowel signs (Unicode marks, `\p{M}`) inside words, where GPT-2's pattern would cut them apart |
| `src/tiny_gpt_bangla/token_costs.py` | Token counts on four tokenizers, and ratios with bootstrap intervals |

## What I tried that didn't work

- **The first Gemini count was wrong.** The token counter for `gemini-4-hydrogen` adds 34 tokens to
  every request: the one-letter text "a" counts as 35. Added to both languages, that made the ratio
  look like 1.22×. The code now subtracts each API's fixed per-request tokens, as the Claude counter
  already did, and a test covers it.
- **Training longer made the model worse on new text.** Validation loss was lowest, 1.48, at step
  3,000, then rose to 1.56 while training loss kept falling to 0.86. After that point the model was
  memorising Shakespeare rather than learning from it. The saved checkpoint is the step-5,000 one.
- **Learned positions can't slide.** The model has one learned embedding per position from 0 to 255,
  so when the cache is full the window can't move by one token: every cached token would change
  position. Generation drops the cache and rebuilds it from the newest 128 tokens, which costs a
  full forward pass every 128 tokens.

## Security and privacy

- Token counting sends the 200 public FLORES sentence pairs to Google's and Anthropic's
  token-counting endpoints. No private data is sent, and no text is generated from it.
- API keys live in `.env`, which git ignores, and gitleaks scans every commit.
- The corpora (`data/`) and checkpoints (`runs/`) stay out of git. The repo publishes code, counts
  and the loss chart.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and [pre-commit](https://pre-commit.com/). uv installs
Python 3.14.

```bash
git clone https://github.com/AbirHasanPiash/tiny-gpt-bangla.git
cd tiny-gpt-bangla
make setup     # install dependencies and the git hooks
make data      # about a minute: Tiny Shakespeare, Wikipedia (bn, en), FLORES pairs
make check     # lint, format check and 32 tests

# The GPT (about 85 minutes on an Apple M4 GPU), then the cache benchmark
uv run python -m tiny_gpt_bangla.train --text data/shakespeare.txt --out runs/shakespeare
uv run python -m tiny_gpt_bangla.speed --checkpoint runs/shakespeare/model.pt
make demo     # the live part of the demo video

# The tokenizer and the Bangla measurement
make bpe                # train the 20,000-token tokenizer
cp .env.example .env    # add GEMINI_API_KEY and ANTHROPIC_API_KEY for their rows
make costs              # writes evals/token_costs.md
make cards              # the demo video's two opening cards, in runs/demo
```

## Tests and CI

32 unit tests run on every push to `main` and every pull request (GitHub Actions, Ubuntu,
CPU-only PyTorch). They check that a token can't see the future, that the cache gives the same
logits as a full forward pass, that cached and uncached generation match, that top-k, top-p and
temperature 0 behave, that the tokenizer round-trips Bangla, English, mixed text and emoji, and that
the bootstrap interval and the per-request token correction are right. Before every commit,
pre-commit runs ruff, gitleaks and a 500 kB file-size limit.

## With two more weeks I would

- Keep the checkpoint with the lowest validation loss instead of the last one.
- Replace learned positions with rotary embeddings, so the cache can slide instead of being rebuilt.
- Train the GPT on Bangla Wikipedia with my own tokenizer instead of characters.
- Time the cache at several generation lengths, to show its gain growing with the context.

## Credits

- The model and training loop follow Andrej Karpathy's
  ["Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
  ([ng-video-lecture](https://github.com/karpathy/ng-video-lecture)). The tokenizer follows
  ["Let's build the GPT Tokenizer"](https://www.youtube.com/watch?v=zduSFxRajkE) and
  [minbpe](https://github.com/karpathy/minbpe).
- Data: [Tiny Shakespeare](https://github.com/karpathy/char-rnn),
  [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (CC BY-SA) and
  [FLORES-200](https://huggingface.co/datasets/mteb/flores) (CC BY-SA 4.0). The text isn't
  redistributed here: `make data` downloads it, and the repo publishes only counts.

---

License: MIT. Part of a year-long build plan by [AbirHasanPiash](https://github.com/AbirHasanPiash).
