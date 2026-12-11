# What I now understand about attention and the KV cache

## Attention, in my own words

Attention is the mechanism that decides how much a token depends on the other tokens in its
context. Three vectors are at its core: a query, a key and a value, which every token computes from
its own input with three separate linear layers. The query asks how this token is related to the
other tokens, and each key answers that question: the dot product of the two is a score. Softmax
turns the scores into weights that add up to 1, and the token's output is the weighted sum of the
value vectors. So the value is what a token passes on when another token attends to it. In a GPT a
token may only depend on itself and the tokens before it, so during training the information about
the next token is never leaked.

## The one line that does the work

```python
weights = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
```

**Why the dot product.** `q` and `k` both have the shape (batch, tokens, head_size). Transposing
the last two dimensions of `k` makes it (batch, head_size, tokens), so one matrix multiply scores
every query against every key at once. The result is a tokens × tokens table: row i is token i
asking, column j is token j answering, and a high score means the query and the key point the same
way.

**Why the square root.** `k.shape[-1] ** -0.5` divides by √head_size, which is √64 = 8 in my model.
A dot product of two 64-dimensional vectors with unit-variance entries has a variance of about 64.
Without the division the scores would be large, softmax would put nearly all the weight on one
token, and the gradients would vanish at the start of training.

**What would break without the mask.** The mask is the next line: `masked_fill` sets every future
position to −∞, so softmax gives it a weight of 0. Training predicts every position at once, so
without the mask token t could read token t+1, the answer it is meant to predict. The loss would
fall by copying, and the model would be useless at generation time, when the next token doesn't
exist yet. `test_a_token_cannot_see_the_future` checks this.

## What the KV cache saves, with my numbers

Without a cache, every new token runs the whole context, up to 256 tokens, through all 6 layers
again, even though the keys and values of the older tokens haven't changed. With the cache, each
attention head keeps those keys and values. A new token computes only its own query, key and value,
and one row of attention: its query against every stored key.

Generating 600 tokens on my M4, median of 3 runs:

| Device | No cache | KV cache | Speed-up |
|---|---|---|---|
| CPU | 110 tokens/s | 500 tokens/s | 4.5× |
| GPU (MPS) | 128 tokens/s | 174 tokens/s | 1.4× |

The gain grows with the context length. Without the cache, the work for each new token grows with
the number of tokens before it, because all of them go through the model again. With the cache,
each step processes one token, and only its row of attention gets longer. The longer the context,
the more repeated work the cache skips. The cost is memory, which grows linearly with the context:
2 (keys and values) × 6 layers × 256 tokens × 384 numbers × 4 bytes = 4.5 MiB for my model at a
full window. That is nothing here, but for a large model with a long context it is gigabytes for
every conversation, and memory becomes the limit.

## What surprised me

**The window problem with learned positions.** My model learned one position embedding for each
position from 0 to 255, and every cached key and value has its token's position baked in. When the
cache holds 256 tokens there is no embedding for position 256, and sliding the window by one would
give every cached token a new position, so the whole cache would be wrong. My `generate` drops the
cache and rebuilds it from the newest 128 tokens, so a full forward pass over 128 tokens comes back
every 128 tokens. Real models avoid this with position schemes that can slide, such as rotary
embeddings, where attention depends only on how far apart two tokens are.

**Which device won, and why.** With the cache, the CPU was almost three times faster than the GPU:
500 against 174 tokens/s. Without the cache the GPU won, but only just: 128 against 110. With the
cache, each step is one token, which means hundreds of tiny operations (6 layers, 6 heads in each).
The GPU pays a fixed cost for every operation it is handed, and at this size that cost is most of
the time, so cutting the arithmetic barely helped it (1.4×) while the CPU got the full benefit
(4.5×). Without the cache, each step reprocesses up to 256 tokens, which is enough work for the
GPU's parallelism to start paying off. The GPU is not automatically faster: it pays only when each
call has enough work.

## How this changes how I use the API

"Cached input tokens" on a bill is the same idea as my KV cache, kept between requests. The
provider stores the keys and values for the start of my prompt, and a later request that begins
with exactly the same tokens reuses them instead of running them through the model again. That is
why cached input costs a fraction of normal input.

What I do differently now:

- **Stable parts first, changing parts last.** The system prompt, instructions, examples and
  documents go first, and the user's question goes last. After the first layer, every key and value
  depends on all the tokens before it, so one changed token early in a prompt, such as a timestamp,
  changes everything after it, and none of that can be reused.
- **Output tokens cost more than input tokens, and now I see why.** My `generate` runs the whole
  prompt through the model in one forward pass, then one forward pass for each new token. Input is
  processed in parallel; output is made one token at a time.
- **Long context costs memory, not only money.** The cache grows with every token in the
  conversation, which is part of why long prompts are slower and cost more.
- **I count tokens per language.** On the three production tokenizers I measured, the same Bangla
  sentence costs 1.50 to 2.69 times the tokens of its English translation
  ([evals/token_costs.md](../evals/token_costs.md)).
