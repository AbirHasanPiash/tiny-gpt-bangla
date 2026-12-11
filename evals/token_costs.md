Sentences: 200 English/Bangla pairs from FLORES. Intervals: 95% bootstrap.
API counts exclude the fixed tokens each request adds, so only the sentence is counted.

| Tokenizer | English tokens/sentence | Bangla tokens/sentence | Bangla / English | 95% CI |
|---|---|---|---|---|
| my BPE (trained on mixed text) | 32.3 | 31.7 | 0.98x | 0.96-1.00 |
| OpenAI o200k_base | 26.1 | 44.6 | 1.71x | 1.67-1.75 |
| gemini-4-hydrogen | 26.2 | 39.3 | 1.50x | 1.47-1.54 |
| claude-haiku-5-5 | 41.0 | 110.3 | 2.69x | 2.62-2.76 |
