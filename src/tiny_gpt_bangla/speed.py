"""Time generation with and without the KV cache, on the CPU and on the Apple GPU.

uv run python -m tiny_gpt_bangla.speed --checkpoint runs/shakespeare/model.pt
"""

import argparse
import statistics
import time
from pathlib import Path

import torch

from tiny_gpt_bangla.model import GPT, GPTConfig, generate


def load_model(checkpoint: Path, device: str) -> GPT:
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model = GPT(GPTConfig(**state["config"])).to(device)
    model.load_state_dict(state["state_dict"])
    return model.eval()


def tokens_per_second(model: GPT, device: str, use_cache: bool, new_tokens: int) -> float:
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    started = time.perf_counter()
    generate(model, start, new_tokens, use_cache=use_cache, temperature=0.8)
    if device == "mps":  # GPU work is queued when the call returns; wait before reading the clock
        torch.mps.synchronize()
    return new_tokens / (time.perf_counter() - started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--new-tokens", type=int, default=600)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    devices = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    print("| Device | Mode | Tokens/s (median of runs) |")
    print("|---|---|---|")
    for device in devices:
        model = load_model(args.checkpoint, device)
        tokens_per_second(model, device, True, 20)  # warm-up: first GPU calls compile kernels
        median = {}
        for use_cache in (False, True):
            runs = [
                tokens_per_second(model, device, use_cache, args.new_tokens)
                for _ in range(args.repeats)
            ]
            median[use_cache] = statistics.median(runs)
            mode = "KV cache" if use_cache else "no cache"
            print(f"| {device} | {mode} | {median[use_cache]:.0f} |")
        print(f"| {device} | **speed-up** | **{median[True] / median[False]:.1f}x** |")


if __name__ == "__main__":
    main()
