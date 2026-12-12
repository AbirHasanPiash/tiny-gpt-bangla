"""The live half of the demo video: the GPT writing, with and without the KV cache.

uv run python -m tiny_gpt_bangla.demo
On the CPU each character is printed as soon as it is sampled; the Apple GPU is then timed
the way speed.py times it. Every number on screen is measured during the run. --pace scales
the pauses: 1 for recording, 0 to rehearse. Lines stay within 48 characters, so a window 50
columns wide shows each one whole.
"""

import argparse
import time
from pathlib import Path

import torch

from tiny_gpt_bangla.model import GPT, generate
from tiny_gpt_bangla.speed import load_model, tokens_per_second

REPO = "github.com/AbirHasanPiash/tiny-gpt-bangla"
BOLD, RESET = "\033[1m", "\033[0m"


class Screen:
    """Prints one line at a time, then waits long enough to read it. Pace 0 never waits."""

    def __init__(self, pace: float) -> None:
        self.pace = pace

    def wait(self, seconds: float) -> None:
        time.sleep(seconds * self.pace)

    def clear(self) -> None:
        print("\033[2J\033[H", end="", flush=True)

    def say(self, text: str = "", bold: bool = False) -> None:
        print(f"{BOLD}{text}{RESET}" if bold else text, flush=True)
        self.wait(0.4 + len(text.split()) / 3)  # about three words a second


def stream(
    model: GPT,
    chars: list[str],
    *,
    use_cache: bool,
    new_tokens: int,
    seed: int,
    temperature: float = 0.8,
) -> tuple[list[int], float]:
    """Generate on the CPU, printing each character as soon as it is sampled.

    Returns the new token ids, and the speed in tokens per second with the printing included.
    """
    torch.manual_seed(seed)
    start = torch.zeros((1, 1), dtype=torch.long)
    started = time.perf_counter()
    out = generate(
        model,
        start,
        new_tokens,
        use_cache=use_cache,
        on_token=lambda token: print(chars[token], end="", flush=True),
        temperature=temperature,
    )
    speed = new_tokens / (time.perf_counter() - started)
    print(flush=True)
    return out[0, 1:].tolist(), speed


def same_start(a: list[int], b: list[int]) -> int:
    """How many tokens two runs share before they first differ."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/shakespeare/model.pt"))
    parser.add_argument("--new-tokens", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--pace", type=float, default=1.0)
    args = parser.parse_args()
    screen = Screen(args.pace)
    n = args.new_tokens

    chars = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["chars"]
    model = load_model(args.checkpoint, "cpu")
    generate(model, torch.zeros((1, 1), dtype=torch.long), 20)  # warm-up, off the clock
    size = sum(p.numel() for p in model.parameters()) / 1e6
    window = model.cfg.block_size

    screen.clear()
    screen.say(f"A {size:.1f}M-parameter GPT I wrote from", bold=True)
    screen.say("scratch, trained on Shakespeare. It writes", bold=True)
    screen.say("one character at a time.", bold=True)
    screen.say()
    screen.say("Without a KV cache, every new character")
    screen.say(f"re-reads the last {window}. On the CPU:")
    screen.say()
    plain, plain_speed = stream(model, chars, use_cache=False, new_tokens=n, seed=args.seed)
    screen.say()
    screen.say(f"{plain_speed:.0f} characters a second", bold=True)
    screen.wait(3)

    screen.clear()
    screen.say("With the KV cache, it keeps the keys and", bold=True)
    screen.say("values it already computed. Each new", bold=True)
    screen.say("character adds one row of attention.", bold=True)
    screen.say()
    cached, cached_speed = stream(model, chars, use_cache=True, new_tokens=n, seed=args.seed)
    screen.say()
    screen.say(f"{cached_speed:.0f} characters a second", bold=True)
    screen.wait(3)

    screen.clear()
    screen.say("On the CPU:", bold=True)
    screen.say(f"  no cache  {plain_speed:5.0f} characters a second")
    screen.say(f"  KV cache  {cached_speed:5.0f} characters a second")
    screen.say(f"  {cached_speed / plain_speed:.1f}x faster", bold=True)
    screen.say()
    same = same_start(plain, cached)
    if n >= window and same >= window:
        screen.say(f"Both runs wrote the same first {window}")
        screen.say("characters, one full context window: the")
        screen.say("cache changes the speed, not the text.")
    else:
        screen.say(f"Both runs wrote the same first {same}")
        screen.say("characters.")
    screen.wait(2)

    if torch.backends.mps.is_available():
        screen.clear()
        screen.say("The same test on the Apple GPU:", bold=True)
        screen.say()
        gpu = load_model(args.checkpoint, "mps")
        tokens_per_second(gpu, "mps", True, 20)  # warm-up: the first calls compile kernels
        print("  no cache  ", end="", flush=True)
        gpu_plain = tokens_per_second(gpu, "mps", False, n)
        screen.say(f"{gpu_plain:5.0f} characters a second")
        print("  KV cache  ", end="", flush=True)
        gpu_cached = tokens_per_second(gpu, "mps", True, n)
        screen.say(f"{gpu_cached:5.0f} characters a second")
        screen.say(f"  {gpu_cached / gpu_plain:.1f}x faster", bold=True)
        screen.say()
        if cached_speed > gpu_cached:
            screen.say("With the cache, the CPU beat the GPU.", bold=True)
            screen.say("One character per step is too little work")
            screen.say("to pay for the GPU's fixed cost on every")
            screen.say("operation.")
        else:
            screen.say("With the cache, the GPU was faster here.", bold=True)
        screen.wait(3)

    screen.clear()
    screen.say("Code, tests, the write-up and every number:", bold=True)
    screen.say(REPO, bold=True)
    screen.wait(8)


if __name__ == "__main__":
    main()
