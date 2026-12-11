"""Train the GPT on one text file; write metrics.csv, model.pt and loss.png.

uv run python -m tiny_gpt_bangla.train --text data/shakespeare.txt --out runs/shakespeare
"""

import argparse
import csv
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")  # draw to a file; no window needed

import matplotlib.pyplot as plt
import torch
from torch import Tensor

from tiny_gpt_bangla.data import get_batch, load_splits
from tiny_gpt_bangla.model import GPT, GPTConfig, generate


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def estimate_loss(model: GPT, data: Tensor, eval_iters: int, batch_size: int, device: str) -> float:
    """Average the loss over many random batches; one batch alone is too noisy to trust."""
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = get_batch(data, batch_size, model.cfg.block_size, device)
        _, loss, _ = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def plot_losses(rows: list[dict[str, float]], path: Path) -> None:
    steps = [row["step"] for row in rows]
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    for name, key, color in (
        ("train", "train_loss", "#2F6FDB"),
        ("validation", "val_loss", "#00875F"),
    ):
        values = [row[key] for row in rows]
        ax.plot(steps, values, color=color, linewidth=2, label=name)
        ax.annotate(
            f"{name} {values[-1]:.2f}",
            (steps[-1], values[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color="#15201B",
            fontsize=9,
        )
    ax.set_title("Loss by training step", loc="left", fontsize=11)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-entropy loss")
    ax.grid(axis="y", color="#E3E9E5", linewidth=1)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.14)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=pick_device())
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    train_data, val_data, codec = load_splits(args.text)
    cfg = GPTConfig(
        vocab_size=codec.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(args.device)
    size = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{size:.2f}M parameters, vocab {codec.vocab_size}, device {args.device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    rows: list[dict[str, float]] = []
    started = time.perf_counter()
    for step in range(args.iters + 1):
        if step % args.eval_every == 0 or step == args.iters:
            row = {
                "step": step,
                "train_loss": estimate_loss(
                    model, train_data, args.eval_iters, args.batch_size, args.device
                ),
                "val_loss": estimate_loss(
                    model, val_data, args.eval_iters, args.batch_size, args.device
                ),
                "seconds": round(time.perf_counter() - started, 1),
            }
            rows.append(row)
            print(
                f"step {step:5d}  train {row['train_loss']:.4f}  "
                f"val {row['val_loss']:.4f}  {row['seconds']:.0f}s",
                flush=True,
            )
        if step == args.iters:
            break
        x, y = get_batch(train_data, args.batch_size, cfg.block_size, args.device)
        _, loss, _ = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    torch.save(
        {"config": asdict(cfg), "chars": codec.chars, "state_dict": model.state_dict()},
        args.out / "model.pt",
    )
    plot_losses(rows, args.out / "loss.png")

    start = torch.zeros((1, 1), dtype=torch.long, device=args.device)
    sample = generate(model, start, 400, temperature=0.8, top_k=40)[0].tolist()
    (args.out / "sample.txt").write_text(codec.decode(sample), encoding="utf-8")
    print(codec.decode(sample))


if __name__ == "__main__":
    main()
