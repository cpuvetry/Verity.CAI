"""Fine-tune Verity on dialogue answers only, keeping the base checkpoint."""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from model import VerityCAI, VerityConfig

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "checkpoints" / "v2_best.pt"
OUTPUT = ROOT / "checkpoints" / "dialogue_best.pt"
TOKENIZER = ROOT / "data" / "processed" / "tokenizer.json"


def load_examples(tokens, block_size):
    examples = []
    for path in sorted((ROOT / "data" / "raw").rglob("*.txt")):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines()
                 if not line.lstrip().startswith("#")]
        for paragraph in "\n".join(lines).split("\n\n"):
            paragraph = paragraph.strip()
            if not paragraph.startswith("Користувач:") or "\nАсистент:" not in paragraph:
                continue
            question, answer = paragraph.split("\nАсистент:", 1)
            if not answer.strip():
                continue
            def encode(s):
                return [tokens.get(c, tokens["<UNK>"]) for c in s]
            prefix = encode(question + "\nАсистент:")
            response = encode(answer) + [tokens["<EOS>"]]
            response = response[:block_size]
            response[-1] = tokens["<EOS>"]
            prefix = prefix[-(block_size + 1 - len(response)):]
            ids = prefix + response
            labels = [-100] * (len(prefix) - 1) + response
            examples.append((ids[:-1], labels))
    return examples


def batch(examples, indices, pad, device):
    rows = [examples[i] for i in indices]
    length = max(len(x) for x, _ in rows)
    x = torch.tensor([a + [pad] * (length - len(a)) for a, _ in rows], device=device)
    y = torch.tensor([b + [-100] * (length - len(b)) for _, b in rows], device=device)
    return x, y


def loss_for(model, x, y):
    logits, _ = model(x)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = json.loads(TOKENIZER.read_text(encoding="utf-8"))["token_to_id"]
    checkpoint = torch.load(BASE, map_location=device, weights_only=True)
    config = VerityConfig(**checkpoint["config"])
    if config.vocab_size != len(tokens):
        raise ValueError("Vocabulary size differs from checkpoint")
    model = VerityCAI(config).to(device)
    model.load_state_dict(checkpoint["model"])
    examples = load_examples(tokens, config.block_size)
    if len(examples) < 10:
        raise ValueError("Need at least 10 dialogue examples")
    random.shuffle(examples)
    nval = max(1, len(examples) // 10)
    val, train = examples[:nval], examples[nval:]
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    best = float("inf")
    print(f"Device {device} | train {len(train)} | validation {len(val)}", flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        indices = [random.randrange(len(train)) for _ in range(args.batch_size)]
        x, y = batch(train, indices, tokens["<PAD>"], device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 100 == 0 or step == args.steps:
            model.eval()
            total, count = 0.0, 0
            with torch.no_grad():
                for start in range(0, len(val), args.batch_size):
                    indices = list(range(start, min(start + args.batch_size, len(val))))
                    x, y = batch(val, indices, tokens["<PAD>"], device)
                    n = (y != -100).sum().item()
                    total += loss_for(model, x, y).item() * n
                    count += n
            score = total / count
            print(f"Step {step} | train {loss.item():.3f} | val {score:.3f}", flush=True)
            if score < best:
                best = score
                temporary = OUTPUT.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "config": config.__dict__,
                            "step": step, "val_loss": score}, temporary)
                temporary.replace(OUTPUT)


if __name__ == "__main__":
    main()
