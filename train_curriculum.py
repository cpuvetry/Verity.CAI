"""Train a focused conversational checkpoint from v4b."""
import argparse
import json
import random
from pathlib import Path

import torch
from dialogue_curriculum import examples
from finetune_dialogue import TOKENIZER, batch, loss_for
from train_v3 import conversation_examples
from model import VerityCAI, VerityConfig

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    random.seed(2026)
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = json.loads(TOKENIZER.read_text(encoding="utf-8"))["token_to_id"]
    checkpoint = torch.load(ROOT / "checkpoints" / "v4b_dialogue_best.pt",
                            map_location=device, weights_only=True)
    config = VerityConfig(**checkpoint["config"])
    if config.vocab_size != len(tokens):
        raise ValueError("Vocabulary size mismatch")
    model = VerityCAI(config).to(device)
    model.load_state_dict(checkpoint["model"])
    rows = {"train": [], "val": []}
    for question, answer, split in examples():
        rows[split].extend(conversation_examples([(question, answer)], tokens, config.block_size))
    train, val = rows["train"], rows["val"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=2e-5)

    def make_batch(data, indices):
        return batch(data, indices, tokens["<PAD>"], device)

    @torch.no_grad()
    def validate():
        model.eval()
        total = count = 0
        for start in range(0, len(val), 16):
            x, y = make_batch(val, list(range(start, min(start+16, len(val)))))
            n = (y != -100).sum().item()
            total += loss_for(model, x, y).item() * n
            count += n
        return total / count

    best = validate()
    output = ROOT / "checkpoints" / "v4c_dialogue_best.pt"
    def save(step, score):
        temp = output.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "config": config.__dict__,
                    "step": step, "val_loss": score}, temp)
        temp.replace(output)
    save(0, best)
    print(f"Train {len(train)} | validation {len(val)} | initial {best:.3f}", flush=True)
    for step in range(1, args.steps+1):
        model.train()
        x, y = make_batch(train, [random.randrange(len(train)) for _ in range(12)])
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if step % 100 == 0 or step == args.steps:
            score = validate()
            print(f"{step}: train {loss.item():.3f} val {score:.3f}", flush=True)
            if score < best:
                best = score
                save(step, score)


if __name__ == "__main__":
    main()
