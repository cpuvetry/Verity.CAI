"""Improve prompt conditioning using mismatched question-answer pairs."""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from dialogue_curriculum import examples
from finetune_dialogue import TOKENIZER, batch
from train_v3 import conversation_examples
from model import VerityCAI, VerityConfig

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    random.seed(27)
    torch.manual_seed(27)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = json.loads(TOKENIZER.read_text(encoding="utf-8"))["token_to_id"]
    ckpt = torch.load(ROOT / "checkpoints" / "v4c_dialogue_best.pt", map_location=device, weights_only=True)
    config = VerityConfig(**ckpt["config"])
    model = VerityCAI(config).to(device)
    model.load_state_dict(ckpt["model"])
    rows = examples()
    train = [r for r in rows if r[2] == "train"]
    val = [r for r in rows if r[2] == "val"]

    def pack(pairs):
        examples_ = [conversation_examples([(q, a)], tokens, config.block_size)[0] for q, a in pairs]
        return batch(examples_, list(range(len(examples_))), tokens["<PAD>"], device)

    def token_scores(x, y):
        logits, _ = model(x)
        losses = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                 ignore_index=-100, reduction="none").reshape_as(y)
        mask = y != -100
        position = mask.cumsum(dim=1)
        early = mask & (position <= 12)
        weights = mask.float() + 3 * early.float()
        per_row = (losses * weights).sum(1) / weights.sum(1)
        return per_row

    @torch.no_grad()
    def validate():
        model.eval()
        scores = []
        for start in range(0, len(val), 8):
            group = val[start:start+8]
            positive = token_scores(*pack([(q, a) for q, a, _ in group]))
            scores.extend(positive.tolist())
        return sum(scores) / len(scores)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-5)
    best = validate()
    output = ROOT / "checkpoints" / "v4d_dialogue_best.pt"
    def save(step, score):
        temp = output.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "config": config.__dict__,
                    "step": step, "val_loss": score}, temp)
        temp.replace(output)
    save(0, best)
    print(f"Initial weighted validation {best:.3f}", flush=True)
    for step in range(1, args.steps+1):
        model.train()
        group = random.choices(train, k=8)
        wrong = []
        for q, a, _ in group:
            other = random.choice(train)
            while other[1] == a:
                other = random.choice(train)
            wrong.append((other[0], a))
        opt.zero_grad(set_to_none=True)
        pos = token_scores(*pack([(q, a) for q, a, _ in group]))
        neg = token_scores(*pack(wrong))
        loss = pos.mean() + F.softplus(0.5 + pos - neg).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()
        if step % 100 == 0 or step == args.steps:
            score = validate()
            print(f"{step}: weighted val {score:.3f}", flush=True)
            if score < best:
                best = score
                save(step, score)


if __name__ == "__main__":
    main()
