"""Two-stage training on cleaned Ukrainian text and dialogue responses."""
import argparse
import json
import random
from pathlib import Path

import torch
from clean_corpus import build, OUT
from finetune_dialogue import BASE, TOKENIZER, load_examples, batch, loss_for
from model import VerityCAI, VerityConfig

ROOT = Path(__file__).resolve().parent


def conversation_examples(turns, tokens, size):
    def encode(text):
        return [tokens.get(c, tokens["<UNK>"]) for c in text]
    examples = []
    history = ""
    for question, answer in turns:
        prefix = encode(history + f"Користувач: {question}\nАсистент:")
        target = (encode(" " + answer) + [tokens["<EOS>"]])[:size]
        target[-1] = tokens["<EOS>"]
        prefix = prefix[-(size + 1 - len(target)):]
        examples.append(((prefix + target)[:-1], [-100] * (len(prefix) - 1) + target))
        history += f"Користувач: {question}\nАсистент: {answer}\n"
    return examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language-steps", type=int, default=200)
    parser.add_argument("--dialogue-steps", type=int, default=200)
    parser.add_argument("--fresh-v4", action="store_true",
                        help="Train a larger model from random initialization; save as v4")
    parser.add_argument("--resume-v4", action="store_true",
                        help="Continue from the v4 language checkpoint; save as v4b")
    args = parser.parse_args()
    if min(args.language_steps, args.dialogue_steps) < 1:
        parser.error("Both step counts must be positive")
    if args.fresh_v4 and args.resume_v4:
        parser.error("Choose only one v4 initialization")
    seed = 137 if args.resume_v4 else 42
    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    build()
    tokens = json.loads(TOKENIZER.read_text(encoding="utf-8"))["token_to_id"]
    if args.resume_v4:
        ckpt = torch.load(ROOT / "checkpoints" / "v4_language_best.pt", map_location=device, weights_only=True)
        config = VerityConfig(**ckpt["config"])
    elif args.fresh_v4:
        config = VerityConfig(vocab_size=len(tokens), n_embd=192, n_head=6, n_layer=4)
        ckpt = None
    else:
        ckpt = torch.load(BASE, map_location=device, weights_only=True)
        config = VerityConfig(**ckpt["config"])
    if config.vocab_size != len(tokens):
        raise ValueError("Vocabulary size differs from checkpoint")
    model = VerityCAI(config).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    size = config.block_size
    streams = {}
    for split in ("train", "val"):
        texts = [json.loads(line)["text"] for line in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        streams[split] = torch.tensor([tokens.get(c, tokens["<UNK>"]) for c in "\n\n".join(texts)], dtype=torch.long)
        if len(streams[split]) <= size:
            raise ValueError("Insufficient cleaned text")

    def language_batch(split):
        data = streams[split]
        starts = torch.randint(len(data) - size, (8,)).tolist()
        return (torch.stack([data[i:i+size] for i in starts]).to(device),
                torch.stack([data[i+1:i+size+1] for i in starts]).to(device))

    singles = load_examples(tokens, size)
    random.shuffle(singles)
    cut = max(1, len(singles) // 10)
    dialog_val, dialog_train = singles[:cut], singles[cut:]
    conversations = [json.loads(line)["turns"] for line in
                     (ROOT / "data" / "conversations_v3.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    # Keep whole conversations in the same split.
    for i, turns in enumerate(conversations):
        (dialog_val if i % 5 == 4 else dialog_train).extend(conversation_examples(turns, tokens, size))

    def dialogue_batch(rows, indices):
        return batch(rows, indices, tokens["<PAD>"], device)

    @torch.no_grad()
    def evaluate(stage):
        model.eval()
        if stage == "language":
            with torch.random.fork_rng():
                torch.manual_seed(123)
                losses = [loss_for(model, *language_batch("val")).item() for _ in range(8)]
            return sum(losses) / len(losses)
        total = count = 0
        for start in range(0, len(dialog_val), 8):
            x, y = dialogue_batch(dialog_val, list(range(start, min(start+8, len(dialog_val)))))
            n = (y != -100).sum().item()
            total += loss_for(model, x, y).item() * n
            count += n
        return total / count

    language_lr = 3e-4 if args.resume_v4 else 6e-4 if args.fresh_v4 else 1e-4
    for stage, steps, lr in (("language", args.language_steps, language_lr),
                             ("dialogue", args.dialogue_steps, 5e-5)):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.15)
        best = evaluate(stage)
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_step = 0
        print(f"{stage}: initial val {best:.3f}", flush=True)
        for step in range(1, steps + 1):
            model.train()
            if stage == "language":
                x, y = language_batch("train")
            else:
                x, y = dialogue_batch(dialog_train, [random.randrange(len(dialog_train)) for _ in range(8)])
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if step % 50 == 0 or step == steps:
                score = evaluate(stage)
                print(f"{stage} {step}: train {loss.item():.3f} val {score:.3f}", flush=True)
                if score < best:
                    best, best_step = score, step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        version = "v4b" if args.resume_v4 else "v4" if args.fresh_v4 else "v3"
        output = ROOT / "checkpoints" / f"{version}_{stage}_best.pt"
        temporary = output.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "config": config.__dict__,
                    "val_loss": best, "step": best_step}, temporary)
        temporary.replace(output)
        print(f"Saved {output.name} at step {best_step}", flush=True)


if __name__ == "__main__":
    main()
