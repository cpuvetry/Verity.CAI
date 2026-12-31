"""Fine-tune on reviewed articles, with a held-out check before activation."""
import argparse
import json
import random
import re
from pathlib import Path

import torch

from finetune_dialogue import TOKENIZER, batch, load_examples, loss_for
from learning_store import LearningStore
from model import VerityCAI, VerityConfig

ROOT = Path(__file__).resolve().parent
ACTIVE = ROOT / "checkpoints" / "v6_active.pt"
CANDIDATE = ROOT / "checkpoints" / "v6_candidate.pt"
BASE = ROOT / "checkpoints" / "v4b_dialogue_best.pt"


def make_example(article, tokens, size):
    def encode(text):
        return [tokens.get(c, tokens["<UNK>"]) for c in text]
    # Use a short complete lead sentence as the supervised answer.
    text = article["text"]
    sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip()
    if len(sentence) > 75:
        sentence = sentence[:75].rsplit(" ", 1)[0]
    answer = encode(" " + sentence) + [tokens["<EOS>"]]
    question = f"Користувач: Що таке {article['title']}?\nАсистент:"
    suffix = encode(question)
    context = encode("Джерело: " + text[:160])
    room = size + 1 - len(suffix) - len(answer) - 1
    if room < 0:
        return None
    prefix = context[:room] + encode("\n") + suffix
    return (prefix + answer)[:-1], [-100] * (len(prefix)-1) + answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    articles = LearningStore().articles(approved=True)
    if len(articles) < 4:
        print("Потрібно щонайменше 4 схвалені статті. Використай /wiki та /learn.")
        return
    random.seed(41)
    torch.manual_seed(41)
    random.shuffle(articles)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokens = json.loads(TOKENIZER.read_text(encoding="utf-8"))["token_to_id"]
    source = ACTIVE if ACTIVE.exists() else BASE
    ckpt = torch.load(source, map_location=device, weights_only=True)
    config = VerityConfig(**ckpt["config"])
    if config.vocab_size != len(tokens):
        raise ValueError("Vocabulary size mismatch")
    model = VerityCAI(config).to(device)
    model.load_state_dict(ckpt["model"])
    examples = [make_example(a, tokens, config.block_size) for a in articles]
    examples = [e for e in examples if e is not None]
    if len(examples) < 4:
        print("Замало коротких придатних статей для перевірки.")
        return
    nval = max(1, len(examples)//4)
    val, train = examples[:nval], examples[nval:]
    replay = load_examples(tokens, config.block_size)
    random.shuffle(replay)
    replay_train, replay_val = replay[20:], replay[:20]

    def pack(rows, indices):
        return batch(rows, indices, tokens["<PAD>"], device)

    @torch.no_grad()
    def measure(rows):
        model.eval()
        total = count = 0
        for i in range(0, len(rows), 8):
            x, y = pack(rows, list(range(i, min(i+8, len(rows)))))
            n = (y != -100).sum().item()
            total += loss_for(model, x, y).item() * n
            count += n
        return total / count

    initial = measure(val)
    baseline_dialogue = measure(replay_val)
    best = initial
    best_combined = initial + 2 * baseline_dialogue
    eligible = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for step in range(1, args.steps+1):
        model.train()
        rows = train if step % 4 == 1 else replay_train
        x, y = pack(rows, random.choices(range(len(rows)), k=8))
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(model, x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == args.steps:
            score, dialogue = measure(val), measure(replay_val)
            print(f"{step}: articles {score:.3f} (was {initial:.3f}), dialogue {dialogue:.3f} (was {baseline_dialogue:.3f})", flush=True)
            combined = score + 2 * dialogue
            if score < initial and combined < best_combined:
                best_combined = combined
                best = score
                eligible = dialogue <= baseline_dialogue + 0.05
                temp = CANDIDATE.with_suffix(".tmp")
                torch.save({"model": model.state_dict(), "config": config.__dict__,
                            "step": step, "article_val": score, "dialogue_val": dialogue}, temp)
                temp.replace(CANDIDATE)
    if best < initial and eligible and len(examples) >= 20:
        CANDIDATE.replace(ACTIVE)
        print("Нову версію збережено як v6_active.pt.")
    elif best < initial:
        print("Експериментальні ваги збережено як v6_candidate.pt. Для активації потрібні 20 статей і перевірка діалогу.")
    else:
        print("Перевірка не підтвердила покращення. Активні ваги залишено без змін.")


if __name__ == "__main__":
    main()
