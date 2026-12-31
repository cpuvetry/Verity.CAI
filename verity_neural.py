"""Neural chat with optional Wikipedia context and reviewed training."""
import argparse
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import generate as g
from learning_store import LearningStore
from train_learning import ACTIVE, BASE, CANDIDATE
from verity_v5 import topic_from_question
from wiki_knowledge import WikiKnowledge

ROOT = Path(__file__).resolve().parent


def load_model(candidate=False):
    path = CANDIDATE if candidate and CANDIDATE.exists() else ACTIVE if ACTIVE.exists() else BASE
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = g.VerityConfig(**checkpoint["config"])
    model = g.VerityCAI(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config, path


def make_prompt(question, article, history, size):
    suffix = f"Користувач: {question}\nАсистент:"
    if article:
        prefix = "Джерело: " + article["text"] + "\n"
    else:
        prefix = "".join(f"Користувач: {q}\nАсистент: {a}\n" for q, a in history[-2:])
    # Reserve room for the answer so the source survives generation.
    budget = max(0, size - 48 - len(suffix))
    if article and budget:
        return prefix[:budget-1] + "\n" + suffix
    return prefix[:budget] + suffix


@torch.inference_mode()
def answer(model, config, tokens, inverse, prompt):
    ids = g.encode(prompt, tokens)[-config.block_size:]
    current = torch.tensor([ids], dtype=torch.long)
    output = []
    for _ in range(min(48, config.block_size - len(ids))):
        logits, _ = model(current)
        logits = logits[:, -1, :] / 0.65
        for name in ("<PAD>", "<UNK>", "<BOS>"):
            logits[:, tokens[name]] = float("-inf")
        values, _ = torch.topk(logits, min(8, logits.size(-1)))
        logits[logits < values[:, -1:]] = float("-inf")
        token = torch.multinomial(F.softmax(logits, dim=-1), 1)
        value = token.item()
        if value in (tokens["<EOS>"], tokens.get("\n")):
            break
        output.append(value)
        current = torch.cat((current, token), dim=1)
    return g.decode(output, inverse).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", action="store_true", help="Try experimental weights")
    args = parser.parse_args()
    tokens, inverse = g.load_tokenizer()
    model, config, path = load_model(args.candidate)
    store, wiki = LearningStore(), WikiKnowledge()
    last_article = None
    history = []
    print(f"VERITY.CAI v6 | нейромережа: {path.name}")
    print("/wiki тема — стаття, /learn — схвалити останню статтю, /train — донавчити.")
    print("/status — стан навчання, /exit — вихід.")
    print("Для пошуку теми передаються українській Вікіпедії.\n")
    while True:
        try:
            question = input("Ти: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        command = question.lower()
        if command == "/exit":
            break
        if command == "/status":
            print(f"Схвалено статей: {len(store.articles(True))}. Ваги цього сеансу: {path.name}")
            continue
        if command == "/learn":
            if last_article and store.approve(last_article["url"]):
                print("Статтю схвалено для навчання.")
            else:
                print("Спочатку знайди й переглянь статтю через /wiki.")
            continue
        if command == "/train":
            subprocess.run([sys.executable, str(ROOT / "train_learning.py")], check=False)
            model, config, path = load_model(args.candidate)
            continue
        if not question:
            continue
        explicit = command.startswith("/wiki ")
        if command == "/wiki":
            print("Після /wiki напиши тему.")
            continue
        topic = question[6:].strip() if explicit else topic_from_question(question)
        article = wiki.lookup(topic) if topic else None
        if topic:
            last_article = None
        if article:
            store.queue(article)
            last_article = article
        if explicit:
            if not article:
                print("Не вдалося знайти статтю.")
                continue
            question = f"Що таке {topic}?"
        prompt = make_prompt(question, article, history, config.block_size)
        reply = answer(model, config, tokens, inverse, prompt)
        print("Verity:", reply or "...")
        if article:
            print("Джерело:", article["url"])
        if reply:
            history.append((question, reply))


if __name__ == "__main__":
    main()
