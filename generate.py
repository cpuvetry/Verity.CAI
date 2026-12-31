
import json
import argparse
from pathlib import Path

import torch

from model import VerityCAI, VerityConfig


BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = BASE_DIR / "data" / "processed" / "tokenizer.json"
BASE_MODEL_PATH = BASE_DIR / "checkpoints" / "v2_best.pt"
DIALOGUE_MODEL_PATH = BASE_DIR / "checkpoints" / "dialogue_best.pt"
V3_MODEL_PATH = BASE_DIR / "checkpoints" / "v3_dialogue_best.pt"
V4_MODEL_PATH = BASE_DIR / "checkpoints" / "v4_dialogue_best.pt"
MODEL_PATH = next((p for p in (V3_MODEL_PATH, DIALOGUE_MODEL_PATH, BASE_MODEL_PATH) if p.exists()), BASE_MODEL_PATH)

MAX_NEW_TOKENS = 90
TEMPERATURE = 0.65
TOP_K = 8


def load_tokenizer():
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    token_to_id = data["token_to_id"]
    id_to_token = {int(value): key for key, value in token_to_id.items()}

    return token_to_id, id_to_token


def encode(text, token_to_id):
    unknown_id = token_to_id["<UNK>"]
    return [token_to_id.get(char, unknown_id) for char in text]


def decode(ids, id_to_token):
    ignored = {"<PAD>", "<BOS>", "<EOS>", "<UNK>"}
    return "".join(
        id_to_token.get(int(token_id), "")
        for token_id in ids
        if id_to_token.get(int(token_id), "") not in ignored
    )


def generate(model, context, config, token_to_id):
    device = next(model.parameters()).device
    current = torch.tensor([context], dtype=torch.long, device=device)

    eos_id = token_to_id.get("<EOS>")
    blocked_ids = [
        token_to_id[name]
        for name in ("<PAD>", "<BOS>", "<UNK>")
        if name in token_to_id
    ]

    with torch.inference_mode():
        for _ in range(MAX_NEW_TOKENS):
            input_ids = current[:, -config.block_size:]

            logits, _ = model(input_ids)
            logits = logits[:, -1, :] / TEMPERATURE

            for token_id in blocked_ids:
                logits[:, token_id] = float("-inf")

            if TOP_K > 0:
                values, _ = torch.topk(
                    logits,
                    min(TOP_K, logits.size(-1))
                )
                threshold = values[:, -1].unsqueeze(-1)
                logits[logits < threshold] = float("-inf")

            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)

            if eos_id is not None and next_id.item() == eos_id:
                break
            if next_id.item() == token_to_id.get("\n"):
                break

            current = torch.cat((current, next_id), dim=1)

            # Запасна зупинка: модель почала писати репліку за користувача
            tail = current[0, len(context):].tolist()
            stop = [token_to_id[c] for c in "\nКористувач:"]
            if tail[-len(stop):] == stop:
                return tail[:-len(stop)]

    return current[0, len(context):].tolist()


def main():
    global MODEL_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4", action="store_true", help="Use the experimental v4 checkpoint")
    parser.add_argument("--memory", action="store_true", help="Use the local short-dialogue response database")
    args = parser.parse_args()
    if args.memory:
        from dialogue_memory import DialogueMemory
        memory = DialogueMemory()
        print("VERITY.CAI | Режим коротких відповідей із бази")
        print("Для виходу введи /exit.\n")
        while True:
            try:
                question = input("Ти: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() == "/exit":
                break
            if question:
                print("Verity:", memory.reply(question) or "Я не зовсім зрозуміла. Можеш уточнити запитання?")
        return
    if args.v4:
        MODEL_PATH = V4_MODEL_PATH
    print("VERITY.CAI")
    print("------------------------------")

    if not TOKENIZER_PATH.exists():
        print("ПОМИЛКА: Не знайдено tokenizer.json")
        return

    if not MODEL_PATH.exists():
        print("ПОМИЛКА: Не знайдено v2_best.pt. Спочатку запустіть train.py")
        return

    token_to_id, id_to_token = load_tokenizer()
    device = torch.device("cpu")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    config = VerityConfig(**checkpoint["config"])
    model = VerityCAI(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(f"Модель: {MODEL_PATH.name}")
    print(f"Словник: {config.vocab_size}")
    print("Готовий до розмови.")
    print("Для виходу введи /exit.\n")

    history = []
    while True:
        user_text = input("Ти: ").strip()

        if user_text.lower() == "/exit":
            print("Verity: До зустрічі.")
            break
        if user_text.lower() == "/clear":
            history.clear()
            print("Історію очищено.")
            continue

        if not user_text:
            continue

        prompt = "".join(f"Користувач: {q}\nАсистент: {a}\n" for q, a in history[-3:])
        prompt += f"Користувач: {user_text}\nАсистент:"
        context = encode(prompt, token_to_id)

        generated = generate(
            model,
            context,
            config,
            token_to_id
        )

        answer = decode(generated, id_to_token).strip()
        print("Verity:", answer if answer else "...")
        if answer:
            history.append((user_text, answer))


if __name__ == "__main__":
    main()
