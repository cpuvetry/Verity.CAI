
import json
from pathlib import Path

import torch

from model import VerityCAI, VerityConfig


BASE_DIR = Path(__file__).resolve().parent
TOKENIZER_PATH = BASE_DIR / "data" / "processed" / "tokenizer.json"
MODEL_PATH = BASE_DIR / "checkpoints" / "verity_dialogue.pt"

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
TOP_K = 20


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

            current = torch.cat((current, next_id), dim=1)

    return current[0, len(context):].tolist()


def main():
    print("VERITY.CAI")
    print("------------------------------")

    if not TOKENIZER_PATH.exists():
        print("ПОМИЛКА: Не знайдено tokenizer.json")
        return

    if not MODEL_PATH.exists():
        print("ПОМИЛКА: Не знайдено verity_dialogue.pt")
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

    print("Модель: verity_dialogue.pt")
    print(f"Словник: {config.vocab_size}")
    print("Готовий до розмови.")
    print("Для виходу введи /exit.\n")

    while True:
        user_text = input("Ти: ").strip()

        if user_text.lower() == "/exit":
            print("Verity: До зустрічі.")
            break

        if not user_text:
            continue

        prompt = f"Ти: {user_text}\nVerity:"
        context = encode(prompt, token_to_id)

        generated = generate(
            model,
            context,
            config,
            token_to_id
        )

        answer = decode(generated, id_to_token).strip()
        print("Verity:", answer if answer else "...")


if __name__ == "__main__":
    main()
