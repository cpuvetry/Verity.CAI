
import json
import torch
from pathlib import Path
from model import VerityCAI, VerityConfig

BASE_DIR = Path(__file__).parent
TOKENIZER_PATH = BASE_DIR / "data" / "processed" / "tokenizer.json"
DATA_DIR = BASE_DIR / "data" / "raw"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

LATEST_PATH = CHECKPOINT_DIR / "verity_dialogue_latest.pt"
FINAL_PATH = CHECKPOINT_DIR / "verity_dialogue.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 8
MAX_STEPS = 500
LEARNING_RATE = 3e-4
SAVE_EVERY = 50

# False = нове навчання
# True = продовження з останнього збереження
RESUME = False


def load_tokenizer():
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_text():
    texts = []

    for path in sorted(DATA_DIR.rglob("*.txt")):
        lines = path.read_text(encoding="utf-8").splitlines()

        # Пропускаємо коментарі в навчальних файлах
        content = "\n".join(
            line for line in lines
            if not line.lstrip().startswith("#")
        )

        if content.strip():
            texts.append(content)

    if not texts:
        raise RuntimeError("Не знайдено навчальних текстів!")

    return "\n\n".join(texts)


def save_checkpoint(path, model, optimizer, config, step, vocab_size):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.__dict__,
        "step": step,
        "vocab_size": vocab_size
    }, path)


def main():
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    tokenizer = load_tokenizer()
    token_to_id = tokenizer["token_to_id"]
    vocab_size = tokenizer["vocab_size"]

    if len(token_to_id) != vocab_size:
        raise RuntimeError("Розмір словника не збігається!")

    text = load_text()

    unknown_id = token_to_id["<UNK>"]
    ids = [token_to_id.get(char, unknown_id) for char in text]

    data = torch.tensor(ids, dtype=torch.long, device=DEVICE)

    config = VerityConfig(
        vocab_size=vocab_size,
        block_size=128
    )

    if len(data) <= config.block_size + 1:
        raise RuntimeError("Недостатньо тексту для навчання!")

    model = VerityCAI(config).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_step = 0

    if RESUME:
        if not LATEST_PATH.exists():
            raise RuntimeError("Немає збереження для продовження!")

        checkpoint = torch.load(
            LATEST_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        if checkpoint["vocab_size"] != vocab_size:
            raise RuntimeError("Словник змінився! Почніть нове навчання.")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]

        print(f"Продовження з кроку {start_step}")

    parameters = sum(p.numel() for p in model.parameters())

    print("VERITY.CAI - TRAINING")
    print("=====================")
    print(f"Device: {DEVICE}")
    print(f"Vocabulary: {vocab_size}")
    print(f"Training tokens: {len(data):,}")
    print(f"Parameters: {parameters:,}")
    print(f"Steps: {MAX_STEPS}")
    print()

    model.train()

    for step in range(start_step, MAX_STEPS):
        indices = torch.randint(
            0,
            len(data) - config.block_size - 1,
            (BATCH_SIZE,),
            device=DEVICE
        )

        x = torch.stack([
            data[i:i + config.block_size] for i in indices
        ])

        y = torch.stack([
            data[i + 1:i + config.block_size + 1] for i in indices
        ])

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        completed = step + 1

        if completed % 10 == 0:
            print(
                f"Step {completed:3d}/{MAX_STEPS} | "
                f"Loss: {loss.item():.4f}"
            )

        if completed % SAVE_EVERY == 0:
            save_checkpoint(
                LATEST_PATH, model, optimizer,
                config, completed, vocab_size
            )
            print(f"Збережено: крок {completed}")

    save_checkpoint(
        FINAL_PATH, model, optimizer,
        config, MAX_STEPS, vocab_size
    )

    save_checkpoint(
        LATEST_PATH, model, optimizer,
        config, MAX_STEPS, vocab_size
    )

    print("\nНавчання завершено!")
    print(f"Модель: {FINAL_PATH}")


if __name__ == "__main__":
    main()
