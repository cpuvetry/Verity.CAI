import json
import torch
from pathlib import Path
from model import VerityCAI, VerityConfig

BASE_DIR = Path(__file__).parent
TOKENIZER_PATH = BASE_DIR / "data" / "processed" / "tokenizer.json"
DATA_DIR = BASE_DIR / "data" / "raw"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

# Нові імена: старі verity_*.pt не перезаписуються.
# Є v2_latest.pt — навчання продовжується. Щоб почати заново, перейменуйте його і v2_best.pt.
LATEST_PATH = CHECKPOINT_DIR / "v2_latest.pt"
BEST_PATH = CHECKPOINT_DIR / "v2_best.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 16
MAX_STEPS = 5000
LEARNING_RATE = 3e-4
EVAL_EVERY = 100
# Яку приблизно частку навчального тексту мають займати діалоги
DIALOG_SHARE = 0.2


def load_tokenizer():
    with open(TOKENIZER_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_paragraphs():
    paragraphs = []
    for path in sorted(DATA_DIR.rglob("*.txt")):
        content = "\n".join(
            line for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )
        paragraphs += [p.strip() for p in content.split("\n\n") if p.strip()]
    if not paragraphs:
        raise RuntimeError("Не знайдено навчальних текстів!")
    return paragraphs


def encode_paragraph(text, token_to_id):
    unknown_id = token_to_id["<UNK>"]
    ids = [token_to_id.get(char, unknown_id) for char in text]
    # Пара «запит → відповідь» закінчується <EOS>, щоб модель вчилася зупинятися
    if text.startswith("Користувач:"):
        ids.append(token_to_id["<EOS>"])
    newline = token_to_id["\n"]
    return ids + [newline, newline]


def split_data(paragraphs, token_to_id):
    # Кожен десятий абзац свого типу — для перевірки, модель на ньому не вчиться
    dialogs = [p for p in paragraphs if p.startswith("Користувач:")]
    other = [p for p in paragraphs if not p.startswith("Користувач:")]
    train_dialogs = [p for i, p in enumerate(dialogs) if i % 10 != 9]
    train_other = [p for i, p in enumerate(other) if i % 10 != 9]
    val = dialogs[9::10] + other[9::10]

    repeat = 1
    if train_dialogs:
        dialog_chars = sum(map(len, train_dialogs))
        wanted = DIALOG_SHARE / (1 - DIALOG_SHARE) * sum(map(len, train_other))
        repeat = max(1, round(wanted / dialog_chars))

    def encode(parts):
        return torch.tensor(
            [i for p in parts for i in encode_paragraph(p, token_to_id)],
            dtype=torch.long
        )

    return encode(train_other + train_dialogs * repeat), encode(val)


def get_batch(data, block_size):
    starts = torch.randint(0, len(data) - block_size, (BATCH_SIZE,))
    x = torch.stack([data[i:i + block_size] for i in starts])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in starts])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def validation_loss(model, data, block_size):
    model.eval()
    # Той самий набір фрагментів щоразу, щоб числа можна було порівнювати
    with torch.random.fork_rng():
        torch.manual_seed(0)
        losses = [model(*get_batch(data, block_size))[1].item() for _ in range(20)]
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(path, model, optimizer, config, step, best, val_size):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": config.__dict__,
        "step": step,
        "vocab_size": config.vocab_size,
        "best": best,
        "val_size": val_size
    }, temporary)
    # Перервана в цей момент програма не зіпсує попередній файл
    temporary.replace(path)


def main():
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    token_to_id = load_tokenizer()["token_to_id"]
    config = VerityConfig(vocab_size=len(token_to_id))
    train_data, val_data = split_data(load_paragraphs(), token_to_id)

    if min(len(train_data), len(val_data)) <= config.block_size:
        raise RuntimeError("Недостатньо тексту для навчання!")

    model = VerityCAI(config).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    start_step, best = 0, float("inf")

    if LATEST_PATH.exists():
        checkpoint = torch.load(LATEST_PATH, map_location=DEVICE, weights_only=True)
        if checkpoint["vocab_size"] != config.vocab_size:
            raise RuntimeError("Словник змінився! Перейменуйте v2_latest.pt і v2_best.pt.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        # Після зміни даних старий найкращий loss не порівнюваний
        if checkpoint["val_size"] == len(val_data):
            best = checkpoint["best"]
        print(f"Продовження з кроку {start_step}")

    print(f"Device: {DEVICE} | train: {len(train_data):,} | val: {len(val_data):,}")

    model.train()

    for step in range(start_step + 1, MAX_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(*get_batch(train_data, config.block_size))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % EVAL_EVERY == 0 or step == MAX_STEPS:
            val = validation_loss(model, val_data, config.block_size)
            print(f"Step {step}/{MAX_STEPS} | train {loss.item():.3f} | val {val:.3f}")
            if val < best:
                best = val
                save_checkpoint(BEST_PATH, model, optimizer, config, step, best, len(val_data))
            save_checkpoint(LATEST_PATH, model, optimizer, config, step, best, len(val_data))

    print("\nНавчання завершено!")


if __name__ == "__main__":
    main()
