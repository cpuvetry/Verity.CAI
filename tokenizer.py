
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_PATH = ROOT / "data" / "processed" / "tokenizer.json"

SPECIAL_TOKENS = [
    "<PAD>",
    "<UNK>",
    "<BOS>",
    "<EOS>",
]

# Базові символи, які мають бути доступні завжди
BASE_CHARACTERS = (
    " абвгґдеєжзиіїйклмнопрстуфхцчшщьюя"
    "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    ".,!?;:-—–()[]{}\"'«»…/\\@#$%^&*_+=<>|~`"
    "\n\t"
)


class VerityTokenizer:
    def __init__(self):
        self.token_to_id = {}
        self.id_to_token = {}

    def train(self, texts, vocab_size=4096):
        counter = Counter()

        for text in texts:
            counter.update(text)

        self.token_to_id = {
            token: idx
            for idx, token in enumerate(SPECIAL_TOKENS)
        }

        # Спочатку додаємо базові символи
        for char in BASE_CHARACTERS:
            if char not in self.token_to_id:
                self.token_to_id[char] = len(self.token_to_id)

        # Потім решту символів із корпусу
        for token, _ in counter.most_common(vocab_size):
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

        self.id_to_token = {
            idx: token
            for token, idx in self.token_to_id.items()
        }

    def encode(self, text):
        unknown_id = self.token_to_id["<UNK>"]

        return [
            self.token_to_id.get(char, unknown_id)
            for char in text
        ]

    def decode(self, ids):
        ignored = {"<PAD>", "<BOS>", "<EOS>"}

        return "".join(
            self.id_to_token.get(idx, "<UNK>")
            for idx in ids
            if self.id_to_token.get(idx) not in ignored
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": 1,
            "type": "character",
            "vocab_size": len(self.token_to_id),
            "token_to_id": self.token_to_id,
        }

        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.token_to_id = data["token_to_id"]

        self.id_to_token = {
            int(idx): token
            for token, idx in self.token_to_id.items()
        }


def load_corpus():
    texts = []

    for file in DATA_DIR.rglob("*.txt"):
        text = file.read_text(encoding="utf-8")

        if text.strip():
            texts.append(text)
            print(f"Завантажено: {file.relative_to(ROOT)}")

    return texts


def main():
    print("VERITY.CAI - TOKENIZER")
    print("=" * 40)

    texts = load_corpus()

    if not texts:
        print("ПОМИЛКА: навчальні тексти не знайдено!")
        return

    test_text = "Привіт! Я Verity, створений cpu.vetry."

    tokenizer = VerityTokenizer()
    tokenizer.train(texts + [test_text])

    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    tokenizer.save(OUTPUT_PATH)

    print("\nРезультати:")
    print(f"Документів: {len(texts)}")
    print(f"Розмір словника: {len(tokenizer.token_to_id)}")
    print(f"Токенів у тесті: {len(encoded)}")
    print(f"Текст відновлено: {decoded == test_text}")
    print(f"Словник збережено: {OUTPUT_PATH}")

    if decoded != test_text:
        print("ПОМИЛКА: текст не відновився!")
        print("Оригінал:", repr(test_text))
        print("Результат:", repr(decoded))
    else:
        print("\nTOKENIZER: OK")


if __name__ == "__main__":
    main()
