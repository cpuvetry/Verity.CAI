"""Набирає вступи випадкових статей української Вікіпедії (ліцензія CC BY-SA)."""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).parent
OUTPUT = BASE_DIR / "data" / "raw" / "language" / "wiki.txt"
TOKENIZER = BASE_DIR / "data" / "processed" / "tokenizer.json"
TARGET_CHARS = 2_000_000
URL = ("https://uk.wikipedia.org/w/api.php?action=query&format=json&generator=random"
       "&grnnamespace=0&grnlimit=20&prop=extracts&exintro=1&explaintext=1&exlimit=20")
HEADERS = {"User-Agent": "Verity.CAI/0.1 (learning project)"}


def clean(text, known):
    text = text.replace("\u0301", "").replace("ʼ", "'").replace("’", "'").replace("\xa0", " ")
    lines = (" ".join(line.split()) for line in text.splitlines())
    # Абзаци з невідомими символами відкидаємо цілими, щоб не калічити слова
    return [
        line for line in lines
        if len(line) >= 200 and set(line) <= known and not line.startswith(("#", "Користувач:"))
    ]


def fetch_pages(max_retries=5):
    for attempt in range(max_retries):
        try:
            request = urllib.request.Request(URL, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read().decode("utf-8")
            payload = json.loads(raw)
            query = payload.get("query")
            if not query or "pages" not in query:
                raise ValueError("Неочікувана структура відповіді API")
            return query["pages"].values()
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
            wait = min(30, 2 * (attempt + 1))
            print(f"Помилка запиту ({exc}), повтор через {wait} сек...")
            time.sleep(wait)
    return []


def main():
    known = set(json.loads(TOKENIZER.read_text(encoding="utf-8"))["token_to_id"])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    old = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
    seen = set(old.split("\n\n"))
    total = len(old)

    with OUTPUT.open("a", encoding="utf-8") as file:
        while total < TARGET_CHARS:
            pages = fetch_pages()
            if not pages:
                print("Серія запитів не вдалася, чекаю 10 сек і пробую знову...")
                time.sleep(10)
                continue

            for page in pages:
                for paragraph in clean(page.get("extract", ""), known):
                    if paragraph not in seen:
                        seen.add(paragraph)
                        file.write(paragraph + "\n\n")
                        total += len(paragraph) + 2
            file.flush()
            print(f"{total:,} / {TARGET_CHARS:,}")
            time.sleep(1)


if __name__ == "__main__":
    main()
