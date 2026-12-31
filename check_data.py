
from pathlib import Path

FILES = [
    Path("data/raw/language/alphabet.txt"),
    Path("data/raw/language/ukrainian.txt"),
    Path("data/raw/language/grammar.txt"),
    Path("data/raw/language/knowledge.txt"),
]

print("VERITY.CAI - DATA CHECK")
print("=" * 40)

all_ok = True

for file in FILES:
    print(f"\nФайл: {file.name}")

    if not file.exists():
        print("ПОМИЛКА: файл не знайдено!")
        all_ok = False
        continue

    try:
        text = file.read_text(encoding="utf-8")
        if not text.strip():
            print("ПОМИЛКА: файл порожній!")
            all_ok = False
            continue

        print("UTF-8: OK")
        print(f"Символів: {len(text)}")
        print(f"Слів: {len(text.split())}")
        print("Статус: OK")

    except UnicodeDecodeError:
        print("ПОМИЛКА: неправильне кодування!")
        all_ok = False

print("\n" + "=" * 40)
print("УСІ ФАЙЛИ ПЕРЕВІРЕНО!" if all_ok else "Є ПОМИЛКИ. ПОТРІБНА ПЕРЕВІРКА.")
