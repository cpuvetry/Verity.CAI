
from pathlib import Path
import json

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
OUTPUT = ROOT / "data" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)

def collect_text(folder):
    texts = []

    if not folder.exists():
        return texts

    for file in folder.rglob("*.txt"):
        text = file.read_text(encoding="utf-8").strip()

        if text:
            texts.append({
                "source": str(file.relative_to(ROOT)),
                "text": text
            })

    return texts


language = collect_text(RAW / "language")
character = collect_text(RAW / "character")

with open(OUTPUT / "language.jsonl", "w", encoding="utf-8") as f:
    for item in language:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

with open(OUTPUT / "character.jsonl", "w", encoding="utf-8") as f:
    for item in character:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("VERITY.CAI — DATA PREPARATION")
print("--------------------------------")
print(f"Language documents: {len(language)}")
print(f"Character documents: {len(character)}")
print(f"Total documents: {len(language) + len(character)}")
print("Preparation completed.")
