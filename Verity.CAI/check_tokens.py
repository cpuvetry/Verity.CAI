
import json
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "data" / "raw"
TOKENIZER = ROOT / "data" / "processed" / "tokenizer.json"

with open(TOKENIZER, "r", encoding="utf-8") as f:
    tokenizer = json.load(f)

known = set(tokenizer["token_to_id"])
unknown = {}

for file in RAW.rglob("*.txt"):
    text = file.read_text(encoding="utf-8")

    for char in text:
        if char not in known:
            unknown[char] = unknown.get(char, 0) + 1

print("VERITY.CAI - TOKEN CHECK")
print("========================")
print(f"Vocabulary: {len(known)}")
print(f"Unknown characters: {sum(unknown.values())}")

if unknown:
    print("\nНевідомі символи:")
    for char, count in sorted(unknown.items()):
        print(f"{repr(char)} : {count}")
else:
    print("\nУсі символи присутні у словнику!")

print("\nПеревірку завершено.")
