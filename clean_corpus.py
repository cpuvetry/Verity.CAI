"""Build a reproducible, deduplicated corpus without changing raw files."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "v3"


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def split_name(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "val" if int.from_bytes(digest[:4], "big") % 10 == 0 else "train"


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = set()
    rows = {"train": [], "val": []}
    counts = {"duplicate": 0, "filtered": 0, "dialogue": 0}
    for path in sorted(RAW.rglob("*.txt")):
        content = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                            if not line.lstrip().startswith("#"))
        for paragraph in content.split("\n\n"):
            text = normalize(paragraph)
            if text.startswith("Користувач:"):
                counts["dialogue"] += 1
                continue
            if len(text) < 40 or len(text) > 4000 or len(re.findall(r"[А-Яа-яІіЇїЄєҐґ]", text)) < 20:
                counts["filtered"] += 1
                continue
            key = text.casefold()
            if key in seen:
                counts["duplicate"] += 1
                continue
            seen.add(key)
            rows[split_name(key)].append({"text": text, "source": str(path.relative_to(RAW))})
    for split, items in rows.items():
        (OUT / f"{split}.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    counts.update({f"{split}_paragraphs": len(items) for split, items in rows.items()})
    counts.update({f"{split}_characters": sum(len(x["text"]) for x in items)
                   for split, items in rows.items()})
    (OUT / "report.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
