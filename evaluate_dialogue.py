"""Small behavioral smoke test. Review responses as well as exact-match scores."""
import json
import torch
import generate as g

CASES = [
    ("Привіт!", ["привіт", "добрий день"]),
    ("Як твої справи?", ["добре", "нормально"]),
    ("Скільки буде 2 + 2?", ["4", "чотири"]),
    ("Ти хто?", ["verity"]),
    ("Дякую!", ["будь ласка", "прошу"]),
]


def main():
    torch.manual_seed(123)
    tokens, inverse = g.load_tokenizer()
    checkpoint = torch.load(g.MODEL_PATH, map_location="cpu", weights_only=True)
    config = g.VerityConfig(**checkpoint["config"])
    model = g.VerityCAI(config)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    passed = 0
    for question, hints in CASES:
        prompt = f"Користувач: {question}\nАсистент:"
        answer = g.decode(g.generate(model, g.encode(prompt, tokens), config, tokens), inverse).strip()
        match = any(hint in answer.casefold() for hint in hints)
        passed += match
        print(json.dumps({"question": question, "answer": answer, "keyword_match": match}, ensure_ascii=False))
    print(f"Keyword matches: {passed}/{len(CASES)}. Matches do not establish correctness.")


if __name__ == "__main__":
    main()
