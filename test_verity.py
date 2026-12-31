import json
import unittest
from pathlib import Path

import torch
from clean_corpus import normalize, split_name, OUT
from train_v3 import conversation_examples

ROOT = Path(__file__).resolve().parent


class PipelineTests(unittest.TestCase):
    def test_short_dialogue_memory(self):
        from dialogue_memory import DialogueMemory
        memory = DialogueMemory()
        self.assertIn("Привіт", memory.reply("Привіт!"))
        self.assertIn("Добре", memory.reply("Як твої справи?"))
        self.assertIn("Verity", memory.reply("Ти хто?"))
        self.assertEqual(memory.reply("2+2"), "Буде 4.")
        self.assertEqual(memory.reply("два плюс два"), "Буде 4.")
        self.assertIsNone(memory.reply("Який прогноз погоди у Львові на завтра?"))

    def test_normalization_and_split(self):
        self.assertEqual(normalize("  Привіт\n  світе! "), "Привіт світе!")
        self.assertEqual(split_name("текст"), split_name("текст"))

    def test_clean_splits_disjoint(self):
        def read(split):
            return {json.loads(line)["text"].casefold()
                    for line in (OUT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()}
        self.assertFalse(read("train") & read("val"))

    def test_context_and_labels(self):
        tokens = {"<UNK>": 0, "<EOS>": 1}
        tokens.update({c: i+2 for i, c in enumerate(set("Користувач: Асистент:Привіт!Добре.\n"))})
        examples = conversation_examples([("Привіт!", "Добре."), ("Як?", "Добре.")], tokens, 128)
        for x, y in examples:
            self.assertEqual(len(x), len(y))
            self.assertEqual(y[-1], tokens["<EOS>"])
            self.assertIn(-100, y)
            self.assertLessEqual(len(x), 128)
        self.assertGreater(len(examples[1][0]), len(examples[0][0]))

    def test_model_forward(self):
        from model import VerityCAI, VerityConfig
        model = VerityCAI(VerityConfig(vocab_size=20, block_size=16, n_embd=16, n_head=4, n_layer=1))
        x = torch.randint(20, (2, 8))
        logits, loss = model(x, x)
        self.assertEqual(tuple(logits.shape), (2, 8, 20))
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
