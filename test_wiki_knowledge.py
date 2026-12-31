import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from verity_v5 import topic_from_question
from wiki_knowledge import WikiKnowledge, clean_extract


class WikiTests(unittest.TestCase):
    def test_topics(self):
        self.assertEqual(topic_from_question("Що таке Марс?"), "Марс")
        self.assertIsNone(topic_from_question("Привіт!"))

    def test_lookup_and_cache(self):
        responses = [
            {"search": [{"pageid": 123}]},
            {"pages": {"123": {"title": "Марс", "extract": "Марс — планета.",
                                "fullurl": "https://uk.wikipedia.org/wiki/Марс"}}}
        ]
        with tempfile.TemporaryDirectory() as directory:
            wiki = WikiKnowledge(Path(directory) / "cache.sqlite3")
            with patch("wiki_knowledge.request_json", side_effect=responses) as request:
                first = wiki.lookup("Марс")
                second = wiki.lookup("Марс")
                self.assertFalse(first["cached"])
                self.assertTrue(second["cached"])
                self.assertEqual(request.call_count, 2)

    def test_network_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            wiki = WikiKnowledge(Path(directory) / "cache.sqlite3")
            with patch("wiki_knowledge.request_json", side_effect=URLError("offline")):
                self.assertIsNone(wiki.lookup("Марс"))

    def test_extract(self):
        self.assertEqual(clean_extract("Украї́на (МФА: ) — держава."), "Україна — держава.")


if __name__ == "__main__":
    unittest.main()
