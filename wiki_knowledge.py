"""Read Ukrainian Wikipedia introductions and cache results locally."""
import json
import re
import sqlite3
import time
import unicodedata
from contextlib import closing
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://uk.wikipedia.org/w/api.php"
CACHE = Path(__file__).resolve().parent / "data" / "knowledge_cache.sqlite3"
TTL = 24 * 60 * 60


def clean_extract(text):
    text = unicodedata.normalize("NFC", text.replace("\u0301", ""))
    text = re.sub(r"\([^()]*:\s*\)", "", text)
    text = " ".join(text.split())
    # Avoid displaying an unfinished final fragment from the API.
    if text.endswith("...") or text.endswith("…"):
        end = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
        if end > 100:
            text = text[:end+1]
    return text


def request_json(params):
    query = urllib.parse.urlencode({"action": "query", "format": "json", **params})
    request = urllib.request.Request(API + "?" + query, headers={
        "User-Agent": "VerityCAI/0.5 (local Ukrainian learning assistant)"})
    with urllib.request.urlopen(request, timeout=12) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if "error" in payload:
        raise ValueError("Wikipedia API returned an error")
    return payload["query"]


class WikiKnowledge:
    def __init__(self, path=CACHE):
        self.path = Path(path)

    def lookup(self, term):
        term = " ".join(term.split()).strip()
        if not term or len(term) > 120:
            return None
        key = term.casefold()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS knowledge (term TEXT PRIMARY KEY, saved REAL, body TEXT)")
            row = db.execute("SELECT saved, body FROM knowledge WHERE term = ?", (key,)).fetchone()
        if row and time.time() - row[0] < TTL:
            result = json.loads(row[1])
            result["text"] = clean_extract(result["text"])
            return {**result, "cached": True}
        try:
            results = request_json({"list": "search", "srsearch": term, "srnamespace": 0, "srlimit": 3})
            hits = results.get("search", [])
            if not hits:
                return None
            pages = request_json({"pageids": hits[0]["pageid"], "prop": "extracts|info",
                                  "exintro": 1, "explaintext": 1, "exchars": 600,
                                  "inprop": "url"}).get("pages", {})
            page = next(iter(pages.values()), {})
            extract = clean_extract(page.get("extract", ""))
            url = page.get("fullurl", "")
            if not extract or not url.startswith("https://uk.wikipedia.org/"):
                return None
            result = {"title": page["title"], "text": extract, "url": url}
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("INSERT OR REPLACE INTO knowledge VALUES (?, ?, ?)",
                           (key, time.time(), json.dumps(result, ensure_ascii=False)))
            return {**result, "cached": False}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, json.JSONDecodeError):
            if row:
                return {**json.loads(row[1]), "cached": True, "stale": True}
            return None
