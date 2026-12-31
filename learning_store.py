"""Reviewed Wikipedia extracts available for neural training."""
import sqlite3
from contextlib import closing
from pathlib import Path

PATH = Path(__file__).resolve().parent / "data" / "learning.sqlite3"


class LearningStore:
    def __init__(self, path=PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS articles (
                url TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL,
                approved INTEGER NOT NULL DEFAULT 0)""")

    def queue(self, article):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO articles(url,title,text) VALUES (?,?,?)",
                       (article["url"], article["title"], article["text"]))

    def approve(self, url):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute("UPDATE articles SET approved=1 WHERE url=?", (url,)).rowcount > 0

    def articles(self, approved=None):
        with closing(sqlite3.connect(self.path)) as db:
            sql = "SELECT url,title,text,approved FROM articles"
            params = ()
            if approved is not None:
                sql += " WHERE approved=?"
                params = (int(approved),)
            return [dict(zip(("url", "title", "text", "approved"), row))
                    for row in db.execute(sql + " ORDER BY url", params)]
