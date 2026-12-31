"""Queue Wikipedia articles for review without approving them."""
import argparse
import time

from learning_store import LearningStore
from wiki_knowledge import WikiKnowledge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("topics", nargs="+")
    args = parser.parse_args()
    wiki, store = WikiKnowledge(), LearningStore()
    for topic in args.topics:
        article = wiki.lookup(topic)
        if article:
            store.queue(article)
            print(article["title"], article["url"], article["text"][:150], flush=True)
        else:
            print("Не знайдено:", topic, flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
