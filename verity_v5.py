"""Verity v5: short local replies and sourced Ukrainian Wikipedia lookups."""
import re

from dialogue_memory import DialogueMemory
from wiki_knowledge import WikiKnowledge


def topic_from_question(question):
    match = re.fullmatch(r"(?:що таке|хто такий|хто така|розкажи про)\s+(.+?)\s*[?!.]?",
                         question.strip(), flags=re.IGNORECASE)
    return match[1].strip(" ?!.") if match else None


def main():
    memory = DialogueMemory()
    wiki = WikiKnowledge()
    print("VERITY.CAI v5 | локальні відповіді + українська Вікіпедія")
    print("/wiki тема — пошук, /exit — вихід.")
    print("Для пошуку тема передається українській Вікіпедії.\n")
    while True:
        try:
            question = input("Ти: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() == "/exit":
            break
        if not question:
            continue
        explicit = question.lower().startswith("/wiki ")
        if question.lower() == "/wiki":
            print("Verity: Після /wiki напиши тему пошуку.")
            continue
        if not explicit:
            answer = memory.reply(question)
            if answer:
                print("Verity:", answer)
                continue
        topic = question[6:].strip() if explicit else topic_from_question(question)
        if not topic:
            print("Verity: Я не зовсім зрозуміла. Спробуй /wiki і назву теми.")
            continue
        result = wiki.lookup(topic)
        if not result:
            print("Verity: Не вдалося знайти статтю. Спробуй іншу назву або перевір інтернет.")
            continue
        status = "застарілий кеш" if result.get("stale") else "кеш" if result["cached"] else "Вікіпедія"
        print(f"Verity: {result['title']} — {result['text']}")
        print(f"Джерело ({status}): {result['url']}")
        print("Текст Вікіпедії доступний за ліцензією CC BY-SA.\n")


if __name__ == "__main__":
    main()
