"""Local response selection for familiar short questions."""
import math
import re
from collections import Counter
from dialogue_curriculum import INTENTS

ALIASES = {
    0: ["Привіт", "Привіт!", "Добрий день", "Добрий ранок", "Доброго дня"],
    1: ["Як твої справи?", "Як справи?", "Як ти?"],
    2: ["Ти хто?", "Хто ти?", "Як тебе звати?"],
    3: ["Дякую", "Дякую!"],
    4: ["Бувай", "До побачення"],
    6: ["Що ти вмієш?"],
    8: ["Допоможи мені"],
    40: ["Хто ти такий?", "Ти бот?"],
}


def normalize(text):
    return " ".join(re.findall(r"[а-яіїєґa-z0-9]+", text.casefold().replace("’", "'")))


def features(text):
    words = normalize(text).split()
    joined = " " + " ".join(words) + " "
    result = Counter("c:" + joined[i:i+n] for n in (3, 4)
                     for i in range(max(0, len(joined)-n+1)))
    result.update("w:" + w for w in words)
    result.update("b:" + a + " " + b for a, b in zip(words, words[1:]))
    return result


class DialogueMemory:
    def __init__(self, holdout=False):
        self.rows = [(q, a) for questions, a in INTENTS
                     for i, q in enumerate(questions) if not holdout or i < len(questions)-1]
        if not holdout:
            for index, questions in ALIASES.items():
                self.rows.extend((q, INTENTS[index][1]) for q in questions)
        self.exact = {normalize(q): a for q, a in self.rows}
        counts = [features(q) for q, _ in self.rows]
        df = Counter(k for row in counts for k in row)
        self.idf = {k: math.log((len(counts)+1)/(v+1)) + 1 for k, v in df.items()}
        self.vectors = [self.vector(c) for c in counts]

    def vector(self, counts):
        weights = {k: (1 + math.log(v)) * self.idf[k] for k, v in counts.items() if k in self.idf}
        norm = math.sqrt(sum(v*v for v in weights.values())) or 1
        return {k: v/norm for k, v in weights.items()}

    def reply(self, question):
        words = {"один": 1, "одна": 1, "два": 2, "дві": 2, "три": 3, "чотири": 4,
                 "п'ять": 5, "шість": 6, "сім": 7, "вісім": 8, "дев'ять": 9, "десять": 10}
        verbal = re.fullmatch(r"\s*(?:скільки\s+буде\s+)?(.+?)\s+плюс\s+(.+?)\s*[?!.]?\s*",
                              question.casefold().replace("’", "'"))
        if verbal:
            a, b = (s.strip().rstrip("?!.") for s in verbal.groups())
            if a in words and b in words:
                return f"Буде {words[a] + words[b]}."
        # Handle only a complete, simple addition expression.
        match = re.fullmatch(r"\s*(?:скільки\s+буде\s+|обчисли\s+)?(\d{1,6})\s*\+\s*(\d{1,6})\s*[?!.]?\s*",
                             question, flags=re.IGNORECASE)
        if match:
            return f"Буде {int(match[1]) + int(match[2])}."
        normalized = normalize(question)
        if normalized in self.exact:
            return self.exact[normalized]
        query = self.vector(features(question))
        scores = {}
        for (_, answer), vector in zip(self.rows, self.vectors):
            score = sum(v * vector.get(k, 0) for k, v in query.items())
            scores[answer] = max(scores.get(answer, 0), score)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked or ranked[0][1] < 0.60:
            return None
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.15:
            return None
        return ranked[0][0]
