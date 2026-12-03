import re
from .stop_words import STOP_WORDS


class Tokenizer():
    @staticmethod
    def tokenize(s: str) -> list[str]:
        pattern = re.compile("[a-z0-9]+")
        terms = re.findall(pattern, s.lower())
        terms = [term for term in terms if term not in STOP_WORDS]
        return terms
