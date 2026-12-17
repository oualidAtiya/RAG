"""Text tokenization for the retrieval pipeline.

This module provides a tokenizer that converts text into a list of
lowercase alphanumeric terms, removing stop words so that only meaningful
terms are used for indexing and searching.
"""

import re
from .stop_words import STOP_WORDS


class Tokenizer():
    """Tokenizer that splits text into filtered lowercase terms.

    The class is used as a namespace: its method is static, so no instance
    is needed.
    """

    @staticmethod
    def tokenize(s: str) -> list[str]:
        """Split a text into lowercase alphanumeric terms without stop words.

        Converts the text to lowercase, extracts every run of letters (a-z)
        and digits, and discards the terms that appear in STOP_WORDS. The
        order of the remaining terms follows their order in the text, and
        repeated terms are kept.

        Args:
            s: The text to tokenize.

        Returns:
            A list of the remaining terms, in order of appearance.
        """
        pattern = re.compile("[a-z0-9]+")
        terms = re.findall(pattern, s.lower())
        terms = [term for term in terms if term not in STOP_WORDS]
        return terms
