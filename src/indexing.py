from collections import Counter
import re
from .chunk import Chunk
from math import log

class Indexing:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.index: dict[str, dict[str, list[tuple[int, int]]]] = {}
        self.terms_idf: dict[str, float] = {}
        self.set_index()
        self.set_terms_idf()

    def chunks_to_terms(self) -> dict[int: list[str]]:
        pattern = re.compile("[a-z0-9]+")
        splited_chunks = {}
        for chunk in self.chunks:
            splited_chunks.update({
                chunk.id: re.findall(pattern, chunk.content.lower())
            })
        return splited_chunks

    def set_terms_idf(self) -> None:
        #idf = log(1 + (N - df + 0.5) / (df + 0.5))
        terms_idf = {}
        for term, counts in self.index.items():
            df = len(counts)
            N = Chunk.id - 1
            terms_idf.update({
                term: log(1 + (N - df + 0.5) / (df + 0.5))
            })
        self.terms_idf =  terms_idf

    def set_index(self) -> None:
        index = {}
        terms = self.chunks_to_terms()
        for chunk_id, terms in terms.items():
            counts = Counter(terms)
            for term, count in counts.items():
                elements = index.get(term, False)
                if not elements:
                    index.update({
                        term: [(chunk_id, count)]
                    })
                else:
                    elements.append((chunk_id, count))
        self.index = index
