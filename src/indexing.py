from collections import Counter
import re
from .chunk import Chunk
from math import log
import json
from tqdm import tqdm


class Indexing:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.idfs: dict[str, float] = {}
        self.inverted_index: dict[str: list[int]] = {}
        self.index()
        self.set_idfs()

    def index(self) -> None:
        pattern = re.compile("[a-z0-9]+")
        for chunk in tqdm(self.chunks, desc="indexing", unit=" Chunk", colour="magenta"):
            terms = re.findall(pattern, chunk.content.lower())
            chunk.terms = Counter(terms)
            for term in set(terms):
                chunks = self.inverted_index.get(term, False)
                if not chunks:
                    self.inverted_index[term] = [chunk.id]
                else:
                    self.inverted_index[term].append(chunk.id)

    def save(self) -> None:
        index_fd = open("index.json", mode='w')
        idfs_fd = open("idfs.json", mode='w')
        json.dump(self.inverted_index, index_fd, indent=4)
        json.dump(self.idfs, idfs_fd, indent=4)

    def set_idfs(self) -> None:
        #idf = log(1 + (N - df + 0.5) / (df + 0.5))
        for term, chunks in self.inverted_index.items():
            df = len(chunks)
            N = len(self.chunks)
            self.idfs.update({
                term: log(1 + (N - df + 0.5) / (df + 0.5))
            })
