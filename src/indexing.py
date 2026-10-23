import re
import json
from tqdm import tqdm
from pathlib import Path
from collections import Counter
from math import log
from .chunking import Chunking


class Indexing:
    def __init__(self, max_size: int) -> None:
        self.chunks = Chunking(max_size).get_all_chunks()
        self.idfs: dict[str, float] = {}
        self.df: dict[str: list[int]] = {}

    def index(self) -> None:
        pattern = re.compile("[a-z0-9]+")
        for chunk in tqdm(self.chunks, desc="indexing", unit=" Chunk", colour="magenta"):
            terms = re.findall(pattern, chunk["content"].lower())
            chunk['terms'] = Counter(terms)
            for term in set(terms):
                chunks = self.df.get(term, False)
                if not chunks:
                    self.df[term] = [chunk['id']]
                else:
                    self.df[term].append(chunk['id'])

    def save(self) -> None:
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "df.json", mode='w') as fb:
            json.dump(self.df, fb)
        with open(top / "chunks.json", mode='w') as fb:
            json.dump(self.chunks, fb, indent=4)
        with open(top / "idfs.json", mode='w') as fb:
            json.dump(self.idfs, fb, indent=4)


    def set_idfs(self) -> None:
        #idf = log(1 + (N - df + 0.5) / (df + 0.5))
        for term, chunks in self.df.items():
            df = len(chunks)
            N = len(self.chunks)
            self.idfs.update({
                term: log(1 + (N - df + 0.5) / (df + 0.5))
            })
