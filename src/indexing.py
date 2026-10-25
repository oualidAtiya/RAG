import json
from tqdm import tqdm
from pathlib import Path
from math import log
from .chunking import Chunking


class Indexing:
    def __init__(self, max_size: int) -> None:
        self.chunking = Chunking(max_size)
        self.chunks = self.chunking.get_all_chunks()
        self.dl_avg = self.chunking.total_length / len(self.chunks)
        self.idfs: dict[str, float] = {}
        self.df: dict[str: list[int]] = {}

    def index(self) -> None:
        for id, chunk in enumerate(tqdm(self.chunks, desc="indexing", unit=" Chunk", colour="magenta")):
            for term in set(chunk['terms']):
                chunks = self.df.get(term, False)
                if not chunks:
                    self.df[term] = [id]
                else:
                    self.df[term].append(id)

    def save(self) -> None:
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "df.json", mode='w') as fb:
            json.dump(self.df, fb)
        with open(top / "chunks.json", mode='w') as fb:
            json.dump({"chunks": self.chunks, "dl_avg": self.dl_avg}, fb, indent=4)
        with open(top / "idfs.json", mode='w') as fb:
            json.dump(self.idfs, fb, indent=4)
        print("\033[1;35mIngestion complete! Indices saved under data/processed/\033[0m")

    def set_idfs(self) -> None:
        #idf = log(1 + (N - df + 0.5) / (df + 0.5))
        for term, chunks in self.df.items():
            df = len(chunks)
            N = len(self.chunks)
            self.idfs.update({
                term: log(1 + (N - df + 0.5) / (df + 0.5))
            })
