import json
from tqdm import tqdm
from pathlib import Path
from math import log
from .chunking import Chunking
from sentence_transformers import SentenceTransformer


class Indexing:
    def __init__(self, max_size: int) -> None:
        self.chunking = Chunking(max_size)
        self.chunks = self.chunking.get_all_chunks()
        self.dl_avg = self.count_dl_avg()
        self.idfs: dict[str, float] = {}
        self.df: dict[str: list[int]] = self.load_df()
        self.flat_index: dict[int, list[float]] = {}
        self.clean_df()

    def load_df(self) -> dict:
        path = Path("data/processed/df.json")
        if path.exists():
            with open(path, mode='r') as fb:
                data = json.load(fb)
                if not self.chunking.data['is_rebuild']:
                    return data
        return {}

    def clean_df(self) -> None:
        removed_chunks = self.chunking.removed_chunks
        for id, terms in removed_chunks.items():
            for term in terms:
                self.df[term].remove(id)

    def count_dl_avg(self) -> float:
        chunks_len = len(self.chunks)
        if chunks_len > 0:
            return self.chunking.total_length / chunks_len
        return 0

    def lexical_indexing(self) -> None:
        start_index = self.chunking.new_start_index
        iterable = tqdm(self.chunks[start_index:], desc="lexical indexing", unit=" Chunk", colour="magenta")
        for id, chunk in enumerate(iterable, start_index):
            for term in set(chunk['terms']):
                chunks = self.df.get(term, False)
                if not chunks:
                    self.df[term] = [id]
                else:
                    self.df[term].append(id)

    def semantic_indexing(self) -> None:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        chunks = [chunk['content'].strip() for chunk in self.chunks[:128]]
        embeddings = embedding_model.encode(chunks, show_progress_bar=True, batch_size=128)
        for id, embedding in enumerate(embeddings):
            self.flat_index[id] = embedding.tolist()

    def save(self) -> None:
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "chunks.json", mode='w') as fb:
            json.dump({"chunks": self.chunks, "dl_avg": self.dl_avg}, fb, indent=4)
        if self.flat_index:
            with open(top / "flat_index.json", mode="w") as fb:
                json.dump(self.flat_index, fb, indent=4)
            return
        with open(top / "df.json", mode='w') as fb:
            json.dump(self.df, fb)
        with open(top / "idfs.json", mode='w') as fb:
            json.dump(self.idfs, fb, indent=4)

        print("\033[1;35mIngestion complete! Indices saved under data/processed/\033[0m")

    def set_idfs(self) -> None:
        #idf = log(1 + (N - df + 0.5) / (df + 0.5))
        for term, chunks in self.df.items():
            df = len(chunks)
            n = len(self.chunks)
            self.idfs.update({
                term: log(1 + (n - df + 0.5) / (df + 0.5))
            })
