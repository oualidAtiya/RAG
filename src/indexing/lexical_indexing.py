import json
from tqdm import tqdm
from pathlib import Path
from math import log
from .indexing import Indexing


class LexicalIndexing(Indexing):
    def __init__(self) -> None:
        super().__init__()
        self.indexing_data = self.load_data()
        self.idfs: dict[str, list[float]] = {}
        self.df: dict[str: list[int]] = self.indexing_data['df']
        self.prev_chunks = self.indexing_data['chunks']

    def load_data(self) -> dict:
        path = Path("data/processed/lexical_indexing.json")
        data = {
            "df": {},
            "chunks": {}
        }
        if path.exists():
            with open(path, mode='r') as fb:
                loaded_data = json.load(fb)
                data['df'] = loaded_data['df']
                data['chunks'] = loaded_data['chunks']
        return data

    def clean_df(self) -> None:
        removed_ids = self.get_removed_chunks(
            set(self.prev_chunks), set(self.chunks)
        )
        for id in removed_ids:
            for term in self.prev_chunks[id]:
                ids = self.df[term]
                ids.remove(id)
                if not ids:
                    self.df.pop(term)

    def index(self) -> None:
        new_ids = self.get_new_chunks(
            set(self.prev_chunks), set(self.chunks)
        )
        iterable = tqdm(
            new_ids, desc="lexical indexing",
            unit=" Chunk", colour="magenta"
        )
        for id in iterable:
            for term in set(self.chunks[id]['terms']):
                chunks = self.df.get(term, False)
                if not chunks:
                    self.df[term] = [id]
                else:
                    self.df[term].append(id)

    def save_indexing(self) -> None:
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "lexical_indexing.json", mode='w') as fb:
            lexical_indexing = {
                "df": self.df,
                "idfs": self.idfs,
                "chunks": {
                    id: list(chunk["terms"])
                    for id, chunk in self.chunks.items()
                }
            }
            json.dump(lexical_indexing, fb, indent=4)
        super().save_indexing()

    def set_idfs(self) -> None:
        for term, chunks in self.df.items():
            df = len(chunks)
            n = len(self.chunks)
            self.idfs.update({
                term: log(1 + (n - df + 0.5) / (df + 0.5))
            })
