import json
from pathlib import Path
from .indexing import Indexing
from sentence_transformers import SentenceTransformer


class SemanticIndexing(Indexing):
    def __init__(self) -> None:
        super().__init__()
        self.flat_index: dict[int, list[float]] = self.load_flat_index()

    def load_flat_index(self) -> dict[int, list[float]]:
        path = Path("data/processed/flat_index.json")
        if path.exists():
            with open(path, mode='r') as fb:
                data = json.load(fb)
                return dict(data)
        return {}

    def clean_flat_index(self) -> None:
        removed_chunks = self.get_removed_chunks(
            set(self.flat_index), set(self.chunks)
        )
        for id in removed_chunks:
            self.flat_index.pop(id)

    def index(self) -> None:
        new_chunks = list(self.get_new_chunks(
            set(self.flat_index), set(self.chunks))
        )
        if not new_chunks:
            return
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        chunks = [self.chunks[id]['content'].strip() for id in new_chunks]
        embeddings = embedding_model.encode(
            chunks, show_progress_bar=True,
            batch_size=128
        )
        for index, id in enumerate(new_chunks):
            self.flat_index[id] = embeddings[index].tolist()

    def save_indexing(self) -> None:
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "flat_index.json", mode="w") as fb:
            json.dump(self.flat_index, fb, indent=4)
        super().save_indexing()
