from .searching import Searching
from ..models import MinimalSource
from ..errors import SearchingError
from sentence_transformers.util import cos_sim
from sentence_transformers import SentenceTransformer

class SemanticSearching(Searching):
    def __init__(self):
        super().__init__()
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.flat_index = self.load_indexing_data()
        self.is_match()

    def is_match(self) -> bool:
        match = super().is_match(set(self.chunks), set(self.flat_index))
        if not match:
            raise SearchingError("a mismatch between flat index chunks and chunks store please run semantic indexing.")
        return True

    def load_indexing_data(self) -> None:
        super().load_indexing_data()
        data = self.load_file("data/processed/flat_index.json")
        return data

    def search(self, query: str, k: int) -> list[MinimalSource]:
        query_embedding = self.embedding_model.encode(query)
        chunks_embedding = list(self.flat_index.values())
        scores = cos_sim(query_embedding, chunks_embedding).tolist()[0]
        formated_scores = [(chunk_id, scores[i]) for i, chunk_id in enumerate(self.flat_index)]
        top_k = sorted(formated_scores, key=lambda x: x[1], reverse=True)[:k]
        search_results = [
            (chunk_id, MinimalSource(
                file_path=self.chunks[chunk_id]["file_path"],
                first_character_index=self.chunks[chunk_id]["first_character_index"],
                last_character_index=self.chunks[chunk_id]["last_character_index"]
            )
            )
            for chunk_id, _ in top_k
        ]
        return search_results
