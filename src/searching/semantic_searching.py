from .searching import Searching
from ..models import MinimalSource
from ..errors import SearchingError
from sentence_transformers.util import cos_sim
from sentence_transformers import SentenceTransformer


class SemanticSearching(Searching):
    def __init__(self) -> None:
        super().__init__("data/cache/semantic_search_cache.json")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.flat_index = self.load_indexing_data()
        self.load_cache()
        self.is_match(set(self.chunks), set(self.flat_index))

    def is_match(self, f_ids: set[int], s_ids: set[int]) -> bool:
        match = super().is_match(f_ids, s_ids)
        if not match:
            raise SearchingError(
                "a mismatch between flat index chunks "
                "and chunks store please run semantic indexing."
            )
        return True

    def load_indexing_data(self) -> dict:
        super().load_indexing_data()
        data = self.load_file("data/processed/flat_index.json")
        return dict(data)

    def search(self, query: str, k: int) -> list[tuple[int, MinimalSource]]:
        question_hash = self.hash_question(query)
        cached_sources = self.get_cached_sources(k, question_hash)
        if cached_sources:
            return cached_sources

        query_embedding = self.embedding_model.encode(query)
        chunks_embedding = list(self.flat_index.values())
        scores = cos_sim(query_embedding, chunks_embedding).tolist()[0]
        formated_scores = [
            (chunk_id, scores[i])
            for i, chunk_id in enumerate(self.flat_index)
        ]
        top_k = sorted(formated_scores, key=lambda x: x[1], reverse=True)[:k]
        keys = ("file_path", "first_character_index", "last_character_index")
        search_results = [(id, MinimalSource(
                file_path=self.chunks[id][keys[0]],
                first_character_index=self.chunks[id][keys[1]],
                last_character_index=self.chunks[id][keys[2]]
            ))
            for id, _ in top_k
        ]
        self.cache[question_hash] = {
            "k": k,
            "sources": {
                chunk_id: obj.model_dump()
                for chunk_id, obj in search_results
            }
        }
        return search_results
