"""Semantic search over processed chunks using sentence embeddings.

This module provides a searcher that ranks chunks against a query by
comparing the query's embedding with the stored chunk embeddings using
cosine similarity. Results are cached by query so that repeated searches
can be answered without recomputing similarities.
"""

from .searching import Searching
from ..models import MinimalSource
from ..errors import SearchingError
from sentence_transformers.util import cos_sim
from sentence_transformers import SentenceTransformer


class SemanticSearching(Searching):
    """Searcher that ranks chunks by embedding similarity.

    Loads the sentence-transformer model and the flat index of chunk
    embeddings produced by semantic indexing, and verifies that the index
    matches the processed chunks. Search results are cached in a JSON file.

    Attributes:
        embedding_model: The sentence-transformer model used to embed
            queries.
        flat_index: A dictionary mapping each chunk identifier to its
            embedding vector.
    """

    def __init__(self) -> None:
        """Initialize the searcher, load its model and data, and check them.

        Sets up the cache file location, loads the all-MiniLM-L6-v2 model,
        the flat index and any saved cache, and verifies that the chunks in
        the flat index match the processed chunks.
        """
        super().__init__("data/cache/semantic_search_cache.json")
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.flat_index = self.load_indexing_data()
        self.load_cache()
        self.is_match(set(self.chunks), set(self.flat_index))

    def is_match(self, f_ids: set[int], s_ids: set[int]) -> bool:
        """Check that two sets of chunk identifiers match.

        Delegates the comparison to the base implementation and raises an
        error when the sets do not match.

        Args:
            f_ids: The first set of chunk identifiers.
            s_ids: The second set of chunk identifiers.

        Returns:
            True if the two sets match.

        Raises:
            SearchingError: If the flat index and the chunks do not match,
                meaning semantic indexing must be run again.
        """
        match = super().is_match(f_ids, s_ids)
        if not match:
            raise SearchingError(
                "a mismatch between flat index chunks "
                "and chunks store please run semantic indexing."
            )
        return True

    def load_indexing_data(self) -> dict:
        """Load the flat index of chunk embeddings needed for searching.

        Calls the base implementation to load the processed chunks, then
        reads data/processed/flat_index.json.

        Returns:
            A dictionary mapping each chunk identifier to its embedding
            vector.
        """
        super().load_indexing_data()
        data = self.load_file("data/processed/flat_index.json")
        return dict(data)

    def search(self, query: str, k: int) -> list[tuple[int, MinimalSource]]:
        """Retrieve the top-k chunks for a query using cosine similarity.

        First checks the cache for a stored result for the same query and
        returns it if found. Otherwise, embeds the query, computes its
        cosine similarity with every chunk embedding, and keeps the k most
        similar chunks. The result is stored in the cache before being
        returned.

        Args:
            query: The query text to search for.
            k: The maximum number of results to return.

        Returns:
            A list of at most k tuples, each holding a chunk identifier and
            a MinimalSource describing the chunk's file path and character
            range, ordered from highest to lowest similarity.
        """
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
