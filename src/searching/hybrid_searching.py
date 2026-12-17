"""Hybrid search combining lexical and semantic retrieval.

This module provides a searcher that runs both a lexical search and a
semantic search for the same query, then merges their ranked results into a
single ranking using reciprocal rank fusion.
"""

from .semantic_searching import SemanticSearching
from .lexical_searching import LexicalSearching
from .searching import Searching
from ..models import MinimalSource


class HybridSearching(Searching):
    """Searcher that fuses lexical and semantic search results.

    Each underlying searcher produces its own ranking of chunks. The two
    rankings are combined by reciprocal rank fusion, so a chunk ranked well
    by either method (or both) appears near the top of the final results.

    Attributes:
        lexical_searching: The lexical searcher used for term-based
            retrieval.
        semantic_searching: The semantic searcher used for embedding-based
            retrieval.
    """

    def __init__(self) -> None:
        """Initialize the hybrid searcher with its two underlying searchers."""
        self.lexical_searching = LexicalSearching()
        self.semantic_searching = SemanticSearching()

    def rank_results(
            self, results: list[tuple[int, MinimalSource]]
                    ) -> dict[int, tuple[int, MinimalSource]]:
        """Attach a rank to each result and index the results by chunk.

        Assigns ranks starting at 1 following the order of the given
        results, so the first result gets rank 1.

        Args:
            results: A list of tuples, each holding a chunk identifier and
                its source object, ordered from most to least relevant.

        Returns:
            A dictionary mapping each chunk identifier to a tuple of its
            rank and its source object.
        """
        ranked_results = {}
        for rank, (chunk_id, obj) in enumerate(results, 1):
            ranked_results[chunk_id] = (rank, obj)
        return ranked_results

    def search(self, question: str, k: int) -> list[tuple[int, MinimalSource]]:
        """Retrieve the top-k chunks by fusing lexical and semantic rankings.

        Runs both searches for the question and ranks each set of results.
        Every chunk found by at least one search receives a score equal to
        the sum, over the rankings that contain it, of 1 / (rank + 60).
        The chunks are then sorted by score from highest to lowest and the
        top k are kept.

        Args:
            question: The query text to search for.
            k: The number of results to request from each search and the
                maximum number of results to return.

        Returns:
            A list of at most k tuples, each holding a chunk identifier and
            its source object, ordered from highest to lowest fused score.
        """
        keyword_ranking = self.rank_results(
            self.lexical_searching.search(question, k)
        )
        semantic_ranking = self.rank_results(
            self.semantic_searching.search(question, k)
        )
        rankings = (keyword_ranking, semantic_ranking)
        chunks_ids = set(
            chunk_id for rank in rankings
            for chunk_id in rank.keys()
        )
        final_score = []
        for chunk_id in chunks_ids:
            score = 0.0
            for i in range(len(rankings)):
                if chunk_id not in rankings[i]:
                    continue
                rank, obj = rankings[i][chunk_id]
                score += 1 / (rank + 60)
            final_score.append((score, obj, chunk_id))
        top_k = [
            (chunk_id, obj) for _, obj, chunk_id
            in sorted(final_score, key=lambda x: x[0], reverse=True)[:k]
        ]
        return top_k
