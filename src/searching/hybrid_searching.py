from .semantic_searching import SemanticSearching
from .lexical_searching import LexicalSearching
from .searching import Searching
from ..models import MinimalSource


class HybridSearching(Searching):
    def __init__(self) -> None:
        self.lexical_searching = LexicalSearching()
        self.semantic_searching = SemanticSearching()

    def rank_results(
            self, results: list[tuple[int, MinimalSource]]
                    ) -> dict[int, tuple[int, MinimalSource]]:
        ranked_results = {}
        for rank, (chunk_id, obj) in enumerate(results, 1):
            ranked_results[chunk_id] = (rank, obj)
        return ranked_results

    def search(self, question: str, k: int) -> list[tuple[int, MinimalSource]]:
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
