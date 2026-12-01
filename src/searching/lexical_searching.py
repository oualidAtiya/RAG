from .searching import Searching
from ..models import MinimalSource
from ..errors import SearchingError
from ..stop_words import STOP_WORDS
import re
import heapq


class LexicalSearching(Searching):
    def __init__(self) -> None:
        super().__init__("data/processed/lexical_search_cache.json")
        self.lexical_indexing = self.load_indexing_data()
        self.df = self.lexical_indexing['df']
        self.idfs = self.lexical_indexing['idfs']
        self.dl_avg = self.lexical_indexing['dl_avg']
        self.lexical_chunks = self.lexical_indexing['chunks']
        self.load_cache()
        self.is_match(set(self.chunks), set(self.lexical_chunks))

    def is_match(self, f_ids: set[int], s_ids: set[int]) -> bool:
        match = super().is_match(f_ids, s_ids)
        if not match:
            raise SearchingError(
                "a mismatch between lexical data and chunks"
                " please run lexical indexing."
            )
        return True

    def load_indexing_data(self) -> dict:
        super().load_indexing_data()
        loaded_data = self.load_file("data/processed/lexical_indexing.json")
        data = {
            "df": loaded_data['df'],
            "idfs": loaded_data['idfs'],
            "chunks": loaded_data['chunks'].keys(),
            "dl_avg": self.load_file("data/processed/chunks.json")["dl_avg"]
        }
        return data

    def bm25(self, id: int, terms: list[str]) -> float:
        score = 0
        k = 1.5
        b = 0.75
        for term in terms:
            idf = self.idfs.get(term, 0)
            tf = self.chunks[id]['terms'].get(term, 0)
            if not idf or not tf:
                continue
            dl = self.chunks[id]['dl']
            norm = ((1-b) + b * (dl / self.dl_avg))
            score += idf * (tf * (k+1) / (k * norm + tf))
        return score

    def search(self, question: str, k: int) -> list[tuple[int, MinimalSource]]:
        question_hash = self.hash_question(question)
        cached_sources = self.get_cached_sources(k, question_hash)
        if cached_sources:
            return cached_sources

        heap_chunks: list[tuple[float, int]] = []
        chunks_ids: list[int] = []
        pattern = re.compile("[a-z0-9]+")

        question_terms = re.findall(pattern, question.lower())
        question_terms = [
            term for term in question_terms
            if term not in STOP_WORDS
        ]
        for term in question_terms:
            chunks_ids.extend(self.df.get(term, []))

        s_chunks_ids = set(chunks_ids)
        for id in s_chunks_ids:
            score = self.bm25(id, question_terms)
            heapq.heappush(heap_chunks, (-score, id))

        top_k = []
        if heap_chunks:
            top_k = [
                heapq.heappop(heap_chunks)
                for _ in range(min(k, len(heap_chunks)))
            ]
        keys = ("file_path", "first_character_index", "last_character_index")
        search_results = [(id, MinimalSource(
                file_path=self.chunks[id][keys[0]],
                first_character_index=self.chunks[id][keys[1]],
                last_character_index=self.chunks[id][keys[2]]
            ))
            for _, id in top_k
        ]
        self.cache[question_hash] = {
            chunk_id: obj.model_dump()
            for chunk_id, obj in search_results
        }
        return search_results
