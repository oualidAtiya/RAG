"""Lexical search over processed chunks using BM25 scoring.

This module provides a searcher that ranks chunks against a query using the
BM25 algorithm and the lexical index built beforehand. Results are cached by
query so that repeated searches can be answered without recomputing scores.
"""

from .searching import Searching
from ..models import MinimalSource
from ..errors import SearchingError
from ..tokenizer import Tokenizer
import heapq


class LexicalSearching(Searching):
    """Searcher that ranks chunks with BM25 over the lexical index.

    Loads the document frequency table, IDF scores and chunk information
    produced by lexical indexing, and verifies that they match the
    processed chunks. Search results are cached in a JSON file.

    Attributes:
        lexical_indexing: The loaded lexical index data, with the keys
            "df", "idfs", "dl_avg" and "chunks".
        df: A dictionary mapping each term to the chunk identifiers that
            contain it.
        idfs: A dictionary mapping each term to its IDF score.
        dl_avg: The average number of terms per chunk.
        lexical_chunks: The chunk identifiers recorded in the lexical
            index.
    """

    def __init__(self) -> None:
        """Initialize the searcher, load its data and check consistency.

        Sets up the cache file location, loads the lexical index data and
        any saved cache, and verifies that the chunks recorded in the
        lexical index match the processed chunks.
        """
        super().__init__("data/cache/lexical_search_cache.json")
        self.lexical_indexing = self.load_indexing_data()
        self.df = self.lexical_indexing['df']
        self.idfs = self.lexical_indexing['idfs']
        self.dl_avg = self.lexical_indexing['dl_avg']
        self.lexical_chunks = self.lexical_indexing['chunks']
        self.load_cache()
        self.is_match(set(self.chunks), set(self.lexical_chunks))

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
            SearchingError: If the lexical data and the chunks do not
                match, meaning lexical indexing must be run again.
        """
        match = super().is_match(f_ids, s_ids)
        if not match:
            raise SearchingError(
                "a mismatch between lexical data and chunks"
                " please run lexical indexing."
            )
        return True

    def load_indexing_data(self) -> dict:
        """Load the lexical index data needed for searching.

        Calls the base implementation, then reads
        data/processed/lexical_indexing.json for the document frequency
        table, the IDF scores and the chunk identifiers, and reads the
        average chunk length from data/processed/chunks.json.

        Returns:
            A dictionary with four keys: "df", the term-to-chunk-identifiers
            table; "idfs", the term IDF scores; "chunks", the chunk
            identifiers recorded in the lexical index; and "dl_avg", the
            average number of terms per chunk.
        """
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
        """Compute the BM25 score of a chunk for a list of query terms.

        Uses the term frequency of each query term in the chunk, the
        term's IDF score, and the chunk length relative to the average
        chunk length. The parameters are fixed at k = 1.5 and b = 0.75.
        Terms with no IDF score or that do not appear in the chunk add
        nothing to the score.

        Args:
            id: The identifier of the chunk to score.
            terms: The query terms to score the chunk against.

        Returns:
            The BM25 score of the chunk. A higher score means a better
            match.
        """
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
        """Retrieve the top-k chunks for a question using BM25.

        First checks the cache for a stored result for the same question
        and returns it if found. Otherwise, tokenizes the question, gathers
        every chunk that contains at least one of its terms, scores each
        with BM25, and keeps the k highest-scoring chunks. The result is
        stored in the cache before being returned.

        Args:
            question: The query text to search for.
            k: The maximum number of results to return.

        Returns:
            A list of at most k tuples, each holding a chunk identifier and
            a MinimalSource describing the chunk's file path and character
            range, ordered from highest to lowest score.
        """
        question_hash = self.hash_question(
            "".join(Tokenizer.tokenize(question))
        )
        cached_sources = self.get_cached_sources(k, question_hash)
        if cached_sources:
            return cached_sources

        heap_chunks: list[tuple[float, int]] = []
        chunks_ids: list[int] = []

        question_terms = Tokenizer.tokenize(question)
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
            "k": k,
            "sources": {
                chunk_id: obj.model_dump()
                for chunk_id, obj in search_results
            }
        }
        return search_results
