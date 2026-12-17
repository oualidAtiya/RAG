"""Lexical indexing of processed chunks for term-based retrieval.

This module provides an indexer that builds and maintains a document
frequency table mapping each term to the chunks containing it, computes
inverse document frequency (IDF) scores from that table, and saves the
results to disk. It builds on the base indexing class so the index can be
updated incrementally as chunks are added or removed.
"""

import json
from tqdm import tqdm
from pathlib import Path
from math import log
from .indexing import Indexing


class LexicalIndexing(Indexing):
    """Indexer that builds a term-to-chunks index for lexical search.

    Loads any previously saved lexical index so that only new chunks need
    to be processed, and can remove entries for chunks that no longer exist.
    It also computes IDF scores for every indexed term.

    Attributes:
        indexing_data: The previously saved index data, with "df" and
            "chunks" entries (both empty if nothing was saved before).
        idfs: A dictionary mapping each term to its IDF score.
        df: A dictionary mapping each term to the list of chunk
            identifiers that contain it.
        prev_chunks: A dictionary mapping each previously indexed chunk
            identifier to the terms it contained.
    """

    def __init__(self) -> None:
        """Initialize the indexer and load any previously saved index."""
        super().__init__()
        self.indexing_data = self.load_data()
        self.idfs: dict[str, float] = {}
        self.df: dict[str, list[int]] = self.indexing_data['df']
        self.prev_chunks = self.indexing_data['chunks']

    def load_data(self) -> dict:
        """Load the previously saved lexical index from disk.

        Reads data/processed/lexical_indexing.json if it exists and
        extracts its document frequency table and its record of indexed
        chunks.

        Returns:
            A dictionary with two keys: "df", the term-to-chunk-identifiers
            table, and "chunks", the chunk-to-terms record. Both are empty
            dictionaries if the file does not exist.
        """
        path = Path("data/processed/lexical_indexing.json")
        data: dict = {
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
        """Remove entries of deleted chunks from the document frequency table.

        Finds the chunks that were previously indexed but are no longer
        present, removes their identifiers from the lists of every term they
        contained, and drops any term left with no chunks. The table is
        modified in place.

        Returns:
            None.
        """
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
        """Add newly appeared chunks to the document frequency table.

        Finds the chunks not present in the previous index and, for each
        one, registers its identifier under every distinct term it
        contains. Progress is displayed with a progress bar.

        Returns:
            None.
        """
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
        """Save the lexical index to disk.

        Creates the data/processed/ directory if needed and writes
        lexical_indexing.json containing the document frequency table, the
        IDF scores, and a record mapping each chunk identifier to its list
        of terms. Then calls the base implementation to report completion.

        Returns:
            None.
        """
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
        """Compute the IDF score of every indexed term.

        For each term, uses the number of chunks containing it and the
        total number of chunks to compute a smoothed inverse document
        frequency, and stores the result in the idfs dictionary.

        Returns:
            None.
        """
        for term, chunks in self.df.items():
            df = len(chunks)
            n = len(self.chunks)
            self.idfs.update({
                term: log(1 + (n - df + 0.5) / (df + 0.5))
            })
