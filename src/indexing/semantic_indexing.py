"""Semantic indexing of processed chunks using sentence embeddings.

This module provides an indexer that converts each processed chunk into an
embedding vector with a sentence-transformer model and stores the vectors in
a flat index. It builds on the base indexing class so the index can be
updated incrementally as chunks are added or removed.
"""

import json
from pathlib import Path
from .indexing import Indexing
from sentence_transformers import SentenceTransformer


class SemanticIndexing(Indexing):
    """Indexer that builds a flat embedding index for semantic search.

    Loads any previously saved embeddings so that only new chunks need to be
    embedded, and can remove embeddings of chunks that no longer exist.

    Attributes:
        flat_index: A dictionary mapping each chunk identifier to its
            embedding vector, stored as a list of floats. It is empty if
            nothing was saved before.
    """

    def __init__(self) -> None:
        """Initialize the indexer and load any previously saved embeddings."""
        super().__init__()
        self.flat_index: dict[int, list[float]] = self.load_flat_index()

    def load_flat_index(self) -> dict[int, list[float]]:
        """Load the previously saved flat index from disk.

        Reads data/processed/flat_index.json if it exists and converts its
        content into a dictionary.

        Returns:
            A dictionary mapping chunk identifiers to their embedding
            vectors, or an empty dictionary if the file does not exist.
        """
        path = Path("data/processed/flat_index.json")
        if path.exists():
            with open(path, mode='r') as fb:
                data = json.load(fb)
                return dict(data)
        return {}

    def clean_flat_index(self) -> None:
        """Remove embeddings of deleted chunks from the flat index.

        Finds the chunk identifiers that are in the flat index but are no
        longer present among the loaded chunks, and removes their entries.
        The index is modified in place.

        Returns:
            None.
        """
        removed_chunks = self.get_removed_chunks(
            set(self.flat_index), set(self.chunks)
        )
        for id in removed_chunks:
            self.flat_index.pop(id)

    def index(self) -> None:
        """Embed newly appeared chunks and add them to the flat index.

        Finds the chunks that do not yet have an embedding. If there are
        none, returns immediately. Otherwise, loads the all-MiniLM-L6-v2
        sentence-transformer model, encodes the stripped content of each new
        chunk in batches while showing a progress bar, and stores each
        resulting vector in the flat index under its chunk identifier.

        Returns:
            None.
        """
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
        """Save the flat index to disk.

        Creates the data/processed/ directory if needed and writes the flat
        index to flat_index.json. Then calls the base implementation to
        report completion.

        Returns:
            None.
        """
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "flat_index.json", mode="w") as fb:
            json.dump(self.flat_index, fb, indent=4)
        super().save_indexing()
