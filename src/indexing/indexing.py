"""Base indexing abstractions for the retrieval pipeline.

This module defines an abstract base class that loads the processed text
chunks from disk and provides helpers for comparing chunk sets, so concrete
indexers can build and save their own indices on top of it.
"""

from pathlib import Path
import json
from abc import ABC, abstractmethod


class Indexing(ABC):
    """Abstract base class for indexers built over processed chunks.

    On construction, the class loads the processed chunks from disk and
    stores them on the instance. Subclasses must implement the indexing and
    saving behavior.

    Attributes:
        chunks: A dictionary of the loaded chunks, or an empty dictionary if
            no processed chunks file exists.
    """

    def __init__(self) -> None:
        """Initialize the indexer and load the processed chunks from disk."""
        self.chunks = self.load_chunks()

    def load_chunks(self) -> dict:
        """Load the processed chunks from the chunks JSON file.

        Reads the file at data/processed/chunks.json and extracts the
        content stored under its "chunks" key. If the file does not exist,
        no chunks are loaded.

        Returns:
            A dictionary built from the "chunks" entry of the JSON file, or
            an empty dictionary if the file does not exist.
        """
        top = Path("data/processed/chunks.json")
        if not top.exists():
            return {}
        with open(top, mode='r') as fb:
            data = json.load(fb)
            return dict(data['chunks'])

    def get_new_chunks(
            self, prev_chunks: set[int],
            current_chunks: set[int]
                      ) -> set[int]:
        """Find the chunks that were added since the previous indexing.

        Args:
            prev_chunks: The set of chunk identifiers from the previous
                indexing run.
            current_chunks: The set of chunk identifiers currently present.

        Returns:
            A set of chunk identifiers present in the current set but not
            in the previous set.
        """
        return current_chunks.difference(prev_chunks)

    def get_removed_chunks(
            self, prev_chunks: set[int],
            current_chunks: set[int]
                          ) -> set[int]:
        """Find the chunks that were removed since the previous indexing.

        Args:
            prev_chunks: The set of chunk identifiers from the previous
                indexing run.
            current_chunks: The set of chunk identifiers currently present.

        Returns:
            A set of chunk identifiers present in the previous set but no
            longer in the current set.
        """
        return prev_chunks.difference(current_chunks)

    @abstractmethod
    def index(self) -> None:
        """Build the index from the loaded chunks.

        Subclasses must implement this method to define how the chunks are
        indexed.

        Returns:
            None.
        """
        pass

    @abstractmethod
    def save_indexing(self) -> None:
        """Persist the built index and report completion.

        Subclasses are expected to implement the saving of their indices
        under data/processed/. The base implementation prints a colored
        message to the console confirming that ingestion is complete.

        Returns:
            None.
        """
        print("\033[1;35mIngestion complete! "
              "Indices saved under data/processed/\033[0m")
