"""Base searching abstractions for the retrieval pipeline.

This module defines an abstract base class that handles the work shared by
all searchers: loading the processed chunks, caching results by query,
reading JSON files with clear errors, running a search over a whole dataset
of questions, and saving the search results and the cache to disk.
"""

from ..errors import SearchingError
from ..models import (
    MinimalSource, StudentSearchResults,
    RagDataset, MinimalSearchResults
)
import json
from pathlib import Path
from abc import ABC, abstractmethod
from tqdm import tqdm
import hashlib
from typing import Any


class Searching(ABC):
    """Abstract base class for searchers over the processed chunks.

    Provides caching, file loading, dataset searching and result saving.
    Subclasses must implement the search method.

    Attributes:
        cache_path: The path of the JSON file used to store the cache.
        chunks: A dictionary of the processed chunks, filled when the
            indexing data is loaded. It is empty until then.
        cache: A dictionary mapping a hashed question to its cached
            results, including the k value used for that search.
    """

    def __init__(self, cache_path: str) -> None:
        """Initialize the searcher with an empty state and a cache path.

        Args:
            cache_path: The path of the JSON file used to load and save
                the search cache.
        """
        self.cache_path = cache_path
        self.chunks: dict = {}
        self.cache: dict[str, dict] = {}

    def is_match(self, f_ids: set[int], s_ids: set[int]) -> bool:
        """Check whether two sets of chunk identifiers are identical.

        Args:
            f_ids: The first set of chunk identifiers.
            s_ids: The second set of chunk identifiers.

        Returns:
            True if both sets contain exactly the same identifiers,
            False otherwise.
        """
        return f_ids == s_ids

    def load_cache(self) -> None:
        """Load the saved search cache from disk if it exists.

        Reads the JSON file at the cache path and stores its content in
        the cache attribute. If the file does not exist, the cache is left
        unchanged.

        Returns:
            None.
        """
        path = Path(self.cache_path)
        if path.exists():
            self.cache = self.load_file(str(path))

    def get_cached_sources(
            self, k: int, question_hash: str
                          ) -> None | list[tuple[int, MinimalSource]]:
        """Look up cached results for a question.

        Returns cached results only when the question is in the cache and
        the cached search requested at least k results. In that case, the
        first k cached results are returned.

        Args:
            k: The number of results needed.
            question_hash: The hash of the question, as produced by
                hash_question.

        Returns:
            A list of tuples, each holding a chunk identifier and its
            MinimalSource, or None if there is no usable cached result.
        """
        if self.cache and question_hash in self.cache:
            question = self.cache[question_hash]
            sources = question["sources"]
            old_k = question["k"]
            if k <= old_k:
                sources = dict(list(sources.items())[:k])
                return self.wrap_sources(sources)
        return None

    def hash_question(self, question: str) -> str:
        """Compute a SHA-256 hash of a question.

        Args:
            question: The question text to hash.

        Returns:
            The hexadecimal SHA-256 digest of the question, used as its
            cache key.
        """
        hsh = hashlib.sha256(question.encode("utf-8")).hexdigest()
        return hsh

    def wrap_sources(
            self,
            sources: dict[int, dict]
                    ) -> list[tuple[int, MinimalSource]]:
        """Convert cached source dictionaries into MinimalSource objects.

        Args:
            sources: A dictionary mapping each chunk identifier to a
                dictionary with the keys "file_path",
                "first_character_index" and "last_character_index".

        Returns:
            A list of tuples, each holding a chunk identifier and the
            corresponding MinimalSource, in the same order as the input.
        """
        results = []
        for chunk_id, chunk in sources.items():
            minimal = (chunk_id, MinimalSource(
                file_path=chunk["file_path"],
                first_character_index=chunk["first_character_index"],
                last_character_index=chunk["last_character_index"]
            ))
            results.append(minimal)
        return results

    def load_file(self, path: str) -> Any:
        """Read and parse a JSON file with clear error messages.

        Args:
            path: The path of the JSON file to read.

        Returns:
            The parsed content of the JSON file.

        Raises:
            SearchingError: If the path is a directory, the file cannot be
                read because of permissions, the file does not exist, or
                the content is not valid JSON.
        """
        try:
            with open(path, encoding="utf-8") as file:
                return json.load(file)
        except IsADirectoryError:
            raise SearchingError(f"{path} is a directory.")
        except PermissionError:
            raise SearchingError(f"{path} Don't have read permission.")
        except FileNotFoundError:
            raise SearchingError(f"{path} file not found please "
                                 "make sure it's exists.")
        except json.JSONDecodeError:
            raise SearchingError(f"{path} not a valid json")

    def load_indexing_data(self) -> dict:
        """Load the processed chunks needed for searching.

        Checks that the data/processed/ directory exists, then reads
        data/processed/chunks.json and stores its "chunks" content in the
        chunks attribute. Subclasses extend this method to load their own
        index data.

        Returns:
            An empty dictionary. Subclasses return their own index data.

        Raises:
            SearchingError: If the data/processed/ directory does not
                exist, meaning indexing must be run first.
        """
        data_path = Path("data/processed/")
        if not data_path.is_dir():
            raise SearchingError(f"{data_path} Don't Exist Please "
                                 "Run indexing First")
        self.chunks = self.load_file("data/processed/chunks.json")['chunks']
        return {}

    @abstractmethod
    def search(self, query: str, k: int) -> list[tuple[int, MinimalSource]]:
        """Retrieve the top-k chunks for a query.

        Subclasses must implement this method to define how chunks are
        found and ranked.

        Args:
            query: The query text to search for.
            k: The maximum number of results to return.

        Returns:
            A list of at most k tuples, each holding a chunk identifier and
            a MinimalSource, ordered from most to least relevant.
        """
        pass

    def search_dataset(
            self,
            dataset_path: str, k: int
                      ) -> StudentSearchResults:
        """Run a search for every question in a dataset file.

        Loads the dataset from a JSON file, validates it as a RagDataset,
        and searches for each question, keeping only the retrieved
        sources. Progress is displayed with a progress bar.

        Args:
            dataset_path: The path of the JSON file containing the
                dataset of questions.
            k: The number of sources to retrieve for each question.

        Returns:
            A StudentSearchResults object holding the retrieved sources
            for every question, together with the value of k.

        Raises:
            SearchingError: If the dataset file cannot be loaded or its
                content is not a dictionary.
        """
        data_set = self.load_file(dataset_path)
        results: list[MinimalSearchResults] = []

        if not isinstance(data_set, dict):
            raise SearchingError(f"'{dataset_path}' should be a dict")
        questions = RagDataset(**data_set)

        iterable = tqdm(
            questions.rag_questions,
            desc="Searching", colour="green", unit=" Question"
        )
        for question in iterable:
            sources = [obj for _, obj in self.search(question.question, k)]
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            ))
        return StudentSearchResults(search_results=results, k=k)

    def save_searching_results(
            self, results: StudentSearchResults,
            save_directory: str
                              ) -> None:
        """Save the search results to a JSON file.

        Creates the target directory if needed, writes the results to
        search_results.json inside it, and prints a colored confirmation
        message to the console.

        Args:
            results: The search results to save.
            save_directory: The directory in which to write
                search_results.json.

        Returns:
            None.
        """
        output = Path(save_directory)
        output.mkdir(exist_ok=True, parents=True)
        with open(output / "search_results.json", mode='w') as fb:
            json.dump(results.model_dump(), fb, indent=4)
        print("\033[1;32mSaved student_search_results "
              f"to {save_directory}\033[0m")

    def save_cache(self) -> None:
        """Save the search cache to disk.

        Creates the data/cache directory if needed and writes the cache
        to the file at the cache path.

        Returns:
            None.
        """
        path = Path("data/cache")
        path.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, mode='w') as fb:
            json.dump(self.cache, fb, indent=4)
