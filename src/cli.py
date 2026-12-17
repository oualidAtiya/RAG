"""Command-line interface commands for the retrieval pipeline.

This module defines the Cli class, whose static methods are the commands
exposed on the command line: indexing (lexical and semantic), searching
(lexical, semantic and hybrid), searching over a dataset of questions,
evaluating search results, and generating answers. It also provides small
helpers that validate the types of the arguments received.
"""

from .searching.lexical_searching import LexicalSearching
from .searching.semantic_searching import SemanticSearching
from .searching.hybrid_searching import HybridSearching

from .indexing.lexical_indexing import LexicalIndexing
from .indexing.semantic_indexing import SemanticIndexing

from .chunking import Chunking
from .generation import Generation
from .recall import Recall
from typing import Any


def is_valid_int(n: Any) -> None:
    """Check that a value is a real integer and not a boolean.

    Args:
        n: The value to validate.

    Returns:
        None.

    Raises:
        ValueError: If the value is a boolean or is not an integer.
    """
    is_bool = isinstance(n, bool)
    is_int = isinstance(n, int)
    if is_bool or not is_int or n < 0:
        raise ValueError(f"'{n}' should be valid no negative integer")


def is_valid_str(s: Any) -> None:
    """Check that a value is a string.

    Args:
        s: The value to validate.

    Returns:
        None.

    Raises:
        ValueError: If the value is not a string.
    """
    is_str = isinstance(s, str)
    if not is_str:
        raise ValueError(f"'{s}' should be valid string")


class Cli:
    """Collection of the commands available from the command line.

    Every command is a static method, so the class is used only as a
    namespace that the command-line library exposes. Each command
    validates its arguments before doing any work.
    """

    @staticmethod
    def index(max_chunk_size: int = 2000) -> None:
        """Chunk the raw files and build the lexical index.

        Chunks the files in data/raw/ and saves the chunks, updates the
        lexical index by removing outdated entries and adding new ones,
        computes the IDF scores, and saves the hashes and the index.

        Args:
            max_chunk_size: The maximum number of characters allowed in a
                chunk. Defaults to 2000.

        Returns:
            None.

        Raises:
            ValueError: If max_chunk_size is not a valid integer.
        """
        is_valid_int(max_chunk_size)

        chunking = Chunking(max_chunk_size)
        chunking.save_chunks()
        indexer = LexicalIndexing()
        indexer.clean_df()
        indexer.index()
        indexer.set_idfs()
        chunking.save_hashes()
        indexer.save_indexing()

    @staticmethod
    def semantic_indexing(max_chunk_size: int = 2000) -> None:
        """Chunk the raw files and build the semantic index.

        Chunks the files in data/raw/ and saves the chunks, updates the
        flat embedding index by removing outdated entries and embedding
        new chunks, and saves the hashes and the index.

        Args:
            max_chunk_size: The maximum number of characters allowed in a
                chunk. Defaults to 2000.

        Returns:
            None.

        Raises:
            ValueError: If max_chunk_size is not a valid integer.
        """
        is_valid_int(max_chunk_size)

        chunking = Chunking(max_chunk_size)
        chunking.save_chunks()
        indexer = SemanticIndexing()
        indexer.clean_flat_index()
        indexer.index()
        chunking.save_hashes()
        indexer.save_indexing()

    @staticmethod
    def search(question: str, k: int) -> None:
        """Search for a question with lexical search and print the sources.

        Retrieves the top-k sources, saves the search cache, and prints
        each source's file path and character range.

        Args:
            question: The query text to search for.
            k: The number of sources to retrieve.

        Returns:
            None.

        Raises:
            ValueError: If question is not a string or k is not a valid
                integer.
        """
        is_valid_str(question)
        is_valid_int(k)

        searcher = LexicalSearching()
        results = [obj for _, obj in searcher.search(question, k)]
        searcher.save_cache()
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]\033[0m")

    @staticmethod
    def semantic_searching(question: str, k: int = 5) -> None:
        """Search for a question with semantic search and print the sources.

        Retrieves the top-k sources, prints each source's file path and
        character range, and then saves the search cache.

        Args:
            question: The query text to search for.
            k: The number of sources to retrieve. Defaults to 5.

        Returns:
            None.

        Raises:
            ValueError: If question is not a string or k is not a valid
                integer.
        """
        is_valid_str(question)
        is_valid_int(k)

        searcher = SemanticSearching()
        results = [obj for _, obj in searcher.search(question, k)]
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]\033[0m")
        searcher.save_cache()

    @staticmethod
    def hybrid_searching(question: str, k: int = 5) -> None:
        """Search for a question with hybrid search and print the sources.

        Retrieves the top-k sources by combining lexical and semantic
        results, prints each source's file path and character range, and
        then saves the caches of both underlying searchers.

        Args:
            question: The query text to search for.
            k: The number of sources to retrieve. Defaults to 5.

        Returns:
            None.

        Raises:
            ValueError: If question is not a string or k is not a valid
                integer.
        """
        is_valid_str(question)
        is_valid_int(k)

        searcher = HybridSearching()
        results = [obj for _, obj in searcher.search(question, k)]
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]\033[0m")
        searcher.lexical_searching.save_cache()
        searcher.semantic_searching.save_cache()

    @staticmethod
    def search_dataset(dataset_path: str, k: int, save_directory: str) -> None:
        """Run lexical search over a dataset of questions and save results.

        Args:
            dataset_path: The path of the JSON file containing the
                questions.
            k: The number of sources to retrieve for each question.
            save_directory: The directory in which to save the search
                results.

        Returns:
            None.

        Raises:
            ValueError: If dataset_path or save_directory is not a string,
                or k is not a valid integer.
        """
        is_valid_str(dataset_path)
        is_valid_int(k)
        is_valid_str(save_directory)

        searcher = LexicalSearching()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save_searching_results(results, save_directory)
        searcher.save_cache()

    @staticmethod
    def search_semantic_dataset(
        dataset_path: str, k: int, save_directory: str
                               ) -> None:
        """Run semantic search over a dataset of questions and save results.

        Args:
            dataset_path: The path of the JSON file containing the
                questions.
            k: The number of sources to retrieve for each question.
            save_directory: The directory in which to save the search
                results.

        Returns:
            None.

        Raises:
            ValueError: If dataset_path or save_directory is not a string,
                or k is not a valid integer.
        """
        is_valid_str(dataset_path)
        is_valid_int(k)
        is_valid_str(save_directory)

        searcher = SemanticSearching()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save_searching_results(results, save_directory)
        searcher.save_cache()

    @staticmethod
    def search_hybrid_dataset(
        dataset_path: str, k: int,
        save_directory: str
                             ) -> None:
        """Run hybrid search over a dataset of questions and save results.

        Saves the search results and then the caches of both the lexical
        and semantic searchers.

        Args:
            dataset_path: The path of the JSON file containing the
                questions.
            k: The number of sources to retrieve for each question.
            save_directory: The directory in which to save the search
                results.

        Returns:
            None.

        Raises:
            ValueError: If dataset_path or save_directory is not a string,
                or k is not a valid integer.
        """
        is_valid_str(dataset_path)
        is_valid_int(k)
        is_valid_str(save_directory)

        searcher = HybridSearching()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save_searching_results(results, save_directory)
        searcher.lexical_searching.save_cache()
        searcher.semantic_searching.save_cache()

    @staticmethod
    def evaluate(student_search_results_path: str, dataset_path: str) -> None:
        """Evaluate saved search results against a dataset.

        Loads the search results and the dataset, then computes the
        evaluation for all questions.

        Args:
            student_search_results_path: The path of the JSON file holding
                the saved search results.
            dataset_path: The path of the JSON file holding the dataset of
                questions to evaluate against.

        Returns:
            None.

        Raises:
            ValueError: If either path is not a string.
        """
        is_valid_str(student_search_results_path)
        is_valid_str(dataset_path)

        recall = Recall(student_search_results_path, dataset_path)
        recall.load_data()
        recall.evaluate_all()

    @staticmethod
    def answer(query: str, k: int) -> None:
        """Answer a question from the top-k lexical search sources.

        Retrieves the top-k sources with lexical search, generates an
        answer from them, and prints the question and the answer in
        colored text.

        Args:
            query: The question to answer.
            k: The number of sources to use as context.

        Returns:
            None.

        Raises:
            ValueError: If query is not a string or k is not a valid
                integer.
        """
        is_valid_str(query)
        is_valid_int(k)

        searcher = LexicalSearching()
        sources = [obj for _, obj in searcher.search(query, k)]
        generation = Generation()
        answer = generation.answer(query, sources)
        print(f"\033[1;35mQuestion: {query.capitalize()}"
              f"\n\033[1;36mAnswer: {answer}\033[0m")

    @staticmethod
    def answer_dataset(
        student_search_results_path: str,
        save_directory: str
                      ) -> None:
        """Generate answers for every question in saved search results.

        Loads the saved search results, generates an answer for each
        question, and saves the answers.

        Args:
            student_search_results_path: The path of the JSON file holding
                the saved search results.
            save_directory: The directory in which to save the generated
                answers.

        Returns:
            None.

        Raises:
            ValueError: If either argument is not a string.
        """
        is_valid_str(student_search_results_path)
        is_valid_str(save_directory)

        generation = Generation()
        results = generation.answer_datasets(student_search_results_path)
        generation.save(results, save_directory)
