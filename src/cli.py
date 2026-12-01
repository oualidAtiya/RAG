from .searching.lexical_searching import LexicalSearching
from .searching.semantic_searching import SemanticSearching
from .searching.hybrid_searching import HybridSearching

from .indexing.lexical_indexing import LexicalIndexing
from .indexing.semantic_indexing import SemanticIndexing

from .chunking import Chunking
from .generation import Generation
from .recall import Recall


class Cli:
    @staticmethod
    def index(max_chunk_size: int = 2000) -> None:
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
        chunking = Chunking(max_chunk_size)
        chunking.save_chunks()
        indexer = SemanticIndexing()
        indexer.clean_flat_index()
        indexer.index()
        chunking.save_hashes()
        indexer.save_indexing()

    @staticmethod
    def search(question: str, k: int) -> None:
        searcher = LexicalSearching()
        results = [obj for _, obj in searcher.search(question, k)]
        searcher.save_cache(k)
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]\033[0m")

    @staticmethod
    def semantic_searching(question: str, k: int = 5) -> None:
        searcher = SemanticSearching()
        results = [obj for _, obj in searcher.search(question, k)]
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]\033[0m")
        searcher.save_cache(k)

    @staticmethod
    def hybrid_searching(question: str, k: int = 5) -> None:
        searcher = HybridSearching()
        results = searcher.search(question, k)
        results = [obj for _, obj in searcher.search(question, k)]
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m "
                  f"[{chunk.first_character_index}:"
                  f"{chunk.last_character_index}]\033[0m")
        searcher.lexical_searching.save_cache(k)
        searcher.semantic_searching.save_cache(k)

    @staticmethod
    def search_dataset(dataset_path: str, k: int, save_directory: int) -> None:
        searcher = LexicalSearching()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save_searching_results(results, save_directory)
        searcher.save_cache(k)

    @staticmethod
    def search_semantic_dataset(
        dataset_path: str, k: int, save_directory: int
                               ) -> None:
        searcher = SemanticSearching()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save_searching_results(results, save_directory)
        searcher.save_cache(k)

    @staticmethod
    def search_hybrid_dataset(
        dataset_path: str, k: int,
        save_directory: int
                             ) -> None:
        searcher = HybridSearching()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save_searching_results(results, save_directory)
        searcher.lexical_searching.save_cache(k)
        searcher.semantic_searching.save_cache(k)

    @staticmethod
    def evaluate(student_search_results_path: str, dataset_path: str) -> None:
        recall = Recall(student_search_results_path, dataset_path)
        recall.load_data()
        recall.evaluate_all()

    @staticmethod
    def answer(query: str, k: int) -> None:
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
        generation = Generation()
        results = generation.answer_datasets(student_search_results_path)
        generation.save(results, save_directory)
