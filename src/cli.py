from .searching import Searching, SearchMode
from .generation import Generation
from .indexing import Indexing
from .recall import Recall

class Cli:
    @staticmethod
    def index(max_chunk_size: int = 2000) -> None:
        indexer = Indexing(max_chunk_size)
        indexer.lexical_indexing()
        indexer.set_idfs()
        indexer.save()

    @staticmethod
    def semantic_indexing(max_chunk_size: int = 2000) -> None:
        indexer = Indexing(max_chunk_size)
        indexer.semantic_indexing()
        indexer.save()

    @staticmethod
    def search(question: str, k: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.KEYWORD)
        results = [obj for _, obj in searcher.search(question, k)]
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m [{chunk.first_character_index}:{chunk.last_character_index}]\033[0m")

    @staticmethod
    def semantic_searching(question: str, k: int = 5) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.SEMANTIC)
        results = [obj for _, obj in searcher.semantic_searching(question, k)]
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m [{chunk.first_character_index}:{chunk.last_character_index}]\033[0m")

    @staticmethod
    def hybrid_searching(question: str, k: int = 5) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.HYBRID)
        results = searcher.hybrid_searching(question, k)
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m [{chunk.first_character_index}:{chunk.last_character_index}]\033[0m")

    @staticmethod
    def search_dataset(dataset_path: str, k: int, save_directory: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.KEYWORD)
        results = searcher.search_dataset(dataset_path, SearchMode.KEYWORD, k)
        searcher.save(results, save_directory)

    @staticmethod
    def search_semantic_dataset(dataset_path: str, k: int, save_directory: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.SEMANTIC)
        results = searcher.search_dataset(dataset_path, SearchMode.SEMANTIC, k)
        searcher.save(results, save_directory)

    @staticmethod
    def search_hybrid_dataset(dataset_path: str, k: int, save_directory: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.HYBRID)
        results = searcher.search_dataset(dataset_path, SearchMode.HYBRID, k)
        searcher.save(results, save_directory)

    @staticmethod
    def evaluate(student_search_results_path: str, dataset_path: str) -> None:
        recall = Recall(student_search_results_path, dataset_path)
        recall.load_data()
        recall.evaluate_all()

    @staticmethod
    def answer(query: str, k: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data(SearchMode.KEYWORD)
        sources = searcher.search(query, k)
        generation = Generation()
        answer = generation.answer(query, sources)
        print(f"\033[1;35mQuestion: {query.capitalize()}\n\033[1;36mAnswer: {answer}\033[0m")

    @staticmethod
    def answer_dataset(student_search_results_path: str, save_directory: str) -> None:
        generation = Generation()
        results = generation.answer_datasets(student_search_results_path)
        generation.save(results, save_directory)
