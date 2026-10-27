from .searching import Searching
from .indexing import Indexing

class Cli:
    @staticmethod
    def search(question: str, k: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data()
        results = searcher.search(question, k)
        for chunk in results:
            print(f"{chunk.file_path}\033[0;1;33m [{chunk.first_character_index}:{chunk.last_character_index}]\033[0m")

    @staticmethod
    def index(max_chunk_size: int) -> None:
        indexer = Indexing(max_chunk_size)
        indexer.index()
        indexer.set_idfs()
        indexer.save()

    @staticmethod
    def search_dataset(dataset_path: str, k: int, save_directory: int) -> None:
        searcher = Searching()
        searcher.load_indexing_data()
        results = searcher.search_dataset(dataset_path, k)
        searcher.save(results, save_directory)
