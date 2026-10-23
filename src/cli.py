from .searching import Searching
from .indexing import Indexing

class Cli:
    @staticmethod
    def search(question: str, k: int) -> None:
        searcher = Searching()
        searcher.search(question, k)

    @staticmethod
    def index(  max_chunk_size: int) -> None:
        indexer = Indexing(max_chunk_size)
        indexer.index()
        indexer.set_idfs()
        indexer.save()
