from pathlib import Path
from .chunking import Chunking
from .indexing import Indexing
from .searching import Searching
from time import time
import json

def get_paths() -> tuple[list[Path]]:
    data = Path("vllm-0.10.1") # handel case when it's not exist
    py_paths = data.rglob("*.py")
    md_paths = data.rglob("*.md")
    txt_paths = data.rglob("*.txt")
    return list(py_paths), list(md_paths), list(txt_paths)

def main() -> None:
    paths = get_paths()
    start = time()
    chunks = Chunking(paths, 2000).get_chunks()
    indexer = Indexing(chunks)
    searcher = Searching(indexer.idfs, chunks, indexer.inverted_index)
    result = searcher.search("what's an llm", 5)
    print(*result, sep="\n")
    print(time() - start)
    indexer.save()

if __name__ == '__main__':
    main()
