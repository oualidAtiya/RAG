from pathlib import Path
from .chunking import Chunking
from .indexing import Indexing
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
    chunks = Chunking(paths, 200).get_chunks()
    indexer = Indexing(chunks)
    print(time() - start)
    output = open("output.json", mode='w')
    json.dump(sorted(indexer.terms_idf.items(), key=lambda k: k[1]), output, indent=2)

if __name__ == '__main__':
    main()
