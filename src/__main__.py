from pathlib import Path
from .chunking import Chunking
from time import time

def get_paths() -> tuple[list[Path]]:
    data = Path("vllm-0.10.1") # handel case when it's not exist
    py_paths = data.rglob("*.py")
    md_paths = data.rglob("*.md")
    txt_paths = data.rglob("*.txt")
    return list(py_paths), list(md_paths), list(txt_paths)



def main() -> None:
    paths = get_paths()
    start = time()
    chunker = Chunking(paths, 200)
    py, md, txt = chunker.get_chunks()
    print(time() - start)
    print(*txt, sep="\n===============================================================================================\n")
if __name__ == '__main__':
    main()
