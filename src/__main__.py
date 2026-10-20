from pathlib import Path
from .chunking import Chunking


def get_paths() -> tuple[list[Path]]:
    data = Path("vllm-0.10.1") # handel case when it's not exist
    py_paths = data.rglob("*.py")
    md_paths = data.rglob("*.md")
    txt_paths = data.rglob("*.txt")
    return list(py_paths), list(md_paths), list(txt_paths)



def main() -> None:
    paths = get_paths()
    chunker = Chunking(paths)
    py, md, txt = chunker.get_chunks()
    print(*py, sep="\n===============================================================================================\n")
if __name__ == '__main__':
    main()
