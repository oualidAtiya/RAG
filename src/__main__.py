from pathlib import Path
from .chunking import Chunking


def get_paths() -> tuple[list[Path]]:
    data = Path("vllm-0.10.1") # handel case when it's not exist
    py_paths = data.rglob("*.py")
    md_paths = data.rglob("*.md")
    txt_paths = data.rglob("*.txt")
    return list(py_paths), list(md_paths), list(txt_paths)



def main() -> None:
    # paths = get_paths()
    # chunker = Chunking(paths)
    # py, md, txt = chunker.get_chunks()
    # print(py)
    # text = """
    # class Main:
    #     def main(args):
    #         rows = []
    #         for max_ngram in args.max_ngram:
    #             collector = TimeCollector(TimeCollector.US)
    # """
    text = """
    class Chunking:
        def __init__(self, paths: tuple[list[Path]]) -> None:
            self.paths = paths
            self.py_chunks = {}
            self.md_chunks = {}
            self.txt_chunks = {}
            self.__set_chunks(20)

        def read_file(self, path: Path) -> str:
            with open(str(path)) as file:
                content = "".join(file.readlines())
        return content

    class indexing:
        def __init__(self, paths: tuple[list[Path]]) -> None:
            pass

        def index(self, path: Path) -> str:
        pass
"""
    sep = ["\nclass", "\ndef", "\n", " ", ""]
    max_size = 400
    chunks = []
    left = 0
    index = 0
    while left < len(text):
        right = text.find(sep[index], left+1)
        if right == -1:
            right = len(text)
        chunk = text[left:right]
        if len(chunk) > max_size:
            if index < len(sep)-1:
                index += 1
                continue
        else:
            index = 0
            chunks += [chunk]
            left = right
            
    # print(*{chunk: len(chunk) for chunk in chunks}, sep='\n')
    print(chunks)
    # print("".join(chunks))
        
    
    

    
    

if __name__ == '__main__':
    main()
