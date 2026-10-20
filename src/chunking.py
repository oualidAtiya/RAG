from pathlib import Path

class Chunking:
    def __init__(self, paths: tuple[list[Path]]) -> None:
        self.paths = paths
        self.py_chunks = []
        self.md_chunks = []
        self.txt_chunks = []
        self.__set_py_chunks(2000)

    def read_file(self, path: Path) -> str:
        with open(str(path)) as file:
            content = file.read()
        return content

    def __split_keep(self, text: str, sep: str) -> list[str]:
        splits = []
        left = 0
        while left < len(text):
            right = text.find(sep, left+1) if left == 0 else text.find(sep, left+len(sep))
            if right == -1:
                splits.append(text[left:])
                return splits
            splits.append(text[left:right])
            left = right
        return splits

    def merge_chunks(self, chunks: list[str], max_size: int) -> list[str]:
        i = 0
        while i < len(chunks) - 1:
            merge = "".join(chunks[i:i+2])
            if len(merge) <= max_size:
                chunks[i] = merge
                chunks.pop(i+1)
            else:
                i += 1
        return chunks

    def __set_py_chunks(self, max_size: int) -> None:
        separators = ["class", "def", "\n\n", "\n", " ", ""]
        for path in self.paths[0]:
            content = self.read_file(path)
            chunks = self.get_file_chunks(content, max_size, separators)
            chunks = self.merge_chunks(chunks, max_size)
            self.py_chunks.extend(chunks)

    def get_file_chunks(self, text: str, max_size: int, separators: list[str]) -> list[str]:
        chunks = []
        current_sep = separators[0]
        small_separators = separators[1:]
        splits = self.__split_keep(text, current_sep)
        for split in splits:
            if len(split) <= max_size:
                chunks.append(split)
            else:
                chunks.extend(self.get_file_chunks(split, max_size, small_separators))
        return chunks

    def get_chunks(self) -> None:
        return self.py_chunks, self.md_chunks, self.txt_chunks
