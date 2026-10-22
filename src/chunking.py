from pathlib import Path
from .chunk import Chunk
from tqdm import tqdm

class ChunkingError(Exception):
    ...

class Chunking:
    def __init__(self, paths: tuple[list[Path]], max_size: int) -> None:
        if max_size < 200:
            raise ChunkingError("max size should not be less than 200")
        self.py_chunks = self.__get_chunks(
            max_size, paths[0],
            ["class", "def", "\n\n", "\n", " ", ""], desc="Python"
        )
        self.md_chunks = self.__get_chunks(
            max_size, paths[1],
            ["###", "##", "#", "\n\n", "\n", ".", " ", ""], desc="Markdown"
        )
        self.txt_chunks = self.__get_chunks(
            max_size, paths[2],
            ["\n\n", "\n", ".", " ", ""], desc="Text"
        )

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

    def wrap_chunks(self, chunks: list[str], path: Path) -> list[Chunk]:
        merged = []
        offest = 0
        for chunk in chunks:
            merged.append(Chunk(path, chunk, offest))
            offest += len(chunk)
        return merged

    def __get_chunks(self, max_size: int, paths: list[Path] ,separators: list[str], desc: str) -> list[Chunk]:
        all_chunks = []
        for path in tqdm(paths, desc=f"{desc} Chunking", unit=" File", colour="cyan"):
            try:
                content = self.read_file(path)
            except:
                # decide later should i ignore the error or continue to next files if possible
                ...
            if len(content) < max_size:
                chunks = [content]
            else:
                chunks = self.get_file_chunks(content, max_size, separators)
                chunks = self.merge_chunks(chunks, max_size)
            chunks = self.wrap_chunks(chunks, path)
            all_chunks.extend(chunks)
        return all_chunks

    def get_file_chunks(self, text: str, max_size: int, separators: list[str]) -> list[str]:
        chunks = []
        current_sep = separators[0]
        if not current_sep:
            return [
                text[i:i+max_size] for i in range(0, len(text), max_size)
            ]
        small_separators = separators[1:]
        splits = self.__split_keep(text, current_sep)
        for split in splits:
            if len(split) <= max_size:
                chunks.append(split)
            else:
                chunks.extend(self.get_file_chunks(split, max_size, small_separators))
        return chunks

    def get_chunks(self) -> list[Chunk]:
        return self.py_chunks + self.md_chunks + self.txt_chunks
