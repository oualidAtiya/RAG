from pathlib import Path
from tqdm import tqdm
from collections import Counter
import re
import json
import hashlib
from .stop_words import STOP_WORDS
from .errors import *

class Chunking:
    def __init__(self, max_size: int) -> None:
        if not (200 <= max_size <= 2000):
            raise ChunkingError("max size should be between 200 and 2000")

        self.total_length, self.prev_hashes = self.load_prv_data()
        self.paths = self.get_paths()
        self.current_hashes = self.get_hashes()
        self.prev_chunks = self.load_chunks()
        self.paths = self.filter_paths()
        self.removed_chunks = self.remove_old_chunks()
        self.new_chunks = self.get_chunks(max_size)
        self.new_start_index = len(self.prev_chunks)
        self.save_hashes()

    def remove_old_chunks(self) -> dict[int, list[str]]:
        removed_chunks = {}
        paths = set(str(path) for paths in self.paths for path in paths)
        if not paths:
            return {}
        chunks_copy = self.prev_chunks.copy()
        for id, chunk in enumerate(chunks_copy):
            if chunk["file_path"] in paths:
                self.total_length -= chunk['dl']
                self.prev_chunks.remove(chunk)
                removed_chunks[id] = list(chunk['terms'].keys())
        return removed_chunks

    def filter_paths(self) -> tuple[list[Path]]:
        filtered_paths = []
        for i in range(3):
            if not self.prev_hashes[i]:
                filtered_paths.append(self.paths[i])
                continue
            new = []
            for path in self.paths[i]:
                path_str = str(path)
                if self.current_hashes[i][path_str] != self.prev_hashes[i][path_str]:
                    new.append(path)
            filtered_paths.append(new)
        return tuple(filtered_paths)

    def get_hashes(self) -> tuple:
        py_paths, md_paths, txt_paths = self.paths
        return (
            self.files_hashes(py_paths),
            self.files_hashes(md_paths),
            self.files_hashes(txt_paths) 
        )

    def load_chunks(self) -> list:
        path = Path("data/processed/chunks.json")
        if path.exists():
            with open(path, mode='r') as fb:
                data = json.load(fb)
                return data['chunks']
        return []

    def files_hashes(self, paths: list[Path]):
        hashes = {}
        for path in paths:
            path = str(path)
            with open(path, mode='r') as file:
                content = file.read()
                hsh = hashlib.sha256(content.encode("utf-8")).hexdigest()
                hashes[path] = hsh
        return hashes

    def save_hashes(self) -> None:
        top = Path("data/processed")
        top.mkdir(parents=True, exist_ok=True)
        py_hashes, md_hashes, txt_haches = self.current_hashes
        with open(top / "hashes.json", mode='w') as fb:
            json.dump({
                "py_hashes": py_hashes,
                "md_hashes": md_hashes,
                "txt_hashes": txt_haches,
                "total_length": self.total_length
            }, fb, indent=4)

    def load_prv_data(self):
        path = Path("data/processed/hashes.json")
        if path.exists():
            with open(path, mode='r') as fb:
                data = json.load(fb)
                return (data["total_length"],
                    (data["py_hashes"], data["md_hashes"], data["txt_hashes"])
                )
        return 0, (None, None, None)

    def get_chunks(self, max_size: int) -> tuple[list[dict]]:
        py_paths, md_paths, txt_paths = self.paths
        py_chunks = self.__get_chunks(
            max_size, py_paths,
            ["\nclass", "\ndef", "\n\n", ""], desc="python"
        )
        md_chunks = self.__get_chunks(
            max_size, md_paths,
            ["\n##", ""], desc="markdown"
        )
        txt_chunks = self.__get_chunks(
            max_size, txt_paths,
            ["\n\n", ""], desc="text"
        )
        return py_chunks + md_chunks + txt_chunks

    def get_paths(self) -> tuple[list[Path]]:
        data = Path("data/raw/vllm-0.10.1")
        if not data.exists():
            raise ChunkingError("data/raw/vllm-0.10.1: Path Not Exist Try Define One")
        py_paths = list(data.rglob("*.py"))
        md_paths = list(data.rglob("*.md"))
        txt_paths = list(data.rglob("*.txt"))
        return py_paths, md_paths, txt_paths

    def __read_file(self, path: Path) -> str:
        with open(str(path), encoding="utf-8") as file:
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

    def __merge_chunks(self, chunks: list[str], max_size: int) -> list[str]:
        i = 0
        while i < len(chunks) - 1:
            merge = "".join(chunks[i:i+2])
            if len(merge) <= max_size:
                chunks[i] = merge
                chunks.pop(i+1)
            else:
                i += 1
        return chunks

    def __wrap_chunks(self, chunks: list[str], path: Path) -> list[dict[str, str | int]]:
        merged = []
        offest = 0
        pattern = re.compile("[a-z0-9]+")
        for chunk in chunks:
            terms = re.findall(pattern, chunk.lower())
            terms = [term for term in terms if term not in STOP_WORDS]
            terms.extend(re.findall(pattern, path.name.lower()))  
            len_terms = len(terms)
            self.total_length += len_terms
            counts = Counter(terms)
            merged.append({
                "file_path": str(path),
                "first_character_index": offest,
                "last_character_index": offest + len(chunk),
                "terms": counts,
                "content": chunk.lower(),
                "dl": len_terms
            })
            offest += len(chunk)
        return merged

    def __get_chunks(self, max_size: int, paths: list[Path] ,separators: list[str], desc: str) -> list[dict[str, str | int]]:
        all_chunks = []
        for path in tqdm(paths, desc=f"{desc} Chunking", unit=" File", colour="cyan"):
            try:
                content = self.__read_file(path)
            except PermissionError:
                print(f"{path} Don't have permission will be ignored")
                continue

            if len(content) < max_size:
                chunks = [content]
            else:
                chunks = self.__get_file_chunks(content, max_size, separators)
                chunks = self.__merge_chunks(chunks, max_size)
            chunks = self.__wrap_chunks(chunks, path)
            all_chunks.extend(chunks)
        return all_chunks

    def __get_file_chunks(self, text: str, max_size: int, separators: list[str]) -> list[str]:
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
                chunks.extend(self.__get_file_chunks(split, max_size, small_separators))
        return chunks

    def get_all_chunks(self) -> list[dict[str, str | int]]:
        self.prev_chunks.extend(self.new_chunks)
        return self.prev_chunks
