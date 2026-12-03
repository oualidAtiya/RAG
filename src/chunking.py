from .stop_words import STOP_WORDS
from .errors import ChunkingError
import re
import json
import hashlib
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from itertools import count
from pathlib import Path
import shutil


class Chunking:
    def __init__(self, max_size: int) -> None:
        if not (200 <= max_size <= 2000):
            raise ChunkingError("max size should be between 200 and 2000")
        self.max_size = max_size
        self.data = self.load_prev_data()
        self.id_counter = count(self.data['id_start'])
        self.total_length: int = self.data['total_length']
        self.prev_hashes = self.data['prev_hashes']
        self.chunks = self.data['chunks']
        self.paths = self.get_paths()
        self.current_hashes = self.get_hashes()
        self.paths = self.new_updated_paths()
        self.remove_old_chunks()
        self.set_chunks()
        self.dl_avg = self.count_dl_avg()

    def get_deleted_paths(self) -> set[Path]:
        prev_paths = set(
            path for paths in self.current_hashes
            for path in paths
        )
        current_paths = set(
            path for paths in self.prev_hashes
            for path in paths
        )
        return current_paths - prev_paths

    def remove_cache(self) -> None:
        path = Path("data/cache")
        if not path.is_dir():
            return
        shutil.rmtree(path)

    def remove_old_chunks(self) -> None:
        kept_chunks = {}
        py_paths, md_paths, txt_paths = self.paths
        deleted_new_updated = py_paths + md_paths + txt_paths
        deleted_new_updated += list(self.get_deleted_paths())
        paths = set(str(path) for path in deleted_new_updated)
        if not paths:
            return
        self.remove_cache()
        for id, chunk in self.chunks.items():
            if chunk["file_path"] not in paths:
                kept_chunks[id] = chunk
        self.chunks = kept_chunks

    def new_updated_paths(self) -> tuple[list[Path], ...]:
        filtered_paths = []
        for i in range(len(self.paths)):
            if not self.prev_hashes[i]:
                filtered_paths.append(self.paths[i])
                continue
            new = []
            for path in self.paths[i]:
                path_str = str(path)
                prev = self.prev_hashes[i].get(path_str, False)
                if not prev or self.current_hashes[i][path_str] != prev:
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

    def load_chunks(self) -> dict:
        top = Path("data/processed/chunks.json")
        if not top.is_file():
            return {}
        with open(top, mode='r') as fb:
            data = json.load(fb)
            return dict(data['chunks'])

    def files_hashes(self, paths: list[Path]) -> dict:
        hashes = {}
        for path in paths:
            s_path = str(path)
            with open(s_path, mode='r') as file:
                content = file.read()
                hsh = hashlib.sha256(content.encode("utf-8")).hexdigest()
                hashes[s_path] = hsh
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
                "total_length": self.total_length,
                "max_size": self.max_size,
                "id_start": next(self.id_counter)
            }, fb, indent=4)

    def save_chunks(self) -> None:
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "chunks.json", mode='w') as fb:
            json.dump({
                "chunks": self.chunks, "dl_avg": self.dl_avg
            }, fb, indent=4)

    def count_dl_avg(self) -> float:
        chunks_len = len(self.chunks)
        if chunks_len > 0:
            return self.total_length / chunks_len
        return 0

    def load_prev_data(self) -> dict:
        hash_path = Path("data/processed/hashes.json")
        chunks_path = Path("data/processed/chunks.json")
        data = {
            "prev_hashes": ([], [], []),
            "total_length": 0,
            "chunks": {},
            "id_start": 0
        }
        if not hash_path.exists() or not chunks_path.exists():
            return data
        with open(hash_path, mode='r') as fb:
            loaded_data = json.load(fb)
            data['id_start'] = loaded_data['id_start']
            if loaded_data['max_size'] == self.max_size:
                data["total_length"] = loaded_data["total_length"]
                data["prev_hashes"] = (
                    loaded_data["py_hashes"],
                    loaded_data["md_hashes"],
                    loaded_data["txt_hashes"]
                )
                data["chunks"] = self.load_chunks()
        return data

    def set_chunks(self) -> None:
        py_paths, md_paths, txt_paths = self.paths
        self.__set_chunks(
            self.max_size, py_paths,
            ["\nclass", "\ndef", "\n\n", ""], desc="python"
        )
        self.__set_chunks(
            self.max_size, md_paths,
            ["\n##", ""], desc="markdown"
        )
        self.__set_chunks(
            self.max_size, txt_paths,
            ["\n\n", ""], desc="text"
        )

    def is_readable(self, path: Path) -> bool:
        try:
            with open(str(path), mode='r'):
                return True
        except PermissionError:
            return False

    def get_paths(self) -> tuple[list[Path], ...]:
        data = Path("data/raw")
        if not data.is_dir():
            raise ChunkingError("'data/raw/' dir not exist try define one.")
        py_paths = [
            path for path in data.rglob("*.py")
            if self.is_readable(path)
        ]
        md_paths = [
            path for path in data.rglob("*.md")
            if self.is_readable(path)
        ]
        txt_paths = [
            path for path in data.rglob("*.txt")
            if self.is_readable(path)
        ]
        return py_paths, md_paths, txt_paths

    def __read_file(self, path: Path) -> str:
        with open(str(path), encoding="utf-8") as file:
            content = file.read()
        return content

    def __split_keep(self, text: str, sep: str) -> list[str]:
        splits = []
        left = 0
        while left < len(text):
            if left == 0:
                right = text.find(sep, left+1)
            else:
                right = text.find(sep, left+len(sep))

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

    def __wrap_chunks(
            self, chunks: list[str],
            path: Path
                    ) -> None:
        offest = 0
        pattern = re.compile("[a-z0-9]+")
        for chunk in chunks:
            terms = re.findall(pattern, chunk.lower())
            terms = [term for term in terms if term not in STOP_WORDS]
            terms.extend(re.findall(pattern, path.name.lower()))

            len_terms = len(terms)
            self.total_length += len_terms
            counts = Counter(terms)
            id = next(self.id_counter)
            self.chunks[str(id)] = {
                "file_path": str(path),
                "first_character_index": offest,
                "last_character_index": offest + len(chunk),
                "terms": counts,
                "content": chunk.lower(),
                "dl": len_terms
            }
            offest += len(chunk)

    def __set_chunks(
            self, max_size: int, paths: list[Path],
            separators: list[str], desc: str
                    ) -> None:
        iterable = tqdm(
            paths, desc=f"{desc} Chunking",
            unit=" File", colour="cyan"
        )
        for path in iterable:
            content = self.__read_file(path)

            if len(content) < max_size:
                chunks = [content]
            else:
                chunks = self.__get_file_chunks(content, max_size, separators)
                chunks = self.__merge_chunks(chunks, max_size)

            self.__wrap_chunks(chunks, path)

    def __get_file_chunks(
            self, text: str, max_size: int,
            separators: list[str]
                        ) -> list[str]:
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
                chunks.extend(
                    self.__get_file_chunks(split, max_size, small_separators)
                )
        return chunks
