"""Chunking of raw project files into token-counted text chunks.

This module provides a chunker that scans data/raw/ for Python, Markdown
and text files, splits each file into chunks no larger than a maximum size,
and records each chunk's tokens and position. It tracks file hashes between
runs so that only new or modified files are re-chunked, and it can save the
resulting chunks and hashes to data/processed/.
"""

from .errors import ChunkingError
import json
import hashlib
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from itertools import count
from .tokenizer import Tokenizer
import shutil


class Chunking:
    """Incremental chunker for the raw Python, Markdown and text files.

    On construction, loads the state saved by a previous run, detects which
    files are new, modified or deleted, drops the chunks of changed or
    deleted files, and chunks the new or modified files.

    Attributes:
        max_size: The maximum number of characters allowed in a chunk.
        data: The previously saved state (hashes, total length, chunks and
            the starting identifier).
        id_counter: An iterator that produces the next chunk identifier.
        total_length: The total number of terms across all chunks.
        prev_hashes: A tuple of three dictionaries (Python, Markdown, text)
            mapping file paths to their hashes from the previous run.
        chunks: A dictionary mapping chunk identifiers (as strings) to the
            chunk's data.
        paths: A tuple of three lists of paths (Python, Markdown, text).
            After construction, only the new or modified files remain.
        current_hashes: A tuple of three dictionaries (Python, Markdown,
            text) mapping file paths to their current hashes.
        dl_avg: The average number of terms per chunk.
    """

    def __init__(self, max_size: int) -> None:
        """Initialize the chunker and process the raw files.

        Loads the previous state, finds the files in data/raw/, computes
        their hashes, keeps only the new or modified files, removes the
        outdated chunks, chunks the files that need it, and computes the
        average chunk length.

        Args:
            max_size: The maximum number of characters allowed in a chunk.
                Must be between 200 and 2000 inclusive.

        Raises:
            ChunkingError: If max_size is outside the range 200 to 2000.
        """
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
        """Find the files that existed in the previous run but are gone now.

        Compares the file paths recorded in the previous hashes with the
        file paths in the current hashes.

        Returns:
            A set of paths that appear in the previous hashes but not in
            the current ones.
        """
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
        """Delete the data/cache directory if it exists.

        Returns:
            None.
        """
        path = Path("data/cache")
        if not path.is_dir():
            return
        shutil.rmtree(path)

    def remove_old_chunks(self) -> None:
        """Remove the chunks that belong to new, modified or deleted files.

        Collects the paths of files that are new, modified or deleted. If
        there are any, clears the cache and keeps only the chunks whose
        file path is not among them. The chunks dictionary is replaced with
        the kept chunks.

        Returns:
            None.
        """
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
            else:
                self.total_length -= self.chunks[id]["dl"]
        self.chunks = kept_chunks

    def new_updated_paths(self) -> tuple[list[Path], ...]:
        """Keep only the files that are new or whose content changed.

        For each file type, compares the current hash of every file with
        its previous hash. If no previous hashes exist for a file type, all
        of its files are kept.

        Returns:
            A tuple of three lists of paths (Python, Markdown, text)
            containing only the new or modified files.
        """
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
        """Compute the current hashes of all discovered files.

        Returns:
            A tuple of three dictionaries (Python, Markdown, text), each
            mapping a file path string to the hash of its content.
        """
        py_paths, md_paths, txt_paths = self.paths
        return (
            self.files_hashes(py_paths),
            self.files_hashes(md_paths),
            self.files_hashes(txt_paths)
        )

    def load_chunks(self) -> dict:
        """Load the previously saved chunks from disk.

        Reads data/processed/chunks.json and extracts the content stored
        under its "chunks" key.

        Returns:
            A dictionary of the saved chunks, or an empty dictionary if the
            file does not exist.
        """
        top = Path("data/processed/chunks.json")
        if not top.is_file():
            return {}
        with open(top, mode='r') as fb:
            data = json.load(fb)
            return dict(data['chunks'])

    def files_hashes(self, paths: list[Path]) -> dict:
        """Compute the SHA-256 hash of the content of each file.

        Args:
            paths: The paths of the files to hash.

        Returns:
            A dictionary mapping each file path (as a string) to the
            hexadecimal SHA-256 digest of its content.
        """
        hashes = {}
        for path in paths:
            s_path = str(path)
            with open(s_path, mode='r') as file:
                content = file.read()
                hsh = hashlib.sha256(content.encode("utf-8")).hexdigest()
                hashes[s_path] = hsh
        return hashes

    def save_hashes(self) -> None:
        """Save the current hashes and run state to disk.

        Creates the data/processed directory if needed and writes
        hashes.json containing the Python, Markdown and text hashes, the
        total length, the maximum chunk size, and the next identifier to
        use.

        Returns:
            None.
        """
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
        """Save the chunks and the average chunk length to disk.

        Creates the data/processed/ directory if needed and writes
        chunks.json containing the chunks and the average length.

        Returns:
            None.
        """
        top = Path("data/processed/")
        top.mkdir(exist_ok=True, parents=True)
        with open(top / "chunks.json", mode='w') as fb:
            json.dump({
                "chunks": self.chunks, "dl_avg": self.dl_avg
            }, fb, indent=4)

    def count_dl_avg(self) -> float:
        """Compute the average number of terms per chunk.

        Returns:
            The total number of terms divided by the number of chunks, or 0
            if there are no chunks.
        """
        chunks_len = len(self.chunks)
        if chunks_len > 0:
            return self.total_length / chunks_len
        return 0

    def load_prev_data(self) -> dict:
        """Load the state saved by the previous run.

        Reads data/processed/hashes.json and chunks.json. The saved
        identifier start is always restored, but the hashes, total length
        and chunks are only reused if the saved maximum size matches the
        current one. If either file is missing, the defaults are returned.

        Returns:
            A dictionary with the keys "prev_hashes" (a tuple of three
            hash collections), "total_length", "chunks" and "id_start".
        """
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
        """Chunk the Python, Markdown and text files that need processing.

        Uses a different list of separators for each file type: class and
        function boundaries for Python, second-level headings for Markdown,
        and blank lines for text.

        Returns:
            None.
        """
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
        """Check whether a file can be opened for reading.

        Args:
            path: The path of the file to check.

        Returns:
            True if the file can be opened, False if a permission error
            occurs.
        """
        try:
            with open(str(path), mode='r'):
                return True
        except PermissionError:
            return False

    def get_paths(self) -> tuple[list[Path], ...]:
        """Find the readable Python, Markdown and text files in data/raw/.

        Searches the data/raw/ directory recursively and keeps only the
        files that can be read.

        Returns:
            A tuple of three lists of paths: Python files, Markdown files
            and text files.

        Raises:
            ChunkingError: If the data/raw/ directory does not exist.
        """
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
        """Read the content of a file as UTF-8 text.

        Args:
            path: The path of the file to read.

        Returns:
            The full content of the file.
        """
        with open(str(path), encoding="utf-8") as file:
            content = file.read()
        return content

    def __split_keep(self, text: str, sep: str) -> list[str]:
        """Split a text at each occurrence of a separator, keeping it.

        Each separator stays at the start of the piece that follows it, so
        joining the pieces reproduces the original text.

        Args:
            text: The text to split.
            sep: The separator to split on.

        Returns:
            A list of the pieces of the text, in order.
        """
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
        """Merge neighboring chunks while the result fits the maximum size.

        Goes through the list and joins each chunk with the one after it
        whenever their combined length does not exceed max_size. The list
        is modified in place.

        Args:
            chunks: The ordered list of chunk strings to merge.
            max_size: The maximum number of characters allowed in a merged
                chunk.

        Returns:
            The list of merged chunks.
        """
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
        """Store each chunk of a file with its terms and position data.

        Tokenizes each chunk together with the file name, adds the number
        of terms to the total length, assigns a new identifier, and saves
        the chunk's file path, character range, term counts, lowercase
        content and length under that identifier.

        Args:
            chunks: The ordered list of chunk strings from one file.
            path: The path of the file the chunks came from.

        Returns:
            None.
        """
        offest = 0
        for chunk in chunks:
            terms = Tokenizer.tokenize(chunk)
            terms.extend(Tokenizer.tokenize(path.name))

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
        """Chunk a list of files and store the resulting chunks.

        For each file, reads its content. A file shorter than max_size
        becomes a single chunk; a longer file is split using the
        separators and then merged. The chunks are then stored. Progress is
        displayed with a progress bar.

        Args:
            max_size: The maximum number of characters allowed in a chunk.
            paths: The paths of the files to chunk.
            separators: The separators to try, in order of priority. An
                empty string means splitting into fixed-size pieces.
            desc: A short label for the file type, shown in the progress
                bar.

        Returns:
            None.
        """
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
        """Recursively split a text into chunks no larger than max_size.

        Splits the text on the first separator. Pieces that fit are kept,
        and pieces that are too large are split again using the remaining
        separators. When the separator is an empty string, the text is cut
        into fixed-size pieces.

        Args:
            text: The text to split.
            max_size: The maximum number of characters allowed in a chunk.
            separators: The separators to use, in order of priority.

        Returns:
            A list of chunk strings, in order.
        """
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
