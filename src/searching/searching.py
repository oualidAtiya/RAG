from ..errors import SearchingError
from ..models import (
    MinimalSource, StudentSearchResults,
    RagDataset, MinimalSearchResults
)
import json
from pathlib import Path
from abc import ABC, abstractmethod
from tqdm import tqdm
import hashlib
from typing import Any


class Searching(ABC):
    def __init__(self, cache_path: str) -> None:
        self.cache_path = cache_path
        self.chunks: dict = {}
        self.old_k: int | None = None
        self.cache: dict[str, dict] = {}

    def is_match(self, f_ids: set[int], s_ids: set[int]) -> bool:
        return f_ids == s_ids

    def load_cache(self) -> None:
        path = Path(self.cache_path)
        if path.exists():
            loaded_data = self.load_file(str(path))
            self.cache = loaded_data['cache']
            self.old_k = loaded_data['k']

    def get_cached_sources(
            self, k: int, question_hash: str
                          ) -> None | list[tuple[int, MinimalSource]]:
        if self.cache and question_hash in self.cache:
            sources = self.cache[question_hash]
            if self.old_k is not None and k <= self.old_k:
                sources = dict(list(sources.items())[:k])
                return self.wrap_sources(sources)
        return None

    def hash_question(self, question: str) -> str:
        hsh = hashlib.sha256(question.encode("utf-8")).hexdigest()
        return hsh

    def wrap_sources(
            self,
            sources: dict[int, dict]
                    ) -> list[tuple[int, MinimalSource]]:
        results = []
        for chunk_id, chunk in sources.items():
            minimal = (chunk_id, MinimalSource(
                file_path=chunk["file_path"],
                first_character_index=chunk["first_character_index"],
                last_character_index=chunk["last_character_index"]
            ))
            results.append(minimal)
        return results

    def load_file(self, path: str) -> Any:
        try:
            with open(path, encoding="utf-8") as file:
                return json.load(file)
        except IsADirectoryError:
            raise SearchingError(f"{path} is a directory.")
        except PermissionError:
            raise SearchingError(f"{path} Don't have read permission.")
        except FileNotFoundError:
            raise SearchingError(f"{path} file not found please "
                                 "make sure it's exists.")
        except json.JSONDecodeError:
            raise SearchingError(f"{path} not a valid json")

    def load_indexing_data(self) -> dict:
        data_path = Path("data/processed/")
        if not data_path.is_dir():
            raise SearchingError(f"{data_path} Don't Exist Please "
                                 "Run indexing First")
        self.chunks = self.load_file("data/processed/chunks.json")['chunks']
        return {}

    @abstractmethod
    def search(self, query: str, k: int) -> list[tuple[int, MinimalSource]]:
        pass

    def search_dataset(
            self,
            dataset_path: str, k: int
                      ) -> StudentSearchResults:
        data_set = self.load_file(dataset_path)
        results: list[MinimalSearchResults] = []

        if not isinstance(data_set, dict):
            raise SearchingError(f"'{dataset_path}' should be a dict")
        questions = RagDataset(**data_set)

        iterable = tqdm(
            questions.rag_questions,
            desc="Searching", colour="green", unit=" Question"
        )
        for question in iterable:
            sources = [obj for _, obj in self.search(question.question, k)]
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            ))
        return StudentSearchResults(search_results=results, k=k)

    def save_searching_results(
            self, results: StudentSearchResults,
            save_directory: str
                              ) -> None:
        output = Path(save_directory)
        output.mkdir(exist_ok=True, parents=True)
        with open(output / "search_results.json", mode='w') as fb:
            json.dump(results.model_dump(), fb, indent=4)
        print("\033[1;32mSaved student_search_results "
              f"to {save_directory}\033[0m")

    def save_cache(self, k: int) -> None:
        path = Path("data/cache")
        path.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, mode='w') as fb:
            json.dump({"cache": self.cache, "k": k}, fb, indent=4)
