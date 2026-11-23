import json
from ..errors import *
from pathlib import Path
from ..models import (
    MinimalSource, StudentSearchResults,
    RagDataset, MinimalSearchResults
)
from abc import ABC, abstractmethod
from tqdm import tqdm

class Searching(ABC):
    def __init__(self) -> None:
        self.chunks: dict = {}

    def is_match(self, f_ids: set[int], s_ids: set[int]) -> bool:
        return f_ids == s_ids
        
    def load_file(self, path: str) -> dict:
        try:
            with open(path, encoding="utf-8") as file:
                return json.load(file)
        except IsADirectoryError:
            raise SearchingError(f"{path} is a directory.")
        except PermissionError:
            raise SearchingError(f"{path} Don't have read permission.")
        except FileNotFoundError:
            raise SearchingError(f"{path} file not found please make sure it's exists.")

    def load_indexing_data(self) -> None:
        data_path = Path("data/processed/")
        if not data_path.exists():
            raise SearchingError(f"{data_path} Don't Exist Please Run indexing First")
        self.chunks = self.load_file("data/processed/chunks.json")['chunks']

    @abstractmethod
    def search(self, query: str, k: int) -> list[MinimalSource]:
        pass

    def search_dataset(self, dataset_path: str, k: int) -> StudentSearchResults:
        data_set = self.load_file(dataset_path)
    
        results: list[MinimalSearchResults] = []
        questions = RagDataset(**data_set)

        for question in tqdm(questions.rag_questions, desc="Searching", colour="green", unit=" Question"):
            sources = [obj for _, obj in self.search(question.question, k)]
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            ))
        return StudentSearchResults(search_results=results, k=k)

    def save_searching_results(self, results: StudentSearchResults, save_directory: str) -> None:
        output = Path(save_directory)
        output.mkdir(exist_ok=True, parents=True)
        fb = open(output / "search_results.json", mode='w')
        json.dump(results.model_dump(), fb, indent=4)
        print(f"\033[1;32mSaved student_search_results to {save_directory}\033[0m")
