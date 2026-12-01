from pathlib import Path
import json
from abc import ABC, abstractmethod


class Indexing(ABC):
    def __init__(self) -> None:
        self.chunks = self.load_chunks()

    def load_chunks(self) -> dict:
        top = Path("data/processed/chunks.json")
        if not top.exists():
            return {}
        with open(top, mode='r') as fb:
            data = json.load(fb)
            return dict(data['chunks'])

    def get_new_chunks(
            self, prev_chunks: set[int],
            current_chunks: set[int]
                      ) -> set[int]:
        return current_chunks.difference(prev_chunks)

    def get_removed_chunks(
            self, prev_chunks: set[int],
            current_chunks: set[int]
                          ) -> set[int]:
        return prev_chunks.difference(current_chunks)

    @abstractmethod
    def index(self) -> None:
        pass

    @abstractmethod
    def save_indexing(self) -> None:
        print("\033[1;35mIngestion complete! "
              "Indices saved under data/processed/\033[0m")
