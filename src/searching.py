import re
import json
import heapq
from tqdm import tqdm
from .models import (
    MinimalSource, MinimalSearchResults,
    StudentSearchResults, RagDataset
)
from pathlib import Path
from .stop_words import STOP_WORDS
from .errors import *
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

class Searching:
    def __init__(self) -> None:
        self.idfs: dict[str, float] = {}
        self.chunks: dict[str, list | float] = {}
        self.dl_avg = 0.0
        self.vector_index: dict[str, list[float]] = {}
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.df: dict[str, list[int]] = {}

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

    def load_indexing_data(self, is_semantic: bool) -> None:
            data_path = Path("data/processed/")
            if not data_path.exists():
                raise SearchingError(f"{data_path} Don't Exist Please run indexing first.")
            if is_semantic:
                self.vector_index = self.load_file(data_path / "vector_index.json")
                if not self.vector_index:
                    raise SearchingError("vector index is empty please try run semantic indexing first.")
            data = self.load_file(data_path / "chunks.json")
            self.chunks = data["chunks"]
            self.idfs = self.load_file(data_path / "idfs.json")
            self.df = self.load_file(data_path /"df.json")
            self.dl_avg = data['dl_avg']

    def semantic_searching(self, query: str, k: int) -> list[MinimalSource]:
        query_embedding = self.embedding_model.encode(query)
        chunks_embedding = list(self.vector_index.values())
        scores = cos_sim(query_embedding, chunks_embedding).tolist()[0]
        top_k = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        search_results = [
            MinimalSource(
                file_path=self.chunks[chunk_id]["file_path"],
                first_character_index=self.chunks[chunk_id]["first_character_index"],
                last_character_index=self.chunks[chunk_id]["last_character_index"]
            )
            for chunk_id, _ in top_k
        ]
        return search_results

    def save(self, results: StudentSearchResults, save_directory: str) -> None:
        output = Path(save_directory)
        output.mkdir(exist_ok=True, parents=True)
        with open(output / "search_results.json", mode='w') as fb:
            json.dump(results.model_dump(), fb, indent=4)
        print(f"\033[1;32mSaved student_search_results to {save_directory}\033[0m")

    def search_dataset(self, dataset_path: str, is_semantic: bool, k: int) -> StudentSearchResults:
        data_set = self.load_file(dataset_path)

        results: list[MinimalSearchResults] = []
        questions = RagDataset(**data_set)

        for question in tqdm(questions.rag_questions, desc="Searching", colour="green", unit=" Question"):
            if is_semantic:
                sources = self.semantic_searching(question.question, k)
            else:
                sources = self.search(question.question, k)
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources
            ))
        return StudentSearchResults(search_results=results, k=k)

    def bm25(self, id: int, terms: list[str]) -> float:
        score = 0
        k = 1.5
        b = 0.75
        for term in terms:
            idf = self.idfs.get(term, 0)
            tf = self.chunks[id]['terms'].get(term, 0)
            if not idf or not tf:
                continue 
            dl = self.chunks[id]['dl']
            norm = ((1-b) + b * (dl / self.dl_avg))
            score += idf * (tf * (k+1) / (k * norm + tf))
        return score

    def search(self, question: str, k: int) -> list[MinimalSource]:
        heap_chunks: list[tuple[float, int]] = []
        chunks_ids: list[int] = []
        pattern = re.compile("[a-z0-9]+")

        question_terms = re.findall(pattern, question.lower())
        question_terms = [term for term in question_terms if term not in STOP_WORDS]
        for term in question_terms:
            chunks_ids.extend(self.df.get(term, []))

        chunks_ids = set(chunks_ids)
        for id in chunks_ids:
            score = self.bm25(id, question_terms)
            heapq.heappush(heap_chunks, (-score, id))

        top_k = []
        if heap_chunks:
            top_k = [heapq.heappop(heap_chunks) for _ in range(k)]

        search_results = [
            MinimalSource(
                file_path=self.chunks[chunk_id]["file_path"],
                first_character_index=self.chunks[chunk_id]["first_character_index"],
                last_character_index=self.chunks[chunk_id]["last_character_index"]
            )
            for _, chunk_id in top_k
        ]
        return search_results
