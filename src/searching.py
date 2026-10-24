import re
import json
import heapq
from tqdm import tqdm
from .models import (
    MinimalSource, MinimalSearchResults,
    StudentSearchResults, RagDataset
)
from pathlib import Path

class Searching:
    def __init__(self) -> None:
        self.idfs = json.load(open("data/processed/idfs.json", mode='r'))
        self.chunks = json.load(open("data/processed/chunks.json", mode='r'))
        self.df = json.load(open("data/processed/df.json", mode='r'))

    def save(self, results: StudentSearchResults, save_directory: int):
        output = Path(save_directory)
        output.mkdir(exist_ok=True, parents=True)
        fb = open(output / "results.json", mode='w')
        json.dump(results.model_dump(), fb, indent=4)

    def search_dataset(self, dataset_path: str, k: int) -> StudentSearchResults:
        with open(dataset_path) as questions_fb:
            data_set = json.load(questions_fb)
        questions = RagDataset(rag_questions=data_set["rag_questions"])
        results: list[MinimalSearchResults] = []
        for question in tqdm(questions.rag_questions, desc="Searching", colour="red", unit=" Question"):
            results.append(MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self.search(question.question, k)
            ))
        return StudentSearchResults(search_results=results, k=k)
      

    def search(self, question: str, k: int) -> list[MinimalSource]:
        heap_chunks = []
        chunks_ids = []
        pattern = re.compile("[a-z0-9]+")

        question_terms = re.findall(pattern, question.lower())
        for term in question_terms:
            chunks_ids.extend(self.df.get(term, []))

        chunks_ids = set(chunks_ids)
        for id in chunks_ids:
            score = sum(
                self.idfs.get(term, 0) * self.chunks[id]["terms"].get(term, 0)
                for term in question_terms
            )
            heapq.heappush(heap_chunks, (-score, id))

        search_results = [
            MinimalSource(
                file_path=self.chunks[chunk_id]["file_path"],
                first_character_index=self.chunks[chunk_id]["first_character_index"],
                last_character_index=self.chunks[chunk_id]["last_character_index"]
            )
            for _, chunk_id in heap_chunks[:k]
        ]
        return search_results
