from pathlib import Path
import json
from .errors import RecallError
from .models import (
    RagDataset, StudentSearchResults,
    AnsweredQuestion, MinimalSearchResults,
    UnansweredQuestion
)


class Recall:
    def __init__(self, results_path: str, dataset_path: str) -> None:
        self.results_path = results_path
        self.dataset_path = dataset_path
        self.results: list[MinimalSearchResults]
        self.dataset: list[AnsweredQuestion | UnansweredQuestion]

    def evaluate_all(self) -> None:
        top_k = (1, 3, 5, 10)
        recalls = {}
        print("🎯 Evaluation Results \n=====================================")
        print(f"📊 Questions evaluated: {len(self.dataset)}")
        for k in top_k:
            result = self.evaluate(k)
            recalls[f'recall@{k}'] = result
            print(
                f"📈 Recall@{k}:", round(result, 3),
                f"({round(result*100, 1)}%)"
            )
        print(recalls)

    def evaluate(self, top_k: int) -> float:
        score = 0
        for student, true_chunk in zip(self.results, self.dataset):
            if isinstance(true_chunk, AnsweredQuestion):
                true_source = true_chunk.sources[0]
            student_sources = student.retrieved_sources
            for current in student_sources[:top_k]:
                if current.file_path != true_source.file_path:
                    continue
                start_overlap = max(
                    current.first_character_index,
                    true_source.first_character_index
                )
                end_overlap = min(
                    current.last_character_index,
                    true_source.last_character_index
                )
                intersection = max(
                    0, end_overlap - start_overlap
                )

                current_len = (
                    current.last_character_index -
                    current.first_character_index
                )
                true_len = (
                    true_source.last_character_index -
                    true_source.first_character_index
                )
                union = current_len + true_len - intersection
                iou = intersection / union
                if iou >= 0.05:
                    score += 1
                    break
        return score / len(self.dataset)

    def load_data(self) -> None:
        results_path = Path(self.results_path)
        dataset_path = Path(self.dataset_path)
        if not results_path.is_file() or not dataset_path.is_file():
            raise RecallError("both paths should be exists and valid files.")
        with open(results_path) as fp:
            data = json.load(fp)
            if not isinstance(data, dict):
                raise RecallError(f"{results_path} should be a valid dict")
            self.results = StudentSearchResults(**data).search_results
        with open(dataset_path) as fp:
            data = json.load(fp)
            if not isinstance(data, dict):
                raise RecallError(f"{dataset_path} should be a valid dict")
            self.dataset = RagDataset(**data).rag_questions
