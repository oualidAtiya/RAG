"""Evaluation of search results with the recall metric.

This module provides a class that loads saved search results and a dataset
of questions with their expected sources, then computes recall at several
cutoffs. A retrieved source counts as correct when it comes from the same
file as the expected source and their character ranges overlap enough.
"""

from pathlib import Path
import json
from .errors import RecallError
from .models import (
    RagDataset, StudentSearchResults,
    MinimalSource, AnsweredQuestion
)


class Recall:
    """Evaluator that measures recall of saved search results.

    Holds the paths of the search results and of the dataset. The data
    itself is loaded later by calling load_data, which must be done before
    any evaluation.

    Attributes:
        results_path: The path of the JSON file holding the saved search
            results.
        dataset_path: The path of the JSON file holding the dataset of
            questions and their expected sources.
        results: A dictionary mapping each question identifier to its list
            of retrieved sources. Set by load_data.
        dataset: A dictionary mapping each question identifier to its list
            of expected sources. Set by load_data.
    """

    def __init__(self, results_path: str, dataset_path: str) -> None:
        """Initialize the evaluator with the paths of its two input files.

        Args:
            results_path: The path of the JSON file holding the saved
                search results.
            dataset_path: The path of the JSON file holding the dataset of
                questions and their expected sources.
        """
        self.results_path = results_path
        self.dataset_path = dataset_path
        self.results: dict[str, list[MinimalSource]]
        self.dataset: dict[str, list]

    def evaluate_all(self) -> None:
        """Compute and display recall at k = 1, 3, 5 and 10.

        For each cutoff, calculates the recall, prints it as a decimal
        and as a percentage, and finally prints a dictionary containing all
        the recall values.

        Returns:
            None.
        """
        top_k = (1, 3, 5, 10)
        recalls = {}
        for k in top_k:
            result = self.evaluate(k)
            recalls[f'recall@{k}'] = result
            print(
                f"📈 Recall@{k}:", round(result, 3),
                f"({round(result*100, 1)}%)"
            )
        print(recalls)

    def evaluate(self, top_k: int) -> float:
        """Compute the recall of the search results at a given cutoff.

        For each question, looks up its expected sources in the dataset. A
        question with no expected sources counts as correct. Otherwise, the
        first expected source is compared with each of the first top_k
        retrieved sources. A retrieved source is correct if it comes from
        the same file and the overlap of its character range with the
        expected one, divided by the size of their union, is at least 0.05.
        The score is the number of correct questions divided by the number
        of questions in the dataset.

        Args:
            top_k: The number of top retrieved sources to consider for each
                question.

        Returns:
            The recall as a float between 0 and 1.

        Raises:
            RecallError: If a question identifier from the search results
                does not exist in the dataset.
        """
        score = 0
        for question_id, sources in self.results.items():
            true_sources = self.dataset.get(question_id, False)
            if true_sources is False:
                raise RecallError(
                    f"'{question_id}' not exists at '{self.dataset_path}'")
            if isinstance(true_sources, list):
                if len(true_sources) < 1:
                    score += 1
                    continue
                true_source = true_sources[0]
            for current in sources[:top_k]:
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
                if union == 0:
                    continue
                iou = intersection / union
                if iou >= 0.05:
                    score += 1
                    break
        return score / len(self.dataset)

    def load_data(self) -> None:
        """Load and validate the search results and the dataset.

        Checks that both paths are existing files, then reads the search
        results and stores, for each question, its retrieved sources in the
        results attribute. Then reads the dataset and stores, for each
        answered question, its expected sources in the dataset attribute.

        Returns:
            None.

        Raises:
            RecallError: If either path is not an existing file, or if
                the content of either file is not a dictionary.
        """
        results_path = Path(self.results_path)
        dataset_path = Path(self.dataset_path)

        if not results_path.is_file() or not dataset_path.is_file():
            raise RecallError("both paths should be exists and valid files.")

        with open(results_path) as fp:
            data = json.load(fp)
            if not isinstance(data, dict):
                raise RecallError(f"{results_path} should be a valid dict")

            self.results = {
                question.question_id: question.retrieved_sources
                for question in StudentSearchResults(**data).search_results
            }

        with open(dataset_path) as fp:
            data = json.load(fp)
            if not isinstance(data, dict):
                raise RecallError(f"{dataset_path} should be a valid dict")

            self.dataset = {
                question.question_id: question.sources
                for question in RagDataset(**data).rag_questions
                if isinstance(question, AnsweredQuestion)
            }
