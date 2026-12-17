"""Data models for the retrieval pipeline.

This module defines the Pydantic models that describe the pipeline's data:
the sources that point to a range of text in a file, the questions of a
dataset (with or without expected answers), and the structures that hold
search results and generated answers. The models validate the data when
it is loaded from or saved to JSON files.
"""

from pydantic import BaseModel, Field
from typing import List
import uuid


class MinimalSource(BaseModel):
    """A reference to a range of text inside a file.

    Attributes:
        file_path: The path of the file the text comes from.
        first_character_index: The index of the first character of the
            range.
        last_character_index: The index at which the range ends.
    """

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question without an expected answer or expected sources.

    Attributes:
        question_id: The unique identifier of the question. A random UUID
            string is generated if none is given.
        question: The text of the question.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question together with its expected sources and answer.

    Attributes:
        sources: The list of sources that contain the answer to the
            question.
        answer: The expected answer text.
    """

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions used to test the retrieval pipeline.

    Attributes:
        rag_questions: The list of questions, each of which may be either
            an answered question or an unanswered one.
    """

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The retrieved sources for one question.

    Attributes:
        question_id: The identifier of the question.
        question: The text of the question.
        retrieved_sources: The sources retrieved for the question, in
            order of relevance.
    """

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class StudentSearchResults(BaseModel):
    """The search results for a set of questions.

    Attributes:
        search_results: The retrieved sources for each question.
        k: The number of sources retrieved for each question.
    """

    search_results: List[MinimalSearchResults]
    k: int


class MinimalAnswer(MinimalSearchResults):
    """The retrieved sources for one question together with its answer.

    Attributes:
        answer: The answer generated for the question.
    """

    answer: str


class StudentSearchResultsAndAnswer(BaseModel):
    """The search results and generated answers for a set of questions.

    Attributes:
        search_results: The retrieved sources and generated answer for
            each question.
        k: The number of sources retrieved for each question.
    """

    search_results: List[MinimalAnswer]
    k: int
