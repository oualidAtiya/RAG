"""Custom exceptions for the retrieval pipeline.

This module defines one exception class for each stage of the pipeline
(chunking, searching, recall evaluation and answer generation), so that
errors from each stage can be caught and reported separately.
"""


class ChunkingError(Exception):
    """Raised when an error occurs during the chunking stage."""

    ...


class SearchingError(Exception):
    """Raised when an error occurs during the searching stage."""

    ...


class RecallError(Exception):
    """Raised when an error occurs during the recall evaluation stage."""

    ...


class GenerationError(Exception):
    """Raised when an error occurs during the answer generation stage."""

    ...
