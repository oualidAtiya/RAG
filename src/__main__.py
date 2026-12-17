"""Command-line entry point for the retrieval pipeline.

This module wires the command-line interface to the Fire library, checks
that the requested command is a known one, measures how long the command
takes to run, and prints readable, colored messages for the errors the
pipeline can raise.
"""

from .errors import (
    GenerationError, SearchingError,
    RecallError, ChunkingError
)
from .cli import Cli
from fire import Fire
from rich.traceback import install
from time import time
from pydantic import ValidationError
import json
from typing import Any
import sys


install(show_locals=True)


def format_pydantic_errors(errs: dict) -> None:
    """Print the validation messages from a Pydantic error.

    Goes through the error entries and, for each one that has a message,
    prints it in colored text together with the location of the invalid
    field. Entries without a message are skipped.

    Args:
        errs: The parsed Pydantic validation errors, as a collection of
            dictionaries that may contain the keys "loc" and "msg".

    Returns:
        None.
    """
    for err in errs:
        if (err.get('msg', False)):
            print(
                f"\033[1;96mMessage ({err.get('loc')}): "
                f"{err.get('msg')}\033[0m", file=sys.stderr
            )


def format_erros(error: Any) -> None:
    """Print an error's class name and message in red.

    Args:
        error: The error to display.

    Returns:
        None.
    """
    print(
        f"\033[1;31m({error.__class__.__name__}): {error} \033[0m",
        file=sys.stderr
    )


def parse_function_names(name: str) -> None:
    """Check that a command name is one of the supported commands.

    The supported commands are index, semantic_indexing, search,
    semantic_searching, hybrid_searching, search_dataset,
    search_semantic_dataset, search_hybrid_dataset, evaluate, answer and
    answer_dataset.

    Args:
        name: The command name to validate.

    Returns:
        None.

    Raises:
        ValueError: If the name is not a supported command.
    """
    valid_functions = {
        "index", "semantic_indexing", "search", "semantic_searching",
        "hybrid_searching", "search_dataset", "search_semantic_dataset",
        "search_hybrid_dataset", "evaluate", "answer", "answer_dataset"
    }
    if name not in valid_functions:
        raise ValueError(f"'{name}' is not a valid funtion name")


def main() -> None:
    """Run the command-line interface and print the elapsed time.

    If a command name is given on the command line, validates it first.
    Then starts the Fire interface on the Cli class and prints the number
    of seconds the run took.

    Returns:
        None.

    Raises:
        ValueError: If the command name given on the command line is not
            a supported command.
    """
    if len(sys.argv) > 1:
        parse_function_names(sys.argv[1])
    start = time()
    Fire(Cli)
    print(time() - start)


if __name__ == '__main__':
    try:
        main()
    except (ChunkingError, SearchingError, GenerationError, RecallError) as e:
        format_erros(e)
    except ValidationError as errs:
        format_pydantic_errors(json.loads(errs.json()))
    except Exception as e:
        format_erros(e)
