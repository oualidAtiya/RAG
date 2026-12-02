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
    for err in errs:
        if (err.get('msg', False)):
            print(
                f"\033[1;96mMessage ({err.get('loc')}): "
                f"{err.get('msg')}\033[0m"
            )


def format_erros(error: Any) -> None:
    print(f"\033[1;31m({error.__class__.__name__}): {error} \033[0m")


def parse_function_names(name: str) -> None:
    valid_functions = {
        "index", "semantic_indexing", "search", "semantic_searching",
        "hybrid_searching", "search_dataset", "search_semantic_dataset",
        "search_hybrid_dataset", "evaluate", "answer", "answer_dataset"
    }
    if name not in valid_functions:
        raise ValueError(f"'{name}' is not a valid funtion name")


def main() -> None:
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
