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

install(show_locals=True)


def format_errors(errs: dict) -> None:
    for err in errs:
        if (err.get('msg', False)):
            print(
                f"\033[1;96mMessage ({err.get('loc')}): "
                f"{err.get('msg')}\033[0m"
            )


def main() -> None:
    start = time()
    Fire(Cli)
    print(time() - start)


if __name__ == '__main__':
    try:
        main()
    except (ChunkingError, SearchingError, GenerationError, RecallError) as e:
        print(e)
    except ValidationError as errs:
        format_errors(json.loads(errs.json()))
