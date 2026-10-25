from fire import Fire
from .cli import Cli
from time import time
from .errors import *
from pydantic import ValidationError
import json

def format_errors(errs: dict) -> None:
    for err in errs:
        if (err.get('msg', False)):
            print(f"\033[1;96mMessage ({err.get('loc')}): {err.get('msg')}\033[0m")
        # if (err.get('type', False)):
        #     print(f"\033[1;92mError Type: {err.get('type')}")
        # print("\033[93m--" * 30)

def main() -> None:
    start = time()
    Fire(Cli)
    print(time() - start)

if __name__ == '__main__':
    try:
        main()
    except (ChunkingError, SearchingError) as e:
        print(e)
    except ValidationError as errs:
        format_errors(json.loads(errs.json()))
