from fire import Fire
from .cli import Cli
from time import time


def main() -> None:
    start = time()
    Fire(Cli)
    print(time() - start)

if __name__ == '__main__':
    main()
