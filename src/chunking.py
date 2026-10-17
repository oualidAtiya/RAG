from pathlib import Path

class Chunking:
    def __init__(self, paths: tuple[list[Path]]) -> None:
        self.paths = paths
        self.py_chunks = {}
        self.md_chunks = {}
        self.txt_chunks = {}
        self.__set_chunks(20)

    def read_file(self, path: Path) -> str:
        with open(str(path)) as file:
            content = "".join(file.readlines())
        return content

    def __set_py_chunks(self, max_size: int) -> None:
        chunks = {}
        chunk_id = 0
        for path in self.paths[0]:
            content = self.read_file(path)
            index = 0
            rest_len = len(content[index:])
            while (rest_len > 0):
                if (rest_len < max_size):
                    chunks.update({
                        chunk_id: (path, (index, len(content)), content[index:])
                    })
                    break
                chunks.update({
                    chunk_id: (path, (index, index+max_size), content[index:index+max_size])
                })
                index += max_size
                chunk_id += 1
                rest_len = len(content[index:])
        self.py_chunks = chunks

    def __set_md_chunks(self, max_size: int)  -> None:
        pass

    def __set_txt_chunks(self, max_size: int) -> None:
        pass

    def __set_chunks(self, max_size: int) -> None:
        self.__set_py_chunks(max_size)
        self.__set_md_chunks(max_size)
        self.__set_txt_chunks(max_size)

    def get_chunks(self) -> None:
        return self.py_chunks, self.md_chunks, self.txt_chunks
