from pathlib import Path

class Chunk:
    id = 1
    def __init__(self, path: Path, content: str, offest: int) -> None:
        self.id = Chunk.id
        self.file_path =  str(path)
        self.content =  content
        self.first_character_index =  offest
        self.last_character_index =  offest + len(content)
        self.terms = {}
        Chunk.id += 1

    def __repr__(self):
        return f"path: {self.file_path[:5]}... , content: {self.content[:3]}..., indexes: ({self.first_character_index}, {self.last_character_index})"