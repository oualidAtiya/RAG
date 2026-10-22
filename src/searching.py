import re
from .chunk import Chunk
import heapq
from tqdm import tqdm

class Searching:
    def __init__(self, idfs: dict[str, float], chunks: list[Chunk], index: dict[str, list[int]]) -> None:
        self.idfs = idfs
        self.chunks = chunks
        self.index = index

    def save(self):
        pass

    def search(self, question: str, k: int) -> None:
        heap_chunks = []
        chunks_ids = []
        pattern = re.compile("[a-z0-9]+")
        question_terms = re.findall(pattern, question.lower())
        # this loop for get chunks that's have at least one term
        for term in question_terms:
            # this is get  list of chunks ids that's have this term
            chunks_ids.extend(self.index.get(term, []))
        chunks_ids = set(chunks_ids) # cause may id added twice if a chunk have two diffrent terms so i use set
        for id in tqdm(chunks_ids, desc="Searching", colour="red", unit=" Chunk") :
            score = sum(
                self.idfs.get(term, 0) * self.chunks[id-1].terms.get(term, 0)
                for term in question_terms
            )
            heapq.heappush(heap_chunks, (-score, id))
        return [self.chunks[id] for _, id in heap_chunks[:k]]

