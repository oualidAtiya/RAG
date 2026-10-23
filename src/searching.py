import re
import json
import heapq
from tqdm import tqdm

class Searching:
    def __init__(self) -> None:
        self.idfs = json.load(open("data/processed/idfs.json", mode='r'))
        self.chunks = json.load(open("data/processed/chunks.json", mode='r'))
        self.df = json.load(open("data/processed/df.json", mode='r'))

    def save(self):
        pass

    def search(self, question: str, k: int) -> None:
        heap_chunks = []
        chunks_ids = []
        pattern = re.compile("[a-z0-9]+")
        question_terms = re.findall(pattern, question.lower())
        for term in question_terms:
            chunks_ids.extend(self.df.get(term, []))
        chunks_ids = set(chunks_ids) # cause may id added twice if a chunk have two diffrent terms so i use set
        for id in tqdm(chunks_ids, desc="Searching", colour="red", unit=" Chunk") :
            score = sum(
                self.idfs.get(term, 0) * self.chunks[id]["terms"].get(term, 0)
                for term in question_terms
            )
            heapq.heappush(heap_chunks, (-score, id))
        return [self.chunks[id] for _, id in heap_chunks[:k]]

