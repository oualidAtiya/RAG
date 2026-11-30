from fastapi import FastAPI
from src.searching.lexical_searching import LexicalSearching
from src.generation import Generation

app = FastAPI()

@app.get("/search")
def search(query: str, k: int):
    searcher = LexicalSearching()
    sources = [obj for _, obj in searcher.search(query, k)]
    searcher.save_cache(k)
    return sources

@app.get("/answer")
def answer(query: str, k: int):
        searcher = LexicalSearching()
        sources = [obj for _, obj in searcher.search(query, k)]
        generation = Generation()
        answer = generation.answer(query, sources)
        return {"question": query, "answer": answer}
