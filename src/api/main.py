from fastapi import FastAPI
from src.searching.lexical_searching import LexicalSearching
from src.generation import Generation

app = FastAPI()


@app.get("/search")
def search(query: str, k: int) -> list[dict]:
    searcher = LexicalSearching()
    sources = [obj for _, obj in searcher.search(query, k)]
    searcher.save_cache(k)
    return [source.model_dump() for source in sources]


@app.get("/answer")
def answer(query: str, k: int) -> dict[str, str]:
    searcher = LexicalSearching()
    sources = [obj for _, obj in searcher.search(query, k)]
    generation = Generation()
    answer = generation.answer(query, sources)
    return {"question": query, "answer": answer}
