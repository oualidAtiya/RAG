"""FastAPI application exposing lexical search and answer generation endpoints.

This module defines a small HTTP API with two routes: one that returns the
most relevant sources for a query using lexical search, and one that
generates an answer to a query based on those retrieved sources.
"""

from fastapi import FastAPI
from src.searching.lexical_searching import LexicalSearching
from src.generation import Generation

app = FastAPI()


@app.get("/search")
def search(query: str, k: int) -> list[dict]:
    """Retrieve the top-k sources matching a query using lexical search.

    Runs a lexical search over the indexed sources, persists the searcher's
    cache after the search, and returns the matching sources serialized as
    dictionaries.

    Args:
        query: The search query text.
        k: The number of top-ranked sources to retrieve.

    Returns:
        A list of dictionaries, one per retrieved source, in ranked order.
        Each dictionary is the source object's serialized form.
    """
    if k < 0:
        return [{"k": f" '{k}' should be no negative integer"}]
    searcher = LexicalSearching()
    sources = [obj for _, obj in searcher.search(query, k)]
    searcher.save_cache()
    return [source.model_dump() for source in sources]


@app.get("/answer")
def answer(query: str, k: int) -> dict[str, str]:
    """Generate an answer to a query based on the top-k retrieved sources.

    Retrieves the top-k sources for the query using lexical search, then
    passes the query and those sources to the generation component to
    produce an answer.

    Args:
        query: The question to answer.
        k: The number of top-ranked sources to use as context for the answer.

    Returns:
        A dictionary with two keys: "question", containing the original
        query, and "answer", containing the generated answer text.
    """
    if k < 0:
        return {"k": f" '{k}' should be no negative integer"}

    searcher = LexicalSearching()
    sources = [obj for _, obj in searcher.search(query, k)]
    searcher.save_cache()
    generation = Generation()
    answer = generation.answer(query, sources)
    return {"question": query, "answer": answer}
