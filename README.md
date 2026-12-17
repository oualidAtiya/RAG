*This project has been created as part of the 42 curriculum by oatiya.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the vLLM codebase. It ingests the repository, splits it into chunks, builds a searchable index, retrieves the most relevant snippets for a question, and generates a grounded answer with `Qwen/Qwen3-0.6B`. Retrieval quality is measured with recall@k.

All five bonuses are implemented: semantic embeddings, hybrid retrieval, incremental indexing, caching, and a local HTTP API.

## Instructions

**Requirements:** Python 3.11 and [uv](https://docs.astral.sh/uv/).

1. Install the dependencies:
   ```bash
   make install        # or: uv sync
   ```
2. Create `data/raw/` and put the vLLM repository inside it. Only `.py`, `.md` and `.txt` files are indexed.
3. Build the index:
   ```bash
   make index          # lexical (BM25) index
   make semantic_indexing   # semantic index, needed only for semantic and hybrid search
   ```

### Makefile commands

The commands below are available through `make`. Four variables can be overridden on the command line, for example `make search QUESTION="what is LoRA?" K=10`.

| Variable | Default | Meaning |
|---|---|---|
| `SIZE` | `2000` | Maximum chunk size in characters |
| `K` | `5` | Number of sources to retrieve |
| `QUESTION` | `what's an llm?` | Query used by the single-query rules |
| `TYPE` | `public` | Dataset set used by the dataset rules (`datasets_public/<TYPE>/...`) |

**Setup and maintenance**

| Rule | Description |
|---|---|
| `install` | Install the dependencies with `uv sync`. |
| `run` | Install the dependencies, then build the lexical index. |
| `debug` | Run the program under Python's debugger (`pdb`). |
| `clean` | Remove `__pycache__` and `.mypy_cache` directories. |
| `lint` | Run `flake8` and `mypy` on `src/`. |
| `serve` | Start the FastAPI server (see [HTTP API](#example-usage)). |

**Indexing**

| Rule | Description |
|---|---|
| `index` | Chunk the files in `data/raw/` and build or update the lexical index. |
| `semantic_indexing` | Chunk the files and build or update the semantic index. |

**Searching**

| Rule | Description |
|---|---|
| `search` | Lexical search for `QUESTION`. |
| `semantic_searching` | Semantic search for `QUESTION`. |
| `hybrid_searching` | Hybrid (lexical + semantic, RRF) search for `QUESTION`. |
| `search_dataset_docs`, `search_dataset_code` | Lexical search over the docs or code questions dataset. |
| `search_dataset_docs_semantic`, `search_dataset_code_semantic` | Semantic search over the docs or code dataset. |
| `search_dataset_docs_hybrid`, `search_dataset_code_hybrid` | Hybrid search over the docs or code dataset. |

The dataset rules read the questions from `datasets_public/<TYPE>/UnansweredQuestions/` and write the results to `data/output/search_results/`.

**Answering and evaluation**

| Rule | Description |
|---|---|
| `answer` | Answer `QUESTION` using the top-`K` lexical sources. |
| `answer_datasets` | Generate answers from the saved search results. Results go to `data/output/search_results_and_answer/`. |
| `my_evaluate_docs`, `my_evaluate_code` | Compute recall@k of the saved search results against the ground-truth docs or code dataset in `datasets_public/<TYPE>/AnsweredQuestions/`. |

`answer_datasets` and the `my_evaluate_*` rules read the saved search results, so run one of the `search_dataset_*` rules first.

## System architecture

```
data/raw/ ──> Chunking ──> chunks.json ──┬──> Lexical index (BM25) ──┐
                                         └──> Semantic index (flat) ─┼──> Searching ──> Generation ──> JSON answer
                                                                     │   (lexical / semantic / hybrid)
                                                          Recall <───┘
```

| Component | Role |
|---|---|
| `chunking.py` | Detects new, modified and deleted files, splits them into chunks, and saves `chunks.json` and `hashes.json` in `data/processed/`. |
| `indexing/` | `indexing.py` is the abstract base class. `lexical_indexing.py` builds the BM25 index. `semantic_indexing.py` builds the embedding index. |
| `searching/` | `searching.py` is the abstract base class. `lexical_searching.py` and `semantic_searching.py` implement the two retrieval modes. `hybrid_searching.py` creates one lexical and one semantic searcher, takes their results, and combines them with RRF. |
| `generation.py` | Builds the context from the retrieved sources and generates the answer with Qwen3-0.6B. |
| `recall.py` | Computes recall@k against a ground-truth dataset. |
| `tokenizer.py`, `stop_words.py` | Text normalization shared by chunking and search. |
| `models.py` | Pydantic data models exchanged between stages. |
| `cli.py`, `__main__.py` | Command-line interface built with Python Fire. |
| `api/main.py` | FastAPI application with the `/search` and `/answer` endpoints. |
| `errors.py` | Custom exceptions. |

**Data flow:** the chunker writes `chunks.json`. The lexical and semantic indexers each check that their own index matches `chunks.json` and update only what is outdated. Each searcher then loads its index, retrieves the top-k sources, and saves the results. Those results are either scored with `evaluate` or passed to the generator to produce answers.

## Chunking strategy

Chunking is recursive: a file is split on a list of separators in priority order, and any piece still larger than the maximum size is split again with the next separator. The last separator is an empty string, which cuts the text into fixed-size pieces. Neighboring pieces are then merged as long as the result stays within the maximum size. Files shorter than the maximum size become a single chunk. There is no overlap.

| File type | Separators (in order) |
|---|---|
| Python | `\nclass`, `\ndef`, `\n\n`, fixed size |
| Markdown | `\n##`, fixed size |
| Text | `\n\n`, fixed size |

- The maximum size is set with `--max_chunk_size` (default 2000, allowed range 200 to 2000), so no chunk can exceed the 2000-character limit.
- Separators are kept at the start of the piece that follows them, so joining the pieces reproduces the original file and the character ranges are exact.
- Each chunk stores its file path, first and last character index, term counts, and length.

## Retrieval method

- **Lexical (BM25):** implemented from scratch. Text is lowercased, tokenized with the pattern `[a-z0-9]+`, and stripped of stop words. The file name is also tokenized and added to each chunk's terms, so a query that mentions a file name can match it.
- **Semantic:** each chunk is embedded and stored in a flat index (vectors saved in JSON). A query is embedded and compared against every vector.
- **Hybrid:** the lexical and semantic rankings are combined with Reciprocal Rank Fusion (RRF) into a single list.
- **Caching:** query results are cached, so repeated queries are answered faster. The cache is cleared whenever the indexed files change.
- **Answer generation:** a query longer than 2000 characters is rejected. The retrieved sources are formatted into the prompt while staying inside the model's context window (32,768 tokens, minus a 5,000 reserve).

## Performance analysis

Recall@k on the public datasets with the lexical BM25 index and a chunk size of 2000:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Threshold (@5) |
|---|---|---|---|---|---|
| Docs (100 questions) | 62.0% | 79.0% | 85.0% | 85.0% | 80% |
| Code (99 questions) | 40.4% | 63.6% | 69.7% | 69.7% | 50% |

Both datasets pass their recall@5 thresholds.

**Indexing time:** about 4 to 5 minutes for the semantic index and about 2 to 8 seconds for the lexical index at chunk size 2000. Subsequent runs are faster because only new or modified files are processed.

**Chunk size:** only 2000 was tested, so the effect of smaller chunks on recall was not measured.

**Answer quality:** Qwen3-0.6B is a very small model, so answers are grounded in the retrieved sources but can be incomplete.

## Design decisions

- **BM25 over TF-IDF:** BM25 adds term-frequency saturation and document-length normalization, which gives better rankings than plain TF-IDF.
- **Separate lexical and semantic indexes:** each index is built independently and checks itself against `chunks.json`, so either one can be rebuilt or updated without the other.
- **Recursive chunking with merging:** splitting on code and heading boundaries keeps related content together, and merging keeps chunks close to the maximum size.
- **File names as search terms:** adding the file name to each chunk's terms helps queries that name a file or module.
- **Content hashing for incremental indexing:** a SHA-256 hash of each file's content detects changes reliably, independent of timestamps.

## Challenges faced

- **Incremental indexing** was the hardest part. It required restructuring the whole indexing pipeline: tracking file hashes, removing the chunks of modified or deleted files, and updating the indexes without a full rebuild.
- **Keeping the indexes consistent:** because the lexical and semantic indexes are separate, one can fall out of sync with `chunks.json` (for example, if a file is deleted and only one index is rebuilt). Each index now validates itself against `chunks.json` and updates only what is outdated.

## Example usage

Each example shows the direct command, followed by its `make` equivalent. The `make` rules use fixed dataset paths (`datasets_public/<TYPE>/...`) and write to `data/output/`, so for custom paths use the direct commands.

**Build the indexes** (the semantic one is only needed for semantic and hybrid search)

```bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src semantic_indexing --max_chunk_size 2000

# make equivalents
make index SIZE=2000
make semantic_indexing SIZE=2000
```

**Single query**

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
uv run python -m src semantic_searching "How to configure the OpenAI server?" --k 5
uv run python -m src hybrid_searching "How to configure the OpenAI server?" --k 5

# make equivalents
make search QUESTION="How to configure the OpenAI server?" K=5
make semantic_searching QUESTION="How to configure the OpenAI server?" K=5
make hybrid_searching QUESTION="How to configure the OpenAI server?" K=5
```

**Search a whole dataset**

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# semantic and hybrid variants
uv run python -m src search_semantic_dataset --dataset_path <path> --k 10 --save_directory <dir>
uv run python -m src search_hybrid_dataset --dataset_path <path> --k 10 --save_directory <dir>

# make equivalents (docs questions; use the _code rules for code questions)
make search_dataset_docs K=10
make search_dataset_docs_semantic K=10
make search_dataset_docs_hybrid K=10
```

**Evaluate recall@k**

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# make equivalents
make my_evaluate_docs
make my_evaluate_code
```

**Answer a single question**

```bash
uv run python -m src answer "How to configure the OpenAI server?" --k 5

# make equivalent
make answer QUESTION="How to configure the OpenAI server?" K=5
```

**Answer a whole dataset**

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

# make equivalent (reads the saved search results, so run a search_dataset_* rule first)
make answer_datasets
```

**HTTP API** (lexical search only):

```bash
uv run fastapi dev --entrypoint src.api.main:app

# make equivalent
make serve
```

```bash
curl "http://127.0.0.1:8000/search?query=How%20to%20configure%20the%20OpenAI%20server&k=5"
curl "http://127.0.0.1:8000/answer?query=How%20to%20configure%20the%20OpenAI%20server&k=5"
```

- `GET /search?query=<text>&k=<int>` returns a list of sources (`file_path`, `first_character_index`, `last_character_index`).
- `GET /answer?query=<text>&k=<int>` returns `{"question": ..., "answer": ...}`.

## Resources

**References**
- [Hugging Face Transformers pipeline tutorial](https://huggingface.co/docs/transformers/en/pipeline_tutorial)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [uv](https://docs.astral.sh/uv/), [Python Fire](https://github.com/google/python-fire), [pydantic](https://docs.pydantic.dev), [FastAPI](https://fastapi.tiangolo.com)
- [Understanding recursive chunking in RAG (Medium)](https://medium.com/@nihalgupta65/understanding-recursive-chunking-in-rag-how-it-works-when-it-fails-and-how-to-think-about-it-489ce043b235)

**Use of AI**

AI was used to generate docstrings, to help write this README, and to explain concepts along the way.