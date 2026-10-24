MANAGER = uv run python3
OUTPUT = ./data/output/search_results
SIZE = 2000
K = 5
QUESTION = "def vllms class ."

install:
	uv sync

index :
	$(MANAGER) -m src index $(SIZE)

search_dataset_docs:
	$(MANAGER) -m src search_dataset ./datasets_public/public/UnansweredQuestions/dataset_docs_public.json $(K) $(OUTPUT)

search_dataset_code:
	$(MANAGER) -m src search_dataset ./datasets_public/public/UnansweredQuestions/dataset_code_public.json $(K) $(OUTPUT)

search:
	$(MANAGER) -m src search $(QUESTION) $(K)

evaluate_code_search:
	./moulinette-ubuntu evaluate_student_search_results ./data/output/search_results/results.json ./datasets_public/public/AnsweredQuestions/dataset_code_public.json

evaluate_docs_search:
	./moulinette-ubuntu evaluate_student_search_results ./data/output/search_results/results.json ./datasets_public/public/AnsweredQuestions/dataset_docs_public.json

clean:
	@find . -type d -name __pycache__ -exec rm -rf {} +
	@find . -type d -name .mypy_cache -exec rm -rf {} +