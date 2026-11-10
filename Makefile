MANAGER = uv run python3
OUTPUT = ./data/output/search_results
SIZE = 2000
K = 5
QUESTION = "def vllms class ."
TYPE = public

run : install index

install:
	uv sync

debug:
	$(MANAGER) -m pdb -m src 

index:
	$(MANAGER) -m src index $(SIZE)

search:
	$(MANAGER) -m src search $(QUESTION) $(K)
search_dataset_docs:
	$(MANAGER) -m src search_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_docs_$(TYPE).json $(K) $(OUTPUT)
search_dataset_code:
	$(MANAGER) -m src search_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_code_$(TYPE).json $(K) $(OUTPUT)

answer:
	$(MANAGER) -m src answer $(QUESTION) $(K)

my_evaluate_code: search_dataset_code
	$(MANAGER)  -m src evaluate ./data/output/search_results/results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_code_$(TYPE).json
my_evaluate_docs: search_dataset_docs
	$(MANAGER)  -m src evaluate ./data/output/search_results/results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_docs_$(TYPE).json

evaluate_code_search:
	./moulinette-ubuntu evaluate_student_search_results ./data/output/search_results/results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_code_$(TYPE).json
evaluate_docs_search:
	./moulinette-ubuntu evaluate_student_search_results ./data/output/search_results/results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_docs_$(TYPE).json

clean:
	@find . -type d -name __pycache__ -exec rm -rf {} +
	@find . -type d -name .mypy_cache -exec rm -rf {} +