MANAGER = uv run
SEARCH_OUTPUT = ./data/output/search_results
ANSWER_OUTPUT = ./data/output/search_results_and_answer
SIZE = 2000
K = 5
QUESTION = what's an llm?
TYPE = public

run: install index

install:
	uv sync

serve:
	$(MANAGER) fastapi dev --entrypoint src.api.main:app

debug:
	$(MANAGER) -m pdb -m src 

index:
	$(MANAGER) -m src index $(SIZE)
semantic_indexing:
	$(MANAGER) -m src semantic_indexing $(SIZE)

search:
	$(MANAGER) -m src search "$(QUESTION)" $(K)
search_dataset_docs:
	$(MANAGER) -m src search_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_docs_$(TYPE).json $(K) $(SEARCH_OUTPUT)
search_dataset_code:
	$(MANAGER) -m src search_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_code_$(TYPE).json $(K) $(SEARCH_OUTPUT)

semantic_searching:
	$(MANAGER) -m src semantic_searching "$(QUESTION)" $(K)
search_dataset_code_semantic:
	$(MANAGER) -m src search_semantic_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_code_$(TYPE).json $(K) $(SEARCH_OUTPUT)
search_dataset_docs_semantic:
	$(MANAGER) -m src search_semantic_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_docs_$(TYPE).json $(K) $(SEARCH_OUTPUT)

hybrid_searching:
	$(MANAGER) -m src hybrid_searching "$(QUESTION)" $(K)
search_dataset_code_hybrid:
	$(MANAGER) -m src search_hybrid_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_code_$(TYPE).json $(K) $(SEARCH_OUTPUT)
search_dataset_docs_hybrid:
	$(MANAGER) -m src search_hybrid_dataset ./datasets_public/$(TYPE)/UnansweredQuestions/dataset_docs_$(TYPE).json $(K) $(SEARCH_OUTPUT)

answer:
	$(MANAGER) -m src answer "$(QUESTION)" $(K)
answer_datasets:
	$(MANAGER) -m src answer_dataset $(SEARCH_OUTPUT)/search_results.json  $(ANSWER_OUTPUT)
	
my_evaluate_code: search_dataset_code
	$(MANAGER) -m src evaluate $(SEARCH_OUTPUT)/search_results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_code_$(TYPE).json
my_evaluate_docs: search_dataset_docs
	$(MANAGER) -m src evaluate $(SEARCH_OUTPUT)/search_results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_docs_$(TYPE).json

evaluate_code_search:
	./moulinette-ubuntu evaluate_student_search_results $(SEARCH_OUTPUT)/search_results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_code_$(TYPE).json
evaluate_docs_search:
	./moulinette-ubuntu evaluate_student_search_results $(SEARCH_OUTPUT)/search_results.json ./datasets_public/$(TYPE)/AnsweredQuestions/dataset_docs_$(TYPE).json

clean:
	@find . -type d -name __pycache__ -exec rm -rf {} +
	@find . -type d -name .mypy_cache -exec rm -rf {} +

lint: 
	$(MANAGER) flake8 src/.
	$(MANAGER) mypy src/. --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
