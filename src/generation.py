from transformers import AutoTokenizer, pipeline
from .errors import GenerationError
from .models import (
    MinimalSource, MinimalAnswer,
    StudentSearchResults, StudentSearchResultsAndAnswer
)
from json import JSONDecodeError, loads, dump
from pathlib import Path
from tqdm import tqdm


class Generation:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        self.pipeline = pipeline(
            task="text-generation", model=model_name,
            return_full_text=False
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.context_window = 32768
        self.sources_max_length = self.context_window - 5000

    def read_file(self, path: str) -> str:
        with open(path, encoding="utf-8") as file:
            content = file.read()
        return content

    def format_sources(self, sources: list[MinimalSource]) -> str:
        contents = []
        current_context = 0
        for source in sources:
            f_index = source.first_character_index
            l_index = source.last_character_index
            try:
                content = self.read_file(source.file_path)[f_index:l_index]
            except (FileNotFoundError, PermissionError, IsADirectoryError):
                print(f"file error at '{source.file_path}' will be ignored")
                continue
            content_tokens = len(self.tokenizer.encode(content))
            if self.sources_max_length <= current_context + content_tokens:
                break
            contents.append(content)
            current_context += content_tokens

        formated = [
            f"<source id={i}>\n{content.strip()}\n</sources>\n"
            for i, content in enumerate(contents, 1)
        ]
        return "".join(formated)

    def build_prompt(self, query: str, sources: str) -> list[dict[str, str]]:
        system_prompt = (
            "You are a precise assistant that answers questions\n"
            "using ONLY the provided sources.\n"
            "Rules:\n"
            "1. Use only information found in the sources.\n"
            "No outside knowledge, no guessing.\n"
            "2. If the sources do not contain the answer, reply exactly: "
            "\"I cannot answer this based on the data I have.\"\n"
            "3. Keep the answer short and direct.\n"
        )
        prompt = f"Sources:\n{sources}\n\nQuestion: {query}"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

    def save(
            self,
            results: StudentSearchResultsAndAnswer,
            save_directory: str
            ) -> None:
        path = Path(save_directory)
        path.mkdir(exist_ok=True, parents=True)
        with open(path / "answer_results.json", mode="w") as file:
            dump(results.model_dump(), file, indent=4)
        print("\033[1;32mSaved student_search_results_answers to "
              f"{save_directory}\033[0m")

    def answer(self, query: str, sources: list[MinimalSource]) -> str:
        if len(query) > 2000:
            raise GenerationError(
                "according to context window limit this query is too long.")

        f_sources = self.format_sources(sources)
        prompt = self.build_prompt(query, f_sources)
        context = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        results = self.pipeline(
            str(context), max_new_tokens=800
        )[0]['generated_text']
        return results

    def answer_datasets(
            self, results_path: str
                       ) -> StudentSearchResultsAndAnswer:
        try:
            data = self.read_file(results_path)
            json_data = loads(data)
            if not isinstance(json_data, dict):
                raise GenerationError(f'{results_path} should be a dict')
            search_results = StudentSearchResults(**json_data)
        except (FileNotFoundError, PermissionError, IsADirectoryError):
            raise GenerationError(f"file error '{results_path}'.")
        except JSONDecodeError:
            raise GenerationError(f'{results_path} not valid json')

        questions = search_results.search_results
        minimal_answer_results = []
        for query in tqdm(questions, colour="#F52776", unit=" Question"):
            answer = self.answer(query.question, query.retrieved_sources)
            minimal_answer_results.append(MinimalAnswer(
                question_id=query.question_id,
                question=query.question,
                retrieved_sources=query.retrieved_sources,
                answer=answer
            ))
        return StudentSearchResultsAndAnswer(
            search_results=minimal_answer_results,
            k=search_results.k
        )
