"""Answer generation from retrieved sources using a language model.

This module provides a generator that builds a prompt from a question and
its retrieved sources, runs a text-generation model on it, and returns the
answer. It can also generate answers for every question in a saved file of
search results and save them to disk.
"""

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
    """Answer generator that uses a language model over retrieved sources.

    Loads a text-generation pipeline and its tokenizer, and limits the
    amount of source text placed in the prompt so that it fits inside the
    model's context window.

    Attributes:
        pipeline: The text-generation pipeline used to produce answers.
        tokenizer: The tokenizer matching the model, used to count tokens
            and to apply the chat template.
        context_window: The maximum number of tokens the model can handle.
        sources_max_length: The maximum number of tokens allowed for the
            sources in the prompt, leaving room for the rest of the prompt
            and the answer.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B") -> None:
        """Initialize the generator and load the model and tokenizer.

        Args:
            model_name: The name of the model to load. Defaults to
                "Qwen/Qwen3-0.6B".
        """
        self.pipeline = pipeline(
            task="text-generation", model=model_name,
            return_full_text=False
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.context_window = 32768
        self.sources_max_length = self.context_window - 5000

    def read_file(self, path: str) -> str:
        """Read the content of a file as UTF-8 text.

        Args:
            path: The path of the file to read.

        Returns:
            The full content of the file.
        """
        with open(path, encoding="utf-8") as file:
            content = file.read()
        return content

    def format_sources(self, sources: list[MinimalSource]) -> str:
        """Turn a list of sources into a single text block for the prompt.

        For each source, reads the text between its first and last
        character indices from its file. Sources whose files cannot be
        read are skipped with a printed message. Sources are added in order
        until adding the next one would reach the token limit for sources,
        at which point the remaining sources are dropped. Each kept source
        is stripped and wrapped in a numbered tag.

        Args:
            sources: The sources to include, in order of relevance.

        Returns:
            A single string containing the numbered, tagged text of every
            kept source.
        """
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
        """Build the chat messages sent to the model.

        Creates a system message instructing the model to answer using only
        the provided sources, to reply with a fixed sentence when the
        sources do not contain the answer, and to keep answers short. Then
        creates a user message holding the sources and the question.

        Args:
            query: The question to answer.
            sources: The formatted text of the sources, as produced by
                format_sources.

        Returns:
            A list of two message dictionaries, each with the keys "role"
            and "content": the system message followed by the user
            message.
        """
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
        """Save the generated answers to a JSON file.

        Creates the target directory if needed, writes the results to
        answer_results.json inside it, and prints a colored confirmation
        message to the console.

        Args:
            results: The search results together with their generated
                answers.
            save_directory: The directory in which to write
                answer_results.json.

        Returns:
            None.
        """
        path = Path(save_directory)
        path.mkdir(exist_ok=True, parents=True)
        with open(path / "answer_results.json", mode="w") as file:
            dump(results.model_dump(), file, indent=4)
        print("\033[1;32mSaved student_search_results_answers to "
              f"{save_directory}\033[0m")

    def answer(self, query: str, sources: list[MinimalSource]) -> str:
        """Generate an answer to a question based on its sources.

        Rejects questions longer than 2000 characters. Otherwise, formats
        the sources, builds the prompt, applies the model's chat template
        with thinking disabled, and generates up to 800 new tokens.

        Args:
            query: The question to answer.
            sources: The sources to use as context, in order of relevance.

        Returns:
            The text generated by the model, without the prompt.

        Raises:
            GenerationError: If the query is longer than 2000 characters.
        """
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
        """Generate answers for every question in saved search results.

        Reads and validates the search results file, then generates an
        answer for each question using its retrieved sources. Progress is
        displayed with a progress bar.

        Args:
            results_path: The path of the JSON file holding the saved
                search results.

        Returns:
            A StudentSearchResultsAndAnswer object holding each question,
            its retrieved sources and its generated answer, together with
            the value of k from the search results.

        Raises:
            GenerationError: If the file cannot be read, is not valid
                JSON, or its content is not a dictionary.
        """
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
