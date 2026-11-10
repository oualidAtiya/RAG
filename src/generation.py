from transformers import AutoTokenizer, pipeline
from .models import MinimalSource, MinimalAnswer


class Generation:
    def __init__(self, model_name="Qwen/Qwen3-0.6B"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.context_window = 32768
        self.sources_max_length = 10000
        self.free_context = self.context_window - self.sources_max_length


    def read_file(self, path: str) -> str:
        with open(path, encoding="utf-8") as file:
            content = file.read()
        return content

    def format_sources(self, sources: list[MinimalSource]):
        contents = []
        current_context = 0
        for source in sources:
            f_index = source.first_character_index
            l_index = source.last_character_index
            content = self.read_file(source.file_path)[f_index:l_index]
            contents.append(content)
            current_context += len(self.tokenizer.encode(content))
            if current_context > self.sources_max_length:
                break

        formated = [
            f"<source id={i}>\n{content.strip()}\n</sources>\n"
            for i, content in enumerate(contents, 1)
        ]
        return "".join(formated)

    def build_prompt(self, query: str, sources: str) -> str:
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
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        return messages

    def answer(self, query: str, sources: list[MinimalSource]) -> MinimalAnswer:
        f_sources = self.format_sources(sources)
        prompt = self.build_prompt(query, f_sources)
        context = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )
        pipe = pipeline(task="text-generation", model=self.model_name, return_full_text=False)
        results = pipe(context)[0]['generated_text']
        return MinimalAnswer(question_id="default", question=query, retrieved_sources=sources, answer=results)
   
if __name__ == "__main__":
    g = Generation()
    g.answer()
