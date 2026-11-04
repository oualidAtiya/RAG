from transformers import AutoModelForCausalLM, AutoTokenizer
from .models import MinimalSource
import torch

class Generation:
    def __init__(self, model_name="Qwen/Qwen3-0.6B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.context_window = 32768
        self.sources_max_length = 10000
        self.free_context = self.context_window - self.sources_max_length
        self.end_token = self.tokenizer.encode("<|im_end|>")

    def argmax(self, logits: list[float]):
        return max(enumerate(logits), key=lambda x: x[1])[0]

    def encode(self, text: str) -> list[int]:
        tokens_ids = self.tokenizer.encode(text)
        return tokens_ids

    def decode(self, ids: list[int]) -> str:
        decoded_text = self.tokenizer.decode(ids)
        return decoded_text

    def get_logits(self, context: list[int]) -> list[float]:
        tensor_ids = torch.tensor([context], device=self.model.device)

        with torch.no_grad():
             logits = self.model(tensor_ids).logits[0][-1].tolist()
        return logits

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

    def answer(self, query: str, sources: list[MinimalSource]) -> None:
        f_sources = self.format_sources(sources)
        prompt = self.build_prompt(query, f_sources)
        context = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False
        )['input_ids']

        current_context_length = len(context)
        print(current_context_length)
        # while current_context_length < self.free_context:
        #     logits = self.get_logits(context)
        #     next_token_id = self.argmax(logits)
        #     if next_token_id == self.end_token:
        #         break
        #     token = self.decode(next_token_id)
        #     print(token, end="", flush=True)
        #     context.append(next_token_id)
        #     current_context_length += 1
   
if __name__ == "__main__":
    g = Generation()
    g.answer()
