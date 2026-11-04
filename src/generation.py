from transformers import AutoModelForCausalLM, AutoTokenizer
from .models import MinimalSource
import torch

class Generation:
    def __init__(self, model_name="Qwen/Qwen3-0.6B"):
        ...
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # self.model = AutoModelForCausalLM.from_pretrained(model_name)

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
        for source in sources:
            f_index = source.first_character_index
            l_index = source.last_character_index
            content = self.read_file(source.file_path)[f_index:l_index]
            contents.append(content)

        formated = [
            f"source {i}: {{\n{content.strip()}\n}}\n" for i, content in enumerate(contents, 1)
        ]
        return formated

    def answer(self, query: str, k: int, sources: list[MinimalSource]) -> None:
        formated_content = "".join(self.format_sources(sources))
        print(formated_content)
        # messages = [
        #     {"role": "user", "content": query},
        # ]
        # context = self.tokenizer.apply_chat_template(
        #     messages,
        #     tokenize=True,
        #     add_generation_prompt=True,
        #     enable_thinking=False
        # )['input_ids']

        # for _ in range(200):
        #     logits = self.get_logits(context)
        #     next_token_id = self.argmax(logits)
        #     token = self.decode(next_token_id)
        #     if token == "<|im_end|>":
        #         break
        #     print(token, end="", flush=True)
        #     context.append(next_token_id)
   
if __name__ == "__main__":
    g = Generation()
    g.answer()
