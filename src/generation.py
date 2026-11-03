from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class Generation:
    def __init__(self, model_name="Qwen/Qwen3-0.6B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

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
        generated_ids = self.model(tensor_ids).logits[0][-1].tolist()
        return generated_ids

    def answer(self, query: str = "Give me a short introduction to large language model.") -> None:
        tokens_ids = self.encode(query)
        context = tokens_ids

        for _ in range(100):
            logits = self.get_logits(context)
            next_token_id = self.argmax(logits)
            print(self.decode(next_token_id), end="", flush=True)
            context.append(next_token_id)
        

g = Generation()
g.answer()
