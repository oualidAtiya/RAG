from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import math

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
        tensor_ids = torch.tensor(context, device=self.model.device)          # (seq_len,)

        embedding_table = self.model.model.embed_tokens.weight
        eps = self.model.config.rms_norm_eps
        norm_weight = self.model.model.layers[0].input_layernorm.weight       # (hidden_size,)

        with torch.no_grad():
            vectors = torch.stack([embedding_table[token_id] for token_id in tensor_ids])   # (seq_len, hidden_size)
            hidden_size = vectors.shape[1]

            normed_rows = []
            for vector in vectors:                                            # one token: (hidden_size,)
                mean_square = sum(n * n for n in vector) / hidden_size        # one number
                rms = math.sqrt(mean_square + eps)                            # eps inside the sqrt
                row = torch.stack([n / rms * w for n, w in zip(vector, norm_weight)])   # (hidden_size,)
                normed_rows.append(row)

            normed = torch.stack(normed_rows)                                 # (seq_len, hidden_size)

            reference = self.model.model.layers[0].input_layernorm(vectors)
            print(normed.shape, torch.allclose(normed, reference, atol=1e-5))
            print("max difference:", (normed - reference).abs().max().item())

        return []

    def answer(self, query: str = "Give me a short introduction to large language model.") -> None:
        tokens_ids = self.encode(query)
        context = tokens_ids
        logits = self.get_logits(context)

        # for _ in range(100):
        #     next_token_id = self.argmax(logits)
        #     print(self.decode(next_token_id), end="", flush=True)
        #     context.append(next_token_id)
        

g = Generation()
g.answer()
