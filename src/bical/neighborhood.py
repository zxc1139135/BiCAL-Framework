from __future__ import annotations

import random
import re
from typing import Protocol


class NeighborhoodBackend(Protocol):
    def generate(self, text: str, count: int) -> list[str]: ...


class LexicalNeighborhood:
    def __init__(self, replacements: dict[str, list[str]], seed: int = 0) -> None:
        self.replacements = {key.lower(): value for key, value in replacements.items()}
        self.random = random.Random(seed)

    def generate(self, text: str, count: int) -> list[str]:
        words = re.findall(r"\w+|[^\w\s]", text)
        candidates = [index for index, word in enumerate(words) if word.lower() in self.replacements]
        if not candidates:
            return [text for _ in range(count)]
        output = []
        for _ in range(count):
            local = list(words)
            index = self.random.choice(candidates)
            options = self.replacements[local[index].lower()]
            local[index] = self.random.choice(options)
            output.append(_join_tokens(local))
        return output


class MaskedLMNeighborhood:
    def __init__(self, model_id: str, device: int = -1, seed: int = 0) -> None:
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError("Install transformers to use the masked-LM neighborhood backend.") from exc
        self.fill_mask = pipeline("fill-mask", model=model_id, device=device)
        self.random = random.Random(seed)

    def generate(self, text: str, count: int) -> list[str]:
        tokens = text.split()
        candidates = [i for i, token in enumerate(tokens) if token.isalpha()]
        if not candidates:
            return [text for _ in range(count)]
        output = []
        mask_token = self.fill_mask.tokenizer.mask_token
        for _ in range(count):
            index = self.random.choice(candidates)
            masked = list(tokens)
            masked[index] = mask_token
            predictions = self.fill_mask(" ".join(masked), top_k=5)
            replacement = next(
                (item["token_str"].strip() for item in predictions if item["token_str"].strip().lower() != tokens[index].lower()),
                tokens[index],
            )
            masked[index] = replacement
            output.append(" ".join(masked))
        return output


def _join_tokens(tokens: list[str]) -> str:
    text = " ".join(tokens)
    return re.sub(r"\s+([,.;:!?])", r"\1", text)
