from __future__ import annotations

from typing import Any

import torch


class HFCausalLMScorer:
    def __init__(self, model: Any, tokenizer: Any, max_length: int = 128) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = next(model.parameters()).device

    @classmethod
    def from_pretrained(cls, model_id: str, revision: str | None = None, dtype: str = "auto", device_map: str | None = "auto", max_length: int = 128):
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install transformers before loading a model.") from exc
        torch_dtype: Any = dtype
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=True)
        return cls(model, tokenizer, max_length=max_length)

    @torch.inference_mode()
    def loss(self, text: str) -> float:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = encoded["input_ids"].to(self.device)
        if input_ids.shape[1] < 2:
            raise ValueError("The text must contain at least two tokens.")
        logits = self.model(input_ids=input_ids, use_cache=False).logits[:, :-1].float()
        labels = input_ids[:, 1:]
        log_probs = torch.log_softmax(logits, dim=-1)
        observed = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        return float(-observed.mean().cpu())

    @torch.inference_mode()
    def continuation_log_probability(self, prompt: str, answer: str) -> float:
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        answer_ids = self.tokenizer(answer, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        if answer_ids.numel() == 0:
            raise ValueError("answer must produce at least one token.")
        input_ids = torch.cat([prompt_ids, answer_ids], dim=1)
        logits = self.model(input_ids=input_ids, use_cache=False).logits.float()
        start = prompt_ids.shape[1] - 1
        answer_logits = logits[:, start : start + answer_ids.shape[1]]
        log_probs = torch.log_softmax(answer_logits, dim=-1)
        observed = log_probs.gather(-1, answer_ids.unsqueeze(-1)).squeeze(-1)
        return float(observed.sum().cpu())
