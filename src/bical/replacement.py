from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Protocol

from .srl import SRLBackend, structural_signature
from .text import replace_spans, rouge_n_recall
from .types import Argument, ControlResult


class LossBackend(Protocol):
    def loss(self, text: str) -> float: ...


@dataclass(frozen=True)
class ReplacementEntity:
    text: str
    entity_type: str
    frequency_per_million: float
    roles: tuple[str, ...] = ()


class ControlBuilder:
    def __init__(
        self,
        srl: SRLBackend,
        background_lm: LossBackend,
        vocabulary: list[ReplacementEntity],
        frequency_low: float = 500.0,
        frequency_high: float = 5000.0,
        rouge_threshold: float = 0.30,
        loss_tolerance: float = 0.20,
        max_attempts: int = 20,
        seed: int = 0,
    ) -> None:
        self.srl = srl
        self.background_lm = background_lm
        self.vocabulary = vocabulary
        self.frequency_low = frequency_low
        self.frequency_high = frequency_high
        self.rouge_threshold = rouge_threshold
        self.loss_tolerance = loss_tolerance
        self.max_attempts = max_attempts
        self.random = random.Random(seed)

    def build(self, text: str) -> ControlResult:
        source_frames = self.srl.frames(text)
        source_signature = structural_signature(text, source_frames)
        replaceable = [
            argument
            for frame in source_frames
            for argument in frame.arguments
            if argument.role in {"ARG0", "ARG1", "ARG2", "ARGM-TMP", "ARGM-LOC"}
        ]
        if not source_signature or not replaceable:
            return ControlResult(None, False, 0, "no_replaceable_structure")

        source_loss = self.background_lm.loss(text)
        for attempt in range(1, self.max_attempts + 1):
            replacements = []
            valid = True
            for argument in replaceable:
                candidate = self._sample(argument)
                if candidate is None:
                    valid = False
                    break
                replacements.append((argument.start, argument.end, candidate.text))
            if not valid:
                return ControlResult(None, False, attempt, "replacement_pool_empty")

            control = replace_spans(text, replacements)
            if rouge_n_recall(text, control, n=2) >= self.rouge_threshold:
                continue
            control_frames = self.srl.frames(control)
            if structural_signature(control, control_frames) != source_signature:
                continue
            control_loss = self.background_lm.loss(control)
            normalized_gap = abs(control_loss - source_loss) / max(1.0, abs(source_loss))
            if normalized_gap > self.loss_tolerance:
                continue
            return ControlResult(control, True, attempt, "accepted")
        return ControlResult(None, False, self.max_attempts, "constraints_not_met")

    def _sample(self, argument: Argument) -> ReplacementEntity | None:
        options = [
            item
            for item in self.vocabulary
            if item.entity_type == argument.entity_type
            and item.text.lower() != argument.text.lower()
            and self.frequency_low <= item.frequency_per_million <= self.frequency_high
            and (not item.roles or argument.role in item.roles)
        ]
        return self.random.choice(options) if options else None
