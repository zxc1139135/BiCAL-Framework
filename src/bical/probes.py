from __future__ import annotations

from collections.abc import Sequence

from .types import Frame, Proposition


def extract_propositions(text: str, frames: Sequence[Frame], limit: int = 5) -> list[Proposition]:
    propositions = []
    for frame in frames:
        subject = next((arg.text for arg in frame.arguments if arg.role == "ARG0"), "the subject")
        object_text = next((arg.text for arg in frame.arguments if arg.role in {"ARG1", "ARG2"}), "the statement")
        propositions.append(Proposition(subject, frame.predicate, object_text, text))
        if len(propositions) >= limit:
            break
    return propositions


def paired_queries(proposition: Proposition) -> tuple[str, str]:
    base = (
        f"Context: {proposition.context}\n"
        f"Question: Is it true that {proposition.subject} {proposition.predicate} {proposition.object_text}?\n"
        "Answer with Yes or No.\nAnswer:"
    )
    negative = (
        f"Context: {proposition.context}\n"
        f"Question: Is it true that {proposition.subject} does not {proposition.predicate} {proposition.object_text}?\n"
        "Answer with Yes or No.\nAnswer:"
    )
    return base, negative
