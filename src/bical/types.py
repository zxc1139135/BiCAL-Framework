from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Argument:
    text: str
    role: str
    entity_type: str
    start: int
    end: int


@dataclass(frozen=True)
class Frame:
    predicate: str
    predicate_index: int
    arguments: tuple[Argument, ...]
    negated: bool = False


@dataclass(frozen=True)
class Proposition:
    subject: str
    predicate: str
    object_text: str
    context: str


@dataclass(frozen=True)
class ControlResult:
    text: str | None
    accepted: bool
    attempts: int
    reason: str
