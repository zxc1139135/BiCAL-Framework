from __future__ import annotations

import json
import re
import shlex
import subprocess
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

from .types import Argument, Frame


class SRLBackend(Protocol):
    def frames(self, text: str) -> list[Frame]: ...


class RuleBasedSRL:
    _verb = re.compile(
        r"\b(is|are|was|were|has|have|had|causes?|uses?|contains?|supports?|affects?|improves?|reduces?)\b",
        re.I,
    )

    def frames(self, text: str) -> list[Frame]:
        match = self._verb.search(text)
        if match is None:
            return []
        subject = text[: match.start()].strip(" ,.;:")
        object_text = text[match.end() :].strip(" ,.;:")
        arguments = []
        if subject:
            arguments.append(
                Argument(subject, "ARG0", "ENTITY", text.find(subject), text.find(subject) + len(subject))
            )
        if object_text:
            start = text.find(object_text, match.end())
            arguments.append(Argument(object_text, "ARG1", "ENTITY", start, start + len(object_text)))
        return [
            Frame(
                match.group(0).lower(),
                match.start(),
                tuple(arguments),
                negated=" not " in text.lower(),
            )
        ]


class AllenNLPSRL:
    def __init__(self, archive_path: str) -> None:
        try:
            from allennlp.predictors.predictor import Predictor
            import allennlp_models.structured_prediction  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Install the SRL dependencies in a compatible environment.") from exc
        self.predictor = Predictor.from_path(archive_path)

    def frames(self, text: str) -> list[Frame]:
        result = self.predictor.predict(sentence=text)
        words: Sequence[str] = result.get("words", [])
        offsets = _word_offsets(text, words)
        frames = []
        for verb in result.get("verbs", []):
            tags = verb.get("tags", [])
            predicate_index = next((i for i, tag in enumerate(tags) if tag == "B-V"), -1)
            if predicate_index < 0:
                continue
            arguments = []
            for role, start, end in _bio_spans(tags):
                if role == "V":
                    continue
                char_start = offsets[start][0]
                char_end = offsets[end - 1][1]
                arguments.append(
                    Argument(
                        text=text[char_start:char_end],
                        role=role,
                        entity_type=_coarse_type(role),
                        start=char_start,
                        end=char_end,
                    )
                )
            frames.append(
                Frame(
                    predicate=words[predicate_index].lower(),
                    predicate_index=offsets[predicate_index][0],
                    arguments=tuple(arguments),
                    negated=any(tag.endswith("ARGM-NEG") for tag in tags),
                )
            )
        return frames


class SubprocessSRL:
    def __init__(self, command: str | Sequence[str]) -> None:
        argv = shlex.split(command) if isinstance(command, str) else list(command)
        if not argv:
            raise ValueError("SRL worker command must not be empty")
        self.process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
        )
        if self.process.stdin is None or self.process.stdout is None:
            raise RuntimeError("Could not open the SRL worker pipes")

    def frames(self, text: str) -> list[Frame]:
        if self.process.poll() is not None:
            raise RuntimeError(f"SRL worker exited with code {self.process.returncode}")
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self.process.stdin.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("SRL worker closed its output stream")
        payload = json.loads(line)
        if "error" in payload:
            raise RuntimeError(f"SRL worker error: {payload['error']}")
        return [frame_from_mapping(item) for item in payload.get("frames", [])]

    def close(self) -> None:
        if self.process.poll() is None:
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)

    def __enter__(self) -> "SubprocessSRL":
        return self

    def __exit__(self, _exc_type: object, _exc: object, _traceback: object) -> None:
        self.close()


def frame_to_mapping(frame: Frame) -> dict[str, Any]:
    return {
        "predicate": frame.predicate,
        "predicate_index": frame.predicate_index,
        "negated": frame.negated,
        "arguments": [
            {
                "text": argument.text,
                "role": argument.role,
                "entity_type": argument.entity_type,
                "start": argument.start,
                "end": argument.end,
            }
            for argument in frame.arguments
        ],
    }


def frame_from_mapping(raw: dict[str, Any]) -> Frame:
    arguments = tuple(
        Argument(
            text=str(item["text"]),
            role=str(item["role"]),
            entity_type=str(item["entity_type"]),
            start=int(item["start"]),
            end=int(item["end"]),
        )
        for item in raw.get("arguments", [])
    )
    return Frame(
        predicate=str(raw["predicate"]),
        predicate_index=int(raw["predicate_index"]),
        arguments=arguments,
        negated=bool(raw.get("negated", False)),
    )


def _bio_spans(tags: Sequence[str]) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    index = 0
    while index < len(tags):
        tag = tags[index]
        if not tag.startswith("B-"):
            index += 1
            continue
        role = tag[2:]
        end = index + 1
        while end < len(tags) and tags[end] == f"I-{role}":
            end += 1
        spans.append((role, index, end))
        index = end
    return spans


def _word_offsets(text: str, words: Sequence[str]) -> list[tuple[int, int]]:
    offsets = []
    cursor = 0
    lowered = text.lower()
    for word in words:
        start = lowered.find(word.lower(), cursor)
        if start < 0:
            start = cursor
        end = start + len(word)
        offsets.append((start, end))
        cursor = end
    return offsets


def _coarse_type(role: str) -> str:
    if role in {"ARGM-TMP"}:
        return "TIME"
    if role in {"ARGM-LOC", "ARGM-DIR"}:
        return "LOCATION"
    if role in {"ARG0", "ARG1", "ARG2"}:
        return "ENTITY"
    return "OTHER"


def signature(frames: Sequence[Frame]) -> tuple:
    values = []
    for frame in frames:
        core_roles = tuple(argument.role for argument in frame.arguments if argument.role.startswith("ARG"))
        values.append((frame.predicate, core_roles, frame.negated))
    return tuple(values)


_STRUCTURAL_TERMS = {
    "negation": {"no", "not", "never", "neither", "nor"},
    "quantifier": {"all", "any", "each", "every", "few", "many", "most", "none", "several", "some"},
    "connective": {"although", "and", "because", "but", "if", "or", "then", "unless", "when", "while"},
}


def structural_signature(text: str, frames: Sequence[Frame]) -> tuple:
    """Return the predicate-role signature plus fixed logical markers."""
    words = re.findall(r"[A-Za-z]+", text.lower())
    markers = []
    for category, vocabulary in _STRUCTURAL_TERMS.items():
        counts = Counter(word for word in words if word in vocabulary)
        markers.append((category, tuple(sorted(counts.items()))))
    return signature(frames), tuple(markers)
