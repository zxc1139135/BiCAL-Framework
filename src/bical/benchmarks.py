from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .io import write_jsonl


def _first_text(row: dict[str, Any]) -> str:
    for key in ("input", "text", "snippet", "content"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ValueError(f"Could not find a text field in columns: {sorted(row)}")


def normalize_benchmark(rows: Iterable[dict[str, Any]], dataset_name: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if isinstance(row.get("member"), str) and isinstance(row.get("nonmember"), str):
            output.append({"id": f"{dataset_name}-{index}-member", "text": row["member"].strip(), "label": 1, "dataset": dataset_name})
            output.append({"id": f"{dataset_name}-{index}-nonmember", "text": row["nonmember"].strip(), "label": 0, "dataset": dataset_name})
            continue
        label = row.get("label")
        if label is None:
            raise ValueError("Benchmark rows must provide label or member/nonmember fields")
        output.append(
            {
                "id": str(row.get("id", f"{dataset_name}-{index}")),
                "text": _first_text(row),
                "label": int(label),
                "dataset": dataset_name,
            }
        )
    return output


def export_hf_benchmark(
    repo_id: str,
    output: str | Path,
    dataset_name: str,
    config: str | None = None,
    split: str | None = None,
    token: str | None = None,
    revision: str | None = None,
) -> int:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the resource dependencies before preparing datasets") from exc
    dataset = load_dataset(
        repo_id,
        name=config,
        split=split,
        token=token,
        revision=revision,
        trust_remote_code=True,
    )
    rows = normalize_benchmark((dict(item) for item in dataset), dataset_name)
    write_jsonl(output, rows)
    return len(rows)
