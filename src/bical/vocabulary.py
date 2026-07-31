from __future__ import annotations

import csv
import json
from pathlib import Path

from .replacement import ReplacementEntity


def load_vocabulary(path: str | Path) -> list[ReplacementEntity]:
    source = Path(path)
    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = []
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Line {line_number} is not a JSON object")
                rows.append(value)

    output = []
    for row in rows:
        roles = row.get("roles", ())
        if isinstance(roles, str):
            roles = tuple(item.strip() for item in roles.split(",") if item.strip())
        else:
            roles = tuple(roles)
        output.append(
            ReplacementEntity(
                text=str(row["text"]),
                entity_type=str(row.get("entity_type", "ENTITY")),
                frequency_per_million=float(row["frequency_per_million"]),
                roles=roles,
            )
        )
    if not output:
        raise ValueError("The replacement vocabulary is empty")
    return output
