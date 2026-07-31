from __future__ import annotations

import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable


_ENDPOINT = "https://query.wikidata.org/sparql"
_QUERIES = {
    "ENTITY": "SELECT DISTINCT ?itemLabel WHERE { ?item wdt:P31/wdt:P279* wd:Q5 . SERVICE wikibase:label { bd:serviceParam wikibase:language \"en\". } } LIMIT {limit} OFFSET {offset}",
    "LOCATION": "SELECT DISTINCT ?itemLabel WHERE { VALUES ?kind { wd:Q515 wd:Q6256 wd:Q82794 } ?item wdt:P31/wdt:P279* ?kind . SERVICE wikibase:label { bd:serviceParam wikibase:language \"en\". } } LIMIT {limit} OFFSET {offset}",
}


def fetch_labels(
    entity_type: str,
    limit: int,
    user_agent: str,
    page_size: int = 500,
    pause_seconds: float = 1.0,
    retries: int = 3,
) -> list[str]:
    entity_type = entity_type.upper()
    if entity_type not in _QUERIES:
        raise ValueError("entity_type must be ENTITY or LOCATION")
    if limit < 1 or page_size < 1 or retries < 1:
        raise ValueError("limit, page_size, and retries must be positive")
    labels: list[str] = []
    for offset in range(0, limit, page_size):
        query = _QUERIES[entity_type].format(limit=min(page_size, limit - offset), offset=offset)
        url = _ENDPOINT + "?" + urllib.parse.urlencode({"query": query, "format": "json"})
        request = urllib.request.Request(
            url,
            headers={"Accept": "application/sparql-results+json", "User-Agent": user_agent},
        )
        payload = None
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = json.load(response)
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
                if attempt + 1 == retries:
                    raise
                time.sleep(max(pause_seconds, 1.0) * (2**attempt))
        if payload is None:
            raise RuntimeError("Wikidata returned no response")
        for binding in payload["results"]["bindings"]:
            label = binding["itemLabel"]["value"].strip()
            if label and not label.startswith("Q"):
                labels.append(label)
        if offset + page_size < limit:
            time.sleep(pause_seconds)
    return list(dict.fromkeys(labels))[:limit]


def build_time_labels(start_year: int, end_year: int) -> list[str]:
    """Build deterministic temporal replacements without a remote query."""
    if start_year > end_year:
        raise ValueError("start_year must not exceed end_year")
    labels: list[str] = []
    for year in range(start_year, end_year + 1):
        labels.extend([str(year), f"January {year}", f"June {year}", f"December {year}"])
    return labels


def write_raw_labels(path: str | Path, labels: Iterable[str], entity_type: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "entity_type"])
        writer.writeheader()
        for label in labels:
            writer.writerow({"text": label, "entity_type": entity_type.upper()})


def _label_pattern(labels: Iterable[str]) -> re.Pattern[str] | None:
    ordered = sorted({label for label in labels if label}, key=lambda value: (-len(value), value))
    if not ordered:
        return None
    alternatives = "|".join(re.escape(label) for label in ordered)
    return re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)", re.IGNORECASE)


def attach_corpus_frequencies(
    entity_csv: str | Path,
    corpus_jsonl: str | Path,
    output_csv: str | Path,
    text_field: str = "text",
    roles: str = "ARG0,ARG1,ARG2,ARGM-LOC,ARGM-TMP",
) -> int:
    with Path(entity_csv).open("r", encoding="utf-8", newline="") as handle:
        entities = list(csv.DictReader(handle))
    normalized = {row["text"].casefold(): row for row in entities if row.get("text", "").strip()}
    counts = Counter({key: 0 for key in normalized})
    pattern = _label_pattern(normalized)
    total_tokens = 0
    with Path(corpus_jsonl).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get(text_field, ""))
            total_tokens += len(text.split())
            if pattern is not None:
                counts.update(match.group(0).casefold() for match in pattern.finditer(text))
    if total_tokens < 1:
        raise ValueError("The frequency corpus contains no tokens")
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["text", "entity_type", "frequency_per_million", "roles"],
        )
        writer.writeheader()
        for key, row in normalized.items():
            frequency = counts[key] * 1_000_000.0 / total_tokens
            writer.writerow(
                {
                    "text": row["text"],
                    "entity_type": row.get("entity_type", "ENTITY"),
                    "frequency_per_million": frequency,
                    "roles": roles,
                }
            )
    return len(normalized)
