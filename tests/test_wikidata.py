import csv
import json
from pathlib import Path

from bical.wikidata import attach_corpus_frequencies, build_time_labels, write_raw_labels


def test_frequency_attachment(tmp_path: Path):
    entities = tmp_path / "entities.csv"
    write_raw_labels(entities, ["Paris", "London"], "LOCATION")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "Paris Paris and London"}) + "\n", encoding="utf-8")
    output = tmp_path / "vocab.csv"
    assert attach_corpus_frequencies(entities, corpus, output) == 2
    with output.open(newline="", encoding="utf-8") as handle:
        rows = {row["text"]: row for row in csv.DictReader(handle)}
    assert float(rows["Paris"]["frequency_per_million"]) > float(rows["London"]["frequency_per_million"])


def test_time_labels_are_deterministic():
    assert build_time_labels(2020, 2020) == ["2020", "January 2020", "June 2020", "December 2020"]
