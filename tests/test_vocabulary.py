import json

from bical.vocabulary import load_vocabulary


def test_load_vocabulary(tmp_path) -> None:
    path = tmp_path / "vocab.jsonl"
    path.write_text(json.dumps({"text": "city", "entity_type": "LOCATION", "frequency_per_million": 800, "roles": ["ARGM-LOC"]}) + "\n")
    values = load_vocabulary(path)
    assert values[0].entity_type == "LOCATION"
    assert values[0].roles == ("ARGM-LOC",)
