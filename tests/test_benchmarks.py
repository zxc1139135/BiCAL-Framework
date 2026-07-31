from bical.benchmarks import normalize_benchmark


def test_normalize_mimir_pairs() -> None:
    rows = normalize_benchmark([{"member": "seen", "nonmember": "new"}], "mimir")
    assert [row["label"] for row in rows] == [1, 0]
    assert [row["text"] for row in rows] == ["seen", "new"]


def test_normalize_labeled_rows() -> None:
    rows = normalize_benchmark([{"input": "sample", "label": 1}], "wiki")
    assert rows[0]["text"] == "sample"
    assert rows[0]["label"] == 1
