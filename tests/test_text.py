from bical.text import replace_spans, rouge_n_recall


def test_text_helpers():
    text = "A system uses a cache."
    assert replace_spans(text, [(0, 1, "The")]) == "The system uses a cache."
    assert rouge_n_recall(text, text, n=2) == 1.0
