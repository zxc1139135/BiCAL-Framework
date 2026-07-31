from bical.attack import SignalExtractor
from bical.neighborhood import LexicalNeighborhood
from bical.srl import RuleBasedSRL


class FakeModel:
    def loss(self, text: str) -> float:
        return 2.0 - 0.1 * text.count("stable")

    def continuation_log_probability(self, prompt: str, answer: str) -> float:
        return -0.2 if "stable" in prompt else -2.0


def test_signal_extraction_runs():
    extractor = SignalExtractor(
        model=FakeModel(),
        srl=RuleBasedSRL(),
        neighborhood=LexicalNeighborhood({"stable": ["variable"]}, seed=1),
        neighborhood_count=3,
        proposition_limit=2,
    )
    signals = extractor.raw("The system is stable.")
    assert isinstance(signals.csw, float)
    assert isinstance(signals.ld, float)
