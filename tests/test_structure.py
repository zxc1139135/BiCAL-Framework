from bical.srl import RuleBasedSRL, structural_signature


def test_structural_signature_tracks_logical_markers():
    backend = RuleBasedSRL()
    positive = "Every system supports secure updates because policies require them."
    altered = "Some system supports secure updates although policies require them."
    assert structural_signature(positive, backend.frames(positive)) != structural_signature(
        altered, backend.frames(altered)
    )
