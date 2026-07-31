from bical.attack import BiCALCalibrator, BiCALSignals


def test_calibrator_orders_signals():
    rows = [BiCALSignals(-1.0, -0.5), BiCALSignals(1.0, 0.5), BiCALSignals(0.0, 0.0)]
    model = BiCALCalibrator.fit(rows, alpha=0.6)
    assert model.score(BiCALSignals(2.0, 1.0)) > model.score(BiCALSignals(-2.0, -1.0))
