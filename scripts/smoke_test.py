from bical.attack import BiCALCalibrator, BiCALSignals


def main() -> None:
    calibration = [BiCALSignals(-0.3, -0.2), BiCALSignals(0.2, 0.1), BiCALSignals(0.4, 0.3)]
    model = BiCALCalibrator.fit(calibration, alpha=0.6)
    print({"score": model.score(BiCALSignals(0.5, 0.4))})


if __name__ == "__main__":
    main()
