from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .attack import BiCALCalibrator, SignalExtractor
from .config import load_config
from .io import read_jsonl, write_jsonl
from .lm import HFCausalLMScorer
from .metrics import evaluate_membership
from .neighborhood import MaskedLMNeighborhood
from .replacement import ControlBuilder
from .srl import AllenNLPSRL, SRLBackend, SubprocessSRL
from .vocabulary import load_vocabulary


def extract_signals(
    config_path: str,
    input_path: str,
    output_path: str,
    model_id: str,
    srl_archive: str | None,
    vocabulary_path: str,
    srl_worker_command: str | None = None,
    revision: str | None = None,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    neighborhood_device: int = -1,
) -> dict[str, int]:
    config = load_config(config_path)
    attack = config["attack"]
    control = config["control"]
    model = HFCausalLMScorer.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map=device_map,
        max_length=int(attack.get("max_tokens", 128)),
    )
    if bool(srl_archive) == bool(srl_worker_command):
        raise ValueError("Supply exactly one of srl_archive or srl_worker_command")
    srl: SRLBackend = (
        AllenNLPSRL(str(srl_archive))
        if srl_archive is not None
        else SubprocessSRL(str(srl_worker_command))
    )
    neighborhood = MaskedLMNeighborhood(
        str(attack.get("neighborhood_model", "FacebookAI/roberta-large")),
        device=neighborhood_device,
        seed=int(config.get("seed", 2026)),
    )
    builder = ControlBuilder(
        srl=srl,
        background_lm=model,
        vocabulary=load_vocabulary(vocabulary_path),
        frequency_low=float(control["frequency_per_million"][0]),
        frequency_high=float(control["frequency_per_million"][1]),
        rouge_threshold=float(control.get("rouge_threshold", 0.30)),
        loss_tolerance=float(control.get("loss_tolerance", 0.20)),
        max_attempts=int(control.get("max_attempts", 20)),
        seed=int(config.get("seed", 2026)),
    )
    extractor = SignalExtractor(
        model=model,
        srl=srl,
        neighborhood=neighborhood,
        neighborhood_count=int(attack.get("neighborhood_count", 25)),
        proposition_limit=int(attack.get("proposition_limit", 5)),
        yes_threshold=float(attack.get("yes_threshold", np.log(0.5))),
    )

    output = []
    accepted = 0
    abstained = 0
    try:
        for row in read_jsonl(input_path):
            result = builder.build(row["text"])
            value = dict(row)
            value["control_attempts"] = result.attempts
            value["control_reason"] = result.reason
            if not result.accepted or result.text is None:
                value["abstained"] = True
                abstained += 1
            else:
                signals = extractor.calibrated(row["text"], result.text)
                value.update(
                    {
                        "control": result.text,
                        "abstained": False,
                        "csw_residual": signals.csw_residual,
                        "ld_residual": signals.ld_residual,
                    }
                )
                accepted += 1
            output.append(value)
    finally:
        close = getattr(srl, "close", None)
        if callable(close):
            close()
    write_jsonl(output_path, output)
    return {"accepted": accepted, "abstained": abstained}


def calibrate_and_evaluate(config_path: str, input_path: str, output_dir: str) -> dict[str, float]:
    config = load_config(config_path)
    rows = [row for row in read_jsonl(input_path) if not row.get("abstained", False)]
    if len(rows) < 2:
        raise ValueError("At least two non-abstained records are required")
    from .attack import BiCALSignals

    signals = [BiCALSignals(float(row["csw_residual"]), float(row["ld_residual"])) for row in rows]
    calibrator = BiCALCalibrator.fit(signals, alpha=float(config["attack"].get("fusion_alpha", 0.60)))
    scored = []
    for row, signal in zip(rows, signals, strict=True):
        value = dict(row)
        value["score"] = calibrator.score(signal)
        scored.append(value)
    labels = np.asarray([int(row["label"]) for row in scored], dtype=np.int64)
    scores = np.asarray([float(row["score"]) for row in scored], dtype=np.float64)
    metrics = evaluate_membership(labels, scores)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    write_jsonl(root / "scores.jsonl", scored)
    state = {"mean": calibrator.mean.tolist(), "scale": calibrator.scale.tolist(), "alpha": calibrator.alpha}
    (root / "calibrator.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metrics
