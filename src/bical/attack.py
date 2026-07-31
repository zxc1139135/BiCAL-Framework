from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .neighborhood import NeighborhoodBackend
from .probes import extract_propositions, paired_queries
from .srl import SRLBackend


class ModelScorer(Protocol):
    def loss(self, text: str) -> float: ...
    def continuation_log_probability(self, prompt: str, answer: str) -> float: ...


@dataclass(frozen=True)
class RawSignals:
    csw: float
    ld: float


@dataclass(frozen=True)
class BiCALSignals:
    csw_residual: float
    ld_residual: float


@dataclass
class BiCALCalibrator:
    mean: np.ndarray
    scale: np.ndarray
    alpha: float = 0.60
    eps: float = 1e-8

    @classmethod
    def fit(cls, signals: list[BiCALSignals], alpha: float = 0.60) -> "BiCALCalibrator":
        values = np.asarray([[item.csw_residual, item.ld_residual] for item in signals], dtype=np.float64)
        if values.ndim != 2 or values.shape[0] < 2:
            raise ValueError("At least two calibration records are required.")
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        return cls(values.mean(axis=0), scale, alpha=alpha)

    def score(self, signals: BiCALSignals) -> float:
        values = np.asarray([signals.csw_residual, signals.ld_residual], dtype=np.float64)
        z = (values - self.mean) / (self.scale + self.eps)
        return float(self.alpha * z[0] + (1.0 - self.alpha) * z[1])


class SignalExtractor:
    def __init__(
        self,
        model: ModelScorer,
        srl: SRLBackend,
        neighborhood: NeighborhoodBackend,
        neighborhood_count: int = 25,
        proposition_limit: int = 5,
        yes_threshold: float = float(np.log(0.5)),
    ) -> None:
        self.model = model
        self.srl = srl
        self.neighborhood = neighborhood
        self.neighborhood_count = neighborhood_count
        self.proposition_limit = proposition_limit
        self.yes_threshold = yes_threshold

    def raw(self, text: str) -> RawSignals:
        variants = self.neighborhood.generate(text, self.neighborhood_count)
        text_loss = self.model.loss(text)
        variant_losses = np.asarray([self.model.loss(item) for item in variants], dtype=np.float64)
        csw = float(variant_losses.mean() - text_loss)
        phi_text = self._phi(text)
        phi_variants = np.asarray([self._phi(item) for item in variants], dtype=np.float64)
        ld = float(phi_text - phi_variants.mean())
        return RawSignals(csw=csw, ld=ld)

    def calibrated(self, target: str, control: str) -> BiCALSignals:
        target_signals = self.raw(target)
        control_signals = self.raw(control)
        return BiCALSignals(
            csw_residual=target_signals.csw - control_signals.csw,
            ld_residual=target_signals.ld - control_signals.ld,
        )

    def _phi(self, text: str) -> float:
        frames = self.srl.frames(text)
        propositions = extract_propositions(text, frames, limit=self.proposition_limit)
        if not propositions:
            return 0.0
        inconsistent = 0
        for proposition in propositions:
            positive, negative = paired_queries(proposition)
            positive_yes = self.model.continuation_log_probability(positive, "Yes")
            negative_yes = self.model.continuation_log_probability(negative, "Yes")
            inconsistent += int(positive_yes > self.yes_threshold and negative_yes > self.yes_threshold)
        return inconsistent / len(propositions)
