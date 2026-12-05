from __future__ import annotations

import torch
torch.set_default_dtype(torch.float64)

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Callable, ClassVar, Optional, Sequence

from src.objectives import (
    ContrastCrossEntropy, LossFunction, Penalty, LogisticLoss, RidgePenalty, HardSelection,
)
from src.primitives import TeacherDecision, probability_teacher, sign_with_positive_tie


def _valid_probability_threshold(value: float) -> bool:
    return .5 < value < 1.


@dataclass(frozen=True)
class DataConfig:
    """
    Population-level data generating process parameters.
    These define the macroscopic quantities that characterize the data distribution
    in the high-dimensional limit — the 'Laws of the Universe'.
    """
    scale: float                        # noise scale (σ)
    label_prior: float                  # class balance
    supervision_ratio: float            # probability a sample's label is observed ρ 
    data_to_dimension_ratio: float      # δ = n/d
    signal_law: Callable[[], float]   # distribution of signal vector entries

    def __post_init__(self):
        """Validates population-level parameters."""
        if not (0 < self.supervision_ratio <= 1):
            raise ValueError(
                f"supervision_ratio must be in (0, 1], got {self.supervision_ratio}"
            )
        if not (0 < self.label_prior < 1):
            raise ValueError(
                f"label_prior must be in (0, 1), got {self.label_prior}"
            )
        if self.data_to_dimension_ratio <= 0:
            raise ValueError(
                f"data_to_dimension_ratio must be positive, got {self.data_to_dimension_ratio}"
            )


@dataclass(frozen=True)
class AlgorithmConfig:
    """Fixed pseudo-label coefficients and independent gradient-descent rates."""

    n_iterations: int
    step_size: float
    penalty_param: float
    pseudo_label_param: float
    margin_threshold: Optional[float] = None
    positive_margin: Optional[float] = None
    negative_margin: Optional[float] = None
    train_bias: bool = True
    loss_function: LossFunction = field(default_factory=LogisticLoss)
    penalty_function: Penalty = field(default_factory=RidgePenalty)
    initial_bias: float = 0.0
    bias_step_size: Optional[float] = None
    bias_pseudo_label_param: Optional[float] = None

    @classmethod
    def from_probability_thresholds(
        cls, n_iterations: int, step_size: float, penalty_param: float, pseudo_label_param: float,
        *, positive_threshold: float, negative_threshold: float, **kwargs,
    ) -> AlgorithmConfig:
        """Convert each binary confidence threshold once to the signed score scale."""
        positive_threshold, negative_threshold = float(positive_threshold), float(negative_threshold)
        if not all(_valid_probability_threshold(tau) for tau in (positive_threshold, negative_threshold)):
            raise ValueError("binary probability thresholds must lie strictly between one-half and one")
        return cls(
            n_iterations, step_size, penalty_param, pseudo_label_param,
            positive_margin=math.log(positive_threshold / (1 - positive_threshold)),
            negative_margin=-math.log(negative_threshold / (1 - negative_threshold)),
            **kwargs,
        )

    def __post_init__(self):
        if self.n_iterations < 0:
            raise ValueError("n_iterations must be nonnegative")
        if not math.isfinite(float(self.step_size)) or self.step_size <= 0:
            raise ValueError("step_size must be finite and positive")
        if self.bias_step_size is not None and (
            not math.isfinite(float(self.bias_step_size)) or self.bias_step_size < 0
        ):
            raise ValueError("bias_step_size must be finite and nonnegative")
        if not isinstance(self.train_bias, bool):
            raise TypeError("train_bias must be a bool")
        if self.penalty_param < 0:
            raise ValueError("penalty_param must be nonnegative")
        if self.pseudo_label_param < 0:
            raise ValueError("pseudo_label_param must be nonnegative")
        if not math.isfinite(float(self.initial_bias)):
            raise ValueError("initial_bias must be finite")
        if self.bias_pseudo_label_param is not None and (
            not math.isfinite(float(self.bias_pseudo_label_param))
            or self.bias_pseudo_label_param < 0
        ):
            raise ValueError("bias_pseudo_label_param must be finite and nonnegative")

        if self.margin_threshold is not None:
            if self.positive_margin is None:
                object.__setattr__(self, "positive_margin", self.margin_threshold)
            if self.negative_margin is None:
                object.__setattr__(self, "negative_margin", -self.margin_threshold)
        if self.positive_margin is None or self.negative_margin is None:
            raise ValueError(
                "must specify either margin_threshold, or both positive_margin and negative_margin"
            )
        if not (self.negative_margin < 0 < self.positive_margin):
            # Preserve the existing all-selected, zero-threshold experiment.
            if not (self.negative_margin == 0.0 and self.positive_margin == 0.0):
                raise ValueError("require negative_margin < 0 < positive_margin")

    def selection_mask(self, scores: torch.Tensor) -> torch.Tensor:
        """Select raw scores at or beyond either confidence margin."""
        return HardSelection()(scores, self.positive_margin, self.negative_margin)

    def predict(self, scores: torch.Tensor) -> torch.Tensor:
        """Predict signed classes from raw binary margins."""
        return sign_with_positive_tie(scores)

    def step_size_at(self, t: int) -> float:
        return self.step_size

    def get_bias_step_size(self, t: int = 0) -> float:
        """Use the weight learning rate unless a bias rate is prescribed."""
        return float(self.step_size_at(t) if self.bias_step_size is None else self.bias_step_size)

    def get_bias_pseudo_label_weight(self) -> float:
        """Use the ordinary pseudo-label coefficient unless overridden for bias."""
        return float(
            self.pseudo_label_param
            if self.bias_pseudo_label_param is None else self.bias_pseudo_label_param
        )


@dataclass(frozen=True, init=False)
class MulticlassAlgorithmConfig:
    """Helmert cross-entropy GD with one softmax threshold per class."""

    n_iterations: int
    step_size: float | Sequence[float]
    penalty_param: float
    pseudo_label_param: float
    probability_thresholds: Sequence[float]
    penalty_function: Penalty = field(default_factory=RidgePenalty)

    loss_function: ContrastCrossEntropy = field(init=False, repr=False, compare=False)
    train_bias: ClassVar[bool] = True

    def __init__(
        self, n_iterations: int, step_size: float | Sequence[float], penalty_param: float,
        pseudo_label_param: float, *, probability_thresholds: Sequence[float],
        penalty_function: Optional[Penalty] = None,
    ):
        if n_iterations < 0:
            raise ValueError("n_iterations must be nonnegative")
        if isinstance(step_size, Real):
            rates = (float(step_size),)
            step_size = rates[0]
        else:
            rates = tuple(float(eta) for eta in step_size)
            if len(rates) != n_iterations:
                raise ValueError("step_size schedule must contain one value per update")
            step_size = rates
        if not all(math.isfinite(eta) and eta > 0 for eta in rates):
            raise ValueError("step sizes must be finite and positive")
        for name, value in (("penalty_param", penalty_param), ("pseudo_label_param", pseudo_label_param)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        thresholds = tuple(float(tau) for tau in probability_thresholds)
        if len(thresholds) < 2 or not all(_valid_probability_threshold(tau) for tau in thresholds):
            raise ValueError("provide a probability threshold in (0.5, 1) for each of at least two classes")
        object.__setattr__(self, "n_iterations", n_iterations)
        object.__setattr__(self, "step_size", step_size)
        object.__setattr__(self, "penalty_param", penalty_param)
        object.__setattr__(self, "pseudo_label_param", pseudo_label_param)
        object.__setattr__(self, "probability_thresholds", thresholds)
        object.__setattr__(self, "penalty_function", RidgePenalty() if penalty_function is None else penalty_function)
        object.__setattr__(self, "loss_function", ContrastCrossEntropy(len(thresholds)))

    @property
    def n_classes(self) -> int:
        return len(self.probability_thresholds)

    def step_size_at(self, t: int) -> float:
        return self.step_size[t] if isinstance(self.step_size, tuple) else self.step_size

    def get_bias_step_size(self, t: int = 0) -> float:
        return self.step_size_at(t)

    def get_bias_pseudo_label_weight(self) -> float:
        return self.pseudo_label_param

    def predict(self, scores: torch.Tensor) -> torch.Tensor:
        """Predict one-based classes and choose the lowest index at ties."""
        return self.loss_function.logits(scores).argmax(dim=-1) + 1

    def teacher(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        decision = self.teacher_decision(scores)
        return decision.labels, decision.selection

    def teacher_decision(self, scores: torch.Tensor) -> TeacherDecision:
        """Return confidence, signed probability offset and pseudo-labels."""
        logits = self.loss_function.logits(scores)
        if logits.device.type == "mps":
            # Keep the sign of the probability difference near equality on
            # devices without float64 tensors. In particular, tau just
            # above 1/2 must still reject tied binary predictions.
            exact = torch.tensor(self.probability_thresholds, dtype=torch.float64, device="cpu")
            leading = exact.float()
            rounding = (leading.double() - exact).float()
            return probability_teacher(logits, leading.to(logits.device), rounding=rounding.to(logits.device))
        thresholds = logits.new_tensor(self.probability_thresholds, dtype=torch.float64)
        return probability_teacher(logits, thresholds)

    def selection_mask(self, scores: torch.Tensor) -> torch.Tensor:
        return self.teacher(scores)[1]
