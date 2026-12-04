"""Evaluate finite and reference snapshots in their native score coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Collection, Iterator, Sequence

import torch

from src.config import AlgorithmConfig, MulticlassAlgorithmConfig
from src.performance import oracle_calibrated_bias_and_error, population_error
from src.primitives import compute_scores, sign_with_positive_tie

if TYPE_CHECKING:
    from src.algorithms import SelfTrainedGradientDescent
    from src.environment import ClassGaussianEnvironment
    from src.gaussian_reference import ClassGaussianReferenceTrajectory


@dataclass(frozen=True)
class SelectionMetrics:
    """Masses are row counts for uniform data and sums of supplied weights otherwise."""

    unlabeled_mass: float
    selected_mass: float
    incorrect_selected_mass: float | None
    selection_rate: float
    selected_error_fraction: float | None
    pseudo_label_error: float | None
    predictions: torch.Tensor | None


def evaluate_selection(
    scores: torch.Tensor, cfg: AlgorithmConfig | MulticlassAlgorithmConfig,
    labels: torch.Tensor | None = None, *, weights: torch.Tensor | None = None,
    empty_value: float = 0., selection_mask: torch.Tensor | None = None,
    predictions: torch.Tensor | None = None,
) -> SelectionMetrics:
    """Evaluate the current teacher on the supplied unlabeled rows.

    Selection and wrong-and-selected fractions divide by all unlabeled mass.
    Pseudo-label error divides by selected mass and is NaN when that mass is
    zero. Error fields are None when true labels are unavailable.
    """
    mask = cfg.selection_mask(scores) if selection_mask is None else selection_mask
    selected = mask > 0
    if selected.shape != (scores.shape[0],):
        raise ValueError("selection must have one entry per score row")
    wrong = None
    if labels is not None:
        predictions = cfg.predict(scores) if predictions is None else predictions
        if predictions.shape != selected.shape or labels.shape != selected.shape:
            raise ValueError("unlabeled labels and predictions must have one entry per score row")
        wrong = selected & (predictions != labels)

    if weights is None:
        total = float(selected.numel())
        chosen = float(selected.sum().item())
        errors = float(wrong.sum().item()) if wrong is not None else None
    else:
        weights = torch.as_tensor(weights, dtype=torch.float64, device=selected.device)
        if weights.shape != selected.shape or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("row weights must be finite, nonnegative, and match the unlabeled rows")
        total = weights.sum().item()
        chosen = weights[selected].sum().item()
        errors = weights[wrong].sum().item() if wrong is not None else None

    wrong_fraction = pseudo_label_error = None
    if errors is not None:
        wrong_fraction = errors / total if total else empty_value
        pseudo_label_error = errors / chosen if chosen else float("nan")

    return SelectionMetrics(
        unlabeled_mass=total, selected_mass=chosen, incorrect_selected_mass=errors,
        selection_rate=chosen / total if total else empty_value,
        selected_error_fraction=wrong_fraction, pseudo_label_error=pseudo_label_error,
        predictions=predictions,
    )


def _binary_class_errors(wrong: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return wrong[labels == -1].double().mean(), wrong[labels == 1].double().mean()


def _prior_weighted_error(negative: torch.Tensor, positive: torch.Tensor, p: float) -> torch.Tensor:
    return (1 - p) * negative + p * positive


def classification_error(
    scores: torch.Tensor, labels: torch.Tensor,
    cfg: AlgorithmConfig | MulticlassAlgorithmConfig | None = None, *, positive_prior: float | None = None,
) -> float:
    """Empirical error, or the legacy class-reweighted signed binary error."""
    prediction = sign_with_positive_tie(scores) if cfg is None else cfg.predict(scores)
    if prediction.shape != labels.shape:
        raise ValueError("test labels must match the predicted classes")
    wrong = prediction != labels
    if positive_prior is None:
        return wrong.double().mean().item()
    if isinstance(cfg, MulticlassAlgorithmConfig):
        raise ValueError("positive_prior uses signed binary labels")
    negative, positive = _binary_class_errors(wrong, labels)
    return _prior_weighted_error(negative, positive, positive_prior).item()


@dataclass(frozen=True)
class BinaryTestMetrics:
    error: float
    negative_error: float
    positive_error: float
    negative_mean: float
    positive_mean: float
    score_gap: float


def binary_test_metrics(
    scores: torch.Tensor, labels: torch.Tensor, *, positive_prior: float | None = None,
) -> BinaryTestMetrics:
    """Conditional errors and mean scores in the historical signed parameterization."""
    if scores.ndim != 1 or scores.shape != labels.shape:
        raise ValueError("binary test scores and labels must be matching vectors")
    wrong = sign_with_positive_tie(scores) != labels
    negative, positive = _binary_class_errors(wrong, labels)
    error = wrong.double().mean() if positive_prior is None else _prior_weighted_error(
        negative, positive, positive_prior,
    )
    negative_mean = scores[labels == -1].mean()
    positive_mean = scores[labels == 1].mean()
    return BinaryTestMetrics(error.item(), negative.item(), positive.item(), negative_mean.item(),
                             positive_mean.item(), ((positive_mean - negative_mean) / 2).item())


def binary_weight_metrics(
    weight: torch.Tensor, bias: torch.Tensor | float, mu: torch.Tensor | None = None,
    *, metrics: Collection[str] | None = None,
) -> dict[str, float]:
    values = {}
    if metrics is None or "bias_term" in metrics:
        values["bias_term"] = float(bias)
    if metrics is None or "weight_vector_norm" in metrics:
        values["weight_vector_norm"] = (torch.linalg.vector_norm(weight) / len(weight)**0.5).item()
    if mu is not None and (metrics is None or "weight_signal_alignment" in metrics):
        values["weight_signal_alignment"] = torch.mean(weight * mu).item()
    return values


def binary_population_metrics(
    bias: float, alignment: float, weight_norm: float, sigma: float, p: float,
    *, machine_epsilon: float | None = None,
) -> dict[str, float]:
    """Keep the analytic isotropic binary risk and optional oracle intercept."""
    values = {"population_error": population_error(bias, alignment, weight_norm, sigma, p)}
    if machine_epsilon is not None:
        values["oracle_bias"], values["oracle_error"] = oracle_calibrated_bias_and_error(
            alignment, weight_norm, sigma, p, machine_epsilon=machine_epsilon,
        )
    return values


def finite_training_snapshots(
    learner: SelfTrainedGradientDescent, X: torch.Tensor,
) -> Iterator[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield recorded training scores for states 0 through T, including the terminal state."""
    if learner.weights is None or learner.bias is None:
        raise ValueError("fit the learner before evaluating its trajectory")
    for t, step in enumerate(learner.update_records_):
        yield t, step.bias, learner.weight_history_[t], step.scores
    scores = learner.decision_function(X.to(learner.weights))
    yield len(learner.update_records_), learner.bias, learner.weight_history_[-1], scores


@dataclass(frozen=True)
class ScoreMoments:
    means: torch.Tensor
    covariances: torch.Tensor


def gaussian_score_moments(
    weight: torch.Tensor, bias: torch.Tensor, means: torch.Tensor, covariance_roots: torch.Tensor,
) -> ScoreMoments:
    """Class-conditional moments of a fresh score in original feature coordinates.

    A matrix weight gives mean ``b + mu_c @ W / d`` and covariance
    ``W.T @ Sigma_c @ W / d``. Equally weighted feature replicas give mixture
    moments, including the covariance of the replica-specific mean shifts.
    """
    replicas = weight.unsqueeze(0) if weight.ndim == 2 else weight
    d = replicas.shape[-2]
    shifts = means @ replicas / d + bias
    average = shifts.mean(dim=0)
    centered = shifts - average
    queries = covariance_roots[:, None] @ replicas
    within = (queries.mT @ queries).mean(dim=1) / d
    by_class = centered.transpose(0, 1)
    between = by_class.mT @ by_class / replicas.shape[0]
    return ScoreMoments(average, within + between)


def _environment_score_moments(
    weight: torch.Tensor, bias: torch.Tensor, environment: ClassGaussianEnvironment,
) -> ScoreMoments:
    """Marginalize component score moments over each predicted class."""
    moments = gaussian_score_moments(weight, bias, environment.means, environment.covariance_roots)
    classes = torch.arange(1, environment.K + 1, device=weight.device)
    if torch.equal(environment.component_classes, classes):
        return moments

    membership = classes[:, None] == environment.component_classes
    weights = membership * environment.component_probabilities.sum(dim=1)
    conditional = weights / weights.sum(dim=1, keepdim=True)
    means = conditional @ moments.means
    centered = moments.means[None] - means[:, None]
    second = moments.covariances[None] + centered.unsqueeze(-1) * centered.unsqueeze(-2)
    covariances = (conditional[..., None, None] * second).sum(dim=1)
    return ScoreMoments(means, covariances)


@dataclass(frozen=True)
class SnapshotEvaluation:
    """Confusion counts use true-class rows and predicted-class columns (1 through K).

    Row sums are the class denominators for the empirical test score moments.
    """

    test_count: int
    test_error: float
    confusion: torch.Tensor
    test_score_moments: ScoreMoments
    selection: SelectionMetrics
    model_score_moments: ScoreMoments | None = None


def _class_ids(labels: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    if labels.shape != (scores.shape[0],):
        raise ValueError("labels must have one entry per score row")
    labels = labels.to(device=scores.device)
    K = scores.shape[1] + 1
    if labels.is_complex() or not torch.all((labels == labels.long()) & (labels >= 1) & (labels <= K)):
        raise ValueError("labels must be class indices from 1 through K")
    return labels.long()


def evaluate_snapshot(
    cfg: MulticlassAlgorithmConfig, *, test_scores: torch.Tensor, test_labels: torch.Tensor,
    unlabeled_scores: torch.Tensor, unlabeled_labels: torch.Tensor | None = None,
    unlabeled_weights: torch.Tensor | None = None, model_score_moments: ScoreMoments | None = None,
) -> SnapshotEvaluation:
    """Evaluate held-out contrast scores and the teacher on the training unlabeled pool.

    Test error divides by all held-out rows. Empirical means and covariances
    divide by the test class count, with NaN moments for an absent class.
    """
    K = cfg.n_classes
    if test_scores.ndim != 2 or test_scores.shape[1] != K - 1:
        raise ValueError("test scores must have shape (test_count, K-1)")
    if unlabeled_scores.ndim != 2 or unlabeled_scores.shape[1] != K - 1:
        raise ValueError("unlabeled scores must have shape (unlabeled_count, K-1)")
    labels = _class_ids(test_labels, test_scores)
    if unlabeled_labels is not None:
        unlabeled_labels = _class_ids(unlabeled_labels, unlabeled_scores)
    prediction = cfg.predict(test_scores)
    bins = K * (labels - 1) + prediction - 1
    confusion = torch.bincount(bins, minlength=K**2).reshape(K, K)
    means, covariances = [], []
    for c in range(1, K + 1):
        scores = test_scores[labels == c]
        mean = scores.mean(dim=0)
        centered = scores - mean
        means.append(mean)
        covariances.append(centered.T @ centered / len(scores))
    return SnapshotEvaluation(
        test_count=len(labels), test_error=(prediction != labels).double().mean().item(),
        confusion=confusion, test_score_moments=ScoreMoments(torch.stack(means), torch.stack(covariances)),
        selection=evaluate_selection(unlabeled_scores, cfg, unlabeled_labels, weights=unlabeled_weights),
        model_score_moments=model_score_moments,
    )


@torch.no_grad()
def evaluate_finite_trajectory(
    learner: SelfTrainedGradientDescent, X: torch.Tensor, environment: ClassGaussianEnvironment,
    X_test: torch.Tensor, Y_test: torch.Tensor,
) -> tuple[SnapshotEvaluation, ...]:
    """Evaluate fitted contrast states using held-out data and training type marks."""
    if not isinstance(learner.cfg, MulticlassAlgorithmConfig):
        raise ValueError("contrast trajectory metrics require MulticlassAlgorithmConfig")
    if (learner.y_observed_ is None or X.shape != (environment.n, environment.d)
            or not torch.equal(learner.y_observed_, environment.observed_labels)):
        raise ValueError("the supplied environment must match the fitted training rows")
    X_test = X_test.to(learner.weights)
    unlabeled = environment.I_U
    return tuple(
        evaluate_snapshot(
            learner.cfg, test_scores=compute_scores(X_test, bias, weight), test_labels=Y_test,
            unlabeled_scores=scores[unlabeled], unlabeled_labels=environment.Y[unlabeled],
            model_score_moments=_environment_score_moments(weight, bias, environment),
        )
        for _, bias, weight, scores in finite_training_snapshots(learner, X)
    )


@torch.no_grad()
def evaluate_reference_trajectory(
    trajectory: ClassGaussianReferenceTrajectory, cfg: MulticlassAlgorithmConfig,
    environment: ClassGaussianEnvironment, X_test: torch.Tensor, Y_test: torch.Tensor,
) -> tuple[SnapshotEvaluation, ...]:
    """Use each replica on the same held-out design and weight training prototypes by type mass.

    The confusion and test error denominator count replica-test pairs.
    """
    components, _, particles, channels = trajectory.scores[0].shape
    replicas = trajectory.weight[0].shape[0]
    if (environment.K != cfg.n_classes or environment.n_components != components
            or environment.d != trajectory.weight[0].shape[-2]
            or not torch.equal(trajectory.component_classes, environment.component_classes)
            or not torch.equal(trajectory.type_probabilities, environment.component_probabilities)):
        raise ValueError("the supplied environment must match the reference trajectory")
    X_test = X_test.to(trajectory.weight[0])
    labels = trajectory.component_classes.repeat_interleave(particles)
    masses = trajectory.type_probabilities[:, 0].repeat_interleave(particles) / particles
    return tuple(
        evaluate_snapshot(
            cfg, test_scores=(X_test @ weight / environment.d**0.5 + bias).reshape(-1, channels),
            test_labels=Y_test.repeat(replicas),
            unlabeled_scores=scores[:, 0].reshape(-1, channels), unlabeled_labels=labels,
            unlabeled_weights=masses,
            model_score_moments=_environment_score_moments(weight, bias, environment),
        )
        for bias, weight, scores in zip(trajectory.bias, trajectory.weight, trajectory.scores)
    )


def scalar_time_series(snapshots: Sequence[SnapshotEvaluation]) -> dict[str, list[list[float]]]:
    """Package one trajectory as (1,T+1) scalar arrays for the experiment plotters."""
    series = {"test_error": [[snapshot.test_error for snapshot in snapshots]]}
    for name in ("selection_rate", "pseudo_label_error", "selected_error_fraction"):
        values = [getattr(snapshot.selection, name) for snapshot in snapshots]
        series[name] = [[float("nan") if value is None else value for value in values]]
    return series
