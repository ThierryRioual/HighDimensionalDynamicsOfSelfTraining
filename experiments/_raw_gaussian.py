"""Compare binary self-training on raw features and a fitted Gaussian mixture."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from src.algorithms import SelfTrainedGradientDescent
from src.config import AlgorithmConfig, MulticlassAlgorithmConfig
from src.dgp import ClassGaussianMixture
from src.environment import ClassGaussianEnvironment, symmetric_psd_root
from src.evaluation import binary_test_metrics, classification_error, evaluate_selection, finite_training_snapshots
from src.gaussian_reference import ClassGaussianReference
from src.initialization import SelfTrainingInitialization
from src.objectives import LogisticLoss, RidgePenalty
from src.primitives import TeacherDecision, compute_scores


def _class_ids(labels: torch.Tensor) -> torch.Tensor:
    """Map the signed positive and negative classes to Helmert classes 1 and 2."""
    return 1 + (labels < 0).long()


def _fit_class_geometry(
    X: torch.Tensor, labels: torch.Tensor, classes: Sequence[int] = (1, -1),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit within-class covariances on the original coordinates with an MLE denominator."""
    means, covariances = [], []
    for label in classes:
        rows = X[labels == label]
        mean = rows.mean(dim=0)
        residual = rows - mean
        means.append(mean)
        covariances.append(residual.T @ residual / len(rows))
    return torch.stack(means), torch.stack(covariances)


class _BinaryContrastReferenceConfig(MulticlassAlgorithmConfig):
    """Evaluate a binary confidence rule in its exact signed score units."""

    def __init__(self, binary: AlgorithmConfig):
        # The first Helmert logit difference is sqrt(2) times its contrast.
        # Scale the initial head by 1/sqrt(2), the step by 1/2, and the ridge by 2.
        thresholds = tuple(
            min(math.nextafter(1., 0.), max(math.nextafter(.5, 1.), 1 / (1 + math.exp(-margin))))
            for margin in (binary.positive_margin, -binary.negative_margin)
        )
        super().__init__(binary.n_iterations, binary.step_size / 2,
                         2 * binary.penalty_param, binary.pseudo_label_param,
                         probability_thresholds=thresholds)
        object.__setattr__(self, "_binary", binary)

    def teacher_decision(self, scores: torch.Tensor) -> TeacherDecision:
        logits = self.loss_function.logits(scores)
        signed_scores = logits[..., 0] - logits[..., 1]
        selection = self._binary.selection_mask(signed_scores)
        winner = 1 + (self._binary.predict(signed_scores) < 0).long()
        accepted = selection.bool()
        score = signed_scores.abs()
        cutoffs = score.new_tensor((self._binary.positive_margin, -self._binary.negative_margin))
        cutoff = cutoffs[winner - 1]
        # Evaluate |sigmoid(score) - sigmoid(cutoff)| without subtracting
        # two rounded probabilities. Retain the sign if the tail underflows.
        higher, lower = torch.maximum(score, cutoff), torch.minimum(score, cutoff)
        offset = higher.sigmoid() * (-lower).sigmoid() * (-torch.expm1(lower - higher))
        offset = torch.where(score == cutoff, 0., offset)
        boundary = torch.where(accepted, offset, -offset.clamp_min(torch.finfo(score.dtype).tiny))
        return TeacherDecision(winner, score.sigmoid(), boundary, selection,
                               torch.where(accepted, winner, 0))


def _contrast_config(cfg: AlgorithmConfig) -> MulticlassAlgorithmConfig:
    if (
        type(cfg.loss_function) is not LogisticLoss or type(cfg.penalty_function) is not RidgePenalty
        or not cfg.train_bias or cfg.get_bias_step_size() != cfg.step_size
        or cfg.get_bias_pseudo_label_weight() != cfg.pseudo_label_param
        or not (cfg.negative_margin < 0 < cfg.positive_margin)
    ):
        raise ValueError("The raw Gaussian comparison requires logistic loss, ridge, strict confidence cutoffs, and a shared bias and weight update policy.")
    return _BinaryContrastReferenceConfig(cfg)


def _population_diagnostics(
    mean: torch.Tensor, root: torch.Tensor, weight: torch.Tensor,
    bias: torch.Tensor, positive_prior: float,
) -> tuple[float, float]:
    """Average the exact one-dimensional test risks of the supplied heads."""
    sqrt_d = math.sqrt(weight.shape[-1])
    shift = mean @ weight.T / sqrt_d
    score_mean = shift + bias
    score_std = torch.linalg.vector_norm(root @ weight.T, dim=1) / sqrt_d
    signed = score_mean.new_tensor([1., -1.])[:, None]
    margin = signed * score_mean
    nonzero = score_std > 0.
    standardized = margin / torch.where(nonzero, score_std, 1.)
    degenerate_error = torch.stack((score_mean[0] < 0., score_mean[1] >= 0.))
    errors = torch.where(nonzero, torch.special.ndtr(-standardized), degenerate_error)
    prior = score_mean.new_tensor([positive_prior, 1. - positive_prior])
    risk = (prior @ errors).mean().item()
    alignment = ((shift[0] - shift[1]) / 2).mean().item()
    return risk, alignment


def _scores(X: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Compute signed scores for the same inputs under every head in a snapshot."""
    return compute_scores(X, bias, weight.T)


@torch.no_grad()
def compare_raw_binary_gaussian(
    X_train: torch.Tensor,
    observed: torch.Tensor,
    labels: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    *,
    cfg: AlgorithmConfig,
    initialization: SelfTrainingInitialization,
    positive_prior: float,
    gaussian_seed: int,
    reference_seed: int,
    row_particles_per_type: int,
    feature_replicas: int = 4,
    rank_tol: float | None = 1e-8,
    checkpoints: Sequence[int] = (),
) -> dict:
    """Compare raw finite, fitted-Gaussian finite and class-specific reference trajectories.

    Training labels are used for fitting class moments and for diagnostics.
    The two finite learners receive the same observed labels and initialization.
    A separate Gaussian test sample uses the real test class counts. Native and
    common-data test errors are reweighted by the target positive-class prior.
    """
    X_train = torch.as_tensor(X_train, dtype=torch.float64)
    X_test = torch.as_tensor(X_test, dtype=torch.float64, device=X_train.device)
    if X_train.ndim != 2 or X_test.ndim != 2 or X_train.shape[1] != X_test.shape[1] or not X_train.shape[1]:
        raise ValueError("Training and test features must be matrices with the same positive feature dimension.")
    labels = torch.as_tensor(labels, dtype=X_train.dtype, device=X_train.device)
    y_test = torch.as_tensor(y_test, dtype=X_train.dtype, device=X_train.device)
    for truth, X in ((labels, X_train), (y_test, X_test)):
        if truth.shape != (len(X),) or not torch.all((truth == 1) | (truth == -1)):
            raise ValueError("Supply signed class labels for all training and test rows.")
        if not torch.any(truth == 1) or not torch.any(truth == -1):
            raise ValueError("The raw comparison requires both classes in each split.")
    observed = torch.as_tensor(observed, dtype=X_train.dtype, device=X_train.device)
    if observed.shape != labels.shape or not torch.all((observed == 0) | (observed == labels)):
        raise ValueError("Observed labels must be zero for hidden rows and equal the class label otherwise.")
    if not 0 < positive_prior < 1:
        raise ValueError("The target positive-class prior must lie strictly between zero and one.")
    if initialization.Y_init is not None:
        raise ValueError("The raw Gaussian comparison refreshes its teacher from the current scores at every step.")
    reference_cfg = _contrast_config(cfg)
    checkpoints = set(checkpoints)
    if any(t < 0 or t > cfg.n_iterations for t in checkpoints):
        raise ValueError("Checkpoints must lie within the training horizon.")

    d = X_train.shape[1]
    sqrt_d = math.sqrt(d)
    sqrt_two = math.sqrt(2.)
    labeled = observed != 0
    if not labeled.any() or labeled.all():
        raise ValueError("The raw Gaussian comparison requires both labeled and unlabeled training rows.")
    mean, covariance = _fit_class_geometry(X_train, labels)
    root = symmetric_psd_root(covariance)
    train_env = ClassGaussianEnvironment(sqrt_d * mean, root, _class_ids(labels), labeled)
    test_env = ClassGaussianEnvironment(sqrt_d * mean, root, _class_ids(y_test), torch.zeros_like(y_test))
    mixture = ClassGaussianMixture(environment=train_env, seed=gaussian_seed)
    X_gaussian, _ = mixture.sample_design(train_env)
    X_gaussian_test, _ = mixture.sample_design(test_env)

    real = SelfTrainedGradientDescent(cfg).fit(X_train, observed, initialization)
    synthetic = SelfTrainedGradientDescent(cfg).fit(X_gaussian, observed, initialization)
    reference = ClassGaussianReference(
        train_env, reference_cfg,
        initial_weight=real.weight_history_[0][:, None] / sqrt_two,
        initial_bias=real.initialization_.b_init.reshape(1) / sqrt_two,
        feature_replicas=feature_replicas, row_particles_per_type=row_particles_per_type,
        mc_seed=reference_seed, rank_tol=rank_tol,
    ).compute_trajectory()

    X_hidden, y_hidden = X_train[~labeled], labels[~labeled]

    def summarize(weight: torch.Tensor, bias: torch.Tensor, real_test_scores: torch.Tensor) -> dict:
        gaussian_risk, alignment = _population_diagnostics(mean, root, weight, bias, positive_prior)
        common = _scores(X_hidden, weight, bias)
        real_error = classification_error(
            real_test_scores.flatten(), y_test.repeat_interleave(weight.shape[0]), positive_prior=positive_prior,
        )
        common_selection = evaluate_selection(common.flatten(), cfg, y_hidden.repeat_interleave(weight.shape[0]))
        return {
            "gaussian_population_error": gaussian_risk,
            "real_test_error": real_error,
            "common_coverage": common_selection.selection_rate,
            "common_selected_error_fraction": common_selection.selected_error_fraction,
            "intercept": bias.mean().item(),
            "signal_alignment": alignment,
            "weight_norm": (torch.linalg.vector_norm(weight, dim=1).mean() / sqrt_d).item(),
        }

    trajectories, snapshots = {}, {}
    for method, snapshot_key, learner, X, X_heldout in (
        ("real_self_training", "real", real, X_train, X_test),
        ("finite_gaussian", "finite_gaussian", synthetic, X_gaussian, X_gaussian_test),
    ):
        rows, method_snapshots = [], {}
        for t, bias, weight, scores in finite_training_snapshots(learner, X):
            test_scores = _scores(X_heldout, weight[None, :], bias).flatten()
            test = binary_test_metrics(test_scores, y_test, positive_prior=positive_prior)
            real_test_scores = test_scores if snapshot_key == "real" else _scores(X_test, weight[None, :], bias)
            native = evaluate_selection(scores[~labeled], cfg, y_hidden)
            rows.append({
                "iteration": t, "test_error": test.error, "test_score_gap": test.score_gap,
                "coverage": native.selection_rate, "selected_error_fraction": native.selected_error_fraction,
                **summarize(weight[None, :], bias[None], real_test_scores),
            })
            if t in checkpoints:
                method_snapshots[t] = {"scores": scores.cpu().numpy(), "weights": weight.cpu().numpy()}
        trajectories[method], snapshots[snapshot_key] = rows, method_snapshots

    sample_weights = reference.type_probabilities / row_particles_per_type
    sample_labels = labels.new_tensor([1., -1.]).repeat_interleave(row_particles_per_type)
    unlabeled_weights = sample_weights[:, 0].repeat_interleave(row_particles_per_type)
    checkpoint_weights = sample_weights.flatten().repeat_interleave(row_particles_per_type).cpu().numpy()
    rows, method_snapshots = [], {}
    for t, (bias, weight, scores) in enumerate(zip(reference.bias, reference.weight, reference.scores)):
        bias, weight, scores = bias * sqrt_two, weight[..., 0] * sqrt_two, scores[..., 0] * sqrt_two
        native = evaluate_selection(scores[:, 0].flatten(), cfg, sample_labels, weights=unlabeled_weights)
        common = summarize(weight, bias, _scores(X_test, weight, bias))
        rows.append({
            "iteration": t, "test_error": common["gaussian_population_error"],
            "test_score_gap": common["signal_alignment"], "coverage": native.selection_rate,
            "selected_error_fraction": native.selected_error_fraction, **common,
        })
        if t in checkpoints:
            method_snapshots[t] = {
                "scores": scores.flatten().cpu().numpy(), "weights": weight.flatten().cpu().numpy(),
                "score_weights": checkpoint_weights,
            }
    trajectories["effective_process"], snapshots["effective"] = rows, method_snapshots

    traces = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    signal_energy = ((mean[0] - mean[1]) / 2).square().sum().item()
    return {
        "trajectories": trajectories, "distribution_snapshots": snapshots,
        "class_covariance_traces": tuple(traces.tolist()), "signal_energy": signal_energy,
        "rank_tol": rank_tol, "feature_truncations": reference.feature_truncations.sum().item(),
        "row_truncations": reference.row_truncations.sum().item(),
    }
