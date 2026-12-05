"""Paired multiclass self-training comparisons on frozen CIFAR-100 embeddings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments._raw_gaussian import _fit_class_geometry
from experiments.cifar_dinov2 import (
    CIFAR100Embeddings, EmbeddingPool, split_pilot_pool, whiten_embeddings_by_class,
)
from src.algorithms import SelfTrainedGradientDescent
from src.config import MulticlassAlgorithmConfig
from src.dgp import ClassGaussianMixture
from src.environment import ClassGaussianEnvironment, symmetric_psd_root
from src.evaluation import (
    ScoreMoments, SnapshotEvaluation, evaluate_snapshot, finite_training_snapshots, gaussian_score_moments,
)
from src.gaussian_reference import ClassGaussianReference
from src.initialization import SelfTrainingInitialization
from src.primitives import helmert_contrasts


MAMMAL_SUPERCLASSES = (0, 8, 11, 12, 16)
_LEGACY_PROTOCOL = (1, "logit_gap", "logit")
_PROBABILITY_PROTOCOL = (2, "softmax_probability", "probability")


def selection_boundary_units(runs: Sequence[dict]) -> str:
    """Return the boundary units of a homogeneous collection of saved runs."""
    protocols = {
        (run.get("schema_version", 1), run.get("gate", "logit_gap"), run.get("boundary_units", "logit"))
        for run in runs
    }
    if len(protocols) != 1:
        raise ValueError("A comparison requires runs from one selection protocol.")
    protocol, = protocols
    if protocol not in (_LEGACY_PROTOCOL, _PROBABILITY_PROTOCOL):
        raise ValueError(f"Unrecognized multiclass run protocol {protocol!r}.")
    return protocol[2]


@dataclass(frozen=True)
class MulticlassPools:
    train: EmbeddingPool
    test: EmbeddingPool
    coarse_ids: tuple[int, ...]
    class_names: tuple[str, ...]
    train_fine_ids: np.ndarray | None = None
    test_fine_ids: np.ndarray | None = None
    fine_names: dict[int, str] | None = None


def prepare_multiclass_pools(
    embeddings: CIFAR100Embeddings,
    *,
    pilot_holdout_per_class: int = 200,
    pilot_seed: int = 2026,
    fine_components: bool = False,
) -> MulticlassPools:
    """Read the existing caches and preserve the binary pilot exclusions.

    Fine labels can be attached by image ID for Gaussian component fitting.
    The training and test pools retain their original coarse labels and order.
    """
    train, _ = split_pilot_pool(
        embeddings.load_embeddings("train", MAMMAL_SUPERCLASSES),
        MAMMAL_SUPERCLASSES, pilot_holdout_per_class, pilot_seed,
    )
    test = embeddings.load_embeddings("test", MAMMAL_SUPERCLASSES)
    if np.intersect1d(train[2], test[2]).size:
        raise ValueError("the training pool and official test split must be disjoint")
    names = tuple(embeddings.coarse_names[c] for c in MAMMAL_SUPERCLASSES)
    if fine_components:
        return MulticlassPools(
            train, test, MAMMAL_SUPERCLASSES, names,
            embeddings.fine_labels_for_ids("train", train[2], coarse_labels=train[1]),
            embeddings.fine_labels_for_ids("test", test[2], coarse_labels=test[1]),
            embeddings.fine_names,
        )
    return MulticlassPools(train, test, MAMMAL_SUPERCLASSES, names)


def _sample_rows(
    pools: MulticlassPools, *, seed: int, train_per_class: int, labeled_per_class: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X, labels, ids = pools.train
    selected, classes = [], []
    for c, coarse_id in enumerate(pools.coarse_ids, start=1):
        candidates = np.flatnonzero(labels == coarse_id)
        selected.append(rng.choice(candidates, train_per_class, replace=False))
        classes.extend([c] * train_per_class)
    selected = np.concatenate(selected)
    reveal_rng = np.random.default_rng(seed + 1)
    visible = np.zeros((len(pools.coarse_ids), train_per_class), dtype=bool)
    for marked in visible:
        marked[reveal_rng.choice(train_per_class, labeled_per_class, replace=False)] = True
    return (
        torch.as_tensor(X[selected], dtype=torch.float64),
        torch.as_tensor(classes),
        torch.from_numpy(visible.ravel()),
        ids[selected],
        selected,
    )


def _fine_environments(
    pools: MulticlassPools, X: torch.Tensor, Y: torch.Tensor, observed_mask: torch.Tensor,
    Y_test: torch.Tensor, selected_rows: np.ndarray, coarse_mean: torch.Tensor, coarse_covariance: torch.Tensor,
) -> tuple[ClassGaussianEnvironment, ClassGaussianEnvironment, dict]:
    """Fit fine-class Gaussians on the same rows as the coarse moment fit."""
    if pools.train_fine_ids is None or pools.test_fine_ids is None or pools.fine_names is None:
        raise ValueError("Prepare the embedding pools with fine_components=True.")
    train_fine = pools.train_fine_ids[selected_rows]
    fine_ids, inverse, counts = np.unique(train_fine, return_inverse=True, return_counts=True)
    if np.any(counts < 2) or not np.isin(pools.test_fine_ids, fine_ids).all():
        raise ValueError("Each fine component needs at least two calibration rows and all test components must be fitted.")
    mapped_test = np.searchsorted(fine_ids, pools.test_fine_ids)
    component_ids = torch.from_numpy(inverse) + 1
    component_order = range(1, len(fine_ids) + 1)
    component_classes = torch.stack([Y[component_ids == j][0] for j in component_order])
    component_means, component_covariances = _fit_class_geometry(X, component_ids, component_order)
    component_counts = torch.from_numpy(counts)

    # In empirical MLE units, collapsing the mixture reproduces the direct
    # coarse-class moments, including variation of the component means.
    mean_errors, covariance_errors = [], []
    for c, (mean, covariance) in enumerate(zip(coarse_mean, coarse_covariance), start=1):
        mask = component_classes == c
        probabilities = component_counts[mask].to(X) / (Y == c).sum()
        centers = component_means[mask]
        offsets = centers - mean
        recovered_mean = probabilities @ centers
        recovered_covariance = (
            torch.einsum("i,ijk->jk", probabilities, component_covariances[mask])
            + (probabilities[:, None] * offsets).T @ offsets
        )
        torch.testing.assert_close(recovered_mean, mean, rtol=1e-9, atol=1e-12)
        torch.testing.assert_close(recovered_covariance, covariance, rtol=1e-9, atol=1e-12)
        mean_errors.append((recovered_mean - mean).abs().max())
        covariance_errors.append((recovered_covariance - covariance).abs().max())

    roots = symmetric_psd_root(component_covariances)
    d = X.shape[1]
    means = d ** 0.5 * component_means
    train = ClassGaussianEnvironment(
        means, roots, Y, observed_mask, component_ids=component_ids, component_classes=component_classes,
    )
    test = ClassGaussianEnvironment(
        means, roots, Y_test, torch.zeros_like(Y_test),
        component_ids=torch.from_numpy(mapped_test) + 1, component_classes=component_classes,
    )
    metadata = {
        "ids": fine_ids, "names": tuple(pools.fine_names[int(z)] for z in fine_ids),
        "coarse_class_ids": component_classes.numpy(), "train_fine_ids": train_fine,
        "test_fine_ids": pools.test_fine_ids, "type_probabilities": train.component_probabilities.numpy(),
        "train_counts": counts, "means": component_means.numpy(),
        "covariance_traces": component_covariances.diagonal(dim1=-2, dim2=-1).sum(dim=-1).numpy(),
        "covariance_rank_upper_bounds": np.minimum(counts - 1, d),
        "coarse_mean_max_abs_errors": torch.stack(mean_errors).numpy(),
        "coarse_covariance_max_abs_errors": torch.stack(covariance_errors).numpy(),
    }
    return train, test, metadata


def _selection_matrix(
    cfg: MulticlassAlgorithmConfig, scores: torch.Tensor, classes: torch.Tensor,
    masses: torch.Tensor,
) -> torch.Tensor:
    K = cfg.n_classes
    prediction, _ = cfg.teacher(scores)
    bins = (classes - 1) * (K + 1) + prediction
    return torch.bincount(bins, weights=masses, minlength=K * (K + 1)).reshape(K, K + 1)


def _record_metrics(
    snapshot: SnapshotEvaluation, cfg: MulticlassAlgorithmConfig, scores: torch.Tensor,
    labels: torch.Tensor, weights: torch.Tensor,
) -> dict:
    """Combine shared evaluator aggregates with class-level mass breakdowns."""
    confusion = snapshot.confusion.double()
    rejection = _selection_matrix(cfg, scores, labels, weights)
    test_count = confusion.sum(dim=1)
    total = rejection.sum(dim=1)
    accepted = rejection[:, 1:].sum(dim=1)
    wrong = accepted - rejection[:, 1:].diagonal()
    selection = snapshot.selection
    return {
        "test_error": snapshot.test_error,
        "selection_rate": selection.selection_rate,
        "selected_error_fraction": selection.selected_error_fraction,
        "pseudo_label_error": selection.pseudo_label_error,
        "class_test_error": (test_count - confusion.diagonal()) / test_count,
        "class_selection_rate": accepted / total,
        "class_selected_error_fraction": wrong / total,
        "class_pseudo_label_error": wrong / accepted,  # 0/0 if nothing was selected.
        "confusion": confusion,
        "rejection": rejection,
    }


def _margin_moments(moments: ScoreMoments, directions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.einsum("cak,ck->ca", directions, moments.means)
    variance = torch.einsum("cai,cij,caj->ca", directions, moments.covariances, directions)
    std = variance.clamp_min(0).sqrt()
    mean.diagonal().fill_(float("nan"))
    std.diagonal().fill_(float("nan"))
    return mean, std


def _project_heads(X: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return (X @ weights / X.shape[1] ** 0.5 + bias).reshape(-1, weights.shape[-1])


def _stack(records: Sequence[dict]) -> dict[str, np.ndarray]:
    return {
        key: np.stack([np.asarray(record[key]) for record in records])
        for key in records[0]
    }


def _summarize_arm(
    states, *, cfg, model_means, model_covariance_roots, X_test, Y_test, X_hidden, hidden_labels,
    native_test, native_classes, native_marks, native_masses,
    checkpoints, near_cutoff_epsilon,
) -> dict:
    """Evaluate the same states on common CIFAR and each arm's native data."""
    contrasts = helmert_contrasts(cfg.n_classes, dtype=X_test.dtype)
    directions = contrasts[:, None] - contrasts[None, :]
    centered_means = model_means - model_means.mean(dim=0)
    common_records, native_records, geometry = [], [], []
    snapshots, near_cutoff, checkpoint_queries = {}, [], []
    n_channels = cfg.n_classes - 1
    d = X_test.shape[1]

    for t, bias, weights, native_scores in states:
        # Keep one row set per head, consistent with repeat() of label vectors.
        weights = weights.reshape(-1, d, n_channels)
        replicas = len(weights)
        native_scores = native_scores.reshape(-1, n_channels)
        common_scores = (
            native_scores[~native_marks] if native_test is None else _project_heads(X_hidden, weights, bias)
        )
        common_classes = hidden_labels.repeat(replicas)
        common_masses = torch.full_like(common_scores[:, 0], 1 / replicas)
        common = evaluate_snapshot(
            cfg, test_scores=_project_heads(X_test, weights, bias), test_labels=Y_test.repeat(replicas),
            unlabeled_scores=common_scores, unlabeled_labels=common_classes, unlabeled_weights=common_masses,
        )
        common_records.append(_record_metrics(common, cfg, common_scores, common_classes, common_masses))

        if native_test is None:
            native_records.append(common_records[-1])
        else:
            scores = native_scores[~native_marks]
            classes = native_classes[~native_marks]
            masses = native_masses[~native_marks]
            native = evaluate_snapshot(
                cfg, test_scores=_project_heads(native_test, weights, bias), test_labels=Y_test.repeat(replicas),
                unlabeled_scores=scores, unlabeled_labels=classes, unlabeled_weights=masses,
            )
            native_records.append(_record_metrics(native, cfg, scores, classes, masses))

        moments = gaussian_score_moments(weights, bias, model_means, model_covariance_roots)
        empirical_mean, empirical_std = _margin_moments(common.test_score_moments, directions)
        model_mean, model_std = _margin_moments(moments, directions)
        logit_weights = weights @ contrasts.T
        geometry.append({
            "intercept": bias @ contrasts.T,
            "weight_norm": weights.square().mean(dim=(-2, -1)).sqrt().mean(),
            "class_weight_norm": logit_weights.square().mean(dim=1).sqrt().mean(dim=0),
            "signal_alignment": torch.einsum("cd,rdc->c", centered_means, logit_weights) / (replicas * d),
            "empirical_margin_mean": empirical_mean, "empirical_margin_std": empirical_std,
            "model_margin_mean": model_mean, "model_margin_std": model_std,
        })
        if t in checkpoints:
            decision = cfg.teacher_decision(native_scores)
            boundary = decision.boundary
            snapshots[t] = {
                "scores": native_scores.numpy(), "score_weights": native_masses.numpy(),
                "weights": weights.flatten(0, 1).numpy(), "classes": native_classes.numpy(),
                "labeled": native_marks.numpy(), "boundary": boundary.numpy(),
                "winner": decision.winner.numpy(), "confidence": decision.confidence.numpy(),
            }
            near = (~native_marks) & (boundary.abs() <= near_cutoff_epsilon)
            near_cutoff.append(torch.stack([
                native_masses[near & (native_classes == c)].sum()
                / native_masses[~native_marks & (native_classes == c)].sum()
                for c in range(1, cfg.n_classes + 1)
            ]))
            checkpoint_queries.append(model_covariance_roots[:, None] @ weights)

    # For replicas this is E[(W^s)^T Sigma_c W^t]/d, with each replica paired
    # with its own history in the original coordinates.
    queries = torch.stack(checkpoint_queries)
    overlaps = torch.einsum("scrdi,tcrdj->stcij", queries, queries) / (queries.shape[2] * d)
    return {
        "common": _stack(common_records), "native": _stack(native_records),
        **_stack(geometry),
        "overlaps": overlaps.numpy(), "snapshots": snapshots,
        "near_cutoff_mass": torch.stack(near_cutoff).numpy(),
    }


@torch.no_grad()
def run_multiclass_comparison(
    pools: MulticlassPools,
    cfg: MulticlassAlgorithmConfig,
    seed: int,
    *,
    train_per_class: int,
    labeled_per_class: int,
    checkpoints: Sequence[int],
    feature_replicas: int,
    row_particles_per_type: int,
    rank_tol: float | None = None,
    near_cutoff_epsilon: float = 0.02,
    oracle_whitened: bool = False,
    whitening_ridge_fraction: float = 0.01,
    fine_components: bool = False,
) -> dict:
    """Run three arms with paired initialization, types and held-out designs.

    With fine components, each synthetic arm uses one component per fine
    label and the same coarse prediction and supervision marks as the real
    arm. Oracle whitening, when selected, precedes either Gaussian fit.
    The near-cutoff bandwidth is measured in softmax probability units.
    """
    times = tuple(sorted(set(checkpoints)))
    if not times or times[0] < 0 or times[-1] > cfg.n_iterations:
        raise ValueError("checkpoints must be nonempty and lie in [0, n_iterations]")
    if cfg.n_classes != len(pools.coarse_ids):
        raise ValueError("the pool and learner must have the same number of classes")
    if not 0 < labeled_per_class < train_per_class:
        raise ValueError("each class must have both labeled and unlabeled rows")
    if not np.isfinite(near_cutoff_epsilon) or not 0 < near_cutoff_epsilon <= 1:
        raise ValueError("near_cutoff_epsilon must be in (0, 1] probability units")

    X, Y, observed_mask, train_ids, selected_rows = _sample_rows(
        pools, seed=seed, train_per_class=train_per_class, labeled_per_class=labeled_per_class,
    )
    test, test_coarse, test_ids = pools.test
    X_test = torch.as_tensor(test, dtype=X.dtype)
    class_order = tuple(range(1, cfg.n_classes + 1))
    class_map = dict(zip(pools.coarse_ids, class_order))
    Y_test = torch.as_tensor([class_map[c] for c in test_coarse])
    whitening_ridge = None
    if oracle_whitened:
        X, X_test, whitening_ridge = whiten_embeddings_by_class(
            X, Y, X_test, Y_test, class_order, ridge_fraction=whitening_ridge_fraction,
        )
    mean, covariance = _fit_class_geometry(X, Y, class_order)
    trace = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    d = X.shape[1]
    # The original pooled-isotropic whitening control accounts for K fitted means.
    pooled_variance = trace.mean() * len(Y) / ((len(Y) - cfg.n_classes) * d)
    model_means = d ** 0.5 * mean
    model_covariance_roots = (
        (pooled_variance.sqrt() * torch.eye(d, dtype=X.dtype)).expand_as(covariance)
        if oracle_whitened and not fine_components else symmetric_psd_root(covariance)
    )
    component_metadata = {}
    if fine_components:
        environment, test_environment, component_metadata = _fine_environments(
            pools, X, Y, observed_mask, Y_test, selected_rows, mean, covariance,
        )
    else:
        environment = ClassGaussianEnvironment(model_means, model_covariance_roots, Y, observed_mask)
        test_environment = ClassGaussianEnvironment(
            environment.means, environment.covariance_roots, Y_test, torch.zeros_like(Y_test),
        )
        model_means, model_covariance_roots = environment.means, environment.covariance_roots
    mixture = ClassGaussianMixture(environment=environment, seed=seed + 21)
    X_gaussian, _ = mixture.sample_design(environment)
    X_gaussian_test, _ = mixture.sample_design(test_environment)
    del test_environment
    rng = torch.Generator().manual_seed(seed + 11)
    initialization = SelfTrainingInitialization(
        X.new_zeros(cfg.n_classes - 1),
        torch.randn(d, cfg.n_classes - 1, dtype=X.dtype, generator=rng) / 2 ** 0.5,
    )
    observed = environment.observed_labels
    real_fit = SelfTrainedGradientDescent(cfg).fit(X, observed, initialization)
    gaussian_fit = SelfTrainedGradientDescent(cfg).fit(X_gaussian, observed, initialization)
    reference = ClassGaussianReference(
        environment, cfg, initialization.w_init, initialization.b_init,
        feature_replicas=feature_replicas, row_particles_per_type=row_particles_per_type,
        mc_seed=seed + 31, rank_tol=rank_tol,
    ).compute_trajectory()

    evaluation = dict(
        cfg=cfg, model_means=model_means, model_covariance_roots=model_covariance_roots, X_test=X_test, Y_test=Y_test,
        X_hidden=X[~observed_mask], hidden_labels=Y[~observed_mask],
        checkpoints=times, near_cutoff_epsilon=near_cutoff_epsilon,
    )
    real_args = dict(native_classes=Y, native_marks=observed_mask, native_masses=X.new_full((len(Y),), 1 / len(Y)))
    reference_masses = environment.component_probabilities.flatten().repeat_interleave(row_particles_per_type)
    reference_states = ((t, b, w, r) for t, (b, w, r) in enumerate(zip(reference.bias, reference.weight, reference.scores)))
    arms = {
        "dinov2": _summarize_arm(
            finite_training_snapshots(real_fit, X), **evaluation, **real_args, native_test=None,
        ),
        "gaussian": _summarize_arm(
            finite_training_snapshots(gaussian_fit, X_gaussian), **evaluation, **real_args,
            native_test=X_gaussian_test,
        ),
        "reference": _summarize_arm(
            reference_states, **evaluation, native_test=X_gaussian_test,
            native_classes=environment.component_classes.repeat_interleave(2 * row_particles_per_type),
            native_marks=observed_mask.new_tensor((False, True)).repeat_interleave(row_particles_per_type).repeat(environment.n_components),
            native_masses=reference_masses / row_particles_per_type,
        ),
    }
    schema_version, gate, boundary_units = _PROBABILITY_PROTOCOL
    return {
        "schema_version": schema_version, "gate": gate, "boundary_units": boundary_units,
        "seed": seed, "checkpoints": times, "class_ids": pools.coarse_ids, "class_names": pools.class_names,
        "train_ids": train_ids, "test_ids": test_ids, "observed_labels": observed.numpy(),
        "train_class_ids": Y.numpy(), "test_class_ids": Y_test.numpy(),
        "type_probabilities": environment.type_probabilities.numpy(), "aspect_ratio": environment.delta,
        "feature_replicas": feature_replicas, "row_particles_per_type": row_particles_per_type,
        "rank_tol": float("nan") if rank_tol is None else rank_tol,
        "near_cutoff_epsilon": near_cutoff_epsilon, "oracle_whitened": oracle_whitened,
        "whitening_ridge": float("nan") if whitening_ridge is None else whitening_ridge,
        "pooled_variance": float(pooled_variance), "calibration_covariance_traces": trace.numpy(),
        "thresholds": cfg.probability_thresholds, "penalty_param": cfg.penalty_param,
        "pseudo_label_param": cfg.pseudo_label_param, "step_size": cfg.step_size,
        "rank": {
            name: getattr(reference, name).numpy()
            for name in ("feature_gram_minima", "row_gram_minima", "feature_truncations", "row_truncations")
        },
        "arms": arms, **({"components": component_metadata} if fine_components else {}),
    }


def save_multiclass_run(path: Path, run: dict) -> None:
    """Save seed-indexed figure inputs as compressed arrays, without pickle."""
    def flatten(mapping, prefix=""):
        for key, value in mapping.items():
            full_key = f"{prefix}{key}"
            if isinstance(value, dict):
                yield from flatten(value, prefix=f"{full_key}/")
            else:
                yield full_key, np.asarray(value)

    np.savez_compressed(path, **dict(flatten(run)))


def load_multiclass_run(path: Path) -> dict:
    """Read figure inputs and identify archives created before gate versioning."""
    run = {}
    with np.load(path, allow_pickle=False) as arrays:
        for full_key in arrays.files:
            *parts, key = full_key.split("/")
            branch = run
            for part in parts:
                branch = branch.setdefault(int(part) if part.isdecimal() else part, {})
            value = arrays[full_key]
            branch[key] = value.item() if value.ndim == 0 else value
    run["checkpoints"] = tuple(run["checkpoints"])
    selection_boundary_units([run])
    if "schema_version" not in run:
        run.update(zip(("schema_version", "gate", "boundary_units"), _LEGACY_PROTOCOL))
    return run


def frozen_head_margin_samples(runs, pools: MulticlassPools, *, draws_per_image=64):
    """Score real and fitted Gaussian holdouts using each seed's frozen DINOv2 head."""
    selection_boundary_units(runs)
    X_test, _, ids = pools.test
    order = np.argsort(ids)
    H = helmert_contrasts(len(pools.coarse_ids), dtype=torch.float64).numpy()
    for run in runs:
        positions = np.searchsorted(ids[order], run["test_ids"])
        rows = order[positions]
        np.testing.assert_array_equal(ids[rows], run["test_ids"])
        y_test = run["test_class_ids"]
        components = run.get("components")
        train_groups = run["train_class_ids"] if components is None else components["train_fine_ids"]
        test_groups = y_test if components is None else components["test_fine_ids"]
        fine_ids = None if pools.test_fine_ids is None else pools.test_fine_ids[rows]
        rng = np.random.default_rng(int(run["seed"]) + 25001)
        for t in run["checkpoints"]:
            arm = run["arms"]["dinov2"]
            snapshot = arm["snapshots"][t]
            W = snapshot["weights"]
            intercept = arm["intercept"][t]
            projected = np.einsum("nd,dk->nk", X_test[rows], W) / np.sqrt(W.shape[0])
            logits = np.einsum("nk,ck->nc", projected, H) + intercept
            real = np.empty(len(rows))
            gaussian = np.empty((len(rows), draws_per_image))
            for group in np.unique(test_groups):
                mask = test_groups == group
                c = y_test[mask][0] - 1
                rivals = np.arange(H.shape[0]) != c
                real[mask] = logits[mask, c] - logits[mask][:, rivals].max(axis=-1)
                scores = snapshot["scores"][train_groups == group]
                mean = scores.mean(axis=0)
                centered = scores - mean
                covariance = np.einsum("ni,nj->ij", centered, centered) / len(scores)
                simulated_scores = rng.multivariate_normal(
                    mean, covariance, size=(mask.sum(), draws_per_image),
                )
                simulated = np.einsum("...k,ck->...c", simulated_scores, H)
                gaussian[mask] = simulated[..., c] - simulated[..., rivals].max(axis=-1)
            yield t, y_test, fine_ids, real, gaussian
