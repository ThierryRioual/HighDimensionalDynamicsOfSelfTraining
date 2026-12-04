"""Check fitting and diagnostics for the raw class-covariance comparison."""

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from experiments._raw_gaussian import compare_raw_binary_gaussian
from src.config import AlgorithmConfig
from src.initialization import SelfTrainingInitialization


def test_raw_gaussian_fits_separate_covariances_and_preserves_checkpoint_units():
    generator = torch.Generator().manual_seed(41)
    X = torch.randn(24, 6, generator=generator)
    X[:15] += 2.
    X[15:] *= 2.
    y = torch.tensor([1.] * 15 + [-1.] * 9)
    observed = y.clone()
    observed[~(torch.arange(len(y)) % 3 == 0)] = 0.
    X_test = torch.randn(12, 6, generator=generator)
    y_test = torch.tensor([1.] * 8 + [-1.] * 4)
    weight = torch.randn(6, generator=generator)
    bias, prior, particles, replicas = .4, .6, 25, 4
    cfg = AlgorithmConfig(3, .1, .1, 1., positive_margin=.5, negative_margin=-.8)

    result = compare_raw_binary_gaussian(
        X, observed, y, X_test, y_test, cfg=cfg,
        initialization=SelfTrainingInitialization(bias, weight), positive_prior=prior,
        gaussian_seed=10, reference_seed=11, row_particles_per_type=particles,
        feature_replicas=replicas, checkpoints=(0, 3),
    )

    groups = [X[y == sign] for sign in (1, -1)]
    means = [group.mean(dim=0) for group in groups]
    expected_traces = [group.var(dim=0, correction=0).sum().item() for group in groups]
    np.testing.assert_allclose(result["class_covariance_traces"], expected_traces)
    assert result["signal_energy"] == pytest.approx(((means[0] - means[1]) / 2).square().sum().item())
    assert result["rank_tol"] == 1e-8
    assert result["feature_truncations"] == result["row_truncations"] == 0

    trajectories, snapshots = result["trajectories"], result["distribution_snapshots"]
    raw_initial = snapshots["real"][0]
    np.testing.assert_allclose(raw_initial["scores"], X @ weight / np.sqrt(X.shape[1]) + bias)
    np.testing.assert_allclose(raw_initial["weights"], weight)
    effective_initial = snapshots["effective"][0]
    np.testing.assert_allclose(effective_initial["weights"].reshape(replicas, -1), weight.expand(replicas, -1))
    expected_masses = np.array([10, 5, 6, 3]) / len(y)
    np.testing.assert_allclose(effective_initial["score_weights"].reshape(4, particles).sum(axis=1), expected_masses)

    comparisons = list(trajectories.values())
    gaussian_means = [(mean @ weight / np.sqrt(X.shape[1]) + bias).item() for mean in means]
    gaussian_scales = [(group @ weight / np.sqrt(X.shape[1])).std(correction=0).item() for group in groups]
    expected_risk = prior * ndtr(-gaussian_means[0] / gaussian_scales[0]) + (1 - prior) * ndtr(
        gaussian_means[1] / gaussian_scales[1],
    )
    for rows in comparisons:
        assert rows[0]["gaussian_population_error"] == pytest.approx(expected_risk)
        assert rows[0]["real_test_error"] == pytest.approx(comparisons[0][0]["test_error"])
        assert rows[0]["common_coverage"] == pytest.approx(comparisons[0][0]["coverage"])

    terminal = snapshots["effective"][3]
    scores = terminal["scores"].reshape(2, 2, particles)[:, 0]
    masses = terminal["score_weights"].reshape(2, 2, particles)[:, 0]
    selected = (scores >= cfg.positive_margin) | (scores <= cfg.negative_margin)
    wrong = (scores >= 0) != np.array([[True], [False]])
    assert comparisons[2][-1]["coverage"] == pytest.approx((masses * selected).sum() / masses.sum())
    assert comparisons[2][-1]["selected_error_fraction"] == pytest.approx(
        (masses * selected * wrong).sum() / masses.sum(),
    )
