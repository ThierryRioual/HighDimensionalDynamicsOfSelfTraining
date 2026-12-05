"""Snapshot diagnostics on empirical scores and on Gaussian reference replicas."""

import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt

from experiments.plotting import plot_trajectory_comparison
from src.algorithms import SelfTrainedGradientDescent
from src.asymptotics import ClassGaussianReference
from src.callbacks import TestEvaluatorCallback as EvaluatorCallback
from src.config import MulticlassAlgorithmConfig
from src.dgp import ClassGaussianMixture
from src.environment import ClassGaussianEnvironment
from src.evaluation import (
    evaluate_finite_trajectory, evaluate_reference_trajectory, evaluate_snapshot,
    gaussian_score_moments, scalar_time_series,
)
from src.initialization import SelfTrainingInitialization


def test_confusion_score_moments_and_pseudo_label_denominators():
    cfg = MulticlassAlgorithmConfig(0, .2, 0., .5, probability_thresholds=(.6, .6, .6))
    test_scores = torch.tensor([[1., 0.], [3., 0.], [-1., 0.], [1., 0.], [0., -1.]])
    test_labels = torch.tensor([1, 1, 2, 3, 3])
    unlabeled_scores = torch.tensor([[2., 0.], [-2., 0.], [0., 0.], [0., -1.]])
    unlabeled_labels = torch.tensor([1, 1, 2, 1])
    weights = torch.tensor([.1, .2, .3, .4])
    result = evaluate_snapshot(cfg, test_scores=test_scores, test_labels=test_labels,
                               unlabeled_scores=unlabeled_scores, unlabeled_labels=unlabeled_labels,
                               unlabeled_weights=weights)

    assert result.test_count == 5
    assert result.test_error == pytest.approx(1 / 5)
    assert result.confusion.tolist() == [[2, 0, 0], [0, 1, 0], [1, 0, 1]]
    torch.testing.assert_close(result.test_score_moments.means, torch.tensor([[2., 0.], [-1., 0.], [.5, -.5]]))
    torch.testing.assert_close(result.test_score_moments.covariances, torch.tensor([
        [[1., 0.], [0., 0.]], [[0., 0.], [0., 0.]], [[.25, .25], [.25, .25]],
    ]))
    selection = result.selection
    assert selection.unlabeled_mass == pytest.approx(1.)
    assert selection.selected_mass == pytest.approx(.7)
    assert selection.incorrect_selected_mass == pytest.approx(.6)
    assert selection.selection_rate == pytest.approx(.7)
    assert selection.selected_error_fraction == pytest.approx(.6)
    assert selection.pseudo_label_error == pytest.approx(6 / 7)

    empty = evaluate_snapshot(cfg, test_scores=test_scores[:3], test_labels=test_labels[:3],
                              unlabeled_scores=unlabeled_scores[2:3], unlabeled_labels=unlabeled_labels[2:3])
    assert empty.confusion[2].sum() == empty.selection.selected_mass == 0
    assert torch.isnan(empty.test_score_moments.means[2]).all()
    assert torch.isnan(empty.test_score_moments.covariances[2]).all()
    assert empty.selection.selected_error_fraction == 0.
    assert np.isnan(empty.selection.pseudo_label_error)


def test_gaussian_score_moments_include_within_and_between_replica_covariance():
    means = torch.tensor([[1., 2.], [-1., 1.], [0., 0.]])
    roots = torch.tensor([[[1., 1.], [1., 1.]], [[1., 0.], [0., 2.]], [[0., 0.], [0., 0.]]])
    bias = torch.tensor([.1, -.2])
    weight = torch.eye(2)
    covariances = roots @ roots

    single = gaussian_score_moments(weight, bias, means, roots)
    torch.testing.assert_close(single.means, bias + .5 * means)
    torch.testing.assert_close(single.covariances, .5 * covariances)

    mixture = gaussian_score_moments(torch.stack((weight, 2 * weight)), bias, means, roots)
    torch.testing.assert_close(mixture.means, bias + .75 * means)
    torch.testing.assert_close(mixture.covariances, 1.25 * covariances + means[:, :, None] * means[:, None, :] / 16)


def test_finite_and_reference_holdout_evaluation_feeds_existing_plotter():
    d = 4
    rng = torch.Generator().manual_seed(51)
    means = torch.randn(3, d, generator=rng)
    roots = torch.diag_embed(torch.tensor([[1., .6, .8, 1.1], [.7, 1.2, 1.1, .9], [1.2, .8, .6, .7]]))
    labels = torch.tensor([1, 1, 2, 2, 2, 3, 3, 3, 3])
    env = ClassGaussianEnvironment(means, roots, labels, torch.tensor([1, 0, 1, 0, 0, 1, 0, 0, 0]))
    _, X, X_test, Y_test = ClassGaussianMixture(environment=env, n_test=17, seed=53).sample()
    cfg = MulticlassAlgorithmConfig(1, .2, .31, .6, probability_thresholds=(.56, .60, .64))
    weight, bias = torch.randn(d, 2, generator=rng), torch.tensor([.1, .2])
    callback = EvaluatorCallback(
        X_unl=X[env.I_U], Y_unl=env.Y[env.I_U], X_test=X_test, Y_test=Y_test,
        metrics={"test_error", "unl_usage", "unl_pseudo_label_error", "unl_selected_error"},
    )
    learner = SelfTrainedGradientDescent(cfg, callback=callback).fit(
        X, env.observed_labels, SelfTrainingInitialization(bias, weight),
    )
    reference = ClassGaussianReference(env, cfg, weight, bias, feature_replicas=3,
                                       row_particles_per_type=32, mc_seed=59).compute_trajectory()
    finite = evaluate_finite_trajectory(learner, X, env, X_test, Y_test)
    effective = evaluate_reference_trajectory(reference, cfg, env, X_test, Y_test)

    assert len(finite) == len(effective) == 2
    assert finite[0].test_count == len(Y_test) and effective[0].test_count == 3 * len(Y_test)
    assert torch.equal(effective[0].confusion, 3 * finite[0].confusion)
    torch.testing.assert_close(effective[0].test_score_moments.covariances, finite[0].test_score_moments.covariances)
    torch.testing.assert_close(effective[0].model_score_moments.means, finite[0].model_score_moments.means)
    assert finite[1].selection.unlabeled_mass == env.M
    assert effective[1].selection.unlabeled_mass == pytest.approx(env.M / env.n)
    for t, snapshot in enumerate(effective):
        selected = cfg.selection_mask(reference.scores[t][:, 0]).mean(dim=-1)
        assert snapshot.selection.selection_rate == pytest.approx(float(selected @ env.type_probabilities[:, 0]) / (1 - env.rho))

    results = {"iterations": [0, 1], "finite": scalar_time_series(finite), "reference": scalar_time_series(effective)}
    for callback_key, key in (("test_error", "test_error"), ("unl_usage", "selection_rate"),
                              ("unl_pseudo_label_error", "pseudo_label_error"),
                              ("unl_selected_error", "selected_error_fraction")):
        np.testing.assert_array_equal(callback.history_[callback_key], results["finite"][key][0])
    metrics = ["test_error", "selection_rate", "pseudo_label_error"]
    fig, axes = plot_trajectory_comparison(results, metrics, [("finite", "Finite", "blue"),
                                                              ("reference", "Reference", "orange")], median_only=True)
    try:
        for axis, metric in zip(axes.flat, metrics):
            for line, method in zip(axis.lines[::2], ("finite", "reference")):
                np.testing.assert_array_equal(line.get_xdata(), [0, 1])
                np.testing.assert_allclose(line.get_ydata(), results[method][metric][0], equal_nan=True)
    finally:
        plt.close(fig)
