"""Exercise the shared self-training entry points from the Gaussian design."""

import math

import torch

from src.algorithms import SelfTrainedGradientDescent
from src.asymptotics import ClassGaussianReference
from src.callbacks import TestEvaluatorCallback as BinaryEvaluator
from src.config import AlgorithmConfig, MulticlassAlgorithmConfig
from src.dgp import ClassGaussianMixture
from src.environment import ClassGaussianEnvironment
from src.initialization import SelfTrainingInitialization


def test_two_class_contrasts_recover_the_original_binary_trajectory():
    d = 6
    labels = torch.tensor([1, 2, 1, 1, 2, 2] * 4)
    supervision = torch.tensor([1, 1, 0, 1, 0, 0] * 4)
    mu = torch.linspace(-1., 1., d)
    sigma, prior = .85, .6
    env = ClassGaussianEnvironment(
        torch.stack((mu, -mu)), (sigma * torch.eye(d)).expand(2, d, d), labels, supervision,
    )
    _, X, X_test, test_labels = ClassGaussianMixture(
        environment=env, n_test=19, test_class_probabilities=torch.tensor([prior, 1 - prior]), seed=83,
    ).sample()
    signed_labels = 3 - 2 * labels
    observed = torch.where(supervision == 1, signed_labels, 0)
    w0, b0 = mu / 2., .27
    eta, ridge, pseudo_weight = .4, .17, .6
    upper, lower = .29, -.43
    hidden = supervision == 0
    binary_metrics = BinaryEvaluator(
        X_unl=X[hidden], Y_unl=signed_labels[hidden], X_test=X_test, Y_test=3 - 2 * test_labels,
        mu=mu, sigma=sigma, p=prior,
        metrics={"population_error", "test_error", "unl_usage", "unl_selected_error",
                 "unl_mean_residual", "unl_label_residual_alignment"},
    )
    binary = SelfTrainedGradientDescent(AlgorithmConfig(
        4, eta, ridge, pseudo_weight, positive_margin=upper, negative_margin=lower,
    ), callback=binary_metrics).fit(X, observed, SelfTrainingInitialization(b0, w0))
    scale = math.sqrt(2.)
    contrast_metrics = []

    def evaluate_contrasts(learner, t):
        weight, bias = learner.weights[:, 0], learner.bias[0]
        selected = learner.selection_mask(learner.decision_function(X[hidden])) > 0
        wrong = learner.predict(X[hidden]) != labels[hidden]
        residual = scale * learner.update_records_[t - 1].g[hidden, 0] if t else torch.zeros_like(
            signed_labels[hidden], dtype=weight.dtype,
        )
        mean = env.means @ weight / d + bias
        std = torch.linalg.vector_norm(env.covariance_roots @ weight, dim=1) / math.sqrt(d)
        class_errors = torch.special.ndtr(weight.new_tensor([-1., 1.]) * mean / std)
        contrast_metrics.append({
            "test_error": (learner.predict(X_test) != test_labels).double().mean(),
            "population_error": weight.new_tensor([prior, 1 - prior]) @ class_errors,
            "unl_usage": selected.double().mean(),
            "unl_selected_error": (selected & wrong).double().mean(),
            "unl_mean_residual": residual.mean(),
            "unl_label_residual_alignment": (signed_labels[hidden] * residual).mean(),
            "bias_term": scale * bias,
            "weight_vector_norm": scale * torch.linalg.vector_norm(weight) / math.sqrt(d),
            "weight_signal_alignment": scale * torch.dot(mu, weight) / d,
        })

    # For K=2 the raw margin is sqrt(2) times the contrast score. Halve the
    # step size and double the ridge coefficient to preserve the raw update.
    contrasts = SelfTrainedGradientDescent(MulticlassAlgorithmConfig(
        4, eta / 2., 2. * ridge, pseudo_weight, probability_thresholds=(1 / (1 + math.exp(-upper)), 1 / (1 + math.exp(lower))),
    ), callback=evaluate_contrasts).fit(X, env.observed_labels, SelfTrainingInitialization(
        torch.tensor([b0 / scale]), w0[:, None] / scale,
    ))

    assert len(binary.update_records_) == len(contrasts.update_records_) == 4
    for original, transformed in zip(binary.update_records_, contrasts.update_records_):
        assert original.t == transformed.t
        torch.testing.assert_close(scale * transformed.weight[:, 0], original.weight)
        torch.testing.assert_close(scale * transformed.bias[0], original.bias)
        torch.testing.assert_close(scale * transformed.scores.squeeze(-1), original.scores)
        torch.testing.assert_close(scale * transformed.g.squeeze(-1), original.g)
        torch.testing.assert_close(scale * transformed.bias_residual[:, 0], original.bias_residual)
        assert torch.equal(transformed.selection, original.selection)
        assert torch.equal(transformed.omega, original.omega)
        accepted = original.selection.to(torch.bool)
        assert torch.equal(transformed.pseudo_labels[accepted],
                           (3 - original.pseudo_labels[accepted]) / 2)
    torch.testing.assert_close(scale * contrasts.weights.squeeze(-1), binary.weights)
    torch.testing.assert_close(scale * contrasts.bias.squeeze(-1), binary.bias)
    torch.testing.assert_close(scale * contrasts.decision_function(X).squeeze(-1),
                               binary.decision_function(X))
    assert len(binary.weight_history_) == len(contrasts.weight_history_) == 5
    torch.testing.assert_close(scale * torch.stack(contrasts.weight_history_)[..., 0],
                               torch.stack(binary.weight_history_))
    assert torch.equal(3 - 2 * contrasts.predict(X), binary.predict(X))
    assert len(contrast_metrics) == 5
    exact_metrics = {"test_error", "unl_usage", "unl_selected_error"}
    for metric in contrast_metrics[0]:
        actual = torch.stack([row[metric] for row in contrast_metrics])
        expected = actual.new_tensor(binary_metrics.history_[metric])
        if metric in exact_metrics:
            assert torch.equal(actual, expected), metric
        else:
            torch.testing.assert_close(actual, expected, msg=metric)
    assert any(0. < rate < 1. for rate in binary_metrics.history_["unl_usage"])
    assert any(0. < wrong < selected for wrong, selected in zip(
        binary_metrics.history_["unl_selected_error"], binary_metrics.history_["unl_usage"],
    ))


def test_unequal_class_covariances_through_finite_training_and_reference():
    d, K, T = 6, 3, 2
    rng = torch.Generator().manual_seed(48)
    means = torch.randn(K, d, generator=rng)
    factors = torch.randn(K, d, d, generator=rng)
    covariances = factors @ factors.mT / d
    dgp = ClassGaussianMixture(
        means=means, covariances=covariances, n_train=97, n_test=11, seed=81,
        type_probabilities=torch.tensor([[.24, .07], [.16, .09], [.31, .13]]),
    )
    env, X, X_test, _ = dgp.sample()
    cfg = MulticlassAlgorithmConfig(T, (.26, .15), .14, .65, probability_thresholds=(.54, .56, .58))
    W0 = torch.randn(d, K - 1, generator=rng)
    b0 = torch.tensor([.12, -.23])
    learner = SelfTrainedGradientDescent(cfg).fit(X, env.observed_labels,
                                                SelfTrainingInitialization(b0, W0))
    reference = ClassGaussianReference(env, cfg, W0, b0, feature_replicas=3,
                                       row_particles_per_type=43, mc_seed=82).compute_trajectory()

    assert len(learner.weight_history_) == len(reference.weight) == len(reference.scores) == T + 1
    assert len(reference.residual) == len(reference.backward_noise) == T
    assert learner.decision_function(X_test).shape == (11, K - 1)
    assert torch.all((learner.predict(X_test) >= 1) & (learner.predict(X_test) <= K))
    torch.testing.assert_close(reference.type_probabilities, env.type_probabilities)
    torch.testing.assert_close(reference.class_overlaps(0, 0), W0.T @ covariances @ W0 / d)

    for t in range(T + 1):
        q, scores, weight = reference.forward_noise[t], reference.scores[t], reference.weight[t]
        shift = reference.bias[t] + means @ weight.mean(dim=0) / d
        torch.testing.assert_close(scores - q, shift[:, None, None, :].expand_as(scores))
