"""Gaussian histories follow component marks while the learner uses coarse labels."""

import math

import pytest
import torch

from src.config import MulticlassAlgorithmConfig
from src.dgp import ClassGaussianMixture
from src.environment import ClassGaussianEnvironment, symmetric_psd_root
from src.evaluation import evaluate_reference_trajectory
from src.gaussian_reference import ClassGaussianReference


@pytest.fixture
def environment():
    component_ids = torch.tensor([3, 1, 2, 3, 1, 1, 3])
    component_classes = torch.tensor([1, 1, 2, 2])
    means = torch.tensor([
        [.2, .8, -.1], [.3, -.8, .1], [-.6, .3, .5], [-.4, .4, .3],
    ], dtype=torch.float64)
    roots = torch.stack([
        torch.eye(3), torch.diag(torch.tensor([.4, .7, 1.2])),
        torch.tensor([[1.1, .3, 0.], [.3, 1.1, 0.], [0., 0., .5]]),
        torch.eye(3) * .5,
    ]).to(means)
    return ClassGaussianEnvironment(
        means, roots, component_classes[component_ids - 1], torch.tensor([1, 1, 0, 0, 0, 1, 1]),
        component_ids=component_ids, component_classes=component_classes,
    )


def test_component_design_preserves_coarse_labels_and_sampling(environment):
    env = environment
    assert env.n_components == 4
    assert env.K == 2
    torch.testing.assert_close(env.component_probabilities, env.means.new_tensor([[1, 2], [1, 0], [1, 2], [0, 0]]) / 7)
    torch.testing.assert_close(env.type_probabilities, env.means.new_tensor([[2, 2], [1, 2]]) / 7)
    assert torch.equal(env.observed_labels, torch.tensor([2, 1, 0, 0, 0, 1, 2]))

    sampler = ClassGaussianMixture(
        environment=env, n_test=12, test_class_probabilities=torch.tensor([1., 0.]), seed=64,
    )
    generator = torch.Generator().manual_seed(64)
    X, U = sampler.sample_design(env)
    expected_U = torch.randn((env.n, env.d), dtype=env.means.dtype, generator=generator)
    assert torch.equal(U, expected_U)
    components = env.component_ids - 1
    expected = env.means[components] / math.sqrt(env.d)
    expected = expected + (env.covariance_roots[components] @ expected_U[..., None]).squeeze(-1)
    torch.testing.assert_close(X, expected)

    X_test, Y_test = sampler.sample_test()
    test_components = torch.multinomial(env.means.new_tensor([.75, .25, 0., 0.]), 12, True, generator=generator)
    test_noise = torch.randn((12, env.d), dtype=env.means.dtype, generator=generator)
    expected = env.means[test_components] / math.sqrt(env.d)
    expected = expected + (env.covariance_roots[test_components] @ test_noise[..., None]).squeeze(-1)
    torch.testing.assert_close(X_test, expected)
    assert torch.equal(Y_test, torch.ones_like(Y_test))

    with pytest.raises(ValueError, match="component classes must agree with Y"):
        ClassGaussianEnvironment(
            env.means, env.covariance_roots, env.Y, env.Delta,
            component_ids=env.component_ids, component_classes=3 - env.component_classes,
        )


def test_component_reference_uses_coarse_residuals_and_total_sample_mass(environment):
    env = environment
    cfg = MulticlassAlgorithmConfig(1, .3, 0., .75, probability_thresholds=(.525, .545))
    replicas, particles, seed = 2, 31, 82
    initial = env.means.new_tensor([[1.], [.2], [-.4]])
    bias = env.means.new_tensor([-.1])
    ref = ClassGaussianReference(env, cfg, initial, bias, replicas, particles, seed).compute_trajectory()
    assert ref.scores[1].shape == (4, 2, particles, 1)
    torch.testing.assert_close(ref.type_probabilities, env.component_probabilities)
    torch.testing.assert_close(ref.component_classes, env.component_classes)

    generator = torch.Generator().manual_seed(seed)
    active = (env.component_probabilities.sum(dim=1) > 0).nonzero().flatten()
    grams, row_products, gradients = [], [], []
    for c in active:
        omega = env.covariance_roots[c] @ initial
        gram = omega.T @ omega / env.d
        forward = torch.randn((2, particles, 1), generator=generator, dtype=initial.dtype) * gram.sqrt()
        scores = forward + bias + env.means[c] @ initial / env.d
        torch.testing.assert_close(ref.scores[0][c], scores)

        pseudo, _ = cfg.teacher(scores[0])
        true = env.component_classes[c].expand(particles)
        unlabeled = cfg.pseudo_label_param * cfg.loss_function.gradient(scores[0], pseudo) / (1 - env.rho)
        labeled = cfg.loss_function.gradient(scores[1], true) / env.rho
        gradient = torch.stack((unlabeled, labeled))
        torch.testing.assert_close(ref.residual[0][c], gradient)

        masses = env.component_probabilities[c, :, None, None] / particles
        weighted = masses * gradient
        torch.testing.assert_close(ref.class_feedback[0][c], weighted.sum(dim=(0, 1)))
        qg = (forward * weighted).sum().reshape(1, 1)
        gg = (gradient * weighted).sum().reshape(1, 1)
        grams.append((omega, gram))
        row_products.append((qg, gg))
        gradients.append(weighted.sum(dim=(0, 1)))

    sqrt_delta = math.sqrt(env.n / env.d)
    noise_gradients = []
    for c, (omega, gram), (qg, gg) in zip(active, grams, row_products):
        drive = torch.randn((replicas, env.d, 1), generator=generator, dtype=initial.dtype)
        backward = sqrt_delta * omega @ torch.linalg.solve(gram, qg) + drive @ symmetric_psd_root(gg)
        torch.testing.assert_close(ref.backward_noise[0][c], backward)
        noise_gradients.append(env.covariance_roots[c] @ backward)

    mean_gradient = env.means[active].T @ torch.stack(gradients)
    torch.testing.assert_close(ref.weight[1], initial - cfg.step_size * (mean_gradient + sum(noise_gradients) / sqrt_delta))
    torch.testing.assert_close(ref.bias[1], bias - cfg.step_size * sum(gradients))
    assert torch.count_nonzero(ref.scores[1][3]) == torch.count_nonzero(ref.backward_noise[0][3]) == 0

    design, _ = ClassGaussianMixture(environment=env).sample_design(env)
    snapshot = evaluate_reference_trajectory(ref, cfg, env, design, env.Y)[0]
    assert snapshot.confusion.shape == (env.K, env.K)
    assert snapshot.test_count == replicas * env.n
    assert snapshot.selection.unlabeled_mass == pytest.approx(1 - env.rho)
    means = bias + env.means @ initial / env.d
    variances = (env.covariance_roots @ initial).square().sum(dim=1) / env.d
    class1_mean = .75 * means[0] + .25 * means[1]
    class1_variance = .75 * variances[0] + .25 * variances[1] + .75 * .25 * (means[0] - means[1]).square()
    torch.testing.assert_close(snapshot.model_score_moments.means, torch.stack((class1_mean, means[2])))
    torch.testing.assert_close(snapshot.model_score_moments.covariances[:, 0], torch.stack((class1_variance, variances[2])))
