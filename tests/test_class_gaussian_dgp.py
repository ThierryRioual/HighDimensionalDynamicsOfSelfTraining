import pytest
import torch

from src.config import DataConfig
from src.dgp import ClassGaussianMixture, IsotropicGaussian
from src.environment import ClassGaussianEnvironment, QuenchedEnvironment


def _geometry():
    means = torch.tensor([[1., 3.], [2., -1.], [-3., 2.]], dtype=torch.float64)
    roots = torch.tensor(
        [[[2., 0.], [0., 0.]], [[1., .5], [.5, 1.]], [[1., -1.], [-1., 1.]]],
        dtype=torch.float64,
    )
    return means, roots


def test_class_gaussian_design_conditioned_on_realized_types_and_drives():
    means, roots = _geometry()
    Y = torch.tensor([3, 1, 1, 2])
    Delta = torch.tensor([1, 0, 1, 0])
    environment = ClassGaussianEnvironment(means=means, covariance_roots=roots, Y=Y, Delta=Delta)
    dgp = ClassGaussianMixture(environment=environment, seed=6)
    noise = torch.tensor([[1., 4.], [0., 3.], [-2., 1.], [1., -2.]], dtype=torch.float64)
    initial_rng_state = dgp.rng.get_state().clone()

    X, U = dgp.sample_design(dgp.sample_environment(), noise=noise)

    expected = torch.stack([means[y - 1] / 2 ** .5 + roots[y - 1] @ u for y, u in zip(Y, noise)])
    torch.testing.assert_close(X, expected)
    assert torch.equal(U, noise)
    assert torch.equal(dgp.rng.get_state(), initial_rng_state)
    assert torch.equal(environment.observed_labels, torch.tensor([3, 0, 1, 0]))


def test_class_gaussian_joint_type_and_test_class_probabilities():
    means, roots = _geometry()
    probabilities = torch.tensor([[.3, 0.], [0., .2], [.1, .4]], dtype=torch.float64)
    n, seed = 19, 31
    dgp = ClassGaussianMixture(
        means=means,
        covariances=roots @ roots,
        n_train=n,
        type_probabilities=probabilities,
        n_test=8,
        test_class_probabilities=torch.tensor([0., 0., 1.]),
        seed=seed,
    )

    environment, X, X_test, Y_test = dgp.sample()

    generator = torch.Generator().manual_seed(seed)
    category = torch.multinomial(probabilities.flatten(), n, replacement=True, generator=generator)
    noise = torch.randn((n, 2), generator=generator, dtype=torch.float64)
    Y = category // 2 + 1
    expected = torch.stack([means[y - 1] / 2 ** .5 + roots[y - 1] @ u for y, u in zip(Y, noise)])
    torch.testing.assert_close(X, expected)
    assert torch.equal(environment.Y, Y)
    assert torch.equal(environment.Delta, (category % 2).bool())
    assert X_test.shape == (8, 2)
    assert torch.equal(Y_test, torch.full((8,), 3))


def test_same_drives_recover_signed_isotropic_design():
    mu = torch.tensor([0., -0., 1.5], dtype=torch.float64)
    Y = torch.tensor([-1., 1., -1., 1.])
    Delta = torch.tensor([1., 0., 0., 1.])
    sigma = .75
    binary_env = QuenchedEnvironment(mu, Y, Delta)
    class_env = ClassGaussianEnvironment(
        torch.stack((mu, -mu)), sigma * torch.eye(mu.numel()).expand(2, -1, -1),
        1 + (Y < 0).long(), Delta,
    )
    cfg = DataConfig(sigma, .3, .6, 1., lambda: 0.)
    binary = IsotropicGaussian(cfg, Y.numel(), mu.numel(), seed=14, environment=binary_env)
    mixture = ClassGaussianMixture(environment=class_env, seed=14)

    X_binary, U_binary = binary.sample_design(binary.sample_environment())
    X_class, U_class = mixture.sample_design(mixture.sample_environment())

    assert torch.equal(U_binary, U_class)
    assert torch.equal(binary.rng.get_state(), mixture.rng.get_state())
    torch.testing.assert_close(X_binary, X_class, atol=0., rtol=0.)
    signed = (3 - 2 * class_env.observed_labels) * class_env.Delta
    torch.testing.assert_close(binary_env.observed_labels, signed.to(dtype=Y.dtype), atol=0., rtol=0.)


def test_covariance_must_be_positive_semidefinite():
    means, roots = _geometry()
    covariances = roots @ roots
    covariances[0, 1, 1] = -.1
    with pytest.raises(ValueError, match="positive semidefinite"):
        ClassGaussianMixture(
            means=means, covariances=covariances, n_train=6,
            type_probabilities=torch.full((3, 2), 1 / 6),
        )
