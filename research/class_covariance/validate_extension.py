"""CPU float64 identity checks. Run from the repository root with
python -m research.class_covariance.validate_extension
"""

from math import sqrt

import torch

from src.algorithms import SelfTrainedGradientDescent
from src.config import AlgorithmConfig, DataConfig
from src.dgp import IsotropicGaussian
from src.environment import QuenchedEnvironment
from src.initialization import SelfTrainingInitialization
from src.objectives import Penalty


class SmoothPenalty(Penalty):
    def evaluate(self, w):
        return (w.square() / 2 + (1 - w.cos()) / 4).sum()

    def gradient(self, w):
        return w + w.sin() / 4


def check_projection_formulas(U, Omega, G, n, check):
    """Reconstruct each product from the two memory terms and realized remainder."""
    d = U.shape[1]
    Q = U @ Omega / sqrt(d)
    P = U.T @ G / sqrt(n)
    for t in range(G.shape[1]):
        past_omega = Omega[:, :t]
        past_g = G[:, :t]
        omega_inverse = torch.linalg.pinv(past_omega)
        g_inverse = torch.linalg.pinv(past_g)
        omega = Omega[:, t]
        g = G[:, t]
        omega_perp = omega - past_omega @ (omega_inverse @ omega)
        g_perp = g - past_g @ (g_inverse @ g)

        forward_mean = Q[:, :t] @ (omega_inverse @ omega)
        forward_mean += sqrt(n / d) * (g_inverse.T @ (P[:, :t].T @ omega_perp))
        remainder = U @ omega_perp / sqrt(d)
        check(Q[:, t], forward_mean + remainder - past_g @ (g_inverse @ remainder))

        current_omega = Omega[:, :t + 1]
        current_inverse = torch.linalg.pinv(current_omega)
        backward_mean = P[:, :t] @ (g_inverse @ g)
        backward_mean += sqrt(d / n) * (current_inverse.T @ (Q[:, :t + 1].T @ g_perp))
        remainder = U.T @ g_perp / sqrt(n)
        check(P[:, t], backward_mean + remainder - current_omega @ (current_inverse @ remainder))
    return Q, P


def check_trajectory(name, roots, U, env, init, pi=0.7):
    n, d = U.shape
    errors = []

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-9)
        errors.append((actual - expected).abs().max().item())

    X = env.Y[:, None] * env.mu / sqrt(d)
    for c, root in roots.items():
        X[env.Y == c] += U[env.Y == c] @ root
    if name == "equal spheres":
        data = DataConfig(0.8, 0.5, env.rho, n / d, lambda: 0.0)
        generator = IsotropicGaussian(data, n, d, environment=env)
        original, _ = generator.sample_design(env, noise=U)
        check(X, original)

    cfg = AlgorithmConfig(4, 0.45, 0.06, pi, positive_margin=0.7,
                          negative_margin=-0.4, penalty_function=SmoothPenalty())
    learner = SelfTrainedGradientDescent(cfg).fit(X, env.Delta * env.Y, init)
    records = learner.update_records_
    W = torch.stack(learner.weight_history_, dim=1)
    bias = torch.stack([step.bias for step in records] + [learner.bias])
    scores = torch.stack([step.scores for step in records], dim=1)
    labels = torch.where(scores >= 0, 1.0, -1.0)
    selected = (scores <= cfg.negative_margin) | (scores >= cfg.positive_margin)
    G = -env.Delta[:, None] * env.Y[:, None] * torch.sigmoid(-env.Y[:, None] * scores) / env.rho
    G -= pi * (1 - env.Delta[:, None]) * selected * labels * torch.sigmoid(-labels * scores) / (1 - env.rho)
    check(torch.stack([step.g for step in records], dim=1), -cfg.step_size * G)
    check(torch.stack([step.omega for step in records]), selected[env.Delta == 0].to(U).mean(dim=0))
    check(bias[1:], bias[:-1] - cfg.step_size * G.mean(dim=0))

    gradient = env.mu[:, None] * (env.Y @ G / n) + cfg.penalty_param * (W[:, :-1] + W[:, :-1].sin() / 4)
    for c, root in roots.items():
        rows = env.Y == c
        omega = root @ W[:, :-1]
        Q, P = check_projection_formulas(U[rows], omega, G[rows], n, check)
        check(scores[rows], bias[:-1] + c * env.mu @ W[:, :-1] / d + Q)
        gradient += root @ P / sqrt(n / d)

        # The first backward conditional mean is the parallel part of p^0.
        unit = omega[:, 0] / omega[:, 0].norm()
        first_mean = omega[:, 0] * (Q[:, 0] @ G[rows, 0]) / (sqrt(n / d) * omega[:, 0].square().sum())
        check(first_mean, unit * (unit @ P[:, 0]))
    check(W[:, 1:], W[:, :-1] - cfg.step_size * gradient)
    print(f"{name:20s} maximum absolute discrepancy {max(errors):.3e}")


def main():
    rng = torch.Generator().manual_seed(20261201)
    n, d = 47, 24
    U = torch.randn(n, d, generator=rng, dtype=torch.float64)
    index = torch.arange(n)
    env = QuenchedEnvironment(torch.linspace(-1.5, 1.5, d), torch.where(index % 3 == 0, -1, 1),
                              ((index % 3 != 0) & (index % 4 != 0)).double())
    init = SelfTrainingInitialization(-0.1, torch.linspace(-0.4, 1.8, d))
    identity = torch.eye(d)
    left = torch.diag(torch.linspace(0.5, 1.4, d))
    right = torch.diag(torch.linspace(1.6, 0.7, d))
    rotation, _ = torch.linalg.qr(torch.randn(d, d, generator=rng))
    dense = rotation @ right @ rotation.T
    covariance_plus = left @ left
    covariance_minus = dense @ dense
    assert (covariance_plus @ covariance_minus - covariance_minus @ covariance_plus).norm() > 0.1

    check_trajectory("equal spheres", {1: 0.8 * identity, -1: 0.8 * identity}, U, env, init)
    check_trajectory("unequal spheres", {1: 0.65 * identity, -1: 1.3 * identity}, U, env, init)
    check_trajectory("diagonal", {1: left, -1: right}, U, env, init)
    check_trajectory("noncommuting", {1: left, -1: dense}, U, env, init)
    support = identity.clone()
    support[:d // 3, :d // 3] = 0
    check_trajectory("singular pair", {1: support @ left @ support,
                                       -1: support @ dense @ support}, U, env, init)
    # All negative rows are unlabeled, so this setting has an identically zero residual block.
    check_trajectory("inert negative block", {1: left, -1: dense}, U, env, init, pi=0.0)

    cfg = AlgorithmConfig(1, 0.1, 0.1, 0.6, negative_margin=-0.5, positive_margin=0.75)
    X = torch.tensor([[-0.5], [0.0], [0.75], [1.0]])
    record = SelfTrainedGradientDescent(cfg).fit(
        X, torch.tensor([0, 0, 0, 1]), SelfTrainingInitialization(0, torch.ones(1))
    ).update_records_[0]
    torch.testing.assert_close(record.selection, torch.tensor([1., 0., 1., 0.]))
    torch.testing.assert_close(record.pseudo_labels, torch.tensor([-1., 1., 1., 1.]))
    print("Inclusive thresholds and positive sign at zero verified.")


if __name__ == "__main__":
    main()
