"""Compare the weighted coordinate solver with the manuscript's raw kernels."""

import math
from dataclasses import replace

import pytest
import torch

from src.asymptotics import ClassGaussianReference, MacroscopicStateEvolution
from src.config import AlgorithmConfig, DataConfig, MulticlassAlgorithmConfig
from src.environment import ClassGaussianEnvironment
from src.gaussian_reference import _MatrixBasis


def _assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=3e-11, atol=3e-12)


def _raw_project(history, query, product):
    gram = product(history, history)
    alpha = torch.linalg.solve(gram, product(history, query))
    return gram, alpha, query - history @ alpha


def _root(cov):
    values, vectors = torch.linalg.eigh(cov)
    return vectors @ torch.diag(values.clamp_min(0).sqrt()) @ vectors.T


class _RowPenalty:
    def gradient(self, weight):
        assert weight.ndim == 2
        return weight / (1 + weight.square().sum(dim=1, keepdim=True)).sqrt()


def test_zero_updates_reveal_scores_without_committing_a_history():
    d, channels, replicas, particles, seed = 2, 2, 3, 5, 711
    means = torch.tensor([[.2, -.3], [-.1, .7], [.4, .5]])
    roots = torch.stack([torch.diag(torch.tensor([scale, .5])) for scale in (.6, 1., 1.3)])
    env = ClassGaussianEnvironment(means, roots, torch.tensor([1, 1, 2, 3, 3]),
                                   torch.tensor([0, 1, 1, 0, 1]))
    # Initial queries have one zero column, so their history Gram is singular.
    initial = torch.tensor([[1., 0.], [-.2, 0.]])
    bias = torch.tensor([.1, -.2])
    cfg = MulticlassAlgorithmConfig(0, .2, .1, .7, probability_thresholds=(.59, .55, .57))
    ref = ClassGaussianReference(env, cfg, initial, bias, replicas, particles, seed).compute_trajectory()

    assert len(ref.weight) == len(ref.bias) == len(ref.scores) == len(ref.forward_noise) == 1
    assert len(ref.selection_rate) == 1
    assert ref.residual == ref.backward_noise == ref.class_feedback == ()
    assert ref.feature_gram_minima.shape == ref.row_gram_minima.shape == (0, 3)
    _assert_close(ref.weight[0], initial.expand(replicas, d, channels))
    _assert_close(ref.bias[0], bias)

    generator = torch.Generator().manual_seed(seed)
    for c, root in enumerate(roots):
        omega = root @ initial
        scale = omega[:, 0].norm() / math.sqrt(d)
        drives = torch.randn((2 * particles, channels), generator=generator).reshape(2, particles, channels)
        q = drives * torch.stack((scale, scale.new_zeros(())))
        _assert_close(ref.forward_noise[0][c], q)
        _assert_close(ref.scores[0][c], q + bias + means[c] @ initial / d)


def test_pooled_zero_updates_preserve_terminal_diagnostics_with_rank_zero():
    data = DataConfig(1.2, .35, .6, 2.7, lambda: 1.)
    cfg = AlgorithmConfig(0, .3, .1, .5, margin_threshold=.4)
    initial = torch.zeros(7)
    ref = MacroscopicStateEvolution(data, cfg, mc_seed=159, initial_weight=initial, K_w=7, K_g=11)
    ref.compute_trajectory()

    view = ref.theorem_trajectory
    assert len(view.W) == len(view.Q) == len(view.R) == 1
    assert view.G == view.P == ()
    assert ref.weight_rank == [0]
    assert ref.weight_rank_truncated == [False]
    assert ref.residual_rank == [1]
    _assert_close(view.W[0], initial)
    _assert_close(view.Q[0], torch.zeros_like(ref.label))
    _assert_close(view.R[0], torch.zeros_like(ref.label))
    g = -ref.label * ref.indicator / (2 * data.supervision_ratio)
    _assert_close(ref.residual[0], g)
    _assert_close(ref.backward_noise[0], g.square().mean().sqrt() * ref.parameter_innovations[0])


def test_first_update_decomposes_into_class_weighted_memory_and_innovation():
    d, channels, replicas, particles, seed = 4, 2, 2, 13, 209
    means = torch.tensor([[.4, .2, -.1, .6], [-.3, .4, .3, .2], [.2, -.5, .7, -.3]])
    roots = torch.diag_embed(torch.tensor([[1., .7, .8, .9], [.5, .8, 1.1, .6], [.7, .6, 1., 1.2]]))
    labels = torch.repeat_interleave(torch.arange(1, 4), torch.tensor([3, 4, 5]))
    supervised = torch.tensor([0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1])
    env = ClassGaussianEnvironment(means, roots, labels, supervised)
    initial = torch.tensor([[.7, -.4], [.5, .8], [-.4, .2], [.2, -.5]])
    bias = torch.tensor([.2, -.1])
    eta = .31
    cfg = MulticlassAlgorithmConfig(1, eta, 0., 0., probability_thresholds=(.55, .59, .64))
    ref = ClassGaussianReference(env, cfg, initial, bias, replicas, particles, seed).compute_trajectory()

    generator = torch.Generator().manual_seed(seed)
    n = labels.numel()
    sqrt_delta = math.sqrt(n / d)
    rho = supervised.sum() / n
    helmert = torch.tensor([[1., 1.], [-1., 1.], [0., -2.]]) / torch.tensor([2., 6.]).sqrt()
    moments = []
    for c, root in enumerate(roots):
        omega = root @ initial
        gram = omega.T @ omega / d
        q = (torch.randn((2 * particles, channels), generator=generator) @ _root(gram)).reshape(
            2, particles, channels
        )
        r = q + bias + means[c] @ initial / d
        _assert_close(ref.forward_noise[0][c], q)
        _assert_close(ref.scores[0][c], r)

        gradient = ((r[1] @ helmert.T).softmax(dim=1) @ helmert - helmert[c]) / rho
        _assert_close(ref.residual[0][c, 0], torch.zeros_like(gradient))
        _assert_close(ref.residual[0][c, 1], gradient)
        supervised_mass = ((labels == c + 1) & supervised.bool()).sum() / n
        gamma = supervised_mass * gradient.mean(dim=0)
        qg = supervised_mass * (q[1].T @ gradient) / particles
        gg = supervised_mass * (gradient.T @ gradient) / particles
        _assert_close(ref.class_feedback[0][c], gamma)
        moments.append((omega, gram, qg, gg, gamma))

    feedback, noise = [], []
    for c, (omega, gram, qg, gg, gamma) in enumerate(moments):
        memory = sqrt_delta * omega @ torch.linalg.solve(gram, qg)
        drives = torch.randn((replicas * d, channels), generator=generator)
        innovation = (drives @ _root(gg)).reshape(replicas, d, channels)
        p = memory + innovation
        _assert_close(ref.backward_noise[0][c], p)
        feedback.append(gamma)
        noise.append(roots[c] @ p)

    _assert_close(ref.weight[1], initial - eta * (means.T @ torch.stack(feedback) + sum(noise) / sqrt_delta))
    _assert_close(ref.bias[1], bias - eta * sum(feedback))
    assert len(ref.weight) == len(ref.scores) == 2
    assert len(ref.residual) == len(ref.backward_noise) == 1


def test_reference_matches_class_block_gram_solves_and_state_update():
    d, channels, replicas, particles = 5, 2, 3, 47
    generator = torch.Generator().manual_seed(331)
    means = torch.randn((3, d), generator=generator)
    initial = torch.randn((d, channels), generator=generator)
    frame = torch.linalg.qr(torch.randn((d, d), generator=generator)).Q
    roots = torch.stack([
        torch.diag(torch.tensor([1.0, .9, .8, .7, 0.])),
        frame @ torch.diag(torch.tensor([.5, 1., .8, 1.5, .4])) @ frame.T,
        torch.eye(d) * .7,
    ])
    covariances = roots @ roots
    assert torch.linalg.matrix_norm(covariances[0] @ covariances[1] - covariances[1] @ covariances[0]) > .01
    labels = torch.repeat_interleave(torch.arange(1, 4), torch.tensor([4, 9, 8]))
    supervised = torch.tensor([1, 0, 1, 0] + [0] * 5 + [1] * 4 + [0] * 2 + [1] * 6)
    env = ClassGaussianEnvironment(means, roots, labels, supervised)
    cfg = MulticlassAlgorithmConfig(2, (.27, .19), .31, .53, probability_thresholds=(.60, .57, .62), penalty_function=_RowPenalty())
    seed = 761
    bias = torch.tensor([.31, -.22])
    ref = ClassGaussianReference(env, cfg, initial, bias, replicas, particles, seed).compute_trajectory()

    generator.manual_seed(seed)
    probs = env.type_probabilities
    sqrt_delta = math.sqrt(env.n / d)
    feature_rows = d * replicas
    row_weights = probs.repeat_interleave(particles, dim=1) / particles
    omegas, ps = ([initial.new_empty((feature_rows, 0)) for _ in range(3)] for _ in range(2))
    gs, qs = ([initial.new_empty((2 * particles, 0)) for _ in range(3)] for _ in range(2))
    weight = initial.expand(replicas, -1, -1).clone()
    weight_paths = [weight]

    def feature_product(left, right):
        return left.T @ right / feature_rows

    for t in range(cfg.n_iterations + 1):
        _assert_close(ref.weight[t], weight)
        _assert_close(ref.bias[t], bias)
        all_scores = []
        for c, root in enumerate(env.covariance_roots):
            omega = (root @ weight).reshape(feature_rows, channels)
            _, alpha, u = _raw_project(omegas[c], omega, feature_product)
            row_gram = gs[c].T @ (row_weights[c, :, None] * gs[c])
            q = (qs[c] @ alpha + gs[c] @ torch.linalg.solve(row_gram, feature_product(ps[c], u)) / sqrt_delta
                 + torch.randn((2 * particles, channels), generator=generator) @ _root(feature_product(u, u)))
            _assert_close(ref.forward_noise[t][c].reshape_as(q), q)
            r = q + bias + env.means[c] @ weight.mean(dim=0) / d
            _assert_close(ref.scores[t][c].reshape_as(r), r)
            all_scores.append(r)
            omegas[c] = torch.cat((omegas[c], omega), dim=1)
            qs[c] = torch.cat((qs[c], q), dim=1)
        stacked_scores = torch.stack(all_scores)
        pseudo, selection = cfg.teacher(stacked_scores)
        _assert_close(ref.selection_rate[t], (selection[:, :particles].mean(1) * probs[:, 0]).sum() / (1 - env.rho))
        if t == cfg.n_iterations:
            break

        feedback, backward = [], []
        for c, root in enumerate(env.covariance_roots):
            def row_product(left, right):
                return left.T @ (row_weights[c, :, None] * right)

            r = stacked_scores[c]
            g = torch.cat((
                cfg.pseudo_label_param / (1 - env.rho) * cfg.loss_function.gradient(r[:particles], pseudo[c, :particles]),
                cfg.loss_function.gradient(r[particles:], torch.full((particles,), c + 1)) / env.rho,
            ))
            _assert_close(ref.residual[t][c].reshape_as(g), g)
            gamma = row_weights[c] @ g
            _, beta, v = _raw_project(gs[c], g, row_product)
            feature_gram = feature_product(omegas[c], omegas[c])
            p = (ps[c] @ beta + sqrt_delta * omegas[c] @ torch.linalg.solve(feature_gram, row_product(qs[c], v))
                 + torch.randn((feature_rows, channels), generator=generator) @ _root(row_product(v, v)))
            _assert_close(ref.backward_noise[t][c].reshape_as(p), p)
            ps[c] = torch.cat((ps[c], p), dim=1)
            gs[c] = torch.cat((gs[c], g), dim=1)
            _assert_close(ref.feature_gram_minima[t, c], torch.linalg.eigvalsh(feature_gram)[0])
            _assert_close(ref.row_gram_minima[t, c], torch.linalg.eigvalsh(row_product(gs[c], gs[c]))[0])
            feedback.append(gamma)
            backward.append(root @ p.reshape_as(weight))
        _assert_close(ref.class_feedback[t], torch.stack(feedback))
        eta = cfg.step_size_at(t)
        gradient = (means.T @ torch.stack(feedback) + sum(backward) / sqrt_delta
                    + cfg.penalty_param * torch.stack([cfg.penalty_function.gradient(w) for w in weight]))
        weight = weight - eta * gradient
        bias = bias - eta * sum(feedback)
        weight_paths.append(weight)

    assert len(ref.backward_noise) == cfg.n_iterations
    expected_overlaps = torch.stack([
        torch.einsum("rdx,de,rey->xy", weight_paths[0], root @ root, weight_paths[2]) / feature_rows
        for root in env.covariance_roots
    ])
    _assert_close(ref.class_overlaps(0, 2), expected_overlaps)


def test_singular_terminal_covariance_is_allowed_without_inverting_its_history():
    d = 4
    roots = torch.diag(torch.tensor([1., .7, 0., 0.])).expand(3, d, d)
    env = ClassGaussianEnvironment(torch.ones((3, d)), roots, torch.tensor([1, 1, 2, 2, 3, 3]),
                                   torch.tensor([1, 0, 1, 0, 1, 0]))
    cfg = MulticlassAlgorithmConfig(1, .1, 0., .5, probability_thresholds=(.55, .59, .64))
    simulation = ClassGaussianReference(env, cfg, torch.eye(d)[:, :2], feature_replicas=1, row_particles_per_type=31)
    ref = simulation.compute_trajectory()
    for c, root in enumerate(env.covariance_roots):
        initial = root @ ref.weight[0][0]
        current = root @ ref.weight[1][0]
        alpha = torch.linalg.lstsq(initial, current).solution
        _assert_close(current, initial @ alpha)
        _assert_close(ref.forward_noise[1][c], ref.forward_noise[0][c] @ alpha)

    with pytest.raises(ValueError, match="feature at t=1 history Gram"):
        replace(simulation, algo_cfg=replace(cfg, n_iterations=2)).compute_trajectory()

    stabilized = replace(simulation, algo_cfg=replace(cfg, n_iterations=2), rank_tol=1e-8).compute_trajectory()
    assert len(stabilized.scores) == 3
    assert stabilized.feature_truncations[0].tolist() == [0, 0, 0]
    assert stabilized.feature_truncations[1].tolist() == [2, 2, 2]
    assert all(torch.isfinite(scores).all() for scores in stabilized.scores)
    _assert_close(stabilized.scores[0], ref.scores[0])
    _assert_close(stabilized.scores[1], ref.scores[1])


def test_rank_can_increase_after_a_truncated_query():
    queries = torch.tensor([[1., 1., 0.], [0., 0., 1.], [0., 0., 0.]])
    basis = _MatrixBasis(3, queries, rank_tol=1e-8)
    for query in queries.T:
        basis.append(basis.project(query[:, None]), history="test")
    assert basis.truncations == [0, 1, 0]
    assert basis.Theta.shape == (2, 3)
    _assert_close(basis.B @ basis.Theta, queries)
