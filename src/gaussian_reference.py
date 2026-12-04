"""Gaussian reference dynamics in empirical orthogonal history coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Optional, Union

import torch

from src.config import AlgorithmConfig, DataConfig, MulticlassAlgorithmConfig
from src.environment import ClassGaussianEnvironment, symmetric_psd_root
from src.evaluation import evaluate_selection
from src.orthogonal import (
    EmpiricalOrthogonalBasis, OrthogonalizationResult, empirical_product,
    project_onto_basis, solve_transported_history,
)
from src.primitives import frozen_score_gradient

if TYPE_CHECKING:
    from src.asymptotics import MacroscopicStateEvolution


class _BlockProjection(NamedTuple):
    beta: torch.Tensor
    residual: torch.Tensor
    rho: torch.Tensor
    covariance: torch.Tensor
    scale: torch.Tensor | None


class _MatrixBasis:
    """Factor a weighted history by blocks under the positive Gram hypothesis."""

    def __init__(self, source_rows: int, template: torch.Tensor,
                 weights: Optional[torch.Tensor] = None, *, rank_tol: float | None = None):
        self.B = template.new_empty((source_rows, 0))
        self.Theta = template.new_empty((0, 0))
        self.weights = weights
        self.rank_tol = rank_tol
        self.gram_minima: list[torch.Tensor] = []
        self.truncations: list[int] = []

    def project(self, query: torch.Tensor) -> _BlockProjection:
        beta, residual = project_onto_basis(query, self.B, self.weights)
        cov = empirical_product(residual, residual, self.weights)
        root = symmetric_psd_root(cov)
        scale = None
        if self.rank_tol is not None:
            scale = empirical_product(query, query, self.weights).diagonal().max().sqrt()
        return _BlockProjection(beta, residual, root, cov, scale)

    def append(self, projection: _BlockProjection, *, history: str) -> None:
        cov = projection.covariance
        if self.rank_tol is not None:
            self._append_truncated(projection)
            return
        lower, info = torch.linalg.cholesky_ex((cov + cov.T) * 0.5)
        if info.item() != 0:
            raise ValueError(f"{history} history Gram is singular; the reference requires positive history gaps")
        # Cholesky may accept a rounding-sized positive pivot in a singular
        # Gram. Check the smallest singular value of the augmented factor.
        coordinates = torch.cat((self.Theta, projection.beta), dim=1)
        bottom = torch.cat((coordinates.new_zeros((lower.shape[0], self.B.shape[1])), lower.T), dim=1)
        coordinates = torch.cat((coordinates, bottom), dim=0)
        singular_values = torch.linalg.svdvals(coordinates)
        tolerance = torch.finfo(coordinates.dtype).eps * coordinates.shape[0] * singular_values[0]
        if singular_values[-1] <= tolerance:
            raise ValueError(f"{history} history Gram is numerically singular; the reference requires positive history gaps")

        new_basis = torch.linalg.solve_triangular(lower, projection.residual.T, upper=False).T
        self.B = torch.cat((self.B, new_basis), dim=1)
        self.Theta = coordinates
        self.gram_minima.append(singular_values[-1].square())
        self.truncations.append(0)

    def _append_truncated(self, projection: _BlockProjection) -> None:
        """Keep residual directions that clear the configured relative rank cutoff."""
        cov = projection.covariance
        eigenvalues, eigenvectors = torch.linalg.eigh((cov + cov.T) * .5)
        scales = eigenvalues.clamp_min(0).sqrt()
        active = scales > self.rank_tol * projection.scale
        scales = scales[active]
        directions = eigenvectors[:, active]
        coordinates = torch.cat((self.Theta, projection.beta), dim=1)
        if scales.numel():
            new_basis = projection.residual @ (directions / scales)
            new_coordinates = scales[:, None] * directions.T
            bottom = torch.cat((coordinates.new_zeros((len(scales), self.Theta.shape[1])), new_coordinates), dim=1)
            coordinates = torch.cat((coordinates, bottom), dim=0)
            self.B = torch.cat((self.B, new_basis), dim=1)
        self.Theta = coordinates
        # A rectangular factor represents a singular retained query Gram.
        smallest = (torch.linalg.svdvals(coordinates)[-1].square()
                    if coordinates.shape[0] == coordinates.shape[1] else cov.new_zeros(()))
        self.gram_minima.append(smallest)
        self.truncations.append(cov.shape[0] - scales.numel())


class _RevealHistory:
    """One query history and its products in the opposite particle space."""

    def __init__(self, basis: Union[_MatrixBasis, EmpiricalOrthogonalBasis], target_rows: int):
        self.basis = basis
        self.products = basis.B.new_empty((target_rows, 0))
        self.transported = self.products

    def reveal(
        self, other: _RevealHistory, query: torch.Tensor, drive: torch.Tensor, sqrt_delta: float,
        *, forward: bool, retain: bool = True, history: str = "",
        rcond: Optional[float] = None, driver: Optional[str] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Union[_BlockProjection, OrthogonalizationResult]]:
        """Project, reveal and transport in the manuscript's two-step order.

        For a factorization ``B @ Theta``, the transported history is the
        revealed products right-solved by ``Theta``. The opposite history is
        current through the last backward reveal on a forward call and through
        the current forward reveal on a backward call. Fresh drives are unprojected.
        """
        basis = self.basis
        if isinstance(basis, _MatrixBasis):
            projection = basis.project(query)
            weights = basis.weights
        else:
            # The pooled numerical policy retains CGS2's per-column rank cut.
            if not retain:
                raise ValueError("pooled scalar reveals retain their diagnostic history")
            projection = basis.project_and_update(query)
            weights = None

        response = empirical_product(other.transported, projection.residual, weights)
        correction = other.basis.B @ response
        correction = correction / sqrt_delta if forward else sqrt_delta * correction
        root = projection.rho
        innovation = root * drive if root.ndim == 0 else drive @ root
        value = self.transported @ projection.beta + correction + innovation

        if retain:
            if isinstance(basis, _MatrixBasis):
                basis.append(projection, history=history)
                driver = "gels"
            products = torch.cat((self.products, value.reshape(value.shape[0], -1)), dim=1)
            if isinstance(basis, _MatrixBasis) and basis.rank_tol is not None:
                self.transported = products @ torch.linalg.pinv(basis.Theta, rtol=basis.rank_tol)
            else:
                self.transported = solve_transported_history(products, basis.Theta, rcond=rcond, driver=driver)
            self.products = products
        return value, response, projection


@dataclass(frozen=True)
class ClassGaussianReferenceTrajectory:
    """Particle approximation of the conditional reference laws.

    ``weight[t]`` has shape ``(feature_replicas, d, k)``; ``bias[t]`` has
    shape ``(k,)``. Row arrays ``scores[t]``, ``forward_noise[t]``, and
    ``residual[t]`` have shape ``(B, 2, row_particles_per_type, k)`` with
    supervision marks ordered as ``e=0,1``. ``component_classes`` maps
    the B Gaussian components to the learner's class labels. A
    zero-probability component has zero row arrays and contributes nothing.
    ``backward_noise[t]`` has shape ``(B, feature_replicas, d, k)``.
    Residuals and backward products stop at ``t=T-1``; scores and weights
    include time ``T``.
    """

    weight: tuple[torch.Tensor, ...]
    bias: tuple[torch.Tensor, ...]
    scores: tuple[torch.Tensor, ...]
    forward_noise: tuple[torch.Tensor, ...]
    residual: tuple[torch.Tensor, ...]
    backward_noise: tuple[torch.Tensor, ...]
    class_feedback: tuple[torch.Tensor, ...]
    selection_rate: tuple[torch.Tensor, ...]
    type_probabilities: torch.Tensor
    feature_gram_minima: torch.Tensor
    row_gram_minima: torch.Tensor
    covariance_roots: torch.Tensor
    feature_truncations: torch.Tensor
    row_truncations: torch.Tensor
    component_classes: torch.Tensor

    def class_overlaps(self, s: int, t: int) -> torch.Tensor:
        """Return ``E[W[s].T @ Sigma_c @ W[t]] / d`` for each Gaussian component."""
        channels = self.weight[t].shape[-1]
        return torch.stack([
            empirical_product((root @ self.weight[s]).reshape(-1, channels),
                              (root @ self.weight[t]).reshape(-1, channels))
            for root in self.covariance_roots
        ])


@dataclass(frozen=True)
class ClassGaussianReference:
    """Monte Carlo integration of the Gaussian block reference.

    Full feature replicas keep the covariance operators in the original
    feature coordinates. A block has its own history and shares the same head
    as all other blocks. Each row-type ensemble estimates a conditional
    expectation; its weight is the realized joint type proportion in the
    supplied environment. Particle counts do not change the physical aspect
    ratio or supervision fraction. The kernels follow ``reference.tex`` and
    the class feedback and state updates follow ``self-training.tex``.

    A positive ``rank_tol`` opts into numerical regularization for long
    trajectories. It drops small query directions from the history basis
    and truncates the history solve at the same relative scale. The current
    Gaussian innovation still uses the full residual covariance. The default
    uses the manuscript's positive-gap history policy.
    """

    environment: ClassGaussianEnvironment
    algo_cfg: MulticlassAlgorithmConfig
    initial_weight: torch.Tensor
    initial_bias: Optional[torch.Tensor] = None
    feature_replicas: int = 8
    row_particles_per_type: int = 1024
    mc_seed: int = 42
    rank_tol: float | None = None

    @staticmethod
    def pooled_binary(
        data_cfg: DataConfig, algo_cfg: AlgorithmConfig, **particle_options,
    ) -> MacroscopicStateEvolution:
        """Use one Gaussian block with the pooled scalar law and diagnostic policy."""
        from src.asymptotics import MacroscopicStateEvolution

        return MacroscopicStateEvolution(data_cfg, algo_cfg, **particle_options)

    def __post_init__(self) -> None:
        env, cfg = self.environment, self.algo_cfg
        if env.K != cfg.n_classes:
            raise ValueError("environment and algorithm must have the same number of classes")
        if not 0 < env.rho < 1:
            raise ValueError("the multiclass reference requires labeled and unlabeled rows")
        for name in ("feature_replicas", "row_particles_per_type"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.mc_seed, bool) or not isinstance(self.mc_seed, int):
            raise TypeError("mc_seed must be an integer")
        if self.rank_tol is not None and not (0 < self.rank_tol < 1):
            raise ValueError("rank_tol must lie in (0, 1)")
        means = env.means
        weight = torch.as_tensor(self.initial_weight, device=means.device)
        channels = env.K - 1
        if weight.shape != (env.d, channels) or weight.is_complex() or not torch.isfinite(weight).all():
            raise ValueError(f"initial_weight must be finite and have shape ({env.d}, {channels})")
        bias = means.new_zeros(channels) if self.initial_bias is None else torch.as_tensor(
            self.initial_bias, device=means.device
        )
        if bias.shape != (channels,) or bias.is_complex() or not torch.isfinite(bias).all():
            raise ValueError(f"initial_bias must be finite and have shape ({channels},)")
        object.__setattr__(self, "initial_weight", weight.detach().to(dtype=means.dtype).clone())
        object.__setattr__(self, "initial_bias", bias.detach().to(dtype=means.dtype).clone())

    @torch.no_grad()
    def compute_trajectory(self) -> ClassGaussianReferenceTrajectory:
        env, cfg = self.environment, self.algo_cfg
        probs = env.component_probabilities
        rho = env.rho
        channels = env.K - 1
        components = env.n_components
        row_particles = self.row_particles_per_type
        feature_particles = self.feature_replicas * env.d
        sqrt_delta = math.sqrt(env.delta)
        weight = self.initial_weight.expand(self.feature_replicas, -1, -1).clone()
        bias = self.initial_bias.clone()
        feature_bases = [_MatrixBasis(feature_particles, weight, rank_tol=self.rank_tol) for _ in range(components)]
        # Each prototype carries p_{c,e}/M. Component c's
        # bracket therefore integrates its contribution with denominator n.
        row_bases = [
            _MatrixBasis(2 * row_particles, weight, probabilities.repeat_interleave(row_particles) / row_particles,
                         rank_tol=self.rank_tol)
            for probabilities in probs
        ]
        feature_histories = [_RevealHistory(basis, 2 * row_particles) for basis in feature_bases]
        row_histories = [_RevealHistory(basis, feature_particles) for basis in row_bases]
        rng = torch.Generator(device=weight.device).manual_seed(self.mc_seed)

        def standard_normal(rows: int) -> torch.Tensor:
            return torch.randn((rows, channels), dtype=weight.dtype, device=weight.device, generator=rng)

        active_components = probs.sum(dim=1) > 0
        present = active_components.tolist()
        inactive_rows = ~active_components[:, None, None]
        supervision = weight.new_tensor((0, 1)).repeat_interleave(row_particles)
        class_labels = env.component_classes[:, None]
        observed = torch.where(supervision[None, :].bool(), class_labels, 0)
        unlabeled_weights = probs[:, 0].repeat_interleave(row_particles) / row_particles
        weights, biases, scores, forward_noise = [], [], [], []
        residuals, backward_noise, feedback, selection_rates = [], [], [], []

        for t in range(cfg.n_iterations + 1):
            weights.append(weight)
            biases.append(bias)
            shifts = bias + env.means @ weight.mean(dim=0) / env.d
            q_by_class = []
            for c, (feature, row) in enumerate(zip(feature_histories, row_histories)):
                q = weight.new_zeros((2 * row_particles, channels))
                if present[c]:
                    query = (env.covariance_roots[c] @ weight).reshape(feature_particles, channels)
                    q, _, _ = feature.reveal(
                        row, query,
                        standard_normal(2 * row_particles), sqrt_delta, forward=True,
                        retain=t < cfg.n_iterations, history=f"component {c + 1} feature at t={t}",
                    )
                q_by_class.append(q)
            q = torch.stack(q_by_class)
            r = (q + shifts[:, None, :]).masked_fill(inactive_rows, 0)
            scores.append(r.reshape(components, 2, row_particles, channels))
            forward_noise.append(q.reshape(components, 2, row_particles, channels))
            pseudo_labels, selected = cfg.teacher(r)
            selection = evaluate_selection(
                r[:, :row_particles].reshape(-1, channels), cfg, weights=unlabeled_weights,
                selection_mask=selected[:, :row_particles].reshape(-1),
            )
            selection_rates.append(weight.new_tensor(selection.selection_rate))
            if t == cfg.n_iterations:
                break

            g = frozen_score_gradient(
                scores=r, Y=observed, Delta=supervision.expand(components, -1), Yhat=pseudo_labels,
                selection=selected, pi=cfg.pseudo_label_param, rho=rho, loss_function=cfg.loss_function,
            ).masked_fill(inactive_rows, 0)
            residuals.append(g.reshape(components, 2, row_particles, channels))
            gamma = (probs[..., None] * residuals[-1].mean(dim=2)).sum(dim=1)
            feedback.append(gamma)
            p_by_class = []
            for c, (feature, row) in enumerate(zip(feature_histories, row_histories)):
                p = weight.new_zeros((feature_particles, channels))
                if present[c]:
                    p, _, _ = row.reveal(
                        feature, g[c], standard_normal(feature_particles), sqrt_delta,
                        forward=False, history=f"component {c + 1} residual at t={t}",
                    )
                p_by_class.append(p.reshape_as(weight))
            p = torch.stack(p_by_class)
            backward_noise.append(p)
            step = cfg.step_size_at(t)
            mean_gradient = env.means.T @ gamma
            noise_gradient = (env.covariance_roots[:, None] @ p).sum(dim=0) / sqrt_delta
            decay = torch.stack([cfg.penalty_function.gradient(replica) for replica in weight])
            weight = weight - step * (cfg.penalty_param * decay + mean_gradient + noise_gradient)
            bias = bias - step * gamma.sum(dim=0)

        def gram_minima(bases: list[_MatrixBasis]) -> torch.Tensor:
            out = weight.new_full((cfg.n_iterations, components), float("nan"))
            for c, basis in enumerate(bases):
                if basis.gram_minima:
                    out[:, c] = torch.stack(basis.gram_minima)
            return out

        def truncations(bases: list[_MatrixBasis]) -> torch.Tensor:
            out = torch.zeros((cfg.n_iterations, components), dtype=torch.long, device=weight.device)
            for c, basis in enumerate(bases):
                if basis.truncations:
                    out[:, c] = torch.as_tensor(basis.truncations, device=weight.device)
            return out

        return ClassGaussianReferenceTrajectory(
            weight=tuple(weights), bias=tuple(biases), scores=tuple(scores), forward_noise=tuple(forward_noise),
            residual=tuple(residuals), backward_noise=tuple(backward_noise), class_feedback=tuple(feedback),
            selection_rate=tuple(selection_rates), type_probabilities=probs,
            feature_gram_minima=gram_minima(feature_bases), row_gram_minima=gram_minima(row_bases),
            covariance_roots=env.covariance_roots, component_classes=env.component_classes,
            feature_truncations=truncations(feature_bases), row_truncations=truncations(row_bases),
        )
