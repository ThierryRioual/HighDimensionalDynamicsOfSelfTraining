"""Realised class geometry, sample types, and supervision masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


def _frozen_vector(name: str, value: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=dtype if dtype is not None else None).detach().clone()
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


def _validate_types(Y: torch.Tensor, Delta: torch.Tensor, device: torch.device) -> None:
    if Y.shape != Delta.shape:
        raise ValueError("Y and Delta must have the same shape")
    if Y.device != device or Delta.device != device:
        raise ValueError("geometry, Y, and Delta must share a device")
    if not torch.all((Delta == 0) | (Delta == 1)):
        raise ValueError("Delta entries must belong to {0, 1}")
    if Y.numel() == 0:
        raise ValueError("the environment must contain at least one sample")


class _RealizedSampleTypes:
    d: int
    Y: torch.Tensor
    Delta: torch.Tensor

    @property
    def n(self) -> int:
        return int(self.Y.numel())

    @property
    def delta(self) -> float:
        return self.n / self.d

    @property
    def I_L(self) -> torch.Tensor:
        return torch.nonzero(self.Delta == 1, as_tuple=False).reshape(-1)

    @property
    def I_U(self) -> torch.Tensor:
        return torch.nonzero(self.Delta == 0, as_tuple=False).reshape(-1)

    @property
    def N(self) -> int:
        return int(self.I_L.numel())

    @property
    def M(self) -> int:
        return int(self.I_U.numel())

    @property
    def rho(self) -> float:
        return self.N / self.n

    @property
    def observed_labels(self) -> torch.Tensor:
        return self.Y * self.Delta


@dataclass(frozen=True)
class QuenchedEnvironment(_RealizedSampleTypes):
    """Realised environment for the signed, pooled isotropic model."""

    mu: torch.Tensor
    Y: torch.Tensor
    Delta: torch.Tensor

    def __post_init__(self) -> None:
        mu = _frozen_vector("mu", self.mu, dtype=torch.float64)
        Y = _frozen_vector("Y", self.Y, dtype=torch.float64)
        Delta = _frozen_vector("Delta", self.Delta, dtype=torch.float64)
        if mu.numel() == 0:
            raise ValueError("the signal dimension must be positive")
        _validate_types(Y, Delta, mu.device)
        if not torch.all((Y == -1) | (Y == 1)):
            raise ValueError("Y entries must belong to {-1, +1}")
        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "Y", Y)
        object.__setattr__(self, "Delta", Delta)

    @property
    def d(self) -> int:
        return int(self.mu.numel())


@dataclass(frozen=True)
class ClassGaussianEnvironment(_RealizedSampleTypes):
    """Gaussian component geometry and class labels for one realised design.

    By default the Gaussian components coincide with classes. To allow several
    components per class, supply the one-based component ID of each row and
    the one-based class of each component. Means and symmetric roots are
    indexed by component and have shapes ``(B, d)`` and ``(B, d, d)``.
    ``Y`` and ``Delta`` still encode the labels and supervision seen by the
    learner. The geometry and type tensors are copied on construction.
    """

    means: torch.Tensor
    covariance_roots: torch.Tensor
    Y: torch.Tensor
    Delta: torch.Tensor
    component_ids: torch.Tensor | None = None
    component_classes: torch.Tensor | None = None

    def __post_init__(self) -> None:
        means = torch.as_tensor(self.means)
        roots = torch.as_tensor(self.covariance_roots)
        if means.is_complex() or roots.is_complex():
            raise ValueError("means and covariance_roots must be real")
        means = means.detach().to(torch.float64).clone()
        roots = roots.detach().to(torch.float64)
        if means.ndim != 2 or means.shape[0] < 2 or means.shape[1] == 0:
            raise ValueError("means must have shape (B, d) with B >= 2 and d >= 1")
        components, d = means.shape
        if roots.shape != (components, d, d) or roots.device != means.device:
            raise ValueError("covariance_roots must have shape (B, d, d) and share the device of means")
        if not torch.isfinite(means).all() or not torch.isfinite(roots).all():
            raise ValueError("means and covariance_roots must be finite")
        roots = _checked_symmetric(roots, "covariance_roots")
        Y = _frozen_vector("Y", self.Y)
        Delta = _frozen_vector("Delta", self.Delta)
        _validate_types(Y, Delta, means.device)
        if (self.component_ids is None) != (self.component_classes is None):
            raise ValueError("provide component_ids and component_classes together")
        if self.component_ids is None:
            component_ids = Y
            component_classes = torch.arange(1, components + 1, device=means.device)
        else:
            component_ids = _frozen_vector("component_ids", self.component_ids)
            component_classes = _frozen_vector("component_classes", self.component_classes)
            if component_ids.shape != Y.shape or component_ids.device != Y.device:
                raise ValueError("component_ids must match Y in shape and device")
            if component_classes.shape != (components,) or component_classes.device != Y.device:
                raise ValueError("component_classes must have one entry per component and share the device of Y")
            if (component_classes.is_complex() or not torch.all(
                (component_classes == component_classes.long()) & (component_classes >= 1)
                & (component_classes <= components)
            )):
                raise ValueError("component_classes must contain one-based class indices")
        classes = component_classes.long()
        K = int(classes.max().item())
        if K < 2 or torch.unique(classes).numel() != K:
            raise ValueError("component classes must cover consecutive indices from 1 through K with K >= 2")
        if Y.is_complex() or not torch.all((Y == Y.to(torch.long)) & (Y >= 1) & (Y <= K)):
            raise ValueError("Y entries must be class indices from 1 through K")
        if (component_ids.is_complex() or not torch.all(
            (component_ids == component_ids.long()) & (component_ids >= 1) & (component_ids <= components)
        )):
            raise ValueError("component_ids must be indices from 1 through B")
        ids = component_ids.long()
        if not torch.equal(classes[ids - 1], Y.long()):
            raise ValueError("component classes must agree with Y at every row")
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "covariance_roots", roots)
        object.__setattr__(self, "Y", Y.to(torch.long))
        object.__setattr__(self, "Delta", Delta.to(torch.bool))
        object.__setattr__(self, "component_ids", ids)
        object.__setattr__(self, "component_classes", classes)

    @property
    def d(self) -> int:
        return self.means.shape[1]

    @property
    def K(self) -> int:
        """Number of learner classes."""
        return int(self.component_classes.max().item())

    @property
    def n_components(self) -> int:
        return self.means.shape[0]

    @property
    def type_probabilities(self) -> torch.Tensor:
        """Empirical class and supervision proportions, with unobserved first."""
        return self._type_probabilities(self.Y, self.K)

    @property
    def component_probabilities(self) -> torch.Tensor:
        """Empirical component and supervision proportions, normalized by total n."""
        return self._type_probabilities(self.component_ids, self.n_components)

    def _type_probabilities(self, indices: torch.Tensor, size: int) -> torch.Tensor:
        category = 2 * (indices - 1) + self.Delta
        counts = torch.bincount(category, minlength=2 * size).reshape(size, 2)
        return counts.to(self.means.dtype) / self.n


def _roundoff_tolerance(matrix: torch.Tensor) -> torch.Tensor:
    scale = matrix.abs().amax(dim=(-2, -1), keepdim=True)
    return 16 * matrix.shape[-1] * torch.finfo(matrix.dtype).eps * scale


def _checked_symmetric(matrix: torch.Tensor, name: str) -> torch.Tensor:
    if torch.any((matrix - matrix.mT).abs() > _roundoff_tolerance(matrix)):
        raise ValueError(f"{name} must be symmetric")
    return 0.5 * matrix + 0.5 * matrix.mT


def symmetric_psd_root(matrix: torch.Tensor) -> torch.Tensor:
    """Symmetric principal square root of one covariance or a batch."""
    matrix = torch.as_tensor(matrix)
    if matrix.is_complex():
        raise ValueError("covariances must be real")
    matrix = matrix.detach().to(torch.float64)
    if matrix.ndim < 2 or matrix.shape[-1] == 0 or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("covariances must be nonempty square matrices")
    if not torch.isfinite(matrix).all():
        raise ValueError("covariances must be finite")
    matrix = _checked_symmetric(matrix, "covariances")
    tolerance = _roundoff_tolerance(matrix)
    values, vectors = torch.linalg.eigh(matrix)
    if torch.any(values < -tolerance.squeeze(-1)):
        raise ValueError("covariances must be positive semidefinite")
    root = (vectors * values.clamp_min(0.).sqrt().unsqueeze(-2)) @ vectors.mT
    return 0.5 * root + 0.5 * root.mT


def sample_type_categories(probabilities, n: int, *, generator: torch.Generator,
                           dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Sample flat categorical indices in the caller's declared type order."""
    if n <= 0:
        raise ValueError("n must be positive")
    probs = torch.as_tensor(probabilities, dtype=dtype, device=device).reshape(-1)
    return torch.multinomial(probs, n, replacement=True, generator=generator)


class SampleTypeLaw(Protocol):
    """Law for the joint sample type ``(Y, Delta)``."""

    def sample(self, n: int, *, generator: torch.Generator, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]: ...

    @property
    def label_prior(self) -> float: ...


@dataclass(frozen=True)
class FourCellSampleTypeLaw:
    """Categorical law for ``(Y, Delta)`` in order ``(+1,1),(+1,0),(-1,1),(-1,0)``."""

    probabilities: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        probs = tuple(float(x) for x in self.probabilities)
        if any(x < 0 for x in probs) or not abs(sum(probs) - 1.0) <= 1e-12:
            raise ValueError("four-cell probabilities must be nonnegative and sum to one")
        object.__setattr__(self, "probabilities", probs)

    @classmethod
    def product(cls, *, label_prior: float, supervision_ratio: float) -> "FourCellSampleTypeLaw":
        p, rho = float(label_prior), float(supervision_ratio)
        return cls((p * rho, p * (1 - rho), (1 - p) * rho, (1 - p) * (1 - rho)))

    @property
    def label_prior(self) -> float:
        return self.probabilities[0] + self.probabilities[1]

    @property
    def supervision_ratio(self) -> float:
        return self.probabilities[0] + self.probabilities[2]

    def sample(self, n: int, *, generator: torch.Generator, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        category = sample_type_categories(self.probabilities, n, generator=generator, dtype=dtype, device=device)
        Y = torch.where(category < 2, 1.0, -1.0).to(dtype=dtype)
        Delta = torch.where((category == 0) | (category == 2), 1.0, 0.0).to(dtype=dtype)
        return Y, Delta


def state_evolution_sample_base_sampler(
    law: SampleTypeLaw,
    initial_label_sampler=None,
):
    """Adapt a joint sample-type law to ``MacroscopicStateEvolution``'s sampler.

    ``initial_label_sampler`` receives ``(Y, Delta, generator)`` and must
    return a full ``Y_init`` vector to override the first-step pseudo-labels.
    By default, return None so the process uses its own initial score signs.
    """

    def sampler(K: int, generator: torch.Generator, dtype: torch.dtype, device: torch.device):
        Y, Delta = law.sample(K, generator=generator, dtype=dtype, device=device)
        Y_init = None
        if initial_label_sampler is not None:
            Y_init = torch.as_tensor(initial_label_sampler(Y, Delta, generator), dtype=dtype, device=device).clone()
            Y_init[Delta == 1] = Y[Delta == 1]
        return Y, Delta, Y_init

    return sampler
