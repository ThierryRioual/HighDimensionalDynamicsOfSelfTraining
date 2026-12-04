"""Conditional Gaussian design generation for realised quenched environments."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Generic, Optional, TypeVar

import torch

from src.config import DataConfig
from src.environment import (
    ClassGaussianEnvironment,
    FourCellSampleTypeLaw,
    QuenchedEnvironment,
    SampleTypeLaw,
    sample_type_categories,
    symmetric_psd_root,
)


_Environment = TypeVar("_Environment", ClassGaussianEnvironment, QuenchedEnvironment)


class _GaussianMixtureGenerator(Generic[_Environment], ABC):
    """Shared conditional design for each label convention and type sampler."""

    dimensions: int
    rng: torch.Generator

    @abstractmethod
    def _mixture_inputs(
        self, labels: torch.Tensor, environment: _Environment | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | float]:
        """Return zero-based component indices, component means, and covariance roots."""

    @abstractmethod
    def _sample_test_labels(self, generator: torch.Generator) -> torch.Tensor:
        """Draw the marks needed to generate the test design."""

    def _draw_design(
        self,
        labels: torch.Tensor,
        *,
        generator: torch.Generator,
        environment: _Environment | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        components, means, covariance_roots = self._mixture_inputs(labels, environment)
        row_means = means[components]
        if noise is None:
            U = torch.randn(row_means.shape, generator=generator, dtype=row_means.dtype, device=row_means.device)
        else:
            U = torch.as_tensor(noise, dtype=row_means.dtype, device=row_means.device).detach().clone()
            if U.shape != row_means.shape:
                raise ValueError("noise must have shape (n,d)")

        if isinstance(covariance_roots, torch.Tensor) and covariance_roots.ndim == 3:
            transformed = torch.empty_like(U)
            for c, root in enumerate(covariance_roots):
                mask = components == c
                transformed[mask] = U[mask] @ root.T
        else:
            transformed = covariance_roots * U
        return row_means / (row_means.shape[1] ** 0.5) + transformed, U

    def sample_design(
        self,
        environment: _Environment,
        *,
        generator: torch.Generator | None = None,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the design and standardized drives conditional on the environment."""
        if environment.d != self.dimensions:
            raise ValueError("environment dimension disagrees with generator")
        return self._draw_design(
            environment.Y, environment=environment, generator=self.rng if generator is None else generator, noise=noise,
        )

    def sample_test(self, *, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        generator = self.rng if generator is None else generator
        labels = self._sample_test_labels(generator)
        X, _ = self._draw_design(labels, generator=generator)
        return X, labels

    def _sample_all(self, environment: _Environment) -> tuple[_Environment, torch.Tensor, torch.Tensor, torch.Tensor]:
        X, _ = self.sample_design(environment)
        X_test, Y_test = self.sample_test()
        return environment, X, X_test, Y_test


def _probability_tensor(value: torch.Tensor, shape: tuple[int, ...], *, like: torch.Tensor, name: str) -> torch.Tensor:
    probabilities = torch.as_tensor(value, device=like.device)
    if (probabilities.shape != shape or probabilities.is_complex()
            or not torch.isfinite(probabilities).all() or (probabilities < 0).any()):
        raise ValueError(f"{name} must have shape {shape} and finite nonnegative entries")
    probabilities = probabilities.detach().to(torch.float64).clone()
    # Allow the rounding of probability vectors supplied in single precision.
    if not torch.isclose(probabilities.sum(), probabilities.new_tensor(1), rtol=0, atol=1e-7):
        raise ValueError(f"{name} must sum to one")
    return probabilities


class ClassGaussianMixture(_GaussianMixtureGenerator[ClassGaussianEnvironment]):
    """Generate the Gaussian design and its quenched environment.

    ``means`` and ``covariances`` contain the class means in manuscript units
    and covariance matrices. Rows of ``type_probabilities`` are indexed by
    class, with columns for unlabeled and labeled, respectively. Alternatively,
    pass a realized ``environment`` to condition on its types and geometry.
    A realized environment may assign several Gaussian components to a class.
    The test prior defaults to the training law's class marginal, or to the
    empirical class marginal for a fixed environment with no supplied law.
    """

    @staticmethod
    def isotropic_binary(cfg: DataConfig, **sampling_options) -> IsotropicGaussian:
        """Use the shared generator with signed labels and the original binary streams."""
        return IsotropicGaussian(cfg, **sampling_options)

    def __init__(
        self,
        *,
        means: torch.Tensor | None = None,
        covariances: torch.Tensor | None = None,
        n_train: int | None = None,
        type_probabilities: torch.Tensor | None = None,
        n_test: int = 0,
        seed: int = 42,
        environment: ClassGaussianEnvironment | None = None,
        test_class_probabilities: torch.Tensor | None = None,
    ) -> None:
        if environment is None:
            if means is None or covariances is None or n_train is None or type_probabilities is None:
                raise ValueError("means, covariances, n_train and type_probabilities are required without an environment")
            means = torch.as_tensor(means)
            if means.is_complex():
                raise ValueError("means must be real")
            means = means.detach().to(torch.float64).clone()
            if means.ndim != 2 or means.shape[0] < 2 or means.shape[1] == 0 or not torch.isfinite(means).all():
                raise ValueError("means must be a finite matrix of shape (K,d) with K >= 2 and d > 0")
            K, d = means.shape
            covariances = torch.as_tensor(covariances, device=means.device)
            if covariances.shape != (K, d, d) or covariances.is_complex():
                raise ValueError("covariances must be real and have shape (K,d,d)")
            covariance_roots = symmetric_psd_root(covariances)
        else:
            if means is not None or covariances is not None or n_train not in (None, environment.n):
                raise ValueError("take means, covariances and training size from the fixed environment")
            means = environment.means
            covariance_roots = environment.covariance_roots
            K, d = environment.K, environment.d
            n_train = environment.n
        if n_train <= 0 or n_test < 0:
            raise ValueError("n_train must be positive and n_test nonnegative")

        if type_probabilities is None:
            self.type_probabilities = environment.type_probabilities
        else:
            self.type_probabilities = _probability_tensor(
                type_probabilities, (K, 2), like=means, name="type_probabilities"
            )
        if test_class_probabilities is None:
            self.test_class_probabilities = self.type_probabilities.sum(dim=1)
        else:
            self.test_class_probabilities = _probability_tensor(
                test_class_probabilities, (K,), like=means, name="test_class_probabilities"
            )
        classes = torch.arange(1, K + 1, device=means.device)
        self.component_classes = classes if environment is None else environment.component_classes
        self.test_component_probabilities = self.test_class_probabilities
        if environment is not None and not torch.equal(self.component_classes, classes):
            # Keep empirical component proportions within each class. If a
            # test prior includes a class absent in training, its declared
            # components share that mass equally.
            parent = self.component_classes - 1
            masses = environment.component_probabilities.sum(dim=1)
            class_mass = environment.type_probabilities.sum(dim=1)[parent]
            counts = torch.bincount(parent)[parent]
            relative = torch.where(class_mass > 0, masses / class_mass, 1 / counts.to(means.dtype))
            self.test_component_probabilities = self.test_class_probabilities[parent] * relative
        self.means = means
        self.covariance_roots = covariance_roots
        self.dimensions = d
        self.n_train = n_train
        self.n_test = n_test
        self.environment = environment
        self.rng = torch.Generator(device=means.device).manual_seed(seed)

    def sample_environment(self) -> ClassGaussianEnvironment:
        if self.environment is not None:
            return self.environment
        category = sample_type_categories(
            self.type_probabilities,
            self.n_train,
            generator=self.rng,
            dtype=self.type_probabilities.dtype,
            device=self.means.device,
        )
        Y = category // 2 + 1
        Delta = category % 2
        return ClassGaussianEnvironment(means=self.means, covariance_roots=self.covariance_roots, Y=Y, Delta=Delta)

    def _mixture_inputs(
        self, labels: torch.Tensor, environment: ClassGaussianEnvironment | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if environment is None:
            return labels - 1, self.means, self.covariance_roots
        if not torch.equal(environment.component_classes, self.component_classes):
            raise ValueError("environment component classes must agree with the generator")
        return environment.component_ids - 1, environment.means, environment.covariance_roots

    def _sample_test_labels(self, generator: torch.Generator) -> torch.Tensor:
        if self.n_test == 0:
            return torch.empty(0, dtype=torch.long, device=self.means.device)
        return 1 + torch.multinomial(
            self.test_component_probabilities, self.n_test, replacement=True, generator=generator,
        )

    def sample_test(self, *, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        X, components = super().sample_test(generator=generator)
        return X, self.component_classes[components - 1]

    def sample(self) -> tuple[ClassGaussianEnvironment, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(environment, X, X_test, Y_test)`` from one realization."""
        return self._sample_all(self.sample_environment())


@dataclass
class IsotropicGaussian(_GaussianMixtureGenerator[QuenchedEnvironment]):
    """Generate ``X_i=Y_i mu/sqrt(d)+sigma U_i`` conditional on an environment.

    ``DataConfig`` provides a product-law sampling path.  Passing an
    explicit ``sample_type_law`` or ``environment`` exposes the general
    quenched model without changing the Gaussian conditional design.
    """

    cfg: DataConfig
    n_train: int
    dimensions: int
    n_test: int = 0
    seed: int = 42
    signal_vector: Optional[torch.Tensor] = None
    sample_type_law: Optional[SampleTypeLaw] = None
    environment: Optional[QuenchedEnvironment] = None
    test_label_prior: Optional[float] = None

    rng: torch.Generator = field(init=False)
    _mu: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        if self.n_train <= 0 or self.n_test < 0 or self.dimensions <= 0:
            raise ValueError("n_train and dimensions must be positive; n_test nonnegative")
        self.rng = torch.Generator().manual_seed(self.seed)
        if self.signal_vector is not None:
            mu = torch.as_tensor(self.signal_vector, dtype=torch.float64).detach().clone()
        elif self.environment is not None:
            mu = self.environment.mu.detach().clone()
        else:
            # Scalar callable laws have no generator argument.  Sampling remains
            # isolated at the object boundary through an explicit DGP seed for
            # all Gaussian/noise draws; callers wanting complete stream control
            # can supply signal_vector or an explicit environment.
            mu = torch.tensor([self.cfg.signal_law() for _ in range(self.dimensions)], dtype=torch.float64)
        if mu.shape != (self.dimensions,):
            raise ValueError(f"signal vector must have shape ({self.dimensions},)")
        self._mu = mu
        if self.environment is not None and self.environment.d != self.dimensions:
            raise ValueError("environment and dimensions disagree")
        if self.test_label_prior is not None and not 0 < self.test_label_prior < 1:
            raise ValueError("test_label_prior must lie in (0,1)")

    @property
    def law(self) -> SampleTypeLaw:
        return self.sample_type_law or FourCellSampleTypeLaw.product(
            label_prior=self.cfg.label_prior,
            supervision_ratio=self.cfg.supervision_ratio,
        )

    def sample_environment(self, *, stratified: bool = False) -> QuenchedEnvironment:
        if self.environment is not None:
            return self.environment
        if stratified:
            # Stratification is defined only for the product law; it is a
            # variance-reduction extension rather than an iid sample from a
            # general four-cell law.
            if self.sample_type_law is not None:
                raise ValueError("stratified sampling is unavailable for a general joint sample-type law")
            p, rho, n = self.cfg.label_prior, self.cfg.supervision_ratio, self.n_train
            N = round(rho * n)
            categories = torch.cat((
                torch.zeros(round(p * N), dtype=torch.long),
                torch.full((N - round(p * N),), 2, dtype=torch.long),
                torch.ones(round(p * (n - N)), dtype=torch.long),
                torch.full((n - N - round(p * (n - N)),), 3, dtype=torch.long),
            ))
            categories = categories[torch.randperm(n, generator=self.rng)]
            Y = torch.where(categories < 2, 1.0, -1.0)
            Delta = torch.where((categories == 0) | (categories == 2), 1.0, 0.0)
        else:
            Y, Delta = self.law.sample(n=self.n_train, generator=self.rng, dtype=torch.float64, device=torch.device("cpu"))
        env = QuenchedEnvironment(self._mu, Y, Delta)
        return env

    def _mixture_inputs(
        self, labels: torch.Tensor, environment: QuenchedEnvironment | None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        mu = self._mu if environment is None else environment.mu
        return (labels < 0).long(), torch.stack((mu, -mu)), self.cfg.scale

    def _sample_test_labels(self, generator: torch.Generator) -> torch.Tensor:
        # Keep the Bernoulli draw of the original signed-label generator.
        p = self.test_label_prior if self.test_label_prior is not None else self.law.label_prior
        return torch.where(torch.rand(self.n_test, generator=generator) < p, 1.0, -1.0).to(torch.float64)

    def sample(self, stratified: bool = False) -> tuple[QuenchedEnvironment, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(environment, X, X_test, Y_test)`` from one realization."""

        return self._sample_all(self.sample_environment(stratified=stratified))
