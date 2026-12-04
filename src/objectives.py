import torch
from abc import ABC, abstractmethod

from src.primitives import helmert_contrasts


class LossFunction(ABC):
    @abstractmethod
    def evaluate(self, r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the sum of per-observation losses."""
        pass

    @abstractmethod
    def gradient(self, r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the per-observation score derivatives."""
        pass

class Penalty(ABC):
    @abstractmethod
    def evaluate(self, w: torch.Tensor) -> torch.Tensor:
        """Returns the penalization value R(w)."""
        pass

    @abstractmethod
    def gradient(self, w: torch.Tensor) -> torch.Tensor:
        """Returns the subgradient/gradient vector \nabla R(w)."""
        pass

class LogisticLoss(LossFunction):
    def evaluate(self, r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        margins = y * r
        return torch.sum(torch.logaddexp(torch.zeros_like(margins), -margins))

    def gradient(self, r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        margins = y * r
        probabilities = torch.sigmoid(-margins)
        grad = -y * probabilities
        return grad


class ContrastCrossEntropy(LossFunction):
    """Cross-entropy in Helmert contrasts, with zero denoting a skipped row."""

    def __init__(self, n_classes: int):
        self.n_classes = n_classes

    def _contrast(self, r: torch.Tensor) -> torch.Tensor:
        return helmert_contrasts(self.n_classes, dtype=r.dtype, device=r.device)

    def logits(self, r: torch.Tensor) -> torch.Tensor:
        return r @ self._contrast(r).T

    def evaluate(self, r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        log_probabilities = self.logits(r).log_softmax(dim=-1)
        indices = (y.long() - 1).clamp_min(0)
        chosen = log_probabilities.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        return -torch.where(y != 0, chosen, 0).sum()

    def gradient(self, r: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        contrast = self._contrast(r)
        probabilities = (r @ contrast.T).softmax(dim=-1)
        indices = (y.long() - 1).clamp_min(0)
        gradient = probabilities @ contrast - contrast[indices]
        return torch.where((y != 0).unsqueeze(-1), gradient, 0)


class RidgePenalty(Penalty):
    def evaluate(self, w: torch.Tensor) -> torch.Tensor:
        return 0.5 * torch.sum(w ** 2)

    def gradient(self, w: torch.Tensor) -> torch.Tensor:
        return w

class HardSelection:
    """Inclusive confidence selection on independently configured raw margins."""

    def __call__(self, preactivation: torch.Tensor, pos_margin: float, neg_margin: float) -> torch.Tensor:
        selected = (preactivation >= pos_margin) | (preactivation <= neg_margin)
        return selected.to(dtype=preactivation.dtype)
