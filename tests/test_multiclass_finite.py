"""Direct checks of the contrast objective and hard teacher in finite GD."""

import math

import torch
import torch.nn.functional as F

from src.algorithms import SelfTrainedGradientDescent
from src.config import MulticlassAlgorithmConfig
from src.initialization import SelfTrainingInitialization
from src.primitives import helmert_contrasts, logit_gap_teacher


def test_helmert_contrasts_and_class_specific_inclusive_gaps():
    H = helmert_contrasts(4, dtype=torch.float64)
    torch.testing.assert_close(H.T @ H, torch.eye(3))
    torch.testing.assert_close(H.sum(dim=0), torch.zeros(3))

    thresholds = torch.tensor([2., 2.5, 4.])
    logits = torch.tensor([[2., 0., -2.], [0., 2., -2.], [0., -4., 4.], [1., 1., -2.]])
    y_hat, selection = logit_gap_teacher(logits, thresholds)
    assert y_hat.tolist() == [1, 0, 3, 0]
    assert selection.tolist() == [1., 0., 1., 0.]

    cfg = MulticlassAlgorithmConfig(0, .1, 0., 0., (2., 2.5, 4.))
    tied_scores = torch.zeros(3, 2)
    assert cfg.predict(tied_scores).tolist() == [1, 1, 1]
    assert cfg.teacher(tied_scores)[0].tolist() == [0, 0, 0]
    # Two tied top logits still contribute log(2) at extreme score magnitudes.
    large_scores = torch.tensor([[0., 1e20], [0., 1e20]])
    torch.testing.assert_close(cfg.loss_function.evaluate(large_scores, torch.tensor([1, 0])),
                               torch.tensor(math.log(2.)))


def test_finite_teacher_accepts_exact_class_cutoffs_and_rejects_winner_ties():
    one = torch.tensor(1., dtype=torch.float64)
    below = torch.nextafter(one, torch.zeros_like(one)).item()
    above = torch.nextafter(one, torch.full_like(one, 2.)).item()
    scores = torch.tensor([[1., 0.], [below, 0.], [above, 0.], [-2., 0.],
                           [0., -1.], [0., 1.], [0., 0.]], dtype=one.dtype)
    # The two extra feature columns and sqrt(d)=2 preserve these scores exactly.
    X = 2 * torch.cat((scores, torch.zeros_like(scores)), dim=1)
    W = torch.eye(4, 2, dtype=one.dtype)
    threshold = (1 / math.sqrt(2), 2 / math.sqrt(2), 3 * (1 / math.sqrt(6)))
    cfg = MulticlassAlgorithmConfig(1, .25, 0., 1., threshold)
    y_observed = torch.tensor([0, 0, 0, 0, 0, 0, 1])
    learner = SelfTrainedGradientDescent(cfg).fit(
        X, y_observed, SelfTrainingInitialization(torch.zeros(2, dtype=one.dtype), W),
    )

    step = learner.update_records_[0]
    assert torch.equal(step.scores, scores)
    assert step.pseudo_labels.tolist() == [1, 0, 1, 2, 3, 0, 0]
    assert step.selection.tolist() == [1., 0., 1., 1., 1., 0., 0.]
    assert cfg.predict(step.scores).tolist() == [1, 1, 1, 2, 3, 1, 1]
    assert torch.count_nonzero(step.g[[1, 5]]) == 0


def test_multiclass_data_reuse_matches_frozen_autograd_objectives():
    generator = torch.Generator().manual_seed(0)
    X = torch.randn(9, 5, generator=generator)
    y = torch.tensor([1, 2, 3, 0, 0, 0, 0, 0, 0])
    w = torch.randn(5, 2, generator=generator)
    b = torch.tensor([.1, -.2])
    H = torch.tensor([[1., 1.], [-1., 1.], [0., -2.]]) / torch.sqrt(torch.tensor([2., 6.]))
    schedule = (.4, .12, .05)
    threshold = torch.tensor([.4, .6, .95])
    penalty, pseudo_weight = .2, 1.3
    cfg = MulticlassAlgorithmConfig(3, schedule, penalty, pseudo_weight, threshold)
    learner = SelfTrainedGradientDescent(cfg).fit(X, y, SelfTrainingInitialization(b, w))
    labeled = y != 0
    d = X.shape[1]

    for eta, step in zip(schedule, learner.update_records_):
        w = w.detach().requires_grad_()
        b = b.detach().requires_grad_()
        scores = X @ w / math.sqrt(d) + b
        logits = scores @ H.T
        with torch.no_grad():
            best = logits.argmax(dim=1)
            rivals = logits.scatter(1, best[:, None], -torch.inf).amax(dim=1)
            masked = logits.amax(dim=1) - rivals >= threshold[best]
            selected = masked & ~labeled
        objective = F.cross_entropy(logits[labeled], y[labeled] - 1)
        objective += pseudo_weight * F.cross_entropy(
            logits[selected], best[selected], reduction="sum",
        ) / (~labeled).sum()
        objective += penalty / (2 * d) * w.square().sum()
        grad_w, grad_b, grad_scores = torch.autograd.grad(objective, (w, b, scores))
        torch.testing.assert_close(step.scores, scores, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(step.pseudo_labels, torch.where(masked, best + 1, 0))
        torch.testing.assert_close(step.selection, selected.to(dtype=X.dtype))
        torch.testing.assert_close(step.g, -eta * X.shape[0] * grad_scores, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(step.zeta, -eta * grad_b, atol=1e-12, rtol=1e-12)
        w = w - eta * d * grad_w
        b = b - eta * grad_b

    first, second, _ = learner.update_records_
    assert 0 < first.omega < 1
    assert not torch.equal(first.pseudo_labels[~labeled], second.pseudo_labels[~labeled])
    torch.testing.assert_close(learner.weights, w, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(learner.bias, b, atol=1e-12, rtol=1e-12)
    assert torch.equal(learner.predict(X), ((X @ w / math.sqrt(d) + b) @ H.T).argmax(dim=1) + 1)
