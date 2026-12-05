"""Direct checks of the contrast objective and hard teacher in finite GD."""

import math

import pytest
import torch
import torch.nn.functional as F

from src.algorithms import SelfTrainedGradientDescent
from src.config import MulticlassAlgorithmConfig
from src.initialization import SelfTrainingInitialization
from src.primitives import helmert_contrasts, probability_teacher


def test_helmert_contrasts_and_class_specific_probability_thresholds():
    H = helmert_contrasts(4, dtype=torch.float64)
    torch.testing.assert_close(H.T @ H, torch.eye(3))
    torch.testing.assert_close(H.sum(dim=0), torch.zeros(3))

    thresholds = torch.tensor([.80, .90, .98])
    logits = torch.tensor([[2., 0., -2.], [0., 2., -2.], [0., -4., 4.], [1., 1., -2.]])
    decision = probability_teacher(logits, thresholds)
    assert decision.winner.tolist() == [1, 2, 3, 1]
    assert decision.labels.tolist() == [1, 0, 3, 0]
    assert decision.selection.tolist() == [1., 0., 1., 0.]
    assert torch.equal(decision.boundary >= 0, decision.selection.bool())
    for field, shifted in zip(decision, probability_teacher(logits + 1000, thresholds)):
        assert torch.equal(field, shifted)

    cfg = MulticlassAlgorithmConfig(0, .1, 0., 0., probability_thresholds=thresholds)
    tied_scores = torch.zeros(3, 2)
    assert cfg.predict(tied_scores).tolist() == [1, 1, 1]
    assert cfg.teacher(tied_scores)[0].tolist() == [0, 0, 0]
    # Two tied top logits still contribute log(2) at extreme score magnitudes.
    large_scores = torch.tensor([[0., 1e20], [0., 1e20]])
    torch.testing.assert_close(cfg.loss_function.evaluate(large_scores, torch.tensor([1, 0])),
                               torch.tensor(math.log(2.)))
    assert cfg.teacher(large_scores)[0].tolist() == [0, 0]


def test_probability_compares_all_rivals_and_includes_exact_threshold():
    cutoff = math.log(4.)
    logits = torch.tensor([[cutoff, 0., 0., 0., 0.], [cutoff, 0., -10., -10., -10.]])
    decisions = probability_teacher(logits, torch.full((5,), .79))
    assert decisions.labels.tolist() == [0, 1]
    torch.testing.assert_close(decisions.confidence[0], torch.tensor(.5))

    row = logits[1:]
    exact = row.softmax(-1)[0, 0]
    below = torch.nextafter(exact, torch.zeros_like(exact))
    above = torch.nextafter(exact, torch.ones_like(exact))
    labels = [probability_teacher(row, tau.repeat(5)).labels.item() for tau in (below, exact, above)]
    assert labels == [1, 1, 0]

    # A float32 threshold can round to 1/2 on a device without float64.
    exact = torch.full((2,), math.nextafter(.5, 1.), dtype=torch.float64)
    leading = exact.float()
    rounding = (leading.double() - exact).float()
    tied = probability_teacher(torch.zeros((1, 2), dtype=torch.float32), leading, rounding=rounding)
    assert tied.boundary.item() < 0
    assert tied.labels.tolist() == [0]


@pytest.mark.parametrize("thresholds", [(0.5, .7), (.7, 1.), (.8,), (.7, float("nan"))])
def test_probability_thresholds_must_lie_in_open_interval(thresholds):
    with pytest.raises(ValueError, match="probability threshold"):
        MulticlassAlgorithmConfig(1, .25, 0., 1., probability_thresholds=thresholds)


def test_finite_teacher_accepts_exact_class_cutoffs_and_rejects_winner_ties():
    one = torch.tensor(1., dtype=torch.float64)
    below, above = .999999, 1.000001
    scores = torch.tensor([[1., 0.], [below, 0.], [above, 0.], [-2., 0.],
                           [0., -1.], [0., 1.], [0., 0.]], dtype=one.dtype)
    # The two extra feature columns and sqrt(d)=2 preserve these scores exactly.
    X = 2 * torch.cat((scores, torch.zeros_like(scores)), dim=1)
    W = torch.eye(4, 2, dtype=one.dtype)
    logits = scores @ helmert_contrasts(3, dtype=scores.dtype).T
    probabilities = logits.softmax(-1)
    threshold = (probabilities[0, 0], probabilities[3, 1], probabilities[4, 2])
    cfg = MulticlassAlgorithmConfig(1, .25, 0., 1., probability_thresholds=threshold)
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
    threshold = torch.tensor([.51, .53, .66])
    penalty, pseudo_weight = .2, 1.3
    cfg = MulticlassAlgorithmConfig(3, schedule, penalty, pseudo_weight, probability_thresholds=threshold)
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
            confidence = F.softmax(logits, dim=1).gather(1, best[:, None]).squeeze(1)
            masked = confidence >= threshold[best]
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
