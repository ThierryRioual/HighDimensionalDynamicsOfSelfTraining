"""Adapt evaluation snapshots to the binary image and speech notebook schemas."""

from math import nan

from src.evaluation import (
    binary_test_metrics,
    binary_weight_metrics,
    evaluate_selection,
    finite_training_snapshots,
)
from src.primitives import compute_scores


def finite_binary_trajectory(
    learner, data, *, positive_prior=None, class_errors=False, positive_fraction=False,
):
    """Collect the requested historical scalar fields from each finite state."""
    unlabeled = data["observed"] == 0
    rows = []
    for t, bias, weight, scores in finite_training_snapshots(learner, data["X_train"]):
        test_scores = compute_scores(data["X_test"], bias, weight)
        test = binary_test_metrics(test_scores, data["y_test"], positive_prior=positive_prior)
        unlabeled_scores = scores[unlabeled]
        selection = evaluate_selection(
            unlabeled_scores, learner.cfg, data["hidden"], empty_value=nan,
            selection_mask=learner.selection_mask(unlabeled_scores),
        )
        coverage = selection.selection_rate if unlabeled_scores.numel() else 0.0
        state = binary_weight_metrics(weight, bias)
        row = {"iteration": t, "test_error": test.error}
        if class_errors:
            row.update(negative_error=test.negative_error, positive_error=test.positive_error)
        row.update(coverage=coverage, selected_error_fraction=selection.selected_error_fraction)
        if class_errors:
            row["pseudo_accuracy"] = 1 - selection.selected_error_fraction / coverage if coverage else nan
        row.update(
            intercept=state["bias_term"],
            test_score_gap=test.score_gap,
            weight_norm=state["weight_vector_norm"],
        )
        if positive_fraction:
            row["predicted_positive_fraction"] = (selection.predictions == 1).double().mean().item()
        rows.append(row)
    return rows


def pooled_binary_trajectory(process):
    """Collect the same plot fields from an evaluated pooled process."""
    unlabeled = process.indicator == 0
    labels = process.label[unlabeled]
    rows = []
    for t, scores in enumerate(process.preactivation):
        scores = scores[unlabeled]
        selection = evaluate_selection(
            scores, process.algo_cfg, labels, empty_value=nan,
            selection_mask=process.selection_mask(scores),
        )
        rows.append({
            "iteration": t,
            "test_error": float(process.error[t]),
            "coverage": selection.selection_rate,
            "selected_error_fraction": selection.selected_error_fraction,
            "intercept": process.bias[t].item(),
            "test_score_gap": process.weight_signal_alignments[t].item(),
            "weight_norm": float(process.weight_norm[t]),
        })
    return rows
