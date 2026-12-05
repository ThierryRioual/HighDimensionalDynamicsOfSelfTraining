"""Verify that the multiclass figures represent their recorded measurements."""

from matplotlib import pyplot as plt
import numpy as np
import pytest

from experiments import _multiclass_dinov2_plots as plots


def test_multiclass_figures_use_paired_differences_and_weighted_class_distributions():
    names = ("Aquatic mammals", "Large carnivores", "Small mammals")
    classes = np.repeat(np.arange(1, 4), 2)
    confusion = np.tile(np.array([[3, 1, 0], [0, 4, 0], [2, 0, 2]]), (2, 1, 1))
    rejection = np.concatenate((np.full((2, 3, 1), 4), confusion), axis=-1)
    rng = np.random.default_rng(12)
    runs = []
    for seed_offset in (0., .04):
        arms = {}
        for method, offset in (("dinov2", 0.), ("gaussian", .05), ("reference", .08)):
            rates = {
                metric: np.array([.3, .2]) + offset + seed_offset
                for metric in plots._RATES
            }
            metrics = {
                **rates,
                **{"class_" + field: np.repeat(values[:, None], 3, axis=1)
                   for field, values in rates.items()},
                "confusion": confusion,
                "rejection": rejection,
            }
            arms[method] = {
                "common": metrics,
                "native": metrics,
                "intercept": np.zeros((2, 3)),
                "weight_norm": np.ones(2),
                "signal_alignment": np.zeros((2, 3)),
                **{field: rng.normal(size=(2, 3, 3))
                   for field in ("empirical_margin_mean", "model_margin_mean")},
                **{field: np.ones((2, 3, 3))
                   for field in ("empirical_margin_std", "model_margin_std")},
                "overlaps": np.tile(np.eye(2), (2, 2, 3, 1, 1)),
                "snapshots": {
                    t: {
                        "scores": rng.normal(size=(6, 2)),
                        "score_weights": np.tile([.1, .2], 3),
                        "weights": rng.normal(size=(4, 2)),
                        "classes": classes,
                        "labeled": np.zeros(6, dtype=bool),
                        "winner": np.tile([1, 2], 3),
                        "boundary": np.tile([.1, -.2], 3),
                    }
                    for t in (0, 1)
                },
            }
        runs.append({"arms": arms, "checkpoints": (0, 1), "schema_version": 2,
                     "gate": "softmax_probability", "boundary_units": "probability"})

    legacy = {key: runs[1][key] for key in ("arms", "checkpoints")}
    with pytest.raises(ValueError, match="one selection protocol"):
        plots.plot_selection_boundaries([runs[0], legacy], names)

    figures = []
    try:
        for plot in (
            plots.plot_common_trajectories, plots.plot_class_trajectories,
            plots.plot_paired_differences, plots.plot_checkpoint_geometry,
            plots.plot_selection_boundaries, plots.plot_confusion_and_rejection,
            plots.plot_margin_trajectories, plots.plot_history_overlaps,
        ):
            fig = plot(runs, names)
            figures.append(fig)
            fig.canvas.draw()
        paired = figures[2].axes[0]
        for method, expected in enumerate((5, 3, 8)):
            np.testing.assert_allclose(paired.lines[2 * method].get_ydata(), expected)
        boundary = figures[4].axes[0]
        np.testing.assert_array_equal(boundary.lines[0].get_xdata(), [0, 0])
        assert figures[4].axes[-1].get_xlabel() == "Winning softmax probability minus threshold"
        weights = [1 / 3, 2 / 3]
        for patch, expected in zip(boundary.patches, weights):
            data = patch.get_data()
            assert 0 in data.edges
            np.testing.assert_allclose(np.dot(data.values, np.diff(data.edges)), expected)
        rejection_panel = figures[5].axes[2].images[0]
        np.testing.assert_allclose(rejection_panel.get_array()[:, 0], .5)
        np.testing.assert_allclose(rejection_panel.get_array().sum(axis=1), 1.)
        np.testing.assert_allclose(figures[-1].axes[0].images[0].get_array(), 1.)
    finally:
        for fig in figures:
            plt.close(fig)
