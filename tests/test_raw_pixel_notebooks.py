"""Exercise the raw class-covariance notebook runners on small paired splits."""

import csv

from matplotlib import pyplot as plt
import numpy as np
import pytest
import torch

from experiments.fashion_mnist import FashionMNISTExperiment
from experiments.mnist import MNISTExperiment
from test_dataset_experiments import image_data, settings


@pytest.mark.parametrize("name", ("mnist", "fashion_mnist"))
def test_raw_pixel_comparison_saves_both_scenarios(name, image_data, tmp_path, monkeypatch):
    config = dict(settings(), sample_particles=64, particle_seed=47)
    if name == "mnist":
        exp = MNISTExperiment(tmp_path, image_data, negative_digit=0, positive_digit=1, **config)
        original = exp.mnist_split(.5, 42, (32, 16), center=False)
        centered = exp.mnist_split(.5, 42, (32, 16))
        train_ids, test_ids = original["ids"]
        np.testing.assert_array_equal(original["X_train"], exp.X_train[train_ids])
        np.testing.assert_array_equal(original["X_test"], exp.X_test[test_ids - len(exp.y_train)])
        np.testing.assert_array_equal(original["observed"], centered["observed"])
        np.testing.assert_array_equal(original["hidden"], centered["hidden"])
    else:
        exp = FashionMNISTExperiment(tmp_path, image_data, negative_label=0, positive_label=1, **config)
        original = exp.fashion_mnist_split(.5, 42, (32, 16))

    results = exp.run_raw_class_covariance(feature_replicas=2)
    observed = original["observed"]
    labels = observed.clone()
    labels[observed == 0] = original["hidden"]
    expected_traces = []
    for label in (1, -1):
        pixels = original["X_train"][labels == label]
        expected_traces.append(torch.var(pixels, dim=0, correction=0).sum().item())
    np.testing.assert_allclose(results[0][0]["class_covariance_traces"], expected_traces)
    assert [runs[0]["p"] for runs in results] == [.5, .25]
    for runs in results:
        assert set(runs[0]["trajectories"]) == {name, "finite_gaussian", "effective_process"}
        for rows in runs[0]["trajectories"].values():
            assert [row["iteration"] for row in rows] == [0, 1, 2]
            assert all(0 <= row["selected_error_fraction"] <= row["coverage"] <= 1 for row in rows)

    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    exp.show_raw_class_covariance_figures(results)
    assert sorted(path.name for path in exp.figures_dir.glob("*.pdf")) == [
        f"{name}_gaussian_raw_class_covariance_p0.25.pdf",
        f"{name}_gaussian_raw_class_covariance_p0.5.pdf",
    ]
    if name == "fashion_mnist":
        output = tmp_path / "raw_measurements.csv"
        exp.save_fashion_mnist_trajectories(results, output, save_csv=True)
        with output.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 18
        assert float(rows[0]["covariance_trace_positive"]) == pytest.approx(expected_traces[0])
        assert float(rows[0]["covariance_trace_negative"]) == pytest.approx(expected_traces[1])
