"""Exercise the raw DINO comparison and its six figure exports."""

import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt

from experiments.cifar_dinov2 import (
    DINOv2CIFAR100Experiment,
    random_head,
    save_checkpoint_distributions,
    save_dinov2_cifar100_figures,
)
from src.primitives import compute_scores


def test_raw_dinov2_comparison_preserves_coordinates_and_exports_three_pairs(tmp_path, monkeypatch):
    experiment = DINOv2CIFAR100Experiment(
        object(), class_proportions=(.5, .2), labeling_rate=.25,
        n_train=48, n_test=30, seeds=(42, 43), training_steps=2,
        checkpoint_times=(0, 2), eta=.2, reg_lambda=.1, pi=1., tau=.7,
        negative_superclasses=(0,), positive_superclasses=(1,),
        pilot_holdout_per_class=2, pilot_seed=2026, whitening_ridge_fraction=.01,
        sample_particles=64, particle_seed=47,
    )
    rng = np.random.default_rng(7)
    d = 8
    coarse = np.repeat([0, 1], 48)
    ids = np.arange(coarse.size)
    features = (rng.normal(size=(coarse.size, d)) * (1 + coarse[:, None])
                + 2 + coarse[:, None] * np.linspace(0, 1, d)).astype(np.float32)
    experiment.available_train = (features, coarse, ids)
    experiment.test_pool = (features.copy(), coarse.copy(), ids + len(ids))
    experiment.chosen_pair = ((0,), (1,))
    experiment.pilot_ids = np.array([], dtype=np.int64)
    experiment.coarse_names = {0: "negative", 1: "positive"}

    monkeypatch.setattr(experiment, "whiten_embeddings_by_class", lambda *_: pytest.fail("Raw features were whitened"))
    runs = experiment.run_raw_class_covariance(feature_replicas=2)
    assert [(run["p"], run["seed"]) for scenario in runs for run in scenario] == [
        (.5, 42), (.5, 43), (.2, 42), (.2, 43),
    ]
    for scenario in runs:
        for run in scenario:
            assert run["rank_tol"] == 1e-8
            assert run["feature_truncations"] == run["row_truncations"] == 0
            X, labels, _, _, observed = experiment._sample_comparison(run["p"], run["seed"])
            head = random_head(d, run["seed"])
            real = run["distribution_snapshots"]["real"][0]
            np.testing.assert_array_equal(real["weights"], head.w_init.numpy())
            np.testing.assert_array_equal(real["scores"], compute_scores(X, head.b_init, head.w_init).numpy())
            effective = run["distribution_snapshots"]["effective"][0]
            assert effective["score_weights"].shape == effective["scores"].shape
            masses = effective["score_weights"].reshape(2, 2, -1).sum(axis=2)
            expected = [torch.stack([(labels[(observed != 0) == flag] == c).sum()
                                     for flag in (False, True)]) for c in (1, -1)]
            np.testing.assert_allclose(masses, torch.stack(expected).numpy() / len(labels))
            for rows in run["trajectories"].values():
                assert [row["iteration"] for row in rows] == [0, 1, 2]
                assert all(0 <= row["cifar_selected_error_fraction"] <= row["cifar_coverage"] <= 1 for row in rows)

    monkeypatch.setattr(plt, "show", lambda: plt.close(plt.gcf()))
    save_dinov2_cifar100_figures(tmp_path, runs, "raw")
    cfg = experiment.head_config(steps=2, pseudo_weight=1.)
    save_checkpoint_distributions(
        tmp_path, runs, experiment.checkpoint_times,
        score_thresholds=(cfg.negative_margin, cfg.positive_margin), filename_prefix="raw",
    )
    assert {path.name for path in tmp_path.glob("*.pdf")} == {
        f"raw{suffix}_p{p:g}.pdf"
        for suffix in ("", "_selection_evaluation", "_checkpoint_distributions")
        for p in (.5, .2)
    }
    assert all(path.read_bytes().startswith(b"%PDF") for path in tmp_path.glob("*.pdf"))
