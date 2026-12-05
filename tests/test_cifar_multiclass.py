"""Check the five-way raw and oracle-whitened DINOv2 experiment contracts."""

import numpy as np
import pytest
import torch

import experiments.cifar_dinov2_multiclass as multiclass
from src.config import MulticlassAlgorithmConfig


class _CachedEmbeddings:
    coarse_names = {c: f"mammal {c}" for c in multiclass.MAMMAL_SUPERCLASSES}
    fine_names = {2 * c + i: f"mammal {c} subtype {i}" for c in multiclass.MAMMAL_SUPERCLASSES for i in (0, 1)}

    def load_embeddings(self, split, coarse_ids):
        rng = np.random.default_rng(11 if split == "train" else 12)
        count = 30 if split == "train" else 5
        labels = np.repeat(coarse_ids, count)
        x = rng.normal(size=(len(labels), 8)) + rng.normal(size=(len(coarse_ids), 8)).repeat(count, axis=0)
        ids = np.arange(len(labels)) + (50_000 if split == "test" else 0)
        return x.astype(np.float32), labels, ids

    def fine_labels_for_ids(self, split, ids, *, coarse_labels):
        return 2 * coarse_labels + ids % 2


def test_five_way_comparison_uses_paired_training_types_and_shared_holdouts(tmp_path, monkeypatch):
    cache = _CachedEmbeddings()
    pools = multiclass.prepare_multiclass_pools(cache, pilot_holdout_per_class=4, pilot_seed=101)
    train = cache.load_embeddings("train", multiclass.MAMMAL_SUPERCLASSES)
    rng = np.random.default_rng(101)
    pilot_ids = [rng.choice(train[2][train[1] == c], 4, replace=False) for c in pools.coarse_ids]
    assert len(pools.test[2]) == 25
    assert not np.intersect1d(pools.train[2], pilot_ids).size
    assert not np.intersect1d(pools.train[2], pools.test[2]).size

    cfg = MulticlassAlgorithmConfig(
        n_iterations=2, step_size=.1, penalty_param=.15, pseudo_label_param=1.,
        probability_thresholds=(.55, .56, .57, .58, .59),
    )
    environments = []
    reference_class = multiclass.ClassGaussianReference

    def record_environment(environment, *args, **kwargs):
        environments.append(environment)
        return reference_class(environment, *args, **kwargs)

    monkeypatch.setattr(multiclass, "ClassGaussianReference", record_environment)
    args = dict(seed=17, train_per_class=15, labeled_per_class=3, checkpoints=(0, 1, 2),
                feature_replicas=2, row_particles_per_type=16, rank_tol=1e-8)
    raw = multiclass.run_multiclass_comparison(pools, cfg, **args)
    whitened = multiclass.run_multiclass_comparison(pools, cfg, oracle_whitened=True, **args)

    for key in ("train_ids", "test_ids", "observed_labels"):
        np.testing.assert_array_equal(raw[key], whitened[key])
    np.testing.assert_array_equal(np.bincount(raw["observed_labels"]), [60, 3, 3, 3, 3, 3])
    np.testing.assert_allclose(raw["type_probabilities"], [[12 / 75, 3 / 75]] * 5)
    assert len(np.unique(raw["train_ids"])) == 75
    assert len(np.unique(raw["test_ids"])) == 25
    assert raw["aspect_ratio"] == 75 / 8
    assert whitened["oracle_whitened"]
    assert whitened["whitening_ridge"] > 0
    roots = environments[1].covariance_roots
    torch.testing.assert_close(roots @ roots, (torch.eye(8) * whitened["pooled_variance"]).to(roots).expand_as(roots))
    torch.testing.assert_close(environments[1].means.mean(dim=0), torch.zeros(8, dtype=roots.dtype))
    assert not torch.allclose(environments[0].covariance_roots, roots)

    for run in (raw, whitened):
        assert run["schema_version"] == 2
        assert run["gate"] == "softmax_probability"
        assert run["boundary_units"] == "probability"
        assert run["thresholds"] == cfg.probability_thresholds
        dino, gaussian, reference = (run["arms"][name] for name in ("dinov2", "gaussian", "reference"))
        np.testing.assert_array_equal(dino["common"]["confusion"][0], gaussian["common"]["confusion"][0])
        np.testing.assert_array_equal(reference["common"]["confusion"][0], 2 * dino["common"]["confusion"][0])
        np.testing.assert_array_equal(reference["native"]["confusion"][0], 2 * gaussian["native"]["confusion"][0])
        np.testing.assert_array_equal(dino["snapshots"][0]["weights"], gaussian["snapshots"][0]["weights"])
        np.testing.assert_array_equal(reference["snapshots"][0]["weights"], np.tile(dino["snapshots"][0]["weights"], (2, 1)))
        for arm in run["arms"].values():
            overlaps = arm["overlaps"]
            np.testing.assert_allclose(overlaps, overlaps.transpose(1, 0, 2, 4, 3))
            assert overlaps.shape == (3, 3, 5, 4, 4)
            for convention in ("common", "native"):
                metrics = arm[convention]
                counts = metrics["confusion"]
                np.testing.assert_allclose(metrics["test_error"], 1 - counts.trace(axis1=-2, axis2=-1) / counts.sum(axis=(1, 2)))
                rejection = metrics["rejection"]
                np.testing.assert_allclose(metrics["class_selection_rate"], 1 - rejection[:, :, 0] / rejection.sum(-1))
                np.testing.assert_allclose(metrics["selected_error_fraction"],
                                           (metrics["class_selected_error_fraction"] / 5).sum(axis=1))
            snapshot = arm["snapshots"][2]
            teacher, mask = cfg.teacher(torch.from_numpy(snapshot["scores"]))
            np.testing.assert_array_equal(snapshot["boundary"] >= 0, mask.numpy().astype(bool))
            np.testing.assert_array_equal(snapshot["winner"][snapshot["boundary"] >= 0], teacher[mask.bool()])
            logits = cfg.loss_function.logits(torch.from_numpy(snapshot["scores"]))
            confidence, winner = logits.softmax(dim=-1).max(dim=-1)
            np.testing.assert_array_equal(snapshot["winner"], winner.numpy() + 1)
            np.testing.assert_allclose(snapshot["confidence"], confidence.numpy(), atol=1e-15)
            np.testing.assert_allclose(snapshot["boundary"],
                                       confidence.numpy() - np.asarray(run["thresholds"])[winner.numpy()], atol=1e-15)
            np.testing.assert_allclose(snapshot["score_weights"].sum(), 1)
            near = arm["near_cutoff_mass"]
            assert near.shape == (3, 5)
            assert ((near >= 0) & (near <= 1)).all()
        np.testing.assert_allclose(
            run["arms"]["reference"]["snapshots"][0]["score_weights"].reshape(5, 2, -1).sum(-1),
            run["type_probabilities"],
        )

    file = tmp_path / "seed.npz"
    multiclass.save_multiclass_run(file, raw)
    recovered = multiclass.load_multiclass_run(file)
    assert recovered["seed"] == raw["seed"]
    assert recovered["checkpoints"] == raw["checkpoints"]
    assert recovered["gate"] == raw["gate"]
    assert multiclass.selection_boundary_units([raw, recovered]) == "probability"
    np.testing.assert_array_equal(recovered["arms"]["reference"]["snapshots"][2]["boundary"],
                                  raw["arms"]["reference"]["snapshots"][2]["boundary"])
    legacy_file = tmp_path / "original.npz"
    np.savez_compressed(legacy_file, checkpoints=np.array([0, 1, 2]), thresholds=np.full(5, .5))
    legacy = multiclass.load_multiclass_run(legacy_file)
    assert legacy["schema_version"] == 1
    assert legacy["gate"] == "logit_gap"
    assert legacy["boundary_units"] == "logit"
    with pytest.raises(ValueError, match="one selection protocol"):
        multiclass.selection_boundary_units([recovered, legacy])


def test_fine_components_preserve_pairing_and_coarse_mle_moments(monkeypatch):
    pools = multiclass.prepare_multiclass_pools(
        _CachedEmbeddings(), pilot_holdout_per_class=4, pilot_seed=101, fine_components=True,
    )
    cfg = MulticlassAlgorithmConfig(
        n_iterations=2, step_size=.1, penalty_param=.15, pseudo_label_param=1.,
        probability_thresholds=(.55, .56, .57, .58, .59),
    )
    reference_environments, designs = [], []
    reference_class = multiclass.ClassGaussianReference

    def record_reference(environment, *args, **kwargs):
        reference_environments.append(environment)
        return reference_class(environment, *args, **kwargs)

    class RecordingMixture(multiclass.ClassGaussianMixture):
        def sample_design(self, environment, **kwargs):
            design, noise = super().sample_design(environment, **kwargs)
            designs.append((environment, design, noise))
            return design, noise

    monkeypatch.setattr(multiclass, "ClassGaussianReference", record_reference)
    monkeypatch.setattr(multiclass, "ClassGaussianMixture", RecordingMixture)
    args = dict(seed=23, train_per_class=18, labeled_per_class=3, checkpoints=(0, 2),
                feature_replicas=2, row_particles_per_type=24, rank_tol=1e-8)
    for oracle_whitened in (False, True):
        coarse = multiclass.run_multiclass_comparison(pools, cfg, oracle_whitened=oracle_whitened, **args)
        fine = multiclass.run_multiclass_comparison(
            pools, cfg, oracle_whitened=oracle_whitened, fine_components=True, **args,
        )
        for key in ("train_ids", "test_ids", "observed_labels", "type_probabilities"):
            np.testing.assert_array_equal(coarse[key], fine[key])
        for key in ("test_error", "confusion", "selection_rate", "selected_error_fraction"):
            np.testing.assert_array_equal(
                coarse["arms"]["dinov2"]["common"][key], fine["arms"]["dinov2"]["common"][key],
            )
        for coarse_sample, fine_sample in zip(designs[-4:-2], designs[-2:]):
            torch.testing.assert_close(coarse_sample[2], fine_sample[2], rtol=0, atol=0)
            assert not torch.allclose(coarse_sample[1], fine_sample[1])
        env, test_env = designs[-2][0], designs[-1][0]
        assert env is reference_environments[-1]
        assert env.K == 5 and env.n_components == 10
        torch.testing.assert_close(env.means, test_env.means, rtol=0, atol=0)
        torch.testing.assert_close(env.covariance_roots, test_env.covariance_roots, rtol=0, atol=0)
        assert torch.any(env.component_probabilities[:, 1] == 0)
        components = fine["components"]
        for field in ("coarse_mean_max_abs_errors", "coarse_covariance_max_abs_errors"):
            np.testing.assert_allclose(components[field], 0, atol=1e-12)
        assert np.any(components["covariance_rank_upper_bounds"] < env.d)
        reference_arm = fine["arms"]["reference"]
        for t in (0, 2):
            snapshot = reference_arm["snapshots"][t]
            np.testing.assert_allclose(
                snapshot["score_weights"].reshape(10, 2, -1).sum(-1), components["type_probabilities"],
            )
            np.testing.assert_array_equal(
                snapshot["classes"].reshape(10, 2, -1)[:, 0, 0], components["coarse_class_ids"],
            )
        assert reference_arm["overlaps"].shape == (2, 2, 5, 4, 4)
        assert reference_arm["common"]["confusion"].shape == (3, 5, 5)
