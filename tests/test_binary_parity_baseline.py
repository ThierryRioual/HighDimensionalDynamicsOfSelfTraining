"""Frozen binary inputs and paths at live experiment entry points."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.experiments import (
    ExperimentConfig, _sample_finite_training, run_effective_process_sweep,
    run_statistical_sweep,
)
from src.algorithms import SelfTrainedGradientDescent
from src.config import AlgorithmConfig, DataConfig
from src.initialization import SelfTrainingInitialization
from test_mean_field_conventions import ATOL, RTOL


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "binary_baseline"
STEP_FIELDS = ("t", "scores", "pseudo_labels", "selection", "omega", "g", "bias_residual",
               "zeta", "tau", "bias", "weight")
DISCRETE_FIELDS = {
    "Delta", "Y", "initial_pseudo_labels", "iterations", "observed_labels",
    "predictions", "pseudo_labels", "selection", "t",
}


def _config() -> ExperimentConfig:
    return ExperimentConfig(
        data=DataConfig(.81, .43, .38, 2.3, lambda: torch.randn(()).item()),
        algorithm=AlgorithmConfig(3, .23, .19, .7, margin_threshold=.21, initial_bias=.25),
        d=9, seed=73,
    )


def finite_arrays() -> dict[str, np.ndarray]:
    config = _config()
    _, env, X, w_init = _sample_finite_training(config, config.seed)
    observed = env.Y * env.Delta
    override = torch.where(observed != 0, observed, -1.)
    arrays = dict(X=X, mu=env.mu, Y=env.Y, Delta=env.Delta, w_init=w_init,
                  observed_labels=observed, initial_pseudo_labels=override)

    variants = {
        "default": (config.algorithm, None),
        "asymmetric": (replace(config.algorithm, margin_threshold=None, positive_margin=.44,
                               negative_margin=-.18, bias_step_size=.035,
                               bias_pseudo_label_param=.22), override),
        "fixed_bias_zero_thresholds": (replace(config.algorithm, initial_bias=-.27,
                                              train_bias=False, margin_threshold=0.,
                                              positive_margin=0., negative_margin=0.), None),
    }
    for label, (cfg, initial_teacher) in variants.items():
        init = SelfTrainingInitialization(cfg.initial_bias, w_init, initial_teacher)
        learner = SelfTrainedGradientDescent(cfg).fit(X, observed, init)
        for field in STEP_FIELDS:
            arrays[f"{label}/updates/{field}"] = np.asarray([
                np.asarray(getattr(step, field)) for step in learner.update_records_
            ])
        arrays[f"{label}/terminal/bias"] = learner.bias
        arrays[f"{label}/terminal/weight"] = learner.weights
        arrays[f"{label}/terminal/scores"] = learner.decision_function(X)
        arrays[f"{label}/terminal/predictions"] = learner.predict(X)
    return {name: np.asarray(value) for name, value in arrays.items()}


def statistical_notebook_arrays() -> dict[str, np.ndarray]:
    config = _config()
    priors, seeds = (.2, .5), (73, 104)
    finite = run_statistical_sweep(config, priors, seeds)
    reference = run_effective_process_sweep(config, priors, particle_count=67, seed=120)
    assert tuple(finite) == ("iterations", "0.2", "0.5")
    assert tuple(reference) == priors

    arrays = {"finite/iterations": finite["iterations"]}
    for prior in priors:
        for key, array in finite[f"{prior:g}"].items():
            arrays[f"finite/{prior:g}/{key}"] = array
        for key, array in reference[prior].items():
            arrays[f"effective/{prior:g}/{key}"] = array
    return arrays


def _assert_baseline(name: str, actual: dict[str, np.ndarray]) -> None:
    with np.load(FIXTURE_DIR / name, allow_pickle=False) as expected:
        assert actual.keys() == set(expected.files)
        for key, value in actual.items():
            reference = expected[key]
            assert (value.shape, value.dtype) == (reference.shape, reference.dtype), key
            if key.split("/")[-1] in DISCRETE_FIELDS:
                np.testing.assert_array_equal(value, reference, err_msg=key)
            else:
                np.testing.assert_allclose(value, reference, rtol=RTOL, atol=ATOL,
                                           equal_nan=True, err_msg=key)


def test_seeded_finite_inputs_and_update_records():
    _assert_baseline("finite_arrays.npz", finite_arrays())


def test_class_imbalance_notebook_arrays():
    _assert_baseline("statistical_notebook_arrays.npz", statistical_notebook_arrays())


if __name__ == "__main__":
    # Explicit recording to a new location. Pytest only reads the fixtures.
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    for name, capture in (("finite_arrays.npz", finite_arrays),
                          ("statistical_notebook_arrays.npz", statistical_notebook_arrays)):
        with (output / name).open("xb") as stream:
            np.savez_compressed(stream, **capture())
