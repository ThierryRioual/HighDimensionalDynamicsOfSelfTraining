# Binary parity baseline

Captured on 2026-12-04 from the live `bf9a38b` worktree before any further production changes. The working tree already contained the shared multiclass migration. CPU float64 runs used macOS arm64, Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2, SciPy 1.13.1, and Matplotlib 3.9.4.

The versioned revision is `bf9a38be775f83ac479303d4ce30590bd89caca0`. The captured source fingerprint is `ccba497b2cc6b2b4c8b0f750567c47fbadb021417398c3afcc46568c25115ee6`. Compute it by hashing, in sorted path order, each relative path, a NUL byte, and the 32-byte SHA-256 of the file contents for `src/*.py`, `experiments/**/*.py`, and `experiments/notebooks/*.ipynb`.

The recorded cases complement the [pooled and approximation fixtures](../mean_field_conventions/README.md). The pooled fixture covers 12 five-update paths including rank truncation and separate bias controls. The approximation fixture covers all six plotted metrics at three learning rates. Its test retains the explicit conversion of the historical effective selection denominator to the realized count. Use the published fixture tolerances of `rtol=2e-9`, `atol=2e-10`, with `atol=1e-7` only for the designated pooled diagnostic coordinates. Compare labels, masks, ranks, truncation flags, array shapes, and iteration indices exactly.

## Parity checklist

| Surface | Preserve and verify |
| --- | --- |
| `DataConfig`, `FourCellSampleTypeLaw`, `QuenchedEnvironment`, `IsotropicGaussian` | Signed float64 `Y[n]`, supervision `Delta[n]`, signal `mu[d]`, `I_L/I_U`, and `(X,U)` of shape `(n,d)`. Seed `+11` drives the finite runner's signal callable and then `w_init[d]`. Seed `+23` drives sample types and Gaussian design. The runner restores caller Torch, Python and NumPy RNG states. Statistical sweeps keep sampled row order. Monte Carlo comparison intentionally packs labeled rows before unlabeled rows. Fitted dataset comparisons use explicit train/test environments and continue the same Gaussian stream for the test design. |
| `SelfTrainingInitialization`, `AlgorithmConfig`, `SelfTrainedGradientDescent` | Scalar binary bias, `w_init[d]`, signed observed labels `[n]` with zero on unlabeled rows. `fit`, `decision_function`, `predict` and `selection_mask` retain signed raw-margin arithmetic. Use inclusive asymmetric cutoffs and positive prediction at zero. Both-zero cutoffs select all unlabeled rows. An optional `Y_init[n]` overrides only the first teacher. Test trainable, separately stepped, and frozen bias with the original bias pseudo-label coefficient semantics. |
| `FiniteStep`, `update_records_`, `weight_history_`, callbacks | `T` pre-update records and `T+1` weights and callback states. Per-row scores, teachers, masks and increments have shape `[n]`. Weight has shape `[d]`. Bias, `zeta`, `tau`, `omega` are scalars. Finite `g` and `bias_residual` include the descent rate and sign. `omega` uses the realized unlabeled count and the stored masks are zero on labeled rows. Callback state metrics cover `0…T` and residual diagnostics use the preceding update. |
| `MacroscopicStateEvolution`, `state_evolution_sample_base_sampler` | Keep `K`, separate `K_w,K_g`, sampler signatures `(count,generator,dtype,device)`, the seeded stream offsets and the existing CGS2/least-squares cutoffs. Weights and backward products have shape `[K_w]`, scores and residuals `[K_g]`, bias and errors are scalars. Effective `residual` is the frozen score gradient. `compute_trajectory()` fills the terminal diagnostic column, while `theorem_trajectory` stops residual and backward paths at `T-1`. Preserve the configured population denominator used by `selection_rate` and the realized count used by notebook selection metrics. |
| Notebook metrics | Preserve method and prior keys, repetition order, explicit iteration arrays, initialization and terminal columns, and missing-value masks. Selection and wrong-and-selected fractions both divide by the entire realized unlabeled group. Keep DINO native and common-CIFAR fields distinct and compare checkpoint weights and scores in their original coordinates. |

The source entry points are [finite sampling and runners](../../../experiments/experiments.py), [finite training](../../../src/algorithms.py), [callback histories](../../../src/callbacks.py), and [pooled state evolution](../../../src/asymptotics.py). The dataset plot fields are defined by the [MNIST](../../../experiments/mnist.py), [Fashion-MNIST](../../../experiments/fashion_mnist.py), [ISOLET](../../../experiments/isolet.py), and [DINOv2 CIFAR](../../../experiments/cifar_dinov2.py) runners.

## Notebook result contracts

| Notebook path | Output read by the notebook or its plotters |
| --- | --- |
| `approximation_accuracy.ipynb` | `run_monte_carlo_experiment` provides `iterations[T+1]`, `seeds[runs]`, and `(runs,T+1)` arrays under `self_training` and `effective_process`. Metrics are `population_error`, `bias_term`, `weight_signal_alignment`, `weight_vector_norm`, `unl_usage`, `unl_selected_error`. The latter two are fractions of all unlabeled observations, with zero for an empty group. The effective runner uses seed `+47` for each repetition. |
| `statistical_behavior.ipynb` | `run_statistical_sweep` provides a top-level time grid and string prior keys holding `(runs,T+1)` arrays. `run_effective_process_sweep` provides float prior keys with a grid and one `(T+1,)` path per prior. Both use `population_error`, `normalized_intercept`, `normalized_alignment`, `optimal_linear_error`, `alignment_regret`, `bias_regret`. The two normalizations are \(b/(\sigma\tau)\) and \(m/(\sigma\tau)\) for \(m=\mu^\top w/d\) and \(\tau=\lVert w\rVert/\sqrt d\). |
| `MNIST.ipynb`, `Fashion_MNIST.ipynb`, `ISOLET.ipynb` | Per-seed `trajectories[method]` records hold `T+1` rows. Plotted fields include `test_error`, `coverage`, `selected_error_fraction`, `intercept`, `test_score_gap`, and `weight_norm`. MNIST from scratch has `supervised_only`, `self_training`, and `finite_gaussian`. Fitted MNIST and Fashion comparisons use the dataset name plus `finite_gaussian` and `effective_process`. ISOLET uses `supervised_only` and `self_training`. The native empirical score gap is half the class-mean score difference and the pooled score gap is the signal alignment \(m\). |
| `DINOv2_CIFAR100.ipynb` | `trajectories` uses `real_self_training`, `finite_gaussian`, and `effective_process`, with `T+1` rows per seed. The common-CIFAR plots read `real_test_error`, `cifar_coverage`, `cifar_selected_error_fraction`, `intercept`, `signal_alignment` and `weight_norm`. Paired differences also read the Gaussian-native `gaussian_population_error`, `coverage`, and `selected_error_fraction`. The checkpoint densities pool raw `scores[n]` or `scores[K_g]` and `weights[d]` across seeds at each checkpoint. |

Binary `macroscopic_observables`, `finite_decomposition`, and the pooled basis and transported-history diagnostics have test and documentation consumers. The notebook runners use learner state, update-record fields, and the metric histories above. Test these surfaces at their existing units, including finite updates in \(-\eta g\) units and pooled residuals in gradient units.

## New recordings

- `finite_arrays.npz` contains a seeded Gaussian input, types, initial weights, and complete update and terminal arrays for three configurations on the same design. It covers default dynamics, asymmetric cutoffs with an initial teacher override and separate bias controls, and fixed bias with all-selected unlabeled rows.
- `statistical_notebook_arrays.npz` contains the six result arrays and iteration grids from both class-imbalance sweep APIs. It uses two priors, two finite repetitions per prior, and one pooled path per prior. Finite arrays are `(2, T+1)` and pooled arrays are `(T+1,)`.
- `dataset_notebook_arrays.npz` contains the trajectory rows emitted on the existing synthetic MNIST, Fashion-MNIST, ISOLET, and DINOv2 CIFAR inputs. It includes MNIST from scratch and fitted-Gaussian runs, plus DINO real and effective checkpoint scores and weights. Each case uses seed 42 and two updates. These reduced cases exercise the notebook result contracts without downloads or full dataset sweeps. Separate existing tests cover preprocessing and whitening invariants.

An independent replay using the production files from `git archive bf9a38b src experiments` matched all 220 new arrays bitwise. Against the existing pooled fixture, all 288 discrete values matched, the maximum absolute preactivation difference was `5.77e-15`, and the maximum diagnostic-coordinate difference was `7.56e-8`. The maximum difference against the historical approximation metric fixture was `4.44e-16` with its existing denominator conversion.

Run the focused tests from the repository root.

```sh
MPLBACKEND=Agg python3 -m pytest -q tests/test_binary_parity_baseline.py tests/test_mean_field_conventions.py tests/test_dataset_experiments.py tests/test_retained_notebooks.py
```

To reproduce the finite and statistical arrays, run the recorder against the source snapshot identified above. Supply a fresh output directory to keep the stored fixtures intact.

```sh
MPLBACKEND=Agg PYTHONPATH=. python3 tests/test_binary_parity_baseline.py /tmp/binary-baseline-replay
```

To reproduce the dataset arrays, collect the inputs to the snapshot assertions from the existing synthetic tests. Run this from the repository root and supply an unused output path.

```sh
MPLBACKEND=Agg PYTHONPATH=tests:. python3 - /tmp/dataset-notebook-replay.npz <<'PY'
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import test_dataset_experiments as suite

arrays = {}

def capture(case, run):
    arrays.update({f"{case}/{key}": value for key, value in suite.notebook_arrays(run).items()})

with patch.object(suite, "assert_notebook_baseline", side_effect=capture):
    status = pytest.main([
        "-q", "tests/test_dataset_experiments.py", "-k",
        "seeded_gaussian_trajectories or mnist_plot_uses_recorded_trajectories or cifar_gaussian_comparison",
    ])
if status:
    raise SystemExit(status)
with Path(sys.argv[1]).open("xb") as stream:
    np.savez_compressed(stream, **arrays)
PY
```
