# Repository organization

The manuscript and numerical implementation are versioned together. Python
imports use the `src` package, for example `from src.config import DataConfig`.

| Directory | Role |
| --- | --- |
| `src/` | Numerical implementation and model configuration. |
| `experiments/` | Importable experiment runners, dataset loaders, and plotting functions. |
| `experiments/notebooks/` | Notebook entry points for experiments and figures. |
| `tests/` | Numerical tests, reference fixtures, and reduced experiment checks. |
| `manuscripts/` | Binary self-training, class-covariance, and discontinuous first-order LaTeX projects. |
| `research/` | Supporting derivations and validation code. |
| `docs/` | Architecture, effective-process mathematics, and repository organization. |
| `.github/workflows/` | Automated checks run by GitHub Actions. |

## Manuscript entry points

| Manuscript | Role |
| --- | --- |
| [Binary self-training](../manuscripts/binary_self_training/main.tex) | Main paper and source of the spherical binary baseline. The connected Overleaf project contains this version. |
| [Discontinuous first-order methods](../manuscripts/discontinuous_first_order/main.tex) | Source for the transport theorem and the multiclass self-training extension with class-specific covariances. |
| [Class-covariance companion](../manuscripts/class_covariance/main.tex) | Companion theory and proof reference. Its supporting derivations live in [research/class_covariance](../research/class_covariance/). |

The binary numerical section uses the approximation and statistical behavior notebooks. The [multiclass demo](../experiments/notebooks/multiclass_self_training_demo.ipynb) compares finite and reference trajectories on synthetic data with unequal class covariances.

## Naming and generated files

Use short lowercase directory names and `snake_case` for Python modules and
notebooks. LaTeX files and figures use descriptive names. The manuscript's
required figures are versioned under `manuscripts/binary_self_training/figures/`.

Generated simulation outputs and experiment figure PDFs go under the ignored `outputs/`
directory. LaTeX compilation products go under the ignored `manuscripts/binary_self_training/build/`
directory. Numerical reference fixtures are tracked under `tests/fixtures/`.

## Tests and automated checks

From the repository root, run:

```sh
MPLBACKEND=Agg python -m pytest -q
```

This includes the effective-process reference trajectories, coordinate and
gradient identities, random-stream isolation, and reduced figure experiments.
The YAML configuration in `.github/workflows/tests.yml` installs the pinned
dependencies and runs this command on GitHub pushes and pull requests.

## Manuscript and Overleaf

From the LaTeX project directory under `manuscripts/`, run:

```sh
latexmk -pdf -outdir=build -interaction=nonstopmode -halt-on-error main.tex
```

Each project writes `build/main.pdf` within its own directory. See the [Overleaf workflow](overleaf.md) for Git collaboration and source ZIP exports.