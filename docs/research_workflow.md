# Research workflow

## Checkout

Use the checkout whose root is the local `self-training` folder as the primary Codex folder. The repository README and the current Git origin identify `ThierryRioual/HighDimensionalDynamicsOfSelfTraining`. An earlier project reference named `ThierryRioual/FeedbackDynamicsOfSelfTraining`; confirm which remote is authoritative before changing the remote or pushing.

From the checkout, use `git status --short --branch` and `git remote -v` to inspect local state. When network access is available, use `git fetch origin` followed by `git rev-list --left-right --count 'HEAD...@{upstream}'` to check the current branch against the remote. The counts are local-only commits and upstream-only commits, respectively. Review uncommitted changes separately.

## Quick verification

Use the pinned environment in the README and run from the checkout root.

```sh
.venv/bin/python -m pytest -q tests/test_confidence_selection.py tests/test_mean_field_conventions.py tests/test_se_alignment.py
```

For a small seeded run exercising both finite and effective updates:

```sh
.venv/bin/python -m pytest -q tests/test_se_alignment.py::test_finite_and_effective_process_complete_one_supervised_smoke_step
```

Expect one passing test for the smoke run. It exercises one supervised step; use the focused suite above for confidence-selection and reference-trajectory coverage. Use the existing reduced reproduction example in the README when checking experiment output.

## Graphify

Keep generated output in `graphify-out/` and use an explicit graph path if the index lives outside the checkout. Ask a narrow question, then inspect the cited source locations.

```sh
graphify query "Where are confidence thresholds applied?" --graph /path/to/graphify-out/graph.json --budget 1000
```

Refresh the index after substantial Python changes. The existing index was built from Python source; inspect Jupyter notebook cells directly.

## Task handoff

For work that spans sessions, record the research question, active manuscript or experiment, current claim and assumptions, unresolved step, relevant files, and the latest checks. Keep this note with the task and use `AGENTS.md` for durable repository guidance.
