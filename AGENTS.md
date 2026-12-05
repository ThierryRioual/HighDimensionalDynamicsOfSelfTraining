# Self-training research repository

- Use the existing entry points. Finite updates live in `src/algorithms.py`; binary effective dynamics in `src/asymptotics.py`; the multiclass Gaussian reference in `src/gaussian_reference.py`. Start with `src/config.py` for configuration and `experiments/experiments.py` for shared runners.
- For mathematical edits, follow the active manuscript and preserve its notation. The binary source is `manuscripts/binary_self_training/main.tex` and its included sections. The multiclass source is `manuscripts/discontinuous_first_order/main.tex` and its included sections. The class-covariance companion is `manuscripts/class_covariance/main.tex`. Consult `docs/effective_process.md` for the implementation mapping. Keep score scaling, confidence conventions, unlabeled-pool normalization, and finite versus effective trajectories explicit.
- Keep edits scoped to the requested result. Match the existing notebook structure and settings for related experiments. Preserve existing working-tree edits and inspect the diff before committing. Push only when requested.
- For cross-file Python questions, use a bounded Graphify query when an index is available, then verify against the source. Use exact text search for known identifiers and inspect notebook cells directly.
- Run the closest existing tests. For finite/effective changes, use the focused checks in [the research workflow](docs/research_workflow.md). Keep evolving task context in a separate task note.

## Manuscript collaboration

- For a manuscript linked to Overleaf, refresh and review the separate clone before editing when access is available. Reconcile collaborator changes before preparing a publishable revision. Follow [the Overleaf workflow](docs/overleaf.md).
- Preserve notation, assumptions, labels, and cross-references. Identify candidate results and incomplete proofs explicitly. Compile the changed manuscript locally and report unresolved references or build errors with the mathematical changes.
- Obtain explicit approval before publishing to Overleaf. Preserve collaborators' edits and keep tokens, local research notes, and build products out of shared commits.
