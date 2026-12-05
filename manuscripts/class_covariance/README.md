# Class-specific covariance companion manuscript

The LaTeX root is [main.tex](main.tex). The paper follows the project manuscript's article layout, theorem numbering, notation and appendix proof structure.

Build from the project root with the following command.

```sh
latexmk -cd -pdf -halt-on-error -interaction=nonstopmode -outdir=build manuscripts/class_covariance/main.tex
```

The compiled document is written to `manuscripts/class_covariance/build/main.pdf`.

- The [three-error decomposition](overview.tex) introduces the trajectory coupling, reference sampling and fixed-law errors.
- [Theorem 2.1](weighted-comparison.tex) gives the weighted coupling bounds with no logarithmic dimension losses. The [reference construction](reference.tex) and [score rematching theorem](score-transport.tex) follow it. The [Euclidean bounds](quantitative-comparison.tex) and [covariance certificates](elliptic-comparison.tex) are in the appendices.
- The [sampling theorem](sampling.tex) gives separate finite-confidence bounds for independent score rows and dependent weight coordinates. The [sampling appendix](proof-sampling.tex) constructs the multiscale transport plans.
- The [fixed-law results](geometry.tex) state the geometry requirements and deterministic bias bounds. The [weighted deterministic proof](proof-weighted-closure.tex) gives explicit gains for the input discrepancies.
- The [combined comparison](combined-comparison.tex) assembles the three bounds and gives the pooled isotropic specialization. The main text closes with statistical, long-time and degenerate-history results.

The companion synthesizes the [quantitative notes](../../research/class_covariance/QUANTITATIVE_THEOREM.md), [source audit](../../research/class_covariance/SOURCES.md) and [earlier candidate](../../research/class_covariance/candidate_extension.tex). [The project manuscript](../binary_self_training/main.tex) supplies the notation and the isotropic baseline.

The [query-perturbation extension](../../research/class_covariance/GAP_FREE_COMPARISON.md) proves a separate bound without a gap assumption on the unperturbed Grams. It includes a cutoff-atom example and the steps of the comparison where the Grams enter.
