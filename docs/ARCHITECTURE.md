# Mathematical architecture

## Dependency flow

`experiments/experiments.py` provides the experiment configurations, the statistical
and Monte Carlo runners. `experiments/plotting.py` plots recorded results and
exports figures. The two notebooks retain the paper parameter choices and
execution cells. Importing either module runs no experiments.

`DataConfig` describes the population. `dgp` draws a feature matrix and an
`environment` containing the realized sample vectors. `initialization` validates
the initial condition against the design and observed labels. `algorithms.fit`
runs the finite updates using `X` and `y_observed`, where `0` marks unlabeled
observations. `callbacks` receives evaluation inputs separately and records
the resulting diagnostics.

Finite GD and the reference processes use `primitives` for score and
teacher operations and use `evaluation` for shared metrics.
`gaussian_reference` uses class-specific forward and backward histories.
The pooled binary reference retains its scalar rank policy through
`asymptotics` and `orthogonal`.

## Multiclass self-training

`ClassGaussianMixture` generates rows with per-class means and PSD
covariances. `SelfTrainedGradientDescent` receives the design and observed
labels. Its matrix-valued head has $K-1$ coordinates, and
`ContrastCrossEntropy` maps scores to centered logits using Helmert
contrasts. The same fit loop handles binary and multiclass updates.

`MulticlassAlgorithmConfig` takes keyword-only `probability_thresholds`,
one per prediction class in $(1/2,1)$. Its teacher operation supplies the
lowest-index winner, winning softmax probability, signed probability offset,
selection mask, and pseudo-label. The learner freezes this decision before
differentiating cross-entropy. The full unlabeled count normalizes the
unlabeled loss at each update.

`ClassGaussianReference` uses the same configured teacher, with component
and supervision weights in the row averages. Its residuals are in gradient
units, and the update multiplies by the negative step size.
The five-class runners also obtain the checkpoint confidence offsets from
the teacher and record their units in the run archives.

## Quenched binary model

`QuenchedEnvironment(mu, Y, Delta)` in `src/environment.py` is the canonical
finite object.  It clones and validates the realised vectors and derives
`d,n,delta=n/d,I_L,I_U,N,M,rho=N/n`.  It is held fixed while GD runs.
`FourCellSampleTypeLaw` samples a general categorical law on
`(+1,1),(+1,0),(-1,1),(-1,0)`; `DataConfig(label_prior, supervision_ratio)`
remains the product/MCAR convenience model.

`IsotropicGaussian` in `src/dgp.py` generates the conditional design

$$
X_i=Y_i\mu/\sqrt d+\sigma U_i,\qquad U_i\stackrel{\rm iid}{\sim}N(0,I_d),
$$

so `Delta` controls observation, not feature generation.

## Finite binary self-training

`SelfTrainingInitialization(b_init,w_init,Y_init=None)` uses the initial score
signs by default. An optional full-index `Y_init` overrides only the first step
and requires `Y_init[I_L]=Y[I_L]`. At a finite update `t`, the default is

$$
\widehat Y^t=\mathrm{sign}(r^t) \quad (t\ge0),
\qquad \mathrm{sign}(0)=1.
$$

`SelfTrainedGradientDescent.fit(X, y_observed, initialization)` is the
single mathematical implementation. It derives `Delta = (y_observed != 0)`
and `rho = N/n`, using only the observed labels. It freezes the pseudo-labels and
raw confidence mask before forming

$$
g_i^t=-\eta_w\left[\frac{\Delta_i}{\rho}\ell'(Y_i,r_i^t)+
\frac{(1-\Delta_i)\pi}{1-\rho}S_i^t
\ell'(\widehat Y_i^t,r_i^t)\right],
$$

with a zero unlabeled term when no observations are selected. The selection
fraction `omega` remains a diagnostic and does not rescale the loss. The
weight-vector update always uses this residual with pseudo-label coefficient `pseudo_label_param`.  The
bias uses the companion residual

$$
g_{b,i}^t=-\eta_b\left[\frac{\Delta_i}{\rho}\ell'(Y_i,r_i^t)+
\frac{(1-\Delta_i)\pi_b}{1-\rho}S_i^t
\ell'(\widehat Y_i^t,r_i^t)\right],
$$

If `bias_pseudo_label_param` is omitted, $\pi_b=\pi$.
The weight rate is `step_size`; the bias rate is `bias_step_size`, defaulting
to the weight rate when unspecified. With trainable bias, the updates are

$$
b^{t+1}=b^t+n^{-1}{\bf1}^Tg_b^t,\quad
w^{t+1}=w^t-\eta_w\lambda\nabla J(w^t)+\sqrt d\,X^Tg^t/n.
$$

`AlgorithmConfig.initial_bias` defaults to zero.  The value $b^0$ is included
in every logit regardless of `train_bias`; that flag controls only whether
the bias update is applied.  Thus `train_bias=False` defines a fixed
intercept, which may be nonzero.  Explicit initialization arguments in the
low-level finite and state-evolution APIs override the configuration default.

Both retained notebook runners use `sample` and `fit`. `sample` returns
`(environment, X, X_test, Y_test)`; the runners construct
`y_observed = environment.Y * environment.Delta`. `fit` requires this observed
label vector and explicit initialization and returns the fitted estimator. The
approximation notebook groups labeled rows before unlabeled rows to preserve
a consistent numerical reduction order.

There is no split-data adapter or implicit random initialization. Users can
explicitly call `primitives.compute_scores` and
`primitives.sign_with_positive_tie` to construct an explicit score-based
initialization. Algorithm 3.2's score-sign rule is already the default of both
retained runners and the numerical kernels. Explicit alternative first-step
pseudo-labels remain available through `Y_init`. True unlabeled labels and the signal vector
in the environment affect diagnostics only, not the training updates.

`macroscopic_observables(t, environment=...)` and
`finite_decomposition(X, U, t, sigma=..., environment=...)` receive the
environment explicitly for post-training analysis. In particular, signal
alignment `m` and true-label/residual alignment `chi` are evaluated there from
the recorded weights and residuals, rather than inside the training loop.

`FiniteStep` stores the exact frozen `g`, `omega`, labels, and observables used
in each update.  Callback residual metrics read this record rather than
reconstructing a different residual after the update.

Finite GD records and callback residual diagnostics retain increment units:
`u = -eta_w * g`, where `g` is the frozen score gradient. The existing
`FiniteStep.g` field stores `u`. Effective histories
use manuscript units `g`; the descent rates appear in the parameter updates.
The effective residual is the score gradient, and parameter updates apply
the configured descent rates explicitly.

Callback score diagnostics (`population_error`, bias, norm, alignment,
selected-error fraction, and `unl_usage`) refer to the current state
`t=0,...,T`. Residual diagnostics refer to the preceding update, with zero
entries at `t=0`. The comparison runner computes both effective selection fractions directly
from current scores and divides by the realized unlabeled count, including at
initialization and at the terminal state.

## Effective dynamics

`src/asymptotics.py` keeps the projection-based orthogonal-coordinate core:
separate `K_w,K_g`, CGS2 bases with `B.T @ B/K=I`, transported `Q^[w],P^[g]`,
and small least-squares solves.  Its Gaussian convention is
`z_g` in sample space driving `q`, and `z_w` in parameter space driving `p`.
No production Gram inverse or autograd response is used.

The class separates initialization/validation, independent random streams,
trajectory views, numerical helpers, the core recursion, observables, and
diagnostic accessors. Rank and truncation histories are retained in the
effective-process records. Basis quality diagnostics are available on demand
from the orthogonal basis, without storing unused quality histories or running
an extra diagnostic SVD at each step. The basis returns each update's information
in `OrthogonalizationResult`.

`state_evolution_sample_base_sampler(law, ...)` adapts a joint sample-type law
to its existing low-level sampler.  `theorem_trajectory` presents
`(W_T,Q_T,R_T,G_{T-1},P_{T-1})`; internally retained `g^T,p^T` remain auxiliary
diagnostics.

Finite GD and state evolution also record a common, non-recursive oracle-bias
diagnostic.  For their shared test-score convention
$R^t=b^t+m^tY+\sigma\tau^tZ$, it evaluates

$$
b_{\rm oracle}^t=\frac{\sigma^2(\tau^t)^2}{2m^t}
\log\frac{p}{1-p}
$$

and the population error obtained by replacing only the evaluation intercept
$b^t$ with $b_{\rm oracle}^t$.  The actual $b^t$ remains in every finite and
effective-process update.  The internal diagnostics are recorded as `NaN` when
$m^t$ is numerically zero. The formula gives a stationary intercept, which
minimizes risk only for positive alignment when the score variance is
positive. The paper comparison runner does not export these histories.

## Reproducibility and extensions

The retained entry points are `experiments/notebooks/statistical_behavior.ipynb` and
`experiments/notebooks/approximation_accuracy.ipynb`. Their logic is implemented in
`experiments/experiments.py`. Its `ExperimentConfig` packages `DataConfig`,
`AlgorithmConfig`, dimension, and seed; `MonteCarloConfig` extends these common
fields with particle count, repetition count, and tracked metrics. Sample size
is derived from dimension and the configured data-to-dimension ratio. Simulation
functions accept configurations explicitly, and plotting functions consume
their returned results. The notebooks retain the paper configurations.

The statistical experiment uses separate seed streams for signal/weight
initialization and design generation. The approximation
experiment additionally seeds the effective process independently for each
repetition. No artificial initial-label draws are made. The two runners retain
their established observation order and callback timing. All numerical validation, including the independent
coordinate-reference and ill-conditioned CGS2 checks, is in `tests/`;
the checks require only the source and the numerical fixtures in `tests/`.

The notebooks explicitly select float64. `config.py` also retains its existing
Torch default-dtype setting. Precision and random-stream behavior are covered
by the numerical tests. The approximation
runner validates its supported comparison metrics before simulation, while
the finite callback retains its broader existing metric interface.

The binary configuration accepts two confidence probabilities through
`AlgorithmConfig.from_probability_thresholds`. It converts them once
to inclusive signed score cutoffs. Providing signed cutoffs directly
retains their exact boundary values. Binary pseudo-label weights are fixed
scalars, and the loss and penalty can be supplied explicitly.

The binary manuscript uses the total unlabeled-pool denominator and
score-sign pseudo-labels from iteration zero. Separate intercept learning
rates and pseudo-label coefficients default to the shared rate and
coefficient used in that manuscript.
