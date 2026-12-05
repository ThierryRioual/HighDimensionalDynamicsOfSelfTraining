# Probability event for the fixed-horizon Wasserstein comparison

Condition on the quenched environment. Construct the exact original learner and the reference on the same sequence of fresh normals, using both blocks and every row. The design can be sampled from its conditional distribution given the original transcript. This preserves its Gaussian marginal if the design itself is needed. [Exact kernels](../../manuscripts/class_covariance/conditional-appendix.tex)

## Simultaneous event

Take $m=\min(n,d)$, $\epsilon_0=\beta/[10^4(T+2)^3]$, and $v=\log(4/\epsilon_0)$. Use the deterministic envelopes from [the quantitative theorem](QUANTITATIVE_THEOREM.md).

1. **Reference moments.** Each feature product follows from polarization of two squared Lipschitz Gaussian norms. Each raw row product is a sum over independent reference rows, with uniformly bounded exponential moments of the absolute summands. Gaussian concentration and the Bernstein calculation give the common tolerance $32\max(B^2,B_{\rm row}^2)(\sqrt{v/m}+v/m)$. Diagonal products give the norm bound for the reference columns.
2. **Fresh and projected Gaussians.** Conditional on the history, the projected Gaussian norm has the law of a standard Gaussian norm of dimension at most $T+1$. Its normalized upper bound is $(\sqrt{T+1}+\sqrt{2v})/\sqrt m$. The full Gaussian norm bound uses the original ambient dimension. Include the terminal feature residual norms, concentrating around their root mean square via Gaussian concentration and Gaussian Poincaré.
3. **Threshold-band counts.** At each update choose the bandwidth $\gamma$ deterministically. If $b_t(\gamma)$ is the expected fraction of all rows that are unlabeled and in a reference band, the empirical count divided by $n$ is at most $(e-1)b_t(\gamma)+\log(1/\epsilon_0)/n$ with failure at most $\epsilon_0$. This is the exponential Markov bound for a sum of independent Bernoulli variables.

The number of events is at most $10^4(T+2)^3$. Their intersection therefore has probability at least $1-\beta$. [Moment and probability proof](../../manuscripts/class_covariance/proof-quantitative.tex)

## Gate and endpoint propagation

Given a deterministic score radius $R$, the crossing fraction is bounded by the empirical reference band count divided by $n$, plus $R^2/\gamma^2$. The residual discrepancy has normalized norm at most the within-interval Lipschitz error plus the jump bound times the square root of that fraction. If $b_t(\gamma)\le D\gamma$, choose $\gamma=(R^2/D)^{1/3}$ to get a residual error of order $R+(DR)^{1/3}+\sqrt{v/n}$. Use zero gate error when the scores agree exactly.

The first forward draw and its scores are identical in the two paths. The first backward reveal and scalar feedbacks therefore have the base error order $\sqrt{v/m}$. The terminal score needs no gate or backward reveal. With fixed uniform history gaps, only the $T-1$ intervening gates incur a cube-root loss, so both empirical Wasserstein distances are at most a constant times $(v/m)^{3^{-(T-1)}/2}$ on the comparison event. The direct quantitative induction allows dimension-dependent gaps through its deterministic tests. [Theorem 2.1](../../manuscripts/class_covariance/quantitative-comparison.tex) · [Half-step estimate](RATE_PROOF.md)

## Finite-confidence ridge transfer for an arbitrary bounded semidefinite pair

Theorem 7.1 gives a qualitative vanishing-ridge schedule under its original-score band assumption. The following budget gives the two original-to-ridge-reference Wasserstein radii at any fixed $0<\tau\le1$ whose perturbed coupling passes the gap tests in (A). Here a ridge changes the **reference covariance** to $\Sigma_c+\tau I$; the learner of interest still uses the original design. Take $L_f,J_f,C_f,L_j$, $\eta$ and $\lambda$ from the main theorem. For the empirical targets choose $\beta_U+\beta_{\rm band}+\beta_{\rm coup}\le\beta$ with positive budgets. Reserve additional budgets for (W) and (S) if the targets are deterministic. [Canonical constants](QUANTITATIVE_THEOREM.md) · [Qualitative theorem and proof](candidate_extension.tex#L1054)

**Simultaneous design event and original size bounds.** Draw both full designs from the same two Gaussian blocks. Let $n_c$ count rows in class $c$ and use
$$
 K_U=\left[\sum_c\left(\sqrt{n_c/n}+\sqrt{d/n}+
      \sqrt{2\log(2/\beta_U)/n}\right)^2\right]^{1/2},
 \quad K_0=\|\mu\|/\sqrt d+\sqrt A\,K_U,\quad
 K_\tau=\|\mu\|/\sqrt d+\sqrt{A+\tau}\,K_U .
$$
On one event of probability at least $1-\beta_U$, stacking the two block norm bounds gives, simultaneously for all such $\tau$,
$$
 \|X\|_{\rm op}/\sqrt n\le K_0,\qquad
 \|X^{(\tau)}\|_{\rm op}/\sqrt n\le K_\tau,\qquad
 \|X^{(\tau)}-X\|_{\rm op}/\sqrt n\le K_U\sqrt\tau.
$$
Indeed, the mean matrices cancel in the difference, and spectral calculus class by class bounds the operator norm of each square-root difference by $\sqrt\tau$. This argument permits singular noncommuting pairs. [Gaussian rectangular norm bound](https://arxiv.org/pdf/1011.3027v7#page=21)

Set $A_0=|b^0|+\|w^0\|/\sqrt d$. Define, for $0\le t<T$,
$$
 A_{t+1}= A_t+\eta\lambda\bigl(|j'(0)|+L_j A_t\bigr)
             +\eta(1+K_0)C_f\{1+(1+K_0)A_t\}.
$$
On the design event $A_t$ bounds $|b^t|+\|w^t\|/\sqrt d$ and $(1+K_0)A_t$ bounds $\|r^t\|/\sqrt n$ through $t=T$. The residuals through $T-1$ satisfy $\|g^t\|/\sqrt n\le C_f\{1+(1+K_0)A_t\}$. The induction uses the intercept update, the original scaled weight update with $X^\top g^t$, and linear growth of the scalar derivatives.

**Original score-band input.** For each $t<T$ and each *deterministic* bandwidth $\gamma>0$, let $b_t(\gamma)$ be an upper quantile with failure at most $\beta_{\rm band}/T$ for the original learner's random variable
$$
 \frac1M\sum_{\Delta_i=0}
 \mathbf1_{\{\min_{\kappa\in\{\kappa_-,\kappa_+\}}|r_i^t-\kappa|\le\gamma\}}.
$$
One may supply a deterministic analytic upper bound for the quantile, or a simultaneous upper band with the same total failure probability. These quantities are additional hypotheses or inputs for a numerical rate. They concern the *original reused-data learner*. A fixed set of bandwidths $\gamma_t$ incurs total failure at most $\beta_{\rm band}$ by the union bound, even though the scores are dependent across rows and times. The choice $T=0$ uses an empty set of band events. The gate estimate uses all $n$ rows as its normalization, so the correct term here is $(M/n)b_t(\gamma_t)$.

**Transfer recursion.** Put $D_0^{(\tau)}=0$. For $0\le t\le T$ define
$$
 R_t^{(\tau)}=(1+K_\tau)D_t^{(\tau)}+K_U\sqrt\tau\,A_t.
$$
For $0\le t<T$ and a deterministic $\gamma_t>0$ set
$$
\begin{aligned}
 D_{t+1}^{(\tau)}={}&(1+\eta\lambda L_j)D_t^{(\tau)}+\eta K_U\sqrt\tau\, C_f\{1+(1+K_0)A_t\}\\
 &+\eta(1+K_\tau)\left[
 L_f R_t^{(\tau)}
 +J_f\sqrt{(M/n)b_t(\gamma_t)+(R_t^{(\tau)}/\gamma_t)^2}
 \right].
\end{aligned}
$$
Use zero for the bracket when its deterministic input radius $R_t^{(\tau)}$ is zero. The envelopes bound the original-to-ridge parameter error in $|\Delta b|+\|\Delta w\|/\sqrt d$ and score error in $\|\Delta r\|/\sqrt n$, respectively. For the score expand $X^{(\tau)}(w^{(\tau)}-w)+(X^{(\tau)}-X)w$. For the gradient expand $(X^{(\tau)})^\top(g^{(\tau)}-g)+(X^{(\tau)}-X)^\top g$, so the design perturbation multiplies the *original* residual norm. All factors shown follow after applying the original preconditioner. For the gate apply the crossing estimate with the original scores as the comparison point. This derivation controls the learner iterates even when a design block or query history is singular. Both learners have the same initial parameters, while their initial scores already differ by a quantity bounded by $K_U\sqrt\tau\,A_0$. The terminal forward step uses $R_T^{(\tau)}$ and no terminal gate.

**Compose on one space.** With failure budget $\beta_{\rm coup}$ evaluate the [canonical theorem (A)](QUANTITATIVE_THEOREM.md) for the full learner at covariances $\Sigma_c+\tau I$. Write its per-time weight and score radii as $E_t(\tau)$ and $R_t(\tau)$. Glue its kernel to the common-design construction along the ridge learner's design (or along its trajectory by regular conditional distributions). Both constructions have exactly the same ridge-learner marginal; gluing preserves the reference and original learner marginals and all probabilities of the named events. The union bound needs no independence. Matching the original indices to the corresponding ridge-reference indices through both comparisons now gives, jointly with probability at least $1-\beta$,
$$
\begin{aligned}
 W_{2,w}^{\text{original to ridge reference}}
 &\le \left[\sum_{t=0}^T\bigl(D_t^{(\tau)}+E_t(\tau)\bigr)^2\right]^{1/2},\\
 W_{2,r}^{\text{original to ridge reference}}
 &\le \left[\sum_{t=0}^T\bigl(R_t^{(\tau)}+R_t(\tau)\bigr)^2\right]^{1/2}.
\end{aligned}
$$
Hence each radius is also bounded by the sum of its two path radii by Minkowski. For the mean reference laws add the respective sampling bounds at that same ridge using the reserved budgets. These results compare to the *regularized* current-dimension reference for that choice of $\tau$. A claim about a particular unregularized reference would additionally require identification and comparison of that reference.

For a deterministic law or upper envelope of the original bands, it is valid to choose $\gamma_t$ sequentially from the deterministic budgets and to choose $\tau$ ahead of the data to minimize a deterministic combined radius for the chosen targets. Evaluation of the final probability bound uses the single selected design ridge and its chosen bandwidths. A choice after seeing the trajectory requires a uniform confidence statement or a prefixed grid and a union bound. If $b_t(\gamma)\le C\gamma^a+\xi$ for $a>0$ and small $\gamma$, then $\gamma_t=(R_t^{(\tau)})^{2/(a+2)}$ balances the two terms when that radius is small and positive. The gate contribution is then at most $C'(R_t^{(\tau)}+(R_t^{(\tau)})^{a/(a+2)}+\sqrt\xi)$. For fixed $T$ and uniformly bounded design and parameter envelopes, all original-to-ridge transfer errors are consequently at most $C_T(\sqrt\tau+\sqrt\xi)^{(a/(a+2))^T}$ whenever $\sqrt\tau+\sqrt\xi\le1$ and the chosen bandwidths lie in the specified regime. This only estimates transfer. A final algebraic rate also requires the dependence of (A) and any sampling radii on $\tau,n,d,\beta$. Qualitative shrinking-band nullity supplies the successive-limit diagonal schedule from the candidate. It alone prescribes neither a numerical vanishing-ridge schedule nor a universal polynomial approximation rate.
