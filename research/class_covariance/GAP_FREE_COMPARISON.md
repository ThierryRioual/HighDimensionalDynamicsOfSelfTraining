# Fixed-horizon comparison without a Gram hypothesis on the original reference

The regularized reference below gives a probability bound for arbitrary bounded positive semidefinite input covariances, including zero covariances. Its hypotheses use the finite-dimensional model in [the companion draft](../../manuscripts/class_covariance/setting.tex) and a cutoff-band input for the original trajectory. Every observation enters both processes. The original learner has the same design, thresholds and update as in the draft. The perturbation is used to construct the comparison reference.

## Statement

Fix $T\ge1$ and write $m=\min(n,d)$, $a_T=3^{-(T-1)}$. Condition on the quenched environment. Use the loss, penalty and update assumptions of Theorem 2.1. Bound $A,\delta,\delta^{-1},|b^0|,\|\mu\|/\sqrt d,\|w^0\|/\sqrt d$, the update and regularity constants and $\max_c n/n_c$. At one dimension the last bound uses the actual class counts $n_c$. For a uniform rate use common bounds along the sequence. There is no requirement on any Gram of the original learner or its unperturbed reference. The two covariance matrices can be singular, noncommuting or varying with dimension.

Let $C_T$ denote a constant fixed by these upper bounds and $T$, possibly different at each occurrence. For $0<\beta<1$ put $u_\beta=\sqrt{\log(C_T/\beta)/m}$ and work in the range $u_\beta\le1$. For $0<\tau\le1$, construct the perturbed reference defined below. For deterministic bandwidths $\gamma_t>0$ at $0\le t<T$, take deterministic numbers $b_t(\gamma_t)$ such that
$$
 \mathbb P\left(\exists\, t<T:\;
 \frac1n\sum_{\Delta_i=0}
 \mathbf1_{\{\min_{\kappa\in\{\kappa_-,\kappa_+\}}|r_i^t-\kappa|\le\gamma_t\}}
 >b_t(\gamma_t)\right)\le\beta_{\rm band}.
 \tag{1}
$$
This input can be an upper quantile. Alternatively, the bound below is valid with the empirical band fractions in place of $b_t(\gamma_t)$ and with $\beta_{\rm band}=0$, in which case the radius is random.

Choose $C_T$ large enough in the following deterministic recursion, using the same constant in each line:
$$
 S_0=0,\qquad R_t^{(\tau)}=C_T(S_t+\tau),\qquad
 S_{t+1}=C_T\left(S_t+\tau+R_t^{(\tau)}+
        \sqrt{b_t(\gamma_t)+(R_t^{(\tau)}/\gamma_t)^2}\right)
 \quad(0\le t<T).
 \tag{2}
$$
Use the first formula for the terminal $R_T^{(\tau)}$ as well. Then on a common coupling, with probability at least $1-\beta-\beta_{\rm band}$, the two empirical $W_2$ distances to their perturbed reference laws satisfy
$$
\boxed{\;
 \max\{W_2(\widehat\nu_w,\widehat\nu^{(\tau)}_{w,\rm ref}),
       W_2(\widehat\nu_r,\widehat\nu^{(\tau)}_{r,\rm ref})\}
 \le C_T\tau^{-P_T}u_\beta^{a_T}
   +\left(\sum_{t=0}^T(S_t+R_t^{(\tau)})^2\right)^{1/2}.
 \;}
 \tag{3}
$$
The two marked empirical path spaces and the Euclidean costs are those of Theorem 2.1. One conservative choice of the exponent is
$$
 B_T=4T\sum_{j=0}^{2T}(4T+3)^j,\qquad
 H_T=2T+2(T-1)B_T,\qquad
 J_T=6B_T+3H_T+1,\qquad P_T=6J_T.
 \tag{4}
$$
These exponents are for a bound in terms of the original model envelopes alone. The class-specific radius recursion applied to the perturbed reference can be substantially smaller.

**Power-law bands and a vanishing rate.** If (1) admits $b_t(\gamma)\le D\gamma^\alpha+\zeta$ on $0<\gamma\le\gamma_0$ for constants $D,\alpha,\gamma_0>0$ and $0\le\zeta\le1$, take the deterministic bandwidths using (2) and balance the two terms under its square root. When $\tau+\sqrt\zeta$ is small enough, the second term of (3) is bounded by $C_T(\tau+\sqrt\zeta)^\nu$, where $\nu=(\alpha/(\alpha+2))^T$. In particular, $\tau=u_\beta^{a_T/(P_T+\nu)}$ gives
$$
 \max\{W_2(\widehat\nu_w,\widehat\nu^{(\tau)}_{w,\rm ref}),
       W_2(\widehat\nu_r,\widehat\nu^{(\tau)}_{r,\rm ref})\}
 \le C_T u_\beta^{a_T\nu/(P_T+\nu)}+C_T\zeta^{\nu/2}
 \tag{5}
$$
with failure probability at most $\beta+\beta_{\rm band}$, in the stated small-error range. Its constants also depend on $D,\alpha,\gamma_0$. Thus the comparison can converge in probability without any lower bound on the original Grams. A family of shrinking-band quantiles that vanishes only qualitatively also permits a diagonal choice of $\tau,\gamma_t$ by (2)–(3).

**Recovery of Theorem 2.1.** Treat the unperturbed reference as the candidate at $\tau=0$. If its deterministic tests pass, its numerical bound from Theorem 2.1 is available with failure probability at most $\beta$. For a fixed confidence level one may choose the reference with the smaller deterministic bound before drawing either trajectory. If the unperturbed reference has the uniform Gram gap of Theorem 2.1(iii), use it directly to obtain exactly its rate and Equation (12), with the same probability guarantee. The positive-$\tau$ branch of (3) is available without testing any unperturbed Gram. Choosing a branch from the realized learner would require separate simultaneous probability control.

## Reference construction

Use the original Gaussian matrices $U_c$ in the perturbed finite recursion. For $t\ge1$, replace the class forward query by
$$
 \Sigma_c^{1/2} w^{(\tau),t}+\tau \xi_c^t,\qquad \xi_c^t\sim\mathcal N(0,I_d).
$$
At $t=0$, use $\Sigma_c^{1/2}w^0+\tau\sqrt d\,e_c$, where $e_c$ is the unit vector along $\Sigma_c^{1/2}w^0$ when that vector is nonzero and a fixed unit vector otherwise. This costs at most $\tau$ in normalized query norm and makes the initial query deterministic with normalized norm at least $\tau$.

Use the same scalar score formula, with the perturbed forward product and the overlap of $w^{(\tau),t}$ with $\mu$. Replace the backward query in class $c$ by
$$
 f_c(r_c^{(\tau),t})+\tau \zeta_c^t,\qquad \zeta_c^t\sim\mathcal N(0,I_{n_c}),
$$
where $f_c$ applies the type-specific residual coordinatewise. Use this perturbed residual in all feedback terms, including the intercept and the explicit signal term. All added Gaussian vectors are mutually independent and independent of the original design. Reveal each fresh added vector at its half-step before querying $U_c$. These perturbed iterates serve only to construct the reference and coupling.

For the reference, use the expected bracket equations of the companion draft on the perturbed queries. Draw independent added Gaussian vectors and independent forward and backward innovation vectors. The reference expectations are over all these vectors. The scalar feedback updates still use expected averages. The reference is Gaussian-driven, with the same hard gate and penalty as the original, and its conditional innovation laws are Gaussian. Its entire trajectory need not be jointly Gaussian. [Reference equations](../../manuscripts/class_covariance/reference.tex)

## Proof

### The added queries supply the rank estimates

The exact conditional laws in the two Gaussian matrix blocks hold after adjoining the added noise to the predictable query filtration. Each added vector is drawn independently of the past and the design. The affine constraints on $U_c$ are the same as in the exact conditioning lemma with the perturbed queries substituted. Draw the exact and reference transcripts using the same added noise and the same Gaussian innovations. If a coupling including the design itself is needed, recover it from its regular conditional law given the perturbed transcript and the added noise. Finite-dimensional Borel regular conditional distributions give this gluing, which preserves the common-design marginal for the comparison with the original learner. [Exact conditioning lemma](../../manuscripts/class_covariance/conditional-appendix.tex)

At a noninitial forward reveal, $\tau \xi_c^t$ is independent of the prior feature history and of $w_{\rm ref}^{(\tau),t}$. If $u$ denotes the residual after regressing the forward query against the reference feature history, then
$$
 [u,u]_w\ge \tau^2.
$$
The deterministic initial query has the same lower bound. At a backward reveal, $\zeta_c^t$ is independent of the row history and current score, and the corresponding residual $v$ satisfies
$$
 [v,v]_c\ge \tau^2 n_c/n.
$$
These statements follow by expanding the squared regression residual before taking its infimum over deterministic coefficients. Independence and centering remove the mixed term. Consequently each augmentation of a used reference Gram has a strictly positive Schur complement. For a history of length $r\le T$, let $B$ bound each column's normalized root mean square. Its determinant is the product of the successive Schur complements and its largest eigenvalue is at most $TB^2$. Hence
$$
 \lambda_{\min}\ \ge\ \frac{(\tau^2\min_c n_c/n)^r}{(TB^2)^{r-1}}
 \ \ge\ c_T\tau^{2T} B^{-2(T-1)}.
 \tag{6}
$$
The bound applies to the perturbed reference Grams only. The terminal forward innovation also has variance at least $\tau^2$ because its query has the fresh feature noise.

### Quantitative comparison for the perturbed learner

Track a common envelope $B\ge1$ for normalized feature mean-square norms, Euclidean feature Lipschitz constants as functions of the feature Gaussians, and row growth constants of the form $|F_i|\le B(1+\sum |Z_i^s|)$. Include the deterministic intercept and normalized mean terms. The number of drivers in each row is bounded in terms of $T$. The starting envelope is bounded by the inputs of the theorem. An individual half-step acts on histories of fixed width. When their column envelopes are at most $B$, the raw brackets have norms at most $C_T B^2$. If $\ell$ denotes the smaller gap, the first regression coefficient has norm at most $C_TB^2/\ell$ and the cross-history coefficient at most $C_TB^4/\ell^2$ after substituting the first. The output is a linear combination of bounded history columns and a fresh Gaussian with scale at most $B$. Include the score, residual and parameter updates when they are next formed. Linear growth gives the row envelope even at cutoffs. The Lipschitz penalty derivative gives the feature envelope, since the feature coefficients and both scalar feedbacks are deterministic. By (6) the new envelope can be taken to be
$$
 C_T\tau^{-4T}B^{4T+3}.
$$
There are at most $2T+1$ half-steps. Iterating gives $B\le C_T\tau^{-B_T}$ and, by (6), $\ell\ge c_T\tau^{H_T}$. The row exponential-moment envelope in the simultaneous concentration lemma is at most $C_T\tau^{-B_T}$. Conditioned on the prior row Gaussian drivers, each reference score has a Gaussian innovation of standard deviation at least $\tau$, so the band slope can be taken as $D\le C_T/\tau$.

The quantitative comparison proof applies with the perturbed columns. Its raw moment estimates still use independent reference rows and Gaussian feature concentration. The shared additive row noises cancel in the residual difference. The shared feature noises cancel when comparing each current query. The exact initial scores agree with the reference on the shared first Gaussian draw because the perturbed first query is deterministic. The first residuals also agree, using the shared added row noise. Thus there are only $T-1$ cube-root losses in this comparison. [Concentration and radius induction](../../manuscripts/class_covariance/proof-quantitative.tex)

For explicit accounting of the constants, use the envelopes in the input test of Theorem 2.1(ii). For $u_\beta\le1$, their input error $u$ is at most $C_T\tau^{-2B_T}u_\beta$, and $b_*,B_1,c_a$ are at most $C_T\tau^{-B_T}$. Here $u,b_*,B_1,c_a$ are the deterministic moment and coefficient inputs from that theorem. Its kernel multiplier $L$ and propagation constants $F,U$ are bounded above by $C_T\tau^{-J_T}$ using the gap $\ell\ge c_T\tau^{H_T}$. The radius envelope at time $t$ is then at most $C_T\tau^{-3J_T}u_\beta^{a_t}$, where $a_t=3^{-(t-1)}$. The terminal score envelope is at most $C_T\tau^{-4J_T}u_\beta^{a_T}$. The input test passes if $u_\beta^{a_T}\le c_T\tau^{5J_T}$: every score radius is small and every Gram perturbation tolerance is at most $C_T\tau^{-4J_T}u_\beta^{a_T}\le\ell/2$. For the backward input in this check, the gate envelope costs at most $C_T\tau^{-(4J_T+1)/3}u_\beta^{a_t/3}$, which is bounded by $C_T\tau^{-2J_T}u_\beta^{a_T}$ for $t<T$.

In the complementary range use a normalized size bound. On the design-norm and added-noise norm event, the perturbed finite parameter and score norms are bounded by $C_T$ by induction using linear residual growth and the bounded normalized design. On the reference side, the same moment and norm events bound the realized normalized path norms by $C_T\tau^{-B_T}$. The index pairing then gives the crude bound $C_T\tau^{-B_T}$. When $u_\beta^{a_T}>c_T\tau^{5J_T}$, the first term on the right of (3) dominates this crude bound after increasing its constant. Thus the probability bound between the perturbed learner and its reference holds for each $0<\tau\le1$ with an appropriate deterministic radius. Allocate a fixed fraction of $\beta$ to this event and the rest to the design and perturbation norms; the fixed factors are absorbed in the logarithm.

### Transfer to the original learner

Run the two finite recursions on the same observations. The Gaussian block norms divided by $\sqrt n$ and the normalized norms of all added vectors are bounded by $C_T$ on the chosen event. This holds at $u_\beta\le1$ by the Gaussian rectangular and vector norm estimates. If the sum of the intercept and normalized weight errors is at most $S_t$, then the normalized score error is at most $C_T(S_t+\tau)$. Indeed the unperturbed design acts on the weight difference and the added forward query contributes at most $C_T\tau$. The deterministic initial query shift has the same bound.

Apply the cutoff crossing inequality with the original scores as the comparison point. The exceptional fraction is at most the original band fraction plus $(R_t^{(\tau)}/\gamma_t)^2$. The width is deterministic and the counts in (1) need no independence. The residual discrepancy in normalized norm, including the backward perturbation, is bounded by
$$
 L_f R_t^{(\tau)}+J_f\sqrt{b_t(\gamma_t)+(R_t^{(\tau)}/\gamma_t)^2}+C_T\tau.
$$
The intercept and weight updates of the two learners use the same design and normalize by the same $n$. Its normalized operator norm and the Lipschitz penalty derivative therefore give (2). Conditional gluing along the perturbed transcript and a union bound give the stated marginal laws and total failure probability. Match the original, perturbed and reference rows and coordinates by their indices. The normalized timewise errors give the two transport costs and hence (3).

If $b_t(\gamma)\le D\gamma^\alpha+\zeta$, use $\gamma_t=(R_t^{(\tau)})^{2/(\alpha+2)}$ in its allowed range. The gate term is of order $(R_t^{(\tau)})^{\alpha/(\alpha+2)}+\sqrt\zeta$. The score at initialization can already differ by order $\tau$ between the original and perturbed learners. Iterating through $T$ gates gives the exponent $\nu$ in (5). This transfer is the only step using the original-trajectory cutoff bands.

## The exact role of the Grams

For one half-step, the two normal equations use the input-history Gram $K_H=[H,H]$ and output-history Gram $K_J=[J,J]$. In the forward direction these are $[\Omega,\Omega]_w$ and $[G,G]_c$. In the backward direction they are $[G,G]_c$ and $[\Omega_+,\Omega_+]_w$. The deterministic reference equations use their inverses. The corresponding exact empirical formulas use pseudoinverses and orthogonal projections at every rank.

The comparison subtracts the two normal equations. If $\alpha=K_H^{-1}[H,x]$, the difference satisfies
$$
 \widehat K_H(\widehat\alpha-\alpha)
 =(\widehat{[H,x]}-[H,x])-(\widehat K_H-K_H)\alpha.
$$
The cross-history coefficient is controlled by the analogous identity for $K_J$. The inverse-gap tests are what allow small raw moment errors on the right to bound the two memory coefficient errors. The Grams also give innovation variances as Schur complements; positive forward innovation supplies a density bound at the gates in the direct comparison. The exact conditioning identity and index-matching transport cost require no gap. In (3), the only inverse-gap tests take place on the perturbed comparison, with bounds supplied by (6) and the large-error estimate covering the remaining range.

## Why the cutoff condition is substantive

Even under the standing four-cell presence convention there are cases in which the original empirical score law fails to concentrate about any deterministic-coefficient, independent-row reference. For example, take $n=d$ divisible by four, all four cells of size $n/4$, $\Sigma_+=I_d,\Sigma_-=0$, $\mu=0$, $b^0=0$, $w^0=\mathbf1_d$, $\lambda=0$, $\pi=1$, and cutoffs $\pm1$. Use class loss derivatives $\ell'(+1,x)=x-2$ and $\ell'(-1,x)=x$, which satisfy the fixed-horizon loss regularity. If $Z\sim\mathcal N(0,1)$, take $\eta=(1+\mathbb P(Z\ge1))^{-1}$.

Positive-class initial scores are independent standard normals, and negative-class initial scores are zero. The mean of $n^{-1}\mathbf1^\top g^0$ is $-1-\mathbb P(Z\ge1)$. Its centered and rescaled fluctuation has a nondegenerate Gaussian limit by the two-group central limit theorem; the labeled positive group alone gives strictly positive variance. Therefore $b^1\to1$ and $\mathbf1_{\{b^1\ge1\}}$ converges in law to a fair Bernoulli variable. The negative-class scores are all $b^1$ at that gate, so the negative unlabeled group switches collectively.

The positive-class feedback $n^{-1}\sum_{Y_i=+1}g_i^1$ converges in probability to a deterministic value $g_+$. For this calculation it suffices to condition on the positive Gaussian block. At time zero its forward column is deterministic and nonzero, its first residual second moment is positive, and the first backward feature innovation is positive. The first backward and time-one forward comparisons therefore hold using just the positive block and $b^1\to1$. The time-one forward innovation has positive variance from the first backward noise, which supplies the cutoff-band estimate for the positive residual average. At times zero and one the reference coefficients use constant type fractions and aspect ratio, and the feature brackets use $\|w^0\|^2/d=1$ and $\Sigma_+=I_d$, yielding the deterministic $g_+$.

The negative labeled contribution is $b^1/2$. With probability tending to one, the negative unlabeled contribution is $(b^1-2)\mathbf1_{\{b^1\ge1\}}/2$. Consequently
$$
 b^2=1-\eta(g_++1/2)+(\eta/2)\mathbf1_{\{b^1\ge1\}}+o_{\mathbb P}(1).
$$
A bounded Lipschitz test of the marked score paths that selects the negative class and clips $r^2$ on an interval containing these two distinct values has a nonconstant limit in law. For an independent-row reference its empirical average has variance $O(1/n)$ about a deterministic mean, even with dimension-dependent coefficients. A vanishing $W_1$ or $W_2$ discrepancy to such a reference would force the same concentration for the original test average. This example leaves open a reference with a common random branch retaining the fluctuation that decides the tie.

Perturbing the two query spaces follows the regularization idea of Gerbelot et al. Their smooth setting removes the perturbation by continuity of the updates. Here (1)–(2) quantify the additional discontinuous step, and (6)–(5) give a finite-confidence bound and a choice of perturbation scale. [Gerbelot et al., Appendix B.1, equations (B.46)–(B.49)](https://arxiv.org/pdf/2210.06591v3#page=34)
