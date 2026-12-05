# Fixed-horizon Wasserstein bounds with class-specific covariance

## Main result

At fixed $T$, condition on the quenched environment and couple the original learner directly to the Gaussian-driven reference. Both processes use every observation and the original $n,N,M$. Both classes are represented in the labeled sample and in the unlabeled sample. With probability at least $1-\beta$, the two simultaneous, class-specific bounds are
$$
\boxed{\begin{aligned}
W_2\left(\frac1d\sum_k\delta_{(\mu_k,w_k^{0:T})},
         \frac1d\sum_k\delta_{(\mu_k,w_{\rm ref,k}^{0:T})}\right)
 &\le \left(\sum_{t=0}^TE_t^2\right)^{1/2},\\
W_2\left(\frac1n\sum_i\delta_{(Y_i,\Delta_i,r_i^{0:T})},
         \frac1n\sum_i\delta_{(Y_i,\Delta_i,r_{\rm ref,i}^{0:T})}\right)
 &\le \left(\sum_{t=0}^T R_t^2\right)^{1/2}.
\end{aligned}}\tag{A}
$$
Here $E_t$ is the deterministic bound for each normalized history-column and parameter error, and $R_t$ bounds $\|r^t-r_{\rm ref}^t\|/\sqrt n$. Both marked path spaces use Euclidean cost. The reference coefficients and the error radii are computed at the current dimensions before drawing the training design. The Gram tests below guarantee the tracking event. Index matching gives the displayed costs.

The same coupling yields confidence bounds to the two deterministic moving measures by adding the respective reference sampling radii in [Rates to the deterministic moving measures](REFERENCE_RATES.md). A further hypothesis on the joint geometry identifies a fixed limit. Each comparison concerns the actual hard-selection algorithm with the same observations reused across times. [Exact finite updates](candidate_extension.tex#L35) · [Qualitative comparison](candidate_extension.tex#L351) · [Fixed-law theorem](candidate_extension.tex#L580)

For an explicit dependence of the **final distances** on the worst conditioning, use [formula (C)](#closed-form-for-the-two-empirical-wasserstein-radii). Weights require $T$ updates. Scores require those updates and one additional forward query at the terminal time. That final query accounts for the extra history-conditioning factor in the score bound. Formula (A) can be substantially smaller because it uses the two gaps and innovation scale of each individual class and reveal. The reference is Gaussian-driven. Applying a hard gate or a nonlinear $j'$ can give non-Gaussian joint path laws.

### Inputs and scope

- Fix $\eta>0$, loss weight $\pi\ge0$, penalty weight $\lambda\ge0$, and $\kappa_-<0<\kappa_+$. Use the common weight, intercept, coordinatewise $j'$, and both original denominators $N,M$. The frozen loss derivative in class/supervision type $(c,e)$ is $f_{c,e}$ of candidate equation (1). The learner receives $X,\Delta Y$. True classes index the two independent Gaussian row blocks only in the generating model and proof.
- Use differentiable losses and penalty as in the manuscript, with globally Lipschitz derivatives and each supervised derivative nonconstant. Let $L_f$ bound the slopes in the three continuity regions of every $f_{c,e}$, $J_f$ bound the sum of its two absolute jumps, and $C_f$ satisfy $|f_{c,e}(r)|\le C_f(1+|r|)$. Maximize these bounds across the four types using the actual $\rho=N/n$.
- Use the current aspect ratio $\delta=n/d$ and deterministic initialization, with bounded $|b^0|,\|\mu\|/\sqrt d,\|w^0\|/\sqrt d$ for a uniform rate. For the asymptotic sufficient conditions, the two supervised type proportions have positive limits so the rank proof supplies a uniform residual variance contribution in each class. Unlabeled type fractions may tend to zero. All row norms use $\sqrt n$.
- Assume $0\preceq\Sigma_c\preceq AI$ for a known finite $A$. The finite regular-case budget accepts arbitrary relative eigenspaces and singular covariances when its half-step tests pass. The initial energy and trace-overlap conditions below are simple sufficient conditions for their eventual success at fixed confidence. For other semidefinite pairs, Section 7 of the candidate supplies a conditional ridge route. A positive-mass gate atom can defeat perturbation stability.
- Feature and row reference expectations always use the current matrices, deterministic vectors, actual type weights and normalized brackets $[F,G]_w=\mathbb E(F^\top G)/d$ and $[F,G]_c=\mathbb E(F^\top G)/n$. Draw fresh independent normals for each class, half-step and time, shared with the exact conditional kernels. Retain the forward histories $\Omega,G,Q,P$ and augment $\Omega,Q$ before the backward reveal. Exact kernels and dimensions are recorded in the [derivation](DERIVATION.md).

## Deterministic confidence inputs

Set $h=T+2$, $m=\min(n,d)$, $\epsilon_0=\beta/[10^4h^3]$ and $v=\log(4/\epsilon_0)$. Let $B\ge1$ bound normalized mean-square sizes and Gaussian Lipschitz constants of the feature reference columns. Include the deterministic signal and initial weight columns. Let $B_{\rm row}\ge1$ satisfy $\mathbb E\exp(F_i^2/B_{\rm row}^2)\le2$ for every primitive reference row entry. These bounds follow by induction through the reference equations. In particular, the finite row recursion and linear growth give a bound of the form $|F_i|\le C(1+\sum_{s=0}^T |Z_i^s|)$, so one can use $B_{\rm row}=\max(1,2(T+2)C)$.

With this failure allocation, use
$$
 a_0=32\max(B^2,B_{\rm row}^2)(\sqrt{v/m}+v/m),\quad
 b_*=\sqrt{B^2+a_0},\quad
 Z=1+\sqrt{2v/m},\quad
 p_*=\frac{\sqrt{T+1}+\sqrt{2v}}{\sqrt m}.
$$
The tolerance $a_0$ controls raw scalar moments, $b_*$ the drawn column norms, $Z$ the fresh normals, and $p_*$ the finite-rank projected normals. All are normalized using the relevant full-side size. Include the prescribed cutoff-band count at each update and the two terminal reference residual norms in the event. [Exponential concentration proof](../../manuscripts/class_covariance/proof-quantitative.tex) · [Event construction](COUPLING_EVENTS.md)

### One kernel call

Use formula (1) of [the half-step proof](RATE_PROOF.md) as a scalar function $\mathcal K(e)$, with the relevant class, time and side understood. Here $e$ bounds **each individual coupled column error** in the input, output histories, or current input appearing in this call. Its parameters in that formula are:
$$
 a=h\{a_0+2b_*e+e^2\},\qquad
 e_{\rm hist}=\sqrt h\,e,\qquad
 B_{\rm hist}=\sqrt h\,B,\qquad
 B_{\rm out}=\sqrt h\,(b_*+e).
$$
Pass $e_{\rm hist}$ as the history error in that formula. Its remaining norm inputs are $Z,p_*$. The matrix tolerance $a$ follows by normalized Cauchy–Schwarz on each pair, then by bounding the operator norm of a matrix with at most $h$ rows and columns. Skip empty terms and use the exact rank-zero initialization. Use the **two actual** reference Gram gaps in the call. In the forward direction they are those of $[\Omega,\Omega]_w$ and $[G,G]_c$. In the backward direction they are those of $[G,G]_c$ and $[\Omega_+,\Omega_+]_w$. A call succeeds if $a$ is at most half the minimum of the used gaps (capped at one). The example at initialization can exploit its deterministic query Gram if a sharper certificate is desired. If an inversion fails this test, this bound is inconclusive. It does not give a lower bound on either Wasserstein distance.

To see the main covariance dependence, for bounded sizes in the call, $l$ the smaller used gap capped at one, and $s$ its reference innovation standard deviation, the call is bounded up to the constants displayed in the half-step proof by
$$
 \frac{a}{l^{5/2}}+
 \min\left\{\sqrt{\frac{a}{l}},\frac{a}{ls}\right\}+p_* .
 \tag{B}
$$
If $s=0$ use the square-root alternative. The first power is a conservative consequence of solving two coupled finite regressions. The detailed formula separates the two gaps. Retain $B_{\rm hist},B_{\rm out},Z$ and the multiplier $\delta^{-1/2}$ or $\sqrt\delta$ for the respective reveal when using that formula.

## Computing the two radii in (A)

Start with $E_0=R_0=0$. At time $t$, $E_t$ bounds the discrepancy of each available column and each current parameter separately.

1. **Forward.** Use $e=\max(1,\sqrt A)E_t$ in each classwise kernel and denote its output by $Q_c^{\rm err}$. Set
   $$
   R_t=(1+\|\mu\|/\sqrt d)E_t+a_0+
   \left(\sum_c(Q_c^{\rm err})^2\right)^{1/2}.
   $$
   At $t=0$ use $Q_c^{\rm err}=R_0=0$ by the exact common initial draw. At $t=T$ stop after this reveal. The terminal residual norm estimate in the LaTeX theorem works even when its innovation vanishes.
2. **Gate.** Let $b_t(\gamma)$ be the expected fraction, among all $n$ rows, that is unlabeled and within distance $\gamma$ of either cutoff in the reference. For $R>0$ and a deterministic bandwidth use
   $$
   \mathcal G_t(R)=L_f R+J_f
   \sqrt{\min\left\{1,(\exp(1)-1)b_t(\gamma)+\log(1/\epsilon_0)/n+R^2/\gamma^2\right\}},
   \qquad \mathcal G_t(0)=0 .
   $$
   Use $g_{\rm err}=\mathcal G_t(R_t)$. Choose the bandwidth before sampling. If $b_t(\gamma)\le D\gamma$, a choice is $\gamma=(R_t^2/D)^{1/3}$ when $R_t>0$.
3. **Backward and update.** In each class use the augmented forward history and column error $e=\max\{E_t,\sqrt A E_t,\max_c Q_c^{\rm err},g_{\rm err}\}$. With backward outputs $P_c^{\rm err}$ set
   $$
   \begin{aligned}
   e_b&=E_t+\eta(g_{\rm err}+a_0),\\
   e_w&=(1+\eta\lambda L_j)E_t+
   \frac{\eta\|\mu\|}{\sqrt d}(g_{\rm err}+a_0)+
   \frac{\eta}{\sqrt\delta}\sum_c\|\Sigma_c^{1/2}\|_{\rm op}P_c^{\rm err},\\
   E_{t+1}&=\max\{e,E_t,e_b,e_w,\max_c P_c^{\rm err}\}.
   \end{aligned}
   $$

Summing the squared radii across times gives (A), including zero error for both empirical paths at $T=0$. [Detailed linear algebra](RATE_PROOF.md) · [LaTeX radius recursion](../../manuscripts/class_covariance/quantitative-comparison.tex)

## Uniform and deteriorating geometry

At initialization $(s_{{\rm f},c}^0)^2=(w^0)^\top\Sigma_c w^0/d$. Conditional on the feature history before the time-$t$ backward reveal, independent Gaussian innovations in both classes supply the lower bound
$$
(s_{{\rm f},c}^{t+1})^2
\ \ge\ \frac{\eta^2}{\delta}\sum_{b=\pm1}
   (s_{{\rm b},b}^{t})^2\,\frac{\operatorname{tr}(\Sigma_c\Sigma_b)}d .
$$
The normalized trace is the conditional energy of $\Sigma_c^{1/2}$ applied to the fresh weight noise. The left side is the minimum expected normalized squared error of linear regression on the past. Each new variance is the Schur complement of the corresponding augmented reference Gram. If $K$ is a preceding nonsingular Gram, $\alpha$ the regression coefficient and $s^2>0$ the new Schur complement, the augmented inverse is $\operatorname{diag}(K^{-1},0)+(\alpha,-1)(\alpha,-1)^\top/s^2$, using column concatenation. Hence its norm is at most $\|K^{-1}\|+(1+\|\alpha\|^2)/s^2$. For supervised types the backward residual variance is bounded below by averaging $\operatorname{Var}(f_{c,e}(m+sZ)\mid m)$ on a positive-mass set of bounded conditional means $m$ with $s>0$. This explains the roles of both covariance geometry and the hard-selection thresholds. [Rank lemma](candidate_extension.tex#L234)

**Uniform regime.** Suppose the two liminf conditions (ND) of the candidate hold. Its rank lemma bounds the inverse gaps, amplitudes away from zero in the used blocks, moments and Lipschitz constants uniformly for fixed $T$. At fixed $\beta$ and $n\asymp d$ the base scale is $v=d^{-1/2}$. After the exact initial forward step, the first shared weight and intercept errors are $O_\beta(v)$. Each later gate costs at worst a cube root and the terminal score uses no gate. The common coupled empirical radii are consequently
$$
O_{\mathbb P}\!\left(v^{\,3^{-(T-1)}}\right)\qquad (T\ge1).
$$
This includes the previously discussed, weaker $O_{\mathbb P}(v^{\,3^{-T}})$ estimate. Constants depend on fixed $T$, the environment bounds and quantitative lower bounds. For $T=1$ the result is $O_{\mathbb P}(v)$ for **both** paths. No rate of stabilization of the covariance sequence enters. For numerical finite-confidence values use the two sums in (A), including the actual gaps; the asymptotic $O_{\mathbb P}$ abbreviates the behavior at fixed confidence.

**Varying geometry.** As a local illustration of (B), take $a=O(d^{-x})$, $l\gtrsim d^{-y}$ and $s\gtrsim d^{-z}$ with bounded remaining envelopes and fixed confidence. The inverse contribution is $O(d^{-x+5y/2})$, and the amplitude contribution is $O(\min\{d^{-(x-y)/2},d^{-x+y+z}\})$ when the gap test passes. If the resulting score error is $O(d^{-x_r})$, the gate term is $O(d^{-(x_r-z)/3}+n^{-1/2})$ for $x_r>z$. Apply these exponents at successive half-steps; a single minimum input covariance eigenvalue cannot determine a final trajectory rate. A singular shared projector of rank proportional to $d$ can satisfy (ND). For nearly redundant queries, compare the Gram error with the actual used gap. A reduced basis is legitimate only if both histories convey the same transcript and future queries retain access to all revealed products. In particular, normalizing a small residual query can reveal an entire Gaussian direction.

**Unrestricted degeneracy.** At fixed covariance ridge strength $\tau>0$, apply (A) with its gap tests to the learner with $\Sigma_c+\tau I$ and its reference. To compare to the original learner, add the same-row perturbation error using the original score band and the $O(\sqrt\tau)$ normalized design difference. The finite-confidence transfer gives two radii including the terminal score. For example, if a confidence bound on every original band is $C\gamma^a+\xi$ for $a>0$, the additional path error is bounded by $C_T(\sqrt\tau+\sqrt\xi)^{(a/(a+2))^T}$ in the stated small-error range. That term is added to the comparison budget computed **at the same $\tau$**. An atom at a cutoff can give an order-one first intercept discrepancy. A vanishing-ridge schedule under qualitative band nullity is an existence result. A numerical rate requires the band modulus, its confidence level, and the ridge-dependent history gaps and envelopes. [Finite-confidence ridge transfer](COUPLING_EVENTS.md#finite-confidence-ridge-transfer-for-an-arbitrary-bounded-semidefinite-pair) · [Perturbation proof and obstruction](candidate_extension.tex#L1054)

## Deterministic moving targets and fixed limits

For the moving deterministic targets use
$$
\nu_{w,\rm ref}=d^{-1}\sum_k\mathcal L(\mu_k,w_{\rm ref,k}^{0:T}),
\qquad
\nu_{r,\rm ref}=n^{-1}\sum_i\mathcal L(Y_i,\Delta_i,r_{\rm ref,i}^{0:T}).
$$
Allocate $\beta_0+\beta_w+\beta_r=\beta$, use $\beta_0$ in (A), and add the weight and score sampling radii (W) and (S) in [the sampling proof](REFERENCE_RATES.md) to the respective right-hand sides. That proof allows dependent reference feature coordinates and a vanishing proportion of large coordinate means. A fixed-law bound adds $W_2(\nu_{w,\rm ref},\nu_w)$ or $W_2(\nu_{r,\rm ref},\nu_r)$ by the triangle inequality. Existence and speed of these last deterministic biases require their own geometry conditions. [Geometry assumptions](ASSUMPTIONS.md)

The quantitative guarantee concerns fixed $T$, empirical measures first, then the deterministic reference and then the optional fixed limit. Finite-dimensional curvature and the long-time switching theorem keep their existing assumptions and order of limits. [Proof status ledger](CLAIMS.md) · [Implementation instructions](HANDOFF.md)

## Closed form for the two empirical Wasserstein radii

Here is a conservative consequence of (A) that displays covariance dependence directly in each final distance. Use $T\ge1$. Bound the moment and Lipschitz envelope $B$, $\delta,\delta^{-1}$, the fresh normalized norm bound $Z$, the initial norms, the threshold jump and slope bounds, and all fixed algorithm coefficients by deterministic constants. The constants $C_T\ge1$ below depend only on these upper bounds and $T$. If the upper bounds vary with the geometry, use their current values in the recursion (A) or retain that dependence in $C_T$.

Let $l$ be the minimum of one and all reference eigenvalue gaps used by the half-steps through the terminal forward query, omitting empty inversions. Let $s_{\rm ker}$ be the smallest positive reference standard deviation in the forward and backward comparisons where the innovation amplitude must be estimated. Use this corollary when all such amplitudes are positive. The exactly matched initial forward draw requires no such bound. Set
$$
 K=1+l^{-5/2}+(l s_{\rm ker})^{-1},\qquad
 u=\max\left\{a_0,p_*,\sqrt{\log(1/\epsilon_0)/n}\right\}.
$$
Use one for an empty gap minimum, and omit $(l s_{\rm ker})^{-1}$ when the corresponding minimum is empty. For the gate let $D\ge1$ satisfy $b_t(\gamma)\le D\gamma$ at times $1\le t<T$ and the deterministic bandwidths used below. An explicit choice is $D=\max(1,4/(\sqrt{2\pi}\,s_{\rm gate}))$ using the smallest forward standard deviation among classes with unlabeled rows at those times. If $T=1$, take $D=1$. This formulation also admits a directly evaluated band bound sharper than the inverse minimum standard deviation.

On the event used for (A) define the deterministic budget $x_t=E_t+u$. Assume $u\le1$, the two half-step gap tests in (A) pass, and the budgets stay in the following small-error range. The column errors in each kernel call and the score bounds used through $t<T$ are at most one. Require also $Kx_t\le1$ for $1\le t<T$. These are deterministic checks on (A) at the current dimension. In this range the input product discrepancy $h(a_0+2b_*e+e^2)$ is at most $C_T(e+u)$. Using the linear innovation bound $V/s$ in (1) of the half-step proof therefore bounds each kernel output discrepancy by $C_T K(e+u)$. At time zero the exact gate gives
$$
 x_1\le C_T K u.
$$
At each later forward time, $R_t,R_t^*\le C_T Kx_t$, including the last score. With $R\le1$, using $\gamma=(R^2/D)^{1/3}$ in the gate budget gives $\mathcal G_t(R)\le C_T(D^{1/3}R^{1/3}+u)$. The backward and parameter updates then give
$$
 x_{t+1}\le C_T K^{4/3}D^{1/3}x_t^{1/3},
 \qquad 1\le t<T .
$$
To see the bound on the augmented backward input, its forward-history error is at most $C_T Kx_t$ and its residual error is at most $C_T D^{1/3}(Kx_t)^{1/3}+C_Tu$. The smallness test $Kx_t\le1$ bounds the forward-history error on the same cube-root scale. These checks impose quantitative restrictions when the gaps shrink. The sharper recursion (A) can give a finite estimate beyond the range of this simplification.

For $a_T=3^{-(T-1)}$, iteration gives
$$
 x_T\le
 (C_T K^{4/3}D^{1/3})^{\,3(1-a_T)/2}
 (C_T K u)^{a_T}.
$$
The corresponding bound for $x_t$ with $t\le T$ is bounded by $C'_T K^{2-a_T}D^{(1-a_T)/2}u^{a_T}$ since $K,D\ge1$ and $u\le1$. Apply (A) using $R_0=0$, $R_t\le C_T Kx_t$ for $t\ge1$, and absorb $\sqrt T$ in the constant. With joint probability at least $1-\beta$,
$$
\boxed{\begin{aligned}
 W_2(\widehat\nu_w,\widehat\nu_{w,\rm ref})
   &\le C'_T K^{\,2-a_T}D^{(1-a_T)/2}u^{a_T},\\
 W_2(\widehat\nu_r,\widehat\nu_{r,\rm ref})
   &\le C'_T K^{\,3-a_T}D^{(1-a_T)/2}u^{a_T}.
\end{aligned}}\tag{C}
$$
Here the extra $K$ in the score bound pays for the terminal forward query. At $T=1$ the bounds are $C'_1 Ku$ for weights and $C'_1 K^2u$ for scores, with no density penalty. At $T=0$ both empirical distances are zero under the initialized coupling. For growing $K$ or $D$, these sufficient rates require the right-hand sides to vanish and the stated gap and smallness tests to pass. They are upper bounds on the cost of this comparison. The covariance matrices determine $l,s_{\rm ker},D$ through the two reference history recursions. No positive minimum input covariance eigenvalue or covariance limit appears in (C). [Kernel estimates and covariance-sensitive half-steps](RATE_PROOF.md)

**Polynomial deterioration.** For example, fix the confidence level and assume bounded remaining envelopes, $n\asymp d$, $u=O(d^{-x})$, $l\gtrsim d^{-y}$, $s_{\rm ker}\gtrsim d^{-z}$ and $D=O(d^g)$ for $x>0$, $y,z,g\ge0$. Set $k=\max\{5y/2,y+z\}$. Whenever the stated tests pass, (C) gives the following powers of $d$ for the two *final* distances at that confidence:
$$
\begin{aligned}
W_2(\widehat\nu_w,\widehat\nu_{w,\rm ref})
 &\le C_T d^{-x a_T+(2-a_T)k+g(1-a_T)/2},\\
W_2(\widehat\nu_r,\widehat\nu_{r,\rm ref})
 &\le C_T d^{-x a_T+(3-a_T)k+g(1-a_T)/2}.
\end{aligned}
$$
For instance, at fixed confidence and with bounded envelopes, $x=1/2$. If the upper exponent for scores is negative, both rates tend to zero on these events. To deduce convergence in probability, require the checks and these decay bounds at every fixed confidence level for all sufficiently large dimensions (the constants may depend on confidence). A denominator involving $\lambda_{\min}(\Sigma_c)$ would assign an infinite cost to a shared projector with a null space. Here such a projector has $y=z=g=0$ under (ND), giving the same dimensional exponent as for equal spheres. Conversely, if $J_f=0$ then the residual comparison is just $L_f R$ for the very same algorithm. With uniform gaps and positive innovation scales, the induction in (A) is linear at every step in that case and both distances are $O_{\mathbb P}(d^{-1/2})$ at each fixed $T$.
