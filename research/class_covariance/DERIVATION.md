# Derivation of the class-covariance dynamics

The fixed-horizon comparison in the [candidate proof](candidate_extension.tex#L351) starts from the actual reused-data update. It gives a deterministic equivalent for bounded positive semidefinite covariance pairs with positive initial query energies and class covariance overlaps, including noncommuting pairs. A dimension-independent limit uses one of the additional geometry conditions in [ASSUMPTIONS.md](ASSUMPTIONS.md).

## From the objective to the two Gaussian blocks

The quantitative extension uses the same exact and reference equations derived below. For each class the forward query has size $n_c$ and its backward query has size $d$. At time $t$, $\Omega,P$ are $d\times t$ and $G,Q$ are $n_c\times t$. Appending the current forward column gives $\Omega_+,Q_+$ with $t+1$ columns. The actual and reference marked path laws live respectively on $\mathbb R^{T+2}$ for coordinates and $\{-1,1\}\times\{0,1\}\times\mathbb R^{T+1}$ for rows at every dimension. The equal-index coupling transports them on these fixed spaces. [Finite-confidence comparison](QUANTITATIVE_THEOREM.md)

Write $\rho=N/n$, $\delta=n/d$, and $C(r)=\mathbf1_{\{r\ge\kappa_+\}}-\mathbf1_{\{r\le\kappa_-\}}$, with $\ell'(0,r)=0$. The residual in manuscript units is
$$
g_i^t=\frac{\Delta_i}{\rho}\ell'(Y_i,r_i^t)
+\frac{\pi(1-\Delta_i)}{1-\rho}\ell'(C(r_i^t),r_i^t).
$$
Differentiation with the teacher fixed gives $\partial_b L=\mathbf1^\top g^t/n$ and $\nabla_w L=X^\top g^t/(n\sqrt d)+\lambda j'(w^t)/d$. The weight part of the preconditioner multiplies this last derivative by $d$. In class $c$, the score matrix is the sum of the mean contribution $c\mathbf1\mu^\top/d$ and $(U_c/\sqrt d)\Sigma_c^{1/2}$. Therefore
$$
\begin{aligned}
\omega_c^t&=\Sigma_c^{1/2}w^t,&
q_c^t&=U_c\omega_c^t/\sqrt d,&
p_c^t&=U_c^\top g_c^t/\sqrt n,\\
r_c^t&=(b^t+c\mu^\top w^t/d)\mathbf1+q_c^t,&
b^{t+1}&=b^t-\eta\mathbf1^\top g^t/n,\\
w^{t+1}&=w^t-\eta\left(\lambda j'(w^t)+\mu\,Y^\top g^t/n+
\delta^{-1/2}\sum_c\Sigma_c^{1/2}p_c^t\right).
\end{aligned}
$$
These are finite-sample identities at every step. Sorting the generating rows by their fixed true class gives independent standard Gaussian blocks and reorders the same observations. The selected unlabeled loss still has denominator $M$, and the learner obtains all its residuals from the observed labels and scores. With $\Sigma_\pm=\sigma^2 I$, the same Gaussian rows reproduce the original data and updates pathwise. [Model and derivation](candidate_extension.tex#L35) · [Original objective](../../manuscripts/binary_self_training/setting.tex#L186)

## Conditioning and memory coefficients

For one class, suppress $c$ and stack columns before time $t$ in $\Omega,G,Q,P$. At the next forward query, the past fixes $U_c\Omega=\sqrt d\,Q$ and $U_c^\top G=\sqrt n\,P$. The fluctuation of $U_c$ on that affine constraint set has the law of $(I-\Pi_G)\check U_c(I-\Pi_\Omega)$ for an independent standard Gaussian matrix $\check U_c$. The conditional mean is $U_c\Pi_\Omega+\Pi_G U_c(I-\Pi_\Omega)$. This follows by orthogonal projection in the Frobenius inner product. It applies to the joint adaptive transcript because each new pair of queries is fixed given the past and the new constraints act separately on the two Gaussian blocks. After observing $q^t$ the forward histories become $\Omega_+,Q_+$.

Writing $u=(I-\Pi_\Omega)\omega^t$ and $v=(I-\Pi_G)g^t$, the exact successive conditional laws are
$$
\begin{aligned}
q^t&=Q\Omega^\dagger\omega^t+\sqrt\delta\,G(G^\top G)^\dagger P^\top u
  +\frac{\|u\|}{\sqrt d}(I-\Pi_G)h_c^t,\\
p^t&=PG^\dagger g^t+\delta^{-1/2}\Omega_+(\Omega_+^\top\Omega_+)^\dagger Q_+^\top v
  +\frac{\|v\|}{\sqrt n}(I-\Pi_{\Omega_+})k_c^t.
\end{aligned}
$$
Here the normal vectors are fresh at the appropriate half-step. These formulas retain all dependence induced by reusing the data. The pseudoinverses include finite-sample singular cases. [Exact conditioning lemma](candidate_extension.tex#L124)

For the reference, use $[F,H]_w=\mathbb E[F^\top H]/d$ on feature histories and $[F,H]_c=\mathbb E[F^\top H]/n$ on the rows of class $c$. Use the scalar expected signal overlap, mean gradient and label-weighted gradient in the update. In each class regress with these inner products, giving
$$
\begin{aligned}
\alpha&=[\Omega,\Omega]_w^{-1}[\Omega,\omega^t]_w,&u&=\omega^t-\Omega\alpha,\\
q^t&=Q\alpha+\delta^{-1/2}G[G,G]_c^{-1}[P,u]_w+\sqrt{[u,u]_w}\,h_c^t,\\
\beta&=[G,G]_c^{-1}[G,g^t]_c,&v&=g^t-G\beta,\\
p^t&=P\beta+\sqrt\delta\,\Omega_+[\Omega_+,\Omega_+]_w^{-1}[Q_+,v]_c
+\sqrt{[v,v]_c}\,k_c^t .
\end{aligned}
$$
The coefficients in the cross terms change by $d/n$ and $n/d$, respectively, when the raw products are replaced by the normalized brackets. The reference uses all rows and the original denominators. Empty histories contribute zero. The field histories and their bracket recursions specify all joint times. For example, conditional on the feature past, the new weight noise has covariance $\eta^2\delta^{-1}\sum_c[v,v]_c\Sigma_c$, with $v$ evaluated in each class. The forward Grams track $(w^s)^\top\Sigma_c w^t/d$ in expectation, whereas the two cross-history terms additionally require $[P,u]_w$ and $[Q_+,v]_c$. [Reference equations and coefficient bounds](candidate_extension.tex#L164)

## First update

At time zero the class scores are independent rowwise, with Gaussian fluctuations $q_i^0$ of variance $v_c^0=\|\omega_c^0\|^2/d$. Given these fluctuations, rowwise Gaussian projection gives
$$
p_c^0=\omega_c^0\frac{(q_c^0)^\top g_c^0}{\sqrt\delta\,\|\omega_c^0\|^2}
+\frac{\|g_c^0\|}{\sqrt n}(I-\Pi_{\omega_c^0})k_c^0
\quad\text{in conditional law}.
$$
Set $L_c=\mathbb E[(q_c^0)^\top g_c^0]/n$ and $K_c=\mathbb E\|g_c^0\|^2/n$. These are Gaussian integrals for the empirical type fractions using the hard residual itself. By row independence and bounded fourth moments, the sample values converge in probability to within $o(1)$ of these expectations. Inserting the formula into the shared update gives drift $-\eta\sum_c(L_c/v_c^0)\Sigma_c w^0$ from the parallel components, in addition to the penalty and mean-signal terms. The two fresh noise components can be replaced by $-\eta\sum_c\sqrt{K_c/\delta}\,\Sigma_c^{1/2}k_c^0$ with $o_{\mathbb P}(\sqrt d)$ error, since the removed projectors have rank one. This already makes the direction of the initial weight relative to each covariance observable. [First-step calculation](candidate_extension.tex#L533)

## Worked error propagation through the terminal score at horizon two

Use the original learner and the reference on the shared innovations, with $v_c^0=\|\omega_c^0\|^2/d$. For a class with $v_c^0,K_c>0$, compare the preceding first-step formula with its reference. The forward $q_c^0$, both initial scores and the residual $g_c^0$ are identical. On the confidence event with raw product tolerance $a_0$ and normalized Gaussian norm and projection bounds $Z,p_*$, one obtains
$$
\frac{\|p_c^0-p_{\mathrm{ref},c}^0\|}{\sqrt d}
\ \le\ \frac{\sqrt\delta\,a_0}{\sqrt{v_c^0}}
 + Z\min\{\sqrt{a_0},a_0/\sqrt{K_c}\}
 +\sqrt{K_c+a_0}\,p_* .
$$
Indeed the parallel coefficient contains $(q_c^0)^\top g_c^0/n$ and the perpendicular amplitude contains $\sqrt{\|g_c^0\|^2/n}$. The respective expected moments are $L_c,K_c$. The normalized parallel term uses the deterministic vector $\omega_c^0$ and gives the displayed $1/\sqrt{v_c^0}$. At this first step the exact normalized query Gram is known, so this bound can be appreciably smaller than a worst-gap estimate. For $K_c=0$, the reference residual is zero almost surely at initialization and the initial backward query vanishes on this coupling. When $v_c^0=0$ the parallel term drops out altogether. Later inversions still require their own justification.

With bounded uniform gaps and positive innovation scales, write $u=d^{-1/2}$ at fixed confidence. The following rows give bounds in normalized norm. Denote $W_2$ on the two marked path spaces by its weight and score arguments as in (A).

| Reveal | Regressions and update | Error through the reveal |
| --- | --- | --- |
| Forward $0$ | Empty $\Omega,G$, deterministic $\omega_c^0$. The same Gaussian gives the same initial row scores. | Zero for the score discrepancy. |
| Backward $0$ | Empty $G$, one-column $\Omega_+$. The preceding display and the two scalar feedback deviations control the shared update. | $O_{\mathbb P}(u)$ for $b^1$ and $w^1$ versus reference. |
| Forward $1$ | Both histories of an active class have one column. Their raw moment error is $O_{\mathbb P}(u)$, and the bounded-gap kernel is Lipschitz at the positive innovation scale. | $O_{\mathbb P}(u)$ for $r^1$. A band of width proportional to $u^{2/3}$ has expected mass $O(u^{2/3})$ and scores crossing from outside it contribute at most $O_{\mathbb P}(u^{2/3})$ to the crossing fraction. |
| Backward $1$ | One-column $G$, two-column $\Omega_+$. The residual normalized norm costs the square root of the crossing fraction. | $O_{\mathbb P}(u^{1/3})$ for $p^{1}$, the updated $w^2$ and $b^2$ versus their references. |
| Forward $2$ | Each history has two columns. Repeat the forward perturbation estimate, then add error from the intercept and signal overlap. | $O_{\mathbb P}(u^{1/3})$ for the terminal training score $r^2$. There is no need to form $g^2$. |

For either path ending at $T=2$, index matching now gives a squared cost of order $O_{\mathbb P}(0+u^2+u^{2/3})$. At $T=1$ the last summand is absent. These calculations apply conditionally on the environment. For an explicit failure probability and unequal or deteriorating gaps, substitute the actual per-class bounds in the same five rows. [Finite-confidence recursion](QUANTITATIVE_THEOREM.md) · [Normalization and perturbations](RATE_PROOF.md)

## Fixed-horizon theorem and limiting geometry

1. Positive initial class query energies supply the first score variances. At each class's backward step, the supervised type sees a Gaussian innovation of variance bounded below. On a compact interval of conditional means, the conditional residual variance has positive infimum. This forces a positive residual regression error on a positive mass of rows. The next query regression error dominates the normalized trace of the transformed fresh feature noise. The sum of covariance trace products makes this lower bound positive in each class. Fixed-horizon energy upper bounds and these successive lower bounds give stability of the finite Gram inversions. [Reference rank proof](../../manuscripts/class_covariance/conditional-appendix.tex)
2. Couple the original learner and reference with identical innovations. Past products track by normalized Cauchy–Schwarz and concentration of the reference brackets. Inverting the bounded-size history Grams then transfers the projection coefficients. A projection of a fresh normal onto a past history of rank at most $T+1$ has expected squared norm at most $T+1$, so removing that projection has vanishing normalized cost. At the hard gate, a score discrepancy can change configuration only near a threshold or on rows with large discrepancy. The reference's finite-time Gaussian innovation bounds its threshold-band mass by a constant times the bandwidth. This transfers residuals in normalized mean square without taking a derivative at the jumps. [Gate estimate](candidate_extension.tex#L307) · [Comparison theorem and proof](candidate_extension.tex#L351)
3. The comparison gives a moving deterministic mixture of scalar training-score path laws and a moving deterministic mean coordinate-path law for the weights, and deterministic equivalents of the unweighted and class-weighted feature Grams. The weight-law proof controls large deterministic coordinate means by coupling their centered fluctuations at the same coordinate. For full-sequence limits, the primitive Gaussian vector tests in [ASSUMPTIONS.md](ASSUMPTIONS.md) imply convergence of the needed feature brackets by induction. On the row side, the same scalar normals give convergence through every cutoff because the limiting conditional score laws are atomless there. Ridge reduces the feature calculations to ordered traces and signal/initialization bilinear forms. For fixed-size joint coordinate blocks, the block input law gives both the feature brackets and empirical weight-coordinate $W_2$ convergence. The diagonal and unequal-sphere cases are its size-one specializations. A dense covariance counterexample shows why the coordinate conclusion needs a separate hypothesis. [Closure, coordinate laws and examples](candidate_extension.tex#L568)
4. The reused training score $r_i^t$ includes the displayed history terms. A fresh independent test score given class $c$ and the fit instead has mean $b^t+c m^t$ and variance $(w^t)^\top\Sigma_cw^t/d$. Finite-sample convergence uses the existing deterministic branch argument. For long-time convergence, pass the uniform descent, jump-alphabet and two-time estimates at fixed indices before sending time to infinity. These conclusions use the extra hypotheses listed in [ASSUMPTIONS.md](ASSUMPTIONS.md). [Statistical consequences](candidate_extension.tex#L670) · [Long-time passage](candidate_extension.tex#L838)

Section 7 proves a second comparison for bounded semidefinite matrices under uniform threshold-band control of the original scores. A small covariance ridge regularizes the histories at fixed ridge strength and is removed after the dimension limit.

The TeX draft supplies proofs for independent review. The [validation program](validate_extension.py) separately checks the finite identities against the existing learner in the isotropic, unequal-sphere, diagonal, noncommuting and inactive-block cases. The general full-sequence theorem retains the explicit geometry assumptions, and the terminal threshold identity retains its additional no-boundary-atom hypothesis.
