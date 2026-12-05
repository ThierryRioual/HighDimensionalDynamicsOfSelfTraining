# Quantitative proof of the coupled half-step estimates

This is the proof specification for adding finite-dimensional error bounds to Theorem 3.3. The equations below operate on the coupling of the original learner and the reference. Everything is conditional on the quenched environment. Fix the horizon $T$, use the current $\delta=n/d$, and normalize a vector by $\sqrt d$ on the feature side and by $\sqrt n$ on the row side, including a class-restricted vector. The final matching cost uses these same two norms. [Exact kernels](candidate_extension.tex#L120) · [Reference](candidate_extension.tex#L163) · [Qualitative tracking proof](candidate_extension.tex#L351)

## One formula for the two half-steps

For this proof only, the following five rectangular arrays allow the same estimate to be used twice. A tuple $(H,x,L;J,F)$ consists of input-side histories $H,L$, current input $x$, and output-side histories $J,F$. The subscripts $+$ on $\Omega_+,Q_+$ append the current query. The class index is suppressed in this table.

| Half-step in class $c$ | $H,x,L$ | $J,F$ | multiplier $k$ | standard normal $z$ |
| --- | --- | --- | --- | --- |
| Forward | $\Omega,\omega^t,P$ | $G,Q$ | $\delta^{-1/2}$ | $h_c^t$ |
| Backward (active class) | $G,g^t,Q_+$ | $\Omega_+,P$ | $\sqrt\delta$ | $k_c^t$ |

Write $[\,\cdot,\cdot\,]$ for the appropriate reference expected normalized inner product within each column space. The coefficient arrays for the estimate are
$$
 K=[H,H],\quad h=[H,x],\quad S=[J,J],\quad
 \alpha=K^{-1}h,\quad
 \chi=[L,x]-[L,H]\alpha,\quad \zeta=S^{-1}\chi,\quad
 s^2=[x,x]-h^\top\alpha .
$$
Both $K,S$ have size at most $T+1$, and they act on different regressions. The reference output is $F\alpha+kJ\zeta+sz$. A hat denotes the coupled original learner's normalized empirical products and histories. Its output has the exact conditional law
$$
 \widehat F\widehat\alpha
 + k\widehat J\widehat\zeta
 +\widehat s(I-\Pi_{\widehat J})z .
$$
The two outputs use the very same $z$. In a class whose backward query is identically zero, the entire $J,L,\zeta$ term is absent from the forward kernel and the backward output is identically zero. Skip every inversion of an empty matrix. The exact formula with Moore–Penrose inverses holds at every empirical rank. The inverse perturbation estimate below has an explicit domain of validity.

## Deterministic perturbation calculation

Use operator norm for the small matrices and Euclidean norm for their coefficient vectors. For a rectangular history, its normalized operator norm is its usual operator norm divided by the square root of the corresponding ambient normalization $n$ or $d$. Suppose the auxiliary histories $F,J$ differ from their *drawn* reference counterparts in normalized operator norm by at most $e$. Suppose each raw moment used above differs from its *expected* reference counterpart by at most $a$ in its indicated norm. This includes the scalar $[x,x]$, the feature or sample cross-products $[L,H]$, $[L,x]$, and both Gram matrices. Take $B\ge1$ large enough that $[x,x]\le B^2,\ \|[L,L]\|,\|[H,H]\|,\|[J,J]\|,\|[F,F]\|\le B^2$. This gives $\|[L,H]\|\le B^2$ by Cauchy–Schwarz. In the norm of the output let $\|\widehat F\|,\|\widehat J\|\le B_{\rm out}$, $\|z\|\le Z$, and $\|\Pi_{\widehat J}z\|\le p$, all normalized. The simultaneous event below supplies these high-probability inputs.

Let $l_H,l_J$ be the two reference Gram minimum eigenvalues, capped at one. Assign one to an empty Gram. For nonempty matrices require $a\le\min(l_H,l_J)/2$. The following computable scalar bounds give the one-step error.

1. Reference least squares gives $\|\alpha\|\le B/\sqrt{l_H}$, since $\alpha^\top K\alpha=h^\top K^{-1}h\le[x,x]$. The same argument on the empirical data gives $\|\widehat\alpha\|\le\sqrt{2(B^2+a)/l_H}$. The difference of the normal equations gives
   $$
      \|\widehat\alpha-\alpha\|
      \le A_\alpha:=2a(1+B/\sqrt{l_H})/l_H .
   $$
   The bound uses a single factor $1/l_H$ to solve the difference equation and an additional $1/\sqrt{l_H}$ for the norm of the fitted coefficients.
2. Cauchy–Schwarz applied to $L$ and $x-H\alpha$ gives $\|\chi\|\le Bs\le B^2$. Expanding the three terms in the perturbed cross-product gives
   $$
   \begin{split}
      \|\widehat\chi-\chi\|
       &\le A_\chi:=a(1+B/\sqrt{l_H})+(B^2+a)A_\alpha ,\\
      \|\zeta\|&\le B^2/l_J,\qquad
      \|\widehat\zeta-\zeta\|
       \le A_\zeta:=2(A_\chi+aB^2/l_J)/l_J.
   \end{split}
   $$
   Explicitly expand $\widehat{[L,x]}-[L,x]-(\widehat{[L,H]}-[L,H])\alpha-\widehat{[L,H]}(\widehat\alpha-\alpha)$, then subtract the two equations for $\zeta$.
3. The innovation variance is the minimum of $[x,x]-2h^\top v+v^\top Kv$ over $v$. The empirical quadratic at either minimizer differs from the population quadratic there by at most $a(1+\|v\|)^2$. Evaluate at both minimizers to obtain
   $$
   |\widehat s^2-s^2|\le V:=a(1+\sqrt{2(B^2+a)/l_H})^2,\qquad
   |\widehat s-s|\le \min(\sqrt V,V/s).
   $$
   For $s=0$ use $\sqrt V$. For an empty $H$, use $V=a$.
4. Subtract the output vectors and take their normalized norms. The resulting error is bounded by
   $$
   e\big(B/\sqrt{l_H}+|k|B^2/l_J\big)
     +B_{\rm out}(A_\alpha+|k|A_\zeta)
     +Z\min(\sqrt V,V/s)+\sqrt{B^2+a}\,p .                     \tag{1}
   $$
   The last term uses $\widehat s^2\le\widehat{[x,x]}$. Set all coefficient terms belonging to empty regressions to zero. In particular at the very first forward half-step with a deterministic input, the two amplitudes coincide exactly, and the projection has rank zero. Thus the initial score discrepancy is zero.

To use the coarser bound in a headline theorem, put $l=\min(l_H,l_J)$, take $e\le a\le l/2$, and bound $B,B_{\rm out},Z,|k|$ above. Formula (1) then gives
$$
 C\left[
 \frac a{l^{5/2}}+
 \min\left\{\sqrt{\frac a l},\frac a{ls}\right\}+p\right].      \tag{2}
$$
The exponent $5/2$ is conservative. Formula (1) distinguishes an ill-conditioned current-input regression from an ill-conditioned cross-history regression. Tracking $B,B_{\rm out},Z$ through (1) is necessary when they grow with dimension. In particular, bounded feature normalized energy alone does not bound the Gaussian Lipschitz constants used for concentration.

## Building the event and the input error

Choose an error probability $\beta\in(0,1)$, split it among the finitely many events by a union bound, and use deterministic reference quantities throughout. The concentration of *drawn reference* raw moments, followed by the Cauchy–Schwarz comparison with the actual histories, is what supplies $a$. Proxy/learner independence is unnecessary.

- For a feature reference column $F$ of Euclidean Gaussian Lipschitz constant $L_F$ and normalized mean-square size $M_F=(\mathbb E\|F\|^2/d)^{1/2}$, Gaussian Poincaré gives $\operatorname{Var}(F^\top H/d)\le 2(L_F^2 M_H^2+L_H^2 M_F^2)/d$. This follows from the gradient of the dot product, the a.e. derivative norm bound, and truncation if necessary. A deterministic column has Lipschitz constant zero. The Gaussian norm concentration argument in the reference lemma gives the same $d^{-1/2}$ fluctuation order.
- On the sample side, independent reference rows give variance at most $n^{-1}\sup_i(\mathbb E F_i^4\,\mathbb E H_i^4)^{1/2}$ for $F^\top H/n$. The bound applies to averages with deterministic $1$ or $Y_i$ columns. At a deterministic bandwidth the independent Bernoulli counts also give a multiplicative exponential bound, as in (3). Threshold-band estimates are only needed through $T-1$.
- For $\|\Pi_{\widehat J} z\|$, condition on the transcript immediately before the new Gaussian is revealed. The squared *unnormalized* norm has conditional expectation equal to the realized rank, at most $T+1$. Markov's inequality then bounds the normalized norm by $\sqrt{(T+1)/(\beta' m)}$ with failure probability $\beta'$, where $m$ is $d$ or $n$ from the table. The full innovation has at most $m$ entries and satisfies $\|z\|/\sqrt m\le1+\sqrt{2\log(1/\beta')/m}$ except with probability $\beta'$. The projected and unprojected norms in (1) use precisely these normalizations.
- Fix $\beta'=\beta/N_T$, where $N_T$ counts each scalar moment, band, projected norm, innovation norm, and terminal residual-norm event used. Each $T$ requires finitely many, with no dependence on $d,n$. Allow one deterministic bandwidth per time/cutoff (or count the actual finite number used). Chebyshev bounds each raw entry error by its standard deviation divided by $\sqrt{\beta'}$. Multiply the maximum entrywise tolerance by $T+1$ for an operator bound on a single history block. Include the diagonal moments to bound the drawn normalized history norms by their reference sizes plus a tolerance. Choose $B_{\rm out}$ accordingly. Normalize row histories by $n$ even for a rare class.
- If normalized operator errors of the two coupled arrays are $e$ and their drawn normalized operator norms are at most $M_0$, the additional raw product discrepancy is at most $2M_0 e+e^2$. Thus an admissible $a$ is the reference raw-moment tolerance plus $2M_0 e+e^2$. For a history matrix with column errors at most $D$, use $e\le\sqrt{T+1}D$. The current input $\omega_c$ has additional factor $\sqrt{\|\Sigma_c\|_{\rm op}}$ in propagating a weight discrepancy.
- Regularity supplies deterministic scalar bounds from the current reference. Compute the feature mean-square sizes and Gaussian Lipschitz constants on the feature side, row fourth moments type by type, and each regression Gram, variance, and coefficient in half-step order. All quantities in (1) can consequently be bounded before observing the training design. A dimension-uniform envelope for them follows from the trace/initial-energy conditions for a fixed $T$. For vanishing innovation scales keep the actual envelopes, and check the gap inequalities at each call. Failing an inequality makes this inverse-based certificate inconclusive.

For the exponential confidence estimates, use the concentrated reference moment and projection tolerances in [the LaTeX proof](../../manuscripts/class_covariance/proof-quantitative.tex). The Chebyshev and Markov estimates above also suffice for a fixed confidence.

## Transfer through the hard gate

Let $R$ be a deterministic bound for the finite-to-reference score error in norm divided by $\sqrt n$. Add the intercept and signal-overlap errors to the forward kernel's output bounds.

For each cutoff use the empirical band count of the *reference* at a deterministic bandwidth $\gamma>0$. Write $B_t(\gamma)$ for the deterministic expected fraction of unlabeled reference rows in the union of the two bands, normalized by $n$. Independence of the reference rows gives $\mathbb E\exp(N)\le\exp((\exp(1)-1)nB_t(\gamma))$ for the count $N$. Exponential Markov therefore bounds $N/n$ by $(\exp(1)-1)B_t(\gamma)+u_{\rm band}$ with failure probability $\beta'$, where $u_{\rm band}=\log(1/\beta')/n$. The residual difference at the two scores has normalized norm at most
$$
 L R+J\sqrt{(\exp(1)-1)B_t(\gamma)+u_{\rm band}+R^2/\gamma^2}.            \tag{3}
$$
Here $L$ is the maximum within-interval Lipschitz bound across types, and $J$ is the sum of absolute jumps at both cutoffs maximized over the types. To verify (3), use the scalar bound $L|x-y|+J\mathbf1_{\{\text{boundary touched or crossed}\}}$, the triangle inequality, and the fact that a crossing outside a reference band requires $|x-y|\ge\gamma$. One applies this with $y=r_{\rm ref}$ to the finite score vector. This proof includes the endpoint selected by the hard rule and uses no derivative there. If all relevant unlabeled reference forward standard deviations exceed $s_{\rm f}>0$, then $B_t(\gamma)\le 4\gamma/(\sqrt{2\pi}s_{\rm f})$. At $\gamma=(s_{\rm f} R^2)^{1/3}$ equation (3) is bounded by $C(R+(R/s_{\rm f})^{1/3}+\sqrt{u_{\rm band}})$. At $R=0$ the gate errors are zero exactly. Where the density upper bound is poor, directly minimize (3) with the reference band probabilities at deterministic bandwidths. Positive mass at a threshold can prevent closure.

## Wasserstein error budget and stopping indices

At time $t$, apply the forward row of the table separately in each class. Combining the two row errors uses at most their Euclidean sum, since the classes partition the rows. Add the intercept and signal-overlap errors. For the latter,
$$
 |m-m_{\rm ref}|\le (\|\mu\|/\sqrt d)\|w-w_{\rm ref}\|/\sqrt d+
 |d^{-1}\mu^\top w_{\rm ref}-\mathbb E[d^{-1}\mu^\top w_{\rm ref}]|.
$$
Use (3) through $t=T-1$, then apply the backward row of the table to each class. In the weight update the multipliers for the two $p_c$ errors are $\eta\delta^{-1/2}\|\Sigma_c^{1/2}\|_{\rm op}$. The feedback error multiplies $\eta\|\mu\|/\sqrt d$, and the preceding weight error multiplies $1+\eta\lambda L_j$. Include the scalar empirical reference feedback tolerance. There are $T$ backward steps and $T+1$ forward steps for a path ending at $T$. If $T=0$, both empirical comparisons are exact under the common first forward draw.

If $D_t,R_t$ bound the full weight and score normalized errors on the simultaneous event, index matching gives the joint probability statement
$$
 \mathbb P\left\{
 W_2(\widehat\nu_w,\widehat\nu_{w,\rm ref})\le
       \Big(\sum_{t=0}^T D_t^2\Big)^{1/2},\
 W_2(\widehat\nu_r,\widehat\nu_{r,\rm ref})\le
       \Big(\sum_{t=0}^T R_t^2\Big)^{1/2}
 \right\}\ge 1-\beta .
$$
The marks $\mu_k$ and $(Y_i,\Delta_i)$ coincide under the index pairing. All these bounds concern the empirical reference on the coupling. To obtain a bound for deterministic moving targets, use a separate estimate for reference empirical sampling and reserve its failure probability in the union bound. For fixed-law targets also add the deterministic bias between the moving mean law and its proposed limit.

**Consequences for the rate.** Under uniform gaps and innovation lower bounds at this horizon, (1) is linear in $a,e,p$. For $T\ge1$ and sufficiently small $u$, the exact first score and its gate give an order-$u$ first update. Only the $T-1$ later gates require a cube root. Both empirical distances are bounded by $C_{T,B}u^{3^{-(T-1)}}$ on the common event, including $T=1$. This also implies the coarser earlier rate with exponent $3^{-T}$. The explicit gap-dependent powers for each path are in [the terminal bounds](QUANTITATIVE_THEOREM.md#closed-form-for-the-two-empirical-wasserstein-radii), and the event allocation is in [the probability proof](COUPLING_EVENTS.md). For vanishing gaps use (1) or (2) at the actual step. A failed gap test gives an inconclusive bound. As an example, at a step with input and moment errors $O(d^{-x})$, finite $B,B_{\rm out},Z,|k|$, $l\gtrsim d^{-y}$, $s\gtrsim d^{-z}$, and fixed failure probability, the error from (2) is of order at most
$$
 d^{-x+5y/2}
 +\min\{d^{-(x-y)/2},d^{-x+y+z}\}
 +d^{-1/2}.
$$
For $x>5y/2$ the inverse part decays. If $r$ has scale $d^{-x_r}$ and its forward innovation $d^{-z}$, the gate term scales as $d^{-(x_r-z)/3}$ when $x_r>z$, plus the band-count and within-interval terms. These formulas apply in sequence, with the class-specific bounds (1) giving a sharper certificate. They give sufficient rates for a moving covariance sequence. In the perturbation theorem, an explicit rate further needs the original-trajectory band modulus, the ridge approximation error and control of the ridge-dependent constants in (1). [Perturbation theorem](candidate_extension.tex#L1054)
