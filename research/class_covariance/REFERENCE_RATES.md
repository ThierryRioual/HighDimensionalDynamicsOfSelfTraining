# Rates to the deterministic moving reference measures

For fixed $T$, the trajectory coupling controls transport to the *empirical* Gaussian-driven reference. The deterministic target is the expectation of that random measure. The following two finite-dimensional estimates bound this additional transport. All laws, moments and Lipschitz constants are conditional on the original deterministic environment, including the current covariance pair. The estimates apply at the current dimension whenever the reference is defined and the displayed constants are finite. The proof below supplies conservative rates for inclusion in the candidate. [Reference construction and comparison](candidate_extension.tex#L164)

## Quantitative consequences

*Weight coordinates.* Set $p=T+2$ and $F_k=(\mu_k,w_{\mathrm{ref},k}^{0:T})\in\mathbb R^p$. Give the concatenated vector of all feature-side standard Gaussians its ordinary Euclidean norm, and give the concatenated $F=(F_1,\ldots,F_d)$ its ordinary Euclidean norm. Let $L$ bound the Lipschitz constant of this entire map. Define a deterministic scale
$$
B_w=\max\left\{1,L,\left(d^{-1}\sum_k\|\mathbb E F_k\|^2\right)^{1/2}\right\}.
$$
For $0<\beta<1$, with probability at least $1-\beta$,
$$
W_2\left(d^{-1}\sum_k\delta_{F_k},\,d^{-1}\sum_k\mathcal L(F_k)\right)
\le C_p B_w\,d^{-1/[2(p+5)]}+L\sqrt{2\log(1/\beta)/d},
\qquad C_p^2=160p^2+12p+50p^{3/2}18^{p/2}.
\tag{W}
$$
One may bound $L$ by the square root of the sum of the squared Euclidean Lipschitz constants of the individual *weight vectors* over times $0,\ldots,T$. The signal is deterministic. Ordinary finite normalized second moments bound the third entry in the maximum defining $B_w$ by Jensen's inequality. These conditions permit a few coordinate means of size $\sqrt d$. Under the positive innovation hypotheses, Lemma 3.1 bounds $L,B_w$ uniformly for fixed $T$. At varying geometry use their values from the reference recursion, including their dependence on its regression coefficients. [Reference bounds](candidate_extension.tex#L234)

*Score rows.* Set $q=T+1$, $x_i=r_{\mathrm{ref},i}^{0:T}\in\mathbb R^q$, and
$$
H=\max\left\{1,\left(n^{-1}\sum_i\mathbb E\|x_i\|^4\right)^{1/4}\right\}.
$$
Use the deterministic marks $(Y_i,\Delta_i)$ on both measures. With probability at least $1-\beta$,
$$
\begin{split}
&W_2\left(n^{-1}\sum_i\delta_{(Y_i,\Delta_i,x_i)},\,
                  n^{-1}\sum_i\mathcal L(Y_i,\Delta_i,x_i)\right)\\
&\hspace{20mm}\le C_q' H\,\beta^{-1/2}n^{-1/[2(q+4)]},
\qquad (C_q')^2=5(2+2q+4q3^{q/2}).
\end{split}
\tag{S}
$$
The rows have independent reference drives. Their laws may vary by type, including types of vanishing proportions. An optional exponential-moment refinement is given below. Both (W) and (S) compare measures on fixed Euclidean path spaces and place no limit hypothesis on the deterministic target.

*Composition.* Apply the trajectory theorem and (W), (S) with failure probabilities $\beta_0,\beta_w,\beta_r$ satisfying $\beta_0+\beta_w+\beta_r\le\beta$. All three events then hold with probability at least $1-\beta$, by the union bound. For each path law, add the corresponding right-hand side to the coupling bound in $W_2$ by the triangle inequality. With each deterministic target the resulting rate is the sum of the tracking and sampling bounds. No independence between these three events is required. These bounds need no assumed convergence rate for any covariance geometry or initial coordinate law.

## Weight-side proof

Scale all marked feature paths by $B_w^{-1}$ for the expectation calculation, and write $F_k$ for the scaled variables in this proof. The joint Gaussian map is now 1-Lipschitz and $d^{-1}\sum_k\|a_k\|^2\le1$, where $a_k=\mathbb E F_k$. Each centered scalar entry has variance at most one by Gaussian Poincaré. The ordinary two-sided Gaussian Lipschitz tail gives fourth moment at most $16$, by integration. In particular,
$$
\mathbb E\|F_k-a_k\|^2\le p,\qquad
\mathbb E\|F_k-a_k\|^4\le16p^2 .
$$
The Gaussian tail used here and for the last concentration step applies to real-valued Lipschitz functions of a vector of independent standard normals, with no input dimension factor. [Vershynin, Proposition 5.34](https://arxiv.org/pdf/1011.3027v7#page=21)

1. **Split off large means.** Write $R=d^{1/[2(p+5)]}$ and retain $I=\{k:\|a_k\|\le R\}$. The excluded fraction is at most $R^{-2}$. For each excluded $k$, match the observed $F_k$ to its marginal law at the same index, with mass $1/d$. The expectation of this plan's cost is $2d^{-1}\sum_{k\notin I}\mathbb E\|F_k-a_k\|^2\le 2p/R^2$. This prices centered fluctuations even when an excluded mean carries macroscopic energy. The two retained submeasures have the same mass $|I|/d$. In what follows each retained index also has mass $1/d$. The square root of optimal quadratic transport cost on equal-mass submeasures obeys the triangle inequality by scaling to a probability measure. A zero-mass part contributes zero.
2. **Clip and round retained paths.** Clip coordinatewise to $C=[-2R,2R]^p$. On $I$, clipping can only occur when $\|F_k-a_k\|>R$, and the displacement is at most $\|F_k-a_k\|$. Thus the expected total squared clipping cost on each side is at most $16p^2/R^2$. Divide each edge into $m=\lceil4R^2\rceil$ intervals of length $\ell=4R/m$, so $4/(5R)\le\ell\le1/R$. Send each clipped point to its cell vertices with tensor products of the one-dimensional linear interpolation weights. The weights sum to one and agree across adjoining faces. Transport to this randomized grid costs at most $p\ell^2$ on each side. Using the same rounding kernel for the target, its vertex masses equal the expectations of the empirical vertex masses.
3. **Concentrate the masses for dependent coordinates.** For a grid vertex $v$, write $S_v=d^{-1}\sum_{k\in I}b_v(\operatorname{clip}(F_k))$ for its mass. Each interpolation weight $b_v$ is Lipschitz with constant $\sqrt p/\ell$ and support in $\{x:\|x-v\|_\infty\le\ell\}$. At every point of differentiability in the Gaussian inputs,
$$
\|\nabla S_v\|^2\le \frac{p}{d^2\ell^2}
\#\{k\in I:\|\operatorname{clip}(F_k)-v\|_\infty\le\ell\}.
$$
Indeed, for sufficiently small displacements all indices outside the closed support stay outside. Apply the scalar Lipschitz bound inside that support, then Cauchy–Schwarz on those indices and the 1-Lipschitz property of the whole path map. This also bounds the local slope where clipping or interpolation has a corner. At most $3^p$ closed supports contain any given clipped point. Gaussian Poincaré therefore gives $\sum_v\operatorname{Var}(S_v)\le p3^p/(d\ell^2)$. A short proof of the inequality used here takes $Z,Z'$ independent standard normal vectors, differentiates $\mathbb E f(Z)f(tZ+\sqrt{1-t^2}Z')$ on $0<t<1$, and uses Gaussian integration by parts. The derivative is $\mathbb E\langle\nabla f(Z),\nabla f(tZ+\sqrt{1-t^2}Z')\rangle$. Integration from zero to one and Cauchy–Schwarz give $\operatorname{Var} f\le\mathbb E\|\nabla f\|^2$, initially for smooth functions and then for Lipschitz functions by mollification and dominated convergence.
4. **Transport on the grid.** Couple common mass at each vertex and move the excess at a squared cost bounded by the squared diameter $16pR^2$ times $\tfrac12\sum_v|S_v-\mathbb ES_v|$. There are at most $(6R^2)^p$ vertices. Cauchy–Schwarz and step 3 give the expected grid cost bound
$$
8pR^2(6R^2)^{p/2}\frac{\sqrt{p3^p}}{\sqrt d\,\ell}
\le 10p^{3/2}18^{p/2}\frac{R^{p+3}}{\sqrt d}
=10p^{3/2}18^{p/2}R^{-2}.
$$
The retained transport has five legs (clipping, rounding, grid transport, inverse rounding, inverse clipping). Its squared cost is at most five times the sum of the five squared costs. Adding the excluded-coordinate plan proves $\mathbb EW_2^2\le C_p^2 R^{-2}$ for the scaled paths.
5. **Pass from mean to probability.** In the original units the expectation of the distance is at most $C_p B_w/R$. As a function of the feature Gaussian vector the distance to the deterministic target is $L/\sqrt d$-Lipschitz, by the triangle inequality and equal-index matching of two sets of feature outputs. The one-sided Gaussian tail about the mean proves (W). For $L=0$, all paths are deterministic and the true distance is zero.

## Score-side proof

Divide score vectors by $H$. Keep the discrete marks fixed throughout, and transport within each type. The path fourth moment averaged over rows is now at most one. Put $R=n^{1/[2(q+4)]}$ and clip to $[-R,R]^q$. The expected squared clipping cost for each measure is at most $1/R^2$ by the fourth moment bound, since $\|x-\operatorname{clip}(x)\|^2\le \|x\|^4/R^2$. Round coordinates to the centers of $m=\lceil 2n^{1/(q+4)}\rceil$ bins per edge, using a deterministic tie convention. Each rounding cost is bounded by $q/R^2$.

Let $S_v$ denote the empirical mass of a marked cell including both marks. The number of cells across the four strata is at most $4m^q$. The independent summands give $\sum_v\operatorname{Var}(S_v)\le1/n$ because the cell indicators for a given row sum to one. The empirical and expected masses within each stratum are identical in aggregate, so unmatched cell masses can be coupled within stratum at squared movement cost at most $4qR^2$ per unit mass. Their expected total unmatched mass is at most $(4m^q/n)^{1/2}/2$. The expected grid cost is therefore at most $4q3^{q/2}/R^2$. The same five-leg inequality as above gives $\mathbb EW_2^2\le(C_q')^2H^2/R^2$ after restoring units. This upper bound uses a plan with exactly matched marks, so rescaling scores restores its cost by the factor $H^2$ for any choice of fixed Euclidean scaling of the marks. Markov's inequality proves (S).

**Optional score bound using the Gaussian tail of the reference.** If $n^{-1}\sum_i\mathbb E\exp(\|x_i\|^2/J^2)\le2$, one may use the score scale $J$, $R=2\sqrt{\log(en)}$, and the same number $m$ of bins per edge. The two expected clipping costs in scaled units are each bounded by $4e^{-R^2/2}$, using $u\,\mathbf1_{\{u>R^2\}}\le2e^{u-R^2/2}$ for $u=\|x_i/J\|^2$. The rounding and grid estimates are at most $qR^2 n^{-2/(q+4)}$ per rounding and $4q3^{q/2}R^2 n^{-2/(q+4)}$ for the grid. The resulting bound is at most
$$
\sqrt{5(8+8q+16q3^{q/2})}\ J\,\sqrt{\log(en)/\beta}\ n^{-1/(q+4)} .
\tag{S'}
$$
At fixed $T$ and fixed finite reference coefficients every row path obeys $\|x_i\|\le D(1+\sum_{t=0}^T|Z_i^t|)$ for a deterministic $D$ uniform over the four types. This follows directly from the reference's scalar linear recurrence and uniform linear growth of the residual even at its jumps. A sufficiently large $J$ depending only on $D,T$ exists by the Gaussian square moment generating function. For deteriorating geometry the bound uses the actual $D$ or $J$. To compute one admissible $J$, Cauchy–Schwarz gives $(1+\sum_t|Z_i^t|)^2\le(q+1)(1+\sum_t|Z_i^t|^2)$; choose $J$ so $a=D^2(q+1)/J^2<1/2$ and $e^a(1-2a)^{-q/2}\le2$.

## Scope for the quantitative theorem

The exponents arise from a single grid and explicit truncation of tails. They establish a finite-dimensional probability bound and make no optimality claim. On the weight side the common Gaussian Lipschitz constant and moving mean-energy bound encode the reference geometry. On the row side the fourth moment or exponential moment scale encodes it. None of these proofs transfer the nonlinear hard gate from actual to reference, control a history inverse, or supply a uniform estimate for an unregularized trajectory at an atom. Those are separate steps in the trajectory comparison. For the vanishing-ridge alternative the same inequalities apply to each fixed ridge reference with its own $L,B_w,H,J$; a rate for the original learner also needs quantitative perturbation-removal estimates. In all cases a fixed-law rate would additionally require bounds on convergence of the deterministic target.
