# Singular history Grams and degenerate Gaussian references

A Gaussian innovation can be supported on a proper subspace. This note gives a finite-horizon comparison under exact rank matching, and identifies what remains for histories with different ranks. The construction uses the two class blocks, the original gradient update and the actual penalty coordinates. [Exact kernels](../../manuscripts/class_covariance/conditional-appendix.tex) · [Quantitative comparison](../../manuscripts/class_covariance/quantitative-comparison.tex)

## Gaussian approximation on a proper subspace

For two Gaussian laws in the same Euclidean space, with possibly singular covariance matrices $C$ and $D$, a common standard Gaussian $Z$ gives
$$
 W_2^2\bigl(\mathcal N(a,C),\mathcal N(b,D)\bigr)
 \le \|a-b\|^2+\|C^{1/2}-D^{1/2}\|_{\rm F}^2 .
$$
Thus convergence of the means and covariance matrices in a fixed path dimension gives $W_2$ convergence even at a singular limit. A zero innovation variance gives a deterministic innovation. In self-training the reference is Gaussian-driven, and the nonlinear loss or penalty can produce non-Gaussian path laws. The coupling of the innovations remains meaningful.

## Comparison with matching ranks on the histories that are used

Fix the horizon $T\ge1$. Use all observations. Use the assumptions on the finite-dimensional model, loss and penalty of Theorem 2.1. Construct a reference with the same formulas as in that theorem, taking Moore–Penrose inverses of the expected history Grams. Allow rank zero. These equations determine the reference in half-step order, using deterministic brackets and independent Gaussian innovations. Its feature maps have finite Gaussian Lipschitz constants and its rows have scalar growth bounds at each fixed dimension. Assume these bounds and the normalized design and update envelopes are bounded along the dimensions of interest.

1. **Gap on the used directions.** The smallest *positive* eigenvalue of each nonempty expected feature Gram and active residual Gram used through the terminal forward query is at least $\ell_+>0$. A zero Gram has no positive eigenvalues to check. For a uniform bound, take $\ell_+$ independent of the dimension.
2. **Rank matching.** With probability at least $1-\delta_{\rm rank}$, the corresponding empirical and reference Grams have the same rank at all of these calls. This is a condition on the exact transcript. A structural way to verify it is to show that the same deterministic column relations hold in the two histories. Given that rank upper bound, concentration and the reference positive gap enforce the matching lower rank on the comparison event. A rank-zero block can also sometimes be omitted by an exact identity in the update.
3. **Cutoff bands.** At each gate $1\le t<T$, the expected reference fraction of unlabeled rows in the closed $\gamma$-neighborhoods of the two cutoffs is at most $D\gamma^\alpha$ for $0<\gamma\le\gamma_0$, for some $D,\gamma_0,\alpha>0$. The denominator is $n$. The initialization is coupled exactly and the terminal score feeds no subsequent gate. This condition permits point masses away from the cutoffs. A Gaussian forward innovation bounded below gives $\alpha=1$ on that type. A deterministic score with a fixed margin from the cutoffs has zero band mass below that margin.

Under these hypotheses, fix $0<\beta<1$ and put
$$
 u=\sqrt{\frac{\log(C_T/\beta)}{\min(n,d)}},\qquad
 a_T=\left(\frac{\alpha}{\alpha+2}\right)^{T-1}.
$$
For $u$ sufficiently small in terms of the specified envelopes, $\ell_+$, the cutoff-band constants and $T$, the shared-innovation coupling satisfies
$$
 \max\{W_2(\widehat\nu_w,\widehat\nu_{w,\rm ref}),
       W_2(\widehat\nu_r,\widehat\nu_{r,\rm ref})\}
 \ \le C u^{a_T}
$$
with probability at least $1-\beta-\delta_{\rm rank}$. The constant depends on those same inputs. The actual reference is unregularized. This statement is conditional on the rank-matching input, which must be proved from the particular model or supplied as a hypothesis. If rank matching is exact on the comparison event, the $\delta_{\rm rank}$ term is unnecessary. Both empirical comparisons consequently converge in probability if the inputs are uniform and $\delta_{\rm rank}\to0$. For $\alpha=1$ the exponent is $3^{-(T-1)}$ as in the full-rank result.

### Proof of the history perturbation bound

Let $K,\widehat K$ be positive semidefinite Grams of the same rank, and let $\Pi,\widehat\Pi$ project onto their ranges. Suppose $\|K-\widehat K\|_{\rm op}\le a\le\ell_+/2$ and that the positive eigenvalues of $K$ are at least $\ell_+$. Weyl's inequality bounds the positive eigenvalues of $\widehat K$ below by $\ell_+/2$. Write $\Delta=\widehat K-K$. Direct multiplication gives
$$
 \widehat K^\dagger-K^\dagger
 =-\widehat K^\dagger\Delta K^\dagger
 +(\widehat K^\dagger)^2\Delta(I-\Pi)
 +(I-\widehat\Pi)\Delta(K^\dagger)^2.
$$
It follows that $\|\widehat K^\dagger-K^\dagger\|_{\rm op}\le7a/\ell_+^2$. At common rank zero both pseudoinverses vanish. The formula allows the two null spaces to differ.

Apply this bound to both regressions in each conditional half-step. Every reference Gram null vector represents a linear combination of its history columns that vanishes in expected normalized squared norm, hence almost surely. Therefore the cross brackets for each regression belong to the relevant Gram range, and the Moore–Penrose coefficients are legitimate least-squares coefficients. Under the existing normalized column and raw inner-product bounds, each coefficient discrepancy is $O(a)$ for a fixed positive gap $\ell_+$. For example, for the first regression,
$$
 \|\widehat K^\dagger\widehat h-K^\dagger h\|
 \le (2/\ell_+)\|\widehat h-h\|
       +(7a/\ell_+^2)\|h\|.
$$
Insert this in the cross-product defining the second regression and apply the same inequality there. Fixed history lengths bound the conversion from individual column errors to $a$.

For a nonterminal query, consider the preceding history Gram and its augmentation by the current query. Both occur among the subsequent regression inputs. If its augmentation has the same rank, the current column is redundant, in the reference and in the exact process on the rank-matching event. Both innovation scales are zero, and their conditional outputs lie in the already revealed span of the corresponding products. If the rank increases, the kernel of the augmented reference Gram is $\ker K\times\{0\}$. The vector $(-K^\dagger h,1)$ lies in its orthogonal complement. Evaluating its quadratic form shows that the reference innovation variance is at least $\ell_+$. The two residual variances, expressed as minima of quadratic functions of the regression coefficients, differ by $O(a)$. Evaluating both quadratics at each least-squares minimizer proves the bound because both minimum-norm coefficients are bounded. Taking square roots now preserves the order of error. This argument applies to the last backward query as well, since its augmented residual history enters the terminal forward reveal.

At the terminal forward query, the normalized norm of the reference residual $x-HK^\dagger h$ concentrates around its root mean square. Its Gaussian Lipschitz constant before normalization is bounded by the feature envelopes and the norm of $K^\dagger h$. The reverse triangle inequality compares the empirical and drawn reference residual norms, with a discrepancy bounded by the history errors and the coefficient discrepancy. This gives a linear innovation-amplitude estimate without any lower bound on the terminal variance. Include the two reference residual norm events in the finite union bound.

Use the same fresh Gaussians in the exact and reference kernels. The omitted finite-rank projection costs $O(u)$ in normalized output norm by conditional Gaussian norm concentration, independent of the Gram eigenvalues. Each half-step therefore propagates the incoming normalized errors linearly, plus $O(u)$, as long as the deterministic Gram perturbation tolerance stays below $\ell_+/2$ and the ranks match. [Half-step table and probability event](../../manuscripts/class_covariance/proof-quantitative.tex)

### Proof of the gate and path bounds

Use the simultaneous concentration event of Theorem 2.1 for raw reference products, feedbacks, normalized Gaussian norms and reference band counts, including the terminal residual norms. The proof of that event uses the moment and Lipschitz envelopes and row independence. Its Gaussian projection bound only uses the number of available columns. It does not require the Grams to be invertible. Intersect it with the rank-matching event. The exact coupling is constructed with rank-agnostic conditional kernels before taking this intersection.

If the normalized score error is bounded by a deterministic $R$, the exceptional crossing fraction is bounded by the empirical reference band fraction plus $R^2/\gamma^2$. On the concentration event the latter comparison yields a normalized residual error bounded by
$$
 C\left(R+\left(\gamma^\alpha+R^2/\gamma^2\right)^{1/2}+u\right).
$$
Choose $\gamma=R^{2/(\alpha+2)}$ at positive sufficiently small $R$, and use zero crossing error when $R=0$. The residual error is then bounded by $C(R^{\alpha/(\alpha+2)}+u)$ in the small-error range. The bandwidths are fixed using deterministic upper bounds before sampling. For the initial update the two scores and residuals agree exactly, so the first backward kernel and feedback estimates give $O(u)$ parameter error. At each of the $T-1$ later gates, the preceding linear half-step estimates and this gate bound propagate $O(u^a)$ to $O(u^{a\alpha/(\alpha+2)})$. The last forward kernel propagates linearly. For sufficiently small $u$, these deterministic induction bounds also enforce the Gram perturbation tests at every used half-step. The path bounds follow by matching rows and coordinates by index and summing squared errors. For cutoff bands of zero mass below a fixed margin, use a fixed bandwidth below that margin and the same proof propagates linearly at those gates.

### A covariance block that needs no transcript

Take $\Sigma_-=0$ and let $\Sigma_+$ satisfy a uniform upper bound, a positive initial query-energy lower bound and $\operatorname{tr}(\Sigma_+^2)/d$ bounded below. Suppose the positive class has a supervised type of mass bounded below. Then the negative Gaussian block can be left unrevealed throughout, since it contributes zero to both the score and weight updates. Its scores are exactly $b^t-m^t$. Its residuals still contribute to the intercept and signal feedback. The reference uses the deterministic score $b_{\rm ref}^t-m_{\rm ref}^t$ for those rows. If this score stays a fixed distance from the cutoffs whenever the negative class has unlabeled rows at the later gates, its band mass is zero at small widths. The positive-class rank induction uses the overlap $\operatorname{tr}(\Sigma_+^2)/d$ and the supervised type to bound just its two reference Grams. The existing coupling proof then applies to the positive Gaussian block with the deterministic negative score included in the feedback comparison. This gives an unregularized $W_2$ result for both paths and allows a point mass on the score side. [Reference rank induction](../../manuscripts/class_covariance/conditional-appendix.tex) · [Gate proof](../../manuscripts/class_covariance/proof-quantitative.tex)

## What a weaker topology buys

For path measures on a fixed Euclidean space, weak convergence plus uniform integrability of the squared norm gives $W_2$ convergence. If errors escape in a small number of coordinates, a weaker metric can retain a result that $W_2$ cannot. For example, $(1-d^{-1})\delta_0+d^{-1}\delta_{\sqrt d}$ has $W_1$ distance $d^{-1/2}$ from $\delta_0$ and $W_2$ distance one. These measures converge weakly. A cutoff atom can change an order-one fraction of residuals and subsequently change a bounded continuous score statistic. Weak convergence of the input scores alone cannot be propagated through such an update. [Cutoff-atom example](../../manuscripts/class_covariance/degenerate.tex)

A change of metric also leaves the rank-change issue in sequential Gaussian conditioning. The difference between two fixed-rank Gaussian projectors applied to fresh noise has normalized squared expectation $O(T/\min(n,d))$ even if the projector operator-norm difference is one. The more delicate contribution is the conditional mean of future products along directions already revealed by the true transcript. A nearly redundant query can reveal an entire normalized direction. The rank-change example concerns conditional laws, leaving open a different coupling of the joint paths that retains those directions until they are needed.

For a weak limit with cutoff atoms one can record the joint empirical law of the scores and the selection indicators. This retains information that the score marginal loses. At a cutoff the weak closure of the graph of the selection rule contains both adjacent indicator values. A subsequential joint law can therefore describe how the discrete trajectories approach the cutoff. Identifying it with the intended tie convention still needs information about the direction of approach or exact ties.

## Route beyond exact rank matching

For arbitrary bounded semidefinite covariance pairs, the existing ridge theorem yields a moving $W_2$ approximation by regularized references if the original trajectory has vanishing mass in shrinking cutoff bands. The regularization argument preserves $W_2$ and permits a singular limiting process. To identify a direct unregularized reference by this route, an additional step is to prove that the regularized reference paths themselves converge to it as the ridge vanishes. Gerbelot et al. use Gaussian perturbations and continuity of the updates for the two stability passages in their smooth setting. [Ridge theorem](../../manuscripts/class_covariance/degenerate.tex) · [Gerbelot et al., Appendix B.1](https://arxiv.org/pdf/2210.06591v3#page=34)

The next mathematical task is to control the conditional-mean products along directions retained only by the finite transcript. A suitable bound would measure the component of each future query along those directions together with their already revealed products. A lower bound on the eigenvalues of the full history could then be replaced by a lower bound on the directions that materially affect future queries. Exact rank matching proves the result above, while a general estimate of this contribution is open here.
