# Collective charge and its measurement

Here \(m\) counts active charge wires, one per nonconstant mode. All results condition on the data and on a predetermined orientation of the two folds. Reversing the folds and averaging the two arms preserves the bounds. The optional sign reversal below diagnoses a response. The density estimator itself can use a single value of \(e\).

## What is protected

After the two \(R_y(\pi/2-\theta)\) rotations and the record-to-charge CNOT, tracing out the inert records gives a product of charge states

\[
 \rho_i=(I+x_iX+z_iZ)/2,\qquad x_i=\cos\theta_{iB},\quad
 z_i=\sin\theta_{iA}\sin\theta_{iB}.
\]

For one edge put \(T=Z_i+Z_j\), \(B=X_iX_j-Y_iY_j\), and \(A=(X_iY_j+Y_iX_j)/2\). The gate is

\[
 U=\exp[-i\{g(X_iX_j+Y_iY_j)/2+dZ_iZ_j/2+eA\}].
\]

On \((|00\rangle,|11\rangle)\), the operators \(T,B,A\) are \(2Z,2X,Y\), respectively. They vanish on the odd block. The other two terms in the generator commute with all three. Consequently

\[
 U^\dagger T U=\cos(2e)T-\sin(2e)B,\qquad
 \|U^\dagger T U-T\|=4|\sin e|.
\]

Let \(M=m^{-1}\sum_i Z_i\) and \(F(e)=\langle M\rangle_{\rm out}\). For \(L\) alternating matchings starting at edge \((0,1)\), the gate count is

\[
 K=\lceil L/2\rceil\lfloor m/2\rfloor+
   \lfloor L/2\rfloor\lfloor(m-1)/2\rfloor .
\]

Summing the local identity over gates gives the exact drift, with each expectation evaluated before that gate,

\[
 F(e)-F(0)=\frac1m\sum_{a=1}^K
 \left[(\cos(2e)-1)\langle T_a\rangle_{a^-,e}
 -\sin(2e)\langle B_a\rangle_{a^-,e}\right].
\]

Here \(F(0)=m^{-1}\sum_i z_i\). Telescoping in operator norm bounds the absolute drift by \(\min(2,4K|\sin e|/m)\le 2L|\sin e|\). The bound is uniform in width for the *average* charge. The corresponding total-charge bound grows with width. Even a single matching applied to \(|0\rangle^{\otimes m}\) retains the initial charge sector with probability \(\cos^{2\lfloor m/2\rfloor}e\), which can become small. The parity \(\prod_i Z_i\) is exactly conserved at all angles.

## Detecting coherence

Differentiation at zero eliminates all derivatives of the pre-gate state,

\[
 F'(0)=-\frac2m\sum_a\langle B_a\rangle_{a^-,0}.
\]

The first matching contributes \(-2\sum_{(i,j)}x_i x_j/m\). Full independent dephasing in the computational basis before each layer eliminates the odd signal. In this case each pair updates as

\[
 z'_i=\tfrac12[\cos(2e)(z_i+z_j)+\cos(2g)(z_i-z_j)],\quad
 z'_j=\tfrac12[\cos(2e)(z_i+z_j)-\cos(2g)(z_i-z_j)].
\]

This follows by rotating the diagonal populations in the even and odd blocks and holds for classically correlated inputs. A control dephased only between layers can retain the first layer's odd signal. In the coherent two-layer circuit each second-layer edge receives two independent single-wire marginals from distinct first-layer blocks. Exact one-site means therefore cost \(O(m)\) operations using small matrices. At larger depth the pasts overlap and this factorization need not persist.

For the diagnostic \(D_e=[F(e)-F(-e)]/2\), a conservative bound at fixed depth is
\[
 |D_e/e-F'(0)|\le (2\nu)^3 e^2/6,\qquad \nu=L(L+1)/2.
\]
The backward cone for each site meets at most \(j\) gates in reverse layer \(j\). Each gate conjugation has derivative of order \(k\) bounded in operator norm by \(2^k\), since \(\|A\|=1\). Applying the product rule to at most \(\nu\) conjugations gives the third-derivative bound \((2\nu)^3\) for each site, hence for the average. The same reasoning gives a first-order Taylor remainder at most \((2\nu)^2 e^2/2\) for each individual mean.

### A zero-write control

With all \(\theta=0\), the input is \(|+\rangle^{\otimes m}\) and all initial \(z_i=0\). After one matching each paired site's Bloch vector is
\[
 (x,y,z)=(\cos e\cos(d-g),-\sin e\sin(d-g),-\tfrac12\sin(2e)).
\]
By exchange symmetry the two sites on any interior second-layer edge have equal final means. Substituting \(\langle B\rangle=x^2-y^2\) gives
\[
 z_{\rm bulk}= -\tfrac12\sin(2e)
 [\cos(2e)+\cos^2 e-\sin^2(d-g)].
\]
At \(g=0.55,d=0.74,e=0.05\), this is \(-0.097679\). The exact open-chain average for \(m=4095\) is \(-0.097656\). Thus a large, measurable odd signal can occur even when every mode has zero write angle. Subtracting the mean removes the common bulk offset up to boundary effects. The zero-write case is an algebraic control, distinct from sampling a finite dataset from a uniform density.

## Measurement cost

With fixed data and independent repetitions, sites separated by more than \(2L\) have disjoint pasts. Color sites by their index modulo \(r=\min(m,2L+1)\). Within each class the measured signs are jointly independent. Hölder's inequality across classes and Hoeffding's bound within classes give
\[
 \log\mathbb E\exp[t(M_{\rm shot}-F)]\le rt^2/(2m).
\]
In particular the variance of one measured average is at most \(r/m\). For \(S\) independent shots **per sign**,
\[
 {\rm Var}(\widehat D_e)=\frac{V_++V_-}{4S}\le\frac{r}{2mS},\qquad
 \Pr(|\widehat D_e/e-D_e/e|\ge u)\le 2\exp(-mSe^2u^2/r),
\]
where \(V_\pm\) are the one-shot variances. A single site's slope has variance at most \(1/(2Se^2)\). The width benefit for the mean does not automatically transfer to individual mode weights. No outcomes are discarded.

For the actual one-sign decoder let \(S_0\) be the **total** independent shots, evenly divided between fold orientations. Write \(c=W\sqrt{p_{\rm pilot}}\) for the orthonormal Walsh transform, with constant coefficient \(c_0>0\). The nonconstant weights are \(w_i=\operatorname{clip}_{[0,1]}(b+\lambda(z_i-\gamma\bar z))\), with \(z_i\) now the final means, and \(w_0=1\). Denote the normalized squared inverse transform by \(q(z)\). For \(H^2=1-\sum_j\sqrt{p_jq_j}\),

\[
 \mathbb E H^2(q(\hat z),q(z))
 \le \min\left\{1,\frac{\lambda^2(1-c_0^2)}{2S_0 c_0^2}
        (1+|\gamma|\sqrt{r/m})^2\right\}.
\]

Indeed each centered score error has root mean square at most \((1+|\gamma|\sqrt{r/m})/\sqrt{S_0}\) by the triangle inequality. Clipping and the coordinatewise absolute value are contractions. For unnormalized vectors \(u,v\), the squared distance after normalization equals \((\|u-v\|^2-(\|u\|-\|v\|)^2)/(\|u\|\|v\|)\). Both norms are at least \(c_0\). Orthogonality of \(W\) and \(\sum_{i>0}c_i^2=1-c_0^2\) give the result. This only bounds the effect of finite shots on the ideal decoder. It says nothing about the decoder's bias relative to the unknown density.

## Independent numerical verification

Run `python weak_response.py` with NumPy. The code diagonalizes the two-site Hamiltonian, propagates a dense reduced charge state and compares the results against local partial traces, the analytic drift and a Richardson-extrapolated central derivative. The 40 coherent and dephased cases cover widths 2, 3, 5, 6, 7 and depths 1 through 4. Maximum absolute discrepancies were \(1.6\times10^{-15}\) for pair conjugation, \(8.1\times10^{-16}\) for the drift, \(8.9\times10^{-16}\) for all local means at depths 1 and 2, and \(7.4\times10^{-12}\) for the collective slope. Every fully dephased sign reversal agreed. Full values are in `weak_response.json`.

For one reproducible eight-site input with \(\theta=\arctan G\), \(G\) drawn from independent standard normals with NumPy seed 729911, the exact slope was \(-1.115756\) at depth 2. The following standard deviations use the exact joint measurement distribution. One standard error is an illustration of scale, not a significance test.

| \(e\) | \(D_e\) | \(D_e/e\) | SD of half-difference at 32 shots per sign | Shots per sign for signal ≥ one SE |
|---:|---:|---:|---:|---:|
| 0.1000 | −0.10933 | −1.09331 | 0.04269 | 5 |
| 0.0500 | −0.05551 | −1.11011 | 0.04295 | 20 |
| 0.0250 | −0.02786 | −1.11434 | 0.04302 | 77 |
| 0.0125 | −0.01394 | −1.11540 | 0.04303 | 305 |

At this width, halving the perturbation approximately quarters the central derivative bias and quadruples the repetitions needed to resolve the odd response.
