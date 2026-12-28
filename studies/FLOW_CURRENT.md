# Where the evidence moves

The exchange gate preserves the entire probability distribution of total charge. The input phase controls the direction of the first coherent transfer. A positive alignment with the written phase can occur on completely uniform observations, so a separate statistical test is essential.

## 1. Exact current and conservation

Write \(u_i=\theta_{iA}, v_i=\theta_{iB}\), \(\theta\in[-\pi/2,\pi/2]\), for a fixed orientation of the two observation halves. Rotate both qubits by \(R_y(\pi/2-\theta)\), apply CX from A to B and then \(R_z(\phi_i)\) on B. The inert A qubits can be traced out for B-only observables. The reduced charge inputs are independent, with Bloch coordinates
\[
 z_i=\sin u_i\sin v_i,\qquad
 w_i=x_i+iy_i=\cos v_i\,e^{i\phi_i},\qquad
 \phi_i=\lambda f_i,\quad f_i=\sin^2u_i .
\]
Use a second predetermined orientation with \(u,v\) interchanged, including in the phase. Average readouts with equal numbers of shots per arm.

The gate on two B wires is
\[
 U_{ij}=\exp[-i\{g(XX+YY)+dZZ\}/2].
\]
The equal-bit states acquire the common phase \(e^{-id/2}\). On the ordered basis \((01,10)\) the gate is \(e^{id/2}(\cos g\,I-i\sin g\,X)\). This directly gives \([U_{ij},Z_i+Z_j]=0\) and
\[
 U_{ij}^\dagger Z_i U_{ij}
 = c^2 Z_i+s^2 Z_j+sc(Y_i X_j-X_iY_j),\qquad
 c=\cos g,\quad s=\sin g .
\]
The other site loses exactly what the first gains. For arbitrary correlated inputs the signed current into \(i\) is therefore
\[
 J_{j\to i}=s^2(z_j-z_i)+sc\langle Y_i X_j-X_iY_j\rangle .
\]
The first term equalizes populations. The second reads the relative phase in the one-excitation sector. It is first order in \(g\) near zero, whereas the population term is second order. The ZZ phase affects later interference through the transverse components.

Total signed agreement \(Q=\sum_i Z_i\) and every spectral projector of \(Q\) commute with every gate. The nonnegative operator \(E_i=(I+Z_i)/2\) counts the zero bit, so \(\sum_i E_i=(mI+Q)/2\) is also conserved and its local current is \(J/2\). These are circuit observables. They need not equal an optimal allocation of probability or statistical information. Clipping gains independently need not preserve their sum. The main decoder therefore enforces a separate fixed sum of nonconstant gains. Its reweighting of unequal pilot coefficients can still change the total squared norm before normalization.

For any fixed input data, the distribution of the final number of ones is exactly the independent-input count distribution with success probabilities \((1-z_{i,\rm in})/2\), even if the final bits are correlated. The same statement holds for random Z masks. This is a statement about a single terminal measurement. Measuring the input bits individually would disturb subsequent interference.

## 2. Alignment and its limitations

For independent inputs,
\[
 J_{j\to i}=s^2(z_j-z_i)+sc\,\operatorname{Im}(w_iw_j^*).
\]
Relative to full dephasing, the additional change on the first edge is
\[
 D_i=sc\cos v_i\cos v_j\sin[\lambda(f_i-f_j)],\qquad D_j=-D_i.
\]
Thus the change in the proxy score \(\sum_i f_i z_i\) attributable to first-layer coherence is \((f_i-f_j)D_i\) on this edge. It is nonnegative when \(0\leq g\leq\pi/2\) and \(0\leq\lambda\leq\pi\). Negative \(\lambda\) in the opposite interval reverses the sign. If \(f_i\) and \(f_j\) agree, the first directed current vanishes. Increasing the phase beyond this interval can reverse the sign on some edges.

This result holds per orientation with its own \(f_i\), before clipping and decoding. It does not imply a decrease in the true Hellinger distance. It does not even guarantee a net increase in the proxy once population exchange is included. The future transverse phases are functions of all preceding interactions.

For given real scores \(a_i\), infinitesimal redistributions \(D\) with zero sum make the first-order change \(\sum_i a_iD_i=\sum_{(i,j)}(a_i-a_j)D_i\) over disjoint pairs. This explains why a relative phase is appropriate if a mode priority is available. A true marginal benefit from increasing a gain would depend on the unknown density. The chosen \(f_i\) is a bounded one-fold proxy. With \(\theta=\arctan(\sqrt h\,\hat\mu/\tau)\) it is \(h\hat\mu^2/(h\hat\mu^2+\tau^2)\). This resembles a signal-to-total-variance fraction and naturally responds to finite-sample fluctuations.

## 3. The uniform-data null is nonzero

For an exactly zero angle vector, all B inputs are \(|+\rangle\) and \(\phi_i=0\). Global X on the B wires leaves this state and the exchange evolution invariant while reversing every \(Z_i\). Thus all terminal \(z_i\) vanish. The same means hold for fully dephased dynamics.

With **finite observations drawn from the uniform density**, choose two distinct nonconstant Walsh characters. Their two binary masks are linearly independent over the binary field, so the two signs in any row are independent fair signs. For two equal independent folds of size \(h=n/2\), the four resulting empirical moments are mutually independent. Define a single-fold random variable
\[
 V=\frac{2K-h}{\tau\sqrt h},\quad K\sim\mathrm{Binomial}(h,1/2),\quad
 F=\frac{V^2}{1+V^2},\quad R=\frac{1}{\sqrt{1+V^2}},\quad
 \psi(t)=\mathbb E e^{itF}.
\]
Let \(C=\sin(2g)/2\). The expected coherence contribution to the first-edge proxy score for an orientation is
\[
 C(\mathbb E R)^2\,\mathbb E[(F-F')\sin(\lambda(F-F'))]
 =-C(\mathbb E R)^2\,\frac{d}{d\lambda}|\psi(\lambda)|^2 ,
\]
where \(F'\) is an independent copy. It can be strictly positive even though all true nonconstant coefficients vanish. The two oriented currents have zero mean and zero cross moment. To see the latter, the mixed expectation factors into two copies of \(\mathbb E[R R'\sin(\lambda(F-F'))]=0\) by interchange symmetry. Because \(\mathbb E\sin^2(\lambda(F-F'))=(1-|\psi(2\lambda)|^2)/2\), the RMS current relative to full dephasing, averaged over both orientations before taking RMS, is
\[
 \boxed{\sqrt{\mathbb E[(D_i^{AB}+D_i^{BA})^2/4]}
       =\frac{|C|}{2}\mathbb E[R^2]\sqrt{1-|\psi(2\lambda)|^2}.}
\]
The following values use the finite binomial law with \(g=.25,\lambda=1.5,\tau=1\). They measure a first-layer current before the decoder, using exact means. No measurement noise enters.

| Observations | Expected proxy alignment per edge | RMS change of either site's Z |
|---:|---:|---:|
| 256 | .027619 | .055014 |
| 4,096 | .027637 | .055043 |
| 65,536 | .027638 | .055045 |

At the calibrated cascade settings the corresponding null RMS values are .01498, .02693 and .00979 in increasing order of sample size. These use \(g=.12\) throughout and \((\tau,\lambda)=(1,.75),(2.5,2.25),(2.5,.75)\), respectively.

The \(\sqrt h\) scaling leaves a nondegenerate standard-normal limit for the standardized moment at fixed \(\tau\), so this effect survives as the sample size grows. This does not imply an asymptotically nonzero density error, because the pilot's nonconstant coefficients can shrink to zero.

## 4. Exact means, dephasing and readout cost

If a pair's inputs are independent, its remaining local update is
\[
 w_i'=c\,w_i(\cos d+i z_j\sin d)+s\,w_j(\sin d-i z_i\cos d)
\]
and symmetrically for \(j\). This follows by adding the two contributions to the lower off-diagonal entry when tracing out the partner after the odd-sector rotation, then multiplying by two. In a single ascending sweep, layer \(t\) joins indices \(i\) and \(i+2^t\) with bit \(t\) of \(i\) zero. Earlier exchanges preserve bit \(t\) of the addresses. The incoming wires belong to independent components of the earlier circuit. Other gates of the same layer act on disjoint wires. The two local formulas therefore give exact means for the tree, the four-site cascade and the full butterfly in constant work per site plus constant work per edge. Repeating old address bits can destroy this factorization. A calculation of means alone does not sample a correlated terminal word.

Averaging an independent, fair choice of I or Z on each B before each layer erases the incoming coherences. Only \(s^2(z_j-z_i)\) remains in the current. The full diagonal law follows random swaps with probability \(s^2\) on every edge. If the masks start after the first layer, the first coherent transfer survives. Neither operation selects outcomes.

For \(S\) total independent shots equally divided between the orientations, let \(z_i\) denote the exact terminal mean averaged over arms and \(\hat z_i\) its observed counterpart. The initial \(z_{i,\rm in}\) is invariant to arm exchange. The conserved count distribution gives
\[
 \operatorname{Var}(\overline{\hat z})
   =\frac{\sum_i(1-z_{i,\rm in}^2)}{m^2 S}
   \leq\frac1{mS},\qquad
 \operatorname{Var}(\hat z_i)\leq\frac1S .
\]
If the classical decoder uses the known initial mean instead of its empirical counterpart it can remove the random error in this one scalar. Such replacement does not remove the sitewise shot noise.

### Fixed-budget decoder

Let \(a=W\sqrt{p_0}\) for the orthonormal Walsh transform. The main rule on the nonconstant modes is the Euclidean projection
\[
 h(z)=\operatorname{Proj}_{\mathcal C}(\kappa z),\qquad
 \mathcal C=\{h\in[0,1]^m:\ \sum_i h_i=m\rho\}.
\]
It has the form \(h_i=\operatorname{clip}_{[0,1]}(\kappa z_i+t)\), with a common shift \(t\) chosen to give the prescribed sum. A constant added to all scores leaves this projection invariant, because it adds a constant to the objective on \(\mathcal C\). With \(P=I-\mathbf1\mathbf1^\top/m\), nonexpansiveness of the Euclidean projection therefore gives \(\|h(\hat z)-h(z)\|\leq|\kappa|\|P(\hat z-z)\|\).

Use the separate constant gain \(h_0=1\). Let \(q(z)\) be the normalized square of \(W^\top(h\odot a)\), and \(z_i^{(r)}\) the final mean in orientation \(r\). Define
\[
 V_\perp=\frac12\sum_{r=1}^2\sum_i\left[1-(z_i^{(r)})^2\right]
 -\frac1m\sum_i(1-z_{i,\mathrm{in}}^2)
 =S\,\mathbb E\|P(\hat z-z)\|^2 .
\]
The equality follows from total coordinate variance minus the variance along the constant vector, which is known exactly by conservation. The measurement-only bound is
\[
 \mathbb E H^2(q(\hat z),q(z))
 \leq \min\left\{1,\frac{\kappa^2\max_{i>0}a_i^2}{2S a_0^2}V_\perp\right\}.
\]
The largest nonconstant coefficient controls multiplication by \(a\). Taking absolute values is contractive and orthonormal transforms preserve distances. For nonzero unnormalized vectors \(u,v\), the squared distance of their normalizations equals \((\|u-v\|^2-(\|u\|-\|v\|)^2)/(\|u\|\|v\|)\). Both norms are at least \(a_0>0\) by the unchanged constant coefficient. Finally \(H^2=\frac12\|\sqrt p-\sqrt q\|^2\). This bound concerns deviation from the ideal decoder on the same observations, with no implied bound on its bias against truth.

### Independently clipped comparison

Write \(a=W\sqrt{p_0}\) with orthonormal Walsh transform \(W\), and \(h_i=\operatorname{clip}_{[0,1]}(b+\kappa(z_i-\gamma\bar z))\), \(h_0=1\) for the separate constant coefficient. For \(q(z)\) the normalized square of \(W^\top(h\odot a)\), the measurement-only error satisfies
\[
 \mathbb E H^2(q(\hat z),q(z))
 \leq\min\left\{1,\frac{\kappa^2(1-a_0^2)}{2S a_0^2}
 \left(1+\frac{|\gamma|}{m}\sqrt{\sum_i(1-z_{i,\rm in}^2)}\right)^2\right\}.
\]
The RMS triangle inequality gives the centered score error. Clipping and taking absolute values are contractions. For nonzero unnormalized vectors \(u,v\), the squared distance of their normalizations equals \((\|u-v\|^2-(\|u\|-\|v\|)^2)/(\|u\|\|v\|)\). Both norms are at least \(a_0>0\) by the unchanged constant coefficient. Orthogonality and \(H^2=\frac12\|\sqrt p-\sqrt q\|^2\) give the bound. It concerns deviation from the ideal decoder on the same observations, with no implied bound on its bias against truth.

## 5. Verification

Run **python flow_current.py** from the package directory. The independent NumPy implementation diagonalizes the edge generator, prepares each reduced charge state by tracing the physical record, propagates the full density matrix and compares every layer with the local formulas. The 126 cases span 2 through 8 sites, three layouts, both orientations, coherent dynamics and two dephasing schedules. The maximum discrepancies were \(2.00\times10^{-15}\) for site means, \(8.89\times10^{-16}\) for count probabilities and \(1.07\times10^{-14}\) for the variance of the unnormalized sum. The 84 coherent first-layer alignment checks passed. Enumerating the four independent folded counts for eight uniform observations confirmed both null formulas within \(5.56\times10^{-17}\). A three-site example enumerating all pairs of measured words for two shots gave expected squared Hellinger displacement .002899 against a bound of .007663 for fixed-budget projection, and .003202 against .013742 for independent clipping. The raw results are in flow_current.json.
