# What the persistent-memory contrast measures

The two memory readouts have a simple local limit. After alignment, their difference estimates cross-population agreement at quadratic order in the pulses. The leading term is independent of exchange angle and round count. Entangling the memory affects higher orders. A separate finite-sample calculation below evaluates the actual clipped, normalized estimate, including shot noise.

## Definition and exact symmetries

Let $x$ be the signed vector of A pulses, $y$ the vector computed from B alone, and $b$ the actual B pulse. Without alignment $b=y$. With alignment $b=Ry$, where $R$ is the real orthogonal restriction of the exchange unitary $E$ to its one-excitation space. The initial state is the vacuum $|0\rangle$. Put $A(v)=-i\sum_jv_jY_j/2$ and $B(b)=E^\dagger A(b) E$. For sign $s=\pm1$ the coherent memory state is

$$
 \left(e^{s B(b)/L}e^{A(x)/L}\right)^L|0\rangle.
$$

Write $P_{s,j}$ for its bit occupations and $D=P_+-P_-$. A new run implements each sign. These formulas use the fixed total pulse convention. If the per-round drive is held fixed, replace $x,b$ by $Lx,Lb$ in the finite-$L$ equations. Then a weak-pulse expansion at fixed $L$ need not be uniform as $L$ grows.

Total parity $Z^{\otimes w}$ commutes with $E$, all dephasing masks and the occupation observables, while reversing the sign of every Y pulse. Consequently $P_s(-x,b)=P_{-s}(x,b)$ and $D$ is odd in either population vector separately. For independent populations, if even one whole pulse vector is centrally symmetric in distribution, $\mathbb E D=0$. This condition need not hold for individual null modes in a packet with other active signals. A nonzero penalty difference, clipping or correlation of the gain with the pooled pilot also invalidates direct extrapolation of that centering to the final density.

### No interaction between memory bits

When $\gamma=0$, all same-site rotations add. Exactly, with trigonometric functions and products applied componentwise,

$$
 P_s=\sin^2((x+sb)/2),\qquad D=\sin x\,\sin b.
$$

A classical calculation therefore gives every ideal score in linear time in the number of modes. Independent Bernoulli flips also reproduce the entire measurement distribution. If $x=\arctan u$ and $b=\arctan v$, the contrast is $uv/\sqrt{(1+u^2)(1+v^2)}$. Independence factors its expectation as a product of two expected bounded transforms. The half-sample root pilots are generally biased. Even a product of independent pilot coefficients estimates the product of their expectations, which need not equal the true squared root coefficient.

The controls also have exact formulas at $\gamma=0$. With $a=x/L$, $t=sb/L$, the output probabilities are $(1-C)/2$, where

| Control | Contrast $C$ of one output bit |
|---|---|
| Dephase between rounds | $\cos^L(a+t)$ |
| Dephase after each forward exchange | $\cos(a)\cos(t)\cos^{L-1}(a+t)$ |
| Dephase after every layer | $(\cos(a)\cos(t))^L$ |

Each fully dephased rotation multiplies the previous bit contrast by the cosine of its angle. Adjacent coherent rotations first add their angles. Full dephasing removes the sign dependence for **all** exchange angles because the squared moduli of a Y rotation are even in its angle. The intervening exchange kernels have no sign dependence. In the open-chain exchange sweep these kernels also admit a random-swap implementation. Each cut between neighboring bits is crossed at most once, so the input and output occupations fix the net current and the intermediate route uniquely whenever it exists.

## Weak pulses and what dephasing removes

Scale the pulses by $\epsilon$. $E$ preserves occupation and fixes the vacuum. At first order the excited component in the coherent state is $\epsilon(x+sR^Tb)/2$ in the single-excitation basis. It adds coherently across the $L$ repetitions. Simultaneous sign inversion makes each occupation even in $\epsilon$, giving

$$
 P_s=\frac{\epsilon^2}{4}(x+s v)^{\odot 2}+O(\epsilon^4),\qquad
 D=\epsilon^2 x\odot v+O(\epsilon^4),\qquad v=R^Tb.
$$

Hence $b=Ry$ restores the intended same-mode product $x_jy_j$. Without that change of basis, neighboring modes enter through $v$. With penalty $\lambda$, the leading coefficient in $P_+-\lambda P_-$ is

$$
 \frac{1-\lambda}{4}(x^{\odot2}+v^{\odot2})+
 \frac{1+\lambda}{2}x\odot v .
$$

Only $\lambda=1$ removes all self-energy at this order. In that case full dephasing produces zero ideal score, so a fair test should also allow independent tuning of its penalty. For fixed $L$ and width, entangling exchanges cannot improve the leading aligned response over the unmixed formula.

The coefficient of $\epsilon^2$ in $D$ under the controls is

| Control | Quadratic coefficient |
|---|---|
| Coherent | $x\odot v$ |
| Dephase between rounds | $(x\odot v)/L$ |
| Dephase after each forward exchange | $(L-1)(R\odot R)^T[(Rx)\odot b]/L^2$ |
| Fully dephased | $0$ |

Dephasing between rounds adds $L$ independent leading probabilities of order $1/L^2$. For a mask after every forward exchange, the first A and final B terms are isolated. Each of the $L-1$ middle intervals contains B of one round and A of the next. Its new single-excitation amplitude in the dephasing basis is proportional to $sb+Rx$. A final inverse exchange maps its diagonal populations by $(R\odot R)^T$. For $L=1$ this control gives zero contrast even beyond weak pulses, since the state before B is diagonal and invariant under parity. For $L>1$ the control can still reveal cross-population interference.

### Residual disagreement for identical pulses

Even when $y=x$ and $b=Rx$, the minus arm need not return to vacuum. Let $E_2$ denote the exchange on two excitations, and $T(v)_{jk}=v_jv_k$ for unordered pairs $j<k$. The generator difference annihilates the vacuum. Expanding one round and adding its quadratic term over the rounds gives the leading state correction $\epsilon^2(A^2-B^2)|0\rangle/(2L)$. The vacuum terms cancel because $R$ is orthogonal. Hence

$$
 P_{-,j}=\frac{\epsilon^4}{16L^2}
 \sum_{k\ne j}|[T(x)-E_2^\dagger T(Rx)]_{\{j,k\}}|^2+O(\epsilon^6).
$$

For two sites, $x=y=(1,0)$ and $\gamma=\pi/4$, this gives $\epsilon^4/(64L^2)$ on each bit. The memory can indicate disagreement even when its two inputs coincide. This is an exchange effect, independent of observation noise.

## Finite-readout guarantee

For a fixed dataset, suppose the two arms use independent shots, with $m_+,m_-$ trials per packet. A run can correlate all bits within that packet. Let $\hat g_j=\operatorname{clip}_{[0,1]}\kappa(\widehat P_{+,j}-\lambda\widehat P_{-,j})$ and $g_j$ the corresponding ideal gain. Clipping is 1-Lipschitz. Therefore

$$
 \mathbb E(\hat g_j-g_j)^2\le \kappa^2\left[
 \frac{P_{+,j}(1-P_{+,j})}{m_+}+\frac{\lambda^2 P_{-,j}(1-P_{-,j})}{m_-}\right].
$$

Let $c$ be the pooled pilot's orthonormal root coefficients with its positive DC component $c_0$ held fixed. Let $\rho$ be the blend weight on the transformed density. Then

$$
 \mathbb E H^2(\widehat q_{\rm shots},q_{\rm ideal})
 \le \frac{\rho}{2c_0^2}\sum_{j\ne 0}c_j^2\,\mathbb E(\hat g_j-g_j)^2.
$$

Both pre-normalization vectors have norm at least $c_0$. For nonzero vectors $u,v$, the squared distance of their normalized directions equals $(\|u-v\|^2-(\|u\|-\|v\|)^2)/(\|u\|\|v\|)$. The inverse orthonormal transform preserves inner products, coordinatewise absolute value contracts distance and joint convexity of squared Hellinger loss handles the blend. No independence of different bit estimates is required. This bounds readout distortion relative to the ideal circuit, not risk against the true density. It assumes independent re-randomization of any dephasing masks across shots.

For a matched null probability $P_+=P_-=1/2$, one shot per arm and $\lambda=\kappa=1$, the ideal gain is zero while the average clipped gain is $1/4$. The raw sign contrast can be unbiased even when its decoder is biased.

## An exact small statistical experiment

Use a two-coordinate binary grid with probability $(1+\eta(-1)^{x_1+x_2})/4$. The parity classes are known in this illustrative submodel. Each of two independent halves has 16 observations, with even-parity counts $k_A,k_B$. For each half set $p=(k+1/2)/17$ and split mass uniformly within each parity class. For the pooled pilot use $p=(k_A+k_B+1/2)/33$. The only root coefficients are $c_0=(\sqrt p+\sqrt{1-p})/\sqrt 2$ and $c=(\sqrt p-\sqrt{1-p})/\sqrt 2$. Supply pulses $(\arctan(8c/1.5),0)$ from each half. The first site carries parity and the second is a spectator. Use $L=3$, $\gamma=\pi/4$, $\lambda=.5$, $\kappa=2$, full blend, alignment unless indicated, and 16 shots per arm.

The script sums all $17^2$ possible input count pairs and, conditional on each pair, all $17^2$ outcome count pairs for the relevant bit. The other bit's coefficient is zero so it is marginalized. Below is expected **squared** Hellinger risk against the truth, rounded to six decimals. All circuit controls here use common parameters. This is a mechanism check separate from the main tuned benchmark.

| Method | $\eta=0$ | $\eta=.25$ | $\eta=.5$ | $\eta=.8$ |
|---|---:|---:|---:|---:|
| Coherent | .001404 | .005287 | .006466 | .003782 |
| Unmixed, classically factorized | .001421 | .005294 | .006412 | .003765 |
| Without alignment | .000943 | .005237 | .008133 | .004813 |
| Dephase after forward exchange | .000084 | .006513 | .023488 | .059189 |
| Dephase between rounds | .000282 | .005513 | .014566 | .022903 |
| Full dephasing | .000039 | .007103 | .028563 | .082313 |
| Pooled pilot alone | .003781 | .003779 | .003770 | .003666 |

The coherent method protects strong parity structure better than these matched dephased rules, at the cost of less shrinkage under the null. The unmixed control is already close. At $\eta=.5$ the unmodified pooled pilot is more accurate than all the circuit estimates. These restricted examples cannot rank general nonparametric estimators.

Run `python twin_risk.py` from the experiment directory to reproduce all tests, `python twin_risk.py --read` for the saved summary, or `python twin_risk.py --save` to regenerate the JSON and text records. The density-matrix calculation agrees with 128 independent projector calculations to $6.7\times10^{-16}$. Exact unmixed probabilities agree within $1.4\times10^{-15}$. Extrapolating the scaled quadratic coefficients from two small pulse sizes gave maximum discrepancies below $1.3\times10^{-12}$ over all four controls. The fourth-order coefficient discrepancy was below $8.8\times10^{-11}$. These are numerical checks of the analytic expansions.
