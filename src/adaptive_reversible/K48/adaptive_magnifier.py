"""Phase 12B (Q2b): Adaptive Structure-Learning Misfit Magnifier.

Extends Claude's ibm_kingston misfit_magnifier (QM_npde b3d8b11) and Astra's hidden-edge
projector Van Trees benchmark (NOTE_FOR_ANTIGRAVITY_PHASE12B_ASTRA.md) into a closed-loop
TOI adaptive quantum observer on a 3-qubit line (0 - 1 - 2):

  Source family U(e, alpha_0, alpha_1, alpha_2, theta):
    1. Unknown single-qubit rotations RY(alpha_0) x RY(alpha_1) x RY(alpha_2)
       (NO fixed outer Hadamards -> zero trivial gate-cancellation shortcut!)
    2. At most ONE hidden coupled edge e in {None, (0, 1), (1, 2)}:
       CX(j -> i) RY(2 * theta, i) CX(j -> i) = exp(-i * theta * Y_i Z_j)   (2 CZ gates)
    3. SOURCE BLINDNESS (Astra Correction #2):
       In hardware and packed Aer circuits, U is instantiated from ONE symbolic two-slot
       template U_sym(u[0..4]) containing BOTH directed edge slots (0, 1) and (1, 2)
       (4 CZ per U), compiled ONCE symbolically BEFORE binding unused angles to 0.0,
       with NO parameter-aware optimization after binding. Thus Null, (0, 1), and (1, 2)
       sources have identical circuit topology and CZ counts (4 CZ in Stage 1; 32 CZ for
       V_none and 38 CZ for V_01/V_12 in Stage 2).

  Adaptive Two-Stage Loop (total budget N_total = 30,000 uses of U or U^dag):
    Stage 1 (Structure Discovery + Initial Fit, N_1 = 3,000 Z-basis shots = 10%):
      - 4 parallel disjoint 3-qubit sets x 6 blocks x 125 shots = 3,000 shots/source.
      - Fit M_none (3p), M_01 (4p), M_12 (4p) via exact multinomial MLE with scalar
        visibility nuisance F_1 in [0.70, 1.0], select e_hat_1 by BIC, compile V_1.
    Stage 2 (Balanced, Self-Calibrated m = 3 Misfit Magnification, N_2 = 27,000 uses = 90%):
      - Equal 125-shot PUBs (5 Pauli twirls x 25 shots):
        BLOCKS = {"flat+": 8, "flat-": 8, "bare+": 1, "bare-": 1} across 4 parallel sets
        -> 4,000 flat+, 4,000 flat-, 500 bare+, 500 bare- = 9,000 m=3 runs = 27,000 uses.
      - STRICT BLACK-BOX ORACLE DISCIPLINE: barriers surround every U, U^dag, V_1, V_1^dag,
        and S reflection so transpilation NEVER cancels gates across V_1^dag U.
      - Decode balanced residual misfit d_res in R^7, reconstruct |psi_hat_2>, and project
        onto {M_none, M_01, M_12} via MDL.

  Strict Caveat:
    Like misfit_magnifier.tex, this protocol requires reversible coherent oracle access to
    both U and U^dag. It gives ZERO advantage for already-recorded classical data files,
    and does not establish superiority over algorithms with equal coherent oracle access.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

# 3-qubit Walsh-Hadamard transform (exact real orthogonal)
Q = 3
D = 1 << Q
W_HAD = np.array(
    [[(-1) ** bin(i & j).count("1") for j in range(D)] for i in range(D)],
    dtype=np.float64,
) / math.sqrt(D)

# Smooth cos^2 prior centers & half-widths (zero value & zero slope at boundary -> exact Van Trees!)
# Centered near pi/2 so min psi_x > 0.1312 everywhere on the prior box (exact corner min 0.13129046).
ALPHA_CENTER = np.array([1.50, 1.57, 1.50], dtype=np.float64)
ALPHA_HALF = 0.20          # alpha_k in [center - 0.20, center + 0.20] subset [1.30, 1.77]
THETA_STRONG_CENTER = 0.22
THETA_STRONG_HALF = 0.08   # |theta| in [0.14, 0.30] (signed +/-, min psi_x > 0.1312 everywhere!)
THETA_WEAK_CENTER = 0.075
THETA_WEAK_HALF = 0.025    # |theta| in [0.05, 0.10] (conditional follow-up only)

EDGES: Tuple[Optional[Tuple[int, int]], ...] = (None, (0, 1), (1, 2))

# Frozen protocol constants (committed before any live ibm_kingston job!)
N_TOTAL_USES = 30_000
N_STAGE1_SHOTS = 3_000       # 4 sets x 6 blocks x 125 shots
N_STAGE2_RUNS = 9_000        # 4 sets x 18 blocks x 125 shots -> 27,000 uses
N_FLAT_HALF = 4_000          # 4 sets x 8 blocks x 125 shots
N_BARE_HALF = 500            # 4 sets x 1 block  x 125 shots
PUB_SHOTS = 125              # 5 Pauli twirls x 25 shots (equal per PUB!)
STAGE1_BLOCKS = 6
STAGE2_BLOCKS: Dict[str, int] = {"flat+": 8, "flat-": 8, "bare+": 1, "bare-": 1}
STAGE2_ORDER: List[str] = [
    k for _, k in sorted(((i + 0.5) / n, k) for k, n in STAGE2_BLOCKS.items() for i in range(n))
]
SUFFICIENT_SIGN_SAFE_ANGLE = math.atan(1.0 / math.sqrt(7.0))  # 0.361367123907 rad (sufficient, not necessary)
COMPARATOR_SEED = 2027010299  # Predeclared independent seed for ideal 30k Z-basis BIC paired sign test
PUBLIC_SCOUT_ALPHA = (1.50, 1.57, 1.50)
PUBLIC_SCOUT_EDGE: Tuple[int, int] = (0, 1)
PUBLIC_SCOUT_THETA = 0.22


@dataclass(frozen=True)
class SourceSpec:
    edge: Optional[Tuple[int, int]]  # None, (0, 1), or (1, 2)
    alpha: Tuple[float, float, float]
    theta: float  # 0.0 when edge is None
    sign: int = 1  # +1 or -1 for strong/weak signed edge


def edge_name(edge: Optional[Tuple[int, int]]) -> str:
    return "none" if edge is None else f"{edge[0]}-{edge[1]}"


def parse_edge_name(name: Optional[str]) -> Optional[Tuple[int, int]]:
    if name is None or name == "none":
        return None
    parts = name.split("-")
    return (int(parts[0]), int(parts[1]))


# ---------------------------------------------------------------------------
# Fast Exact Linear-Algebra Statevector Simulator (Matches Qiskit Little-Endian!)
# ---------------------------------------------------------------------------

def _ry_mat(angle: float) -> np.ndarray:
    c = math.cos(0.5 * angle)
    s = math.sin(0.5 * angle)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _apply_cx_real(psi: np.ndarray, ctrl: int, targ: int) -> np.ndarray:
    out = psi.copy()
    for idx in range(D):
        if (idx >> ctrl) & 1:
            flipped = idx ^ (1 << targ)
            if idx < flipped:
                out[idx], out[flipped] = psi[flipped], psi[idx]
    return out


def _apply_1q_real(psi: np.ndarray, u: np.ndarray, qubit: int) -> np.ndarray:
    out = np.empty_like(psi)
    bit = 1 << qubit
    for idx in range(D):
        if not (idx & bit):
            i0 = idx
            i1 = idx | bit
            out[i0] = u[0, 0] * psi[i0] + u[0, 1] * psi[i1]
            out[i1] = u[1, 0] * psi[i0] + u[1, 1] * psi[i1]
    return out


def exact_statevector(edge: Optional[Tuple[int, int]], alpha: Sequence[float], theta: float) -> np.ndarray:
    """Exact real 8-dim statevector U(edge, alpha, theta)|000> in Qiskit little-endian order.

    Qubit 0 is LSB (bit 0 of index 0..7), qubit 2 is MSB (bit 2).
    Gate order: RY(a0)_0 RY(a1)_1 RY(a2)_2, then if edge=(i,j): CX(j->i) RY(2*theta)_i CX(j->i).
    Exact identity: CX(j->i) RY(2*theta)_i CX(j->i) = exp(-i * theta * Y_i Z_j).
    """
    a0, a1, a2 = float(alpha[0]), float(alpha[1]), float(alpha[2])
    v0 = np.array([math.cos(0.5 * a0), math.sin(0.5 * a0)], dtype=np.float64)
    v1 = np.array([math.cos(0.5 * a1), math.sin(0.5 * a1)], dtype=np.float64)
    v2 = np.array([math.cos(0.5 * a2), math.sin(0.5 * a2)], dtype=np.float64)
    psi = np.kron(np.kron(v2, v1), v0)  # shape (8,)
    if edge is None or abs(theta) < 1e-15:
        return psi

    i, j = edge
    psi = _apply_cx_real(psi, ctrl=j, targ=i)
    psi = _apply_1q_real(psi, _ry_mat(2.0 * float(theta)), qubit=i)
    psi = _apply_cx_real(psi, ctrl=j, targ=i)
    return psi


def exact_unitary_matrix(edge: Optional[Tuple[int, int]], alpha: Sequence[float], theta: float) -> np.ndarray:
    """Exact 8x8 real orthogonal matrix of U(edge, alpha, theta)."""
    U = np.eye(D, dtype=np.float64)
    a0, a1, a2 = float(alpha[0]), float(alpha[1]), float(alpha[2])
    R_local = np.kron(np.kron(_ry_mat(a2), _ry_mat(a1)), _ry_mat(a0))
    U = R_local @ U
    if edge is not None and abs(theta) >= 1e-15:
        i, j = edge
        for col in range(D):
            v = U[:, col]
            v = _apply_cx_real(v, ctrl=j, targ=i)
            v = _apply_1q_real(v, _ry_mat(2.0 * float(theta)), qubit=i)
            v = _apply_cx_real(v, ctrl=j, targ=i)
            U[:, col] = v
    return U


def exact_magnifier_state(
    U_mat: np.ndarray,
    V_mat: np.ndarray,
    m: int = 3,
    flat: bool = True,
    swapped: bool = False,
) -> np.ndarray:
    """Exact statevector of the m-call balanced misfit magnifier circuit.

    Ordinary (swapped=False): V^T (U S U^T V S V^T)^{(m-1)/2} U |0>
    Swapped  (swapped=True):  U^T (V S V^T U S U^T)^{(m-1)/2} V |0>
    Followed by H^{x3} if flat=True.
    """
    assert m >= 1 and m % 2 == 1
    A, B = (V_mat, U_mat) if swapped else (U_mat, V_mat)
    S_vec = np.ones(D, dtype=np.float64)
    S_vec[0] = -1.0

    v = A[:, 0].copy()  # A |0>
    for _ in range((m - 1) // 2):
        v = B.T @ v
        v = S_vec * v
        v = B @ v
        v = A.T @ v
        v = S_vec * v
        v = A @ v
    v = B.T @ v
    if flat:
        v = W_HAD @ v
    return v


# ---------------------------------------------------------------------------
# Smooth cos^2 Prior Sampling & Exact Finite-Sample Projector Van Trees Bound
# ---------------------------------------------------------------------------

def sample_cos2(rng: np.random.Generator, center: float, half_width: float) -> float:
    """Exact rejection sample from p(x) = (1/W) cos^2(pi*(x - c)/(2*W)) on [c-W, c+W]."""
    while True:
        x = rng.uniform(center - half_width, center + half_width)
        p = math.cos(math.pi * (x - center) / (2.0 * half_width)) ** 2
        if rng.random() < p:
            return float(x)


def draw_sealed_sources(
    rng: np.random.Generator,
    n_null: int = 8,
    n_edge01: int = 8,
    n_edge12: int = 8,
    weak: bool = False,
) -> List[SourceSpec]:
    """Draw a balanced sealed set of Null, Edge-(0,1), and Edge-(1,2) sources in random order."""
    th_c = THETA_WEAK_CENTER if weak else THETA_STRONG_CENTER
    th_w = THETA_WEAK_HALF if weak else THETA_STRONG_HALF
    specs: List[SourceSpec] = []
    for edge, count in [(None, n_null), ((0, 1), n_edge01), ((1, 2), n_edge12)]:
        for _ in range(count):
            alpha = tuple(sample_cos2(rng, float(ALPHA_CENTER[k]), ALPHA_HALF) for k in range(3))
            if edge is None:
                specs.append(SourceSpec(edge=None, alpha=alpha, theta=0.0, sign=1))
            else:
                sgn = int(rng.choice([-1, 1]))
                mag = sample_cos2(rng, th_c, th_w)
                specs.append(SourceSpec(edge=edge, alpha=alpha, theta=float(sgn * mag), sign=sgn))
    order = rng.permutation(len(specs))
    return [specs[int(i)] for i in order]


def quantum_fisher_matrix(
    edge: Optional[Tuple[int, int]],
    alpha: Sequence[float],
    theta: float,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Quantum Fisher Information Matrix J_Q(phi) = 4 * (d_psi^T d_psi) for real pure states."""
    p = 3 if edge is None else 4
    params = np.array([alpha[0], alpha[1], alpha[2]] + ([] if edge is None else [theta]), dtype=np.float64)
    d_psi = np.zeros((D, p), dtype=np.float64)
    for k in range(p):
        dp = np.zeros(p, dtype=np.float64)
        dp[k] = eps
        p_plus = params + dp
        p_minus = params - dp
        v_plus = exact_statevector(edge, p_plus[:3], 0.0 if edge is None else p_plus[3])
        v_minus = exact_statevector(edge, p_minus[:3], 0.0 if edge is None else p_minus[3])
        d_psi[:, k] = (v_plus - v_minus) / (2.0 * eps)
    jq = 4.0 * (d_psi.T @ d_psi)
    return jq, d_psi


def _cos2_cf(t: float) -> float:
    """Exact characteristic function of the centered cos^2(pi*x/(2W))/W law evaluated at t*W -> t."""
    if abs(t) < 1e-12:
        return 1.0
    pi2 = math.pi * math.pi
    return (pi2 * math.sin(t)) / (t * (pi2 - t * t))


def _tensor_little_endian(factors: Sequence[np.ndarray]) -> np.ndarray:
    """Little-endian Kronecker product: factors[0] on qubit 0 (LSB), factors[2] on qubit 2 (MSB)."""
    return np.kron(np.kron(factors[2], factors[1]), factors[0])


def compute_exact_projector_van_trees(
    n_total: int = N_TOTAL_USES,
    weak: bool = False,
) -> Dict[str, float]:
    """Exact analytical (zero-MC) finite-sample projector Van Trees infidelity lower bound.

    Follows Astra's exact proof (NOTE_FOR_ANTIGRAVITY_PHASE12B_ASTRA.md / yz_vt.py):
      Let g = vec(|psi><psi|) in Hilbert-Schmidt coordinates so that for any pure estimate,
      exact infidelity is 1 - |<psi_hat|psi>|^2 = (1/2) ||g_hat - g||^2 (sign-invariant!).
      With D = E_pi[partial g] and A = N E_pi[J_Q] + I_pi, integration by parts and
      Cauchy-Schwarz on arbitrary joint measurements of N fixed copies prove:
          E_pi[ 1 - |<psi_hat|psi>|^2 ] >= (1/2) Tr(D^T D A^{-1})
      valid for ALL biased or unbiased estimators and arbitrary joint-copy POVMs!
    """
    wa = ALPHA_HALF
    wt = THETA_WEAK_HALF if weak else THETA_STRONG_HALF
    ca = _cos2_cf(wa)
    ct = _cos2_cf(2.0 * wt)

    I2 = np.eye(2, dtype=np.float64)
    X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    Y2 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)  # real -i * sigma_y
    Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)

    M = [0.5 * (I2 + ca * (math.cos(mu) * Z2 + math.sin(mu) * X2)) for mu in ALPHA_CENTER]
    dM = [0.5 * ca * (-math.sin(mu) * Z2 + math.cos(mu) * X2) for mu in ALPHA_CENTER]
    P = _tensor_little_endian(M)
    G = [_tensor_little_endian([dM[k] if k == l else M[k] for k in range(3)]) for l in range(3)]

    def _fdot(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sum(a * b))

    A = float(n_total) + (math.pi / wa) ** 2
    B = 4.0 * float(n_total) + (math.pi / wt) ** 2

    # Edge = None
    vt_none = sum(_fdot(g, g) for g in G) / (2.0 * A)
    local_none = 3.0 / (4.0 * A)

    # Coupled edges (0, 1) and (1, 2) separately (cross terms differ because mu_1 != mu_2!)
    vt_edges: Dict[Tuple[int, int], float] = {}
    local_edges: Dict[Tuple[int, int], float] = {}
    theta_mse_edges: Dict[Tuple[int, int], float] = {}

    for edge in ((0, 1), (1, 2)):
        i, j = edge
        R = _tensor_little_endian([Y2 if l == i else (Z2 if l == j else I2) for l in range(3)])
        D_cols = [0.5 * ((1.0 + ct) * g + (1.0 - ct) * (R @ g.T @ R.T)) for g in G]
        D_th = ct * (R @ P - P @ R)
        cross = 2.0 * ca * math.cos(float(ALPHA_CENTER[j]))
        H = float(n_total) * cross
        det = A * B - H * H
        assert det > 0.0
        Q_val = sum(_fdot(D_cols[l], D_cols[l]) for l in range(3) if l != i) / A
        Q_val += (
            B * _fdot(D_cols[i], D_cols[i])
            + A * _fdot(D_th, D_th)
            - 2.0 * H * _fdot(D_cols[i], D_th)
        ) / det
        vt_edges[edge] = 0.5 * Q_val
        local_edges[edge] = 0.25 * (2.0 / A + (B + 4.0 * A - 2.0 * H * cross) / det)
        theta_mse_edges[edge] = A / det

    vt_suite = (vt_none + vt_edges[(0, 1)] + vt_edges[(1, 2)]) / 3.0
    local_suite = (local_none + local_edges[(0, 1)] + local_edges[(1, 2)]) / 3.0

    return {
        "N_total": int(n_total),
        "nonparam_7d_reference": float(7.0 / (4.0 * n_total)),
        "nonparam_7d_limit": float(7.0 / (4.0 * n_total)),  # backward-compatible alias (local 7D ref only)
        "van_trees_projector_none": float(vt_none),
        "van_trees_projector_edge01": float(vt_edges[(0, 1)]),
        "van_trees_projector_edge12": float(vt_edges[(1, 2)]),
        "van_trees_projector_suite_avg": float(vt_suite),
        "van_trees_state_suite_avg": float(vt_suite),  # primary exact finite-sample lower bound!
        "van_trees_state_null_3p": float(vt_none),
        "van_trees_state_coupled_4p": float(0.5 * (vt_edges[(0, 1)] + vt_edges[(1, 2)])),
        "local_quadratic_heuristic_suite": float(local_suite),
        "van_trees_theta_mse_edge01": float(theta_mse_edges[(0, 1)]),
        "van_trees_theta_mse_edge12": float(theta_mse_edges[(1, 2)]),
        "van_trees_theta_mse_coupled": float(0.5 * (theta_mse_edges[(0, 1)] + theta_mse_edges[(1, 2)])),
    }


def compute_van_trees_bounds(
    n_total: int = N_TOTAL_USES,
    weak: bool = False,
    n_mc: int = 0,
    seed: int = 2027,
) -> Dict[str, float]:
    """Exact finite-sample projector Van Trees lower bounds (analytical, zero Monte Carlo)."""
    del n_mc, seed  # exact closed-form analytical computation (verified against mpmath.iv 40-digit!)
    return compute_exact_projector_van_trees(n_total=n_total, weak=weak)


# ---------------------------------------------------------------------------
# Stage 1: Exact-Information-Volume / BIC Structure Learner From Z-Basis Counts
# ---------------------------------------------------------------------------

def fit_structure_from_counts(
    counts: np.ndarray,
    fit_visibility: bool = True,
    bic_scale: float = 1.0,
) -> Dict[str, Any]:
    """Fit M_none (3p), M_01 (4p), M_12 (4p) to 8 computational-basis counts and pick by BIC.

    Including scalar depolarization visibility F1 in [0.70, 1.0] ensures hardware readout
    and 4-CZ noise shrinks probabilities isotropically without hallucinating false couplings.
    """
    cnt = np.asarray(counts, dtype=np.float64)
    n_shots = float(cnt.sum())
    assert n_shots > 0 and cnt.shape == (D,)

    probs = np.clip(cnt / n_shots, 1e-9, 1.0)
    a_init = np.zeros(3, dtype=np.float64)
    for q in range(3):
        p1 = sum(probs[idx] for idx in range(D) if (idx >> q) & 1)
        p1 = min(max(p1, 1e-4), 1.0 - 1e-4)
        a_init[q] = 2.0 * math.asin(math.sqrt(p1))

    candidates: Dict[str, Dict[str, Any]] = {}

    for edge in EDGES:
        ename = edge_name(edge)
        k_struct = 3 if edge is None else 4

        def nll(x: np.ndarray) -> float:
            a = x[:3]
            th = 0.0 if edge is None else float(x[3])
            vis = float(x[-1]) if fit_visibility else 1.0
            psi = exact_statevector(edge, a, th)
            p_ideal = psi * psi
            p_obs = vis * p_ideal + (1.0 - vis) / float(D)
            p_obs = np.clip(p_obs, 1e-12, 1.0)
            return float(-np.sum(cnt * np.log(p_obs)))

        bounds_a = [(0.15, 2.95)] * 3
        bounds_th = [] if edge is None else [(-0.75, 0.75)]
        bounds_v = [(0.70, 1.0)] if fit_visibility else []
        bounds = bounds_a + bounds_th + bounds_v

        starts = [0.0] if edge is None else [0.0, 0.22, -0.22]
        best_res = None
        for th0 in starts:
            x0_list = list(a_init) + ([] if edge is None else [th0]) + ([0.95] if fit_visibility else [])
            res = minimize(nll, np.array(x0_list, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        assert best_res is not None
        x_opt = best_res.x
        alpha_hat = tuple(float(v) for v in x_opt[:3])
        theta_hat = 0.0 if edge is None else float(x_opt[3])
        vis_hat = float(x_opt[-1]) if fit_visibility else 1.0
        bic = 2.0 * float(best_res.fun) + bic_scale * float(k_struct) * math.log(n_shots)
        candidates[ename] = {
            "edge": edge,
            "alpha": alpha_hat,
            "theta": theta_hat,
            "vis": vis_hat,
            "nll": float(best_res.fun),
            "k_params": k_struct,
            "bic": float(bic),
        }

    winner_name = min(candidates, key=lambda k: candidates[k]["bic"])
    win = candidates[winner_name]
    return {
        "edge": win["edge"],
        "edge_name": winner_name,
        "alpha": win["alpha"],
        "theta": win["theta"],
        "vis": win["vis"],
        "bic": win["bic"],
        "all_candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Stage 2: Balanced Self-Calibrated m=3 Misfit Decoding & Full-State Refinement
# ---------------------------------------------------------------------------

def solve_contrast_and_misfit(
    flat_probs: np.ndarray,
    bare_p0: float,
    m: int = 3,
    n_iter: int = 6,
) -> Tuple[np.ndarray, float]:
    """Self-calibrated readout of d_res in R^7 and contrast F from flat + bare runs."""
    fp = np.asarray(flat_probs, dtype=np.float64)
    fp = fp / max(fp.sum(), 1e-12)
    b0 = float(bare_p0)

    F = float(np.clip((b0 - 1.0 / D) / (1.0 - 1.0 / D), 0.35, 1.0))
    d_est = np.zeros(D - 1, dtype=np.float64)

    for _ in range(n_iter):
        q = (fp - (1.0 - F) / float(D)) / max(F, 0.25)
        q = np.clip(q, 1e-6, 1.0)
        q = q / q.sum()
        a = W_HAD @ np.sqrt(q)
        if a[0] < 0:
            a = -a
        s = float(np.linalg.norm(a[1:]))
        ph = math.atan2(s, max(float(a[0]), 1e-12))
        if s > 1e-12:
            d_est = (a[1:] / s) * math.sin(ph / float(m))
        else:
            d_est = np.zeros(D - 1, dtype=np.float64)
        cos2_mth = math.cos(ph) ** 2
        denom = cos2_mth - 1.0 / float(D)
        if denom > 0.15:
            F = float(np.clip((b0 - 1.0 / D) / denom, 0.35, 1.0))

    return d_est, F


def decode_balanced_stage2(
    counts_flat_plus: np.ndarray,
    counts_bare_plus: np.ndarray,
    counts_flat_minus: np.ndarray,
    counts_bare_minus: np.ndarray,
    m: int = 3,
) -> Dict[str, Any]:
    """Decode balanced source-fit exchanged Stage-2 counts across K parallel qubit sets.

    counts_* shape: (K_sets, 8) or (8,).
    Combines sets weighted by F^2, then takes d_balanced = (d_plus - d_minus) / 2.
    """
    def _ensure_2d(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        return a[None, :] if a.ndim == 1 else a

    fp_p = _ensure_2d(counts_flat_plus)
    bp_p = _ensure_2d(counts_bare_plus)
    fp_m = _ensure_2d(counts_flat_minus)
    bp_m = _ensure_2d(counts_bare_minus)

    def _combine_sign(flat_sets: np.ndarray, bare_sets: np.ndarray) -> Tuple[np.ndarray, float, List[float]]:
        n_sets = flat_sets.shape[0]
        F_list = []
        q_acc = np.zeros(D, dtype=np.float64)
        w_acc = 0.0
        for s_idx in range(n_sets):
            fp = flat_sets[s_idx] / max(flat_sets[s_idx].sum(), 1.0)
            b0 = float(bare_sets[s_idx, 0] / max(bare_sets[s_idx].sum(), 1.0))
            _, F_s = solve_contrast_and_misfit(fp, b0, m=m)
            F_list.append(F_s)
            q_s = (fp - (1.0 - F_s) / float(D)) / max(F_s, 0.25)
            q_acc += (F_s ** 2) * q_s
            w_acc += F_s ** 2
        q_avg = np.clip(q_acc / max(w_acc, 1e-12), 1e-6, 1.0)
        q_avg /= q_avg.sum()
        a = W_HAD @ np.sqrt(q_avg)
        if a[0] < 0:
            a = -a
        s_norm = float(np.linalg.norm(a[1:]))
        ph = math.atan2(s_norm, max(float(a[0]), 1e-12))
        d_out = (a[1:] / s_norm) * math.sin(ph / float(m)) if s_norm > 1e-12 else np.zeros(D - 1)
        return d_out, float(np.mean(F_list)), F_list

    d_plus, F_plus, F_plus_sets = _combine_sign(fp_p, bp_p)
    d_minus, F_minus, F_minus_sets = _combine_sign(fp_m, bp_m)
    d_bal = 0.5 * (d_plus - d_minus)
    return {
        "d_balanced": d_bal,
        "d_ordinary": d_plus,
        "d_swapped": -d_minus,
        "F_plus": F_plus,
        "F_minus": F_minus,
        "F_mean": 0.5 * (F_plus + F_minus),
        "F_plus_sets": F_plus_sets,
        "F_minus_sets": F_minus_sets,
    }


def reconstruct_and_project(
    V1_edge: Optional[Tuple[int, int]],
    V1_alpha: Sequence[float],
    V1_theta: float,
    d_res: np.ndarray,
    n_eff: float = 70_000.0,
) -> Dict[str, Any]:
    """Reconstruct full 8-dim statevector |psi_hat_2> from V1 and residual d_res,
    AND project onto the 3-structure family (M_none, M_01, M_12) by MDL.
    """
    V1_mat = exact_unitary_matrix(V1_edge, V1_alpha, V1_theta)
    d_res = np.asarray(d_res, dtype=np.float64)
    d_norm2 = float(np.dot(d_res, d_res))
    if d_norm2 >= 0.999:
        d_res = d_res * math.sqrt(0.999 / d_norm2)
        d_norm2 = 0.999
    vec_in_V = np.empty(D, dtype=np.float64)
    vec_in_V[0] = math.sqrt(1.0 - d_norm2)
    vec_in_V[1:] = d_res
    psi_raw = V1_mat @ vec_in_V
    psi_raw = psi_raw / max(float(np.linalg.norm(psi_raw)), 1e-12)
    if psi_raw[0] < 0:
        psi_raw = -psi_raw

    proj_cands: Dict[str, Dict[str, Any]] = {}
    for edge in EDGES:
        ename = edge_name(edge)
        k_struct = 3 if edge is None else 4

        def loss_fn(x: np.ndarray) -> float:
            psi_m = exact_statevector(edge, x[:3], 0.0 if edge is None else float(x[3]))
            ov = float(np.dot(psi_m, psi_raw))
            return 1.0 - ov * ov

        bounds = [(0.15, 2.95)] * 3 + ([] if edge is None else [(-0.75, 0.75)])
        starts = [0.0] if edge is None else [0.0, float(V1_theta) if V1_edge == edge else 0.15, -0.15]
        best = None
        for th0 in starts:
            x0 = np.array(list(V1_alpha) + ([] if edge is None else [th0]), dtype=np.float64)
            res = minimize(loss_fn, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        assert best is not None
        x_opt = best.x
        alpha_p = tuple(float(v) for v in x_opt[:3])
        theta_p = 0.0 if edge is None else float(x_opt[3])
        psi_p = exact_statevector(edge, alpha_p, theta_p)
        infid = float(best.fun)
        bic = 4.0 * float(n_eff) * infid + float(k_struct) * math.log(max(n_eff, 10.0))
        proj_cands[ename] = {
            "edge": edge,
            "alpha": alpha_p,
            "theta": theta_p,
            "psi": psi_p,
            "infidelity": infid,
            "bic": float(bic),
        }

    win_name = min(proj_cands, key=lambda k: proj_cands[k]["bic"])
    win = proj_cands[win_name]
    return {
        "psi_nonparam": psi_raw,
        "psi_projected": win["psi"],
        "edge": win["edge"],
        "edge_name": win_name,
        "alpha": win["alpha"],
        "theta": win["theta"],
    }


def state_squared_misfit(psi_hat: np.ndarray, psi_true: np.ndarray) -> float:
    """Exact state infidelity sin^2(theta) = 1 - <psi_hat|psi_true>^2."""
    ov = float(np.dot(psi_hat, psi_true)) / (
        max(float(np.linalg.norm(psi_hat)), 1e-12) * max(float(np.linalg.norm(psi_true)), 1e-12)
    )
    return float(max(0.0, 1.0 - ov * ov))


# ---------------------------------------------------------------------------
# Frozen Diagnostic Formulas & Predeclared Paired Sign-Test Evaluator (Astra #3 & #4)
# ---------------------------------------------------------------------------

def shared_shift_stat(residuals: np.ndarray) -> float:
    """Unbiased shared-shift statistic: ||R_bar||^2 - sum_j s_j^2 / n (can be negative)."""
    R = np.asarray(residuals, dtype=np.float64)
    n = len(R)
    mean_vec = R.mean(axis=0)
    if n <= 1:
        return float(mean_vec @ mean_vec)
    return float(mean_vec @ mean_vec - R.var(axis=0, ddof=1).sum() / float(n))


def zero_intercept_slope(estimates: np.ndarray, truths: np.ndarray) -> float:
    """Exact zero-intercept slope: sum_i d_hat_i^T d_i / sum_i ||d_i||^2."""
    A = np.asarray(estimates, dtype=np.float64)
    D_mat = np.asarray(truths, dtype=np.float64)
    denom = float(np.sum(D_mat * D_mat))
    return float(np.sum(A * D_mat) / denom) if denom > 1e-15 else 0.0


def exact_onesided_sign_pvalue(wins: int, n: int) -> float:
    """Exact one-sided P(Bin(n, 0.5) >= wins) for source-by-source paired sign test (ties = non-wins)."""
    return float(sum(math.comb(n, k) for k in range(wins, n + 1)) / (2 ** n))


def run_ideal_z30k_comparator(
    sources: Sequence[SourceSpec],
    n_shots: int = N_TOTAL_USES,
    seed: int = COMPARATOR_SEED,
) -> List[Dict[str, Any]]:
    """Predeclared independent ideal 30,000-shot Z-basis BIC separate-copy comparator."""
    rng = np.random.default_rng(seed)
    out = []
    for src in sources:
        psi_true = exact_statevector(src.edge, src.alpha, src.theta)
        cnt = rng.multinomial(n_shots, psi_true * psi_true)
        psi_emp = np.sqrt(np.maximum(cnt / float(n_shots), 0.0))
        fit = fit_structure_from_counts(cnt, fit_visibility=False)
        psi_proj = exact_statevector(fit["edge"], fit["alpha"], fit["theta"])
        out.append({
            "edge_name": fit["edge_name"],
            "edge_ok": fit["edge"] == src.edge,
            "err_nonparam": state_squared_misfit(psi_emp, psi_true),
            "err_projected": state_squared_misfit(psi_proj, psi_true),
        })
    return out


def evaluate_phase12b_diagnostics(
    sources: Sequence[SourceSpec],
    stage1_fits: Sequence[Dict[str, Any]],
    stage2_estimates: Sequence[Dict[str, Any]],
    bounds: Optional[Dict[str, float]] = None,
    comparator_seed: int = COMPARATOR_SEED,
) -> Dict[str, Any]:
    """Compute ALL frozen Phase 12B v3 metrics, stratum risks, bias diagnostics, and paired sign test."""
    from scipy.stats import t as t_dist

    n = len(sources)
    if bounds is None:
        bounds = compute_exact_projector_van_trees(n_total=N_TOTAL_USES, weak=False)

    z30k = run_ideal_z30k_comparator(sources, n_shots=N_TOTAL_USES, seed=comparator_seed)

    d_true_list, d_bal_list, d_ord_list, d_swp_list = [], [], [], []
    phys_err_list = []
    raw_losses, proj_losses, pilot_angles = [], [], []
    per_source_rows = []

    for idx, (src, s1, est, zc) in enumerate(zip(sources, stage1_fits, stage2_estimates, z30k)):
        U_mat = exact_unitary_matrix(src.edge, src.alpha, src.theta)
        psi_true = U_mat[:, 0]
        V1_edge = s1["edge"] if not isinstance(s1["edge"], str) else parse_edge_name(s1["edge"])
        V1_mat = exact_unitary_matrix(V1_edge, s1["alpha"], float(s1["theta"]))

        # True residual coordinates d_i = (V1^T U |0>)_{1:7}, sign-aligned so component 0 >= 0
        v_in_V = V1_mat.T @ psi_true
        if v_in_V[0] < 0.0:
            v_in_V = -v_in_V
        d_true = v_in_V[1:]
        pilot_ang = float(math.acos(min(1.0, max(-1.0, float(v_in_V[0])))))
        pilot_angles.append(pilot_ang)

        d_bal = np.asarray(est["d_balanced"], dtype=np.float64)
        d_ord = np.asarray(est["d_ordinary"], dtype=np.float64)
        d_swp = np.asarray(est["d_swapped"], dtype=np.float64)
        d_true_list.append(d_true)
        d_bal_list.append(d_bal)
        d_ord_list.append(d_ord)
        d_swp_list.append(d_swp)

        psi_raw = np.asarray(est["psi_nonparam"], dtype=np.float64)
        psi_proj = np.asarray(est["psi_projected"], dtype=np.float64)
        # Sign-align physical-basis estimate to true statevector
        if float(np.dot(psi_raw, psi_true)) < 0.0:
            psi_raw = -psi_raw
        phys_err_list.append(psi_raw - psi_true)

        loss_raw = state_squared_misfit(psi_raw, psi_true)
        loss_proj = state_squared_misfit(psi_proj, psi_true)
        raw_losses.append(loss_raw)
        proj_losses.append(loss_proj)

        ename_t = edge_name(src.edge)
        ename_s1 = edge_name(V1_edge)
        ename_s2 = str(est["edge_name"])
        per_source_rows.append({
            "index": idx + 1,
            "true_edge": ename_t,
            "stage1_edge": ename_s1,
            "stage2_edge": ename_s2,
            "stage1_ok": ename_s1 == ename_t,
            "stage2_ok": ename_s2 == ename_t,
            "F_mean": float(est["F_mean"]),
            "pilot_angle": pilot_ang,
            "over_sufficient_sign_safe": bool(3.0 * pilot_ang > SUFFICIENT_SIGN_SAFE_ANGLE),
            "err_nonparam": loss_raw,
            "err_projected": loss_proj,
            "z30k_err_projected": float(zc["err_projected"]),
            "beats_z30k_projected": bool(loss_proj < float(zc["err_projected"])),
        })

    D_arr = np.array(d_true_list, dtype=np.float64)
    E_bal = np.array(d_bal_list, dtype=np.float64)
    E_ord = np.array(d_ord_list, dtype=np.float64)
    E_swp = np.array(d_swp_list, dtype=np.float64)
    P_err = np.array(phys_err_list, dtype=np.float64)

    raw_arr = np.array(raw_losses, dtype=np.float64)
    proj_arr = np.array(proj_losses, dtype=np.float64)
    z30k_proj_arr = np.array([r["z30k_err_projected"] for r in per_source_rows], dtype=np.float64)

    tc = float(t_dist.ppf(0.95, df=n - 1)) if n > 1 else 0.0
    ub_raw = float(raw_arr.mean() + tc * raw_arr.std(ddof=1) / math.sqrt(n)) if n > 1 else float(raw_arr.mean())
    ub_proj = float(proj_arr.mean() + tc * proj_arr.std(ddof=1) / math.sqrt(n)) if n > 1 else float(proj_arr.mean())

    s1_correct = sum(1 for r in per_source_rows if r["stage1_ok"])
    s2_correct = sum(1 for r in per_source_rows if r["stage2_ok"])
    null_rows = [r for r in per_source_rows if r["true_edge"] == "none"]
    s1_null_fp = sum(1 for r in null_rows if r["stage1_edge"] != "none")
    s2_null_fp = sum(1 for r in null_rows if r["stage2_edge"] != "none")

    sh_bal = shared_shift_stat(E_bal - D_arr)
    sh_ord = shared_shift_stat(E_ord - D_arr)
    sh_swp = shared_shift_stat(E_swp - D_arr)
    slope_bal = zero_intercept_slope(E_bal, D_arr)
    sh_phys = shared_shift_stat(P_err)
    phys_bias_l2 = float(np.linalg.norm(P_err.mean(axis=0)))

    # Per-stratum means & medians
    strata: Dict[str, Dict[str, Any]] = {}
    for ename in ("none", "0-1", "1-2"):
        sub = [r for r in per_source_rows if r["true_edge"] == ename]
        if sub:
            sr = np.array([r["err_nonparam"] for r in sub], dtype=np.float64)
            sp = np.array([r["err_projected"] for r in sub], dtype=np.float64)
            strata[ename] = {
                "n": len(sub),
                "raw_mean": float(sr.mean()),
                "raw_median": float(np.median(sr)),
                "projected_mean": float(sp.mean()),
                "projected_median": float(np.median(sp)),
                "stage2_correct": sum(1 for r in sub if r["stage2_ok"]),
            }

    wins = sum(1 for r in per_source_rows if r["beats_z30k_projected"])
    sign_p = exact_onesided_sign_pvalue(wins, n)

    lim_7d = float(bounds["nonparam_7d_reference"])
    lim_vt = float(bounds["van_trees_projector_suite_avg"])

    return {
        "n_sources": n,
        "mean_contrast_F": float(np.mean([r["F_mean"] for r in per_source_rows])),
        "stage1_correct": s1_correct,
        "stage2_correct": s2_correct,
        "stage1_null_fp": s1_null_fp,
        "stage2_null_fp": s2_null_fp,
        "n_null": len(null_rows),
        "raw_7d": {
            "mean": float(raw_arr.mean()),
            "median": float(np.median(raw_arr)),
            "max": float(raw_arr.max()),
            "descriptive_t95_ub": ub_raw,
            "local_7d_reference": lim_7d,
            "below_7d_ref_descriptive": bool(ub_raw < lim_7d),
        },
        "projected": {
            "mean": float(proj_arr.mean()),
            "median": float(np.median(proj_arr)),
            "max": float(proj_arr.max()),
            "descriptive_t95_ub": ub_proj,
            "exact_projector_van_trees_bound": lim_vt,
            "below_van_trees_descriptive": bool(ub_proj < lim_vt),
        },
        "bias_diagnostics": {
            "fitted_basis_shared_shift_balanced": sh_bal,
            "fitted_basis_shared_shift_ordinary": sh_ord,
            "fitted_basis_shared_shift_swapped": sh_swp,
            "fitted_basis_zero_intercept_slope": slope_bal,
            "physical_basis_shared_shift": sh_phys,
            "physical_basis_mean_bias_l2": phys_bias_l2,
            "passes_bias_hygiene": bool((sh_bal < 4.5e-6) and (0.95 <= slope_bal <= 1.05)),
        },
        "paired_sign_test_vs_ideal_z30k": {
            "comparator_seed": int(comparator_seed),
            "z30k_projected_mean": float(z30k_proj_arr.mean()),
            "q2b_wins": int(wins),
            "n_trials": int(n),
            "onesided_exact_p": sign_p,
            "passes_predeclared_17_of_24": bool(wins >= 17),
        },
        "pilot_residual_angles": {
            "max_pilot_angle": float(max(pilot_angles)),
            "sufficient_sign_safe_limit_angle": float(SUFFICIENT_SIGN_SAFE_ANGLE / 3.0),
            "sources_over_sufficient_threshold": [
                r["index"] for r in per_source_rows if r["over_sufficient_sign_safe"]
            ],
        },
        "strata": strata,
        "per_source": per_source_rows,
    }


# ---------------------------------------------------------------------------
# Qiskit Symbolic Two-Slot Circuit Builders & Parallel 4-Set Packing (Astra #2!)
# ---------------------------------------------------------------------------

def build_symbolic_two_slot_source(u_params=None):
    """ONE uniform symbolic source template U_sym(u[0..4]) containing BOTH edge slots (0,1) & (1,2).

    MUST be transpiled symbolically BEFORE binding unused angles to 0.0!
    Exact CZ count after compiling on linear 0-1-2: 4 CZ for EVERY source class (Null, 0-1, 1-2).
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    if u_params is None:
        u_params = ParameterVector("u", 5)
    c = QuantumCircuit(Q)
    for q in range(Q):
        c.ry(u_params[q], q)
    # Slot 0: edge (0, 1) -> exp(-i * u[3] * Y_0 Z_1)
    c.cx(1, 0)
    c.ry(2.0 * u_params[3], 0)
    c.cx(1, 0)
    # Slot 1: edge (1, 2) -> exp(-i * u[4] * Y_1 Z_2)
    c.cx(2, 1)
    c.ry(2.0 * u_params[4], 1)
    c.cx(2, 1)
    return c, u_params


def build_symbolic_fit_circuit(edge: Optional[Tuple[int, int]], v_params=None):
    """Symbolic adaptive fit circuit V_sym(edge, v) for Stage 2 (0 CZ if None, 2 CZ if edge)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    n_p = 3 if edge is None else 4
    if v_params is None:
        v_params = ParameterVector("v", n_p)
    c = QuantumCircuit(Q)
    for q in range(Q):
        c.ry(v_params[q], q)
    if edge is not None:
        i, j = edge
        c.cx(j, i)
        c.ry(2.0 * v_params[3], i)
        c.cx(j, i)
    return c, v_params


def source_param_binding(src: SourceSpec, u_params) -> Dict[Any, float]:
    """Bind a SourceSpec into the 5 symbolic parameters of U_sym (dormant slots -> 0.0)."""
    return {
        u_params[0]: float(src.alpha[0]),
        u_params[1]: float(src.alpha[1]),
        u_params[2]: float(src.alpha[2]),
        u_params[3]: float(src.theta if src.edge == (0, 1) else 0.0),
        u_params[4]: float(src.theta if src.edge == (1, 2) else 0.0),
    }


def fit_param_binding(
    edge: Optional[Tuple[int, int]],
    alpha: Sequence[float],
    theta: float,
    v_params,
) -> Dict[Any, float]:
    """Bind Stage-1 fit parameters into V_sym."""
    b = {
        v_params[0]: float(alpha[0]),
        v_params[1]: float(alpha[1]),
        v_params[2]: float(alpha[2]),
    }
    if edge is not None:
        b[v_params[3]] = float(theta)
    return b


def build_qiskit_source_circuit(
    edge: Optional[Tuple[int, int]],
    alpha: Sequence[float],
    theta: float,
    uniform_template: bool = True,
):
    """Build concrete 3-qubit circuit U(edge, alpha, theta) for Statevector/unit testing.

    NOTE: For ALL compiled/hardware runs, use compile_symbolic_3q_templates() so zero angles
    are bound ONLY AFTER transpilation (strict source blindness!).
    """
    from qiskit import QuantumCircuit

    c = QuantumCircuit(Q)
    for q in range(Q):
        c.ry(float(alpha[q]), q)
    if uniform_template:
        th01 = float(theta) if edge == (0, 1) else 0.0
        th12 = float(theta) if edge == (1, 2) else 0.0
        c.cx(1, 0)
        c.ry(2.0 * th01, 0)
        c.cx(1, 0)
        c.cx(2, 1)
        c.ry(2.0 * th12, 1)
        c.cx(2, 1)
    elif edge is not None:
        i, j = edge
        c.cx(j, i)
        c.ry(2.0 * float(theta), i)
        c.cx(j, i)
    return c


def build_qiskit_flip0():
    """3-qubit reflection S flipping sign of |000> only."""
    from qiskit import QuantumCircuit

    c = QuantumCircuit(Q)
    c.x(range(Q))
    c.h(2)
    c.ccx(0, 1, 2)
    c.h(2)
    c.x(range(Q))
    return c


def build_qiskit_magnifier_circuit(
    U_circ,
    V_circ,
    m: int = 3,
    flat: bool = True,
    swapped: bool = False,
    measure: bool = True,
    strict_barriers: bool = True,
):
    """Build m-call balanced misfit magnifier with STRICT black-box oracle barriers."""
    from qiskit import QuantumCircuit

    assert m >= 1 and m % 2 == 1
    A, B = (V_circ, U_circ) if swapped else (U_circ, V_circ)
    S = build_qiskit_flip0()
    c = QuantumCircuit(Q)

    def _add(sub):
        c.compose(sub, inplace=True)
        if strict_barriers:
            c.barrier()

    _add(A)
    for _ in range((m - 1) // 2):
        _add(B.inverse())
        _add(S)
        _add(B)
        _add(A.inverse())
        _add(S)
        _add(A)
    _add(B.inverse())
    if flat:
        c.h(range(Q))
    if measure:
        c.measure_all()
    return c


def compile_symbolic_3q_templates(seed_transpiler: int = 0) -> Dict[str, Any]:
    """Compile ALL symbolic 3-qubit templates ONCE on linear 0-1-2 BEFORE binding any zeros.

    Guarantees & asserts:
      - initial_index_layout == [0, 1, 2] and final_index_layout == [0, 1, 2] for every template
      - Stage 1 (U_sym): exact 4 CZ (identical topology for Null, 0-1, 1-2!)
      - Stage 2 (V_none): exact 32 CZ across all 4 forms (flat+, bare+, flat-, bare-)
      - Stage 2 (V_01, V_12): exact 38 CZ across all 4 forms
      - Scout (echo3 = Stage-2 V_01 bare+ with U = V = public source): exact 38 CZ!
    """
    from qiskit import transpile
    from qiskit.circuit import ParameterVector
    from qiskit.transpiler import CouplingMap

    cm = CouplingMap([[0, 1], [1, 0], [1, 2], [2, 1]])

    def _compile_native(qc, expected_cz: int):
        t = transpile(
            qc,
            coupling_map=cm,
            basis_gates=["cz", "rz", "sx", "x"],
            initial_layout=[0, 1, 2],
            optimization_level=3,
            seed_transpiler=seed_transpiler,
        )
        assert t.layout.initial_index_layout() == [0, 1, 2], f"Layout drift: {t.layout.initial_index_layout()}"
        assert t.layout.final_index_layout() == [0, 1, 2], f"Final layout drift: {t.layout.final_index_layout()}"
        n_cz = int(t.count_ops().get("cz", 0))
        assert n_cz == expected_cz, f"Expected {expected_cz} CZ, got {n_cz}"
        return t

    u_params = ParameterVector("u", 5)
    U_sym, _ = build_symbolic_two_slot_source(u_params)
    s1_raw = U_sym.copy()
    s1_raw.measure_all()
    stage1 = _compile_native(s1_raw, expected_cz=4)

    v_params_by_edge: Dict[Optional[Tuple[int, int]], Any] = {}
    stage2: Dict[Optional[Tuple[int, int]], Dict[str, Any]] = {}
    for edge in EDGES:
        v_p = ParameterVector("v", 3 if edge is None else 4)
        v_params_by_edge[edge] = v_p
        V_sym, _ = build_symbolic_fit_circuit(edge, v_p)
        exp_cz = 32 if edge is None else 38
        forms: Dict[str, Any] = {}
        for kind, flat, swapped in [
            ("flat+", True, False),
            ("bare+", False, False),
            ("flat-", True, True),
            ("bare-", False, True),
        ]:
            raw = build_qiskit_magnifier_circuit(
                U_sym, V_sym, m=3, flat=flat, swapped=swapped, measure=True, strict_barriers=True
            )
            forms[kind] = _compile_native(raw, expected_cz=exp_cz)
        stage2[edge] = forms

    return {
        "u_params": u_params,
        "v_params": v_params_by_edge,
        "stage1": stage1,
        "stage2": stage2,
        "scout_echo3": stage2[PUBLIC_SCOUT_EDGE]["bare+"],  # exact 38-CZ echo when U == V!
    }


def place_parallel_sets(
    generic_3q_circ,
    sets: Sequence[Sequence[int]],
    num_qubits: int,
    valid_cz_pairs: Optional[set] = None,
):
    """Place identical copies of a compiled symbolic 3-qubit circuit on parallel disjoint lines.

    Bits 3*s, 3*s+1, 3*s+2 of classical register 'meas' hold qubits (0, 1, 2) of set s.
    All parallel copies share the exact same symbolic ParameterVector(s) so one PUB binds all sets!
    """
    from qiskit import ClassicalRegister, QuantumCircuit

    ix = lambda bit: generic_3q_circ.find_bit(bit).index
    c = QuantumCircuit(num_qubits)
    c.add_register(ClassicalRegister(3 * len(sets), "meas"))
    body = [inst for inst in generic_3q_circ.data if inst.operation.name != "measure"]

    for inst in body:
        for s in sets:
            q = [int(s[ix(bit)]) for bit in inst.qubits]
            if inst.operation.name == "cz" and valid_cz_pairs is not None and tuple(q) not in valid_cz_pairs:
                q = q[::-1]
            c.append(inst.operation, q)

    while c.data and c.data[-1].operation.name == "barrier":
        c.data.pop()

    for inst in generic_3q_circ.data:
        if inst.operation.name == "measure":
            q_local = ix(inst.qubits[0])
            c_local = ix(inst.clbits[0])
            for s_idx, s in enumerate(sets):
                c.measure(int(s[q_local]), 3 * s_idx + c_local)

    exp_cz = len(sets) * int(generic_3q_circ.count_ops().get("cz", 0))
    got_cz = int(c.count_ops().get("cz", 0))
    assert got_cz == exp_cz, f"Parallel CZ mismatch: got {got_cz}, expected {exp_cz}"
    return c


def split_parallel_counts(counts: Dict[str, int], n_sets: int) -> np.ndarray:
    """Unscramble parallel 3*n_sets bitstring counts into shape (n_sets, 8) little-endian counts."""
    out = np.zeros((n_sets, D), dtype=np.int64)
    for bitstr, cnt in counts.items():
        val = int(bitstr.replace(" ", ""), 2)
        for s_idx in range(n_sets):
            out[s_idx, (val >> (3 * s_idx)) & 7] += int(cnt)
    return out


def pack_param_matrix(circuit, bindings_list: Sequence[Dict[Any, float]]) -> np.ndarray:
    """Pack a list of parameter-binding dicts into a (B, P) matrix matching list(circuit.parameters)."""
    params = list(circuit.parameters)
    return np.array([[float(b[p]) for p in params] for b in bindings_list], dtype=np.float64)
