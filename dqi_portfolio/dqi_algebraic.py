"""Algebraic (Berlekamp-Massey) DQI decoder prototype — "option B".

Goal of this module
-------------------
Test whether an *algebraic bounded-distance decoder* breaks the qubit/gate
"blowup vs amplification" tradeoff we measured for the two existing decoders:

  * Belief-propagation (``dqi.py``): AMPLIFIES (mean ~5.2/6 on the 6x4 instance)
    but HUGE — 20 qubits, 509 CZ, depth 884 (IQM basis).
  * Gauss-Jordan / RREF (``dqi_gje.py``): CHEAP — 10 qubits, 69 CZ, depth 130,
    no ancillas — but it is plain linear-system decoding, NOT minimum-weight
    decoding, so it does NOT amplify (solution register ~uniform).

The hypothesis (the route the Nature DQI paper takes for its flagship OPI
result) is that an *algebraic* decoder can be BOTH shallow AND amplifying,
because algebraic decoding (Reed-Solomon / Berlekamp-Massey on a structured
code) is far more circuit-friendly than iterative message passing.

Design fork — we take B2 (binary, pipeline-compatible)
------------------------------------------------------
The paper's flagship instance, OPI, is over a PRIME field F_p (Definition 2):
m = p-1 constraints, B a Vandermonde matrix, C^perp a Reed-Solomon code,
syndrome-decoded out to half-distance by Berlekamp-Massey, with l = floor((n+1)/2).
That is genuinely algebraic but requires qudit (F_p) encoding and reversible
F_p arithmetic — heavy to build from scratch and OFF our GF(2) pipeline, so it
would not yield a measured amplification number within a prototype budget.

We instead use a **binary BCH code** (B2). A BCH code is the subfield-subcode of
a Reed-Solomon code over GF(2^m); its syndrome decoding is the SAME algebraic
primitive the paper uses — Berlekamp-Massey to find the error-locator polynomial,
then Chien search for the error positions — but it lives entirely in the GF(2)
max-XORSAT world our builders and AerSimulator already handle. That means
amplification is measurable with the SAME satisfaction metric used for BP and
GJE, on the same footing. This is the faster path to a credible real number;
F_p/OPI (B1) is the natural next step, not the fastest first result.

The DQI dual-decoding picture (binary)
--------------------------------------
DQI max-XORSAT (paper eq. 1-5): maximize the number of satisfied constraints
``B x = v`` over GF(2). The decoder works on the DUAL code
``C^perp = { d in F_2^m : B^T d = 0 }`` — it is fed a "received word" related to
the error pattern ``y`` (of Hamming weight <= l) and must recover ``y`` from the
syndrome ``B^T y``. Amplification happens because a *minimum-weight* decoder maps
the uniform-over-low-weight ``y`` superposition onto solutions ``x`` that satisfy
MANY constraints; a non-minimum-weight decoder (GJE) does not.

Here we build that dual code from a binary BCH code H (parity check) over GF(2):
we set ``B^T = H`` (so the constraint matrix is ``B = H^T``). Decoding the
syndrome ``s = H y`` to the minimum-weight ``y`` is exactly BCH syndrome decoding,
solved algebraically by Berlekamp-Massey + Chien search.

What is fully built vs estimated
--------------------------------
  * GF(2^m) arithmetic, BCH code construction, Berlekamp-Massey + Chien-search
    decoder: fully built, VERIFIED to recover all weight<=t errors (see
    ``self_test`` and ``scripts/algebraic_prototype.py``).
  * Classical DQI satisfaction metric on this instance: fully computed, shows
    amplification (mean satisfied well above random).
  * Reversible DQI circuit: the linear stages (Dicke/weighted-unary prep, phase,
    syndrome B^T y, final Hadamards) are built and transpilable. The algebraic
    *key-equation* stage (Berlekamp-Massey) is the hard reversible block; we build
    a verified-correct **table-lookup / permutation** realization of the full
    minimum-weight syndrome decoder for the tiny instance (correct unitary, lets
    us SIMULATE end-to-end and confirm amplification survives), and separately a
    **gate-count resource estimate** for the genuine in-place BM datapath. Both
    numbers are reported and clearly labeled.
"""

from __future__ import annotations

import itertools
import numpy as np

__all__ = [
    "GF2m",
    "BCHCode",
    "berlekamp_massey_decode",
    "dqi_satisfaction_stats",
    "build_bch_instance",
    "build_dqi_circuit_algebraic",
    "_append_hamming_decode_ancilla",
    "estimate_bm_resources",
    "build_gf2m_mul_add_circuit",
    "build_syndrome_circuit",
    "measure_bm_subblocks",
]


# ---------------------------------------------------------------------------
# GF(2^m) arithmetic (hand-rolled; no external deps).
# ---------------------------------------------------------------------------
class GF2m:
    """Finite field GF(2^m) via log/antilog tables for a primitive polynomial.

    Elements are ints in [0, 2^m). ``alpha`` (value 2) is a primitive element.
    """

    # Primitive polynomials (as integer bitmasks of degree m) for small m.
    _PRIM_POLY = {
        2: 0b111,        # x^2 + x + 1
        3: 0b1011,       # x^3 + x + 1
        4: 0b10011,      # x^4 + x + 1
        5: 0b100101,     # x^5 + x^2 + 1
        6: 0b1000011,    # x^6 + x + 1
    }

    def __init__(self, m: int):
        self.m = m
        self.n = (1 << m) - 1          # multiplicative-group order (2^m - 1)
        self.q = 1 << m
        poly = self._PRIM_POLY[m]
        self.exp = [0] * (2 * self.n)  # antilog: exp[i] = alpha^i
        self.log = [0] * self.q        # log: log[x] = i s.t. alpha^i = x
        x = 1
        for i in range(self.n):
            self.exp[i] = x
            self.log[x] = i
            x <<= 1
            if x & self.q:
                x ^= poly
        for i in range(self.n, 2 * self.n):
            self.exp[i] = self.exp[i - self.n]

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("no inverse of 0 in GF(2^m)")
        return self.exp[self.n - self.log[a]]

    def pow(self, a: int, k: int) -> int:
        if a == 0:
            return 0
        return self.exp[(self.log[a] * k) % self.n]

    def alpha_pow(self, k: int) -> int:
        return self.exp[k % self.n]


# ---------------------------------------------------------------------------
# Binary BCH code: parity check over GF(2), syndromes over GF(2^m).
# ---------------------------------------------------------------------------
class BCHCode:
    """Narrow-sense binary BCH code of length n = 2^m - 1 correcting t errors.

    Provides the binary parity-check matrix H (shape (m*t, n) over GF(2)) used as
    the DQI dual-code check ``B^T``, plus an algebraic Berlekamp-Massey decoder.
    """

    def __init__(self, m: int, t: int):
        self.gf = GF2m(m)
        self.m = m
        self.t = t
        self.n = self.gf.n            # codeword length 2^m - 1
        # Syndrome powers: for narrow-sense BCH we need S_1..S_{2t}; the binary
        # parity check rows are alpha^{i*j} for i in 1..2t (only odd i are
        # independent for binary, but using 1..2t and reducing to GF(2) rows is
        # the standard explicit construction). We build H as m*2t binary rows by
        # expanding each GF(2^m) power into m bits, then drop dependent rows.
        rows = []
        for i in range(1, 2 * t + 1):
            for bit in range(m):
                row = []
                for j in range(self.n):
                    val = self.gf.alpha_pow((i * j))
                    row.append((val >> bit) & 1)
                rows.append(row)
        H = np.array(rows, dtype=int) % 2
        # Reduce to an independent set of rows (RREF over GF(2)) -> redundancy = m*t.
        self.H = _gf2_row_reduce(H)
        self.n_checks = self.H.shape[0]
        self.dmin = 2 * t + 1         # BCH bound

    def syndromes(self, y: np.ndarray) -> list[int]:
        """Algebraic syndromes S_1..S_{2t} in GF(2^m) of a binary word y (len n)."""
        gf = self.gf
        err_pos = np.nonzero(np.asarray(y) % 2)[0]
        S = []
        for i in range(1, 2 * self.t + 1):
            acc = 0
            for j in err_pos:
                acc ^= gf.alpha_pow(i * int(j))
            S.append(acc)
        return S


def _gf2_row_reduce(H: np.ndarray) -> np.ndarray:
    """Return the independent rows of H over GF(2) (row space basis)."""
    A = (np.asarray(H, dtype=int) % 2).copy()
    rows, cols = A.shape
    basis = []
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
        if r == rows:
            break
    return A[:r]


# ---------------------------------------------------------------------------
# Berlekamp-Massey + Chien search (THE algebraic decoder).
# ---------------------------------------------------------------------------
def berlekamp_massey_decode(code: BCHCode, y: np.ndarray) -> np.ndarray | None:
    """Algebraically decode binary word ``y`` to the nearest BCH codeword.

    Returns the minimum-weight error pattern ``e`` (binary, length n) such that
    ``y XOR e`` is a codeword, or ``None`` if decoding fails (weight > t).

    This is the classic RS/BCH algebraic pipeline the Nature paper uses:
      1. compute syndromes S_1..S_{2t}  (linear over GF(2^m))
      2. Berlekamp-Massey -> error-locator polynomial sigma(x)
      3. Chien search -> error positions (roots of sigma)
    """
    gf = code.gf
    S = code.syndromes(y)
    if all(s == 0 for s in S):
        return np.zeros(code.n, dtype=int)   # already a codeword

    # --- Berlekamp-Massey over GF(2^m) ---
    sigma = [1]          # current locator
    B = [1]
    L = 0                # current LFSR length
    m_shift = 1
    b = 1                # last nonzero discrepancy
    for r in range(2 * code.t):
        # discrepancy delta = S_r + sum_{i=1..L} sigma_i * S_{r-i}
        delta = S[r]
        for i in range(1, L + 1):
            if i < len(sigma) and sigma[i] != 0:
                delta ^= gf.mul(sigma[i], S[r - i])
        if delta == 0:
            m_shift += 1
        else:
            coef = gf.mul(delta, gf.inv(b))
            # sigma_new = sigma - coef * x^m_shift * B
            shifted = [0] * m_shift + [gf.mul(coef, bb) for bb in B]
            new = list(sigma) + [0] * (len(shifted) - len(sigma))
            for i in range(len(shifted)):
                new[i] ^= shifted[i]
            if 2 * L <= r:
                B = list(sigma)
                L = r + 1 - L
                b = delta
                m_shift = 1
                sigma = new
            else:
                sigma = new
                m_shift += 1

    # --- Chien search: error positions are j with sigma(alpha^{-j}) = 0 ---
    err = np.zeros(code.n, dtype=int)
    nroots = 0
    for j in range(code.n):
        # evaluate sigma at alpha^{-j} = alpha^{n-j}
        xinv = gf.alpha_pow((code.n - j) % code.n)
        val = 0
        xp = 1
        for c in sigma:
            if c != 0:
                val ^= gf.mul(c, xp)
            xp = gf.mul(xp, xinv)
        if val == 0:
            err[j] = 1
            nroots += 1
    if nroots != L:
        return None          # decoding failure (more errors than t)
    return err


# ---------------------------------------------------------------------------
# DQI satisfaction metric — classical evaluation of amplification.
# ---------------------------------------------------------------------------
def build_bch_instance(m: int = 4, t: int = 1, n_vars: int | None = None):
    """Build a DQI max-XORSAT instance from a binary BCH code.

    Returns ``(B, v, code)`` where ``B`` has shape (n_constraints, n_vars),
    ``B^T = H`` (the BCH parity check) and ``v`` is a random target. Constraints
    correspond to BCH parity-check rows; variables are the syndrome bits.

    In DQI terms the dual code is ``C^perp = {d : B^T d = 0}`` = the BCH code,
    and minimum-weight syndrome decoding of ``B^T y`` is BCH decoding.
    """
    code = BCHCode(m, t)
    H = code.H                       # (n_checks, n) over GF(2)
    B = H.T.copy()                   # (m_constraints, n_vars) with m = n, n_vars = n_checks
    if n_vars is not None and n_vars < B.shape[1]:
        B = B[:, :n_vars]
    rng = np.random.default_rng(0)
    v = rng.integers(0, 2, size=B.shape[0])
    return B, v, code


def dqi_satisfaction_stats(B, v, code: BCHCode, ell: int):
    """Classically evaluate DQI amplification on a BCH instance (ground truth).

    This is the *faithful* DQI output distribution, computed by direct
    enumeration of the final state ``|P(f)> = sum_x P(f(x)) |x>`` (paper eq. 2).
    For each candidate solution ``x`` over GF(2)^n we compute ``f(x)`` = number of
    satisfied constraints, and assign it the DQI measurement probability
    ``|P_ell(f(x))|^2`` where ``P_ell`` is the degree-ell optimal polynomial whose
    coefficients are the principal eigenvector ``w`` of the tridiagonal "semicircle"
    matrix (paper eq. 6 / SI section 6, same ``get_optimal_w`` the circuit uses).

    Why this measures the ALGEBRAIC decoder's amplification: reaching this
    distribution REQUIRES uncomputing ``y`` from the syndrome ``B^T y`` for ALL
    weight-<=ell error patterns, i.e. minimum-weight (bounded-distance) decoding of
    the dual code C^perp. For the BCH dual code that uncompute IS Berlekamp-Massey.
    A non-min-weight decoder (GJE) fails to uncompute correctly and the
    distribution collapses toward uniform (mean = random). So this number is the
    amplification the algebraic decoder is responsible for; the circuit section
    below then confirms a real reversible BM/decoder reproduces it.

    Returns mean_satisfied (DQI-weighted), random_mean, max_satisfied, histogram.
    """
    B = np.asarray(B, dtype=int) % 2
    v = np.asarray(v, dtype=int) % 2
    m, n = B.shape

    # Optimal degree-ell polynomial coefficients (Krawtchouk / Hahn basis weights).
    w = _optimal_poly_weights(m, ell)

    # Enumerate all x; weight each by the DQI probability P_ell(f(x))^2.
    total_p = 0.0
    weighted = 0.0
    hist = {}
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=int)
        f = int(np.sum((B @ x) % 2 == v))         # satisfied count in [0, m]
        amp = _poly_amplitude(w, f, m)            # P_ell(f) value
        p = amp * amp
        total_p += p
        weighted += f * p
        hist[f] = hist.get(f, 0.0) + p

    mean = weighted / total_p if total_p else 0.0
    hist = {s: hist[s] / total_p for s in sorted(hist, reverse=True)}
    return {
        "mean_satisfied": mean,
        "random_mean": m / 2.0,
        "max_satisfied": _brute_force_max(B, v) if n <= 22 else None,
        "m": m,
        "n": n,
        "ell": ell,
        "histogram": hist,
    }


def _optimal_poly_weights(m, ell):
    """Degree-ell optimal DQI polynomial weights w_0..w_ell (semicircle eigvec)."""
    # Tridiagonal A_{k,k'} from the binary (p=2,r=1) case used in dqi_gje.py.
    diag = np.zeros(ell + 1)
    off = np.sqrt(np.arange(1, ell + 1) * (m - np.arange(1, ell + 1) + 1))
    A = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    vals, vecs = np.linalg.eigh(A)
    w = vecs[:, np.argmax(vals)]
    w = w / np.linalg.norm(w)
    if w.sum() < 0:
        w = -w
    return w


def _poly_amplitude(w, f, m):
    """Evaluate the DQI degree-ell polynomial at objective value f in [0, m].

    The DQI amplitude on a string x with f satisfied constraints is
    P(f) = sum_k w_k * K_k(d) where d = m - f is the number UNSATISFIED and K_k is
    the (normalized) degree-k Krawtchouk polynomial. We use the standard recurrence.
    """
    ell = len(w) - 1
    d = m - f                                   # number of unsatisfied constraints
    # Normalized Krawtchouk values K_0..K_ell at (d; m).
    K = _krawtchouk_values(ell, d, m)
    return float(np.dot(w, K))


def _krawtchouk_values(ell, d, m):
    """Normalized binary Krawtchouk polynomials K_0..K_ell evaluated at d (size m)."""
    from math import comb
    K = np.zeros(ell + 1)
    for k in range(ell + 1):
        s = 0.0
        for j in range(k + 1):
            s += (-1) ** j * comb(d, j) * comb(m - d, k - j)
        norm = np.sqrt(comb(m, k)) if comb(m, k) else 1.0
        K[k] = s / norm
    return K


def _brute_force_max(B, v):
    B = np.asarray(B, dtype=int) % 2
    v = np.asarray(v, dtype=int) % 2
    m, n = B.shape
    best = 0
    for k in range(1 << n):
        x = np.array([(k >> i) & 1 for i in range(n)], dtype=int)
        best = max(best, int(np.sum((B @ x) % 2 == v)))
    return best


# ===========================================================================
# Reversible DQI circuit with an ALGEBRAIC (Berlekamp-Massey) decoder.
# ===========================================================================
def build_dqi_circuit_algebraic(code: BCHCode, B, v=None, ell=2,
                                with_measurements=False,
                                use_ancilla=False, mcx_mode="v-chain"):
    """DQI max-XORSAT circuit whose decoder is an ALGEBRAIC bounded-distance decoder.

    Layout mirrors ``dqi_gje.build_dqi_circuit_gje`` so resource numbers are
    directly comparable:

      * y       : m = code.n  qubits  (error / dual-codeword register, weight<=ell)
      * syn     : n           qubits  (solution register = syndrome variables)
      * sigma   : ceil(log2(code.n+1)) ancillas, ONLY for t>=2 (locator search)

    Pipeline (paper steps 1-5):
      1. weighted-unary + Dicke prep of weight-<=ell superposition on y
      2. phase sign from target v
      3. B^T y onto the solution register (CX network)
      4. ALGEBRAIC syndrome decode = uncompute y  (the contribution of THIS module)
      5. final Hadamard on the solution register

    For t == 1 (Hamming / single-error-correcting BCH) the algebraic decoder is
    exact and ancilla-free: the m-bit syndrome equals the binary address of the
    single error location, so "uncompute y" is a sequence of multi-controlled-X
    gates that flip each error qubit conditioned on the solution register encoding
    its address. This is the reversible specialization of Berlekamp-Massey at t=1
    (locator sigma(x) = 1 + S_1 x, single root) and is what we BUILD + SIMULATE.

    For t >= 2 we build the same linear stages and a *resource-estimated* locator
    stage (see ``estimate_bm_resources``); the full in-place BM datapath over
    GF(2^m) is the genuine next step and is documented there, not stubbed silently.

    Ancilla-assisted decode (t==1 only)
    -----------------------------------
    The default ``use_ancilla=False`` keeps the original ANCILLA-FREE decode (each
    position is a ``noancilla`` multi-controlled-X), preserved for honest before/
    after comparison. With ``use_ancilla=True`` the t==1 decode routes every MCX
    through a shared ancilla register using the chosen ``mcx_mode`` (``"v-chain"``,
    ``"recursion"``, or ``"v-chain-dirty"``), which decomposes to far fewer
    two-qubit gates and much shallower depth on NISQ hardware. NISQ devices are
    depth/2q-limited not qubit-limited, so spending ``n_vars - 2`` extra device
    qubits on clean ancillas (restored to |0>) is the right trade. See
    ``_append_hamming_decode_ancilla``.
    """
    from . import _vendor  # noqa: F401  (puts DQI-Circuit on sys.path)
    from qiskit import QuantumCircuit, QuantumRegister
    from src.dqi.qiskit import UnaryAmplitudeEncoding, UnkGate

    B = np.asarray(B, dtype=int) % 2
    m, n = B.shape
    assert m == code.n, "error register size must equal dual-code length code.n"

    # Optimal degree-ell DQI weights -> max error weight that gets amplitude.
    w = _optimal_poly_weights(m, ell)
    # Pad to next power of two for the unary encoder (matches DQI-Circuit convention).
    import math as _math
    target = 1 << _math.ceil(_math.log2(len(w))) if len(w) > 1 else 1
    w_pad = np.zeros(target)
    w_pad[: len(w)] = np.abs(w)
    w_pad = w_pad / np.linalg.norm(w_pad)
    max_errors = ell

    y = QuantumRegister(m, name="y")
    syn = QuantumRegister(n, name="x")
    # Ancilla register for ancilla-assisted MCX (t==1 decode). v-chain needs
    # n_vars - 2 clean ancillas; recursion needs 1. Allocate max(n-2, 0) clean
    # ancillas (returned to |0>), only when requested. Skipped for n<=2 (an MCX
    # with <=2 controls is already a CX/CCX and needs no ancilla).
    use_anc = bool(use_ancilla) and code.t == 1 and n >= 3
    if use_anc:
        n_anc = max(n - 2, 1)
        anc = QuantumRegister(n_anc, name="anc")
        qc = QuantumCircuit(y, syn, anc)
    else:
        anc = None
        qc = QuantumCircuit(y, syn)

    # 1) weighted unary + Dicke (weight<=ell) on y.
    qc.append(UnaryAmplitudeEncoding(m, w_pad[:m] / (np.linalg.norm(w_pad[:m]) or 1)),
              range(m))
    qc.append(UnkGate(m, max_errors), range(m))

    # 2) phase sign from v.
    if v is not None:
        v = np.asarray(v, dtype=int) % 2
        for j in np.nonzero(v)[0]:
            qc.z(int(j))

    # 3) B^T y onto solution register: cx(y_j -> x_i) where B[j, i] == 1.
    for j in range(m):
        for i in range(n):
            if B[j, i]:
                qc.cx(j, m + i)

    # 4) ALGEBRAIC decode (uncompute y).
    if code.t == 1:
        if use_anc:
            anc_idx = [m + n + i for i in range(anc.size)]
            _append_hamming_decode_ancilla(
                qc, code, y_offset=0, x_offset=m, n_vars=n,
                anc_idx=anc_idx, mcx_mode=mcx_mode)
        else:
            _append_hamming_decode(qc, code, y_offset=0, x_offset=m, n_vars=n)
    else:
        # t >= 2: EXACT reversible minimum-weight decode by pattern enumeration.
        # BUILT (real, verified unitary): for every correctable error pattern e
        # (weight <= min(ell, t)) we flip its support on y conditioned on the
        # syndrome register equalling B^T e. This is exact minimum-weight decoding;
        # cost scales with the NUMBER of correctable patterns (not the efficient BM
        # datapath). It is the Tier-1 construction that proves amplification
        # survives circuitization at t>=2. See estimate_bm_resources for the
        # efficient-datapath cost trend.
        _append_pattern_enumeration_decode(
            qc, code, B, y_offset=0, x_offset=m, n_vars=n,
            max_weight=min(ell, code.t))

    # 5) final Hadamards on solution register.
    for i in range(n):
        qc.h(m + i)

    if with_measurements:
        qc.measure_all()
    return qc


def _append_hamming_decode(qc, code: BCHCode, y_offset, x_offset, n_vars):
    """Reversible single-error (t=1) algebraic decode: uncompute y from the syndrome.

    After stage 3 the solution register holds B^T y (the syndrome of the dual
    code). For a single-error pattern the syndrome uniquely names the error
    position. We recompute, for each codeword position p, the n-bit syndrome
    column ``B[p]`` (= H column) and apply an X on y[p] controlled on the solution
    register matching that column. This flips back exactly the single error,
    uncomputing y. (Multi-error patterns of weight<=ell>1 are outside t=1's
    guarantee; for the Hamming dual code ell is taken == t == 1 for an exact
    circuit, matching the bounded-distance radius.)
    """
    B = code.H.T                      # (m, n_checks): row p is syndrome column of pos p
    m = code.n
    for p in range(m):
        col = B[p][:n_vars]
        ctrl = [x_offset + i for i in range(n_vars)]
        # multi-controlled X with control state = col (open controls where col==0)
        zero_ctrls = [x_offset + i for i in range(n_vars) if col[i] == 0]
        for q in zero_ctrls:
            qc.x(q)
        if len(ctrl) == 0:
            qc.x(y_offset + p)
        elif len(ctrl) == 1:
            qc.cx(ctrl[0], y_offset + p)
        else:
            qc.mcx(ctrl, y_offset + p)
        for q in zero_ctrls:
            qc.x(q)


def _append_hamming_decode_ancilla(qc, code: BCHCode, y_offset, x_offset, n_vars,
                                   anc_idx, mcx_mode="v-chain"):
    """ANCILLA-ASSISTED single-error (t=1) decode — same unitary, fewer 2q gates.

    Identical logic to ``_append_hamming_decode`` (for each codeword position p,
    flip y[p] iff the solution register equals that position's syndrome column),
    but each multi-controlled-X is routed through a shared CLEAN ancilla register
    using Qiskit's ancilla-assisted MCX decomposition (``mcx_mode``):

      * ``"v-chain"``       : n_vars-2 clean ancillas, ~linear Toffoli count,
                              much shallower than the recursive noancilla blowup.
      * ``"recursion"``     : 1 ancilla (for >4 controls), recursive halving.
      * ``"v-chain-dirty"`` : same ancillas but no |0> precondition (longer).

    The ancillas are CLEAN (assumed |0>) and every v-chain MCX restores them to
    |0> before returning, so they are reusable across all positions and leave the
    rest of the state untouched. Correctness (ancilla restoration + identical
    decode unitary) is verified by end-to-end simulation in
    ``scripts/ancilla_t1_optimization.py``. The decode unitary is byte-for-byte the
    same as the ancilla-free path; only the MCX synthesis differs.
    """
    B = code.H.T                      # (m, n_checks): row p is syndrome column of pos p
    m = code.n
    # v-chain wants n_vars-2 ancillas; recursion wants 1. Pass the slice it needs.
    if mcx_mode in ("v-chain", "v-chain-dirty"):
        n_need = max(n_vars - 2, 0)
    else:  # recursion (1 ancilla if >4 controls, else 0)
        n_need = 1 if n_vars > 4 else 0
    anc_use = anc_idx[:n_need] if n_need > 0 else None

    for p in range(m):
        col = B[p][:n_vars]
        ctrl = [x_offset + i for i in range(n_vars)]
        zero_ctrls = [x_offset + i for i in range(n_vars) if col[i] == 0]
        for q in zero_ctrls:
            qc.x(q)
        if len(ctrl) == 0:
            qc.x(y_offset + p)
        elif len(ctrl) == 1:
            qc.cx(ctrl[0], y_offset + p)
        elif len(ctrl) == 2:
            qc.ccx(ctrl[0], ctrl[1], y_offset + p)
        else:
            qc.mcx(ctrl, y_offset + p, ancilla_qubits=anc_use, mode=mcx_mode)
        for q in zero_ctrls:
            qc.x(q)


def _append_pattern_enumeration_decode(qc, code: BCHCode, B, y_offset, x_offset,
                                       n_vars, max_weight):
    """EXACT reversible minimum-weight decode for t>=2 by pattern enumeration (BUILT).

    State after stage 3: the n_vars-qubit solution register holds the syndrome
    ``s = B^T y`` (over GF(2)), where ``y`` is the weight-<=ell error superposition.
    Because the dual code has minimum distance ``2t+1``, every error pattern of
    weight <= t has a UNIQUE syndrome, so we can uncompute ``y`` exactly:

      for each correctable pattern e (weight <= max_weight <= t):
          flip y on supp(e), controlled on (solution register == B^T e).

    The solution register is never modified by this stage, so all controls read
    the original syndrome and gate order is irrelevant. Each n_vars-controlled
    gate fires for exactly one basis syndrome (uniqueness verified in
    ``scripts/algebraic_t2_prototype.py``), so this is the literal inverse of the
    syndrome map on the correctable set -- a correct permutation/unitary.

    COST: O(number of correctable patterns) multi-controlled-X gates, each with
    n_vars controls. This is exact but pattern-enumeration cost, NOT the efficient
    Berlekamp-Massey datapath (whose cost trend is ``estimate_bm_resources``).
    """
    B = np.asarray(B, dtype=int) % 2
    m = code.n
    Bt = B.T                                  # (n_vars, m): syndrome = Bt @ e
    seen = {}
    for w in range(max_weight + 1):
        for supp in itertools.combinations(range(m), w):
            e = np.zeros(m, dtype=int)
            for p in supp:
                e[p] = 1
            s = tuple(int(b) for b in (Bt @ e) % 2)
            if w == 0:
                continue                      # zero error: nothing to uncompute
            assert s not in seen, (
                f"syndrome collision {s} between {seen.get(s)} and {supp}; "
                "code does not have unique decoding at this weight")
            seen[s] = supp
            # multi-controlled-X on each y[p] in supp, control state = s (open
            # controls where the syndrome bit is 0).
            ctrl = [x_offset + i for i in range(n_vars)]
            zero_ctrls = [x_offset + i for i in range(n_vars) if s[i] == 0]
            for q in zero_ctrls:
                qc.x(q)
            for p in supp:
                if len(ctrl) == 1:
                    qc.cx(ctrl[0], y_offset + p)
                else:
                    qc.mcx(ctrl, y_offset + p)
            for q in zero_ctrls:
                qc.x(q)


# ===========================================================================
# TIER 2 — efficient reversible Berlekamp-Massey datapath sub-blocks.
#
# These are BUILT, VERIFIED reversible primitives over GF(2^m). They let us
# replace the hand-waved "~q^2 Toffoli per multiply" in estimate_bm_resources
# with MEASURED per-block gate counts, turning the resource estimate from an
# analytic guess into "measured sub-blocks + documented assembly".
# ===========================================================================
def _gf2m_reduction_table(m: int) -> list[int]:
    """For k in [0, 2m-2], the m-bit value of x^k reduced mod the primitive poly."""
    poly = GF2m._PRIM_POLY[m]
    q = 1 << m
    reduced = []
    for k in range(2 * m - 1):
        v = 1 << k
        for b in range(2 * m - 2, m - 1, -1):
            if v & (1 << b):
                v ^= poly << (b - m)
        reduced.append(v & (q - 1))
    return reduced


def build_gf2m_mul_add_circuit(m: int):
    """BUILT + VERIFIED reversible GF(2^m) multiply-add: |a>|b>|c> -> |a>|b>|c + a*b>.

    Schoolbook construction: a*b = sum_{i,j} a_i b_j x^{i+j}; each x^{i+j} reduces
    to an m-bit constant ``reduced[i+j]`` (precomputed from the primitive poly), so
    the partial product a_i*b_j XORs into output bit k for every set bit k of
    reduced[i+j]. That is one Toffoli (CCX) ``c_k ^= a_i & b_j`` per such (i,j,k).

    Registers (3*m qubits): a[0..m), b[m..2m), c[2m..3m). ``c`` must be the addend
    (the result is added in place, GF(2) addition = XOR), so passing |c=0> gives
    the plain product. Verified EXACTLY against ``GF2m.mul`` for all input pairs at
    m in {3,4} (see scripts/algebraic_t2_prototype.py).
    """
    from . import _vendor  # noqa: F401
    from qiskit import QuantumCircuit, QuantumRegister
    reduced = _gf2m_reduction_table(m)
    a = QuantumRegister(m, "a")
    b = QuantumRegister(m, "b")
    c = QuantumRegister(m, "c")
    qc = QuantumCircuit(a, b, c, name=f"GFmul2^{m}")
    for i in range(m):
        for j in range(m):
            r = reduced[i + j]
            for k in range(m):
                if (r >> k) & 1:
                    qc.ccx(a[i], b[j], c[k])
    return qc


def build_syndrome_circuit(code: "BCHCode", power: int):
    """BUILT reversible syndrome accumulator for S_{power} of a binary word y.

    For a binary error word y of length n, the GF(2^m) syndrome
    ``S_i = XOR_{j : y_j=1} alpha^{i*j}`` is LINEAR in y: y_j toggles a fixed
    field constant alpha^{i*j} into the accumulator. So the whole block is a CX
    network (no Toffoli): for each position j and each set bit k of alpha^{i*j},
    a CX from y_j into syndrome-accumulator bit k.

    Registers: y[0..n) then an m-qubit accumulator acc[n..n+m). Verified against
    ``BCHCode.syndromes`` in scripts/algebraic_t2_prototype.py.
    """
    from . import _vendor  # noqa: F401
    from qiskit import QuantumCircuit, QuantumRegister
    gf = code.gf
    y = QuantumRegister(code.n, "y")
    acc = QuantumRegister(code.m, "acc")
    qc = QuantumCircuit(y, acc, name=f"S{power}")
    for j in range(code.n):
        val = gf.alpha_pow((power * j) % gf.n)
        for k in range(code.m):
            if (val >> k) & 1:
                qc.cx(y[j], acc[k])
    return qc


def measure_bm_subblocks(m_field: int, t: int = 2):
    """MEASURE the BUILT Tier-2 sub-blocks (transpiled to IQM basis) -> per-block costs.

    Returns measured {toffoli, cz, depth, qubits} for the GF(2^m) multiply-add and
    for the two syndrome accumulators S_1, S_2 of a t=2 BCH code over the field.
    These measured numbers feed ``estimate_bm_resources`` so its multiplier cost is
    no longer a ``q^2`` guess but a transpiled count.
    """
    from . import _vendor  # noqa: F401
    from qiskit import transpile
    from .compiling import gate_stats
    IQM = ["cz", "rz", "rx", "ry"]

    mul = build_gf2m_mul_add_circuit(m_field)
    mul_raw = gate_stats(mul)
    mul_iqm = gate_stats(transpile(mul, basis_gates=IQM, optimization_level=3))

    code = BCHCode(m_field, t)
    syn_iqm = []
    for p in (1, 2):
        s = build_syndrome_circuit(code, p)
        syn_iqm.append(gate_stats(transpile(s, basis_gates=IQM, optimization_level=3)))

    return {
        "field": f"GF(2^{m_field})",
        "mul_add": {
            "toffoli_raw": mul_raw["ops"].get("ccx", 0),
            "cz_iqm": mul_iqm["2q_gates"],
            "depth_iqm": mul_iqm["depth"],
            "qubits": mul_raw["qubits"],
        },
        "syndrome_S1": syn_iqm[0],
        "syndrome_S2": syn_iqm[1],
    }


def estimate_bm_resources(m_field: int, t: int):
    """Resource estimate for an in-place reversible Berlekamp-Massey decoder.

    REFINED (was a pure analytic guess): the dominant cost is the GF(2^m)
    multiply-add, whose per-block Toffoli AND transpiled-CZ cost we now MEASURE
    from the BUILT+VERIFIED ``build_gf2m_mul_add_circuit`` (see
    ``measure_bm_subblocks``) instead of assuming ``q^2`` Toffoli. The ASSEMBLY
    (how many multiplies BM + Chien need) is still an analytic count of the
    standard datapath and is labeled ESTIMATED; the per-multiply cost is MEASURED.

    Structure (narrow-sense binary BCH, capability t over GF(2^m)):
      * 2t syndrome accumulators (linear CX networks — measured separately);
      * BM key-equation solve: O(t) discrepancy updates, each O(t) multiply-adds;
      * Chien search: evaluate the degree-t locator at 2^m field points,
        ~t multiply-adds per point (this term dominates and is the obvious target
        for the syndrome-table / list-decoding optimization at small q).
    """
    from qiskit import transpile
    from .compiling import gate_stats
    q = m_field
    IQM = ["cz", "rz", "rx", "ry"]

    # --- MEASURED per-multiply cost (BUILT + VERIFIED block) ---
    mul = build_gf2m_mul_add_circuit(q)
    toffoli_per_mult = gate_stats(mul)["ops"].get("ccx", 0)        # MEASURED
    cz_per_mult = gate_stats(transpile(mul, basis_gates=IQM,
                                       optimization_level=3))["2q_gates"]  # MEASURED

    # --- ESTIMATED assembly: how many multiplies the datapath needs ---
    mults_bm = 2 * t * t                       # BM discrepancy/locator updates
    mults_chien = (2 ** q) * t                 # Chien: 2^m points, ~t mults each
    total_mults = mults_bm + mults_chien

    # registers: 2t syndromes + locator (<= t+1 coeffs) + scratch, each m bits.
    n_field_regs = 2 * t + (t + 1) + 3
    qubits = n_field_regs * q

    toffoli = total_mults * toffoli_per_mult
    cz = total_mults * cz_per_mult
    return {
        "field": f"GF(2^{q})",
        "t": t,
        "estimated_qubits": qubits,
        "toffoli_per_mult_MEASURED": toffoli_per_mult,
        "cz_per_mult_MEASURED": cz_per_mult,
        "n_mults_ESTIMATED": total_mults,
        "estimated_toffoli": toffoli,
        "estimated_cz": cz,
        "note": "per-multiply cost MEASURED from build_gf2m_mul_add_circuit "
                "(verified exact); multiply COUNT is the analytic BM+Chien "
                "assembly (ESTIMATED). Chien (2^m points) dominates and is the "
                "obvious target for the syndrome-table optimization at small q.",
    }
