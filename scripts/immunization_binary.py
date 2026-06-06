"""Hardware-optimized BINARY RE-ENCODING of the 7-bond immunization DQI circuit.

THE COLLAPSE (why 11 qubits become 3)
-------------------------------------
The existing circuit (build_dqi_circuit_algebraic, driven by
scripts/immunization_prototype.py) solves the 7-bond fixed-income immunization
instance, which is exactly the BCH(7,4) / Hamming GF(2^3), t=1 single-error
code. It carries a 7-qubit ONE-HOT error register ``y`` + a 3-qubit syndrome
register ``x`` + 1 ancilla = 11 qubits, and a reversible Hamming decode/uncompute
(MCX-heavy). On the IQM Q50 it routed to 154 CZ at depth 226 and DECOHERED to
random (P(opt) 0.122 vs random 0.125), because the coherence wall is ~40 routed
CZ.

But for t=1 over GF(2) the single-error location -> syndrome map is a BIJECTION
on {0..7}: error at position p gives syndrome s_p = B[p] (the p-th row of B, as an
integer), and for this instance {s_0..s_6} = {1,2,4,3,6,7,5} = a permutation of
{1..7}. The no-error term is syndrome 0. So the one-hot error register, the
syndrome computation, AND the reversible decode/uncompute all FOLD into the
3-qubit syndrome register: there is nothing left to decode because preparing the
state directly in the syndrome basis already applies the location->syndrome
relabel. The whole DQI computation reduces to:

    prepare a specific 3-qubit amplitude vector  ->  H^{(x)3}  ->  measure.

No y register, no ancilla, no MCX. The DQI prescription (optimal weights, the
syndrome map, and the v-phase signs) is computed PROGRAMMATICALLY below — it is
not the planted answer hardcoded. After H^{(x)3} the marginal over the 3 qubits
is the SAME distribution the 11-qubit circuit produces (P(x=3)=0.8307, optimum
7/7), now in 3 qubits and well under the 40-CZ coherence wall.

Run:  uv run python scripts/immunization_binary.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

from dqi_portfolio import (
    immunization_is_bch_instance,
    dqi_satisfaction_stats,
    decode_portfolio,
    gate_stats,
)
from dqi_portfolio.dqi_algebraic import _optimal_poly_weights

warnings.filterwarnings("ignore")

IQM_BASIS = ["cz", "rz", "rx", "ry"]
SIM_BASIS = ["cx", "rz", "rx", "ry", "h", "x"]

ARTIFACT_DIR = (
    Path(__file__).resolve().parent.parent / "artifacts" / "iqm" / "binary"
)

# Old 11-qubit baseline (from artifacts/iqm meta + q50 results), for the table.
BASELINE = {
    "qubits": 11,
    "logical_cz": 86,
    "routed_cz": 154,
    "depth": 226,
}


def section(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
# DQI prescription -> pre-Hadamard amplitude vector (computed, NOT hardcoded).
# ---------------------------------------------------------------------------
def build_amplitude_vector(B, v, w):
    """Compute the pre-H 3-qubit amplitude vector a[s] from the DQI prescription.

    Index s = 0..7 is the SYNDROME integer. The DQI ell=1 state is a weighted
    sum of a weight-0 (no-error) term and the weight-1 (single-error) terms:

      * weight-0 term lives on syndrome s=0, with magnitude w[0]/sqrt(C(7,0)) =
        w[0] (one degree-0 dual codeword). For uniform w that is 1/sqrt(2).
      * each single error at position p contributes to syndrome s_p = B[p] (a
        BIJECTION onto {1..7}) with magnitude w[1]/sqrt(C(7,1)) = w[1]/sqrt(7)
        and a sign (-1)^{v_p} from the DQI v-phase.

    a is therefore: a[0] = w[0];  a[s_p] = (w[1]/sqrt 7) * (-1)^{v_p}.
    With uniform weights this is (1/sqrt14)*[sqrt7, +-1,...]. It is normalized:
    w[0]^2 + 7*(w[1]/sqrt7)^2 = w[0]^2 + w[1]^2 = 1.
    """
    m = B.shape[0]  # 7
    a = np.zeros(8, dtype=float)
    # weight-0 (no-error) term on syndrome 0.
    a[0] = w[0] / np.sqrt(1.0)  # C(7,0) = 1
    # weight-1 terms: one per bond position, placed at its syndrome with v-sign.
    mag1 = w[1] / np.sqrt(m)  # C(7,1) = 7
    syndromes = []
    for p in range(m):
        s_p = int(sum(int(B[p][i]) << i for i in range(B.shape[1])))
        syndromes.append(s_p)
        a[s_p] = mag1 * ((-1.0) ** int(v[p]))
    # ASSERT the t=1 location->syndrome map is a permutation of {1..7}.
    assert sorted(syndromes) == list(range(1, 8)), (
        f"syndrome map is not a bijection onto 1..7: {sorted(syndromes)}"
    )
    assert abs(np.linalg.norm(a) - 1.0) < 1e-12, "amplitude vector not normalized"
    return a, syndromes


def v_phase_positions(B, v):
    """The set of syndrome ints {s_p : v_p = 1} that the v-phase oracle flips."""
    out = []
    for p in range(B.shape[0]):
        if int(v[p]) == 1:
            out.append(int(sum(int(B[p][i]) << i for i in range(B.shape[1]))))
    return sorted(out)


# ---------------------------------------------------------------------------
# Variant (a): STRUCTURED / TRANSPARENT — explicit DQI stages.
# ---------------------------------------------------------------------------
def build_structured(a, flip_syndromes, with_measurements=False):
    """Explicit DQI stages on 3 qubits so a reviewer sees it is not hardcoded.

    Stage 1: weighted symmetric prep  cos(pi/4)|000> + sin(pi/4)|u>, where |u> is
             the UNIFORM superposition over the 7 nonzero basis states. This sets
             the MAGNITUDES |a| (1/sqrt2 on s=0, 1/sqrt14 on each s!=0). We realize
             it via StatePreparation of |a| (the unsigned magnitude vector) — the
             magnitudes come straight from the DQI weights, not the answer.
    Stage 2: v-phase oracle = a diagonal +-1 that flips the sign of |s> for
             s in {s_p : v_p = 1}. Implemented as a Boolean phase (Z / CZ / CCZ).
    Stage 3: decode = IDENTITY. Preparing directly in the syndrome basis already
             folds in the t=1 location->syndrome relabel (the bijection), so the
             reversible Hamming decode of the 11-qubit circuit is a no-op here.
    Stage 4: H on all 3 qubits.
    """
    qc = QuantumCircuit(3, name="dqi_binary_structured")

    # --- Stage 1: magnitudes only (sign-free symmetric prep). ---
    mags = np.abs(a)
    qc.append(StatePreparation(mags), [0, 1, 2])
    qc.barrier()

    # --- Stage 2: v-phase oracle as an explicit Boolean +-1 phase. ---
    # Flip the sign of computational basis state |s> for each s in flip_syndromes.
    # A single |s> sign flip = the diagonal that is -1 only at s. We build the
    # total diagonal and synthesize it from Z/CZ/CCZ via a small Walsh expansion
    # so it is transparently a 3-qubit Boolean phase oracle.
    _apply_boolean_phase(qc, flip_syndromes)
    qc.barrier()

    # --- Stage 3: decode = identity (bijection already applied by basis prep). ---
    # (no gates)

    # --- Stage 4: Hadamard transform. ---
    qc.h([0, 1, 2])

    if with_measurements:
        qc.measure_all()
    return qc


def _apply_boolean_phase(qc, flip_syndromes):
    """Apply diag(+-1) flipping |s> for s in flip_syndromes, via Z/CZ/CCZ (Walsh).

    The diagonal phase f(s) in {0,1} (1 = flip) on 3 qubits expands in the Walsh
    basis: U = exp(i*pi*f) = prod over subsets. We compute the Walsh-Hadamard
    coefficients of f and emit Rz/CZ/CCZ-style Z-phase rotations. For a small
    3-qubit Boolean function this is exact and uses only Clifford+T-free Z phases.
    """
    n = 3
    f = np.zeros(8)
    for s in flip_syndromes:
        f[s] = 1.0
    # Walsh-Hadamard transform of f (over subsets T of {0,1,2}); phase = pi*f.
    # exp(i*pi*f(s)) = prod_T exp(i * theta_T * chi_T(s)), chi_T(s)=(-1)^{|T & s|}.
    # theta_T = (pi / 2^n) * sum_s f(s) * chi_T(s).
    for mask in range(8):
        theta = 0.0
        for s in range(8):
            chi = (-1.0) ** (bin(mask & s).count("1"))
            theta += f[s] * chi
        theta *= np.pi / (2 ** n)
        if abs(theta) < 1e-12:
            continue
        bits = [q for q in range(n) if (mask >> q) & 1]
        if len(bits) == 0:
            qc.global_phase += theta
        elif len(bits) == 1:
            qc.rz(-2 * theta, bits[0])  # Rz(-2theta) = diag(e^{i theta}, e^{-i theta})
        elif len(bits) == 2:
            # exp(i*theta*Z_a Z_b) = Rzz(-2theta)
            qc.rzz(-2 * theta, bits[0], bits[1])
        else:
            _ccz_phase(qc, bits, theta)


def _ccz_phase(qc, bits, theta):
    """exp(i*theta*Z_a Z_b Z_c) on 3 qubits via a CX ladder + Rz."""
    a, b, c = bits
    qc.cx(a, b)
    qc.cx(b, c)
    qc.rz(-2 * theta, c)
    qc.cx(b, c)
    qc.cx(a, b)


# ---------------------------------------------------------------------------
# Variant (b): MINIMAL — direct StatePreparation(a) then H^{(x)3}.
# ---------------------------------------------------------------------------
def build_minimal(a, with_measurements=False):
    """Smallest gate count for hardware: prepare the SIGNED vector a, then H^3."""
    qc = QuantumCircuit(3, name="dqi_binary_minimal")
    qc.append(StatePreparation(a), [0, 1, 2])
    qc.h([0, 1, 2])
    if with_measurements:
        qc.measure_all()
    return qc


# ---------------------------------------------------------------------------
# Verification.
# ---------------------------------------------------------------------------
def statevector_marginal(qc):
    """Return P(x) over the 3 qubits (no measurements on qc)."""
    sv = Statevector.from_instruction(qc)
    # probabilities() array is indexed with qubit0 = LSB, the SAME convention as
    # the syndrome-int index of `a` (and the shots readout below). So index x of
    # the array is exactly the solution integer x = sum(bit_i << i).
    return np.asarray(sv.probabilities())


def shots_score(qc_meas, B, v):
    """AerSimulator shots: reuse the satisfied-count readout (x -> (B@x)%2==v)."""
    m, n = B.shape
    sim = AerSimulator()
    qct = transpile(qc_meas, sim, basis_gates=SIM_BASIS)
    counts = sim.run(qct, shots=16384).result().get_counts()
    tot = wt = 0
    hist = {}
    sol_hist = {}
    for bs, c in counts.items():
        bits = bs.replace(" ", "")[::-1]
        x = np.array([int(bits[i]) for i in range(n)])  # 3 qubits = syndrome vars
        s = int(np.sum((B @ x) % 2 == v))
        hist[s] = hist.get(s, 0) + c
        sol_hist[tuple(x)] = sol_hist.get(tuple(x), 0) + c
        tot += c
        wt += s * c
    return wt / tot, {k: hist[k] / tot for k in hist}, sol_hist, tot


# ---------------------------------------------------------------------------
# Routing under restricted connectivity.
# ---------------------------------------------------------------------------
def routed_cz(qc, edges, seed=0):
    cmap = CouplingMap(couplinglist=edges)
    t = transpile(
        qc,
        basis_gates=IQM_BASIS,
        coupling_map=cmap,
        optimization_level=3,
        seed_transpiler=seed,
    )
    s = gate_stats(t)
    return s["2q_gates"], s["depth"]


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------
def main():
    section("BINARY RE-ENCODING of 7-bond immunization DQI  (t=1 bijection collapse)")

    # --- 1. instance + DQI prescription (programmatic, not hardcoded) ---
    chk = immunization_is_bch_instance(3, 1, 0)
    B, v, code, ladder = chk["B"], chk["v"], chk["code"], chk["ladder"]
    m, n_syn = B.shape  # 7 x 3
    assert chk["B_equals_bch"], "B is not the BCH instance!"
    w = _optimal_poly_weights(m, 1)  # ell=1 optimal weights (uniform 1/sqrt2)
    a, syndromes = build_amplitude_vector(B, v, w)
    flips = v_phase_positions(B, v)

    print(f"  instance: B {B.shape}  v={v.tolist()}  (B==BCH: {chk['B_equals_bch']})")
    print(f"  optimal ell=1 weights w = [{w[0]:.6f}, {w[1]:.6f}] (uniform 1/sqrt2)")
    print(f"  single-error syndrome map  p -> s_p = {syndromes}  "
          f"(permutation of 1..7: {sorted(syndromes) == list(range(1, 8))})")
    print(f"  v-phase oracle flips |s> for s in {flips}  (= {{s_p : v_p=1}})")
    print(f"  pre-H amplitude vector a (index = syndrome int):")
    print(f"    a = (1/sqrt14) * "
          f"{np.round(a * np.sqrt(14), 4).tolist()}")
    print(f"    |a|^2 sum = {np.sum(a**2):.6f} (normalized)")

    # --- 2. build both variants ---
    qc_struct = build_structured(a, flips)
    qc_min = build_minimal(a)

    # --- 3. verify statevector marginals match ground truth ---
    section("VERIFY: statevector marginal P(x) over 3 qubits (both variants)")
    p_struct = statevector_marginal(qc_struct)
    p_min = statevector_marginal(qc_min)
    # ground truth: the minimal variant is the exact DQI prescription; assert the
    # known optimum probabilities hold and that the two variants agree.
    for label, p in [("minimal", p_min), ("structured", p_struct)]:
        opt_x = int(np.argmax(p))
        print(f"  {label:11s}: P(x=3) = {p[3]:.4f}   argmax x = {opt_x}   "
              f"min other = {min(p[i] for i in range(8) if i != 3):.4f}   "
              f"max other = {max(p[i] for i in range(8) if i != 3):.4f}")
        assert abs(p[3] - 0.8307) < 1e-4, f"{label}: P(x=3) {p[3]} != 0.8307"
        for i in range(8):
            if i != 3:
                assert abs(p[i] - 0.0242) < 1e-3, f"{label}: P(x={i}) {p[i]} != 0.0242"
    assert np.allclose(p_struct, p_min, atol=1e-9), "variants disagree!"
    print("  PASS: both variants reproduce P(x=3)=0.8307, all others ~0.0242.")

    # --- 3b. shots sim + satisfied-count scoring ---
    section("VERIFY: AerSimulator shots — mean satisfied + P(opt)")
    st1 = dqi_satisfaction_stats(B, v, code, 1)
    opt = st1["max_satisfied"]
    qc_min_meas = build_minimal(a, with_measurements=True)
    mean_sim, hist, sol_hist, shots = shots_score(qc_min_meas, B, v)
    p_opt = hist.get(opt, 0.0)
    print(f"  minimal variant ({shots} shots):")
    print(f"    mean satisfied = {mean_sim:.3f}/{m}  (random {m/2})  "
          f"(classical predicts {st1['mean_satisfied']:.3f})")
    print(f"    P(optimum={opt}/{m}) = {p_opt:.4f}")
    print(f"    satisfied-count distribution: "
          f"{ {s: round(hist[s], 4) for s in sorted(hist, reverse=True)} }")
    assert abs(mean_sim - 6.32) < 0.05, f"mean satisfied off: {mean_sim}"
    assert abs(p_opt - 0.83) < 0.03, f"P(opt) off: {p_opt}"
    print("  PASS: mean ~6.32/7, P(opt) ~0.83.")

    # --- financial readout (demo narrative intact) ---
    best_x = max(
        sol_hist,
        key=lambda x: (int(np.sum((B @ np.array(x)) % 2 == v)), sol_hist[x]),
    )
    best_score = int(np.sum((B @ np.array(best_x)) % 2 == v))
    readout = decode_portfolio(code, ladder, np.array(best_x))
    print(f"\n  FINANCIAL READOUT (most-probable best solution):")
    print(f"    best bitstring (syndrome vars) = {list(best_x)}  "
          f"(satisfies {best_score}/{m})")
    if readout["included_bonds"]:
        print(f"    decoded 'odd-one-out' bond(s): {readout['included_bonds']}")
        for d in readout["bond_details"]:
            print(f"       bond {d['bond']}: maturity {d['maturity']:.3f} yr, "
                  f"locator alpha^{d['bond']} = {d['locator']}")
    else:
        print(f"    decoded set: none (syndrome consistent with no odd bond)")

    # --- 4. transpile to IQM + route under restricted connectivity ---
    section("TRANSPILE: IQM basis (all-to-all) + routed line/triangle")
    results = {}
    for label, qc in [("structured", qc_struct), ("minimal", qc_min)]:
        iqm = gate_stats(
            transpile(qc, basis_gates=IQM_BASIS, optimization_level=3)
        )
        line_cz, line_d = routed_cz(qc, [[0, 1], [1, 2]])
        tri_cz, tri_d = routed_cz(qc, [[0, 1], [1, 2], [0, 2]])
        results[label] = {
            "qubits": iqm["qubits"], "logical_cz": iqm["2q_gates"],
            "depth": iqm["depth"],
            "line_cz": line_cz, "line_depth": line_d,
            "tri_cz": tri_cz, "tri_depth": tri_d,
        }

    b = BASELINE
    print(f"  {'variant':<22}{'qubits':>7}{'logCZ':>7}{'depth':>7}"
          f"{'lineCZ':>8}{'lineD':>7}{'triCZ':>7}{'triD':>7}")
    print("  " + "-" * 72)
    print(f"  {'OLD baseline (11q)':<22}{b['qubits']:>7}{b['logical_cz']:>7}"
          f"{b['depth']:>7}{b['routed_cz']:>8}{'-':>7}{b['routed_cz']:>7}{'-':>7}"
          f"   <- 154 routed CZ, decohered")
    for label in ("structured", "minimal"):
        r = results[label]
        print(f"  {'binary ' + label:<22}{r['qubits']:>7}{r['logical_cz']:>7}"
              f"{r['depth']:>7}{r['line_cz']:>8}{r['line_depth']:>7}"
              f"{r['tri_cz']:>7}{r['tri_depth']:>7}")
    wall = 40
    print(f"\n  coherence wall ~{wall} routed CZ. "
          f"minimal routed CZ (line) = {results['minimal']['line_cz']} "
          f"=> {'UNDER' if results['minimal']['line_cz'] < wall else 'OVER'} the wall.")
    assert results["minimal"]["logical_cz"] < 20, "minimal logical CZ too high"
    assert results["minimal"]["line_cz"] < wall, "minimal routed CZ over the wall"

    # --- 5. package hardware-submission artifact (NO submission) ---
    section("PACKAGE: artifacts/iqm/binary/  (no hardware submission)")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Export the MINIMAL measured circuit as portable QASM (match existing path:
    # QASM2 ships to LUMI; QASM3 kept for reference). 3 qubits, plain gates, so no
    # register-name collision with qelib1, but we still relabel to "sol" for clarity.
    from qiskit import QuantumRegister, ClassicalRegister
    import qiskit.qasm2 as q2
    import qiskit.qasm3 as q3

    # Transpile minimal to a portable standard basis (device-agnostic), with
    # measurements, mirroring artifacts/iqm/circuit/gen_circuit.py.
    STD_BASIS = ["cx", "rz", "sx", "x", "h", "rx", "ry"]
    qc_ship = transpile(
        build_minimal(a, with_measurements=True),
        basis_gates=STD_BASIS, optimization_level=1,
    )
    sol = QuantumRegister(3, "sol")
    cl = ClassicalRegister(3, "c")
    relabeled = QuantumCircuit(sol, cl)
    relabeled.compose(qc_ship, qubits=[0, 1, 2], clbits=[0, 1, 2], inplace=True)
    qc_ship = relabeled

    qasm2_path = ARTIFACT_DIR / "q50_immunization_binary.qasm2"
    qasm3_path = ARTIFACT_DIR / "q50_immunization_binary.qasm3"
    q2.dump(qc_ship, str(qasm2_path))
    with open(qasm3_path, "w") as f:
        q3.dump(qc_ship, f)

    # Verify the shipped QASM2 reloads + re-simulates to the same P(opt).
    qc_re = q2.load(str(qasm2_path))
    mean_re, hist_re, _, _ = shots_score(qc_re, B, v)
    p_opt_re = hist_re.get(opt, 0.0)
    assert abs(p_opt_re - 0.83) < 0.03, f"reloaded P(opt) off: {p_opt_re}"
    print(f"  reload check: shipped QASM2 re-sims to P(opt)={p_opt_re:.4f} (faithful)")

    # Meta sidecar mirroring artifacts/iqm/circuit/q50_immunization_meta.json.
    iqm_min = results["minimal"]
    meta = {
        "instance": "7-bond fixed-income immunization (m_field=3, t=1, ell=1) "
                    "— BINARY RE-ENCODING (t=1 syndrome-basis collapse, 3 qubits)",
        "encoding": {
            "description": (
                "For t=1 over GF(2) the single-error location->syndrome map is a "
                "bijection on {0..7}. The 7-qubit one-hot error register + ancilla "
                "+ reversible Hamming decode of the 11-qubit circuit COLLAPSE into "
                "the 3-qubit syndrome register. The DQI computation reduces to: "
                "prepare pre-H amplitude vector a, apply H^3, measure. Same output "
                "distribution as the 11-qubit circuit, in 3 qubits."
            ),
            "syndrome_map_p_to_s": syndromes,
            "syndrome_map_is_bijection_1_to_7": sorted(syndromes) == list(range(1, 8)),
            "optimal_weights_w": [float(w[0]), float(w[1])],
            "v_phase_flip_syndromes": flips,
            "pre_H_amplitude_vector_a": [float(x) for x in a],
        },
        "B": B.tolist(),
        "v": v.tolist(),
        "n": int(n_syn),
        "m": int(m),
        "num_qubits": int(iqm_min["qubits"]),
        "iqm_logical_cz": int(iqm_min["logical_cz"]),
        "iqm_depth": int(iqm_min["depth"]),
        "routed_cz_line": int(iqm_min["line_cz"]),
        "routed_depth_line": int(iqm_min["line_depth"]),
        "routed_cz_triangle": int(iqm_min["tri_cz"]),
        "routed_depth_triangle": int(iqm_min["tri_depth"]),
        "optimum": int(opt),
        "random_mean_satisfied": float(m / 2),
        "random_p_opt": 1.0 / (1 << n_syn),
        "simulated_mean_satisfied": float(mean_sim),
        "simulated_p_opt": float(p_opt),
        "statevector_p_opt": float(p_min[3]),
        "sim_shots": int(shots),
        "baseline_11q": {
            "qubits": b["qubits"], "logical_cz": b["logical_cz"],
            "routed_cz": b["routed_cz"], "depth": b["depth"],
            "hardware_result": "decohered to random (P(opt) 0.122 vs random 0.125)",
        },
        "bond_ladder": {
            "maturities": [float(x) for x in ladder.maturities],
            "locators": [int(x) for x in ladder.locators],
        },
        "financial_readout": {
            "best_bitstring": list(int(b_) for b_ in best_x),
            "satisfies": int(best_score),
            "included_bonds": readout["included_bonds"],
            "bond_details": readout["bond_details"],
        },
        "readout": {
            "description": (
                "Measured bitstring from measure_all() on 3 qubits = the syndrome "
                "register. Strip spaces, REVERSE to little-endian, the solution "
                "vars x are bits[0:3] (no offset — no y register). "
                "satisfied(x) = sum((B @ x) % 2 == v)."),
            "m_offset": 0,
            "n_vars": int(n_syn),
            "bit_order": "reverse measured string, then index [0:3]",
        },
        "provenance": {
            "generator": "scripts/immunization_binary.py",
            "amplitude_vector": "computed from (optimal weights, syndrome map, "
                                "v-signs) — NOT hardcoded",
            "no_hardware_submission": True,
        },
    }
    meta_path = ARTIFACT_DIR / "q50_immunization_binary_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    for p in (qasm2_path, qasm3_path, meta_path):
        print(f"  wrote {p}")

    # --- summary ---
    section("SUMMARY")
    print(f"  11-qubit baseline : 11q  {b['logical_cz']} logical CZ  "
          f"{b['routed_cz']} routed CZ  depth {b['depth']}  -> DECOHERED")
    print(f"  binary minimal    : {iqm_min['qubits']}q  "
          f"{iqm_min['logical_cz']} logical CZ  "
          f"{iqm_min['line_cz']} routed CZ (line)  depth {iqm_min['depth']}  "
          f"-> P(opt)={p_opt:.3f}")
    print(f"  same DQI output, {b['routed_cz']} -> {iqm_min['line_cz']} routed CZ "
          f"(under the {wall}-CZ coherence wall).")
    print(f"\n  To run on Q50 (user does this; no submission performed here):")
    print(f"    copy {qasm2_path.name} to the LUMI scratch dir alongside a runner")
    print(f"    adapted from artifacts/iqm/q50_run_immunization.py (load via "
          f"qiskit.qasm2, transpile to backend, backend.run), then sbatch "
          f"artifacts/iqm/submit_q50_immunization.sh.")


if __name__ == "__main__":
    main()
