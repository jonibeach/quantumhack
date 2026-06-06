"""Export DQI belief-propagation (BP) circuits for QMill Circuit Compression, and
verify that any compressed circuit QMill returns PRESERVES AMPLIFICATION.

WHY THIS SCRIPT EXISTS
----------------------
QMill QAS "Circuit Compression" is an AI-powered, *functionality-preserving*
(equivalence) gate/depth optimizer (it beats Quarl, an RL equivalence-preserving
optimizer; see the report). We already showed UCC / Qiskit-L3 cannot shrink the
2q-gate count of this BP decoder (it is 2q-lean and non-redundant). QMill *might*
still find global equivalence-preserving rewrites a local peephole pass misses, so
it is worth a try — but ANY returned circuit must be checked for amplification, not
just gate count. This script:

  PART B  exports the circuits to OpenQASM (3 preferred, 2 fallback) for upload, and
          records baseline gate tables (raw + IQM-native transpile).
  PART C  given an ORIGINAL and a COMPRESSED circuit, simulates BOTH on a small
          instance and reports gate delta + mean-satisfied vs random + P(optimum)
          + total-variation distance / overlap of the two output distributions, so
          one command confirms whether amplification survived compression.

Run:
  uv run python scripts/qmill_export.py            # export + baselines + self-check
  uv run python scripts/qmill_export.py verify ORIG.qasm COMPRESSED.qasm   # check a return
"""

from __future__ import annotations

import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from dqi_portfolio import (
    build_dqi_circuit,
    build_universe,
    encode_portfolio_xorsat,
    gate_stats,
)

warnings.filterwarnings("ignore")

# IQM square-lattice native basis (CZ-native) — what we count 2q gates against and
# the gate set QMill supports for IQM.
IQM_BASIS = ["cz", "rz", "rx", "ry"]
# AerSimulator-friendly basis used only for VERIFICATION simulation.
SIM_BASIS = ["cx", "rz", "rx", "ry", "h", "x"]
SHOTS = 8192

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "qmill"

# ---------------------------------------------------------------------------
# The small, SIMULABLE instance (<= 22 qubits): the canonical 6x4 BCG instance.
# This is the one we can VERIFY compression on with AerSimulator.
# ---------------------------------------------------------------------------
SMALL_B = np.array(
    [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1],
     [1, 0, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]], dtype=int
)
SMALL_V = np.array([0, 1, 1, 0, 1, 0], dtype=int)
SMALL_ELL = 2
SMALL_BP_ITERS = 1


def small_instance():
    """(B, v, ell, bp_iters) for the small simulable BCG instance."""
    return SMALL_B, SMALL_V, SMALL_ELL, SMALL_BP_ITERS


def full_portfolio_instance():
    """(B, v, ell, bp_iters) for the genuine 13-asset portfolio (m=33, n=13)."""
    uni = build_universe()
    enc = encode_portfolio_xorsat(uni)
    return enc["B"], enc["v"], 2, 1


# ---------------------------------------------------------------------------
# Baseline gate tables.
# ---------------------------------------------------------------------------
def _iqm_stats(qc):
    """Transpile to the IQM native basis (no routing) and report stats."""
    t = transpile(qc, basis_gates=IQM_BASIS, optimization_level=3)
    return gate_stats(t)


def baseline_row(name, qc):
    raw = gate_stats(qc)
    iqm = _iqm_stats(qc)
    return {
        "name": name,
        "qubits": raw["qubits"],
        "raw_gates": raw["gates"], "raw_2q": raw["2q_gates"], "raw_depth": raw["depth"],
        "iqm_gates": iqm["gates"], "iqm_2q": iqm["2q_gates"], "iqm_depth": iqm["depth"],
    }


def print_baseline_table(rows):
    cols = ["name", "qubits", "raw_gates", "raw_2q", "raw_depth",
            "iqm_gates", "iqm_2q", "iqm_depth"]
    hdr = {"name": "circuit", "qubits": "qubits",
           "raw_gates": "raw_gates", "raw_2q": "raw_2q", "raw_depth": "raw_depth",
           "iqm_gates": "iqm_gates", "iqm_2q": "iqm_2q(CZ)", "iqm_depth": "iqm_depth"}
    widths = {c: max(len(hdr[c]), *(len(str(r[c])) for r in rows)) for c in cols}
    line = "  ".join(f"{hdr[c]:>{widths[c]}}" for c in cols)
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(f"{str(r[c]):>{widths[c]}}" for c in cols))


# ---------------------------------------------------------------------------
# QASM export.
# ---------------------------------------------------------------------------
def export_qasm(qc, stem):
    """Write OpenQASM 3 (preferred) and OpenQASM 2 (fallback) for a circuit.

    Returns list of written file paths. The IQM-native transpile is also exported,
    since QMill compresses against a target vendor gate set.
    """
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    written = []

    def _dump(circuit, suffix):
        # OpenQASM 3
        try:
            from qiskit.qasm3 import dumps as q3dumps
            p3 = ARTIFACT_DIR / f"{stem}{suffix}.qasm3"
            p3.write_text(q3dumps(circuit))
            written.append(p3)
        except Exception as e:  # pragma: no cover
            print(f"  [warn] OpenQASM3 export failed for {stem}{suffix}: {e}")
        # OpenQASM 2 (fallback — most tools accept this)
        try:
            from qiskit.qasm2 import dumps as q2dumps
            p2 = ARTIFACT_DIR / f"{stem}{suffix}.qasm"
            p2.write_text(q2dumps(circuit))
            written.append(p2)
        except Exception as e:
            print(f"  [warn] OpenQASM2 export failed for {stem}{suffix}: {e}")

    _dump(qc, "")
    # IQM-native version (what QMill would chew on for IQM hardware).
    iqm = transpile(qc, basis_gates=IQM_BASIS, optimization_level=3)
    _dump(iqm, "_iqm")
    return written


# ---------------------------------------------------------------------------
# PART C — verification harness.
# ---------------------------------------------------------------------------
def _simulate_distribution(qc, B, v):
    """Simulate a circuit and return (mean_satisfied, P_optimum, x_distribution).

    x_distribution: dict {x_tuple: probability} over the n solution qubits.
    The DQI readout convention (matching scripts/portfolio_poc.py): with the full
    register measured, reverse the bitstring and read solution bits at offset m.
    """
    m, n = B.shape
    if qc.num_clbits == 0:
        qc = qc.copy()
        qc.measure_all()
    sim = AerSimulator()
    qct = transpile(qc, sim, basis_gates=SIM_BASIS)
    counts = sim.run(qct, shots=SHOTS).result().get_counts()

    tot = 0
    wt = 0
    hist = Counter()
    xdist = Counter()
    for bs, c in counts.items():
        bits = bs.replace(" ", "")[::-1]
        x = tuple(int(bits[m + i]) for i in range(n))
        s = int(np.sum((B @ np.array(x)) % 2 == v))
        tot += c
        wt += s * c
        hist[s] += c
        xdist[x] += c
    mean = wt / tot
    max_sat = max(hist) if hist else 0
    p_opt = hist.get(max_sat, 0) / tot
    xprob = {x: c / tot for x, c in xdist.items()}
    return mean, max_sat, p_opt, xprob


def _tv_and_overlap(p, q):
    """Total-variation distance and fidelity-style overlap between two x-distributions."""
    keys = set(p) | set(q)
    tv = 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)
    overlap = sum(min(p.get(k, 0.0), q.get(k, 0.0)) for k in keys)  # == 1 - tv
    return tv, overlap


def verify_amplification(original, compressed, B, v, label="compressed"):
    """Simulate ORIGINAL and COMPRESSED on (B,v); report whether amplification survived.

    Prints gate-count delta, mean-satisfied vs random, P(optimum), and the
    total-variation distance / overlap between the two output distributions.
    Returns a dict of all metrics. The decision criterion printed at the end:
    a compression is SAFE only if the compressed circuit still amplifies
    (mean > random) and its distribution overlaps the original's.
    """
    m, n = B.shape
    random_mean = m / 2.0

    so = gate_stats(original)
    sc = gate_stats(compressed)

    mo, maxo, po, xo = _simulate_distribution(original, B, v)
    mc, maxc, pc, xc = _simulate_distribution(compressed, B, v)
    tv, overlap = _tv_and_overlap(xo, xc)

    def dpct(a, b):
        return f"{100 * (a - b) / a:+.1f}%" if a else "n/a"

    print(f"\n=== amplification verification: original vs {label} ===")
    print(f"  instance: {m} constraints x {n} vars   random mean-satisfied = {random_mean:.2f}/{m}")
    print("  -- gate counts --")
    print(f"    {'':<10}{'qubits':>8}{'gates':>10}{'2q':>8}{'depth':>8}")
    print(f"    {'original':<10}{so['qubits']:>8}{so['gates']:>10}{so['2q_gates']:>8}{so['depth']:>8}")
    print(f"    {label:<10}{sc['qubits']:>8}{sc['gates']:>10}{sc['2q_gates']:>8}{sc['depth']:>8}")
    print(f"    {'delta':<10}{'':>8}{dpct(so['gates'], sc['gates']):>10}"
          f"{dpct(so['2q_gates'], sc['2q_gates']):>8}{dpct(so['depth'], sc['depth']):>8}")
    print("  -- amplification (THE thing that must survive) --")
    print(f"    original  : mean={mo:.3f}/{m}  P(optimum={maxo})={po:.3f}")
    print(f"    {label:<10}: mean={mc:.3f}/{m}  P(optimum={maxc})={pc:.3f}")
    print(f"  -- distribution agreement --")
    print(f"    total-variation distance = {tv:.4f}   overlap (1-TV) = {overlap:.4f}")

    orig_amplifies = mo > random_mean + 0.3
    comp_amplifies = mc > random_mean + 0.3
    # "Preserved" = compressed still clearly amplifies AND its distribution is close
    # to the original's. Thresholds are loose (sampling noise) but catch the failure
    # mode where compression silently flattens the output to ~random.
    preserved = comp_amplifies and overlap > 0.90 and abs(mc - mo) < 0.5
    verdict = ("PRESERVED — amplification intact, safe to use"
               if preserved else
               "AMPLIFICATION LOST / DEGRADED — DO NOT USE this compressed circuit")
    if not orig_amplifies:
        verdict += "  [!] original did not amplify — check instance/harness"
    print(f"  VERDICT: {verdict}")
    return {
        "gate_delta_pct": (so["gates"] - sc["gates"]) / so["gates"] if so["gates"] else 0.0,
        "twoq_delta_pct": (so["2q_gates"] - sc["2q_gates"]) / so["2q_gates"] if so["2q_gates"] else 0.0,
        "mean_original": mo, "mean_compressed": mc, "random_mean": random_mean,
        "p_opt_original": po, "p_opt_compressed": pc,
        "tv": tv, "overlap": overlap, "preserved": preserved,
    }


def _load_qasm(path):
    """Load an OpenQASM 2 or 3 file into a QuantumCircuit.

    Prefers OpenQASM 3 (robust). Note: Qiskit's OpenQASM 2 *dump* of these BP
    circuits names a quantum register ``y`` (the solution register), which collides
    with the qelib1 ``y`` gate on *re-parse*; so for QASM2 inputs that carry such a
    register, the matching ``.qasm3`` sibling is used if present.
    """
    p = Path(path)
    text = p.read_text()
    if "OPENQASM 3" in text or p.suffix == ".qasm3":
        from qiskit.qasm3 import loads as q3loads
        return q3loads(text)
    # OpenQASM 2: try direct parse; on the register/gate-name collision, fall back
    # to a sibling .qasm3 (our own exports always ship both).
    from qiskit.qasm2 import loads as q2loads
    try:
        return q2loads(text)
    except Exception as e:
        sibling = p.with_suffix(".qasm3")
        if sibling.exists():
            print(f"  [info] qasm2 parse failed ({e}); using {sibling.name}")
            from qiskit.qasm3 import loads as q3loads
            return q3loads(sibling.read_text())
        raise


# ---------------------------------------------------------------------------
# Driver.
# ---------------------------------------------------------------------------
def run_export():
    print("#" * 78)
    print("# QMill export — DQI belief-propagation circuits + baselines")
    print("#" * 78)

    # 1. Small simulable BCG instance.
    sB, sv, sell, sbp = small_instance()
    small_qc = build_dqi_circuit(sB, sv, ell=sell, bp_iters=sbp)
    # 2. Full genuine 13-asset portfolio BP circuit (real compression target).
    fB, fv, fell, fbp = full_portfolio_instance()
    print(f"\nbuilding full portfolio BP circuit (m={fB.shape[0]}, n={fB.shape[1]}) ...")
    full_qc = build_dqi_circuit(fB, fv, ell=fell, bp_iters=fbp)

    rows = [
        baseline_row("small_6x4_bcg", small_qc),
        baseline_row("full_portfolio_13asset", full_qc),
    ]
    print("\n=== BASELINE GATE TABLE (raw + IQM-native transpile, no routing) ===")
    print_baseline_table(rows)

    print("\n=== EXPORTING QASM (upload these to QMill) ===")
    files = []
    files += export_qasm(small_qc, "small_6x4_bcg")
    files += export_qasm(full_qc, "full_portfolio_13asset")
    for f in files:
        print(f"  wrote {f}")

    # PART C self-check: original-vs-itself must show zero delta + identical dist.
    print("\n" + "#" * 78)
    print("# PART C SELF-CHECK: original vs ITSELF (sanity: zero delta, overlap=1)")
    print("#" * 78)
    small_meas = build_dqi_circuit(sB, sv, ell=sell, bp_iters=sbp, with_measurements=True)
    verify_amplification(small_meas, small_meas, sB, sv, label="self")
    print("\nDONE. To check a circuit QMill returns:")
    print("  uv run python scripts/qmill_export.py verify "
          f"{ARTIFACT_DIR}/small_6x4_bcg.qasm3 <compressed_returned.qasm>")


def run_verify(orig_path, comp_path):
    """Verify a returned compressed circuit against the small instance."""
    sB, sv, _, _ = small_instance()
    original = _load_qasm(orig_path)
    compressed = _load_qasm(comp_path)
    verify_amplification(original, compressed, sB, sv,
                         label=Path(comp_path).stem[:10])


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "verify":
        run_verify(sys.argv[2], sys.argv[3])
    else:
        run_export()
