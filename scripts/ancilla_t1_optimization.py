"""Ancilla-assisted MCX optimization of the DQI t=1 algebraic decode.

The t=1 decode (``_append_hamming_decode``) is a sequence of one multi-controlled-X
per codeword position, all controlled on the SAME solution register. The original
build uses ANCILLA-FREE (``noancilla``) MCX, whose recursive decomposition is the
source of the measured 122 CZ / depth 255 on the 7x3 instance even though the raw
decode core is only ~12 two-qubit gates.

This script replaces that with ANCILLA-ASSISTED MCX (``use_ancilla=True`` +
``mcx_mode``, implemented in ``dqi_algebraic._append_hamming_decode_ancilla``) and
reports a clean, MEASURED before/after table for >=2 instances, compiled to BOTH
the IQM (square-lattice, CZ-native) and IBM Heron (heavy-hex, CZ-native) targets,
with AND without a coupling map so the routing/SWAP overhead is explicit. Every
number is produced by running ``qiskit.transpile`` + ``gate_stats`` and an
AerSimulator decode here -- nothing is hand-quoted.

NISQ hardware is depth/2q-count-limited, not qubit-limited, so spending the device's
abundant qubits on ancillas to cut depth is exactly the right trade.

Run:  uv run python scripts/ancilla_t1_optimization.py
"""

import warnings
import numpy as np
from qiskit import transpile
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

from dqi_portfolio import (
    build_bch_instance,
    build_dqi_circuit_algebraic,
    dqi_satisfaction_stats,
    gate_stats,
)

warnings.filterwarnings("ignore")

# Native bases. Both Heron and IQM are CZ-native; IBM Eagle would be ECR-native.
IQM_BASIS = ["cz", "rz", "rx", "ry"]
IBM_BASIS = ["cz", "rz", "sx", "x"]          # Heron (CZ-native)
SIM_BASIS = ["cx", "rz", "rx", "ry", "h", "x"]

# Variants under test. (label, use_ancilla, mcx_mode)
VARIANTS = [
    ("ancilla-free", False, "-"),
    ("v-chain", True, "v-chain"),
    ("recursion", True, "recursion"),
]

# Instances: (m_field, t, human label). Both are t=1 (Hamming-dual) so the decode
# is exact and ancilla-free comparison is apples-to-apples.
INSTANCES = [
    (3, 1, "7x3  (Hamming[7,4] dual)"),
    (4, 1, "15x4 (Hamming[15,11] dual)"),
]

ELL = 1
SHOTS = 16384


def _square_lattice(nq):
    """Smallest square grid coupling map (degree-4) covering nq qubits -- IQM-like."""
    import math
    side = math.ceil(math.sqrt(nq))
    return CouplingMap.from_grid(side, side)


def _heavy_hex(nq):
    """Smallest heavy-hex coupling map (degree-3) covering nq qubits -- IBM-like."""
    # from_heavy_hex(d) builds a distance-d code lattice; grow d until it fits.
    d = 3
    while True:
        cm = CouplingMap.from_heavy_hex(d)
        if cm.size() >= nq:
            return cm
        d += 2


def _native(qc, basis, coupling=None):
    """Transpile to a native basis, optionally with routing, and return gate_stats."""
    cm = None
    if coupling == "iqm":
        cm = _square_lattice(qc.num_qubits)
    elif coupling == "ibm":
        cm = _heavy_hex(qc.num_qubits)
    tq = transpile(qc, basis_gates=basis, coupling_map=cm, optimization_level=3)
    return gate_stats(tq)


def _simulate(B, v, code, use_ancilla, mcx_mode):
    """Simulate the decode end-to-end; return (mean_satisfied, P(optimum))."""
    m, n = B.shape
    opt = dqi_satisfaction_stats(B, v, code, ELL)["max_satisfied"]

    qc = build_dqi_circuit_algebraic(
        code, B, v, ell=ELL, use_ancilla=use_ancilla, mcx_mode=mcx_mode,
        with_measurements=True)
    sim = AerSimulator()
    qc = transpile(qc, sim, basis_gates=SIM_BASIS)
    counts = sim.run(qc, shots=SHOTS).result().get_counts()

    tot = wt = popt = 0
    for bs, c in counts.items():
        bits = bs.replace(" ", "")[::-1]
        x = np.array([int(bits[m + i]) for i in range(n)])
        s = int(np.sum((B @ x) % 2 == v))
        tot += c
        wt += s * c
        if opt is not None and s == opt:
            popt += c
    return wt / tot, (popt / tot if opt is not None else float("nan")), opt


def _fidelity_line(label, dev, cz, depth, t2_us):
    """Rough single-line surviving-signal estimate. Labeled as a rough proxy."""
    gate_err = 1 - 0.995                       # per-CZ error proxy
    p_survive_gate = (1 - gate_err) ** cz       # all-CZ-correct proxy
    runtime_ns = depth * 150.0                  # 150 ns per layer proxy
    p_survive_t2 = np.exp(-runtime_ns / (t2_us * 1000.0))
    p = p_survive_gate * p_survive_t2
    verdict = "RUNNABLE (signal survives)" if p > 0.10 else (
        "MARGINAL" if p > 0.01 else "NOT runnable (signal lost)")
    print(f"    [{dev}] {label}: CZ={cz} depth={depth} "
          f"-> P_gate={p_survive_gate:.3f} P_T2={p_survive_t2:.3f} "
          f"P_total~{p:.3f}  => {verdict}   (rough estimate)")


def main():
    print("=" * 100)
    print("ANCILLA-ASSISTED MCX OPTIMIZATION OF THE DQI t=1 DECODE")
    print("=" * 100)
    print("Native 2q = CZ on both targets (IQM square-lattice deg-4; IBM Heron heavy-hex deg-3).")
    print("'+route' columns INCLUDE lattice routing/SWAP overhead; plain columns are basis-only.")
    print(f"Variants: {[v[0] for v in VARIANTS]}   ell={ELL}   shots={SHOTS}")

    best = {}     # per instance: best ancilla variant rows for the fidelity section

    for (mf, t, label) in INSTANCES:
        B, v, code = build_bch_instance(mf, t)
        m, n = B.shape
        print("\n" + "=" * 100)
        print(f"INSTANCE: {label}   ({m} constraints x {n} vars; dual len {code.n})")
        cls = dqi_satisfaction_stats(B, v, code, ELL)
        print(f"  classical DQI mean (ground truth) = {cls['mean_satisfied']:.3f}/{m}"
              f"   random = {m/2:.2f}   brute-force max = {cls['max_satisfied']}")
        print("=" * 100)

        hdr = (f"  {'variant':<13}{'q':>4}"
               f"{'IQM-CZ':>8}{'IQM-d':>7}{'IQM-CZ+rt':>11}{'IQM-d+rt':>10}"
               f"{'IBM-CZ':>8}{'IBM-d':>7}{'IBM-CZ+rt':>11}{'IBM-d+rt':>10}"
               f"{'mean':>8}{'P(opt)':>8}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        baseline_cz = {}
        for (vlabel, use_anc, mode) in VARIANTS:
            qc = build_dqi_circuit_algebraic(
                code, B, v, ell=ELL, use_ancilla=use_anc, mcx_mode=mode)
            iqm = _native(qc, IQM_BASIS)
            iqm_rt = _native(qc, IQM_BASIS, coupling="iqm")
            ibm = _native(qc, IBM_BASIS)
            ibm_rt = _native(qc, IBM_BASIS, coupling="ibm")
            mean, popt, _opt = _simulate(B, v, code, use_anc, mode)

            print(f"  {vlabel:<13}{qc.num_qubits:>4}"
                  f"{iqm['2q_gates']:>8}{iqm['depth']:>7}"
                  f"{iqm_rt['2q_gates']:>11}{iqm_rt['depth']:>10}"
                  f"{ibm['2q_gates']:>8}{ibm['depth']:>7}"
                  f"{ibm_rt['2q_gates']:>11}{ibm_rt['depth']:>10}"
                  f"{mean:>8.3f}{popt:>8.3f}")

            if vlabel == "ancilla-free":
                baseline_cz = dict(iqm_cz=iqm['2q_gates'], iqm_d=iqm['depth'],
                                   ibm_cz=ibm['2q_gates'], ibm_d=ibm['depth'])
            # track the best ancilla variant by IQM CZ
            if use_anc:
                key = best.get(label, {}).get("iqm_cz", 1e9)
                if iqm['2q_gates'] < key:
                    best[label] = dict(
                        variant=vlabel,
                        iqm_cz=iqm['2q_gates'], iqm_d=iqm['depth'],
                        ibm_cz=ibm['2q_gates'], ibm_d=ibm['depth'],
                        iqm_cz_rt=iqm_rt['2q_gates'], iqm_d_rt=iqm_rt['depth'],
                        ibm_cz_rt=ibm_rt['2q_gates'], ibm_d_rt=ibm_rt['depth'])

        # before/after deltas vs ancilla-free baseline
        b = best[label]
        def pct(a, c): return f"-{100*(a-c)/a:.0f}%" if a else "n/a"
        print(f"\n  BEST ancilla variant = '{b['variant']}'  (vs ancilla-free, no routing):")
        print(f"    IQM CZ {baseline_cz['iqm_cz']} -> {b['iqm_cz']} "
              f"({pct(baseline_cz['iqm_cz'], b['iqm_cz'])}),  "
              f"depth {baseline_cz['iqm_d']} -> {b['iqm_d']} "
              f"({pct(baseline_cz['iqm_d'], b['iqm_d'])})")
        print(f"    IBM CZ {baseline_cz['ibm_cz']} -> {b['ibm_cz']} "
              f"({pct(baseline_cz['ibm_cz'], b['ibm_cz'])}),  "
              f"depth {baseline_cz['ibm_d']} -> {b['ibm_d']} "
              f"({pct(baseline_cz['ibm_d'], b['ibm_d'])})")

    # ---- projected runnability per device per best variant ----
    print("\n" + "=" * 100)
    print("PROJECTED RUNNABILITY (rough estimate): CZ error proxy 0.5%/CZ; "
          "150ns/layer vs T2 ~30us (IQM) / ~100us (IBM)")
    print("=" * 100)
    for (mf, t, label) in INSTANCES:
        b = best[label]
        print(f"  {label}  -- best variant '{b['variant']}' (numbers WITHOUT routing):")
        _fidelity_line(b['variant'], "IQM", b['iqm_cz'], b['iqm_d'], t2_us=30)
        _fidelity_line(b['variant'], "IBM", b['ibm_cz'], b['ibm_d'], t2_us=100)
        print(f"  {label}  -- best variant '{b['variant']}' (numbers WITH lattice routing):")
        _fidelity_line(b['variant'] + "+rt", "IQM", b['iqm_cz_rt'], b['iqm_d_rt'], t2_us=30)
        _fidelity_line(b['variant'] + "+rt", "IBM", b['ibm_cz_rt'], b['ibm_d_rt'], t2_us=100)


if __name__ == "__main__":
    main()
