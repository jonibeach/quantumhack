"""Gate-reduction study: DQI circuits through UCC vs Qiskit, plus algorithmic levers.

Run:  uv run python scripts/ucc_gate_reduction.py

Findings (see comments at bottom):
  * Gate-level compilers (UCC, Qiskit L3) cannot reduce DQI's 2q-gate count.
  * The real levers are algorithmic: bp_iters (dominant), ell, and the size/sparsity of B.
"""

import numpy as np
from qiskit import transpile

from dqi_portfolio import build_dqi_circuit, compile_with_ucc, gate_stats

# IQM-native two-qubit gate is CZ, so we report everything in a CZ basis.
IQM_BASIS = ["cz", "rz", "rx", "ry"]

# A sparse (LDPC-like) 6x4 max-XORSAT instance -> 20 qubits at bp_iters=1.
B = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1],
              [1, 0, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]])
V = np.array([0, 1, 1, 0, 1, 0])


def _row(name, c):
    s = gate_stats(c)
    print(f"{name:<24} gates={s['gates']:>5}  2q={s['2q_gates']:>4}  depth={s['depth']:>5}")


def compiler_shootout():
    print("=== Compiler shootout (ell=2, bp=1, 20 qubits) ===")
    qc = build_dqi_circuit(B, V, ell=2, bp_iters=1)
    _row("raw (bcg output)", qc)
    _row("qiskit L3 (cx)", transpile(qc, basis_gates=["cx", "rz", "rx", "ry", "h"], optimization_level=3))
    _row("ucc default", compile_with_ucc(qc))
    _row("qiskit L3 (cz/IQM)", transpile(qc, basis_gates=IQM_BASIS, optimization_level=3))
    _row("ucc (cz gateset)", compile_with_ucc(qc, target_gateset={"cz", "rz", "rx", "ry"}))


def algorithmic_sweep():
    print("\n=== Algorithmic levers (2q gates in CZ basis, Qiskit L3) ===")
    print(f"{'ell':>3} {'bp':>3} | {'qubits':>6} {'2q':>5} {'depth':>6}")
    print("-" * 32)
    for ell in (1, 2, 3):
        for bp in (1, 2):
            qc = build_dqi_circuit(B, V, ell=ell, bp_iters=bp)
            t = transpile(qc, basis_gates=IQM_BASIS, optimization_level=3)
            s = gate_stats(t)
            print(f"{ell:>3} {bp:>3} | {qc.num_qubits:>6} {s['2q_gates']:>5} {s['depth']:>6}")


if __name__ == "__main__":
    compiler_shootout()
    algorithmic_sweep()

# ---------------------------------------------------------------------------
# CONCLUSION
# ---------------------------------------------------------------------------
# 2q-gate count is ~509 regardless of compiler (raw 511, Qiskit L3 509, UCC 509).
# UCC *inflates* total gates/depth here because the BCG belief-propagation decoder
# is already 2q-lean; UCC's value shows up on circuits with redundant 2q gates.
#
# What actually reduces cost:
#   bp_iters: 1 -> 2 roughly DOUBLES 2q gates (472 -> 946) and adds m qubits. Keep bp=1.
#   ell:      minor (472 / 509 / 539 for ell=1/2/3 at bp=1).
#   size of B: the dominant lever. Even a 3x3 instance is ~235 2q gates.
#
# => For an IQM hero run, the BP decoder is too deep. Options: shrink B drastically,
#    or swap to a lighter decoder (Gauss-Jordan / USD from external/DQI-Circuit).
