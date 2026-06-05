"""LUMI bounded CPU sweep for DQI — PART A (scaling) + PART B (genuine portfolio under BP).

This is the LUMI-targeted sweep described in the project plan. It runs entirely on
CPU (Qiskit Aer statevector) and reuses the existing package API; it adds no new
dependencies. Two parts:

PART A — decoder x size x ell scaling:
  decoders     : BP (bp_iters=1), algebraic-t1 v-chain, GJE control
  instances    : Hamming/BCH duals build_bch_instance(m_field, 1), m_field in {3,4,5}
                 -> dual-code lengths 7, 15, 31.
  SIMULATE where qubits <= SIM_QUBIT_CAP (28); else record gate-count/depth ONLY,
  labeled "not simulated" (count-only). length-31 and any BP circuit > cap are
  count-only.
  ell in {1,2,3}. NOTE: algebraic t=1 is exact only at the correction radius
  (ell=1); ell>1 is reported honestly (the t=1 circuit decode is unchanged, so the
  measured mean is what the t=1 circuit actually produces, not a t>=2 guarantee).
  Per config: decoder, length, n, ell, qubits, IQM-CZ, IQM-depth, routed-CZ,
  routed-depth, simulated mean-satisfied, P(optimum), random baseline.

PART B — does a GENUINE portfolio amplify under the ACTUAL BP circuit?
  Build small genuine portfolios (6, 7 assets) from the real factor-model universe,
  sized so the BP circuit stays <= 28 qubits. Because BP qubits scale as ~2*m + n,
  the full constraint-family encoding (33x13) is far too large; we therefore use a
  sub-universe of the first k assets AND reduce the constraint families (weight-2
  diversify/redundant core only, red_thresh tuned so a non-trivial frustrated dual
  survives, no sector/return rows) to fit. This downsizing is stated in the output.
  We run the REAL BP circuit (build_dqi_circuit), simulate it, and report measured
  mean-satisfied vs random vs brute-force optimum at ell in {1,2,3}. The GJE control
  is run on the SAME instance (expected flat) to attribute amplification to the
  decoder. This is the actual circuit, NOT the analytic optimal-poly weighting, so
  it settles whether the prior "de-amplification" was a weighting artifact.

Run on LUMI inside the container:
  export PATH=<container>/bin:$PATH
  export PYTHONPATH=<repo>
  python scripts/lumi_sweep.py --out artifacts/lumi/sweep_results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from collections import Counter

import numpy as np
from qiskit import transpile
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator

from dqi_portfolio import (
    build_bch_instance,
    build_dqi_circuit,
    build_dqi_circuit_algebraic,
    build_dqi_circuit_gje,
    dqi_satisfaction_stats,
    gate_stats,
    build_universe,
    encode_portfolio_xorsat,
    dual_code_distance,
    brute_force_maxsat,
)

warnings.filterwarnings("ignore")

IQM_BASIS = ["cz", "rz", "rx", "ry"]                 # IQM square-lattice, CZ-native
SIM_BASIS = ["cx", "rz", "rx", "ry", "h", "x"]       # AerSimulator-friendly
SIM_QUBIT_CAP = 28                                   # statevector ceiling on a CPU node
SHOTS = 16384


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def iqm_stats(qc):
    """Transpiled-to-IQM (no routing) gate stats."""
    return gate_stats(transpile(qc, basis_gates=IQM_BASIS, optimization_level=3))


def iqm_routed_stats(qc):
    """Transpiled to IQM basis WITH a square-lattice coupling map (routing/SWAPs)."""
    nq = qc.num_qubits
    side = math.ceil(math.sqrt(nq))
    cm = CouplingMap.from_grid(side, side)
    return gate_stats(transpile(qc, basis_gates=IQM_BASIS, coupling_map=cm,
                                optimization_level=3))


def simulate_mean(qc_meas, m, n, B, v):
    """Simulate a measured circuit; return (mean_satisfied, P(optimum), hist).

    The solution register is x = qubits [m, m+n). For every shot we read those n
    bits, compute satisfied-count vs B x = v, and average. P(optimum) is the shot
    fraction that hit the brute-force max satisfied count.
    """
    sim = AerSimulator()
    qct = transpile(qc_meas, sim, basis_gates=SIM_BASIS)
    counts = sim.run(qct, shots=SHOTS).result().get_counts()
    tot = wt = 0
    hist = Counter()
    # brute force optimum (n small here)
    bf = brute_force_maxsat(B, v)
    opt = bf["count_satisfied"]
    p_opt_shots = 0
    for bs, c in counts.items():
        bits = bs.replace(" ", "")[::-1]
        x = np.array([int(bits[m + i]) for i in range(n)])
        s = int(np.sum((B @ x) % 2 == v))
        tot += c
        wt += s * c
        hist[s] += c
        if s == opt:
            p_opt_shots += c
    return wt / tot, p_opt_shots / tot, dict(hist), opt


def sub_universe(uni, idx):
    """Genuine sub-portfolio: restrict the real factor-model universe to assets idx."""
    idx = list(idx)
    return {
        "tickers": [uni["tickers"][i] for i in idx],
        "sectors": [uni["sectors"][i] for i in idx],
        "sector_names": sorted(set(uni["sectors"][i] for i in idx)),
        "sec_idx": {},
        "mu": uni["mu"][idx],
        "corr": uni["corr"][np.ix_(idx, idx)],
        "n": len(idx),
        "seed": uni["seed"],
        "label": f"SUB[{idx[0]}:{idx[-1]+1}] of synthetic factor model",
    }


def bp_qubit_estimate(B):
    """BP circuit qubit count = (1+1)*m + n + 2*ceil(log2(tmax+1)), bp_iters=1."""
    m, n = B.shape
    tmax = int(max(B.sum(axis=1))) if m else 0
    return 2 * m + n + 2 * math.ceil(math.log2(tmax + 1)) if m else 0


# ---------------------------------------------------------------------------
# PART A — decoder x size x ell scaling
# ---------------------------------------------------------------------------
def part_a():
    print("\n" + "#" * 88)
    print("# PART A — decoder x size x ell SCALING (BCH/Hamming duals, m_field in {3,4,5})")
    print("#" * 88)
    rows = []
    for m_field in (3, 4, 5):
        B, v, code = build_bch_instance(m_field, 1)
        m, n = B.shape          # m = dual length, n = #checks (solution vars)
        for ell in (1, 2, 3):
            # random baseline & brute-force optimum (n small -> cheap)
            rand = m / 2.0
            bf = brute_force_maxsat(B, v)
            opt = bf["count_satisfied"]

            for decoder in ("BP", "algebraic-t1", "GJE"):
                rec = {
                    "part": "A", "decoder": decoder, "length": m, "n": n,
                    "ell": ell, "random_baseline": rand, "brute_force_opt": opt,
                }
                try:
                    if decoder == "BP":
                        qc = build_dqi_circuit(B, v, ell=ell, bp_iters=1)
                        qc_meas = build_dqi_circuit(B, v, ell=ell, bp_iters=1,
                                                    with_measurements=True)
                    elif decoder == "algebraic-t1":
                        qc = build_dqi_circuit_algebraic(
                            code, B, v, ell=ell, use_ancilla=True, mcx_mode="v-chain")
                        qc_meas = build_dqi_circuit_algebraic(
                            code, B, v, ell=ell, use_ancilla=True, mcx_mode="v-chain",
                            with_measurements=True)
                    else:  # GJE
                        qc = build_dqi_circuit_gje(B, v, ell=ell)
                        qc_meas = build_dqi_circuit_gje(B, v, ell=ell,
                                                        with_measurements=True)

                    nq = qc.num_qubits
                    iqm = iqm_stats(qc)
                    routed = iqm_routed_stats(qc)
                    rec.update({
                        "qubits": nq,
                        "iqm_cz": iqm["2q_gates"], "iqm_depth": iqm["depth"],
                        "routed_cz": routed["2q_gates"], "routed_depth": routed["depth"],
                    })

                    if nq <= SIM_QUBIT_CAP:
                        mean, p_opt, _, _opt = simulate_mean(qc_meas, m, n, B, v)
                        rec.update({"simulated": True, "mean_satisfied": mean,
                                    "p_optimum": p_opt})
                    else:
                        # too big to statevector-simulate: gate-count/depth only.
                        rec.update({"simulated": False, "mean_satisfied": None,
                                    "p_optimum": None,
                                    "note": "not simulated (qubits>%d)" % SIM_QUBIT_CAP})
                except Exception as e:  # record the failure rather than crash the sweep
                    rec.update({"error": f"{type(e).__name__}: {e}"})
                rows.append(rec)
                _print_a_row(rec)
    return rows


def _print_a_row(rec):
    if "error" in rec:
        print(f"  [{rec['decoder']:>12}] len={rec['length']:>2} ell={rec['ell']} "
              f"ERROR: {rec['error']}")
        return
    sim = (f"mean={rec['mean_satisfied']:.3f}/{rec['length']} "
           f"P(opt)={rec['p_optimum']:.3f}" if rec.get("simulated")
           else f"NOT SIMULATED ({rec.get('note','')})")
    print(f"  [{rec['decoder']:>12}] len={rec['length']:>2} n={rec['n']} "
          f"ell={rec['ell']} q={rec['qubits']:>2}  "
          f"IQM-CZ={rec['iqm_cz']:>4}(d{rec['iqm_depth']:>4}) "
          f"routed-CZ={rec['routed_cz']:>4}(d{rec['routed_depth']:>4})  "
          f"rand={rec['random_baseline']:.1f} opt={rec['brute_force_opt']}  {sim}")


# ---------------------------------------------------------------------------
# PART B — genuine portfolio under the ACTUAL BP circuit
# ---------------------------------------------------------------------------
# config tuned (probed on LUMI) so the BP circuit stays <= 28q while the dual
# code is still non-trivial (dmin>=3) and frustrated (brute opt < m).
PORTFOLIO_CFGS = [
    {"k": 6, "div_thresh": -0.05, "red_thresh": 0.64},
    {"k": 7, "div_thresh": -0.05, "red_thresh": 0.64},
]


def part_b():
    print("\n" + "#" * 88)
    print("# PART B — does a GENUINE portfolio AMPLIFY under the ACTUAL BP circuit?")
    print("#" * 88)
    print("# (real factor-model sub-universe; constraint families reduced to weight-2")
    print("#  diversify/redundant core so the BP circuit fits <=28 qubits — stated honestly)")
    uni = build_universe()
    rows = []
    for cfg in PORTFOLIO_CFGS:
        k = cfg["k"]
        su = sub_universe(uni, range(k))
        enc = encode_portfolio_xorsat(
            su, div_thresh=cfg["div_thresh"], red_thresh=cfg["red_thresh"],
            add_sector_parity=False, add_return_soft=False)
        B, v = enc["B"], enc["v"]
        m, n = B.shape
        d = dual_code_distance(B)
        bf = brute_force_maxsat(B, v)
        bpq = bp_qubit_estimate(B)
        tickers = su["tickers"]
        print(f"\n  --- GENUINE portfolio: {k} assets ({', '.join(tickers)}) ---")
        print(f"      encoded B = {m} constraints x {n} assets (weight-2 core, "
              f"red_thresh={cfg['red_thresh']})")
        print(f"      dual code: dim={d['dual_dim']} dmin={d['dual_min_distance']}; "
              f"brute-force optimum={bf['count_satisfied']}/{m} (frustrated: "
              f"{bf['count_satisfied'] < m}); random={m/2:.2f}/{m}; BP qubits~{bpq}")

        for ell in (1, 2, 3):
            for decoder in ("BP", "GJE"):
                rec = {"part": "B", "k": k, "decoder": decoder, "length": m,
                       "n": n, "ell": ell, "random_baseline": m / 2.0,
                       "brute_force_opt": int(bf["count_satisfied"]),
                       "dual_dim": d["dual_dim"],
                       "dual_dmin": d["dual_min_distance"],
                       "tickers": tickers}
                try:
                    if decoder == "BP":
                        qc = build_dqi_circuit(B, v, ell=ell, bp_iters=1)
                        qc_meas = build_dqi_circuit(B, v, ell=ell, bp_iters=1,
                                                    with_measurements=True)
                    else:
                        qc = build_dqi_circuit_gje(B, v, ell=ell)
                        qc_meas = build_dqi_circuit_gje(B, v, ell=ell,
                                                        with_measurements=True)
                    nq = qc.num_qubits
                    iqm = iqm_stats(qc)
                    rec.update({"qubits": nq, "iqm_cz": iqm["2q_gates"],
                                "iqm_depth": iqm["depth"]})
                    if nq <= SIM_QUBIT_CAP:
                        mean, p_opt, _, _opt = simulate_mean(qc_meas, m, n, B, v)
                        rec.update({"simulated": True, "mean_satisfied": mean,
                                    "p_optimum": p_opt})
                    else:
                        rec.update({"simulated": False, "mean_satisfied": None,
                                    "p_optimum": None,
                                    "note": "not simulated (qubits>%d)" % SIM_QUBIT_CAP})
                except Exception as e:
                    rec.update({"error": f"{type(e).__name__}: {e}"})
                rows.append(rec)
                _print_b_row(rec)
    return rows


def _print_b_row(rec):
    if "error" in rec:
        print(f"      [{rec['decoder']:>3}] ell={rec['ell']} ERROR: {rec['error']}")
        return
    m = rec["length"]
    if rec.get("simulated"):
        rnd = rec["random_baseline"]
        verdict = ("AMPLIFIES" if rec["mean_satisfied"] > rnd + 0.15 else
                   "flat (~random)" if rec["mean_satisfied"] > rnd - 0.15 else
                   "DE-amplifies")
        sim = (f"sim mean={rec['mean_satisfied']:.3f}/{m} "
               f"P(opt)={rec['p_optimum']:.3f}  -> {verdict}")
    else:
        sim = f"NOT SIMULATED ({rec.get('note','')})"
    print(f"      [{rec['decoder']:>3}] ell={rec['ell']} q={rec['qubits']:>2} "
          f"IQM-CZ={rec['iqm_cz']:>4}(d{rec['iqm_depth']:>4})  {sim}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/lumi/sweep_results",
                    help="output path stem (writes .json and .csv)")
    args = ap.parse_args()

    t0 = time.time()
    a_rows = part_a()
    b_rows = part_b()
    elapsed = time.time() - t0

    all_rows = a_rows + b_rows
    out_stem = args.out
    os.makedirs(os.path.dirname(out_stem) or ".", exist_ok=True)

    with open(out_stem + ".json", "w") as f:
        json.dump({"elapsed_sec": elapsed, "shots": SHOTS,
                   "sim_qubit_cap": SIM_QUBIT_CAP, "rows": all_rows}, f, indent=2,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    # flat CSV
    cols = ["part", "decoder", "k", "length", "n", "ell", "qubits", "iqm_cz",
            "iqm_depth", "routed_cz", "routed_depth", "simulated",
            "mean_satisfied", "p_optimum", "random_baseline", "brute_force_opt",
            "dual_dim", "dual_dmin", "note", "error"]
    with open(out_stem + ".csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in all_rows:
            f.write(",".join(str(r.get(c, "")) for c in cols) + "\n")

    print("\n" + "=" * 88)
    print(f"DONE in {elapsed:.1f}s. Wrote {out_stem}.json and {out_stem}.csv "
          f"({len(all_rows)} rows).")
    print("=" * 88)


if __name__ == "__main__":
    main()
