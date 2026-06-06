"""Generate circuit diagrams + structural information sheet for the 7-bond
immunization DQI circuit.

Reproduce with:  uv run python notes/circuit_diagrams/_gen.py

Outputs (this directory):
  circuit_full.png       — full structured circuit (text->PNG, mpl drawer needs pylatexenc which is not installed)
  circuit_full.txt       — ASCII text rendering
  circuit_decomposed.png — circuit after 2 levels of .decompose() (text->PNG)
  circuit_basis.png      — fully transpiled to IQM basis [cz,rz,rx,ry] (text->PNG)
  stages.md              — full structural writeup with measured numbers
  README.md              — quick-reference overview

All numbers reported come from this script — re-run it to verify.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

# Make sure repo root is importable when running this file directly.
HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))

from dqi_portfolio import (  # noqa: E402
    build_dqi_circuit,
    build_dqi_circuit_algebraic,
    build_immunization_instance,
    dqi_satisfaction_stats,
    gate_stats,
)

IQM_BASIS = ["cz", "rz", "rx", "ry"]
SIM_BASIS = ["cx", "rz", "rx", "ry", "h", "x"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def text_to_png(text: str, out_path: Path, title: str = "", dpi: int = 200,
                font_size: float = 7.0):
    """Render a (potentially wide) monospace text block to a PNG via matplotlib.

    Used because qiskit's mpl drawer requires pylatexenc which is not in this
    project's environment. We use matplotlib directly with a monospace font and
    size the figure so each line and character is legible.

    Sizing strategy: at fontsize F (pt) and 72 pt/inch, each monospace char is
    ~0.6*F/72 inches wide and each line is ~F/72 inches tall. We choose figure
    size from that so chars and lines are NOT squashed.
    """
    lines = text.split("\n")
    n_lines = len(lines)
    max_w = max((len(l) for l in lines), default=1)
    char_w_in = 0.6 * font_size / 72.0
    line_h_in = 1.25 * font_size / 72.0
    fig_w = max(8.0, max_w * char_w_in + 1.0)
    fig_h = max(3.0, n_lines * line_h_in + 0.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    ax.text(
        0.0, 1.0, text,
        family="monospace", fontsize=font_size,
        verticalalignment="top", horizontalalignment="left",
        transform=ax.transAxes,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def stage_circuits(code, B, v, ell=1):
    """Build circuits that contain stages 1..k cumulatively, for k = 1..5.

    Used to extract per-stage gate-count contributions by differencing.
    Mirrors the layout of build_dqi_circuit_algebraic (t==1, use_ancilla=True,
    v-chain) so the totals match the full builder.
    """
    from qiskit import QuantumCircuit, QuantumRegister
    import dqi_portfolio._vendor  # noqa: F401  -- sets sys.path
    from src.dqi.qiskit import UnaryAmplitudeEncoding, UnkGate
    from dqi_portfolio.dqi_algebraic import (
        _append_hamming_decode_ancilla,
        _optimal_poly_weights,
    )
    import math

    B_arr = np.asarray(B, dtype=int) % 2
    m, n = B_arr.shape
    w = _optimal_poly_weights(m, ell)
    target = 1 << math.ceil(math.log2(len(w))) if len(w) > 1 else 1
    w_pad = np.zeros(target)
    w_pad[: len(w)] = np.abs(w)
    w_pad = w_pad / np.linalg.norm(w_pad)

    use_anc = code.t == 1 and n >= 3
    n_anc = max(n - 2, 1) if use_anc else 0

    def fresh():
        y_reg = QuantumRegister(m, name="y")
        x_reg = QuantumRegister(n, name="x")
        if use_anc:
            a_reg = QuantumRegister(n_anc, name="anc")
            return QuantumCircuit(y_reg, x_reg, a_reg), (y_reg, x_reg, a_reg)
        return QuantumCircuit(y_reg, x_reg), (y_reg, x_reg, None)

    def add_stage_1(qc):
        qc.append(
            UnaryAmplitudeEncoding(m, w_pad[:m] / (np.linalg.norm(w_pad[:m]) or 1)),
            range(m),
        )
        qc.append(UnkGate(m, ell), range(m))

    def add_stage_2(qc):
        v_arr = np.asarray(v, dtype=int) % 2
        for j in np.nonzero(v_arr)[0]:
            qc.z(int(j))

    def add_stage_3(qc):
        for j in range(m):
            for i in range(n):
                if B_arr[j, i]:
                    qc.cx(j, m + i)

    def add_stage_4(qc):
        if use_anc:
            anc_idx = [m + n + i for i in range(n_anc)]
            _append_hamming_decode_ancilla(
                qc, code, y_offset=0, x_offset=m, n_vars=n,
                anc_idx=anc_idx, mcx_mode="v-chain",
            )
        else:
            from dqi_portfolio.dqi_algebraic import _append_hamming_decode
            _append_hamming_decode(qc, code, y_offset=0, x_offset=m, n_vars=n)

    def add_stage_5(qc):
        for i in range(n):
            qc.h(m + i)

    stages = [add_stage_1, add_stage_2, add_stage_3, add_stage_4, add_stage_5]
    cumulative = []
    for k in range(1, 6):
        qc, _ = fresh()
        for fn in stages[:k]:
            fn(qc)
        cumulative.append(qc)
    return cumulative


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    print("[1/8] Building immunization instance (m_field=3, t=1) ...")
    B, v, code, ladder = build_immunization_instance(m_field=3, t=1, seed=0)
    m, n = B.shape
    print(f"      B shape {B.shape}, v = {v.tolist()}")
    print(f"      ladder: {ladder.n} bonds over GF(2^{ladder.m_field})")

    print("[2/8] Building full algebraic DQI circuit (ell=1, ancilla v-chain) ...")
    qc = build_dqi_circuit_algebraic(
        code, B, v, ell=1, use_ancilla=True, mcx_mode="v-chain",
        with_measurements=False,
    )
    raw = gate_stats(qc)
    print(f"      raw: {raw['qubits']}q  {raw['2q_gates']} 2q  depth {raw['depth']}  ops {raw['ops']}")

    print("[3/8] Transpiling to IQM basis [cz,rz,rx,ry], opt level 3 ...")
    qc_iqm = transpile(qc, basis_gates=IQM_BASIS, optimization_level=3)
    iqm = gate_stats(qc_iqm)
    print(f"      IQM: {iqm['qubits']}q  {iqm['2q_gates']} CZ  depth {iqm['depth']}  ops {iqm['ops']}")

    print("[4/8] Routing on a generic square lattice CouplingMap.from_grid ...")
    side = int(np.ceil(np.sqrt(qc.num_qubits)))
    cmap = CouplingMap.from_grid(side, side)
    qc_routed = transpile(
        qc, basis_gates=IQM_BASIS, optimization_level=3,
        coupling_map=cmap,
    )
    routed = gate_stats(qc_routed)
    print(f"      routed ({side}x{side}): {routed['qubits']}q  {routed['2q_gates']} CZ  depth {routed['depth']}")

    print("[5/8] One-level and two-level decomposition ...")
    qc_dec1 = qc.decompose()
    qc_dec2 = qc_dec1.decompose()
    dec1 = gate_stats(qc_dec1)
    dec2 = gate_stats(qc_dec2)
    print(f"      .decompose() x1: {dec1['qubits']}q  {dec1['2q_gates']} 2q  depth {dec1['depth']}")
    print(f"      .decompose() x2: {dec2['qubits']}q  {dec2['2q_gates']} 2q  depth {dec2['depth']}")

    print("[6/8] Per-stage cumulative counts ...")
    cumulative = stage_circuits(code, B, v, ell=1)
    stage_names = ["Dicke prep", "phase v", "B^T y", "algebraic decode", "Hadamard out"]
    per_stage_rows = []
    prev = {"gates": 0, "2q_gates": 0, "depth": 0}
    for k, qc_k in enumerate(cumulative):
        s_raw = gate_stats(qc_k)
        qc_k_iqm = transpile(qc_k, basis_gates=IQM_BASIS, optimization_level=3)
        s_iqm = gate_stats(qc_k_iqm)
        delta_gates = s_raw["gates"] - prev["gates"]
        delta_2q = s_raw["2q_gates"] - prev["2q_gates"]
        delta_depth = s_raw["depth"] - prev["depth"]
        per_stage_rows.append({
            "stage": stage_names[k],
            "raw_total_gates": s_raw["gates"],
            "raw_total_2q": s_raw["2q_gates"],
            "raw_total_depth": s_raw["depth"],
            "iqm_total_cz": s_iqm["2q_gates"],
            "iqm_total_depth": s_iqm["depth"],
            "delta_gates_raw": delta_gates,
            "delta_2q_raw": delta_2q,
            "delta_depth_raw": delta_depth,
            "ops": dict(s_raw["ops"]),
        })
        prev = s_raw

    print("[7/8] BP regime (build_dqi_circuit) for the same instance ...")
    try:
        qc_bp = build_dqi_circuit(B, v, ell=1, bp_iters=1)
        bp_raw = gate_stats(qc_bp)
        qc_bp_iqm = transpile(qc_bp, basis_gates=IQM_BASIS, optimization_level=3)
        bp_iqm = gate_stats(qc_bp_iqm)
        print(f"      BP raw: {bp_raw['qubits']}q  {bp_raw['2q_gates']} 2q  depth {bp_raw['depth']}")
        print(f"      BP IQM: {bp_iqm['qubits']}q  {bp_iqm['2q_gates']} CZ  depth {bp_iqm['depth']}")
    except Exception as e:
        print(f"      BP build failed: {e}")
        bp_raw = bp_iqm = None

    print("[8/8] Simulating algebraic circuit for mean satisfied / P(opt) ...")
    from qiskit_aer import AerSimulator
    qc_meas = build_dqi_circuit_algebraic(
        code, B, v, ell=1, use_ancilla=True, mcx_mode="v-chain",
        with_measurements=True,
    )
    sim = AerSimulator()
    qct = transpile(qc_meas, sim, basis_gates=SIM_BASIS)
    counts = sim.run(qct, shots=16384).result().get_counts()
    tot = wt = 0
    hist = {}
    for bs, c in counts.items():
        bits = bs.replace(" ", "")[::-1]
        x = np.array([int(bits[m + i]) for i in range(n)])
        s = int(np.sum((B @ x) % 2 == v))
        hist[s] = hist.get(s, 0) + c
        tot += c
        wt += s * c
    mean_sim = wt / tot
    hist_p = {k: v_ / tot for k, v_ in hist.items()}
    st = dqi_satisfaction_stats(B, v, code, 1)
    opt = st["max_satisfied"]
    p_opt = hist_p.get(opt, 0.0)
    print(f"      simulated mean satisfied = {mean_sim:.3f}/{m},  P(opt={opt}/{m}) = {p_opt:.3f}")
    print(f"      classical predicts mean = {st['mean_satisfied']:.3f}/{m}")

    # ----------------------------------------------------------- diagrams
    print("\nDrawing diagrams ...")
    # ASCII rendering for the file (fold=120 = copy-pasteable width).
    full_txt_fold = str(qc.draw(output="text", fold=120))
    (HERE / "circuit_full.txt").write_text(full_txt_fold)

    # 1) Full structured circuit -> PNG. Use fold=-1 (single uninterrupted
    # row) so the picture reads left-to-right end-to-end.
    full_txt_nofold = str(qc.draw(output="text", fold=-1))
    text_to_png(
        full_txt_nofold, HERE / "circuit_full.png",
        title="DQI 7-bond immunization circuit (structured, custom-gate boxes intact)",
        font_size=7.0,
    )

    # 3) decomposed (two levels) — fold=-1 single row.
    dec_txt = str(qc_dec2.draw(output="text", fold=-1))
    text_to_png(
        dec_txt, HERE / "circuit_decomposed.png",
        title="DQI 7-bond immunization circuit — decomposed x2 (CX/H/Rz visible, blocks still readable)",
        font_size=6.0,
    )

    # 4) basis (transpiled to IQM) — fold=-1 single row; this is dense by design.
    basis_txt = str(qc_iqm.draw(output="text", fold=-1))
    text_to_png(
        basis_txt, HERE / "circuit_basis.png",
        title="DQI 7-bond immunization circuit — IQM basis [cz,rz,rx,ry], opt level 3 (hardware view)",
        font_size=5.0,
    )

    # ----------------------------------------------------------- register info
    qregs_info = []
    for reg in qc.qregs:
        qregs_info.append({"name": reg.name, "size": reg.size})

    # ----------------------------------------------------------- stages.md
    print("Writing stages.md ...")
    md = build_stages_md(
        code=code, ladder=ladder, B=B, v=v,
        qregs_info=qregs_info,
        raw=raw, iqm=iqm, routed=routed,
        dec1=dec1, dec2=dec2, cmap_side=side,
        per_stage_rows=per_stage_rows,
        bp_raw=bp_raw, bp_iqm=bp_iqm,
        mean_sim=mean_sim, p_opt=p_opt, opt=opt, hist_p=hist_p,
        classical_mean=st["mean_satisfied"],
    )
    (HERE / "stages.md").write_text(md)

    # ----------------------------------------------------------- README.md
    print("Writing README.md ...")
    readme = build_readme(
        raw=raw, iqm=iqm, routed=routed, cmap_side=side,
        mean_sim=mean_sim, opt=opt, p_opt=p_opt, m=m,
    )
    (HERE / "README.md").write_text(readme)

    print("\nDone. Files in", HERE)
    for p in sorted(HERE.iterdir()):
        if p.name.startswith("_gen"):
            continue
        print(f"  {p.name:30s}  {p.stat().st_size:>9d} bytes")


def build_stages_md(*, code, ladder, B, v, qregs_info, raw, iqm, routed,
                    dec1, dec2, cmap_side, per_stage_rows, bp_raw, bp_iqm,
                    mean_sim, p_opt, opt, hist_p, classical_mean):
    m, n = B.shape
    lines = []
    a = lines.append

    a("# DQI 7-bond immunization circuit — structural information sheet")
    a("")
    a("All numbers in this file are measured by `notes/circuit_diagrams/_gen.py` "
      "from the actual circuit object — re-run it to regenerate.")
    a("")
    a("## 1. Instance summary")
    a("")
    a(f"- Field: GF(2^{code.m})  (m_field = {code.m})")
    a(f"- Code: binary BCH(n={code.n}, k={code.n - code.H.shape[0]}) = Hamming(7,4); "
      f"correction radius t = {code.t}; designed min distance dmin = {code.dmin}.")
    a(f"- DQI constraint matrix shape: B = {B.shape}  (m = {m} constraints, n = {n} variables).")
    a(f"  B = H.T where H is the BCH parity check; column j of H is the bit-expansion "
      f"of locator alpha^j in GF(2^{code.m}).")
    a(f"- Liability target syndrome v = {v.tolist()}.")
    a(f"- DQI degree ell = 1 (single-error / single-odd-bond regime).")
    a("")
    a("### Bond ladder (synthetic, fixed seed)")
    a("")
    a("| bond i | maturity (yr) | locator alpha^i | GF(8) value |")
    a("|--------|---------------|-----------------|-------------|")
    for i in range(ladder.n):
        a(f"| {i} | {ladder.maturities[i]:.3f} | alpha^{i} | "
          f"{ladder.locators[i]} |")
    a("")
    a("Bond i is mapped to locator alpha^i — the standard RS/BCH evaluation-points "
      "choice. The maturity order carries into the code (sort by maturity -> assign "
      "alpha^i in that order). This is the only place finance touches the field.")
    a("")
    a("## 2. Register layout")
    a("")
    a("The full circuit allocates the following quantum registers (`qc.qregs`):")
    a("")
    a("| name | size | physical role |")
    a("|------|------|---------------|")
    role = {
        "y": "Error / dual-codeword register. Each qubit y[p] is the indicator that "
             "bond position p is in the weight<=ell error pattern. After stage 4 it "
             "is uncomputed back to |0...0>.",
        "x": "Solution register = syndrome variables. Holds B^T y after stage 3; this "
             "is the register that gets the final Hadamards in stage 5 and is "
             "measured for the DQI output bitstring.",
        "anc": "Clean ancilla register for v-chain MCX decomposition (stage 4). "
               "Restored to |0> by every v-chain MCX so it can be reused across all "
               "n positions.",
    }
    for reg in qregs_info:
        a(f"| {reg['name']} | {reg['size']} | {role.get(reg['name'], '?')} |")
    a("")
    a(f"Total qubits: {raw['qubits']} (= {m} y + {n} x + "
      f"{raw['qubits'] - m - n} anc).")
    a("")
    a("## 3. Stage-by-stage table")
    a("")
    a("Five logical stages, exactly mirroring `build_dqi_circuit_algebraic` in "
      "`dqi_portfolio/dqi_algebraic.py`. Counts are CUMULATIVE (stages 1..k built "
      "into a fresh circuit) and DELTA (per-stage contribution).")
    a("")
    a("| # | stage | touches | cum raw gates | cum raw 2q | cum raw depth | "
      "delta gates | delta 2q | delta depth | cum IQM CZ | cum IQM depth |")
    a("|---|-------|---------|---------------|------------|---------------|"
      "-------------|----------|-------------|------------|---------------|")
    stage_touches = {
        "Dicke prep": "y[0..m)",
        "phase v": "y[j] for j in supp(v)",
        "B^T y": "CX y[j] -> x[i] for B[j,i]=1",
        "algebraic decode": "MCX(x register controls) -> y[p], via anc",
        "Hadamard out": "x[0..n)",
    }
    for k, row in enumerate(per_stage_rows, start=1):
        a(f"| {k} | {row['stage']} | {stage_touches[row['stage']]} | "
          f"{row['raw_total_gates']} | {row['raw_total_2q']} | "
          f"{row['raw_total_depth']} | {row['delta_gates_raw']} | "
          f"{row['delta_2q_raw']} | {row['delta_depth_raw']} | "
          f"{row['iqm_total_cz']} | {row['iqm_total_depth']} |")
    a("")
    a("Per-stage raw op breakdown:")
    a("")
    for k, row in enumerate(per_stage_rows, start=1):
        a(f"- stage {k} ({row['stage']}): {row['ops']}")
    a("")
    a("Notes on stage 4 (algebraic decode). This is where most of the CZ live — "
      "for each codeword position p in 0..m-1 we apply a multi-controlled X on y[p] "
      "with controls = x register matched against the bit-expansion of alpha^p "
      "(the syndrome column for that position). Open controls are wrapped with X "
      "gates. The MCX is routed through the v-chain ancilla so each position costs "
      "~linear Toffoli rather than the quadratic blowup of a `mcx_noancilla`. See "
      "`_append_hamming_decode_ancilla` in `dqi_portfolio/dqi_algebraic.py`.")
    a("")
    a("## 4. Totals")
    a("")
    a("Raw circuit (structured, custom-gate boxes intact):")
    a(f"- qubits: {raw['qubits']}")
    a(f"- gates: {raw['gates']}  (ops: {raw['ops']})")
    a(f"- 2-qubit gates: {raw['2q_gates']}")
    a(f"- depth: {raw['depth']}")
    a("")
    a("After one level of `.decompose()`:")
    a(f"- gates: {dec1['gates']}, 2q: {dec1['2q_gates']}, depth: {dec1['depth']}")
    a("After two levels of `.decompose()`:")
    a(f"- gates: {dec2['gates']}, 2q: {dec2['2q_gates']}, depth: {dec2['depth']}")
    a("")
    a("Transpiled to IQM basis [cz, rz, rx, ry] at optimization_level=3:")
    a(f"- qubits: {iqm['qubits']}")
    a(f"- total gates: {iqm['gates']}  (ops: {iqm['ops']})")
    a(f"- CZ count: {iqm['2q_gates']}")
    a(f"- depth: {iqm['depth']}")
    a("")
    a(f"Routed on a generic {cmap_side}x{cmap_side} square lattice "
      f"(CouplingMap.from_grid):")
    a(f"- CZ count: {routed['2q_gates']}")
    a(f"- depth: {routed['depth']}")
    a("")
    a("Routing adds SWAP overhead — the routed CZ count is the SWAP-decomposed cost "
      "of running the all-to-all logical circuit on a nearest-neighbour grid.")
    a("")
    a("## 5. Simulation result")
    a(f"- DQI simulated mean satisfied (16384 shots) = {mean_sim:.3f}/{m}")
    a(f"- Classical-prediction mean satisfied = {classical_mean:.3f}/{m}")
    a(f"- P(optimum = {opt}/{m}) = {p_opt:.3f}")
    a("- Distribution over satisfied count:")
    for s in sorted(hist_p, reverse=True):
        a(f"  - {s}/{m}: {100*hist_p[s]:.1f}%")
    a("")
    a("## 6. Financial interpretation")
    a("")
    a("Each circuit stage maps onto a step of the bond-immunization story "
      "(see module docstring of `dqi_portfolio/immunization.py`):")
    a("")
    a("1. Dicke prep — consider every subset of bonds that could be the odd-one-out. "
      "The y register is prepared in a weight<=ell superposition whose amplitudes "
      "are the optimal DQI polynomial coefficients on the Hamming-weight basis.")
    a("2. Phase from v — imprint the (binarised) liability syndrome as a sign on "
      "every basis state matching it position-by-position.")
    a("3. B^T y — compute, on the solution register, the moment match of each "
      "candidate odd-one-out subset. For an immunization instance B^T is the "
      "Vandermonde / locator parity check; B^T y is precisely the field-syndrome "
      "of the candidate bond set's moment mismatch with the liability.")
    a("4. Algebraic decode — Berlekamp-Massey identifies the deviating bond. At "
      "t=1 this collapses to: the m-bit syndrome IS the binary address of the "
      "single error position. We uncompute y by a series of (open/closed) "
      "multi-controlled-X gates, one per codeword position; v-chain ancillas make "
      "the cost linear rather than quadratic.")
    a("5. Hadamards — convert the amplified amplitude on the solution register "
      "back to a measurable bitstring distribution over identified portfolios.")
    a("")
    a("## 7. Comparison vs BP regime")
    a("")
    if bp_raw is not None:
        a("Same `(B, v)` instance fed through `build_dqi_circuit` "
          "(belief-propagation regime, `dqi_portfolio/dqi.py`):")
        a("")
        a("| circuit | qubits | 2q (raw) | depth (raw) | CZ (IQM) | depth (IQM) |")
        a("|---------|--------|----------|-------------|----------|-------------|")
        a(f"| algebraic (this) | {raw['qubits']} | {raw['2q_gates']} | {raw['depth']} | {iqm['2q_gates']} | {iqm['depth']} |")
        a(f"| BP (build_dqi_circuit) | {bp_raw['qubits']} | {bp_raw['2q_gates']} | {bp_raw['depth']} | {bp_iqm['2q_gates']} | {bp_iqm['depth']} |")
        a("")
        a("The algebraic version uses far fewer qubits and CZ on the same instance — "
          "this is the whole point of the algebraic regime over BP.")
    else:
        a("BP comparison unavailable (build failed during regeneration).")
    a("")
    return "\n".join(lines) + "\n"


def build_readme(*, raw, iqm, routed, cmap_side, mean_sim, opt, p_opt, m):
    return f"""# notes/circuit_diagrams/

Circuit diagrams and structural writeup for the 7-bond immunization DQI circuit
that the project plans to run on the VTT Q50.

## What's in this folder

- `circuit_full.png`, `circuit_full.txt` — the full structured circuit
  (custom-gate boxes intact). The PNG is a matplotlib-rendered version of the
  ASCII drawer output (qiskit's `mpl` drawer is not available in this env —
  see "Caveats" below).
- `circuit_decomposed.png` — circuit after TWO levels of `.decompose()`.
  Two levels was chosen so the underlying CX / H / Rz structure is visible but
  the stage grouping (Dicke prep / phase / parity / decode / Hadamard) is still
  legible. One level still has opaque `UnaryAmplitudeEncoding` / `UnkGate` /
  `MCX-v-chain` boxes; three levels destroys the grouping. Two is the sweet spot.
- `circuit_basis.png` — fully transpiled to IQM basis `[cz, rz, rx, ry]` at
  `optimization_level=3`. This is the honest "what actually runs on hardware"
  view; it is dense by definition.
- `stages.md` — detailed structural writeup: instance, registers, per-stage
  table, totals, simulation result, financial interpretation, comparison to
  the BP regime.
- `_gen.py` — the generator. Re-run with
  `uv run python notes/circuit_diagrams/_gen.py` to regenerate everything.

## Headline numbers (measured)

- qubits: {raw['qubits']}
- raw 2q gates: {raw['2q_gates']}, raw depth: {raw['depth']}
- IQM basis CZ: {iqm['2q_gates']}, IQM depth: {iqm['depth']}
- Routed on a generic {cmap_side}x{cmap_side} square lattice: {routed['2q_gates']} CZ, depth {routed['depth']}
- Simulated mean satisfied: {mean_sim:.2f}/{m}; P(optimum = {opt}/{m}) = {p_opt:.2f}

## What circuit / instance

- Instance: `build_immunization_instance(m_field=3, t=1)` from
  `dqi_portfolio/immunization.py` (= `build_bch_instance(3, 1)` byte-for-byte,
  with a liability-derived target syndrome `v`).
- Circuit: `build_dqi_circuit_algebraic(code, B, v, ell=1, use_ancilla=True, mcx_mode="v-chain")`
  from `dqi_portfolio/dqi_algebraic.py`.
- Driver script that already runs this end-to-end (simulation + financial
  readout): `scripts/immunization_prototype.py`.

## How to reproduce

```
uv run python notes/circuit_diagrams/_gen.py
```

Re-runs the build, transpile, simulate, and rewrites every file in this
directory. All numbers in `stages.md` are derived in that run.

## Caveats

- The qiskit `mpl` (matplotlib) circuit drawer requires `pylatexenc`, which is
  NOT installed in this repo's `uv` environment, and we are not allowed to add
  it. So every `.png` here is a matplotlib rendering of the ASCII text-drawer
  output (monospace, sized so each line is legible). This is uglier than a
  proper schematic but is faithful to what qiskit actually emits and uses only
  packages that are already importable.
- Numbers may drift by 1-2 between runs depending on the transpiler's pass
  RNG; the structural picture is stable.
"""


if __name__ == "__main__":
    main()
