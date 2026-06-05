# DQI Portfolio Optimization — Hackathon Plan

**Goal:** A working end-to-end demo — portfolio mandate in → DQI biased-sampling out → benchmarked against classical solvers — plus one real-QPU hero run.
**Constraints:** 24–48h sprint · real QPU available · honest about regime (no quantum-advantage claims).
**Team:** 1 MSc lead + 3 BSc (physics/quantum).
**Reference:** Jordan et al., "Optimization by decoded quantum interferometry," *Nature* 646 (2025), `s41586-025-09527-5.pdf`.

---

## 0. The one design decision everything hangs on

DQI maximizes **satisfied linear constraints** (max-LINSAT / max-XORSAT), and only beats
classical methods when the constraint matrix `B` is either:

- **sparse** → solvable by belief propagation (LDPC decoding), or
- **algebraically structured** → solvable by Reed–Solomon / Berlekamp–Massey decoding.

Dense Markowitz mean-variance (the covariance matrix `Σ`) is DQI's **worst case**. So we do
**not** feed it a dense QUBO. Instead we reframe:

> **Portfolio optimization as "satisfy as many investment-mandate constraints as possible"** —
> a binary / `F_p` asset-selection problem with **sparse, local** constraints.

This is a legitimate, defensible framing and it lands in DQI's sweet spot.

### Sparse formulation (the recommended instance)

Decision variable: `x_i ∈ {0,1}` (hold asset `i`) or `x_i ∈ F_p` (discrete weight bucket).

Constraints — chosen to keep `B` **sparse**:

- **Diversification / sector rules** — local, few variables each → sparse rows.
- **Factor-exposure targets** — use a *factor model* so loadings are low-rank → sparse,
  discretized constraints per factor.
- **Cardinality / budget** — a handful of global constraints.
- **Pairwise exclusivity** ("don't hold both `i` and `j`") — keep these **few**; they are the
  quadratic terms that densify `B`.

Objective `f(x)` = number of satisfied mandate/desirability constraints (return-threshold
preferences, diversification rules, exposure targets). Maximizing satisfied constraints = the
portfolio score.

> The **dense covariance QUBO** becomes our cautionary "what NOT to feed DQI" example —
> it is part of the story, not the solution.

---

## 1. Toolchain mapping (don't reinvent — the hard parts already exist)

| Tool | Role |
|---|---|
| **BCG-X `dqi`** (Qiskit) — https://bcg-x-official.github.io/dqi/ | **Primary backbone.** Has ILP→max-XORSAT, a quantum belief-propagation decoder circuit, Dicke-state prep, resource estimation, and a Gurobi benchmark. We swap their automotive ILP for our portfolio ILP. |
| **`qsw-2026-dqi-kit`** (lfd) — https://github.com/lfd/qsw-2026-dqi-kit | Classical side: encode the problem (`max_constraint_sat`, `constraints`), get the **analytic DQI quality estimate** (semicircle law, eq. 6) without a circuit, and baselines (CP-SAT, simulated annealing, Prange). *Sage/GAP/OR-Tools → use the Docker image.* |
| **`DQI-Circuit`** (BankNatchapol) — https://github.com/BankNatchapol/DQI-Circuit | Cross-check / alternative circuits; multiple decoders (BPQM, Gauss-Jordan, USD), Qiskit + Cirq, deterministic Dicke prep, 4×4–25×25 instances. Good source for the **small QPU instance**. |
| **`ucc`** (Unitary Foundation) — https://github.com/unitaryfoundation/ucc | Compile / transpile / optimize the circuit for the **real QPU** (gate-count reduction). Essential for the hardware hero-shot. |

### The honest split
- The **simulator** carries the real demo: full DQI pipeline, ~12–20 qubits.
- The **QPU** is a **hero shot on a toy instance** (4–6 qubits). The DQI decoder circuit is deep,
  so expect modest fidelity — and say so. **We do not claim quantum advantage**; we claim a
  correct, end-to-end, regime-aware demonstration.

---

## 2. Team assignment (1 MSc lead + 3 BSc)

- **Lead (MSc) — architecture & formulation.** Owns the portfolio → sparse-ILP → max-XORSAT
  math, sparsity/decodability decisions, integration, and the honest-regime narrative. Floats to
  unblock.
- **BSc-A — formulation & classical.** Portfolio instance generator (factor model, sparse
  constraints), encode via the ILP schema, run Gurobi / CP-SAT / SA baselines + the analytic
  semicircle estimate.
- **BSc-B — circuit & simulation.** Get the BCG pipeline running, generate + statevector-simulate
  the DQI circuit, verify the measured solution distribution matches the analytic prediction.
  Cross-check with DQI-Circuit.
- **BSc-C — hardware & viz.** UCC compilation, pick the smallest meaningful instance, transpile to
  the QPU gate set, run + error-mitigate, collect results, own all plots.

---

## 3. Timeline (hour markers)

- **H0–4 — Setup & smoke test.** Docker for dqi-kit; QPU credentials live; each repo runs its own
  example once. Agree the instance schema.
- **H4–10 — Vertical slice (DE-RISK GATE).** A *tiny* 4–6 asset instance end-to-end on the
  **simulator**: portfolio → XORSAT → circuit → measure → decode → score. If this works, the
  project is safe.
- **H10–24 — Scale + baselines.** Simulator to ~12–20 qubits; classical benchmark table; analytic
  curve; **first QPU run** on the tiny instance.
- **H24–40 — Hero run + benchmark.** Polished QPU run with UCC + mitigation; full table
  (DQI-sim vs Gurobi / SA / random); regime plot (satisfaction fraction vs sparsity / `n/p`).
- **H40–48 — Narrative.** README, plots, demo/slides. Lead with the sparsity insight.

---

## 4. Risk register

- **Dependency hell (Sage/GAP)** → use Docker; if blocked, lean entirely on BCG's pure-Qiskit
  pipeline.
- **QPU circuit too deep** → expected; QPU stays a toy hero-shot, simulator carries the demo.
  Budget UCC time for gate reduction.
- **Dense `B` kills belief propagation** → non-negotiable: enforce sparse formulation from H0
  (factor model, local constraints, ≤ a few pairwise terms).
- **Statevector ceiling (~28–30 qubits)** → cap instance size; use the analytic semicircle law for
  any larger-instance claims.

---

## 5. Definition of done

Portfolio mandate in → DQI biased-sampling out → benchmarked against Gurobi / SA / random on the
simulator, **plus** one real-QPU run on a toy instance, **plus** a plot showing where DQI helps
(sparse) vs doesn't (dense).

---

## 6. Highest-leverage first moves

1. Stand up the **BCG pipeline on its stock example** — gives BSc-B a working baseline to start from.
2. Write the **portfolio instance generator** (factor model → sparse constraints) so BSc-A can feed
   real instances into that pipeline.
