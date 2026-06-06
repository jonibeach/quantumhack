# Can a Portfolio Problem Be Cast Algebraically for DQI? — Literature Review

**Question.** Does existing research show how to structure a portfolio / financial
optimization problem *algebraically* so it lands in DQI's proven-advantage regime —
i.e. a constraint matrix `B` with Reed–Solomon / BCH / Vandermonde structure (the
Optimal Polynomial Intersection / structured max-LINSAT regime, decodable by
Berlekamp–Massey), as opposed to a generic sparse/LDPC encoding (belief-propagation
regime, deep circuits, no proven advantage)?

**Date:** 2026-06-06. Sources are arXiv / Nature / IOP unless flagged. Where a claim
rests on a single unverified or non-peer-reviewed source it is labeled.

---

## TL;DR verdict

**The portfolio → algebraic-code (RS/BCH/OPI) mapping is GENUINELY OPEN / unexplored.**
No paper found maps a portfolio or financial optimization problem onto a
Reed–Solomon / BCH / OPI-structured constraint matrix for DQI. More strongly, the most
recent DQI follow-up work supplies *active evidence that the natural route is blocked*:

- Portfolio risk is a **quadratic form** (variance `xᵀΣx`). The DQI extension to
  quadratic constraints (max-QUADSAT, [2510.08061]) shows that the natural quadratic
  analog of OPI — **"quadratic-OPI" — gets NO algorithmic speedup** from standard DQI.
  Speedup survives only for quadratics with **diagonal** `Cᵢ` whose diagonals form
  columns of an RS parity-check matrix. A real covariance matrix `Σ` is dense and
  off-diagonal — exactly the case excluded.
- Every demonstrated portfolio quantum encoding (Markowitz → QUBO → Ising) produces a
  **dense** constraint matrix driven by the covariance, not a code-like sparse/algebraic
  one (multiple sources below).
- The "factor model ≈ low-degree polynomial ≈ Reed–Solomon" parallel is **real but only
  structural/conceptual**; it is continuous-over-ℝ, not polynomial-evaluation-over-𝔽_q,
  and **no paper bridges the two**.

So: "no one has done this" is the honest finding. The factor-model parallel is the one
non-trivial lead, but it is unproven and faces a concrete obstruction (continuous reals
vs. finite fields; covariance is dense/quadratic).

---

## Thread 1 — DQI applied to finance / portfolio optimization

**Finding: none directly. Closest real-world DQI application is industrial ILPs, not finance.**

- **Optimization by Decoded Quantum Interferometry** — Jordan, Shutty, Wootters, Zalcman,
  Schmidhuber, King, Isakov, Khattar, Babbush. arXiv:2408.08292 (2024); published *Nature*
  646, 8086, 831–836 (2025), DOI 10.1038/s41586-025-09527-5. The foundational paper. It
  introduces DQI, max-LINSAT, and the OPI flagship. **No mention of finance, portfolio, or
  economics** (confirmed by direct fetch of abstract + multiple summaries).
  - URL: https://arxiv.org/abs/2408.08292 ; https://www.nature.com/articles/s41586-025-09527-5

- **Towards solving industrial integer linear programs with Decoded Quantum Interferometry**
  — arXiv:2509.08328 (2025); published Quantum Sci. Technol., DOI 10.1088/2058-9565/ae65d8.
  This is the *closest DQI-meets-industry* work. It targets 0–1 ILPs (e.g. vehicle
  option-package pricing, scheduling, routing, packing). **Key caveat for us:** it is a
  "towards" / feasibility paper; it does **not** demonstrate quantum advantage on these
  instances, and it does **not** show that generic industrial ILP encodings retain the
  algebraic (RS/BCH) structure needed for the advantage. **No finance/portfolio content.**
  - URL: https://arxiv.org/pdf/2509.08328 ; https://iopscience.iop.org/article/10.1088/2058-9565/ae65d8

- **DQI-Kit: From Constraint to Code** — arXiv:2605.16955 (2026). A software framework for
  building DQI instances. Tooling, not a finance application. (Noted; not deeply verified.)

**Interpretation.** DQI's industrial-application frontier is generic ILPs, and even there
advantage is unproven. Finance is one rung further out and unaddressed.

---

## Thread 2 — Optimal Polynomial Intersection (OPI): structure and applications

**Finding: OPI is purely an algebraic-coding construct (RS/Vandermonde). Its only known
"applications" are as the DQI advantage witness itself — no finance, no portfolio.**

- OPI = find a degree-`<k` polynomial `Q` over 𝔽_p whose evaluation at point `i` lands in
  an allowed set `Fᵢ`, for as many `i` as possible. Its constraint matrix has **Vandermonde
  structure arising from Reed–Solomon codes**, efficiently decodable to the designed radius
  via Berlekamp–Massey. This is *the* reason DQI gets shallow circuits + a proven
  superpolynomial speedup here. (arXiv:2408.08292; corroborated by every OPI summary fetched.)

- **A nearly linear-time DQI algorithm for OPI** — arXiv:2601.15171 (2026). Improves the
  classical decoding step of DQI-for-OPI to near-linear time. Confirms OPI is the canonical
  proven-advantage instance. No application domain beyond OPI itself.
  - URL: https://arxiv.org/html/2601.15171

- **Tight inapproximability of max-LINSAT and implications for DQI** — arXiv:2603.04540 (2026).
  Establishes hardness: no poly-time classical algorithm beats the random-assignment ratio
  by a constant (reduction from Håstad), reinforcing that DQI's edge is genuinely tied to the
  structured (OPI) regime. URL: https://arxiv.org/pdf/2603.04540

- **Algebraic Geometry Codes and DQI** — arXiv:2510.06603 (2025). Extends OPI to AG codes via
  a generalization (HOPI / Hermitian-OPI over extension fields), governed by a semicircle law.
  Still pure coding theory; **no finance.** URL: https://arxiv.org/html/2510.06603

**Interpretation.** "OPI applications" in the literature means "problems we can shoehorn into
RS-decodable max-LINSAT," and so far that list is mathematically generated (RS, AG codes),
not drawn from application domains like finance.

---

## Thread 3 — Factor models / low-rank covariance ↔ Reed–Solomon / low-degree polynomial codes

**Finding: a real conceptual parallel, explicitly acknowledged as *limited*; NO paper makes
the bridge. This is the team's most interesting lead and also where the obstruction lives.**

- Factor model: returns `r = Bf + ε`, with `B` an `N×K` loading matrix, `K` factors → a
  **low-rank** covariance `Σ = BB' + D`. Reed–Solomon: codewords are evaluations of a
  **degree-`<k` polynomial** at `n` points → a **low-degree** object. Both express `N`
  high-dimensional observations via a `K`-dimensional (resp. `k`-dimensional) generator.
  *(Cardinality constrained portfolio selection via factor models, arXiv:1708.02424, 2017 —
  used here to characterize the factor structure; it contains NO coding-theory content.)*
  - URL: https://arxiv.org/pdf/1708.02424

- **The parallel is shallow where it matters.** A direct read of the factor-model literature
  yields: factor models are *continuous statistical* structures over ℝ; RS codes are
  *polynomial evaluation over a finite field* 𝔽_q. Low-rank (linear algebra) ≠ low-degree
  (polynomial algebra): a rank-`K` `Σ` is not, in general, a set of evaluations of a single
  degree-`<k` polynomial. **No paper connects the two.** (Assessment based on fetched content
  of 1708.02424 and supporting low-rank-covariance literature below.)

- Supporting low-rank-covariance / factor-analysis references (statistics side, no coding):
  - "Recovering Model Structures from Large Low Rank and Sparse Covariance Matrix Estimation,"
    arXiv:1111.1133 — low-rank + sparse decomposition of `Σ`, portfolio (S&P100) application.
  - "Low-rank covariance matrix estimation for factor analysis ... portfolio selection"
    (ResearchGate 370103011) — `R = SSᵀ + Σ`. Statistics, no coding theory.
  - "Low-Rank plus Sparse Decomposition of Covariance Matrices ...," arXiv:1908.00461.

- Finite-field polynomial-evaluation references (coding side, no finance):
  - "Polynomial evaluation over finite fields: new algorithms ...," arXiv:1102.4772 — note its
    *applications are syndrome computation for decoding RS / cyclic codes*, i.e. the coding
    world stays inside coding. No finance link.

**Interpretation.** The parallel is suggestive enough to motivate a research attempt but is
**not supported by any existing result**, and there is a concrete reason it may fail: the
financial objects are continuous and the *risk* term is a dense quadratic, neither of which
maps cleanly to evaluations of a low-degree polynomial over a finite field.

---

## Thread 4 — Algebraic coding theory applied to finance / portfolio / index tracking

**Finding: essentially empty. No results connecting RS/BCH codes to portfolio construction
or index tracking.** Searches returned only generic RS coding-theory material (CDs, QR codes,
telecom) with no financial application. This is a genuine white space — consistent with the
overall verdict that the algebraic-code ↔ finance mapping is unexplored.

---

## Thread 5 — Portfolio as max-XORSAT / QUBO / Ising: is the constraint matrix ever structured?

**Finding: standard mappings produce DENSE, covariance-driven matrices — the LDPC/BP-or-worse
regime, never the algebraic regime.**

- "A real-world test of Portfolio Optimization with Quantum Annealing," arXiv:2303.12601 (2023);
  Springer DOI 10.1007/s42484-025-00268-2. Markowitz → QUBO → Ising; constraints via penalty
  terms.
- "Best practices for portfolio optimization by quantum computing ...," *Sci. Rep.* 13 (2023),
  DOI 10.1038/s41598-023-45392-w.
- "End-to-End Portfolio Optimization with Hybrid Quantum Annealing," arXiv:2504.08843 (2025).
- "Block Coordinate Descent for Dynamic Portfolio Optimization on ... Coherent Ising Machines,"
  arXiv:2603.23200 (2026).
- "Large-scale portfolio optimization with variational neural annealing," arXiv:2507.07159 (2025).

Across these, the consistent statement is that portfolio QUBO/Ising instances are **"typically
large and dense, scaling with the number of assets, time steps, and bit depth"** — the quadratic
covariance term makes the coupling matrix dense. **None produces a code-like / sparse / algebraic
constraint structure.** Cardinality-constrained variants (arXiv:2209.13794, 1404.3286, 1810.10563,
1708.02424) add discrete asset-selection structure but still inherit the dense quadratic risk term.

---

## Thread 6 — max-LINSAT over 𝔽_p with structured constraints; naturally RS/BCH-structured optimization

**Finding: the structured max-LINSAT instances in the literature are mathematically constructed
(OPI, quadratic-OPI, HOPI, AG-code variants), not sourced from application domains.**

- **Optimization of Quadratic Constraints by DQI** — arXiv:2510.08061 (2025). **Most decision-relevant
  paper for the portfolio question.** Extends DQI from max-LINSAT to **max-QUADSAT**
  (`f(x)=Σ fᵢ(bᵢᵀx + xᵀCᵢx)`). Results:
  - Efficient DQI-state prep requires `bᵢ = 0`, **`Cᵢ diagonal`**, and the diagonals forming
    **columns of an RS parity-check matrix** (efficiently decodable) — Theorem 1.
  - "Quadratic-OPI" (the natural quadratic analog of OPI) is shown to be max-QUADSAT but **"the
    standard DQI framework offers no algorithmic speedup"** for it (verbatim, abstract).
  - Authors explicitly flag the binding limitation: *"We restricted attention to quadratic forms
    whose matrices are diagonal. Relaxing this diagonal assumption would substantially enlarge the
    problems that can be represented."*
  - URL: https://arxiv.org/html/2510.08061 ; https://arxiv.org/pdf/2510.08061

  **Why this matters for portfolio:** portfolio risk `xᵀΣx` is exactly a **non-diagonal, dense**
  quadratic form. It is the case that (a) DQI cannot currently prep efficiently, and (b) even its
  closest tractable algebraic cousin (quadratic-OPI) gets no speedup. This is direct evidence
  *against* a clean portfolio→DQI-advantage mapping via the risk term.

- **DQI for Weighted Optimization Problems** — arXiv:2605.10666 (2026). Weighted max-LINSAT over a
  prime field. Could matter if portfolio constraints are recast as weighted linear constraints, but
  the paper is generic (no finance) and weighting does not by itself create RS structure.
  - URL: https://arxiv.org/html/2605.10666

- **Verifiable Quantum Advantage via Optimized DQI Circuits** — arXiv:2510.10967 (2025); and
  **DQI Under Noise** — arXiv:2508.10725 (2025) / IOP DOI 10.1088/2058-9565/ae4536. Circuit/noise
  engineering for the (RS-structured) advantage regime. Useful for implementation, no finance.

---

## Thread 7 — Quantum portfolio optimization landscape (QAOA / annealing / VQE): structured encodings?

**Finding: the entire mainstream uses dense Markowitz-style encodings. No structured/code-like
encoding camp exists.** See Thread-5 citations plus general surveys (e.g. arXiv:1811.03975,
"Quantum computational finance: quantum algorithm for portfolio optimization"). The field's
constraint matrices are dense by construction; nobody is pursuing an algebraic-code encoding.

---

## The factor-model parallel, judged on the evidence

| Aspect | Factor model | Reed–Solomon / OPI | Verdict |
|---|---|---|---|
| Compression | `N` assets from `K` factors (low **rank**) | `n` symbols from degree-`<k` poly (low **degree**) | Analogy holds at the slogan level |
| Field | continuous, over ℝ | finite field 𝔽_q | **Mismatch** — RS needs 𝔽_q evaluation points |
| Object | covariance `Σ = BB' + D`, **dense, quadratic** | parity check = **Vandermonde**, linear/diagonal | **Mismatch** — risk is the wrong shape for DQI |
| Decoder | PCA / MLE / shrinkage | Berlekamp–Massey | No correspondence established |
| Literature bridge | — | — | **None found** |

The parallel is *real enough to be worth a research attempt* but currently **unsupported** and
sitting on top of a concrete obstruction (Thread 6). A paper that *undermines* the naive version
of the parallel is arXiv:2510.08061 (dense/non-diagonal quadratics get no speedup); the most a
factor model buys you is low-**rank**, which is not the low-**degree-over-𝔽_q** that DQI rewards.

---

## Most promising leads (what to build on, and the gap)

1. **Quadratic DQI / max-QUADSAT — arXiv:2510.08061.** Closest formal machinery to portfolio risk.
   *Gap:* needs diagonal `Cᵢ` forming RS parity-check columns; a real `Σ` is dense and off-diagonal.
   A genuine contribution would be: *can a factor-model `Σ = BB' + D` be reparametrized / rotated so
   the relevant quadratic forms become diagonal-in-an-RS-basis?* The paper itself flags relaxing
   diagonality as the open frontier — that is the precise lever for finance.

2. **Factor-model low-rank structure ↔ low-degree codes.** Untouched bridge (Thread 3/4). *Gap:*
   you must manufacture (a) a finite-field embedding of factor exposures and (b) a sense in which
   factor loadings are *polynomial evaluations*, not merely a low-rank subspace. No prior art —
   high risk, high originality. Concretely: factor loadings `B` would need to be (or be approximable
   by) a Vandermonde-like / evaluation matrix for the RS connection to be more than an analogy.

3. **OPI / weighted max-LINSAT as the target form — arXiv:2408.08292, 2605.10666, 2601.15171.** If
   you can express a *selection/constraint-satisfaction* slice of the portfolio problem (e.g. discrete
   asset choices meeting linear factor-exposure budgets over 𝔽_p) as structured max-LINSAT, the
   shallow-circuit advantage transfers. *Gap:* the risk (covariance) objective is the hard part and
   resists linearization; you would likely have to *drop or approximate* the quadratic risk term to
   stay linear/structured — at which point it is no longer Markowitz.

4. **Industrial-ILP DQI tooling — arXiv:2509.08328, DQI-Kit 2605.16955.** Reusable pipeline for
   encoding constrained integer programs into DQI. *Gap:* it does not preserve/produce algebraic
   structure or prove advantage; generic encoding lands you in the BP regime you want to avoid.

---

## Skeptical notes / caveats

- Several DQI follow-ups are **2026 preprints not yet peer-reviewed** (2601.15171, 2603.04540,
  2605.10666, 2603.23200, 2605.16955). Treat their claims as provisional.
- Marketing-flavored sources (vendor blogs: AQ Forge, OA Quantum Labs, Medium posts) restate the
  dense-QUBO portfolio story and add no structured-encoding insight; **none verified, none used for
  load-bearing claims.**
- The foundational DQI paper's full body could not be fetched (PDF/abstract-only responses); the
  LDPC-vs-RS regime distinction and "OPI = proven advantage" are corroborated across multiple
  independent summaries and the follow-up papers, but the verbatim internal text was not extracted
  here. Treat the regime characterization as well-supported but second-hand.
- "DQI offers no speedup for quadratic-OPI" is a **single-paper** (2510.08061) claim, though it is a
  direct quote from the abstract and internally consistent with the diagonality requirement.

---

## Key sources

- Jordan et al., *Optimization by Decoded Quantum Interferometry*, arXiv:2408.08292; Nature 646 (2025),
  DOI 10.1038/s41586-025-09527-5. https://www.nature.com/articles/s41586-025-09527-5
- *Optimization of Quadratic Constraints by DQI*, arXiv:2510.08061. https://arxiv.org/html/2510.08061
- *Towards solving industrial ILPs with DQI*, arXiv:2509.08328; QST DOI 10.1088/2058-9565/ae65d8.
- *A nearly linear-time DQI algorithm for OPI*, arXiv:2601.15171.
- *Tight inapproximability of max-LINSAT and implications for DQI*, arXiv:2603.04540.
- *Algebraic Geometry Codes and DQI*, arXiv:2510.06603.
- *DQI for Weighted Optimization Problems*, arXiv:2605.10666.
- *Verifiable Quantum Advantage via Optimized DQI Circuits*, arXiv:2510.10967.
- *DQI Under Noise*, arXiv:2508.10725; IOP DOI 10.1088/2058-9565/ae4536.
- *Cardinality constrained portfolio selection via factor models*, arXiv:1708.02424.
- *A real-world test of Portfolio Optimization with Quantum Annealing*, arXiv:2303.12601;
  Springer DOI 10.1007/s42484-025-00268-2.
- *Best practices for portfolio optimization by quantum computing*, Sci. Rep. 13 (2023),
  DOI 10.1038/s41598-023-45392-w.
- *Recovering Model Structures from Large Low Rank and Sparse Covariance Matrix Estimation*,
  arXiv:1111.1133.
- *Polynomial evaluation over finite fields*, arXiv:1102.4772.
