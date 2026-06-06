# DQI 7-bond immunization circuit — structural information sheet

All numbers in this file are measured by `notes/circuit_diagrams/_gen.py` from the actual circuit object — re-run it to regenerate.

## 1. Instance summary

- Field: GF(2^3)  (m_field = 3)
- Code: binary BCH(n=7, k=4) = Hamming(7,4); correction radius t = 1; designed min distance dmin = 3.
- DQI constraint matrix shape: B = (7, 3)  (m = 7 constraints, n = 3 variables).
  B = H.T where H is the BCH parity check; column j of H is the bit-expansion of locator alpha^j in GF(2^3).
- Liability target syndrome v = [1, 1, 0, 0, 1, 0, 1].
- DQI degree ell = 1 (single-error / single-odd-bond regime).

### Bond ladder (synthetic, fixed seed)

| bond i | maturity (yr) | locator alpha^i | GF(8) value |
|--------|---------------|-----------------|-------------|
| 0 | 1.005 | alpha^0 | 1 |
| 1 | 2.012 | alpha^1 | 2 |
| 2 | 3.081 | alpha^2 | 4 |
| 3 | 4.182 | alpha^3 | 3 |
| 4 | 5.191 | alpha^4 | 6 |
| 5 | 6.244 | alpha^5 | 7 |
| 6 | 7.274 | alpha^6 | 5 |

Bond i is mapped to locator alpha^i — the standard RS/BCH evaluation-points choice. The maturity order carries into the code (sort by maturity -> assign alpha^i in that order). This is the only place finance touches the field.

## 2. Register layout

The full circuit allocates the following quantum registers (`qc.qregs`):

| name | size | physical role |
|------|------|---------------|
| y | 7 | Error / dual-codeword register. Each qubit y[p] is the indicator that bond position p is in the weight<=ell error pattern. After stage 4 it is uncomputed back to |0...0>. |
| x | 3 | Solution register = syndrome variables. Holds B^T y after stage 3; this is the register that gets the final Hadamards in stage 5 and is measured for the DQI output bitstring. |
| anc | 1 | Clean ancilla register for v-chain MCX decomposition (stage 4). Restored to |0> by every v-chain MCX so it can be reused across all n positions. |

Total qubits: 11 (= 7 y + 3 x + 1 anc).

## 3. Stage-by-stage table

Five logical stages, exactly mirroring `build_dqi_circuit_algebraic` in `dqi_portfolio/dqi_algebraic.py`. Counts are CUMULATIVE (stages 1..k built into a fresh circuit) and DELTA (per-stage contribution).

| # | stage | touches | cum raw gates | cum raw 2q | cum raw depth | delta gates | delta 2q | delta depth | cum IQM CZ | cum IQM depth |
|---|-------|---------|---------------|------------|---------------|-------------|----------|-------------|------------|---------------|
| 1 | Dicke prep | y[0..m) | 2 | 0 | 2 | 2 | 0 | 2 | 12 | 38 |
| 2 | phase v | y[j] for j in supp(v) | 6 | 0 | 3 | 4 | 0 | 1 | 12 | 38 |
| 3 | B^T y | CX y[j] -> x[i] for B[j,i]=1 | 18 | 12 | 10 | 12 | 12 | 7 | 24 | 44 |
| 4 | algebraic decode | MCX(x register controls) -> y[p], via anc | 43 | 12 | 27 | 25 | 0 | 17 | 86 | 171 |
| 5 | Hadamard out | x[0..n) | 46 | 12 | 28 | 3 | 0 | 1 | 86 | 171 |

Per-stage raw op breakdown:

- stage 1 (Dicke prep): {'UAE': 1, 'U$_{7,1}$': 1}
- stage 2 (phase v): {'z': 4, 'UAE': 1, 'U$_{7,1}$': 1}
- stage 3 (B^T y): {'cx': 12, 'z': 4, 'UAE': 1, 'U$_{7,1}$': 1}
- stage 4 (algebraic decode): {'x': 18, 'cx': 12, 'mcx_vchain': 7, 'z': 4, 'UAE': 1, 'U$_{7,1}$': 1}
- stage 5 (Hadamard out): {'x': 18, 'cx': 12, 'mcx_vchain': 7, 'z': 4, 'h': 3, 'UAE': 1, 'U$_{7,1}$': 1}

Notes on stage 4 (algebraic decode). This is where most of the CZ live — for each codeword position p in 0..m-1 we apply a multi-controlled X on y[p] with controls = x register matched against the bit-expansion of alpha^p (the syndrome column for that position). Open controls are wrapped with X gates. The MCX is routed through the v-chain ancilla so each position costs ~linear Toffoli rather than the quadratic blowup of a `mcx_noancilla`. See `_append_hamming_decode_ancilla` in `dqi_portfolio/dqi_algebraic.py`.

## 4. Totals

Raw circuit (structured, custom-gate boxes intact):
- qubits: 11
- gates: 46  (ops: {'x': 18, 'cx': 12, 'mcx_vchain': 7, 'z': 4, 'h': 3, 'UAE': 1, 'U$_{7,1}$': 1})
- 2-qubit gates: 12
- depth: 28

After one level of `.decompose()`:
- gates: 65, 2q: 12, depth: 41
After two levels of `.decompose()`:
- gates: 275, 2q: 96, depth: 204

Transpiled to IQM basis [cz, rz, rx, ry] at optimization_level=3:
- qubits: 11
- total gates: 271  (ops: {'cz': 86, 'rx': 66, 'ry': 61, 'rz': 58})
- CZ count: 86
- depth: 171

Routed on a generic 4x4 square lattice (CouplingMap.from_grid):
- CZ count: 159
- depth: 260

Routing adds SWAP overhead — the routed CZ count is the SWAP-decomposed cost of running the all-to-all logical circuit on a nearest-neighbour grid.

## 5. Simulation result
- DQI simulated mean satisfied (16384 shots) = 6.345/7
- Classical-prediction mean satisfied = 6.323/7
- P(optimum = 7/7) = 0.836
- Distribution over satisfied count:
  - 7/7: 83.6%
  - 3/7: 16.4%

## 6. Financial interpretation

Each circuit stage maps onto a step of the bond-immunization story (see module docstring of `dqi_portfolio/immunization.py`):

1. Dicke prep — consider every subset of bonds that could be the odd-one-out. The y register is prepared in a weight<=ell superposition whose amplitudes are the optimal DQI polynomial coefficients on the Hamming-weight basis.
2. Phase from v — imprint the (binarised) liability syndrome as a sign on every basis state matching it position-by-position.
3. B^T y — compute, on the solution register, the moment match of each candidate odd-one-out subset. For an immunization instance B^T is the Vandermonde / locator parity check; B^T y is precisely the field-syndrome of the candidate bond set's moment mismatch with the liability.
4. Algebraic decode — Berlekamp-Massey identifies the deviating bond. At t=1 this collapses to: the m-bit syndrome IS the binary address of the single error position. We uncompute y by a series of (open/closed) multi-controlled-X gates, one per codeword position; v-chain ancillas make the cost linear rather than quadratic.
5. Hadamards — convert the amplified amplitude on the solution register back to a measurable bitstring distribution over identified portfolios.

## 7. Comparison vs BP regime

Same `(B, v)` instance fed through `build_dqi_circuit` (belief-propagation regime, `dqi_portfolio/dqi.py`):

| circuit | qubits | 2q (raw) | depth (raw) | CZ (IQM) | depth (IQM) |
|---------|--------|----------|-------------|----------|-------------|
| algebraic (this) | 11 | 12 | 28 | 86 | 171 |
| BP (build_dqi_circuit) | 21 | 389 | 651 | 385 | 704 |

The algebraic version uses far fewer qubits and CZ on the same instance — this is the whole point of the algebraic regime over BP.

