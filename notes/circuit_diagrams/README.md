# notes/circuit_diagrams/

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

- qubits: 11
- raw 2q gates: 12, raw depth: 28
- IQM basis CZ: 86, IQM depth: 171
- Routed on a generic 4x4 square lattice: 159 CZ, depth 260
- Simulated mean satisfied: 6.35/7; P(optimum = 7/7) = 0.84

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
