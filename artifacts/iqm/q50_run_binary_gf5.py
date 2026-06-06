"""LUMI runner: load the 5-qubit BINARY GF(2^5) immunization circuit (QASM2),
run bare + (optional) EMS on Q50, dump RAW COUNTS to JSON.

Uses ONLY qiskit + iqm + fiqci.ems + stdlib (all in fiqci-vtt-qiskit-JQH).
No project imports (dqi_portfolio does NOT import under this module).
Counts are interpreted LOCALLY afterward.

This is the SCALED-UP sibling of the 7-bond run: 5 qubits => LAYOUT matters.
We transpile against the FULL live backend over a 16-seed sweep and keep the
lowest-CZ result, so the mapper can pick a compact ring-like patch (~34 CZ,
under the 40-CZ wall) instead of a bare line (~47 CZ).
"""
import os
import json
import time

from qiskit import transpile
import qiskit.qasm2 as q2
from iqm.qiskit_iqm import IQMProvider

# QASM2 only (LUMI qiskit lacks qiskit_qasm3_import). Circuit uses a `sol`
# register (5 qubits, the syndrome register) + creg c[5].
circ = q2.load("q50_immunization_binary_gf5.qasm2")  # measurements included
print("[circ] qubits=", circ.num_qubits, "ops=", circ.count_ops())

url = os.environ["Q50_CORTEX_URL"]
provider = IQMProvider(url, quantum_computer="q50")
backend = provider.get_backend()
print("[plumbing] backend.name =", backend.name)
try:
    print("[plumbing] backend.num_qubits =", backend.num_qubits)
except Exception as e:
    print("[plumbing] num_qubits err:", e)

SHOTS = min(getattr(backend, "max_shots", 2000) or 2000, 2000)


def capture_layout(tqc):
    """Return the REAL device physical qubits for each virtual qubit.

    Prefers initial_layout (true device qubit numbers); falls back to the
    relabeled find_bit indices only if initial_layout is unavailable.
    """
    info = {}
    try:
        fl = tqc.layout
        if fl is not None:
            try:
                il = fl.initial_layout
                vbits = il.get_virtual_bits()  # {Qubit: phys_index}
                # virtual qubit position -> device physical qubit
                mapping = {}
                for vq, phys in vbits.items():
                    idx = getattr(vq, "_index", None)
                    if idx is None:
                        try:
                            idx = circ.find_bit(vq).index
                        except Exception:
                            idx = str(vq)
                    mapping[str(idx)] = int(phys)
                info["initial_layout_virt_to_phys"] = mapping
                info["initial_physical_qubits"] = sorted(set(int(p) for p in vbits.values()))
            except Exception as e:
                info["initial_err"] = repr(e)
            # final layout (after routing swaps), if present
            try:
                fin = fl.final_index_layout()
                info["final_index_layout"] = list(fin)
            except Exception as e:
                info["final_err"] = repr(e)
    except Exception as e:
        info["layout_err"] = repr(e)
    # relabeled indices actually carrying ops (NOT the real device qubits, but
    # recorded for comparison with the prior 7-bond run's field)
    try:
        used = sorted({tqc.find_bit(q).index for inst in tqc.data for q in inst.qubits})
        info["relabeled_qubits_used"] = used
    except Exception as e:
        info["used_err"] = repr(e)
    return info


# ---- BARE run: 16-seed transpile against LIVE backend, pick lowest CZ ----
best = None
sweep = []
for seed in range(16):
    t = transpile(circ, backend=backend, optimization_level=3, seed_transpiler=seed)
    cz = t.count_ops().get("cz", 0)
    sweep.append({"seed": seed, "cz": cz, "depth": t.depth()})
    if best is None or cz < best[0]:
        best = (cz, t, seed)
cz, tqc, seed = best
print("[bare] seed sweep:", sweep)
print("[bare] CHOSEN routed cz=", cz, "depth=", tqc.depth(), "seed=", seed, "shots=", SHOTS)

layout_info = capture_layout(tqc)
print("[bare] layout=", layout_info)

job = backend.run(tqc, shots=SHOTS)
bare_job_id = getattr(job, "job_id", lambda: "?")()
print("[bare] job id=", bare_job_id)
bare_counts = job.result().get_counts()
print("[bare_counts]", bare_counts)

# ---- EMS run (mitigation_level=1) — SECONDARY ----
ems_counts = None
ems_routed_cz = None
ems_depth = None
ems_job_id = None
ems_error = None
try:
    from fiqci.ems import FiQCIBackend
    ems = FiQCIBackend(backend, mitigation_level=1)
    # seed sweep on EMS too, keep lowest CZ
    best_e = None
    for s in range(16):
        te = transpile(circ, ems, optimization_level=3, seed_transpiler=s)
        cze = te.count_ops().get("cz", 0)
        if best_e is None or cze < best_e[0]:
            best_e = (cze, te, s)
    ems_routed_cz, tqc_e, ems_seed = best_e
    ems_depth = tqc_e.depth()
    print("[ems] routed cz=", ems_routed_cz, "depth=", ems_depth, "seed=", ems_seed)
    job_e = ems.run(tqc_e, shots=SHOTS)
    ems_job_id = getattr(job_e, "job_id", lambda: "?")()
    print("[ems] job id=", ems_job_id)
    ems_result = job_e.result()
    ems_counts = ems_result.get_counts()
    print("[ems_counts]", ems_counts)
except Exception as e:
    import traceback
    ems_error = repr(e)
    print("[ems] FAILED:", ems_error)
    traceback.print_exc()

cal = {}
try:
    cal["backend_name"] = backend.name
    cal["num_qubits"] = backend.num_qubits
except Exception as e:
    cal["err"] = str(e)

out = {
    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "circuit": "q50_immunization_binary_gf5.qasm2",
    "shots": SHOTS,
    "bare_routed_cz": cz,
    "bare_depth": tqc.depth(),
    "bare_seed": seed,
    "bare_seed_sweep": sweep,
    "bare_layout": layout_info,
    "bare_job_id": str(bare_job_id),
    "bare_counts": bare_counts,
    "ems_routed_cz": ems_routed_cz,
    "ems_depth": ems_depth,
    "ems_job_id": str(ems_job_id) if ems_job_id is not None else None,
    "ems_counts": ems_counts,
    "ems_error": ems_error,
    "calibration": cal,
    "qpu_url": url,
}
with open("q50_binary_gf5_result_raw.json", "w") as f:
    json.dump(out, f, indent=2, default=str)
print("WROTE q50_binary_gf5_result_raw.json")
