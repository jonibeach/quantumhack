"""dqi_portfolio — glue layer combining the vendored DQI libraries.

Bridges the BCG-X DQI circuit construction (``external/bcg-dqi``) with the
Unitary Compiler Collection (``ucc``) for gate-count reduction, plus helpers
for portfolio-flavoured max-XORSAT instances.
"""

from .dqi import build_dqi_circuit, get_optimal_w
from .dqi_gje import build_dqi_circuit_gje
from .dqi_algebraic import (
    BCHCode,
    berlekamp_massey_decode,
    build_bch_instance,
    dqi_satisfaction_stats,
    build_dqi_circuit_algebraic,
    _append_hamming_decode_ancilla,
    estimate_bm_resources,
    build_gf2m_mul_add_circuit,
    build_syndrome_circuit,
    measure_bm_subblocks,
)
from .compiling import compile_with_ucc, gate_stats, compare
from .immunization import (
    BondLadder,
    build_immunization_instance,
    immunization_is_bch_instance,
    decode_portfolio,
    immunization_residual,
    rs_immunization_check,
)

__all__ = [
    "build_dqi_circuit",
    "build_dqi_circuit_gje",
    "build_dqi_circuit_algebraic",
    "_append_hamming_decode_ancilla",
    "build_gf2m_mul_add_circuit",
    "build_syndrome_circuit",
    "measure_bm_subblocks",
    "BCHCode",
    "berlekamp_massey_decode",
    "build_bch_instance",
    "dqi_satisfaction_stats",
    "estimate_bm_resources",
    "get_optimal_w",
    "compile_with_ucc",
    "gate_stats",
    "compare",
    "BondLadder",
    "build_immunization_instance",
    "immunization_is_bch_instance",
    "decode_portfolio",
    "immunization_residual",
    "rs_immunization_check",
]
