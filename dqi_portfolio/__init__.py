"""dqi_portfolio — glue layer combining the vendored DQI libraries.

Bridges the BCG-X DQI circuit construction (``external/bcg-dqi``) with the
Unitary Compiler Collection (``ucc``) for gate-count reduction, plus helpers
for portfolio-flavoured max-XORSAT instances.
"""

from .dqi import build_dqi_circuit, get_optimal_w
from .dqi_gje import build_dqi_circuit_gje
from .compiling import compile_with_ucc, gate_stats, compare

__all__ = [
    "build_dqi_circuit",
    "build_dqi_circuit_gje",
    "get_optimal_w",
    "compile_with_ucc",
    "gate_stats",
    "compare",
]
