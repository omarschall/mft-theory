"""
NEF-style low-rank connectivity from target flow fields in m-defined latent coordinates.

See ``run_limit_cycle_example.py`` for a minimal end-to-end demo.
"""

from .blocks import Block, LatentRegion
from .connectivity import LowRankConnectivity, build_W, flatten_m, pack_loadings
from .fit_connectivity import sample_W_nef, sample_W_nef_multiflow
from .flow_fields import hopf_limit_cycle_field, make_flow_field, sample_latent_points
from .simulate import estimate_latent_trajectory, simulate

__all__ = [
    "Block",
    "LatentRegion",
    "LowRankConnectivity",
    "build_W",
    "flatten_m",
    "pack_loadings",
    "sample_W_nef",
    "sample_W_nef_multiflow",
    "hopf_limit_cycle_field",
    "make_flow_field",
    "sample_latent_points",
    "estimate_latent_trajectory",
    "simulate",
]
