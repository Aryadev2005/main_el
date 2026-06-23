"""Battery dataset parsing sub-package.

Public API
----------
load_mat_struct         Low-level .mat → plain dict loader
NASAPCoEParser          NASA PCoE per-cycle DataFrame parser
OxfordBatteryParser     Oxford Battery Degradation Dataset parser
validate_nasa_df        Warn-only pandera validation for NASA DataFrames
validate_oxford_df      Warn-only pandera validation for Oxford DataFrames
"""

from riabms_host.parsing.mat_loader import load_mat_struct
from riabms_host.parsing.nasa_pcoe_parser import NASAPCoEParser
from riabms_host.parsing.oxford_parser import OxfordBatteryParser
from riabms_host.parsing.schema import validate_nasa_df, validate_oxford_df

__all__ = [
    "load_mat_struct",
    "NASAPCoEParser",
    "OxfordBatteryParser",
    "validate_nasa_df",
    "validate_oxford_df",
]
