"""Dataset acquisition sub-package.

Public acquirers
----------------
NASAPCoEAcquirer      — NASA PCoE Battery Dataset (primary; real EIS + cycle data)
OxfordBatteryAcquirer — Oxford Battery Degradation Dataset (ORA record)
CALCEAcquirer         — CALCE (manual download required; raises NotImplementedError)

Custom exceptions
-----------------
DatasetDownloadError  — network / HTTP failure during download
DatasetCorruptError   — checksum mismatch or corrupt archive
"""

from riabms_host.acquisition.calce import CALCEAcquirer
from riabms_host.acquisition.exceptions import DatasetCorruptError, DatasetDownloadError
from riabms_host.acquisition.nasa_pcoe import NASAPCoEAcquirer
from riabms_host.acquisition.oxford_battery import OxfordBatteryAcquirer

__all__ = [
    "NASAPCoEAcquirer",
    "OxfordBatteryAcquirer",
    "CALCEAcquirer",
    "DatasetDownloadError",
    "DatasetCorruptError",
]
