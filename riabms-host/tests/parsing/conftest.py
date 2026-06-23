"""Shared test helpers for the parsing test suite.

``FakeMatStruct`` mimics the duck-typed interface of scipy's internal
``mat_struct`` class (it has ``._fieldnames`` and per-field attributes).
Using it avoids importing scipy internals and keeps tests fast.
"""

from __future__ import annotations


class FakeMatStruct:
    """Lightweight stand-in for ``scipy.io.matlab.mat_struct``."""

    def __init__(self, **fields: object) -> None:
        self._fieldnames: list[str] = list(fields)
        for name, value in fields.items():
            setattr(self, name, value)
