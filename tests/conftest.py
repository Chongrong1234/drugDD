"""Shared pytest configuration.

Two boundaries are enforced here rather than left to individual call sites:

* **Synthetic data** (mock datasets, ``torch.rand`` preference pairs) is permitted in the
  test suite and nowhere else, via ``LAMDIFF_ALLOW_SYNTHETIC_*``.
* **Surrogate docking** (a 2D physicochemical formula standing in for Vina) is permitted
  only when the process declares itself a CI run via ``LAMDIFF_CI_MODE=1``.  Tests marked
  ``no_ci_surrogate`` deliberately run *without* that variable because they assert the
  refusal itself.
"""

from __future__ import annotations

import os

import pytest

# Explicit CI boundary for synthetic data.  Production entry points never set these.
os.environ.setdefault("LAMDIFF_ALLOW_SYNTHETIC_BENCH", "1")
os.environ.setdefault("LAMDIFF_ALLOW_SYNTHETIC_DPO", "1")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "synthetic: test uses mock data / torch.rand rewards; never a publication result",
    )
    config.addinivalue_line(
        "markers",
        "no_ci_surrogate: test asserts surrogate docking is refused; runs without "
        "LAMDIFF_CI_MODE so the production guard is exercised",
    )


@pytest.fixture(autouse=True)
def _ci_surrogate_mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Enable the surrogate for ordinary tests, disable it for refusal tests."""
    if request.node.get_closest_marker("no_ci_surrogate"):
        monkeypatch.delenv("LAMDIFF_CI_MODE", raising=False)
    else:
        monkeypatch.setenv("LAMDIFF_CI_MODE", "1")
    yield
