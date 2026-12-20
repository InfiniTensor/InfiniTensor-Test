"""Correctness tests: compare InfiniTensor outputs vs onnxruntime.

These tests run a small set of models through both runtimes and verify
the outputs match within tolerance.

Run with:
    pytest tests/integration/test_correctness.py -v
    pytest -m correctness            # all correctness tests
    pytest -k "test_correctness_smoke"  # just the smoke test
"""

from __future__ import annotations

import pytest

from infinitensor_test.runner.result import TestStatus


pytestmark = pytest.mark.correctness


# Smoke test: just a handful of small models
def test_correctness_smoke(engine, catalog_smoke, tmp_path):
    """Every selected smoke model must match its reference."""
    checked = type(engine)(engine.settings, backend=engine.backend, check_correctness=True)
    for spec in catalog_smoke:
        result = checked.run_one(spec, suite="correctness_smoke")
        assert result.status == TestStatus.OK and result.tolerance_passed, result.error_message


# Parametrized correctness test over all torchvision classifiers
@pytest.mark.slow
@pytest.mark.parametrize("spec_index", range(0, 50, 1))  # capped; full iteration would be too slow
def test_correctness_torchvision_sample(engine, catalog_torchvision, spec_index):
    """Spot-check torchvision models for correctness."""
    specs = list(catalog_torchvision.specs)
    if spec_index >= len(specs):
        pytest.skip("spec_index out of range")
    spec = specs[spec_index]
    if spec.is_skipped or spec.path is None:
        pytest.skip(f"spec {spec.name} is skipped (no model file)")

    # Re-run with correctness
    engine_check = type(engine)(
        settings=engine.settings,
        backend=engine.backend,
        check_correctness=True,
        tolerance=1e-3,
    )
    r = engine_check.run_one(spec, suite="correctness_torchvision")
    assert r.status == TestStatus.OK and r.tolerance_passed, r.error_message


# Op-level test: single op models should be exact (bit-equal within fp32 noise)
@pytest.mark.parametrize("op_name", [
    "reshape", "flatten", "transpose", "identity", "squeeze", "unsqueeze",
    "tanh", "sigmoid", "relu", "softmax", "layernorm", "batchnorm",
    "matmul", "gemm", "globalaveragepool",
])
def test_synthetic_op_exactness(engine, catalog_synthetic, op_name):
    """Synthetic single-op models should match onnxruntime to fp32 noise."""
    matching = [s for s in catalog_synthetic if s.name.lower().startswith(f"synth_{op_name}_")]
    if not matching:
        pytest.skip(f"no synthetic {op_name} models in catalog")
    engine_check = type(engine)(
        settings=engine.settings,
        backend=engine.backend,
        check_correctness=True,
        tolerance=1e-5,  # tight tolerance for simple ops
    )
    # Test the first matching spec
    spec = matching[0]
    r = engine_check.run_one(spec, suite="op_exactness")
    assert r.status == TestStatus.OK and r.tolerance_passed, r.error_message
