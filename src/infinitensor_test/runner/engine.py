"""Test engine: run a catalog of models through InfiniTensor.

This is the only module in the package that actually imports the
InfiniTensor Python bindings. Everything else can be developed and tested
without that dependency.

The engine separates the work into clear phases:

  1. `load()` - parse the ONNX file (independent of InfiniTensor)
  2. `compile()` - build an OnnxStub (the actual InfiniTensor integration)
  3. `run()` - copy input in, execute, copy output out
  4. `validate()` - check shape, optionally compare to reference

A test run can be configured to do any subset of these. For example:
  - coverage: just load + compile
  - correctness: load + compile + run + compare
  - performance: load + compile + run + time
"""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from collections import Counter
from typing import Optional, List

import numpy as np

from infinitensor_test.config import Settings
from infinitensor_test.models.catalog import ModelCatalog
from infinitensor_test.models.inventory import architecture_digest
from infinitensor_test.models.spec import ModelSpec
from infinitensor_test.artifacts import digest, model_manifest
from infinitensor_test.models.validation import (
    ModelValidationError, array_info, prepare_reference_inputs, run_reference, validation_environment,
)
from infinitensor_test.runner.result import (
    TestResult,
    TestStatus,
    RunSummary,
)


log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy imports of InfiniTensor
# ---------------------------------------------------------------------------

_INFINITENSOR_OK = None  # None = unchecked, True/False = check result


def _ensure_infinitensor_importable(settings: Settings) -> bool:
    """Make sure the InfiniTensor Python module can be imported.

    Adds the configured path to sys.path on the first successful import.
    Returns True if the import works.
    """
    global _INFINITENSOR_OK
    if _INFINITENSOR_OK is not None:
        return _INFINITENSOR_OK

    p = str(settings.infinitensor_python_path)
    if p not in sys.path:
        sys.path.insert(0, p)

    try:
        # Importing these triggers the .so load
        import onnx  # noqa: F401
        from pyinfinitensor.onnx import OnnxStub  # noqa: F401
        import backend  # noqa: F401
        _INFINITENSOR_OK = True
    except Exception as e:
        log.warning(f"InfiniTensor import failed: {e}")
        _INFINITENSOR_OK = False
    return _INFINITENSOR_OK


def _import_infinitensor():
    """Import the InfiniTensor symbols. Caller must have checked first."""
    import onnx
    from pyinfinitensor.onnx import OnnxStub
    import backend
    return onnx, OnnxStub, backend


# ---------------------------------------------------------------------------
# Device execution and comparison
# ---------------------------------------------------------------------------

def make_runtime(backend, device, index=0):
    """runtime("cpu") selects NativeCpu even when InfiniOps is installed."""
    if device == "infini-cpu":
        return backend.InfiniRuntime("cpu", index)
    return backend.runtime("nvidia" if device == "cuda" else device, index)


def _compare_outputs(outputs, reference, result, tolerance):
    """Compare without broadcasting or coercing integer identifiers to floats."""
    result.reference_runtime = "onnxruntime"
    result.tolerance_threshold = tolerance
    if not reference or outputs.keys() != reference.keys():
        raise ValueError("device and reference output names differ")
    if result.max_abs_diff is None:
        result.max_abs_diff = result.max_rel_diff = 0.0
    for name, expected in reference.items():
        actual = outputs[name]
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"{name}: expected {expected.dtype} {expected.shape}, "
                             f"got {actual.dtype} {actual.shape}")
        if not np.issubdtype(expected.dtype, np.floating):
            if not np.array_equal(actual, expected):
                # Avoid lossy float conversion even for 64-bit identifiers.
                result.max_abs_diff = result.max_rel_diff = None
                raise ValueError(f"{name}: expected an exact match")
            continue

        a, b = actual.astype(np.float64), expected.astype(np.float64)
        diff = np.abs(a - b)
        result.max_abs_diff = max(result.max_abs_diff, float(diff.max()))
        rel = diff / np.maximum(np.abs(b), 1e-9)
        result.max_rel_diff = max(result.max_rel_diff, float(rel.max()))
        matches = np.allclose(a, b, atol=tolerance, rtol=tolerance)
        # Scaling first keeps the norm finite for large float64 values.
        a /= np.max(np.abs(a)) or 1
        b /= np.max(np.abs(b)) or 1
        cosine = float(np.vdot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if result.cosine_similarity is None or cosine < result.cosine_similarity:
            result.cosine_similarity = cosine
        if not matches:
            raise ValueError(f"{name}: diverged from onnxruntime")
    result.tolerance_passed = True


# ---------------------------------------------------------------------------
# Single-model runner
# ---------------------------------------------------------------------------

class TestEngine:
    """Runs a catalog of models through InfiniTensor and records results.

    The engine is *configurable*: which checks to perform, tolerance levels,
    backend, etc. — all passed at construction time. The same engine can be
    reused across runs.
    """

    def __init__(
        self,
        settings: Settings,
        backend: str = "cuda",
        check_correctness: bool = False,
        tolerance: float = 1e-3,
        warmup: int = 0,
        iterations: int = 1,
        max_inference_time_s: float = 60.0,
        seed: Optional[int] = None,
        device_id: int = 0,
    ):
        self.settings = settings
        self.backend = backend
        self.device_id = device_id
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")
        if device_id < 0 or warmup < 0 or iterations < 1:
            raise ValueError("invalid device index or iteration count")
        self.check_correctness = check_correctness
        self.tolerance = tolerance
        self.warmup = warmup
        self.iterations = iterations
        self.max_inference_time_s = max_inference_time_s
        self.seed = seed if seed is not None else settings.random_seed
        if check_correctness:
            from infinitensor_test import __version__
            self.versions = {"infinitensor_test": __version__, **validation_environment()}
        # Probe InfiniTensor import
        if not _ensure_infinitensor_importable(settings):
            raise RuntimeError(
                f"Cannot import InfiniTensor from {settings.infinitensor_python_path}. "
                f"Make sure the package is built and the path is correct."
            )

    # ------------------------------------------------------------------
    # Single model
    # ------------------------------------------------------------------

    def run_one(self, spec: ModelSpec, suite: Optional[str] = None) -> TestResult:
        """Run one model. Always returns a TestResult; never raises."""
        if spec.expected_rejection:
            return TestResult(uuid.uuid4().hex[:16], spec.name, spec.source.value,
                              spec.category.value, str(spec.path or ""), spec.size_hint_bytes,
                              TestStatus.SKIP, error_message="negative fixture; collection validation only")
        onnx, OnnxStub, backend_mod = _import_infinitensor()
        run_id = uuid.uuid4().hex[:16]

        base = TestResult(
            run_id=run_id,
            name=spec.name,
            source=spec.source.value,
            category=spec.category.value,
            file_path=str(spec.path or ""),
            file_size_bytes=spec.size_hint_bytes or 0,
            status=TestStatus.ERROR,
            tags=list(spec.tags),
            suite=suite,
            metadata={"backend": self.backend, "device_id": self.device_id,
                      "seed": self.seed, "warmup": self.warmup, "iterations": self.iterations,
                      "source_id": spec.source_id, "task": spec.metadata.get("task", spec.category.value)},
        )

        if spec.path is None or not spec.path.exists():
            base.status = TestStatus.SKIP
            base.error_message = "model file not materialized"
            return base

        t_total0 = time.time()

        # 1. Load
        try:
            t0 = time.time()
            if self.check_correctness:
                base.metadata["versions"] = self.versions
                base.metadata["tolerance"] = self.tolerance
                base.metadata["model_sha256"] = model_manifest(spec.path)["sha256"]
                fingerprint = spec.metadata.get("model_sha256")
                if fingerprint and base.metadata["model_sha256"] != fingerprint:
                    raise ValueError("model or external weights changed since collection")
            model_proto = onnx.load(str(spec.path))
            if self.check_correctness:
                base.metadata["architecture_sha256"] = architecture_digest(model_proto)
                expected = spec.metadata.get("expected_architecture_sha256")
                if expected and base.metadata["architecture_sha256"] != expected:
                    raise ValueError("architecture mismatch with manifest")
            base.load_time_s = time.time() - t0
            base.n_nodes = len(model_proto.graph.node)
        except Exception as e:
            base.status = TestStatus.LOAD_FAIL
            base.error_type = type(e).__name__
            base.error_message = str(e)[:300]
            base.total_time_s = time.time() - t_total0
            return base

        # Bind exactly the invocation used by collection, before the importer
        # can simplify the graph. Specialize unknown input dimensions only.
        try:
            inputs, symbols = prepare_reference_inputs(model_proto, spec, self.seed)
            fingerprint = spec.metadata.get("validation", {}).get("inputs_sha256")
            verify_inputs = fingerprint and (spec.metadata.get("input_file") or suite == "manifest")
            if self.check_correctness or verify_inputs:
                base.metadata["inputs_sha256"] = digest(array_info(inputs))
                if verify_inputs and base.metadata["inputs_sha256"] != fingerprint:
                    raise ModelValidationError("input_configuration_error", "inputs changed since collection")
            if inputs:
                base.input_shape = list(next(iter(inputs.values())).shape)
            base.metadata["ops"] = dict(Counter(node.op_type for node in model_proto.graph.node))
            if self.check_correctness:
                reference = run_reference(spec.path, model_proto, inputs, symbols)
            for info in model_proto.graph.input:
                if info.name in inputs:
                    for dim, size in zip(info.type.tensor_type.shape.dim, inputs[info.name].shape):
                        if not dim.HasField("dim_value"):
                            dim.dim_value = size
        except Exception as e:
            base.error_type = getattr(e, "stage", type(e).__name__)
            base.error_message = str(e)[:300]
            base.total_time_s = time.time() - t_total0
            return base

        try:
            be = make_runtime(backend_mod, self.backend, self.device_id)
            t0 = time.time()
            stub = OnnxStub(model_proto, be)
            base.compile_time_s = time.time() - t0
            if inputs.keys() != stub.inputs.keys():
                raise ValueError("stub inputs do not match ONNX runtime inputs")
        except Exception as e:
            base.status = TestStatus.COMPILE_FAIL
            base.error_type = type(e).__name__
            base.error_message = str(e)[:300]
            base.total_time_s = time.time() - t_total0
            return base

        checking = False
        try:
            expected_names = {info.name for info in model_proto.graph.output}
            for step in range(-self.warmup, self.iterations):
                for name, value in inputs.items():
                    stub.inputs[name].copyin_numpy(value)
                t0 = time.perf_counter()
                stub.run()
                base.inference_time_s = time.perf_counter() - t0
                if step < 0 or (not self.check_correctness and step + 1 < self.iterations):
                    continue
                outputs = {name: tensor.copyout_numpy() for name, tensor in stub.outputs.items()}
                checking = self.check_correctness
                if not outputs or outputs.keys() != expected_names:
                    raise ValueError("stub outputs do not match ONNX graph outputs")
                for name, value in outputs.items():
                    if not value.size or not np.isfinite(value).all():
                        raise ValueError(f"{name}: empty or nonfinite output")
                base.output_shape = list(next(iter(outputs.values())).shape)
                if checking:
                    _compare_outputs(outputs, reference, base, self.tolerance)
                    checking = False
            base.status = TestStatus.OK
        except Exception as e:
            base.status = TestStatus.INCORRECT if checking else TestStatus.INFER_FAIL
            base.tolerance_passed = False if checking else None
            base.error_type = type(e).__name__
            base.error_message = str(e)[:300]

        base.total_time_s = time.time() - t_total0
        return base

    # ------------------------------------------------------------------
    # Run a full catalog
    # ------------------------------------------------------------------

    def run_catalog(
        self,
        catalog: ModelCatalog,
        suite: str = "full",
        limit: Optional[int] = None,
        progress_every: int = 50,
    ) -> RunSummary:
        """Run a catalog of models and return a summary + persisted results."""
        run_id = uuid.uuid4().hex[:12]
        started_at = time.time()
        results: List[TestResult] = []
        specs = [spec for spec in catalog.specs if not spec.expected_rejection]
        if limit:
            specs = specs[:limit]
        n = len(specs)

        for i, spec in enumerate(specs):
            if progress_every and (i % progress_every == 0 or i == n - 1):
                ok = sum(1 for r in results if r.status == TestStatus.OK)
                elapsed = time.time() - started_at
                rate = (i + 1) / max(elapsed, 0.01)
                print(
                    f"  [{i+1}/{n}] OK={ok} ({elapsed:.0f}s, {rate:.1f}/s)",
                    file=sys.stderr,
                )
            res = self.run_one(spec, suite=suite)
            results.append(res)

        finished_at = time.time()
        summary = self._aggregate(run_id, suite, started_at, finished_at, results)

        # Persist
        results_file = self.settings.results_dir / f"{suite}_{run_id}.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, "w") as f:
            json.dump({
                "summary": summary.to_dict(),
                "results": [r.to_dict() for r in results],
            }, f, indent=2, default=str)
        summary.results_file = str(results_file)

        return summary

    def _aggregate(
        self,
        run_id: str,
        suite: str,
        started_at: float,
        finished_at: float,
        results: List[TestResult],
    ) -> RunSummary:
        n = len(results)
        by_status = Counter(r.status.value for r in results)
        by_source = Counter(r.source for r in results)
        by_category = Counter(r.category for r in results)
        ok_times = [r.inference_time_s * 1000 for r in results if r.status == TestStatus.OK and r.inference_time_s > 0]
        if ok_times:
            p50 = _percentile(ok_times, 50)
            p90 = _percentile(ok_times, 90)
            p99 = _percentile(ok_times, 99)
            mean = sum(ok_times) / len(ok_times)
        else:
            p50 = p90 = p99 = mean = 0.0

        correctness_results = [r for r in results if r.tolerance_passed is not None]
        n_correctness = len(correctness_results)
        n_within_tol = sum(1 for r in correctness_results if r.tolerance_passed)
        max_diff = max((r.max_abs_diff or 0) for r in correctness_results) if correctness_results else 0.0

        # Use pre-simplification counts without reopening models outside the worker.
        ops: Counter = Counter()
        for r in results:
            if r.status == TestStatus.OK:
                ops.update(r.metadata.get("ops", {}))

        return RunSummary(
            suite=suite,
            backend=self.backend,
            device_id=self.device_id,
            run_id=run_id,
            started_at=started_at,
            finished_at=finished_at,
            duration_s=round(finished_at - started_at, 2),
            total=n,
            by_status=dict(by_status),
            by_source=dict(by_source),
            by_category=dict(by_category),
            inference_time_p50_ms=round(p50, 3),
            inference_time_p90_ms=round(p90, 3),
            inference_time_p99_ms=round(p99, 3),
            inference_time_mean_ms=round(mean, 3),
            correctness_samples=n_correctness,
            correctness_within_tol=n_within_tol,
            correctness_max_diff=round(max_diff, 6),
            ops_covered=dict(ops.most_common(100)),
        )


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)
