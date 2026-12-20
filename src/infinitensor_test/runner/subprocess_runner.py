"""Subprocess-based runner that isolates each model run for memory safety.

InfiniTensor's CUDA runtime does NOT release memory back to the GPU after
model execution. Running many models sequentially in the same Python process
will OOM long before all models are tested.

This module provides a drop-in alternative that runs each model in a fresh
subprocess.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from infinitensor_test.config import Settings
from infinitensor_test.models.catalog import _dict_to_spec, _spec_to_dict
from infinitensor_test.runner.engine import TestEngine
from infinitensor_test.runner.result import TestResult, TestStatus


def _worker():
    request = json.load(sys.stdin.buffer)
    engine = TestEngine(Settings.from_dict(request["settings"]), **request["options"])
    result = engine.run_one(_dict_to_spec(request["spec"]), suite=request["suite"])
    Path(sys.argv[1]).write_text(json.dumps(result.to_dict()), encoding="utf-8")


class SubprocessTestEngine:
    """Run each model in a fresh subprocess for memory isolation."""

    def __init__(
        self,
        settings: Settings,
        backend: str = "cuda",
        check_correctness: bool = False,
        tolerance: float = 1e-3,
        warmup: int = 0,
        iterations: int = 1,
        timeout_s: float = 120.0,
        seed=None,
        device_id: int = 0,
    ):
        self.settings = settings
        self.backend = backend
        self.device_id = device_id
        self.seed = seed
        self.check_correctness = check_correctness
        self.tolerance = tolerance
        self.warmup = warmup
        self.iterations = iterations
        self.timeout_s = timeout_s

    def run_one(self, spec, suite=None):
        if spec.expected_rejection:
            return TestResult(uuid.uuid4().hex[:16], spec.name, spec.source.value,
                              spec.category.value, str(spec.path or ""), spec.size_hint_bytes,
                              TestStatus.SKIP, error_message="negative fixture; collection validation only")
        run_id = uuid.uuid4().hex[:16]
        base = TestResult(
            run_id=run_id, name=spec.name, source=spec.source.value,
            category=spec.category.value if hasattr(spec.category, 'value') else str(spec.category),
            file_path=str(spec.path or ""),
            file_size_bytes=spec.size_hint_bytes or 0,
            status=TestStatus.ERROR, tags=list(spec.tags or []), suite=suite,
        )
        started = time.monotonic()
        try:
            options = dict(backend=self.backend, device_id=self.device_id, seed=self.seed,
                           check_correctness=self.check_correctness, tolerance=self.tolerance,
                           warmup=self.warmup, iterations=self.iterations)
            request = dict(settings=self.settings.to_dict(), options=options,
                           spec=_spec_to_dict(spec), suite=suite)
            # Native libraries may log to stdout or crash during teardown.
            # Accept a result only after a clean exit, from a private file.
            with tempfile.TemporaryDirectory() as tmp:
                result = Path(tmp) / "result.json"
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]),
                                                     env.get("PYTHONPATH", "")])
                proc = subprocess.run(
                    [sys.executable, "-m", __name__, str(result)],
                    input=json.dumps(request, default=str).encode(), env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=self.timeout_s,
                )
                if proc.returncode or not result.is_file():
                    message = proc.stderr[-300:].decode(errors="replace")
                    raise ChildProcessError(f"worker exit {proc.returncode}: {message}")
                payload = json.loads(result.read_text(encoding="utf-8"))
                payload["status"] = TestStatus(payload["status"])
                return TestResult(**payload)
        except subprocess.TimeoutExpired:
            base.status = TestStatus.TIMEOUT
            base.error_type = "TimeoutError"
            base.error_message = f"timeout after {self.timeout_s}s"
        except Exception as e:
            base.error_type = type(e).__name__
            base.error_message = str(e)[:300]
        base.total_time_s = time.monotonic() - started
        return base

    def run_catalog(self, catalog, suite="full", limit=None, progress_every=50):
        run_id = uuid.uuid4().hex[:12]
        started_at = time.time()
        results = []
        specs = [spec for spec in catalog.specs if not spec.expected_rejection]
        if limit: specs = specs[:limit]
        n = len(specs)
        for i, spec in enumerate(specs):
            if progress_every and (i % progress_every == 0 or i == n - 1):
                ok = sum(1 for r in results if r.status == TestStatus.OK)
                elapsed = time.time() - started_at
                rate = (i + 1) / max(elapsed, 0.01)
                eta = (n - i - 1) / max(rate, 0.01)
                print(f"  [{i+1}/{n}] OK={ok} ({elapsed:.0f}s, {rate:.1f}/s, ETA={eta/60:.1f}min)", file=sys.stderr)
            res = self.run_one(spec, suite=suite)
            results.append(res)
            # Incremental save every 50 models
            if (i + 1) % 50 == 0:
                try:
                    ok_count = sum(1 for r in results if r.status == TestStatus.OK)
                    rf = self.settings.results_dir / f"{suite}_{run_id}.json"
                    rf.parent.mkdir(parents=True, exist_ok=True)
                    with open(rf, "w") as f:
                        json.dump({
                            "summary": {"progress": i+1, "total": n, "ok": ok_count, "saved_at": time.time()},
                            "results": [r.to_dict() for r in results],
                        }, f, indent=2, default=str)
                except Exception as e:
                    print(f"incr save error: {e}", file=sys.stderr)
        finished_at = time.time()
        summary = TestEngine._aggregate(self, run_id, suite, started_at, finished_at, results)
        results_file = self.settings.results_dir / f"{suite}_{run_id}.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, "w") as f:
            json.dump({
                "summary": summary.to_dict(),
                "results": [r.to_dict() for r in results],
            }, f, indent=2, default=str)
        summary.results_file = str(results_file)
        return summary


if __name__ == "__main__":
    _worker()
