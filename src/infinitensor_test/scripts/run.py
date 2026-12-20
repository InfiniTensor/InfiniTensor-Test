"""CLI: `infinitensor-test-run`

Runs a suite (or a custom filter) of models through InfiniTensor.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from infinitensor_test.config import get_settings
from infinitensor_test.models.catalog import ModelCatalog
from infinitensor_test.models.spec import ModelCategory, ModelSource
from infinitensor_test.runner.subprocess_runner import SubprocessTestEngine


def main(argv=None):
    p = argparse.ArgumentParser(prog="infinitensor-test-run",
                                  description="Run InfiniTensor test suite")
    p.add_argument("--suite", default=None,
                    help="Named suite (smoke, quick, full, correctness, ci, ...)")
    p.add_argument("--sources", nargs="*", default=None,
                    help="Filter: source plugin ids (overrides suite)")
    p.add_argument("--categories", nargs="*", default=None,
                    help="Filter: category names")
    p.add_argument("--tags", nargs="*", default=None,
                    help="Filter: model tags")
    p.add_argument("--name-glob", default=None,
                    help="Filter: glob over model name")
    p.add_argument("--limit", type=int, default=None,
                    help="Cap number of models")
    p.add_argument("--check-correctness", action="store_true",
                    help="Compare against onnxruntime")
    p.add_argument("--tolerance", type=float, default=1e-3,
                    help="Correctness tolerance (default 1e-3)")
    p.add_argument("--backend", help="InfiniRT device name, cpu or cuda (alias for nvidia)")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        p.error("tolerance must be finite and nonnegative")
    if args.device_id < 0 or args.warmup < 0 or args.iterations < 1:
        p.error("invalid device index or iteration count")
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")

    settings = get_settings()
    settings.ensure_dirs()

    # Load existing catalog from disk
    catalog = ModelCatalog.load(settings.models_dir)
    if len(catalog) == 0:
        print("No catalog found. Run `infinitensor-test-collect` first.", file=sys.stderr)
        return 1

    # Apply suite config if given
    if args.suite:
        from infinitensor_test.utils.suites import get_suite
        s = get_suite(args.suite)
        if s.sources and not args.sources:
            # Suites describe collection plugins. At execution time a family
            # can have been collected via either the full or a subset plugin.
            args.sources = [
                next((family for family in ModelSource if source.startswith(family.value + "_")), source)
                for source in s.sources
            ]
        if s.limit and not args.limit:
            args.limit = s.limit
        if s.check_correctness and not args.check_correctness:
            args.check_correctness = True

    # Apply filters
    cats_enum = [ModelCategory(x) for x in (args.categories or [])]
    catalog = catalog.filter(
        sources=args.sources,
        categories=cats_enum or None,
        tags=args.tags,
        name_glob=args.name_glob,
        max_size_bytes=settings.max_model_size_bytes,
        limit=args.limit,
    )
    print(f"Running {len(catalog)} models", file=sys.stderr)

    if not len(catalog):
        return 1

    engine = SubprocessTestEngine(
        settings=settings, backend=args.backend or settings.backend, device_id=args.device_id,
        check_correctness=args.check_correctness, tolerance=args.tolerance,
        warmup=args.warmup, iterations=args.iterations, seed=args.seed,
        timeout_s=settings.inference_timeout_s,
    )

    # Run
    summary = engine.run_catalog(
        catalog,
        suite=args.suite or "custom",
        progress_every=0 if args.no_progress else 50,
    )
    print(json.dumps(summary.to_dict(), indent=2, default=str))
    return 0 if summary.total and summary.by_status.get("ok", 0) == summary.total else 1


if __name__ == "__main__":
    sys.exit(main())
