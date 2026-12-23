"""CLI: `infinitensor-test-run`

Runs a suite (or a custom filter) of models through InfiniTensor.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from dataclasses import replace
from itertools import islice, zip_longest
from pathlib import Path

from infinitensor_test.config import get_settings
from infinitensor_test.models.catalog import ModelCatalog
from infinitensor_test.models.spec import ModelCategory, ModelSource
from infinitensor_test.runner.subprocess_runner import SubprocessTestEngine


def _manifest_catalog(catalog, path):
    """Select the exact collected invocations from an expansion manifest."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    rows = manifest["models"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a non-empty models list")
    selected = []
    available = {}
    for spec in catalog.filter():
        for source in {spec.source_id or spec.source.value, *spec.metadata.get("source_ids", [])}:
            if (source, spec.name) in available:
                raise ValueError(f"ambiguous collected model {source}:{spec.name}")
            available[source, spec.name] = spec
    seen = set()
    for row in rows:
        key = row["source"], row["name"]
        spec = available.get(key)
        if spec is None or not spec.path or not spec.path.is_file():
            raise ValueError(f"missing collected model {key}")
        if spec.short_id() in seen:
            raise ValueError(f"duplicate model {key}")
        seen.add(spec.short_id())
        if row.get("task") and row["task"] != spec.metadata.get("task", spec.category.value):
            raise ValueError(f"task mismatch for {key}")
        if row.get("architecture_sha256"):
            # The worker verifies the graph it actually loads, before specialization.
            spec = replace(spec, metadata={**spec.metadata,
                                           "expected_architecture_sha256": row["architecture_sha256"]})
        if row.get("inputs_sha256"):
            if spec.metadata.get("validation", {}).get("inputs_sha256") != row["inputs_sha256"]:
                raise ValueError(f"input mismatch for {key}")
        selected.append(spec)
    missing = set(manifest.get("required_tasks", [])) - {
        s.metadata.get("task", s.category.value) for s in selected
    }
    if missing:
        raise ValueError(f"missing required tasks: {sorted(missing)}")
    return ModelCatalog(catalog.models_dir, selected), manifest.get("seed")


def _suite_catalog(catalog, sources):
    """Match plugins even when their members were collected via a larger source."""
    from infinitensor_test.models.registry import get_source

    subsets = [src for src in sources if src.startswith("synthetic_") and src != "synthetic_full"]
    synthetic = {s.name for src in subsets for s in get_source(src)()}

    def matches(spec):
        if spec.source == ModelSource.SYNTHETIC:
            return "synthetic_full" in sources or spec.name in synthetic
        if spec.source == ModelSource.TIMM and "timm_small" in sources:
            return 0 < spec.size_hint_bytes <= 30 * 1024**2
        ids = {spec.source_id or spec.source.value, *spec.metadata.get("source_ids", [])}
        return not ids.isdisjoint(sources)

    return ModelCatalog(catalog.models_dir, [s for s in catalog if matches(s)])


def _sample_tasks(catalog, limit):
    """Take one model per task per round, independent of source grouping."""
    groups = defaultdict(list)
    for spec in catalog:
        groups[spec.metadata.get("task") or spec.category.value].append(spec)
    rounds = zip_longest(*groups.values())
    return ModelCatalog(catalog.models_dir, list(islice((s for batch in rounds for s in batch if s), limit)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="infinitensor-test-run",
                                  description="Run InfiniTensor test suite")
    p.add_argument("--suite", default=None,
                    help="Named suite (smoke, quick, full, correctness, ci, ...)")
    p.add_argument("--manifest", type=Path, help="Require every entry in an expansion manifest and compare outputs")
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
    p.add_argument("--backend", help="cpu (NativeCpu), infini-cpu (InfiniOps), cuda (nvidia) or InfiniRT device")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-progress", action="store_true")
    args = p.parse_args(argv)

    if args.manifest and any((args.suite, args.sources, args.categories, args.tags, args.name_glob, args.limit)):
        p.error("--manifest selects an exact set and cannot be combined with a suite or filters")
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
        if s.sources and not args.sources and args.suite not in ("correctness", "full"):
            catalog = _suite_catalog(catalog, s.sources)
        if s.limit and not args.limit:
            args.limit = s.limit
        if s.check_correctness and not args.check_correctness:
            args.check_correctness = True

    # Apply filters
    if args.manifest:
        try:
            catalog, seed = _manifest_catalog(catalog, args.manifest)
            if args.seed is None:
                args.seed = seed
        except (KeyError, TypeError, ValueError, OSError) as error:
            p.error(f"Invalid model selection: {error}")
        args.check_correctness = True
    else:
        # Only a deliberate size limit should truncate an existing corpus.
        sample = args.suite == "correctness"
        size_limit = settings.max_model_size_bytes
        if (sample or args.suite == "full") and "max_model_size_bytes" not in getattr(settings, "_explicit", ()):
            size_limit = None
        catalog = catalog.filter(
            sources=args.sources,
            categories=[ModelCategory(x) for x in (args.categories or [])],
            tags=args.tags,
            name_glob=args.name_glob,
            max_size_bytes=size_limit,
            limit=None if sample else args.limit,
        )
        if sample:
            catalog = _sample_tasks(catalog, args.limit)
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
        suite=args.suite or ("manifest" if args.manifest else "custom"),
        progress_every=0 if args.no_progress else 50,
    )
    print(json.dumps(summary.to_dict(), indent=2, default=str))
    return 0 if summary.total and summary.by_status.get("ok", 0) == summary.total else 1


if __name__ == "__main__":
    sys.exit(main())
