#!/usr/bin/env bash
# Run all standard suites sequentially and produce a comparison report.
#
# Usage:
#   ./scripts/run_all_suites.sh [output_dir]
#
# Each suite writes its result file under <output_dir>/. After all runs,
# a summary comparison report is written too.

set -euo pipefail

OUTPUT_DIR="${1:-data/results/batch_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(cd -- "$OUTPUT_DIR" && pwd -P)

echo "==> Output dir: $OUTPUT_DIR"
echo

export ITEST_RESULTS_DIR="$OUTPUT_DIR"
declare -A results=()
status=0
for suite in smoke torchvision timm_small synthetic correctness; do
    echo "==> Running suite: $suite"
    summary="$OUTPUT_DIR/${suite}.summary.json"
    infinitensor-test-run --suite "$suite" 2>"$OUTPUT_DIR/${suite}.log" \
        | tee "$summary" || status=1

    # Failed models still produce a reportable run. An empty suite does not.
    if [[ ! -s "$summary" ]] \
            || ! json=$(python -c 'import json, sys; print(json.load(sys.stdin)["results_file"])' < "$summary") \
            || [[ ! -f "$json" ]]; then
        echo "No results for $suite" >&2
        status=1
        continue
    fi
    results[$suite]=$json
    infinitensor-test-report "$json" -f both -o "$OUTPUT_DIR/${suite}_report" || status=1
done

if [[ -n ${results[smoke]:-} && -n ${results[torchvision]:-} ]]; then
    echo "==> Comparing smoke vs torchvision"
    infinitensor-test-compare "${results[smoke]}" "${results[torchvision]}" \
        -o "$OUTPUT_DIR/compare_smoke_vs_torchvision.md" || status=1
fi

echo
echo "==> All done. See: $OUTPUT_DIR"
ls -la "$OUTPUT_DIR"
exit "$status"
