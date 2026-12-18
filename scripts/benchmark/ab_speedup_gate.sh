#!/usr/bin/env bash
#
# Compare two nova_benchmarks builds on the same machine and fail when a
# speedup threshold is absent. Alternating the binaries balances load changes.
# Thresholds are per benchmark; reduce is gated lower because its ratio depends
# on the driver's cudaMalloc path.
#
# Usage:
#   scripts/benchmark/ab_speedup_gate.sh <baseline-bin> <current-bin> [sort-min-ratio]
#
# Environment overrides:
#   NOVA_GATE_SORT_MIN     default: the third argument, or 100
#   NOVA_GATE_REDUCE_MIN   default: 10
#
# Needs two builds and a GPU, so it is deliberately separate from ctest.

set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "usage: $0 <baseline-bin> <current-bin> [min-ratio]" >&2
    exit 2
fi

BASELINE_BIN=$1
CURRENT_BIN=$2
MIN_RATIO=${3:-100}

for bin in "$BASELINE_BIN" "$CURRENT_BIN"; do
    if [[ ! -x "$bin" ]]; then
        echo "error: not an executable: $bin" >&2
        exit 2
    fi
done

FILTER='BM_AlgoReduceSum/1048576$|BM_RadixSort/(1024|16384)$'
WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT

run_one() {
    local bin=$1 out=$2
    "$bin" \
        --benchmark_filter="$FILTER" \
        --benchmark_min_time=0.05s \
        --benchmark_repetitions=3 \
        --benchmark_report_aggregates_only=true \
        --benchmark_format=json \
        --benchmark_out="$out" >/dev/null 2>&1
}

echo "Baseline: $BASELINE_BIN"
echo "Current : $CURRENT_BIN"
echo "GPU     : ${CUDA_VISIBLE_DEVICES:-all visible devices}"

# Alternate the two binaries so a load change between the runs moves both.
run_one "$BASELINE_BIN" "$WORK_DIR/baseline.json"
run_one "$CURRENT_BIN" "$WORK_DIR/current.json"
run_one "$CURRENT_BIN" "$WORK_DIR/current2.json"
run_one "$BASELINE_BIN" "$WORK_DIR/baseline2.json"

python3 - "$WORK_DIR" "$MIN_RATIO" <<'PY'
import json
import math
import os
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
sort_min = float(os.environ.get("NOVA_GATE_SORT_MIN", sys.argv[2]))
reduce_min = float(os.environ.get("NOVA_GATE_REDUCE_MIN", "10"))
thresholds = {
    "BM_AlgoReduceSum/1048576": reduce_min,
    "BM_RadixSort/1024": sort_min,
    "BM_RadixSort/16384": sort_min,
}


def medians(path):
    if not path.is_file():
        print(f"error: missing benchmark JSON: {path.name}", file=sys.stderr)
        sys.exit(2)
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read {path.name}: {exc}", file=sys.stderr)
        sys.exit(2)
    benchmarks = data.get("benchmarks") if isinstance(data, dict) else None
    if not isinstance(benchmarks, list):
        print(f"error: {path.name} has no benchmarks list", file=sys.stderr)
        sys.exit(2)
    result = {}
    for bench in benchmarks:
        if not isinstance(bench, dict):
            continue
        name = bench.get("name")
        if not isinstance(name, str) or not name.endswith("_median"):
            continue
        value = bench.get("real_time")
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            print(f"error: invalid reading for {name} in {path.name}: {value!r}", file=sys.stderr)
            sys.exit(2)
        result[name[: -len("_median")]] = float(value)
    return result


data = {
    run: medians(work / f"{run}.json")
    for run in ("baseline", "baseline2", "current", "current2")
}

missing = sorted(
    f"{name} ({run})"
    for name in thresholds
    for run in data
    if name not in data[run]
)
if missing:
    print("error: benchmark(s) missing from a run: " + ", ".join(missing), file=sys.stderr)
    sys.exit(2)

failed = False
print(f"\n{'benchmark':<38} {'baseline us':>12} {'current us':>12} {'ratio':>9} {'min':>6}")
for name in sorted(thresholds):
    # Conservative: slowest baseline reading over fastest current reading.
    before = min(data["baseline"][name], data["baseline2"][name])
    after = max(data["current"][name], data["current2"][name])
    ratio = before / after
    threshold = thresholds[name]
    status = "PASS" if ratio >= threshold else "FAIL"
    if ratio < threshold:
        failed = True
    print(f"{name:<38} {before:>12.1f} {after:>12.1f} {ratio:>8.1f}x {threshold:>5.0f}x {status:>6}")

print()
if failed:
    print("speedup gate FAILED: a benchmark is below its threshold")
    sys.exit(1)
print("speedup gate passed: every listed benchmark meets its threshold")
PY
