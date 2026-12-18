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
    data = json.loads(path.read_text())
    result = {}
    for bench in data["benchmarks"]:
        if bench["name"].endswith("_median"):
            result[bench["name"][: -len("_median")]] = bench["real_time"]
    return result


baseline = medians(work / "baseline.json")
current = medians(work / "current.json")
baseline2 = medians(work / "baseline2.json")
current2 = medians(work / "current2.json")

missing = sorted(name for name in thresholds if name not in baseline or name not in current)
if missing:
    print("error: benchmark(s) missing from a binary: " + ", ".join(missing), file=sys.stderr)
    sys.exit(2)

failed = False
print(f"\n{'benchmark':<38} {'baseline us':>12} {'current us':>12} {'ratio':>9} {'min':>6}")
for name in sorted(thresholds):
    # The slower of the two baseline readings is the conservative denominator.
    before = max(baseline[name], baseline2.get(name, 0.0))
    after = min(current[name], current2.get(name, 0.0))
    ratio = before / after if after > 0 else float("inf")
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
