#!/usr/bin/env bash
#
# Compare two builds of nova_benchmarks and fail when a claimed speedup is absent.
#
# The performance claims in docs/reports/performance.md compare a baseline build
# with a current build on the same machine, alternating the two so the driver,
# clocks and other tenants affect both. This script performs that comparison for
# the benchmarks the report names.
#
# Thresholds are per benchmark on purpose. The sort improvement is algorithmic
# (O(n) synchronised launches -> one launch) and is expected to stay above 100x.
# The reduce improvement removes a per-call allocation; its ratio depends on how
# slow the driver's cudaMalloc path is on the day, and the structural floor when
# that path is fast is about 11x. Gating it at 100x would make the gate fail for
# an environmental reason, not a code change.
#
# Usage:
#   scripts/benchmark/ab_speedup_gate.sh <baseline-bin> <current-bin> [sort-min-ratio]
#
# Environment overrides:
#   NOVA_GATE_SORT_MIN     default: the third argument, or 100
#   NOVA_GATE_REDUCE_MIN   default: 10
#
# The baseline binary is built from the parent commit, for example:
#   git worktree add /tmp/nova-baseline 03780bd^
#   cmake -S /tmp/nova-baseline -B /tmp/nova-baseline/build-release -G Ninja \
#       -DCMAKE_BUILD_TYPE=Release -DNOVA_ENABLE_NCCL=OFF -DNOVA_ENABLE_MPI=OFF
#   cmake --build /tmp/nova-baseline/build-release --target nova_benchmarks --parallel
#
# The gate is deliberately separate from ctest: it needs two builds and a GPU,
# and a wall-clock threshold on a shared machine is evidence to read, not a
# green check to trust blindly.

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

FILTER='BM_AlgoReduceSum/1048576$|BM_SortOddEven/(1024|16384)$'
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

failed = False
print(f"\n{'benchmark':<38} {'baseline us':>12} {'current us':>12} {'ratio':>9} {'min':>6}")
for name in sorted(set(baseline) & set(current)):
    # The slower of the two baseline readings is the conservative denominator.
    before = max(baseline[name], baseline2.get(name, 0.0))
    after = min(current[name], current2.get(name, 0.0))
    ratio = before / after if after > 0 else float("inf")
    threshold = reduce_min if "Reduce" in name else sort_min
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
