#!/usr/bin/env bash
#
# Compare hot-path benchmarks between two nova_benchmarks builds on the same
# machine, alternating binaries so load changes affect both.
#
# Usage:
#   scripts/benchmark/ab_hot_paths_gate.sh <baseline-bin> <current-bin>

set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "usage: $0 <baseline-bin> <current-bin>" >&2
    exit 2
fi

BASELINE_BIN=$1
CURRENT_BIN=$2

for bin in "$BASELINE_BIN" "$CURRENT_BIN"; do
    if [[ ! -x "$bin" ]]; then
        echo "error: not an executable: $bin" >&2
        exit 2
    fi
done

FILTER='BM_(Softmax/64/1024|Softmax/64/4096|LayerNorm/1024/1024|LayerNorm/1024/4096|LayerNormInference/1024/4096|Fp8GemmForward/512|Fp8GemmBackward/512|SdpaForward/512/8/64|SdpaBackward/512/8/64|SparseSpmv/1048576|SparseSpmv/4194304)$'
WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT

run_one() {
    local bin=$1 out=$2
    "$bin" \
        --benchmark_filter="$FILTER" \
        --benchmark_min_time=0.1s \
        --benchmark_repetitions=3 \
        --benchmark_report_aggregates_only=true \
        --benchmark_format=json \
        --benchmark_out="$out" >/dev/null 2>&1
}

echo "Baseline: $BASELINE_BIN"
echo "Current : $CURRENT_BIN"
echo "GPU     : ${CUDA_VISIBLE_DEVICES:-all visible devices}"

run_one "$BASELINE_BIN" "$WORK_DIR/baseline.json"
run_one "$CURRENT_BIN" "$WORK_DIR/current.json"
run_one "$CURRENT_BIN" "$WORK_DIR/current2.json"
run_one "$BASELINE_BIN" "$WORK_DIR/baseline2.json"

python3 - "$WORK_DIR" <<'PY'
import json
import math
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
thresholds = {
    "BM_Softmax/64/1024": 4.0,
    "BM_Softmax/64/4096": 10.0,
    "BM_LayerNorm/1024/1024": 10.0,
    "BM_LayerNorm/1024/4096": 20.0,
    "BM_LayerNormInference/1024/4096": 20.0,
    "BM_Fp8GemmForward/512": 4.0,
    "BM_Fp8GemmBackward/512": 4.0,
    "BM_SdpaForward/512/8/64": 4.0,
    "BM_SdpaBackward/512/8/64": 4.0,
    "BM_SparseSpmv/1048576": 2.0,
    "BM_SparseSpmv/4194304": 1.2,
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
print(f"\n{'benchmark':<36} {'baseline us':>12} {'current us':>12} {'ratio':>9} {'min':>6}")
for name in sorted(thresholds):
    # Conservative: slowest baseline reading over fastest current reading.
    before = min(data["baseline"][name], data["baseline2"][name])
    after = max(data["current"][name], data["current2"][name])
    ratio = before / after
    threshold = thresholds[name]
    status = "PASS" if ratio >= threshold else "FAIL"
    if ratio < threshold:
        failed = True
    print(f"{name:<36} {before:>12.1f} {after:>12.1f} {ratio:>8.1f}x {threshold:>5.1f}x {status:>6}")

print()
if failed:
    print("hot-path gate FAILED: a benchmark is below its threshold")
    sys.exit(1)
print("hot-path gate passed: every listed benchmark meets its threshold")
PY
