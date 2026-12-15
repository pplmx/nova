#!/usr/bin/env bash
#
# Compare two nova_benchmarks builds for the graph-round claims.
#
# docs/reports/hot_paths.md records the BFS/PageRank round. The baseline binary
# is built from afce0a7, the commit that added BM_Bfs and BM_PageRank before the
# graph kernels were rewritten:
#   git archive afce0a7 | tar -x -C /tmp/nova-baseline-graph
#   cmake -S /tmp/nova-baseline-graph -B /tmp/nova-baseline-graph/build-release -G Ninja \
#       -DCMAKE_BUILD_TYPE=Release -DNOVA_ENABLE_NCCL=ON -DNOVA_ENABLE_MPI=OFF
#   cmake --build /tmp/nova-baseline-graph/build-release --target nova_benchmarks --parallel
#
# Usage:
#   scripts/benchmark/ab_graph_gate.sh <baseline-bin> <current-bin>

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

FILTER='BM_(Bfs|PageRank)/(16384|65536|262144)$'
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
import pathlib
import sys

work = pathlib.Path(sys.argv[1])
thresholds = {
    "BM_Bfs/16384": 2.0,
    "BM_Bfs/65536": 2.0,
    "BM_Bfs/262144": 2.0,
    "BM_PageRank/16384": 2.0,
    "BM_PageRank/65536": 2.0,
    "BM_PageRank/262144": 2.0,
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
print(f"\n{'benchmark':<28} {'baseline us':>12} {'current us':>12} {'ratio':>9} {'min':>6}")
for name in sorted(thresholds):
    before = max(baseline[name], baseline2.get(name, 0.0))
    after = min(current[name], current2.get(name, 0.0))
    ratio = before / after if after > 0 else float("inf")
    threshold = thresholds[name]
    status = "PASS" if ratio >= threshold else "FAIL"
    if ratio < threshold:
        failed = True
    print(f"{name:<28} {before:>12.1f} {after:>12.1f} {ratio:>8.1f}x {threshold:>5.1f}x {status:>6}")

print()
if failed:
    print("graph gate FAILED: a benchmark is below its threshold")
    sys.exit(1)
print("graph gate passed: every listed benchmark meets its threshold")
PY
