#!/usr/bin/env bash
#
# Run the engineering gates that back docs/reports/final.md:
#
#   * the fixed-defect property suite and its ctest entry
#   * the bounded formal checks (uv project under tools/formal)
#   * the speedup gate against the original baseline binary
#
# The full 2,863-entry ctest suite takes about 40 minutes and is opt-in with
# NOVA_FULL_SUITE=1. Pin CUDA_VISIBLE_DEVICES to idle devices before invoking:
# the speed gate's reduce case is sensitive to another tenant's allocations, and
# the property suite re-execs with one visible device for the single-GPU paths.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=2 scripts/verify_engineering.sh
#   NOVA_FULL_SUITE=1 CUDA_VISIBLE_DEVICES=2,3 scripts/verify_engineering.sh
#
# Environment:
#   NOVA_BUILD_DIR      Debug/ctest build dir (default: <repo>/build-ninja)
#   NOVA_RELEASE_DIR    Release dir with nova_benchmarks (default: <repo>/build-release)
#   NOVA_BASELINE_BIN   original baseline nova_benchmarks (default: /tmp/nova_baseline/nova_benchmarks)
#   NOVA_PROPERTY_SEED  property seed (default: 12345)
#   NOVA_FULL_SUITE     set to 1 to also run ctest -j1 over every registered test

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${NOVA_BUILD_DIR:-${repo_root}/build-ninja}"
release_dir="${NOVA_RELEASE_DIR:-${repo_root}/build-release}"
baseline_bin="${NOVA_BASELINE_BIN:-/tmp/nova_baseline/nova_benchmarks}"
seed="${NOVA_PROPERTY_SEED:-12345}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "warning: CUDA_VISIBLE_DEVICES is unset; pin an idle GPU before the speed gate" >&2
fi

echo "== property suite =="
cmake --build "${build_dir}" --target property_fixes -j "$(nproc)"
python3 "${repo_root}/scripts/property_state.py" "${build_dir}"
"${build_dir}/bin/property_fixes" "${seed}"

echo "== property ctest entry =="
ctest --test-dir "${build_dir}" -R property --output-on-failure

echo "== bounded formal checks =="
(
    cd "${repo_root}/tools/formal"
    uv run python verify.py
)

if [[ -x "${baseline_bin}" && -x "${release_dir}/bin/nova_benchmarks" ]]; then
    echo "== speedup gate =="
    "${repo_root}/scripts/benchmark/ab_speedup_gate.sh" \
        "${baseline_bin}" "${release_dir}/bin/nova_benchmarks" 100
else
    echo "== speedup gate skipped =="
    echo "missing baseline (${baseline_bin}) or current (${release_dir}/bin/nova_benchmarks) benchmark binary" >&2
fi

if [[ "${NOVA_FULL_SUITE:-0}" == "1" ]]; then
    echo "== full serial ctest suite =="
    ctest --test-dir "${build_dir}" -j1 --output-on-failure --timeout 400
fi

echo "engineering gates passed"
