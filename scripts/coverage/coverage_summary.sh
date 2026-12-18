#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${1:-$REPO_ROOT/build}"

if [ ! -d "$BUILD_DIR" ]; then
    echo "Error: build directory not found: $BUILD_DIR" >&2
    exit 1
fi
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"
COVERAGE_DIR="$BUILD_DIR/coverage"

echo "========================================"
echo "  Nova Coverage Summary"
echo "========================================"
echo "Build directory: $BUILD_DIR"
echo ""

if [ ! -f "$COVERAGE_DIR/lcov/total.info" ]; then
    echo "Error: Coverage data not found. Run generate_coverage.sh first."
    exit 1
fi

coverage_percent() {
    local info=$1 metric=$2
    awk -v metric="$metric" '
        /^LF:/ { lf += substr($0, 4) }
        /^LH:/ { lh += substr($0, 4) }
        /^BRF:/ { brf += substr($0, 5) }
        /^BRH:/ { brh += substr($0, 5) }
        /^FNF:/ { fnf += substr($0, 5) }
        /^FNH:/ { fnh += substr($0, 5) }
        END {
            if (metric == "lines") { num = lh; den = lf }
            else if (metric == "branches") { num = brh; den = brf }
            else { num = fnh; den = fnf }
            if (den > 0) printf "%.1f", num * 100.0 / den
            else printf "N/A"
        }' "$info"
}

format_percent() {
    if [ "$1" = "N/A" ]; then
        echo "N/A"
    else
        echo "$1%"
    fi
}

TOTAL_LINES=$(coverage_percent "$COVERAGE_DIR/lcov/total.info" lines)
TOTAL_BRANCHES=$(coverage_percent "$COVERAGE_DIR/lcov/total.info" branches)
TOTAL_FUNCTIONS=$(coverage_percent "$COVERAGE_DIR/lcov/total.info" functions)

echo "## Overall Coverage"
printf "| Metric     | Coverage |\n"
printf "|------------|----------|\n"
printf "| Lines      | %s |\n" "$(format_percent "$TOTAL_LINES")"
printf "| Branches   | %s |\n" "$(format_percent "$TOTAL_BRANCHES")"
printf "| Functions  | %s |\n" "$(format_percent "$TOTAL_FUNCTIONS")"

echo ""
echo "## Coverage by Module"
printf "| Module     | Lines     | Branches  | Functions |\n"
printf "|------------|-----------|-----------|-----------|\n"

MODULES=()
for module_dir in "$REPO_ROOT"/include/cuda/*/; do
    [ -d "$module_dir" ] || continue
    MODULES+=("$(basename "$module_dir")")
done
for module in "${MODULES[@]}"; do
    if [ -s "$COVERAGE_DIR/module/${module}.info" ]; then
        lines=$(coverage_percent "$COVERAGE_DIR/module/${module}.info" lines)
        branches=$(coverage_percent "$COVERAGE_DIR/module/${module}.info" branches)
        funcs=$(coverage_percent "$COVERAGE_DIR/module/${module}.info" functions)
        printf "| %-10s | %9s | %9s | %9s |\n" "$module" "$(format_percent "$lines")" "$(format_percent "$branches")" "$(format_percent "$funcs")"
    fi
done

echo ""
echo "========================================"

if [ "$TOTAL_LINES" = "N/A" ]; then
    echo "Error: no line coverage records found in $COVERAGE_DIR/lcov/total.info" >&2
    exit 1
fi

# Check minimum coverage threshold with awk (bc is not installed on CI).
# The threshold comes from the environment, else the build's CMake cache,
# else 80.
MIN_COVERAGE="${NOVA_COVERAGE_MIN:-}"
if [ -z "$MIN_COVERAGE" ]; then
    MIN_COVERAGE=$(sed -n 's/^NOVA_COVERAGE_MIN:[^=]*=//p' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -1)
fi
MIN_COVERAGE="${MIN_COVERAGE:-80}"
if awk -v have="$TOTAL_LINES" -v want="$MIN_COVERAGE" 'BEGIN { exit !(have + 0 >= want + 0) }'; then
    echo "Coverage ($TOTAL_LINES%) meets minimum ($MIN_COVERAGE%)"
else
    echo "Coverage ($TOTAL_LINES%) below minimum ($MIN_COVERAGE%)"
    exit 1
fi
