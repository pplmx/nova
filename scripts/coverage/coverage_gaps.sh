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
echo "  Nova Coverage Gap Analysis"
echo "========================================"
echo "Build directory: $BUILD_DIR"
echo ""

if [ ! -f "$COVERAGE_DIR/lcov/total.info" ]; then
    echo "Error: Coverage data not found. Run generate_coverage.sh first."
    exit 1
fi

mkdir -p "$COVERAGE_DIR/gaps"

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

echo "Extracting uncovered functions..."
awk -F: '
    /^SF:/ { file = substr($0, 4) }
    /^FNDA:/ {
        split(substr($0, 6), fields, ",")
        if ((fields[1] + 0) == 0) {
            printf "%s (%s)\n", fields[2], file
        }
    }' "$COVERAGE_DIR/lcov/total.info" | sort -u > "$COVERAGE_DIR/gaps/untested_functions.txt"

# Alternative: use lcov to extract uncovered functions
lcov --extract "$COVERAGE_DIR/lcov/total.info" \
    "$REPO_ROOT/include/cuda/*" \
    --output-file "$COVERAGE_DIR/gaps/uncovered.info" 2>/dev/null || true

# Generate summary by module
echo ""
echo "========================================"
echo "  Coverage Gaps by Module"
echo "========================================"

MODULES=()
for module_dir in "$REPO_ROOT"/include/cuda/*/; do
    [ -d "$module_dir" ] || continue
    MODULES+=("$(basename "$module_dir")")
done

for module in "${MODULES[@]}"; do
    if [ -s "$COVERAGE_DIR/module/${module}.info" ]; then
        coverage=$(coverage_percent "$COVERAGE_DIR/module/${module}.info" lines)
        printf "%-12s %s\n" "$module:" "$(format_percent "$coverage")"
    fi
done

echo ""
echo "Detailed gaps saved to: $COVERAGE_DIR/gaps/"
echo "========================================"
