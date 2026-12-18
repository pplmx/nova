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
echo "  Nova Coverage Report Generator"
echo "========================================"
echo "Build directory: $BUILD_DIR"
echo "Coverage directory: $COVERAGE_DIR"
echo ""

# Check dependencies
if ! command -v lcov &> /dev/null; then
    echo "Error: lcov not found. Install with: apt install lcov"
    exit 1
fi

if ! command -v genhtml &> /dev/null; then
    echo "Error: genhtml not found. Install with: apt install lcov"
    exit 1
fi

# Create output directories
mkdir -p "$COVERAGE_DIR/lcov"
mkdir -p "$COVERAGE_DIR/module"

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

echo "Capturing coverage data..."
cd "$BUILD_DIR"

# Capture coverage from all .gcda and .gcno files. Source paths are relative to
# the repository root, not the build directory.
if ! lcov --capture --directory . \
    --output-file "$COVERAGE_DIR/lcov/app.info" \
    --base-dir "$REPO_ROOT" \
    --gcov-tool gcov; then
    echo "Error: lcov capture failed" >&2
    exit 1
fi

# Remove system headers and third-party code
if ! lcov --remove "$COVERAGE_DIR/lcov/app.info" \
    '/usr/*' \
    --output-file "$COVERAGE_DIR/lcov/filtered.info" \
    2>/dev/null; then
    cp "$COVERAGE_DIR/lcov/app.info" "$COVERAGE_DIR/lcov/filtered.info"
fi

# Extract both public headers and implementation sources; extracting only
# include/ would discard every line in src/cuda.
if ! lcov --extract "$COVERAGE_DIR/lcov/filtered.info" \
    "$REPO_ROOT/include/cuda/*" \
    "$REPO_ROOT/src/cuda/*" \
    --output-file "$COVERAGE_DIR/lcov/total.info"; then
    echo "Error: lcov found no coverage data under $REPO_ROOT/include/cuda or $REPO_ROOT/src/cuda" >&2
    exit 1
fi

# Generate per-module coverage from both header and source trees.
declare -A SEEN_MODULES=()
MODULES=()
for root in "$REPO_ROOT/include/cuda" "$REPO_ROOT/src/cuda"; do
    for module_dir in "$root"/*/; do
        [ -d "$module_dir" ] || continue
        module=$(basename "$module_dir")
        if [ -z "${SEEN_MODULES[$module]:-}" ]; then
            SEEN_MODULES[$module]=1
            MODULES+=("$module")
        fi
    done
done

for module in "${MODULES[@]}"; do
    patterns=()
    if [ -d "$REPO_ROOT/include/cuda/$module" ]; then
        patterns+=("$REPO_ROOT/include/cuda/$module/*")
    fi
    if [ -d "$REPO_ROOT/src/cuda/$module" ]; then
        patterns+=("$REPO_ROOT/src/cuda/$module/*")
    fi
    lcov --extract "$COVERAGE_DIR/lcov/filtered.info" \
        "${patterns[@]}" \
        --output-file "$COVERAGE_DIR/module/${module}.info" \
        2>/dev/null || true
done

TOTAL_LINES=$(coverage_percent "$COVERAGE_DIR/lcov/total.info" lines)
TOTAL_BRANCHES=$(coverage_percent "$COVERAGE_DIR/lcov/total.info" branches)
TOTAL_FUNCTIONS=$(coverage_percent "$COVERAGE_DIR/lcov/total.info" functions)

if [ "$TOTAL_LINES" = "N/A" ]; then
    echo "Error: no line coverage records found in $COVERAGE_DIR/lcov/total.info" >&2
    exit 1
fi

echo "Generating HTML report..."
if ! genhtml "$COVERAGE_DIR/lcov/total.info" \
    --output-directory "$COVERAGE_DIR/index.html" \
    --title "Nova Coverage Report" \
    --show-details \
    --branch-coverage \
    --function-coverage; then
    echo "Error: genhtml failed" >&2
    exit 1
fi

# Generate module-specific reports
for module in "${MODULES[@]}"; do
    if [ -s "$COVERAGE_DIR/module/${module}.info" ]; then
        genhtml "$COVERAGE_DIR/module/${module}.info" \
            --output-directory "$COVERAGE_DIR/index.html/module/${module}" \
            --title "Nova $module Coverage" \
            --show-details \
            2>/dev/null || true
    fi
done

format_percent() {
    if [ "$1" = "N/A" ]; then
        echo "N/A"
    else
        echo "$1%"
    fi
}

echo ""
echo "========================================"
echo "  Coverage Summary"
echo "========================================"
echo "Line Coverage:     $(format_percent "$TOTAL_LINES")"
echo "Branch Coverage:   $(format_percent "$TOTAL_BRANCHES")"
echo "Function Coverage: $(format_percent "$TOTAL_FUNCTIONS")"
echo ""
echo "HTML Report: file://$COVERAGE_DIR/index.html/index.html"
echo "========================================"

MIN_COVERAGE="${NOVA_COVERAGE_MIN:-}"
if [ -z "$MIN_COVERAGE" ]; then
    MIN_COVERAGE=$(sed -n 's/^NOVA_COVERAGE_MIN:[^=]*=//p' "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -1)
fi
MIN_COVERAGE="${MIN_COVERAGE:-80}"
if awk -v have="$TOTAL_LINES" -v want="$MIN_COVERAGE" 'BEGIN { exit !(have + 0 >= want + 0) }'; then
    echo "Coverage ($TOTAL_LINES%) meets minimum ($MIN_COVERAGE%)"
    exit 0
else
    echo "Coverage ($TOTAL_LINES%) below minimum ($MIN_COVERAGE%)" >&2
    exit 1
fi
