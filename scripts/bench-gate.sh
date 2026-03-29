#!/usr/bin/env bash
# bench-gate.sh — CI regression gate for NanoLang stdlib benchmarks
#
# Compiles bench_stdlib.nano with --profile-json, runs it, then compares
# each function's avg_ns against a stored baseline.  Fails (exit 1) if
# any function regresses by more than REGRESSION_PCT percent.
#
# Usage:
#   scripts/bench-gate.sh                     # run & compare against baseline
#   scripts/bench-gate.sh --update-baseline   # run & save new baseline
#
# Baseline file: scripts/bench-baseline.json
# Requires: nanoc_c (built via `make`), jq

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
COMPILER="${REPO_ROOT}/bin/nanoc_c"
BENCH_SRC="${REPO_ROOT}/tests/bench_stdlib.nano"
BENCH_BIN="/tmp/nanolang_bench_gate"
BASELINE="${SCRIPT_DIR}/bench-baseline.json"
REGRESSION_PCT=${REGRESSION_PCT:-20}   # fail if avg_ns grows > N%

# ── dependency checks ────────────────────────────────────────────────────────
if ! command -v jq &>/dev/null; then
    echo "ERROR: jq is required but not found in PATH" >&2
    exit 1
fi
if [ ! -x "$COMPILER" ]; then
    echo "ERROR: compiler not found at $COMPILER — run 'make' first" >&2
    exit 1
fi

# ── compile bench program ────────────────────────────────────────────────────
echo "Compiling $BENCH_SRC with --profile-json..."
"$COMPILER" "$BENCH_SRC" --profile-json -o "$BENCH_BIN"

# ── run and capture JSON profile ─────────────────────────────────────────────
echo "Running benchmark..."
PROFILE_JSON="$("$BENCH_BIN" 2>/dev/null)"

if [ -z "$PROFILE_JSON" ]; then
    echo "ERROR: no JSON output from benchmark binary" >&2
    exit 1
fi

echo "$PROFILE_JSON" | jq . >/dev/null 2>&1 || {
    echo "ERROR: invalid JSON output from benchmark binary" >&2
    echo "$PROFILE_JSON" >&2
    exit 1
}

# ── update-baseline mode ─────────────────────────────────────────────────────
if [[ "${1:-}" == "--update-baseline" ]]; then
    echo "$PROFILE_JSON" > "$BASELINE"
    echo "Baseline saved to $BASELINE"
    echo "$PROFILE_JSON" | jq -r '.functions[] | "\(.name)  avg_ns=\(.avg_ns)  calls=\(.call_count)"'
    exit 0
fi

# ── compare against baseline ─────────────────────────────────────────────────
if [ ! -f "$BASELINE" ]; then
    echo "No baseline found at $BASELINE"
    echo "Run with --update-baseline to create one."
    echo "Current results:"
    echo "$PROFILE_JSON" | jq -r '.functions[] | "\(.name)  avg_ns=\(.avg_ns)  calls=\(.call_count)"'
    exit 0
fi

echo ""
echo "Comparing against baseline (regression threshold: ${REGRESSION_PCT}%)"
printf "%-36s  %12s  %12s  %8s  %s\n" "Function" "Base avg_ns" "Curr avg_ns" "Delta%" "Status"
printf "%-36s  %12s  %12s  %8s  %s\n" "--------" "-----------" "-----------" "------" "------"

FAIL=0
while IFS= read -r func_name; do
    base_avg=$(jq -r --arg n "$func_name" '.functions[] | select(.name == $n) | .avg_ns' "$BASELINE")
    curr_avg=$(echo "$PROFILE_JSON" | jq -r --arg n "$func_name" '.functions[] | select(.name == $n) | .avg_ns')

    if [ -z "$base_avg" ] || [ "$base_avg" = "null" ]; then
        printf "%-36s  %12s  %12s  %8s  NEW\n" "$func_name" "—" "${curr_avg:-?}" "—"
        continue
    fi
    if [ -z "$curr_avg" ] || [ "$curr_avg" = "null" ]; then
        printf "%-36s  %12s  %12s  %8s  MISSING\n" "$func_name" "$base_avg" "—" "—"
        continue
    fi

    # Compute delta percentage using awk (bash can't do floating point)
    delta_pct=$(awk -v b="$base_avg" -v c="$curr_avg" \
        'BEGIN { if (b == 0) { print 0 } else { printf "%.1f", (c - b) * 100.0 / b } }')
    exceeded=$(awk -v d="$delta_pct" -v t="$REGRESSION_PCT" \
        'BEGIN { print (d + 0 > t + 0) ? "yes" : "no" }')

    if [ "$exceeded" = "yes" ]; then
        STATUS="REGRESSED"
        FAIL=1
    else
        STATUS="ok"
    fi

    printf "%-36s  %12s  %12s  %8s%%  %s\n" "$func_name" "$base_avg" "$curr_avg" "$delta_pct" "$STATUS"
done < <(echo "$PROFILE_JSON" | jq -r '.functions[].name')

echo ""
if [ "$FAIL" -ne 0 ]; then
    echo "GATE FAILED: one or more functions regressed by more than ${REGRESSION_PCT}%" >&2
    exit 1
else
    echo "GATE PASSED: all functions within ${REGRESSION_PCT}% of baseline"
fi
