#!/bin/bash

set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

COMPILER="$REPO_ROOT/bin/nanoc_c"
TIMEOUT_SECONDS="${EXAMPLE_REGRESSION_TIMEOUT:-20}"
work_dir="$(mktemp -d "${TMPDIR:-/tmp}/example_regressions.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT

if [ ! -x "$COMPILER" ]; then
    echo "ERROR: $COMPILER is not built"
    exit 1
fi

export NANO_MODULE_PATH="${NANO_MODULE_PATH:-$REPO_ROOT/modules}"

failures=0
compile_example() {
    local source="$1"
    local directory="${2:-$REPO_ROOT}"
    local name="${source##*/}"
    name="${name%.nano}"
    local log="$work_dir/$name.log"

    echo "Compiling $source..."
    if (cd "$directory" && python3 "$REPO_ROOT/tests/run_example_compiler.py" \
            "$TIMEOUT_SECONDS" "$COMPILER" "$source" -o "$work_dir/$name") >"$log" 2>&1; then
        echo "  ✓ $source"
        return
    else
        local status=$?
    fi

    echo "  ✗ $source (exit $status)"
    if [ "$status" -eq 142 ]; then
        echo "    compilation exceeded ${TIMEOUT_SECONDS}s"
    else
        while IFS= read -r line; do
            echo "    $line"
        done < "$log"
    fi
    if [ "$status" -eq 125 ]; then
        exit 1
    fi
    failures=$((failures + 1))
}

compile_example examples/graphics/sdl_game_of_life.nano
compile_example examples/audio/sdl_nanoamp.nano
compile_example audio/sdl_nanoamp.nano "$REPO_ROOT/examples"
compile_example examples/opl/opl_cli.nano
compile_example opl/opl_cli.nano "$REPO_ROOT/examples"
compile_example examples/language/nl_pi_calculator.nano

if [[ -x "$work_dir/nl_pi_calculator" ]]; then
    if perl -e 'alarm shift; exec @ARGV' "$TIMEOUT_SECONDS" "$work_dir/nl_pi_calculator" >"$work_dir/pi-default.out" &&
       grep -Fxq 'Method 5: Using C math library' "$work_dir/pi-default.out" &&
       perl -e 'alarm shift; exec @ARGV' "$TIMEOUT_SECONDS" "$work_dir/nl_pi_calculator" 5 >"$work_dir/pi-precision.out" &&
       grep -Fxq 'Result: 3.14159' "$work_dir/pi-precision.out"; then
        echo '  ✓ I run the Pi calculator with default and five-place precision.'
    else
        echo '  ✗ I expected the default calculator output and a five-place result.'
        failures=$((failures + 1))
    fi
fi

if [ "$failures" -ne 0 ]; then
    echo "ERROR: $failures example regression(s) failed"
    exit 1
fi

echo "Example regressions passed"
