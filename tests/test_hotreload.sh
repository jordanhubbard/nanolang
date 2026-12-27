#!/bin/bash
# I check hot reload and module export listing in a running REPL.

set -euo pipefail

REPL="${1:-./bin/nanolang-repl}"
PASS=0
FAIL=0
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

run_repl() {
    printf '%s\n:quit\n' "$1" |
        perl -e 'alarm 10; exec @ARGV or die "I cannot start the REPL.\n"' "$REPL" 2>&1 |
        sed -E 's/^(nano> )+//'
}

check() {
    local desc="$1"
    local input="$2"
    local actual
    shift 2
    if actual=$(run_repl "$input") && "$@" <<< "$actual"; then
        echo "PASS: $desc"
        PASS=$((PASS + 1))
    else
        echo "FAIL: $desc"
        printf '%s\n' "$actual"
        FAIL=$((FAIL + 1))
    fi
}

MOD1="$WORK/mod1.nano"
cat > "$MOD1" <<'NANO'
pub fn double(x: int) -> int { return (* x 2) }
shadow double { assert (== (double 5) 10) }
NANO
check "import and call" \
    "$(printf 'from "%s" import double\n(double 5)' "$MOD1")" \
    grep -qxF '=> 10'

MOD2="$WORK/mod2.nano"
PATCH2="$WORK/patch2.nano"
cat > "$MOD2" <<'NANO'
pub fn triple(x: int) -> int { return (* x 2) }
shadow triple { assert (== (triple 4) 8) }
pub fn keep(x: int) -> int { return x }
shadow keep { assert (== (keep 7) 7) }
NANO
cat > "$PATCH2" <<'NANO'
pub fn triple(x: int) -> int { return (* x 3) }
shadow triple { assert (== (triple 4) 12) }

# I moved this function and changed its spacing.
pub fn keep(x: int) -> int { return  x }
shadow keep { assert (== (keep 7) 7) }
NANO

changed_body_report() {
    local actual
    actual=$(cat)
    [[ $(grep '^=> ' <<< "$actual") == $'=> 8\n=> 12' ]] &&
        grep -qxF '; keep [unchanged]' <<< "$actual" &&
        grep -qF '1 function(s) hot-patched, 0 new' <<< "$actual"
}
check ":reload patches the changed function and keeps its neighbor" \
    "$(printf 'from "%s" import triple, keep\n(triple 4)\n:reload %s\n(triple 4)' "$MOD2" "$PATCH2")" \
    changed_body_report

MOD3="$WORK/mod3.nano"
cat > "$MOD3" <<'NANO'
pub fn inc(x: int) -> int { return (+ x 1) }
shadow inc { assert (== (inc 1) 2) }
NANO

LEFT="$WORK/left.nano"
RIGHT="$WORK/right.nano"
RIGHT_RELOAD="$WORK/./right.nano"
cat > "$LEFT" <<'NANO'
pub fn shared(x: int) -> int { return (+ x 10) }
shadow shared { assert (== (shared 1) 11) }
NANO
cat > "$RIGHT" <<'NANO'
module right_owner
pub fn shared(x: int) -> int { return (+ x 20) }
shadow shared { assert (== (shared 1) 21) }
NANO

unchanged_report() {
    local actual
    actual=$(cat)
    [[ $(grep -cFx '; inc [unchanged]' <<< "$actual") == 1 ]] &&
        grep -qxF "; reload '$MOD3': 0 function(s) hot-patched, 1 new" <<< "$actual" &&
        grep -qxF "; reload '$MOD3': 0 function(s) hot-patched, 0 new" <<< "$actual" &&
        [[ $(grep -cFx '; shared [unchanged]' <<< "$actual") == 2 ]] &&
        grep -qxF "; reload '$RIGHT_RELOAD': 0 function(s) hot-patched, 0 new" <<< "$actual" &&
        grep -qxF "; reload '$LEFT': 0 function(s) hot-patched, 0 new" <<< "$actual" &&
        [[ $(grep '^=> ' <<< "$actual") == $'=> 11\n=> 21\n=> 11\n=> 21' ]]
}
check ":reload reports [unchanged] for repeated files and same-named exports" \
    "$(printf '%s\n' ":reload $MOD3" ":reload $MOD3" \
        "module \"$LEFT\" as left" "module \"$RIGHT\" as right" \
        ":reload $RIGHT_RELOAD" '(left.shared 1)' '(right.shared 1)' \
        ":reload $LEFT" '(left.shared 1)' '(right.shared 1)')" \
    unchanged_report

MOD4="$WORK/mod4.nano"
cat > "$MOD4" <<'NANO'
fn private_helper(x: int) -> int { return x }
shadow private_helper { assert (== (private_helper 1) 1) }
pub fn greet(x: int) -> int { return (private_helper x) }
shadow greet { assert (== (greet 4) 4) }
pub fn farewell(x: int) -> int { return x }
shadow farewell { assert (== (farewell 7) 7) }
NANO

module_exports() {
    [[ $(sed -n '/^Loaded modules:$/,$p' | grep '^  ') == $'  mod4\n    greet\n    farewell' ]]
}
check ":modules lists the module and all its public functions" \
    "$(printf 'from "%s" import greet\n:modules' "$MOD4")" \
    module_exports

check ":help mentions :reload" ":help" grep -q '^:reload <file.nano>'

MOD5="$WORK/mod5.nano"
cat > "$MOD5" <<'NANO'
pub fn square(x: int) -> int { return (* x x) }
shadow square { assert (== (square 7) 49) }
NANO
MOD1_RELOAD="$WORK/./mod1.nano"
added_functions() {
    local actual
    actual=$(cat)
    [[ $(grep -cFx "; reload '$MOD1_RELOAD': 0 function(s) hot-patched, 1 new" <<< "$actual") == 1 ]] &&
        grep -qxF '; triple [unchanged]' <<< "$actual" &&
        grep -qxF "; reload '$MOD1': 0 function(s) hot-patched, 0 new" <<< "$actual" &&
        [[ $(grep '^=> ' <<< "$actual") == $'=> 49\n=> 0\n=> 21\n=> 21' ]]
}
check ":reload adds callable functions and recognizes them on the next reload" \
    "$(printf '%s\n' ":reload $MOD5" '(square 7)' "module \"$MOD1\" as mod1" \
        "(file_append \"$MOD1\" \"fn triple(x: int) -> int { return (* x 3) }\nshadow triple { assert (== (triple 7) 21) }\n\")" \
        ":reload $MOD1_RELOAD" '(triple 7)' ":reload $MOD1" '(triple 7)')" \
    added_functions

printf '\nResults: %d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
