#!/usr/bin/env bash
# I compare all versioned ML names and bytes with a fresh extraction.
# Interfaces are freshly generated and compiled; I do not version them.
set -euo pipefail
fresh=$1
versioned=$2
fresh_files=("$fresh"/*.ml)
versioned_files=("$versioned"/*.ml)
test -f "${fresh_files[0]}"
test -f "${versioned_files[0]}"
# I have no versioned interfaces: a stray one can alter a native CLI build.
for interface in "$versioned"/*.mli; do test ! -e "$interface"; done
names() {
    for source in "$@"; do printf '%s\n' "${source##*/}"; done | LC_ALL=C sort
}
cmp <(names "${fresh_files[@]}") <(names "${versioned_files[@]}")
for source in "${fresh_files[@]}"; do
    cmp "$source" "$versioned/${source##*/}"
done
