#!/usr/bin/env bash
# I compare exact bytes and designated exit statuses, never errors-as-values.
set -euo pipefail
reference=$1
cases=$2
evidence=$3
mkdir -p "$evidence"
count=0
while IFS=$'\t' read -r name expected fuel mode; do
    [[ "$name" =~ ^[a-z0-9_-]+$ && "$expected" =~ ^[012]$ && "$fuel" =~ ^[0-9]+$ ]]
    args=()
    if [[ "$mode" == pair ]]; then args=(--validate-pair --fuel "$fuel")
    else [[ "$mode" == reference ]]; fi
    status=0
    timeout 10s "$reference" "${args[@]}" < "$cases/$name.input" \
        > "$evidence/$name.stdout" 2> "$evidence/$name.stderr" || status=$?
    printf '%s\t%s\n' "$name" "$status" >> "$evidence/status.tsv"
    if [[ "$status" != "$expected" ]]; then
        cat "$evidence/$name.stderr" >&2
        echo "I reject $name: expected exit $expected, observed $status." >&2
        exit 1
    fi
    cmp "$cases/$name.expected" "$evidence/$name.stdout"
    if [[ "$expected" == 2 ]]; then test -s "$evidence/$name.stderr"
    else test ! -s "$evidence/$name.stderr"; fi
    count=$((count + 1))
done < "$cases/cases.tsv"
test "$count" -eq 83
printf 'I check all %s translation-validation cases with exact output and exit status.\n' "$count"
