#!/bin/bash
set -euo pipefail
label=$1
result="/runs/evidence/$label"
base=a2cd35590bb7703a37d8d68c0ad29fdc87907bc2
terminal=9c8ce6c81cd867ba40c1dc982d182f5a4ba9dcd3
export NANO_SHADOW_TIMEOUT_SECONDS=30
cd "/runs/$label"

retain() {
    status=$?
    git rev-parse HEAD > "$result/terminal-revision.txt"
    cat /sys/fs/cgroup/cpu.stat > "$result/cpu-stat-after.txt"
    for work in obj/bootstrap-nanoisa/run-*; do
        [ -d "$work" ] || continue
        mkdir -p "$result/${work##*/}"
        find "$work" -maxdepth 1 -type f \( -name '*.log' -o -name '*.json' -o -name unexpected-native-compiler \) -exec cp {} "$result/${work##*/}/" \;
    done
    for file in bin/nanoc_seed.nvm bin/nanoc_stage1.nvm bin/nanoc_bootstrap.json; do
        if [ -f "$file" ]; then sha256sum "$file"; fi
    done > "$result/artifact-sha256.txt"
    printf '%s\n' "$status" > "$result/container-exit.txt"
}
trap retain EXIT
{
    date -u --iso-8601=seconds
    uname -a
    cat /etc/os-release
    clang --version
    as --version
    git rev-parse HEAD
    git diff --name-status "$base" "$terminal"
} > "$result/environment.txt"
cat /sys/fs/cgroup/cpu.max > "$result/cpu-max.txt"
cat /sys/fs/cgroup/cpu.stat > "$result/cpu-stat-before.txt"
grep -F 'clang version 18.1.3' "$result/environment.txt"
grep -E '^GNU assembler .* 2\.42$' "$result/environment.txt"
test "$(cat "$result/cpu-max.txt")" = '50000 100000'
test "$(git rev-parse HEAD)" = "$base"
if [ "$label" != historical ]; then
    git apply /driver/issue-1749-candidate.patch
fi
if [ "$label" = field-lookup ]; then
    git apply /driver/issue-1746-field-lookup.patch
fi
git diff --binary --full-index > "$result/overlay.patch"

command=(make -f Makefile.gnu -j4 CC=clang test-native-regex-host-abi test-native-regex-host-abi-pure)
diagnostic=("${command[@]}" 'BOOTSTRAP_NANOISA=python3 /driver/issue-1746-replay.py')
printf '%q ' "${diagnostic[@]}" > "$result/diagnostic-command.txt"
printf '\n' >> "$result/diagnostic-command.txt"
set +e
"${diagnostic[@]}" 2>&1 | tee "$result/diagnostic-make.log"
status=${PIPESTATUS[0]}
set -e
printf '%s\n' "$status" > "$result/diagnostic-make.status"
test "$(git rev-parse HEAD)" = "$terminal"
git diff --binary --full-index | cmp "$result/overlay.patch" -

if [ "$label" = field-lookup ]; then
    test -f bin/nanoc_stage1.nvm
    test -f .bootstrap1.built
    bin/nano_vm --verify-only bin/nanoc_stage1.nvm > "$result/verify-stage1.log" 2>&1
    cp bin/nanoc_stage1.nvm "$result/nanoc_stage1.nvm"
    printf '%q ' "${command[@]}" > "$result/exact-command.txt"
    printf '\n' >> "$result/exact-command.txt"
    "${command[@]}" 2>&1 | tee "$result/exact-make.log"
else
    test "$status" = 2
    test ! -e bin/nanoc_stage1.nvm
    test ! -e .bootstrap1.built
    grep -F 'timed out after 1800 seconds' "$result/diagnostic-make.log"
    grep -Fx 'I verified 1337 unchanged source, tool, host and seed entries.' "$result/diagnostic-make.log"
    grep -F 'Ran 10 tests' "$result/diagnostic-make.log"
    PYTHONPATH=. python3 /driver/check-baseline-seed.py 2>&1 | tee "$result/seed-pure-control.log"
fi
