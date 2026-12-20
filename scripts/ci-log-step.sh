#!/usr/bin/env bash
# I keep command output and preserve the original shell's exit status.
set -euo pipefail

step=$1
shift
logs="${RUNNER_TEMP:?}/nanolang-ci-logs"
mkdir -p "$logs"
name="${GITHUB_ACTION:-$(basename "$step" .sh)}"
printf 'I retain command output in %s.log\n' "$name"

sampler=
if [[ ${NANO_CI_MEASURE_RESOURCES:-} == true && $(uname -s) == Linux ]]; then
  python3 scripts/ci_runner_resources.py "$$" "$logs/$name.resources.jsonl" &
  sampler=$!
fi
stop_sampler() {
  if [[ -n $sampler ]]; then
    kill -TERM "$sampler" 2>/dev/null || true
    wait "$sampler" || true
  fi
}
trap stop_sampler EXIT

"$@" "$step" 2>&1 | tee "$logs/$name.log"
