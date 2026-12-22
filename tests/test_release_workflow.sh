#!/bin/bash

set -euo pipefail

if ! command -v jq >/dev/null; then
    echo 'I require jq to generate the release workflow fixture responses.' >&2
    exit 1
fi

release_script="scripts/release.sh"

require_line() {
    local pattern=$1
    if ! grep -Fq -- "$pattern" "$release_script"; then
        printf 'missing release workflow step: %s\n' "$pattern" >&2
        exit 1
    fi
}

reject_line() {
    local pattern=$1
    if grep -Fq -- "$pattern" "$release_script"; then
        printf 'obsolete release workflow step remains: %s\n' "$pattern" >&2
        exit 1
    fi
}

bash -n "$release_script"
require_line 'local release_branch="release/v$version"'
require_line 'git push --set-upstream origin "$release_branch"'
require_line 'pr_url=$(gh pr create \'
require_line 'required_contexts=$(release_required_contexts main)'
require_line 'wait_for_release_pr_checks "$pr_url" "$required_contexts"'
require_line 'names=$(gh pr view "$pr_url" --json statusCheckRollup'
require_line 'test_target=$(release_test_target)'
require_line 'gh pr checks "$pr_url" --required --watch --fail-fast'
require_line 'gh pr checks "$pr_url" --watch --fail-fast'
require_line 'gh pr merge "$pr_url" --squash --delete-branch'
require_line 'check_release_github_work "$NEXT_VERSION"'
require_line '^[0-9]+\.[0-9]+\.[0-9]+$'
require_line 'gh issue list --repo "$repo" --state open'
require_line 'gh pr list --repo "$repo" --state open'
require_line 'Release-scoped GitHub issues or pull requests remain open.'
require_line 'git reset --hard origin/main'
require_line 'git tag -a "v$version" "$candidate" -m "Release v$version"'
require_line 'qualify_release_examples "$version" "$candidate" || error'
require_line 'python3 scripts/generate_root_package_json.py "$version" --version-header src/version.h --litai-pin tools/litai/pin.json'
require_line 'python3 scripts/litai_sdlc.py refresh-authority'
require_line 'stage_release_metadata "$version"'
reject_line 'git push origin main'
# gh pr checks exits 8 while checks are pending, so its exit status cannot decide readiness (#1380).
reject_line 'if gh pr checks "$pr_url" >/dev/null 2>&1; then'

pr_line=$(grep -nF 'pr_url=$(gh pr create \' "$release_script" | cut -d: -f1)
merge_line=$(grep -nF 'gh pr merge "$pr_url"' "$release_script" | cut -d: -f1)
reset_line=$(grep -nF 'git reset --hard origin/main' "$release_script" | cut -d: -f1)
version_line=$(grep -nFx '    python3 scripts/litai_sdlc.py check-release-version "$version"' "$release_script" | cut -d: -f1)
tag_line=$(grep -nF 'git tag -a "v$version"' "$release_script" | cut -d: -f1)
examples_line=$(grep -nF 'qualify_release_examples "$version" "$candidate" || error' "$release_script" | cut -d: -f1)
verdict_line=$(grep -nF '    verify_required_sanitizer_verdict "$pr_url" "$required_contexts"' "$release_script" | cut -d: -f1)

if (( pr_line >= verdict_line || verdict_line >= merge_line || merge_line >= reset_line || reset_line >= version_line || version_line >= examples_line || examples_line >= tag_line )); then
    printf 'I require the release PR to merge, landed versions to agree and examples to qualify before tagging\n' >&2
    exit 1
fi

# Behaviour: I source the script (main does not run) and drive its helpers
# through a fake gh on PATH.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin"
cat > "$work/bin/gh" <<'FAKE'
#!/bin/bash
# FAKE_GH_SCRIPT lists one response per `gh pr view` call: "none" (no checks
# yet) or a comma-separated list of registered check names. The last line
# repeats once the list is exhausted.
if [[ "$1 $2" == "pr view" && "$4 $5 $6" == "--json statusCheckRollup --jq" ]]; then
    if [[ -n "${FAKE_GH_VERDICT+x}" ]]; then
        jq -n --argjson checks "$FAKE_GH_VERDICT" '{statusCheckRollup: $checks}' | jq -r "$7"
        exit
    fi
    count=$(cat "$FAKE_GH_STATE" 2>/dev/null || echo 0)
    echo $((count + 1)) > "$FAKE_GH_STATE"
    total=$(wc -l < "$FAKE_GH_SCRIPT")
    line=$(sed -n "$(( count < total ? count + 1 : total ))p" "$FAKE_GH_SCRIPT")
    if [[ "$line" == none ]]; then
        echo "no checks reported on the 'release/v9.9.9' branch" >&2
        exit 1
    fi
    jq -n --arg names "$line" '{statusCheckRollup: ($names | split(",") | map(
        if . == "legacy status" then {context: .} else {name: .} end))}' | jq -r "$7"
    exit
fi
if [[ "$1" == api ]]; then
    case "$2" in
        */rules/branches/*) printf '%s' "${FAKE_GH_RULES:-}" | tr ',' '\n'; exit 0 ;;
        *) echo '{"message":"Branch not protected","status":"404"}'; exit 1 ;;
    esac
fi
echo "unexpected gh call: $*" >&2
exit 2
FAKE
chmod +x "$work/bin/gh"

run_wait() {
    # run_wait <responses> <required contexts, newline separated>
    printf '%s\n' "$1" > "$work/script"
    rm -f "$work/state"
    PATH="$work/bin:$PATH" FAKE_GH_SCRIPT="$work/script" FAKE_GH_STATE="$work/state" \
        RELEASE_CHECKS_WAIT_SECONDS=${WAIT-} RELEASE_CHECKS_POLL_SECONDS=0 \
        SIMULATED_POLL_TIME=${SIMULATED_POLL_TIME-0} \
        bash -c '
            source scripts/release.sh
            sleep() { SECONDS=$((SECONDS + SIMULATED_POLL_TIME)); }
            wait_for_release_pr_checks https://example/pr/1 "$1"
        ' _ "$2" \
        > "$work/out" 2>&1
}

fail() { printf 'release PR check wait: %s\n' "$1" >&2; cat "$work/out" >&2 2>/dev/null || true; exit 1; }

# Checks that register late (the PR #1377 failure) are waited for.
run_wait $'none\nnone\nnone\nA' "" || fail "did not wait for late checks"
[[ $(cat "$work/state") == 4 ]] || fail "expected 4 polls, saw $(cat "$work/state")"

# An unrequired check registering first must not end the wait early.
run_wait $'none\nA\nA,Req1\nA,Req1,legacy status' $'Req1\nlegacy status' || fail "did not wait for every required check"
[[ $(cat "$work/state") == 4 ]] || fail "returned before every required check registered"

if SIMULATED_POLL_TIME=1800 run_wait $'A\nA\nA,Req1' 'Req1'; then
    fail "extended the registration deadline without a required sanitizer verdict"
fi

# The ordinary 30-minute deadline would expire before the verdict's
# third observation. Advance the clock without sleeping.
SIMULATED_POLL_TIME=21900 run_wait $'Build\nBuild\nBuild,Memory Sanitizers' $'Build\nMemory Sanitizers' \
    || fail "did not wait for the delayed sanitizer verdict"
if SIMULATED_POLL_TIME=5400 WAIT=1800 run_wait $'Build\nBuild\nBuild,Memory Sanitizers' 'Memory Sanitizers'; then
    fail "ignored the operator's registration deadline"
fi
if SIMULATED_POLL_TIME=50400 run_wait 'Build' 'Memory Sanitizers'; then
    fail "accepted a missing sanitizer verdict"
fi
grep -q '^Memory Sanitizers$' "$work/out" || fail "did not name the missing sanitizer verdict"

# A required check that never registers times out and is named.
if WAIT=0 run_wait "A,Req1" $'Req1\nReq2'; then fail "accepted a missing required check"; fi
grep -q '^Req2$' "$work/out" || fail "did not name the missing required check"
# No checks at all time out with gh's own message.
if WAIT=0 run_wait "none" ""; then fail "accepted a PR with no checks"; fi
grep -q 'no checks reported' "$work/out" || fail "did not report gh's error"

run_verdict() {
    PATH="$work/bin:$PATH" FAKE_GH_VERDICT="$1" \
        bash -c 'source scripts/release.sh; verify_required_sanitizer_verdict https://example/pr/1 "$1"' _ "$2"
}
run_verdict '[]' 'Build' || fail "required a sanitizer verdict outside the live policy"
for state in SUCCESS FAILURE CANCELLED SKIPPED NEUTRAL ""; do
    checks=$(jq -nc --arg state "$state" \
        '[{name: "Memory Sanitizers", workflowName: "CI", conclusion: $state}]')
    if run_verdict "$checks" 'Memory Sanitizers'; then
        [[ "$state" == SUCCESS ]] || fail "accepted a non-passing sanitizer verdict ($state)"
    else
        [[ "$state" != SUCCESS ]] || fail "refused the successful sanitizer verdict"
    fi
done
if run_verdict '[]' 'Memory Sanitizers'; then fail "accepted an absent sanitizer verdict"; fi
if run_verdict '[{"name":"Memory Sanitizers","workflowName":"Other","conclusion":"SUCCESS"}]' 'Memory Sanitizers'; then
    fail "accepted a sanitizer verdict from a different workflow"
fi

# Required contexts come only from successful API calls, never an error body.
contexts=$(PATH="$work/bin:$PATH" FAKE_GH_RULES='Build,Strict' \
    bash -c 'source scripts/release.sh; release_required_contexts main')
[[ "$contexts" == $'Build\nStrict' ]] || fail "unexpected required contexts: $contexts"
contexts=$(PATH="$work/bin:$PATH" bash -c 'source scripts/release.sh; release_required_contexts main')
[[ -z "$contexts" ]] || fail "treated an API error body as a context: $contexts"

# The release test gate defaults to the CI-qualified quick suite (#1380).
[[ $(env -u RELEASE_TEST_TARGET bash -c 'source scripts/release.sh; release_test_target') == test-quick ]] \
    || fail "default release test target is not test-quick"
[[ $(RELEASE_TEST_TARGET='test' bash -c 'source scripts/release.sh; release_test_target') == test ]] \
    || fail "RELEASE_TEST_TARGET is not honoured"

printf 'release workflow checks passed\n'
