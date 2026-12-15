#!/bin/bash

set -euo pipefail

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
require_line 'names=$(gh pr checks "$pr_url" --json name --jq '"'"'.[].name'"'"' 2>"$error_file" || true)'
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
require_line 'git tag -a "v$version" -m "Release v$version"'
require_line 'python3 scripts/generate_root_package_json.py "$version" --version-header src/version.h'
require_line 'git add CHANGELOG.md package.json src/version.h'
reject_line 'git push origin main'
# gh pr checks exits 8 while checks are pending, so its exit status cannot decide readiness (#1380).
reject_line 'if gh pr checks "$pr_url" >/dev/null 2>&1; then'

pr_line=$(grep -nF 'pr_url=$(gh pr create \' "$release_script" | cut -d: -f1)
merge_line=$(grep -nF 'gh pr merge "$pr_url"' "$release_script" | cut -d: -f1)
tag_line=$(grep -nF 'git tag -a "v$version"' "$release_script" | cut -d: -f1)

if (( pr_line >= merge_line || merge_line >= tag_line )); then
    printf 'release PR must be created and merged before the release tag\n' >&2
    exit 1
fi

# Behaviour: I source the script (main does not run) and drive its helpers
# through a fake gh on PATH.
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin"
cat > "$work/bin/gh" <<'FAKE'
#!/bin/bash
# FAKE_GH_SCRIPT lists one response per `gh pr checks` call: "none" (no checks
# yet) or a comma-separated list of registered check names. The last line
# repeats once the list is exhausted.
if [[ "$1 $2" == "pr checks" ]]; then
    count=$(cat "$FAKE_GH_STATE" 2>/dev/null || echo 0)
    echo $((count + 1)) > "$FAKE_GH_STATE"
    total=$(wc -l < "$FAKE_GH_SCRIPT")
    line=$(sed -n "$(( count < total ? count + 1 : total ))p" "$FAKE_GH_SCRIPT")
    if [[ "$line" == none ]]; then
        echo "no checks reported on the 'release/v9.9.9' branch" >&2
        exit 1
    fi
    tr ',' '\n' <<< "$line"
    exit 8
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
    printf '%s\n' "$1" | tr ' ' '\n' > "$work/script"
    rm -f "$work/state"
    PATH="$work/bin:$PATH" FAKE_GH_SCRIPT="$work/script" FAKE_GH_STATE="$work/state" \
        RELEASE_CHECKS_WAIT_SECONDS=${WAIT:-30} RELEASE_CHECKS_POLL_SECONDS=0 \
        bash -c 'source scripts/release.sh; wait_for_release_pr_checks https://example/pr/1 "$1"' _ "$2" \
        > "$work/out" 2>&1
}

fail() { printf 'release PR check wait: %s\n' "$1" >&2; cat "$work/out" >&2 2>/dev/null || true; exit 1; }

# Checks that register late (the PR #1377 failure) are waited for.
run_wait "none none none A" "" || fail "did not wait for late checks"
[[ $(cat "$work/state") == 4 ]] || fail "expected 4 polls, saw $(cat "$work/state")"

# An unrequired check registering first must not end the wait early.
run_wait "none A A,Req1 A,Req1,Req2" $'Req1\nReq2' || fail "did not wait for every required check"
[[ $(cat "$work/state") == 4 ]] || fail "returned before every required check registered"

# A required check that never registers times out and is named.
if WAIT=0 run_wait "A,Req1" $'Req1\nReq2'; then fail "accepted a missing required check"; fi
grep -q '^Req2$' "$work/out" || fail "did not name the missing required check"
# No checks at all time out with gh's own message.
if WAIT=0 run_wait "none" ""; then fail "accepted a PR with no checks"; fi
grep -q 'no checks reported' "$work/out" || fail "did not report gh's error"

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

# The release gate runs with CI's "Run test suite" deadlines unless the caller
# overrides them; a fake make records what it was given.
mkdir -p "$work/makebin"
cat > "$work/makebin/make" <<'FAKE'
#!/bin/bash
printf '%s %s %s %s %s %s\n' "$*" "$BOOTSTRAP_NANOISA_TIMEOUT" "$NANO_SHADOW_TIMEOUT_SECONDS" \
    "$NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS" "$TEST_TIMEOUT" "$CMD_TIMEOUT"
FAKE
chmod +x "$work/makebin/make"
gate=$(env -u BOOTSTRAP_NANOISA_TIMEOUT -u NANO_SHADOW_TIMEOUT_SECONDS -u NANO_VM_EXAMPLE_SHADOW_TIMEOUT_SECONDS \
    -u TEST_TIMEOUT -u CMD_TIMEOUT PATH="$work/makebin:$PATH" \
    bash -c 'source scripts/release.sh; run_release_tests test-quick')
[[ "$gate" == "test-quick 5400 120 60 3600 1800" ]] || fail "release gate does not use CI deadlines: $gate"
gate=$(BOOTSTRAP_NANOISA_TIMEOUT=9000 CMD_TIMEOUT=7 PATH="$work/makebin:$PATH" \
    bash -c 'source scripts/release.sh; run_release_tests test')
[[ "$gate" == test\ 9000\ *\ 7 ]] || fail "release gate ignores caller deadlines: $gate"
require_line 'if ! run_release_tests "$test_target" > "$test_output_file" 2>&1; then'

printf 'release workflow checks passed\n'

