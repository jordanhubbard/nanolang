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
require_line '|| error "I could not read the required checks for main."'
require_line 'wait_for_release_pr_checks "$pr_url" "$required_contexts"'
require_line 'names=$(gh pr view "$pr_url" --json statusCheckRollup'
require_line 'test_target=$(release_test_target)'
require_line 'gh pr checks "$pr_url" --required --watch --fail-fast'
require_line 'gh pr checks "$pr_url" --watch --fail-fast'
require_line 'release_head=$(git rev-parse HEAD)'
require_line 'gh pr merge "$pr_url" --squash --delete-branch --match-head-commit "$release_head"'
require_line 'check_release_github_work "$NEXT_VERSION"'
require_line '^[0-9]+\.[0-9]+\.[0-9]+$'
require_line 'gh issue list --repo "$repo" --state open'
require_line 'gh pr list --repo "$repo" --state open'
require_line 'Release-scoped GitHub issues or pull requests remain open.'
require_line 'git reset --hard origin/main'
require_line 'git tag -a "v$version" "$candidate" -m "Release v$version"'
require_line 'qualify_release_examples "$version" "$candidate" || error'
require_line 'qualify_release_platforms "$version" "$candidate" || error'
require_line 'python3 scripts/generate_root_package_json.py "$version" --version-header src/version.h --litai-pin tools/litai/pin.json'
require_line 'python3 scripts/litai_sdlc.py refresh-authority'
require_line 'stage_release_metadata "$version"'
reject_line 'git push origin main'
# gh pr checks exits 8 while checks are pending, so its exit status cannot decide readiness (#1380).
reject_line 'if gh pr checks "$pr_url" >/dev/null 2>&1; then'

pr_line=$(grep -nF 'pr_url=$(gh pr create \' "$release_script" | cut -d: -f1)
watch_line=$(grep -nF 'gh pr checks "$pr_url" --required --watch --fail-fast' "$release_script" | cut -d: -f1)
merge_line=$(grep -nF '    merge_checked_release_pr "$pr_url"' "$release_script" | cut -d: -f1)
reset_line=$(grep -nF 'git reset --hard origin/main' "$release_script" | cut -d: -f1)
version_line=$(grep -nFx '    python3 scripts/litai_sdlc.py check-release-version "$version"' "$release_script" | cut -d: -f1)
tag_line=$(grep -nF 'git tag -a "v$version"' "$release_script" | cut -d: -f1)
examples_line=$(grep -nF 'qualify_release_examples "$version" "$candidate" || error' "$release_script" | cut -d: -f1)
platforms_line=$(grep -nF 'qualify_release_platforms "$version" "$candidate" || error' "$release_script" | cut -d: -f1)
if (( pr_line >= watch_line || watch_line >= merge_line || merge_line >= reset_line || reset_line >= version_line || version_line >= examples_line || examples_line >= platforms_line || platforms_line >= tag_line )); then
    printf 'I require the landed versions, examples and platform matrix to qualify before tagging\n' >&2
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
if [[ "$1 $2" == "pr view" && "$4 $5 $6" == "--json headRefOid,statusCheckRollup --jq" ]]; then
    jq -n --arg head "$FAKE_PR_HEAD" --argjson checks "$FAKE_GH_VERDICT" \
        '{headRefOid: $head, statusCheckRollup: $checks}' | jq -r "$7"
    exit
fi
if [[ "$1 $2" == "pr merge" ]]; then
    printf '%s\n' "$*" > "$FAKE_MERGE_CALL"
    [[ "$4 $5 $6" == '--squash --delete-branch --match-head-commit' && "$7" == "$FAKE_MERGE_HEAD" ]]
    exit
fi
if [[ "$1 $2" == "pr view" && "$4 $5 $6" == "--json statusCheckRollup --jq" ]]; then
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
        --method)
            [[ "$3" == POST && "$6" == "repos/example/nanolang/actions/workflows/$FAKE_WORKFLOW/dispatches" &&
               "$8" == ref=main && "${10}" == 'inputs[release]=v5.2.0' ]] || exit 2
            printf '%s\n' '42'; exit 0 ;;
        --paginate)
            [[ "$3" == 'repos/{owner}/{repo}/rules/branches/main' ]] || exit 2
            if [[ "${FAKE_GH_RULES_FAILURE:-}" == rules ]]; then
                echo '{"message":"API unavailable"}'
                exit 1
            fi
            printf '%s' "${FAKE_GH_RULES:-}" | tr ',' '\n'
            exit 0 ;;
        'repos/{owner}/{repo}/branches/main')
            [[ "${FAKE_GH_RULES_FAILURE:-}" != branch ]] || exit 1
            printf '%s\n' "${FAKE_GH_CLASSIC_ENABLED-false}"
            exit 0 ;;
        'repos/{owner}/{repo}/branches/main/protection')
            [[ "${FAKE_GH_RULES_FAILURE:-}" != classic ]] || exit 1
            classic=${FAKE_GH_CLASSIC:-'{}'}
            printf '%s\n' "$classic" | jq -r "$4"
            exit $? ;;
        repos/example/nanolang/actions/runs/42)
            printf '%s\n' "$FAKE_QUALIFICATION_RUN" | jq -r "$4"; exit ;;
        *) echo '{"message":"Branch not protected","status":"404"}'; exit 1 ;;
    esac
fi
if [[ "$1 $2" == "repo view" ]]; then
    printf '%s\n' 'example/nanolang'
    exit 0
fi
if [[ "$1 $2" == "run watch" ]]; then
    [[ "${FAKE_QUALIFICATION_MODE:-}" != failed-run ]]
    exit
fi
if [[ "$1 $2" == "run download" && "$3" == 42 && "$7" == "$FAKE_ARTIFACT" ]]; then
    if [[ "${FAKE_QUALIFICATION_MODE:-}" != missing-receipt ]]; then
        cp "$FAKE_RECEIPT_SOURCE" "$9/$FAKE_RECEIPT_NAME"
    fi
    exit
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

# Verify the outer deadline through the Make targets without starting a release.
for bump in patch minor major; do
    target=release
    if [[ "$bump" != patch ]]; then
        target="release-$bump"
    fi
    env -u RELEASE_TIMEOUT -u RELEASE_TIMEOUT_CMD make -n -f Makefile.gnu "$target" > "$work/out" 2>&1
    grep -F 'alarm 86400;' "$work/out" | grep -Fq "./scripts/release.sh $bump" \
        || fail "I require the 24-hour deadline on $target"
    env -u RELEASE_TIMEOUT_CMD make -n -f Makefile.gnu "$target" RELEASE_TIMEOUT=7200 > "$work/out" 2>&1
    grep -F 'alarm 7200;' "$work/out" | grep -Fq "./scripts/release.sh $bump" \
        || fail "I require $target to honor RELEASE_TIMEOUT"
done
env -u RELEASE_TIMEOUT -u RELEASE_TIMEOUT_CMD make -n -f Makefile.gnu test-release-publication > "$work/out" 2>&1
grep -F 'alarm 2400;' "$work/out" | grep -Fq 'python3 -m unittest tests.test_release_publication' \
    || fail "I require the publication controls to retain their 40-minute deadline"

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

release_head=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
changed_head=bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb

run_checked_merge() {
    rm -f "$work/merge"
    PATH="$work/bin:$PATH" FAKE_GH_VERDICT="$1" \
        FAKE_PR_HEAD="${3-$release_head}" FAKE_MERGE_HEAD="${4-$release_head}" FAKE_MERGE_CALL="$work/merge" \
        bash -c 'source scripts/release.sh; merge_checked_release_pr https://example/pr/1 "$1" "$2"' \
        _ "$2" "$release_head" > "$work/out" 2>&1
}
refuse_verdict() {
    if run_checked_merge "$1" 'Memory Sanitizers' "${2-$release_head}"; then
        fail "accepted an unqualified sanitizer verdict: $1"
    fi
    [[ ! -e "$work/merge" ]] || fail "attempted to merge after refusing the verdict"
}

run_checked_merge '[]' 'Build' || fail "required a sanitizer verdict outside the live policy"
for state in SUCCESS FAILURE CANCELLED SKIPPED NEUTRAL ""; do
    checks=$(jq -nc --arg state "$state" \
        '[{name: "Memory Sanitizers", workflowName: "CI",
           status: (if $state == "" then "IN_PROGRESS" else "COMPLETED" end), conclusion: $state}]')
    if [[ "$state" == SUCCESS ]]; then
        run_checked_merge "$checks" 'Memory Sanitizers' || fail "refused the successful sanitizer verdict"
        passing_checks=$checks
    else
        refuse_verdict "$checks"
    fi
done
refuse_verdict '[]'
refuse_verdict "$(jq '.[0].workflowName = "Other"' <<< "$passing_checks")"
refuse_verdict "$passing_checks" "$changed_head"
if run_checked_merge "$passing_checks" 'Memory Sanitizers' "$release_head" "$changed_head"; then
    fail "merged a PR whose head moved after the verdict read"
fi
grep -Fq -- "--match-head-commit $release_head" "$work/merge" || fail "did not pin the merge to the checked commit"

run_policy_read() {
    PATH="$work/bin:$PATH" bash -c 'source scripts/release.sh; release_required_contexts main'
}
contexts=$(FAKE_GH_RULES='Build,Memory Sanitizers' FAKE_GH_CLASSIC_ENABLED=true \
    FAKE_GH_CLASSIC='{"required_status_checks":{"contexts":["Build","Strict"],"checks":[{"context":"App check","app_id":15368}]}}' \
    run_policy_read)
[[ "$contexts" == $'App check\nBuild\nMemory Sanitizers\nStrict' ]] || fail "unexpected required contexts: $contexts"
contexts=$(run_policy_read)
[[ -z "$contexts" ]] || fail "expected a confirmed empty policy: $contexts"
contexts=$(FAKE_GH_CLASSIC_ENABLED=true run_policy_read)
[[ -z "$contexts" ]] || fail "expected no contexts from classic protection without required checks"
for failed_endpoint in rules branch classic; do
    if contexts=$(FAKE_GH_RULES_FAILURE="$failed_endpoint" FAKE_GH_CLASSIC_ENABLED=true run_policy_read); then
        fail "accepted a failed $failed_endpoint policy read"
    fi
    [[ -z "$contexts" ]] || fail "emitted contexts from an incomplete policy: $contexts"
done
if FAKE_GH_CLASSIC_ENABLED='' run_policy_read; then
    fail "accepted a missing classic protection flag"
fi

# The release test gate defaults to the CI-qualified quick suite (#1380).
[[ $(env -u RELEASE_TEST_TARGET bash -c 'source scripts/release.sh; release_test_target') == test-quick ]] \
    || fail "default release test target is not test-quick"
[[ $(RELEASE_TEST_TARGET='test' bash -c 'source scripts/release.sh; release_test_target') == test ]] \
    || fail "RELEASE_TEST_TARGET is not honoured"

candidate=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
run_url=https://github.com/example/nanolang/actions/runs/42
run=$(jq -nc --arg sha "$candidate" --arg url "$run_url" '{
    head_sha: $sha, html_url: $url, head_branch: "main", event: "workflow_dispatch",
    path: ".github/workflows/pre-release-examples.yml"
}')
jq -n --arg sha "$candidate" --arg url "$run_url" '{
    schema: "nanolang/examples-qualification-receipt@1", release: "v5.2.0", commit: $sha,
    run_url: $url, verdict: "pass", unexpected_platforms: [],
    failures_by_class: {build: [], test: [], infra: []},
    expected_platforms: ["linux-x64", "linux-arm64", "macos-arm64", "windows-arm64"]
} | .legs = [.expected_platforms[] | {platform: ., commit: $sha, run_url: $url,
    verdict: "pass", exit_code: 0, class: null, failed_targets: [], examples_built: 194,
    log_sha256: ("a" * 64)}]' > "$work/examples.json"

run_examples() {
    PATH="$work/bin:$PATH" FAKE_QUALIFICATION_RUN="$1" FAKE_QUALIFICATION_MODE="${2:-}" \
        GITHUB_STEP_SUMMARY="$work/examples-summary.md" \
        FAKE_WORKFLOW=pre-release-examples.yml FAKE_ARTIFACT=examples-qualification-receipt \
        FAKE_RECEIPT_NAME=examples-qualification-v5.2.0.json FAKE_RECEIPT_SOURCE="$work/examples.json" \
        bash -c 'source scripts/release.sh; qualify_release_examples 5.2.0 "$1"' _ "$candidate" \
        > "$work/out" 2>&1
}
run_examples "$run" || fail "refused the matching successful examples receipt"
for mode in failed-run missing-receipt; do
    if run_examples "$run" "$mode"; then fail "accepted examples in mode $mode"; fi
done
for selector in '.path = "other.yml"' '.head_branch = "qualify/other"' '.event = "push"' '.head_sha = "other"'; do
    if run_examples "$(jq "$selector" <<< "$run")"; then fail "accepted different run metadata ($selector)"; fi
done
jq '(.legs[] | select(.platform == "windows-arm64") | .exit_code) = 2' \
    "$work/examples.json" > "$work/failing-examples.json"
mv "$work/failing-examples.json" "$work/examples.json"
if run_examples "$run"; then fail "accepted a failed Windows leg"; fi

platform_run=$(jq '.path = ".github/workflows/release-platform-matrix.yml"' <<< "$run")
jq -n --arg sha "$candidate" --arg url "$run_url" '{
    schema: "nanolang/release-platform-receipt@1", release: "v5.2.0", commit: $sha,
    run_url: $url, promotion: "allowed", partial_platform_promotion: false, blocked_platforms: [],
    platforms: {"linux-amd64": "pass", "macos-arm64": "pass", "windows-arm64": "pass"}
}' > "$work/platforms-valid.json"
cp "$work/platforms-valid.json" "$work/platforms.json"

run_platforms() {
    PATH="$work/bin:$PATH" FAKE_QUALIFICATION_RUN="$1" FAKE_QUALIFICATION_MODE="${2:-}" \
        FAKE_WORKFLOW=release-platform-matrix.yml FAKE_ARTIFACT=release-platform-receipt \
        FAKE_RECEIPT_NAME=release-platform-v5.2.0.json FAKE_RECEIPT_SOURCE="$work/platforms.json" \
        bash -c 'source scripts/release.sh; qualify_release_platforms 5.2.0 "$1"' _ "$candidate" \
        > "$work/out" 2>&1
}
run_platforms "$platform_run" || fail "refused the matching successful matrix receipt"
for mode in failed-run missing-receipt; do
    if run_platforms "$platform_run" "$mode"; then fail "accepted matrix in mode $mode"; fi
done
for selector in '.path = "other.yml"' '.head_branch = "qualify/other"' '.event = "push"' '.head_sha = "other"'; do
    if run_platforms "$(jq "$selector" <<< "$platform_run")"; then fail "accepted different matrix run metadata ($selector)"; fi
done
for selector in 'del(.platforms["windows-arm64"])' '.platforms["windows-arm64"] = "failure"' \
    '.promotion = "rejected"' '.partial_platform_promotion = true' '.blocked_platforms = ["windows-arm64"]' \
    '.schema = "other"' '.release = "v5.1.0"' '.commit = "other"' '.run_url += "0"'; do
    jq "$selector" "$work/platforms-valid.json" > "$work/platforms.json"
    if run_platforms "$platform_run"; then fail "accepted different matrix receipt ($selector)"; fi
done

printf 'release workflow checks passed\n'
