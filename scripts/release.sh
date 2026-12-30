#!/bin/bash
# Automated release script for NanoLang
# Usage: ./scripts/release.sh [major|minor|patch|X.Y.Z]

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Functions
info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

success() {
    echo -e "${GREEN}✅ $1${NC}"
}

warn() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

error() {
    echo -e "${RED}❌ $1${NC}"
    exit 1
}

# Check prerequisites
check_prerequisites() {
    info "Checking prerequisites..."
    
    # Check if gh CLI is installed
    if ! command -v gh &> /dev/null; then
        error "GitHub CLI (gh) is not installed. Install with: brew install gh"
    fi
    
    # Check if gh is authenticated
    if ! gh auth status &> /dev/null; then
        error "GitHub CLI is not authenticated. Run: gh auth login"
    fi
    
    # Check if git repo is clean
    if [[ -n $(git status --porcelain) ]]; then
        error "Git working directory is not clean. Commit or stash changes first."
    fi
    
    # Check we're on main branch
    CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
    if [[ "$CURRENT_BRANCH" != "main" ]]; then
        error "Not on main branch (currently on: $CURRENT_BRANCH). Switch to main first."
    fi
    
    success "Prerequisites check passed"
}

# Check release-scoped GitHub work before changing release metadata. The full
# triage procedure lives in skills/release-readiness/SKILL.md.
check_release_github_work() {
    local version=$1
    local repo
    repo=$(gh repo view --json nameWithOwner -q .nameWithOwner)
    local scope="release/v$version"
    local milestone="v$version"

    info "Checking open GitHub work scoped to v$version..."
    local open_items=""
    while IFS= read -r item; do
        open_items+="$item\n"
    done < <(gh issue list --repo "$repo" --state open --limit 1000 \
        --json number,title,body,url,labels,milestone \
        | jq -r --arg scope "$scope" --arg milestone "$milestone" \
        '.[] | select((([.labels[].name] | index($scope)) or (.milestone.title == $milestone) or ((.title + " " + (.body // "")) | test($milestone)))) | "issue #\(.number): \(.title)\n\(.url)"')
    while IFS= read -r item; do
        open_items+="$item\n"
    done < <(gh pr list --repo "$repo" --state open --limit 1000 \
        --json number,title,body,url,labels,milestone \
        | jq -r --arg scope "$scope" --arg milestone "$milestone" \
        '.[] | select((([.labels[].name] | index($scope)) or (.milestone.title == $milestone) or ((.title + " " + (.body // "")) | test($milestone)))) | "PR #\(.number): \(.title)\n\(.url)"')

    if [[ -n "$open_items" ]]; then
        printf '%b' "$open_items" >&2
        error "Release-scoped GitHub issues or pull requests remain open. Triage them with skills/release-readiness/SKILL.md."
    fi
    success "No release-scoped GitHub work remains open"
}

# Get current version from git tags
get_current_version() {
    git tag -l 'v*' | sort -V | tail -1 | sed 's/^v//'
}

# Calculate next version
calculate_next_version() {
    local current=$1
    local bump_type=$2
    
    # Parse current version
    IFS='.' read -r major minor patch <<< "$current"
    
    case $bump_type in
        major)
            major=$((major + 1))
            minor=0
            patch=0
            ;;
        minor)
            minor=$((minor + 1))
            patch=0
            ;;
        patch)
            patch=$((patch + 1))
            ;;
        *)
            error "Invalid bump type: $bump_type (use major, minor, or patch)"
            ;;
    esac
    
    echo "$major.$minor.$patch"
}

# Generate changelog entry from git log
generate_changelog_entry() {
    local prev_version=$1
    local new_version=$2
    local date=$(date +%Y-%m-%d)
    
    info "Generating changelog from v$prev_version to HEAD..." >&2

    # Get commits since last version (handle first-release case)
    local commits
    if git rev-parse "v$prev_version" &>/dev/null; then
        commits=$(git log "v$prev_version"..HEAD --pretty=format:"%h %s" --no-merges)
    else
        commits=$(git log --pretty=format:"%h %s" --no-merges)
    fi
    
    # Categorize commits. Every commit reaches a section: a changelog that
    # silently drops one is worse than a vague entry, because the omission is
    # invisible in the released artifact.
    local added=""
    local changed=""
    local fixed=""

    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        if [[ $line =~ ^[a-f0-9]+\ feat(\(.*\))?:\ (.*) ]]; then
            added+="- ${BASH_REMATCH[2]}\n"
        elif [[ $line =~ ^[a-f0-9]+\ fix(\(.*\))?:\ (.*) ]]; then
            fixed+="- ${BASH_REMATCH[2]}\n"
        elif [[ $line =~ ^[a-f0-9]+\ (refactor|perf|test|chore|docs|build|ci|style)(\(.*\))?:\ (.*) ]]; then
            changed+="- ${BASH_REMATCH[3]}\n"
        else
            changed+="- $(echo "$line" | cut -d' ' -f2-)\n"
        fi
    done <<< "$commits"

    # Build changelog entry
    local entry="## [$new_version] - $date\n\n"

    if [[ -n "$added" ]]; then
        entry+="### Added\n$added\n"
    fi

    if [[ -n "$changed" ]]; then
        entry+="### Changed\n$changed\n"
    fi

    if [[ -n "$fixed" ]]; then
        entry+="### Fixed\n$fixed\n"
    fi

    echo -e "$entry"
}

# Update CHANGELOG.md
update_changelog() {
    local changelog_entry=$1
    local changelog_file="CHANGELOG.md"

    info "Updating $changelog_file..."

    if [[ ! -f "$changelog_file" ]]; then
        error "CHANGELOG.md not found at $changelog_file"
    fi
    
    # Create temp files
    local temp_file=$(mktemp)
    local entry_file=$(mktemp)
    
    # Write the entry to a file (handles multi-line strings with emoji)
    echo -e "$changelog_entry" > "$entry_file"
    
    # Read changelog and insert new entry after ## [Unreleased]
    awk '
        /^## \[Unreleased\]/ {
            print $0
            print ""
            # Read and insert the new entry from file
            while ((getline line < "'"$entry_file"'") > 0) {
                print line
            }
            close("'"$entry_file"'")
            next
        }
        { print }
    ' "$changelog_file" > "$temp_file"
    
    mv "$temp_file" "$changelog_file"
    rm "$entry_file"
    
    success "CHANGELOG.md updated"
}

# Refresh root npm metadata for GitHub's dependency graph, the C version
# header, and every literate-ai version mirror declared in tools/litai/pin.json.
# The VS Code extension owns the JavaScript dependencies; the release owns the version.
update_package_json() {
    local version=$1
    info "Updating package.json, src/version.h, and literate-ai version mirrors..."
    python3 scripts/generate_root_package_json.py "$version" --version-header src/version.h --litai-pin tools/litai/pin.json
    python3 scripts/litai_sdlc.py refresh-authority
    success "package.json, src/version.h, and literate-ai authority updated"
}

# Print the status-check contexts that protect a base branch, one per line,
# from its rulesets and from classic branch protection. Empty output means
# the API reads succeeded and the branch requires none.
release_required_contexts() {
    local base=$1
    local rules classic_enabled classic=""
    rules=$(gh api --paginate "repos/{owner}/{repo}/rules/branches/$base" \
        --jq '.[] | select(.type == "required_status_checks") | .parameters.required_status_checks[].context') || return 1
    classic_enabled=$(gh api "repos/{owner}/{repo}/branches/$base" \
        --jq '.protection.enabled') || return 1
    case "$classic_enabled" in
        true)
            classic=$(gh api "repos/{owner}/{repo}/branches/$base/protection" \
                --jq '.required_status_checks | (.contexts[]?, .checks[]?.context)') || return 1
            ;;
        false) ;;
        *) return 1 ;;
    esac
    printf '%s\n%s\n' "$rules" "$classic" | sed '/^$/d' | sort -u
}

# Wait until GitHub has registered the checks a new release PR needs (#1380).
# A fresh branch reports "no checks" for a while, and some checks register
# before the required ones; `gh pr checks --watch` returns as soon as every
# check it can see has finished, so watching too early lets the merge race the
# required checks. I read the PR's check rollup until every required context
# (or, with none required, at least one check) is present.
# RELEASE_CHECKS_WAIT_SECONDS and RELEASE_CHECKS_POLL_SECONDS bound the wait.
wait_for_release_pr_checks() {
    local pr_url=$1
    local required_contexts=${2:-}
    local default_wait=1800
    # The #1053 producer can take 745 minutes before the verdict is
    # created: classifier (20), image (35), two bootstrap stages (270
    # each), and parallel unit shards (150). Allow queue time as well.
    if grep -Fxq 'Memory Sanitizers' <<< "$required_contexts"; then
        default_wait=50400
    fi
    local wait_seconds=${RELEASE_CHECKS_WAIT_SECONDS:-$default_wait}
    local poll_seconds=${RELEASE_CHECKS_POLL_SECONDS:-15}
    local deadline=$(( SECONDS + wait_seconds ))
    local names missing="" last_error="" error_file
    error_file=$(mktemp)
    while :; do
        names=$(gh pr view "$pr_url" --json statusCheckRollup \
            --jq '.statusCheckRollup[] | .name // .context' 2>"$error_file") || names=""
        last_error=$(cat "$error_file")
        if [[ -n "$names" ]]; then
            if [[ -z "$required_contexts" ]]; then
                rm -f "$error_file"
                return 0
            fi
            missing=$(comm -23 <(printf '%s\n' "$required_contexts" | sort -u) \
                <(printf '%s\n' "$names" | sort -u))
            if [[ -z "$missing" ]]; then
                rm -f "$error_file"
                return 0
            fi
        fi
        if (( SECONDS >= deadline )); then
            break
        fi
        sleep "$poll_seconds"
    done
    rm -f "$error_file"
    warn "Release PR checks were not ready after ${wait_seconds}s."
    if [[ -n "$missing" ]]; then
        printf 'Required checks not yet registered:\n%s\n' "$missing" >&2
    elif [[ -n "$last_error" ]]; then
        printf 'Last gh pr checks error: %s\n' "$last_error" >&2
    fi
    return 1
}

# GitHub accepts a skipped required check for merge. I require the CI
# sanitizer verdict to finish successfully when it is a live requirement.
verify_required_sanitizer_verdict() {
    local pr_url=$1 required_contexts=$2 release_head=$3 verdict
    if ! grep -Fxq 'Memory Sanitizers' <<< "$required_contexts"; then
        return 0
    fi
    verdict=$(gh pr view "$pr_url" --json headRefOid,statusCheckRollup --jq '
        .headRefOid,
        (.statusCheckRollup[]
         | select(.name == "Memory Sanitizers" and .workflowName == "CI")
         | [.status, .conclusion] | join(" "))') || return 1
    [[ "$verdict" == "$release_head"$'\nCOMPLETED SUCCESS' ]]
}

merge_checked_release_pr() {
    local pr_url=$1 required_contexts=$2 release_head=$3
    verify_required_sanitizer_verdict "$pr_url" "$required_contexts" "$release_head" \
        || error "I require a successful Memory Sanitizers verdict from CI for $release_head on $pr_url."

    info "Merging release PR..."
    gh pr merge "$pr_url" --squash --delete-branch --match-head-commit "$release_head"
}

# The local release test gate. I default to `test-quick`: the same suite CI
# runs on every PR. The full `make test` exceeds four hours and is not
# CI-qualified (#1378); RELEASE_TEST_TARGET=test opts back into it (#1380).
release_test_target() {
    printf '%s\n' "${RELEASE_TEST_TARGET:-test-quick}"
}

stage_release_metadata() {
    {
        python3 scripts/litai_sdlc.py check-release-version "$1" --print-mirror-paths &&
            printf '%s\0' CHANGELOG.md package.json src/version.h litai/docs/authority.md
    } | git --literal-pathspecs add --pathspec-from-file=- --pathspec-file-nul
}

qualify_release_workflow() (
    local version=$1 candidate=$2 workflow=$3 artifact=$4 verifier=$5 receipt=$6
    local repo run_id run_url receipt_dir
    repo=$(gh repo view --json nameWithOwner -q .nameWithOwner) || return 1
    run_id=$(gh api --method POST \
        -H 'X-GitHub-Api-Version: 2026-03-10' \
        "repos/$repo/actions/workflows/$workflow/dispatches" \
        -f ref=main -f "inputs[release]=v$version" --jq .workflow_run_id) || return 1
    [[ "$run_id" =~ ^[0-9]+$ ]] || error "I require the hosted run ID for $workflow."
    run_url=$(gh api "repos/$repo/actions/runs/$run_id" --jq "
        select(.path == \".github/workflows/$workflow\"
            and .event == \"workflow_dispatch\" and .head_branch == \"main\"
            and .head_sha == \"$candidate\") | .html_url") || return 1
    [[ -n "$run_url" ]] || error "I require a main dispatch of $workflow for $candidate (run $run_id)."
    info "I am running $workflow at $candidate. See $run_url."
    gh run watch "$run_id" --repo "$repo" --exit-status || error "My $workflow run failed. See $run_url."
    receipt_dir=$(mktemp -d) || return 1
    trap 'rm -rf -- "$receipt_dir"' EXIT
    gh run download "$run_id" --repo "$repo" --name "$artifact" \
        --dir "$receipt_dir" || return 1
    python3 "$verifier" verify --receipt "$receipt_dir/$receipt" \
        --release "v$version" --commit "$candidate" --run-url "$run_url"
)

qualify_release_examples() {
    qualify_release_workflow "$1" "$2" pre-release-examples.yml examples-qualification-receipt \
        scripts/examples_qualification.py "examples-qualification-v$1.json"
}

qualify_release_platforms() {
    qualify_release_workflow "$1" "$2" release-platform-matrix.yml release-platform-receipt \
        scripts/release_platform_gate.py "release-platform-v$1.json"
}

# Create git tag and release notes
create_release() {
    local version=$1
    local prev_version=$2
    local test_status=$3  # Passed from caller to avoid running tests twice
    local release_branch="release/v$version"
    
    info "Creating release v$version..."
    
    # Get changelog entry for release notes (handle first-release case)
    local release_notes commit_count
    if git rev-parse "v$prev_version" &>/dev/null; then
        release_notes=$(git log "v$prev_version"..HEAD --pretty=format:"- %s" --no-merges)
        commit_count=$(git rev-list --count "v$prev_version"..HEAD)
    else
        release_notes=$(git log --pretty=format:"- %s" --no-merges)
        commit_count=$(git rev-list --count HEAD)
    fi
    # test_status is now passed as argument (no longer runs make test again)
    
    # Build release notes
    local compare_url=""
    if [[ -n "${REPO_URL:-}" ]]; then
        compare_url="${REPO_URL}/compare/v${prev_version}...v${version}"
    fi

    cat > /tmp/release_notes.md << EOF
## NanoLang v$version

### Statistics
- **Commits since v$prev_version**: $commit_count
- **Test Status**: $test_status

### Changes

$release_notes
EOF
    if [[ -n "$compare_url" ]]; then
        printf '\n### Links\n- [Full Changelog](%s)\n- [Documentation](%s/tree/main/docs)\n\n---\n\n**Full Changelog**: %s\n' \
            "$compare_url" "${REPO_URL}" "$compare_url" >> /tmp/release_notes.md
    fi
    
    # Commit release metadata (if there are changes to commit)
    info "Committing release metadata..."
    stage_release_metadata "$version"
    if git diff --cached --quiet; then
        info "Release metadata already up to date, skipping commit"
    else
        git commit -m "docs: Update CHANGELOG for v$version release

Release highlights from v$prev_version

Co-authored-by: factory-droid[bot] <138933559+factory-droid[bot]@users.noreply.github.com>"
    fi

    # Rebase on any commits that landed on origin since we started, then put
    # the release commit on a branch so protected main is only changed by PR.
    info "Syncing with origin before creating the release PR..."
    git pull --rebase origin main
    git switch -c "$release_branch"
    local release_head
    release_head=$(git rev-parse HEAD)

    info "Pushing $release_branch..."
    git push --set-upstream origin "$release_branch"

    info "Opening release PR..."
    local pr_url
    pr_url=$(gh pr create \
        --base main \
        --head "$release_branch" \
        --title "Release v$version" \
        --body "Prepare the v$version release.")

    info "Waiting for release PR checks..."
    local required_contexts
    required_contexts=$(release_required_contexts main) \
        || error "I could not read the required checks for main."
    if ! wait_for_release_pr_checks "$pr_url" "$required_contexts"; then
        error "Release PR checks did not register on $pr_url. Rerun the remaining steps by hand or raise RELEASE_CHECKS_WAIT_SECONDS."
    fi
    # I gate the merge on the checks the repository requires. Qualification
    # legs that are not required can fail without blocking a release; they are
    # recorded in the changelog instead. If no check is marked required I fall
    # back to watching every check.
    if [[ -n "$required_contexts" ]]; then
        gh pr checks "$pr_url" --required --watch --fail-fast
    else
        gh pr checks "$pr_url" --watch --fail-fast
    fi
    merge_checked_release_pr "$pr_url" "$required_contexts" "$release_head"

    # I qualify and tag the exact commit GitHub landed for this release PR.
    local candidate
    candidate=$(gh pr view "$pr_url" --json mergeCommit -q .mergeCommit.oid)
    [[ "$candidate" =~ ^[0-9a-f]{40}$ ]] || error "I require the landed release commit."
    git fetch origin
    [[ $(git rev-parse origin/main) == "$candidate" ]] || error "My release PR is no longer the tip of main."
    git switch main
    git reset --hard origin/main
    python3 scripts/litai_sdlc.py check-release-version "$version"
    qualify_release_examples "$version" "$candidate" || error "I require a passing examples receipt before tagging."
    qualify_release_platforms "$version" "$candidate" || error "I require a passing platform matrix receipt before tagging."
    info "Creating git tag v$version..."
    git tag -a "v$version" "$candidate" -m "Release v$version"
    git push origin "v$version"
    
    # Create GitHub release
    info "Creating GitHub release..."
    gh release create "v$version" \
        --verify-tag \
        --title "v$version" \
        --notes-file /tmp/release_notes.md
    
    # Clean up
    rm /tmp/release_notes.md
    
    success "Release v$version created successfully!"
}

# Main script
main() {
    local publication_root publication_mode
    if [[ "${1:-}" == "--publish-handoff" || "${1:-}" == "--verify-handoff" ]]; then
        if [[ "$#" -ne 2 || -z "$2" ]]; then
            error "I require exactly one external handoff file."
        fi
        publication_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
        publication_mode=verify
        if [[ "$1" == "--publish-handoff" ]]; then publication_mode=publish; fi
        exec python3 -I -B "$publication_root/skills/releasing/publish_handoff.py" "$publication_mode" "$2"
    fi
    if [[ "$#" -gt 1 || "${1:-}" == --* ]]; then
        error "I require one release version/bump or one explicit handoff operation."
    fi
    echo ""
    echo "╔═══════════════════════════════════════╗"
    echo "║   NanoLang Automated Release Script   ║"
    echo "╚═══════════════════════════════════════╝"
    echo ""
    
    # Check prerequisites
    check_prerequisites
    
    # Get current version
    CURRENT_VERSION=$(get_current_version)

    # Resolve repo URL dynamically (used in release notes)
    REPO_URL=$(gh repo view --json url -q .url 2>/dev/null || echo "")

    if [[ -z "$CURRENT_VERSION" ]]; then
        # First release — bootstrap from 1.0.0
        CURRENT_VERSION="0.0.0"
        info "No prior tags found — this will be the first release (v1.0.0)"
    else
        info "Current version: v$CURRENT_VERSION"
    fi
    
    # Determine bump type or an explicit X.Y.Z (needed when product phases
    # 4.1–4.5 ship as one tag instead of five minor bumps from v4.0.0).
    ARG=${1:-patch}
    if [[ "$ARG" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        NEXT_VERSION="$ARG"
        BUMP_TYPE="explicit"
    elif [[ "$ARG" =~ ^(major|minor|patch)$ ]]; then
        BUMP_TYPE="$ARG"
        NEXT_VERSION=$(calculate_next_version "$CURRENT_VERSION" "$BUMP_TYPE")
    else
        error "Invalid argument: $ARG (use major, minor, patch, or X.Y.Z)"
    fi
    case "$NEXT_VERSION" in
        5.1.0|5.1.1)
            publication_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
            exec python3 -I -B "$publication_root/skills/releasing/publish_handoff.py" ordinary-scope "v$NEXT_VERSION"
            ;;
    esac
    check_release_github_work "$NEXT_VERSION"
    
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Current: v$CURRENT_VERSION"
    echo "  Next:    v$NEXT_VERSION ($BUMP_TYPE)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    # Generate changelog entry
    CHANGELOG_ENTRY=$(generate_changelog_entry "$CURRENT_VERSION" "$NEXT_VERSION")
    
    echo ""
    info "Generated changelog entry:"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo -e "$CHANGELOG_ENTRY"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    
    # Update changelog
    update_changelog "$CHANGELOG_ENTRY"

    # Refresh root dependency metadata using this release's exact version.
    update_package_json "$NEXT_VERSION"
    
    # Run tests before release (capture output for release notes)
    info "Running tests..."
    local test_output_file=$(mktemp)
    local test_target
    test_target=$(release_test_target)
    info "Release test target: make ${test_target}"
    if ! make "$test_target" > "$test_output_file" 2>&1; then
        tail -n 40 "$test_output_file" >&2 || true
        rm -f "$test_output_file"
        error "Tests failed. Fix tests before releasing."
    fi
    success "Tests passed"
    
    # Extract test status from captured output (avoid running tests twice)
    local test_status=$(grep -E "TOTAL:|passed|failed" "$test_output_file" | tail -1 || echo "All tests passed")
    rm -f "$test_output_file"
    
    # Create release
    create_release "$NEXT_VERSION" "$CURRENT_VERSION" "$test_status"
    
    echo ""
    echo "╔═══════════════════════════════════════╗"
    echo "║    🎉 Release Complete! 🎉            ║"
    echo "╚═══════════════════════════════════════╝"
    echo ""
    echo "Release: https://github.com/jordanhubbard/nanolang/releases/tag/v$NEXT_VERSION"
    echo ""
}

# Run main unless a test sourced me for my helper functions.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
