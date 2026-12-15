#!/bin/bash
# I check that scripts/package_release.sh refuses version drift between the
# release mirrors and refuses to package anything but the exact tag.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=../scripts/package_release.sh
source "$root/scripts/package_release.sh"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

make_tree() {
    local dir=$1 header=$2 pkg=$3 log=$4
    mkdir -p "$dir/src"
    printf '#define NANOLANG_VERSION "%s"\n' "$header" > "$dir/src/version.h"
    printf '{"name": "nanolang-repository", "version": "%s"}\n' "$pkg" > "$dir/package.json"
    printf '# Changelog\n\n## [Unreleased]\n\n## [%s] - 2026-12-15\n\n## [5.1.0] - 2026-12-11\n' "$log" > "$dir/CHANGELOG.md"
}

make_tree "$work/ok" 5.1.1 5.1.1 5.1.1
check_version_mirrors "$work/ok" 5.1.1 || { echo "FAIL: aligned mirrors rejected"; exit 1; }

for drift in "5.1.0 5.1.1 5.1.1" "5.1.1 5.1.0 5.1.1" "5.1.1 5.1.1 5.1.0"; do
    # shellcheck disable=SC2086
    make_tree "$work/drift" $drift
    if check_version_mirrors "$work/drift" 5.1.1 2>/dev/null; then
        echo "FAIL: drift ($drift) accepted"; exit 1
    fi
done

# A tag that does not exist is refused before anything is built.
if (cd "$root" && bash scripts/package_release.sh 0.0.999 "$work/out") 2>"$work/err"; then
    echo "FAIL: packaged a missing tag"; exit 1
fi
grep -Eq "tag v0.0.999 does not exist|tracked changes" "$work/err" || { cat "$work/err"; echo "FAIL: wrong refusal"; exit 1; }
[[ ! -e "$work/out" ]] || { echo "FAIL: refusal wrote output"; exit 1; }

echo "package release checks passed"
