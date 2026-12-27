#!/bin/bash
# I package a release from its tag or an explicitly pinned pre-tag checkout.
# I build and check my binary archive on Linux with GNU tar and coreutils.
set -euo pipefail

die() { printf 'package_release: %s\n' "$*" >&2; exit 1; }

check_version_mirrors() {
    local version=$1 header package changelog
    header=$(sed -n 's/^#define NANOLANG_VERSION "\(.*\)"$/\1/p' src/version.h)
    package=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["version"])' < package.json)
    changelog=$(sed -n 's/^## \[\([0-9][0-9.]*\)\].*/\1/p' CHANGELOG.md | sed -n '1p')
    [[ "$header" == "$version" ]] || die "I read '$header' in src/version.h. I require $version."
    [[ "$package" == "$version" ]] || die "I read '$package' in package.json. I require $version."
    [[ "$changelog" == "$version" ]] || die "I read '$changelog' in CHANGELOG.md. I require $version."
}

release_platform() {
    local os arch
    os=$(uname -s | tr '[:upper:]' '[:lower:]')
    arch=$(uname -m)
    case "$arch" in
        aarch64) arch=arm64 ;;
        amd64) arch=x86_64 ;;
    esac
    printf '%s-%s\n' "$os" "$arch"
}

candidate=
if [[ ${1:-} == --candidate && $# -eq 4 ]]; then
    candidate=$2
    [[ "$candidate" =~ ^[0-9a-f]{40}$ ]] || die "I require the full candidate commit SHA."
    shift 2
fi
[[ $# -eq 2 ]] || die "Usage: $0 [--candidate SHA] VERSION OUTDIR"
[[ $(uname -s) == Linux ]] || die "I require Linux for this archive."
version=$1
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "I require a version in X.Y.Z form."

root=$(git rev-parse --show-toplevel)
cd "$root"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "I require a clean tracked tree."
head=$(git rev-parse HEAD)
tag="refs/tags/v$version"
if [[ -n "$candidate" ]]; then
    [[ "$candidate" == "$head" ]] || die "I require candidate $candidate at HEAD. I found $head."
    if git show-ref --verify --quiet "$tag"; then
        tag_commit=$(git rev-parse --verify "$tag^{commit}")
        [[ "$tag_commit" == "$head" ]] || die "I found a conflicting tag $tag at $tag_commit."
    fi
else
    tag_commit=$(git rev-parse --quiet --verify "$tag^{commit}") || die "I require tag v$version."
    [[ "$tag_commit" == "$head" ]] || die "I require the checkout of v$version ($tag_commit)."
fi

# Read the version mirrors and build from a fresh checkout of the same Git
# object. I exclude local ignored files and outputs from earlier builds.
work=$(mktemp -d)
output_stage=
cleanup() {
    if [[ -e "$work/source/.git" ]]; then
        git -C "$root" worktree remove --force "$work/source"
    fi
    rm -rf -- "$work"
    if [[ -n "$output_stage" ]]; then
        rm -rf -- "$output_stage"
    fi
}
trap cleanup EXIT
git worktree add --quiet --detach "$work/source" "$head"
cd "$work/source"
check_version_mirrors "$version"

# OUTDIR is relative to my repository root, as in my tagged entry point.
# I publish the entire directory after checking the smoke and checksum results.
case "$2" in
    /*) outdir=$2 ;;
    *) outdir="$root/$2" ;;
esac
outdir=${outdir%/}
[[ -n "$outdir" && ! -L "$outdir" ]] || die "I require a new or empty output directory."
if [[ -e "$outdir" ]]; then
    [[ -d "$outdir" && -z "$(find "$outdir" -mindepth 1 -maxdepth 1 -print -quit)" ]] ||
        die "I require a new or empty output directory."
fi
mkdir -p -- "$(dirname -- "$outdir")"
output_stage=$(mktemp -d "$(dirname -- "$outdir")/.nanolang-package.XXXXXXXX")

name="nanolang-$version"
platform=$(release_platform)
src_archive="$name-src.tar.gz"
bin_archive="$name-$platform.tar.gz"
printf 'I package %s at %s for %s.\n' "$name" "$head" "$platform"
git archive --format=tar.gz --prefix="$name/" -o "$output_stage/$src_archive" "$head"

prefix="$work/install/$name"
make -j"${PACKAGE_JOBS:-4}" stage-release-archive PREFIX="$prefix"
# My C-backed compiler locates these files relative to its own bin/ path.
git archive "$head" -- src modules std stdlib include | tar -x -C "$prefix"
cp LICENSE README.md CHANGELOG.md "$prefix/"
tar -C "$work/install" --owner=0 --group=0 --numeric-owner --sort=name \
    --mtime="@$(git log -1 --format=%ct "$head")" -czf "$output_stage/$bin_archive" "$name"

mkdir "$work/smoke"
tar -C "$work/smoke" -xzf "$output_stage/$bin_archive"
cp examples/language/nl_hello.nano "$work/smoke/hello.nano"
(
    cd "$work/smoke"
    nanoc="$PWD/$name/bin/nanoc"
    observed=$("$nanoc" --version)
    printf '%s\n' "$observed"
    [[ "${observed%%$'\n'*}" == "nanoc $version" ]] ||
        die "I require nanoc $version in the extracted archive."
    "$nanoc" hello.nano -o hello
    observed=$(./hello)
    printf '%s\n' "$observed"
    [[ "$observed" == "Hello from NanoLang!" ]] || die "I require the expected output from the extracted compiler's quickstart."
)

(
    cd "$output_stage"
    sha256sum "$src_archive" "$bin_archive" > SHA256SUMS
    sha256sum -c SHA256SUMS
)
mv -T -- "$output_stage" "$outdir"
printf 'I packaged %s at %s in %s.\n' "$name" "$head" "$outdir"
