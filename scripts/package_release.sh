#!/bin/bash
# Package one tagged NanoLang release into checksummed deliverables.
#
# Usage: scripts/package_release.sh VERSION OUTDIR
#
# I refuse to package anything but the exact tagged commit: HEAD must be
# vVERSION, the tree must be clean, and src/version.h, package.json and
# CHANGELOG.md must all name VERSION. I then write to OUTDIR:
#   nanolang-VERSION-src.tar.gz            git archive of the tag
#   nanolang-VERSION-OS-ARCH.tar.gz         `make install` tree plus docs
#   SHA256SUMS                              sha256sum of both archives
# and smoke-test the binary archive by compiling and running a program with
# the nanoc it contains, from a fresh extraction.

set -euo pipefail

die() { echo "package_release: $*" >&2; exit 1; }

# Print the version every release mirror names, one "file version" per line.
release_version_mirrors() {
    local root=$1
    printf 'src/version.h %s\n' \
        "$(sed -n 's/^#define NANOLANG_VERSION "\(.*\)"$/\1/p' "$root/src/version.h")"
    printf 'package.json %s\n' \
        "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["version"])' "$root/package.json")"
    printf 'CHANGELOG.md %s\n' \
        "$(sed -n 's/^## \[\([0-9][0-9.]*\)\].*/\1/p' "$root/CHANGELOG.md" | head -1)"
}

# Fail unless every mirror names VERSION (zero version drift).
check_version_mirrors() {
    local root=$1 version=$2 drift=0 file found
    while read -r file found; do
        if [[ "$found" != "$version" ]]; then
            echo "package_release: $file names '${found}', not $version" >&2
            drift=1
        fi
    done < <(release_version_mirrors "$root")
    return "$drift"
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

main() {
    [[ $# -eq 2 ]] || die "usage: $0 VERSION OUTDIR"
    local version=$1 outdir=$2
    [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "VERSION must be X.Y.Z, got '$version'"

    local root
    root=$(git rev-parse --show-toplevel)
    cd "$root"
    [[ -z "$(git status --porcelain --untracked-files=no)" ]] || die "working tree has tracked changes"
    local tag_commit head
    tag_commit=$(git rev-parse -q --verify "refs/tags/v$version^{commit}") || die "tag v$version does not exist"
    head=$(git rev-parse HEAD)
    [[ "$head" == "$tag_commit" ]] || die "HEAD $head is not v$version ($tag_commit)"
    check_version_mirrors "$root" "$version" || die "version mirrors disagree with $version"

    mkdir -p "$outdir"
    outdir=$(cd "$outdir" && pwd)
    local platform name src_archive bin_archive
    platform=$(release_platform)
    name="nanolang-$version"
    src_archive="$name-src.tar.gz"
    bin_archive="$name-$platform.tar.gz"

    echo "Packaging $name ($head) for $platform into $outdir"
    git archive --format=tar.gz --prefix="$name/" -o "$outdir/$src_archive" "v$version"

    local stage
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    make -j"${PACKAGE_JOBS:-4}" install PREFIX="$stage/$name"
    cp LICENSE README.md CHANGELOG.md "$stage/$name/"
    tar -C "$stage" --owner=0 --group=0 --numeric-owner --sort=name \
        --mtime="@$(git log -1 --format=%ct "v$version")" \
        -czf "$outdir/$bin_archive" "$name"

    # Smoke-test a fresh extraction: the shipped nanoc reports this version
    # and compiles and runs a program.
    local smoke
    smoke=$(mktemp -d)
    tar -C "$smoke" -xzf "$outdir/$bin_archive"
    local nanoc="$smoke/$name/bin/nanoc"
    "$nanoc" --version | tee "$smoke/version.txt"
    grep -q "$version" "$smoke/version.txt" || die "packaged nanoc does not report $version"
    "$nanoc" examples/language/nl_hello.nano -o "$smoke/hello"
    "$smoke/hello" | tee "$smoke/hello.txt"
    [[ -s "$smoke/hello.txt" ]] || die "packaged hello program printed nothing"
    rm -rf "$smoke"

    (cd "$outdir" && sha256sum "$src_archive" "$bin_archive" > SHA256SUMS && sha256sum -c SHA256SUMS)
    echo "Packaged $name: $outdir/$src_archive $outdir/$bin_archive"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
