#!/usr/bin/env bash
# I package my built toolchain as a Debian package.
#
# My compiler finds its runtime sources from the directory above its own
# bin/, so I install a self-contained tree under /usr/lib/nanolang. Since
# #1611 my compiler, interpreter, REPL, LSP/DAP servers and service drivers
# find that directory from /proc/self/exe, so a plain symlink on PATH works
# for them. /usr/bin still holds small wrappers, not symlinks, because every
# packaged tool then gets an absolute argv[0] whether or not it has moved to
# the shared src/self_exe.h helper yet.
#
# Usage: scripts/package-deb.sh [--root DIR] [--version X.Y.Z] [--out DIR]
# --root packages another built checkout (for example a clean worktree of a
# release tag) instead of this one. Run `make deb`, which builds first.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT_DIR=""
VERSION=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version) VERSION="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --root) ROOT=$(cd "$2" && pwd); shift 2 ;;
        *) echo "package-deb: unknown argument: $1" >&2; exit 2 ;;
    esac
done

OUT_DIR=${OUT_DIR:-$ROOT/dist}
if [[ -z "$VERSION" ]]; then
    VERSION=$(sed -n 's/^#define NANOLANG_VERSION "\(.*\)"$/\1/p' "$ROOT/src/version.h")
fi
if ! [[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([~+.-][0-9A-Za-z.~+-]+)?$ ]]; then
    echo "package-deb: bad version '$VERSION'" >&2
    exit 1
fi

ARCH=$(dpkg --print-architecture)
PKG=nanolang
LIBDIR=usr/lib/$PKG

# Binaries I require, then the ones I ship when this platform built them.
REQUIRED_BINS=(nanoc nanoc_c nano nano_virt nano_vm nano_cop nano_vmd nanoisa nvm2c nano-resolver)
OPTIONAL_BINS=(nanolang-repl nano_as_capture.so)
# Commands I expose on PATH, as binary[:name]. My interpreter is bin/nano,
# but Debian's nano editor owns /usr/bin/nano, so I expose it as nanolang.
PATH_BINS=(nanoc nano:nanolang nano_virt nano_vm nano_cop nano_vmd nanoisa nvm2c nano-resolver nanolang-repl)

for b in "${REQUIRED_BINS[@]}"; do
    if [[ ! -x "$ROOT/bin/$b" ]]; then
        echo "package-deb: missing bin/$b; run 'make deb' (it builds first)" >&2
        exit 1
    fi
done

STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
PKGROOT="$STAGE/${PKG}_${VERSION}_${ARCH}"
mkdir -p "$PKGROOT/DEBIAN" "$PKGROOT/$LIBDIR/bin" "$PKGROOT/usr/bin" \
         "$PKGROOT/usr/share/doc/$PKG"

for b in "${REQUIRED_BINS[@]}" "${OPTIONAL_BINS[@]}"; do
    [[ -e "$ROOT/bin/$b" ]] || continue
    install -m 755 "$ROOT/bin/$b" "$PKGROOT/$LIBDIR/bin/$b"
    # My builds use -g; ship without debug info, as Debian packages do.
    # --strip-debug keeps .dynsym, so -rdynamic FFI lookups still work.
    strip --strip-debug "$PKGROOT/$LIBDIR/bin/$b"
done
for entry in "${PATH_BINS[@]}"; do
    b=${entry%%:*}
    name=${entry#*:}
    [[ -e "$PKGROOT/$LIBDIR/bin/$b" ]] || continue
    # Resolve relative to the wrapper so an unpacked (dpkg-deb -x) tree works too.
    cat > "$PKGROOT/usr/bin/$name" <<WRAP
#!/bin/sh
# Installed by the $PKG package: run $b with an absolute argv[0].
exec "\$(dirname "\$(readlink -f "\$0")")/../lib/$PKG/bin/$b" "\$@"
WRAP
    chmod 755 "$PKGROOT/usr/bin/$name"
done

# Only tracked sources: never build outputs or local scratch files.
(cd "$ROOT" && git ls-files -z -- src modules std stdlib include) \
    | (cd "$ROOT" && xargs -0 cp --parents -t "$PKGROOT/$LIBDIR")
find "$PKGROOT/$LIBDIR" -type d -exec chmod 755 {} +
find "$PKGROOT/$LIBDIR" -type f ! -path "*/bin/*" -exec chmod 644 {} +
# Keep the executable bit only on tracked scripts that had it.
(cd "$ROOT" && git ls-files -s -- src modules std stdlib include | awk '$1=="100755"{print $4}') \
    | while IFS= read -r f; do chmod 755 "$PKGROOT/$LIBDIR/$f"; done

install -m 644 "$ROOT/LICENSE" "$PKGROOT/usr/share/doc/$PKG/copyright"
install -m 644 "$ROOT/README.md" "$PKGROOT/usr/share/doc/$PKG/README.md"
gzip -9n -c "$ROOT/CHANGELOG.md" > "$PKGROOT/usr/share/doc/$PKG/changelog.gz"
chmod 644 "$PKGROOT/usr/share/doc/$PKG/changelog.gz"

# Runtime library dependencies, read from what my binaries actually link.
deps=$(for f in "$PKGROOT/$LIBDIR/bin/"*; do ldd "$f" 2>/dev/null; done \
    | awk '/=> \//{print $3}' | sort -u \
    | while IFS= read -r lib; do dpkg -S "$(realpath "$lib")" 2>/dev/null || dpkg -S "$lib" 2>/dev/null || true; done \
    | cut -d: -f1 | sort -u | paste -sd, - | sed 's/,/, /g')
# My compiler emits C and drives the system C compiler and libffi headers.
depends="${deps:+$deps, }gcc | c-compiler, libc6-dev, libffi-dev"
installed_kb=$(du -sk --exclude=DEBIAN "$PKGROOT" | cut -f1)

cat > "$PKGROOT/DEBIAN/control" <<EOF
Package: $PKG
Version: $VERSION
Architecture: $ARCH
Maintainer: NanoLang maintainers <https://github.com/jordanhubbard/nanolang>
Installed-Size: $installed_kb
Depends: $depends
Section: devel
Priority: optional
Homepage: https://github.com/jordanhubbard/nanolang
Description: NanoLang compiler, interpreter and NanoVM toolchain
 NanoLang is a small, statically typed language with mandatory shadow
 tests. This package installs the self-hosted nanoc compiler, the nano
 interpreter (as nanolang, since /usr/bin/nano is the editor), the NanoISA
 virtual machine tools (nano_virt, nano_vm, nano_cop, nano_vmd, nanoisa,
 nvm2c) and the runtime sources and modules they need, under
 /usr/lib/nanolang.
EOF

mkdir -p "$OUT_DIR"
DEB="$OUT_DIR/${PKG}_${VERSION}_${ARCH}.deb"
dpkg-deb --root-owner-group -Zxz --build "$PKGROOT" "$DEB" >/dev/null
echo "$DEB"
