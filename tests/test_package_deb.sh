#!/usr/bin/env bash
# I check scripts/package-deb.sh against a fake checkout with stub binaries,
# so the package layout is tested without a full bootstrap build.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PACKAGER="$REPO/scripts/package-deb.sh"

if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "test_package_deb: SKIP (no dpkg-deb)"
    exit 0
fi

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
fail() { echo "test_package_deb: FAIL: $*" >&2; exit 1; }

FAKE="$WORK/checkout"
mkdir -p "$FAKE"/{bin,src/runtime,modules/std,std,stdlib,include}
cat > "$FAKE/src/version.h" <<'EOF'
#define NANOLANG_VERSION "5.9.9"
EOF
echo 'int x;' > "$FAKE/src/runtime/rt.c"
echo 'fn f() -> int { return 1 }' > "$FAKE/modules/std/m.nano"
printf '#!/bin/sh\necho hi\n' > "$FAKE/modules/std/tool.sh"
chmod 755 "$FAKE/modules/std/tool.sh"
for d in std stdlib include; do echo "$d" > "$FAKE/$d/keep.txt"; done
echo license > "$FAKE/LICENSE"; echo readme > "$FAKE/README.md"; echo log > "$FAKE/CHANGELOG.md"
git -C "$FAKE" init -q
git -C "$FAKE" add -A
echo 'untracked' > "$FAKE/src/runtime/scratch.o"    # build output: must not ship

for b in nanoc nanoc_c nano nano_virt nano_vm nano_cop nano_vmd nanoisa nvm2c nano-resolver; do
    install -m 755 /bin/true "$FAKE/bin/$b"
done

ARCH=$(dpkg --print-architecture)
deb=$("$PACKAGER" --root "$FAKE" --out "$WORK/out")
[[ "$deb" == "$WORK/out/nanolang_5.9.9_${ARCH}.deb" ]] || fail "unexpected package path: $deb"

[[ "$(dpkg-deb -f "$deb" Version)" == "5.9.9" ]] || fail "version not read from src/version.h"
[[ "$(dpkg-deb -f "$deb" Package)" == "nanolang" ]] || fail "package name"
depends=$(dpkg-deb -f "$deb" Depends)
grep -q 'libc6' <<<"$depends" || fail "Depends lacks libc6 read from ldd: $depends"
grep -q 'gcc | c-compiler' <<<"$depends" || fail "Depends lacks a C compiler: $depends"

dpkg-deb -x "$deb" "$WORK/root"
LIB="$WORK/root/usr/lib/nanolang"
# /usr/bin wrappers must hand each binary an absolute argv[0] even when run
# by bare name from PATH (a symlink would pass the bare name through).
for b in nanoc nano_virt nano_vm nvm2c; do
    w="$WORK/root/usr/bin/$b"
    [[ -f "$w" && ! -L "$w" && -x "$w" ]] || fail "/usr/bin/$b is not an executable wrapper"
    grep -q "/../lib/nanolang/bin/$b\"" "$w" || fail "/usr/bin/$b does not exec bin/$b"
done
printf '#!/bin/sh\nprintf "%%s" "$0"\n' > "$LIB/bin/nanoc"   # report argv[0]
got=$(cd "$WORK" && PATH="$WORK/root/usr/bin:$PATH" nanoc)
[[ "$got" == "$WORK/root/usr/bin/../lib/nanolang/bin/nanoc" ]] || fail "nanoc from PATH got argv[0]='$got'"
[[ ! -e "$WORK/root/usr/bin/nanoc_c" ]] || fail "nanoc_c should not be on PATH"
# Debian's nano editor owns /usr/bin/nano; my interpreter must not collide.
[[ ! -e "$WORK/root/usr/bin/nano" && ! -L "$WORK/root/usr/bin/nano" ]] || fail "/usr/bin/nano collides with the nano editor"
grep -q '/../lib/nanolang/bin/nano"' "$WORK/root/usr/bin/nanolang" || fail "nanolang does not exec bin/nano"
[[ -x "$LIB/bin/nanoc_c" ]] || fail "nanoc_c missing from the package tree"
[[ -f "$LIB/src/runtime/rt.c" ]] || fail "runtime source missing"
[[ ! -e "$LIB/src/runtime/scratch.o" ]] || fail "untracked file shipped"
[[ -f "$LIB/modules/std/m.nano" ]] || fail "module missing"
[[ "$(stat -c %a "$LIB/modules/std/tool.sh")" == 755 ]] || fail "tracked script lost its executable bit"
[[ "$(stat -c %a "$LIB/modules/std/m.nano")" == 644 ]] || fail "plain file mode"
[[ -f "$WORK/root/usr/share/doc/nanolang/copyright" ]] || fail "copyright missing"
dpkg-deb -c "$deb" | awk '{print $2}' | grep -qv '^root/root$' && fail "files not owned by root"

# --version overrides version.h; malformed versions are refused.
deb=$("$PACKAGER" --root "$FAKE" --out "$WORK/out" --version 5.9.9~rc1)
[[ "$(dpkg-deb -f "$deb" Version)" == "5.9.9~rc1" ]] || fail "--version override"
if "$PACKAGER" --root "$FAKE" --out "$WORK/out" --version 'bad version' 2>/dev/null; then
    fail "accepted a malformed version"
fi

# A missing required binary is an error, not a smaller package.
rm "$FAKE/bin/nvm2c"
if "$PACKAGER" --root "$FAKE" --out "$WORK/out2" 2>/dev/null; then
    fail "packaged without bin/nvm2c"
fi

echo "test_package_deb: passed"
