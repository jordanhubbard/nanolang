#!/usr/bin/env bash
# I smoke-test a built nanolang .deb without touching the host: I unpack it
# into a scratch root, then run every packaged command from there, outside my
# source tree, so a missing runtime file shows up here instead of on a user's
# machine.
#
# Usage: scripts/smoke-deb.sh dist/nanolang_<version>_<arch>.deb
set -euo pipefail

DEB=${1:?usage: smoke-deb.sh <package.deb>}
[[ -f "$DEB" ]] || { echo "smoke-deb: no such file: $DEB" >&2; exit 1; }
DEB=$(realpath "$DEB")

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
fail() { echo "smoke-deb: FAIL: $*" >&2; exit 1; }

dpkg-deb --info "$DEB" >/dev/null || fail "dpkg-deb cannot read the control file"
version=$(dpkg-deb -f "$DEB" Version)
dpkg-deb -x "$DEB" "$WORK/root"
BIN="$WORK/root/usr/bin"

# Every /usr/bin entry must be an executable that reaches a packaged binary.
for cmd in "$BIN"/*; do
    [[ -x "$cmd" ]] || fail "$cmd is not executable"
    target=$(sed -n 's|.*/\.\./lib/nanolang/bin/\([^"]*\)".*|\1|p' "$cmd")
    [[ -n "$target" && -x "$WORK/root/usr/lib/nanolang/bin/$target" ]] \
        || fail "$cmd does not reach a packaged binary"
done

# I run everything by bare name from PATH, as users do, and away from any
# source checkout: an argv[0] without a slash is how a binary loses its root.
export PATH="$BIN:$PATH"
cd "$WORK"
nanoc --version 2>&1 | grep -q "$version" || fail "nanoc --version does not report $version"
nanolang --help >/dev/null 2>&1 || fail "nanolang --help"
# These tools may exit non-zero for --help; I only require that they load
# (exit 126/127 or a signal means the loader or a library failed).
for tool in nano_virt nano_vm nano_cop nano_vmd nanoisa nvm2c nano-resolver; do
    rc=0; "$tool" --help >/dev/null 2>&1 </dev/null || rc=$?
    (( rc < 126 )) || fail "$tool does not start (exit $rc)"
done

cat > hello.nano <<'EOF'
fn greet(name: string) -> string {
    return (+ "Hello, " name)
}

shadow greet {
    assert (== (greet "deb") "Hello, deb")
}

fn main() -> int {
    (println (greet "deb"))
    return 0
}

shadow main {
    assert (== (main) 0)
}
EOF

nanoc hello.nano -o hello >compile.log 2>&1 || { cat compile.log >&2; fail "nanoc could not compile hello.nano"; }
[[ "$(./hello)" == "Hello, deb" ]] || fail "native hello printed '$(./hello)'"

out=$(nanolang hello.nano 2>&1) || { echo "$out" >&2; fail "nanolang could not run hello.nano"; }
grep -q "Hello, deb" <<<"$out" || fail "interpreter output: $out"

nano_virt hello.nano -o hello.nvm >virt.log 2>&1 || { cat virt.log >&2; fail "nano_virt could not compile hello.nano"; }
out=$(nano_vm hello.nvm 2>&1) || { echo "$out" >&2; fail "nano_vm could not run hello.nvm"; }
grep -q "Hello, deb" <<<"$out" || fail "nano_vm output: $out"

nvm2c hello.nvm -o hello_aot.c >nvm2c.log 2>&1 && [[ -s hello_aot.c ]] \
    || { cat nvm2c.log >&2; fail "nvm2c could not translate hello.nvm"; }

echo "smoke-deb: PASS $(basename "$DEB") from PATH (nanoc native, nanolang interpreter, nano_virt -> nano_vm, nvm2c)"
