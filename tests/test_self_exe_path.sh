#!/usr/bin/env bash
# Issue #1611: I find my project root from my own executable, not argv[0].
#
# A shell that finds `nanoc` on PATH passes argv[0]="nanoc" with no slash.
# realpath("nanoc") resolves against the working directory and fails, so I
# used to fall back to the CWD as my root and lose every runtime source.
# Here I put symlinks to my built binaries on PATH, run them by bare name
# from an unrelated directory, and require a program to compile and run.
# I also check src/self_exe.h directly: it must ignore a misleading argv[0]
# and, when it does fall back to argv[0], search PATH for a bare name.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CC=${CC:-cc}

fail() { echo "test_self_exe_path: FAIL: $*" >&2; exit 1; }

for b in nanoc nano; do
    [[ -x "$REPO/bin/$b" ]] || fail "missing bin/$b; build first (make build)"
done

WORK=$(mktemp -d "${TMPDIR:-/tmp}/nanolang-self-exe.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/path/bin" "$WORK/elsewhere"
ln -s "$REPO/bin/nanoc" "$WORK/path/bin/nanoc"      # a symlink to a symlink
ln -s "$REPO/bin/nano" "$WORK/path/bin/nanolang"     # renamed, like the .deb
SEARCH="$WORK/path/bin:$PATH"

cat > "$WORK/elsewhere/t.nano" <<'EOF'
fn main() -> int {
    (println "self-exe ok")
    return 0
}

shadow main {
    assert (== (main) 0)
}
EOF

# 1. The compiler, by bare name from PATH, from an unrelated directory.
out=$(cd "$WORK/elsewhere" && PATH="$SEARCH" nanoc t.nano -o t 2>&1) \
    || fail "nanoc from PATH did not compile:"$'\n'"$out"
[[ -x "$WORK/elsewhere/t" ]] || fail "nanoc from PATH produced no binary"
got=$("$WORK/elsewhere/t")
[[ "$got" == "self-exe ok" ]] || fail "compiled program printed '$got'"

# 2. The interpreter, by a different bare name from PATH.
got=$(cd "$WORK/elsewhere" && PATH="$SEARCH" nanolang t.nano 2>&1) \
    || fail "nano from PATH did not run:"$'\n'"$got"
grep -qx "self-exe ok" <<<"$got" || fail "nano from PATH printed '$got'"

# 3. The helper itself, with a fake project tree <fake>/bin/probe.
FAKE="$WORK/fake"
mkdir -p "$FAKE/bin"
cat > "$WORK/probe.c" <<'EOF'
#include "self_exe.h"
#include <stdio.h>
int main(int argc, char **argv) {
    char root[PATH_MAX], found[PATH_MAX];
    (void)argc;
    if (!nl_self_project_root(argv[0], root, sizeof root)) return 2;
    if (!nl_self_exe_search_path("probe", found, sizeof found)) return 3;
    printf("%s\n%s\n", root, found);
    return 0;
}
EOF
"$CC" -std=c99 -D_GNU_SOURCE -Wall -Wextra -Werror -I"$REPO/src" \
    -o "$FAKE/bin/probe" "$WORK/probe.c" || fail "src/self_exe.h does not compile standalone"
ln -s "$FAKE/bin/probe" "$WORK/path/bin/probe"
real_fake=$(cd "$FAKE" && pwd -P)

out=$(cd "$WORK/elsewhere" && PATH="$SEARCH" probe) || fail "probe from PATH exited $?"
[[ "$(sed -n 1p <<<"$out")" == "$real_fake" ]] || fail "root from PATH was '$(sed -n 1p <<<"$out")', want '$real_fake'"
[[ "$(sed -n 2p <<<"$out")" == "$real_fake/bin/probe" ]] || fail "PATH search found '$(sed -n 2p <<<"$out")'"

# A misleading argv[0] (a bare name, or a path into another tree) must not
# move my root where the OS can tell me where I am.
case "$(uname -s)" in
    Linux|Darwin)
        mkdir -p "$WORK/decoy/bin"
        for argv0 in probe "$WORK/decoy/bin/probe" nanoc; do
            out=$(cd "$WORK/elsewhere" && PATH="$SEARCH" bash -c 'exec -a "$1" "$2"' _ "$argv0" "$FAKE/bin/probe") \
                || fail "probe with argv[0]='$argv0' exited $?"
            [[ "$(sed -n 1p <<<"$out")" == "$real_fake" ]] \
                || fail "argv[0]='$argv0' moved my root to '$(sed -n 1p <<<"$out")'"
        done
        ;;
esac

echo "test_self_exe_path: PASS"
