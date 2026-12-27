#!/bin/bash
# I exercise the packager with real Git, archive and checksum commands.
set -euo pipefail

if [[ $(uname -s) != Linux ]]; then
    echo 'I exercise this packager on Linux.'
    exit 0
fi

root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/repo"/{src/runtime,modules,std,stdlib,include,examples/language} "$work/tools"
cd "$work/repo"
git init -q
git config user.name "NanoLang shell control"
git config user.email "control@example.invalid"
git -c core.hooksPath=/dev/null commit -q --allow-empty -m baseline
stale=$(git rev-parse HEAD)
printf '#define NANOLANG_VERSION "5.1.1"\n' > src/version.h
printf '{"version":"5.1.1"}\n' > package.json
printf '## [5.1.1]\n' > CHANGELOG.md
touch LICENSE README.md examples/language/nl_hello.nano
printf 'tracked runtime\n' > src/runtime/nl_string.h
touch modules/fixture std/fixture stdlib/fixture include/fixture
printf 'local-build-stamp\n' > .gitignore
touch local-build-stamp
git add .
git -c core.hooksPath=/dev/null commit -qm candidate
head=$(git rev-parse HEAD)

# I model the archive staging command. The resulting archive still has to run its
# compiler and hello program from the fresh extraction.
cat > "$work/tools/make" <<'EOF'
#!/bin/bash
set -euo pipefail
[[ ! -e local-build-stamp && $(git rev-parse HEAD) == "$EXPECTED_SHA" ]]
[[ "$2" == stage-release-archive && "$3" == PREFIX=* ]]
prefix=${3#PREFIX=}
mkdir -p "$prefix/bin"
cat > "$prefix/bin/nanoc" <<'COMPILER'
#!/bin/bash
set -euo pipefail
if [[ "$1" == --version ]]; then
    printf '%s\n' "${SMOKE_VERSION:-nanoc 5.1.1}" 'nanolang compiler' 'Built: shell control'
else
    [[ -f "$1" && "$2" == -o && -f nanolang-5.1.1/LICENSE ]]
    [[ $(cat nanolang-5.1.1/src/runtime/nl_string.h) == 'tracked runtime' ]]
    printf '#!/bin/bash\nprintf "%%s\\n" "${SMOKE_OUTPUT:-Hello from NanoLang!}"\n' > "$3"
    chmod +x "$3"
fi
COMPILER
chmod +x "$prefix/bin/nanoc"
EOF
chmod +x "$work/tools/make"
export EXPECTED_SHA="$head" PATH="$work/tools:$PATH"

package() { bash "$root/scripts/package_release.sh" "$@"; }
refuse() {
    local message=$1
    shift
    if package "$@" > "$work/refusal.log" 2>&1; then
        printf 'I expected this refusal: %s\n' "$message" >&2
        return 1
    fi
    if ! grep -Fq -- "$message" "$work/refusal.log"; then
        cat "$work/refusal.log" >&2
        return 1
    fi
    [[ ! -e "$work/refused" ]]
}

refuse "I require tag v5.1.1" 5.1.1 "$work/refused"
refuse "I require the full candidate" --candidate "${head:0:12}" 5.1.1 "$work/refused"
refuse "I require candidate $stale" --candidate "$stale" 5.1.1 "$work/refused"
git tag v5.1.1 "$stale"
refuse 'I found a conflicting tag' --candidate "$head" 5.1.1 "$work/refused"
refuse 'I require the checkout of v5.1.1' 5.1.1 "$work/refused"
git tag -d v5.1.1 >/dev/null
printf 'changed\n' >> README.md
refuse 'I require a clean tracked tree' --candidate "$head" 5.1.1 "$work/refused"
git restore README.md
refuse 'in src/version.h' --candidate "$head" 5.1.2 "$work/refused"

for mirror in package.json CHANGELOG.md; do
    sed -i 's/5\.1\.1/5.1.2/' "$mirror"
    git add "$mirror"
    git -c core.hooksPath=/dev/null commit -qm drift
    refuse "in $mirror" --candidate "$(git rev-parse HEAD)" 5.1.1 "$work/refused"
    git checkout --detach -q "$head"
done
SMOKE_VERSION='nanoc 15.1.10' refuse 'I require nanoc 5.1.1 in the extracted archive' \
    --candidate "$head" 5.1.1 "$work/refused"
SMOKE_OUTPUT='wrong output' refuse "I require the expected output" \
    --candidate "$head" 5.1.1 "$work/refused"

mkdir "$work/candidate"
package --candidate "$head" 5.1.1 "$work/candidate"
(cd "$work/candidate" && sha256sum -c SHA256SUMS && [[ $(wc -l < SHA256SUMS) -eq 2 ]])
if git show-ref --verify --quiet refs/tags/v5.1.1; then
    echo 'I found a tag after pre-tag packaging.' >&2
    exit 1
fi
git -c tag.gpgSign=false tag -am 'Release v5.1.1' v5.1.1 "$head"
package 5.1.1 "$work/tagged"
diff -r "$work/candidate" "$work/tagged"
refuse 'I require a new or empty output directory' --candidate "$head" 5.1.1 "$work/tagged"
[[ $(git worktree list --porcelain | grep -c '^worktree ') -eq 1 ]]
echo 'I pass the release packaging shell controls.'
