#!/usr/bin/env bash
# I verify my unpacked hosted service receipt from its own directory.
set -euo pipefail

require_file() {
    if [[ ! -f "$1" || -L "$1" || ! -s "$1" ]]; then
        printf 'I require a nonempty receipt file at %s.\n' "$1" >&2
        exit 1
    fi
}

require_file SHA256SUMS
# I require every regular file exactly once, including the gate logs and reader.
cmp <(find . -type f ! -path ./SHA256SUMS | LC_ALL=C sort) \
    <(cut -c 67- SHA256SUMS | LC_ALL=C sort)
shasum -a 256 --strict --status -c SHA256SUMS
for file in read.sh source-commit source.tar platform host results/source; do
    require_file "$file"
done
test "$(cat results/source)" = 0
test -f source-diff
test ! -L source-diff
test ! -s source-diff
source_commit=$(cat source-commit)
test "$(git get-tar-commit-id < source.tar)" = "$source_commit"
test "$source_commit" = "${1:-$source_commit}"
tar -xOf source.tar scripts/qualification/read_service_1250.sh | cmp - read.sh
platform=$(cat platform)
case "$platform" in
    'Linux x86_64'|'Darwin arm64') ;;
    *) printf 'I cannot qualify this host platform (%s).\n' "$platform" >&2; exit 1 ;;
esac
printf 'I verify source %s on %s.\n' "$source_commit" "$platform"
cat host

passed=1
for gate in faults bootstrap cohorts; do
    status=missing
    if [ -f "results/$gate" ]; then
        status=$(cat "results/$gate")
    fi
    printf 'I record %s status %s.\n' "$gate" "$status"
    if [ "$status" != 0 ]; then
        passed=0
    fi
    if [[ ! -f "$gate.log" || -L "$gate.log" || ! -s "$gate.log" || -L "results/$gate" ]]; then
        printf 'I lack a complete log and status for %s.\n' "$gate" >&2
        passed=0
    fi
done
test "$passed" = 1
for product in bin/{nanoc_c,nano_virt,nano_vm,nanoisa,nvm2c,nano-resolver,nsi-file-binding,nano_aot_runtime.o,nanoc_seed.nvm,nanoc_stage1,nanoc_stage2,nanoc_stage1.nvm,nanoc_stage2.nvm,nanoc_bootstrap.json} \
               lib/libnano_{file,socket,services,websocket}_runtime.a \
               obj/{test_service_shadows,test_native_compile_clock,test_file_product_bridge,nano_virt_file_sanitize,test_service_lowering_sanitize,test_service_inputs_sanitize,test_service_namespace_sanitize,test_service_bodies_sanitize,test_service_ownership_sanitize}; do
    require_file "products/$product"
done
if [[ "$platform" == 'Linux x86_64' ]]; then
    require_file products/bin/nano_as_capture.so
fi
cmp products/bin/nanoc_stage1.nvm products/bin/nanoc_stage2.nvm

python3 - "$platform" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys


def require(condition, message):
    if not condition:
        sys.exit(f"I cannot verify {message}.")


def check_hash(path, expected):
    require(path.is_file() and not path.is_symlink(), path)
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    require(digest.hexdigest() == expected, path)


products = Path("products")
manifest = json.loads((products / "bin/nanoc_bootstrap.json").read_text())
require(manifest["version"] == 1 and manifest["phase"] == "stage2" and
        manifest["raw_stage1_stage2_equal"] is True, "both bootstrap generations")
tools = {"nano_virt", "nano_vm", "nanoisa", "nvm2c", "nano_aot_runtime.o"}
if sys.argv[1] == "Linux x86_64":
    tools.add("nano_as_capture.so")
artifacts = {"nanoc_seed.nvm", "nanoc_stage1", "nanoc_stage2", "nanoc_stage1.nvm", "nanoc_stage2.nvm"}
for key, names in (("tools", tools), ("artifacts", artifacts)):
    require(set(manifest[key]) == names, f"recorded bootstrap {key}")
    for name, digest in manifest[key].items():
        check_hash(products / "bin" / name, digest)
root = Path(manifest["root"])
require(manifest["hosts"], "the bootstrap host closure")
for name, digest in manifest["hosts"].items():
    relative = Path(name).relative_to(root)
    require(relative.parts[0] == "modules" and ".." not in relative.parts, "a pinned host path")
    check_hash(products / relative, digest)
labels = ["seed", "seed-verify"]
for stage in ("stage1", "stage2"):
    labels.extend(stage + suffix for suffix in
                  ("", "-verify", "-translate", "-native", "-hello-compile", "-hello-execute"))
labels.extend(stage + "-final-verify" for stage in ("seed", "stage1", "stage2"))
steps = manifest["steps"]
require([step["label"] for step in steps] == labels, "the ordered bootstrap steps")
work = Path(manifest["work"])
for index, step in enumerate(steps):
    require(step["exit_code"] == 0, step["label"])
    log = f"{index:02d}-{step['label']}.log"
    require(Path(step["log"]) == work / log, f"the recorded path for {log}")
    check_hash(Path("bootstrap") / work.name / log, step["log_sha256"])
PY
printf 'I pass all three service qualification gates.\n'
