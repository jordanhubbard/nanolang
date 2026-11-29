#!/usr/bin/env bash
# I build a fresh copy and independently recheck its compiled proof libraries.
set -euo pipefail
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
proof_image=rocq/rocq-prover@sha256:3ed9c46fa02e9fd7748a959abebb11b36f8818d10738dcc93edc67354c313ce2
mounts=()
if [[ $# != 0 ]]; then
    if [[ $# != 4 || "$1" != --bridge-cases || "$3" != --evidence ]]; then
        echo 'I accept --bridge-cases DIRECTORY --evidence DIRECTORY, or no arguments.' >&2
        exit 2
    fi
    case_root=$(cd "$2" && pwd)
    mkdir -p "$4"
    evidence_root=$(cd "$4" && pwd)
    chmod g+w "$evidence_root"
    mounts+=(--group-add "$(id -g)")
    mounts+=(--mount "type=bind,source=$repo_root/tools/nanocore_ref,target=/reference-source,readonly")
    mounts+=(--mount "type=bind,source=$repo_root/scripts/run_formal_bridge_cases.sh,target=/bridge-runner.sh,readonly")
    mounts+=(--mount "type=bind,source=$case_root,target=/cases,readonly")
    mounts+=(--mount "type=bind,source=$evidence_root,target=/evidence")
fi
docker run --rm --platform linux/amd64 \
    --mount "type=bind,source=$repo_root/formal,target=/source,readonly" \
    "${mounts[@]}" \
    "$proof_image" bash -lc '
        set -euo pipefail
        mkdir -p /tmp/nanolang
        cp -R /source /tmp/nanolang/formal
        cd /tmp/nanolang/formal
        eval "$(opam env)"
        rocq --version
        make -B check COQC="rocq compile" COQCHK="rocqchk -silent"
        if [[ -d /cases ]]; then
            # I never link the checked-in, potentially stale extraction here.
            rm -f extracted/*.ml extracted/*.mli
            make extract COQC="rocq compile"
            mkdir -p /tmp/nanolang/tools
            cp -R /reference-source /tmp/nanolang/tools/nanocore_ref
            cp Assumptions.log /evidence/
            cp *.v /evidence/
            mkdir -p /evidence/extracted /evidence/checked-libraries
            cp *.vo /evidence/checked-libraries/
            cp extracted/*.ml extracted/*.mli /evidence/extracted/
            for source in extracted/*.ml; do
                cmp "$source" "/source/$source"
            done
            make -C /tmp/nanolang/tools/nanocore_ref
            cp /tmp/nanolang/tools/nanocore_ref/nanocore-ref /evidence/
            bash /bridge-runner.sh /tmp/nanolang/tools/nanocore_ref/nanocore-ref /cases /evidence/results
        fi
    '
