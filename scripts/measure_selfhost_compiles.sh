#!/usr/bin/env bash
# I run one phase of my hosted compile-time collection.
set -euo pipefail

phase=$1
if [[ -n "${NANO_CI_IMAGE_ID:-}" ]]; then
    # My container launcher accepts runner-owned scripts under RUNNER_TEMP.
    step=$(mktemp "$RUNNER_TEMP/selfhost-timing.XXXXXX")
    trap 'rm -f "$step"' EXIT
    printf 'exec bash /workspace/scripts/measure_selfhost_compiles.sh %q\n' "$phase" > "$step"
    python3 scripts/ci_container.py shell "$step"
    exit
fi

out="$PWD/.test_output/selfhost-timings"
timing="$PWD/scripts/selfhost_compile_timing.py"
mkdir -p "$out"
if [[ -d baseline ]]; then cd baseline; fi

flags=("CC=${CC:-cc}")
if [[ -n "${ASAN_OPTIONS:-}" ]]; then flags+=("CFLAGS=$CFLAGS" "LDFLAGS=$LDFLAGS"); fi
limit=(perl -e 'alarm shift; exec @ARGV; die "I cannot execute the compiler: $!\n"' "$CMD_TIMEOUT")

case "$phase" in
    prepare)
        {
            git rev-parse HEAD
            uname -a
            "${CC:-cc}" --version
            if [[ "$(uname -s)" == Linux ]]; then
                lscpu
                as --version | sed -n '1p'
            else
                sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize
                xcodebuild -version
            fi
            printf 'CFLAGS=%s\nLDFLAGS=%s\n' "${CFLAGS:-Makefile defaults}" "${LDFLAGS:-Makefile defaults}"
        } | tee "$out/identity.log"
        make -f Makefile.gnu -j2 "${flags[@]}" bin/nanoc_c nano_virt nano_vm nanoisa_dump nvm2c nvm2c-runtime
        ;;
    one-ir)
        export NANO_MODULE_PATH="$PWD/modules"
        if [[ "$(uname -s)" == Linux ]]; then export NANO_AS_CAPTURE_HELPER="$PWD/bin/nano_as_capture.so"; fi
        python3 "$timing" one-ir-nanoc_v06-c-seed "$out/seed.log" \
            "${limit[@]}" "$PWD/bin/nanoc_c" "$PWD/src_nano/nanoc_v06.nano" -o "$out/seed"
        if [[ -n "${ASAN_OPTIONS:-}" ]]; then
            ldd "$out/seed" | grep libasan
        fi
        python3 "$timing" one-ir-nanoc_v06-selfhost "$out/selfhost.log" \
            "${limit[@]}" "$out/seed" "$PWD/src_nano/nanoc_v06.nano" --emit-nvm -o "$out/compiler.nvm"
        bin/nano_vm --verify-only "$out/compiler.nvm"
        ;;
    stage2)
        make -f Makefile.gnu "${flags[@]}" bootstrap3
        if [[ -n "${ASAN_OPTIONS:-}" ]]; then
            ldd bin/nanoc | grep libasan
        fi
        if [[ "$PWD" == */baseline ]]; then
            # I run the tag's first two Stage 2 invocations in recipe order.
            for component in parser typecheck; do
                python3 "$timing" "stage2-$component" "$out/tag-$component.log" \
                    "${limit[@]}" bin/nanoc "src_nano/${component}_driver.nano" -o "bin/$component"
                test -x "bin/$component"
            done
        else
            make -f Makefile.gnu "${flags[@]}" stage2 COMPONENT_LOG_DIR="$out"
        fi
        ;;
    *)
        printf 'I require a known timing phase.\n' >&2
        exit 2
        ;;
esac
