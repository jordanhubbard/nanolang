#!/usr/bin/env bash
# I check private sanitizer tools against a warm ordinary build from the same checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cc=${CC:-clang}
flags='-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'
build=(make -f Makefile.gnu)
tools=(nano_virt nano_vm nanoisa_dump nvm2c)
binaries=(nano_virt nano_vm nanoisa nvm2c)
archives=(libnano_compiler_inputs.a libnano_file_runtime.a libnano_socket_runtime.a
          libnano_services_runtime.a libnano_websocket_runtime.a)
if [[ $(uname -s) == Linux ]]; then
    binaries+=(nano_as_capture.so)
fi

check_ordinary_output() {
    local output=$1 baseline=$2
    cmp "$output" "$baseline"
    if [[ $output -nt $baseline || $output -ot $baseline ]]; then
        printf 'I observed a timestamp change in %s\n' "$output" >&2
        return 1
    fi
}

"${build[@]}" -j "${JOBS:-8}" "CC=$cc" "${tools[@]}"
mkdir "$work/ordinary-bin" "$work/ordinary-lib"
for binary in "${binaries[@]}"; do
    cp -p "bin/$binary" "$work/ordinary-bin/"
done
for archive in "${archives[@]}"; do
    cp -p "lib/$archive" "$work/ordinary-lib/"
done

"${build[@]}" -j "${JOBS:-8}" "CC=$cc $flags" \
    OBJ_DIR="$work/obj" BIN_DIR="$work/bin" "${tools[@]}"

for binary in "${binaries[@]}"; do
    check_ordinary_output "bin/$binary" "$work/ordinary-bin/$binary"
    nm "$work/bin/$binary" > "$work/symbols"
    grep -q '__asan_' "$work/symbols"
    grep -q '__ubsan_' "$work/symbols"
done
for archive in "${archives[@]}"; do
    check_ordinary_output "lib/$archive" "$work/ordinary-lib/$archive"
    nm -u "$work/obj/lib/$archive" > "$work/symbols"
    grep -q '__asan_' "$work/symbols"
    grep -q '__ubsan_' "$work/symbols"
done

# I force the ordinary links through unchanged archive prerequisites.
"${build[@]}" "CC=$cc" -W obj/nanoisa/dump_main.o -W obj/nanoisa/nvm2c_main.o \
    nanoisa_dump nvm2c
for binary in nanoisa nvm2c; do
    if [[ ! bin/$binary -nt $work/ordinary-bin/$binary ]]; then
        printf 'I did not relink bin/%s\n' "$binary" >&2
        exit 1
    fi
done
for archive in "${archives[@]}"; do
    check_ordinary_output "lib/$archive" "$work/ordinary-lib/$archive"
done
echo "I preserved the ordinary tools and archives, verified private instrumentation, and relinked against the warm ordinary archives."
