#!/usr/bin/env bash
# I verify my unpacked hosted service receipt from its own directory.
set -euo pipefail

shasum -a 256 --strict --status -c SHA256SUMS
source_commit=$(cat source-commit)
test "$(git get-tar-commit-id < source.tar)" = "$source_commit"
test "$source_commit" = "${1:-$source_commit}"
printf 'I verify source %s.\n' "$source_commit"
if [ -f host ]; then
    cat host
fi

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
done
if [ "$passed" = 1 ]; then
    test -s host
    for product in bin/{nanoc_c,nano_virt,nano_vm,nanoisa,nvm2c,nano-resolver,nano_aot_runtime.o,nanoc_seed.nvm,nanoc_stage1,nanoc_stage2,nanoc_stage1.nvm,nanoc_stage2.nvm,nanoc_bootstrap.json} \
                   lib/libnano_{file,socket,services,websocket}_runtime.a \
                   obj/{test_service_shadows,test_native_compile_clock,test_file_product_bridge}; do
        test -s "products/$product"
    done
    cmp products/bin/nanoc_stage1.nvm products/bin/nanoc_stage2.nvm
    printf 'I pass all three service qualification gates.\n'
elif [ "${2:-}" = --require-pass ]; then
    exit 1
fi
