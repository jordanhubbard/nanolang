# My matrix-leg decisions

I evaluate each declared leg separately under my owner's explicit answer. Zero means no documented discovery. It does not assign a bug to a seeded rejection or a sibling platform. Mandatory original native acceptance stays visible even when its score is zero. All source commands and profiles are retained in inventory.json. Rows below describe the frozen candidate; main's separate decisions are also in that JSON.

| Workflow / job | Matrix profile | Documented incidents | Decision / evidence |
|---|---|---:|---|
| `backend-matrix.yml` / `backend-matrix` | backend=riscv | 0 | remove zero-discovery leg; no documented discovery credited |
| `backend-matrix.yml` / `backend-matrix` | backend=c | 0 | remove zero-discovery leg; no documented discovery credited |
| `backend-matrix.yml` / `backend-matrix` | backend=ptx | 0 | remove zero-discovery leg; no documented discovery credited |
| `c-repair-original-gates.yml` / `original-gates` | os=ubuntu-latest, gate=bootstrap | 0 | retain expressly mandatory original native/cache acceptance; no separate discovery credit; #976, #1252, #1298 |
| `c-repair-original-gates.yml` / `original-gates` | os=ubuntu-latest, gate=cache | 0 | retain expressly mandatory original native/cache acceptance; no separate discovery credit; #976, #1252, #1298 |
| `c-repair-original-gates.yml` / `original-gates` | os=xcode-27, gate=bootstrap | 1 | retain productive and mandatory native deadline leg; #1298, run47976547797 (recurrence, not another discovery) |
| `c-repair-original-gates.yml` / `original-gates` | os=xcode-27, gate=cache | 0 | retain expressly mandatory original native/cache acceptance; no separate discovery credit; #976, #1252, #1298 |
| `ci-capture-compiler-qualification.yml` / `capture` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `ci-image-graph-qualification.yml` / `image` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `ci-image-graph-qualification.yml` / `consumer` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `ci.yml` / `fast-gate` | one declared runner/profile | 0 | remove duplicate compilation; preserve change routing; no documented discovery credited |
| `ci.yml` / `build-and-test-skipped` | os=ubuntu-latest, arch=x64 | 0 | retain nonexecuting alias; no documented discovery credited |
| `ci.yml` / `build-and-test-skipped` | os=ubuntu-24.04-arm, arch=arm64 | 0 | remove alias of retired matrix leg; no documented discovery credited |
| `ci.yml` / `build-and-test-skipped` | os=macos-14, runner=macos-15, arch=arm64 | 0 | remove alias of retired matrix leg; no documented discovery credited |
| `ci.yml` / `build-and-test` | os=ubuntu-latest, arch=x64 | 1 | retain productive leg; #982 |
| `ci.yml` / `build-and-test` | os=ubuntu-24.04-arm, arch=arm64, allow_failure=true | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `build-and-test` | os=macos-14, runner=macos-15, arch=arm64 | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `examples` | os=ubuntu-latest, arch=x64 | 1 | retain productive leg; PR#241 |
| `ci.yml` / `examples` | os=macos-14, runner=macos-15, arch=arm64 | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `docs` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `api-docs` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `instrumented-image` | one declared runner/profile | 0 | retain construction dependency; remove separate proposed gate; no documented discovery credited |
| `ci.yml` / `sanitizers-stage1` | one declared runner/profile | 0 | retain construction dependency; remove separate proposed gate; no documented discovery credited |
| `ci.yml` / `sanitizers` | one declared runner/profile | 1 | retain productive leg; #185 |
| `ci.yml` / `coverage-bootstrap` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `coverage` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `performance` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `concurrency` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `lint` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `ci.yml` / `bench` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `combined-fast-budget.yml` / `combined-budget` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `combined-private-reads.yml` / `names` | os=ubuntu-latest, compiler=gcc, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `combined-private-reads.yml` / `names` | os=ubuntu-latest, compiler=gcc, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `combined-private-reads.yml` / `names` | os=ubuntu-latest, compiler=clang, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `combined-private-reads.yml` / `names` | os=ubuntu-latest, compiler=clang, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `combined-private-reads.yml` / `names` | os=xcode-27, compiler=cc, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `combined-private-reads.yml` / `names` | os=xcode-27, compiler=llvm, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compiler-profile-audit.yml` / `profile-measurement` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compiler-profile-audit.yml` / `profile-measurement` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compiler-profile-audit.yml` / `binding-behavior` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compiler-profile-audit.yml` / `binding-behavior` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compound-list-audit.yml` / `audit` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compound-list-fixes.yml` / `checked-dispatch` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `compound-list-fixes.yml` / `checked-dispatch` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-current-shadow-cleanup.yml` / `cleanup` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-kernel-exit-controls.yml` / `controls` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-kernel-exit.yml` / `observe` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-shadow-cleanup.yml` / `lifecycle` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-shadow-lifecycle.yml` / `lifecycle` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-source-comparison.yml` / `compare` | worker=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cseed-source-comparison.yml` / `compare` | worker=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cstr-substring-bounds.yml` / `bounds` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `cstr-substring-bounds.yml` / `bounds` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `current-emitter-cpu.yml` / `observe` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `current-packed-stage2.yml` / `selfhosted` | driver=raw, os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `current-packed-stage2.yml` / `selfhosted` | driver=raw, os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `current-packed-stage2.yml` / `selfhosted` | driver=native, os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `current-packed-stage2.yml` / `selfhosted` | driver=native, os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `darwin-link-input-diagnostic.yml` / `exact-link-inputs` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `factory-verdict-controls.yml` / `metadata-controls` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `file-runtime-profile-audit.yml` / `file-runtime` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `file-runtime-profile-audit.yml` / `file-runtime` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `fresh-record-arguments.yml` / `arguments` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `fresh-record-arguments.yml` / `arguments` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `fresh-shadow-cpu-profile.yml` / `controls` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `fresh-shadow-cpu-profile.yml` / `diagnostic` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `junit-route-audit.yml` / `original-corpus` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `junit-seed-aot.yml` / `original237` | os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `junit-seed-aot.yml` / `original237` | os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `litai-adoption-custody.yml` / `source-custody` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `map-prefix-cleanup-diagnostic.yml` / `diagnostic` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `map-prefix-shadow-diagnostic.yml` / `diagnostic` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `map-scalar-runtime.yml` / `scalar-runtime` | os=ubuntu-latest, compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `map-scalar-runtime.yml` / `scalar-runtime` | os=ubuntu-latest, compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `map-scalar-runtime.yml` / `scalar-runtime` | os=macos-15, compiler=cc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `merge-policy-audit.yml` / `controls` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `original-map-pair.yml` / `original-map-pair` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `packed-record-copy.yml` / `storage` | compiler=gcc, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `packed-record-copy.yml` / `storage` | compiler=gcc, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `packed-record-copy.yml` / `storage` | compiler=clang, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `packed-record-copy.yml` / `storage` | compiler=clang, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-caller-stage2.yml` / `selfhosted` | driver=raw, os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-caller-stage2.yml` / `selfhosted` | driver=raw, os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-caller-stage2.yml` / `selfhosted` | driver=native, os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-caller-stage2.yml` / `selfhosted` | driver=native, os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-ownership.yml` / `parser` | os=ubuntu-24.04, compiler=gcc, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-ownership.yml` / `parser` | os=ubuntu-24.04, compiler=clang, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-ownership.yml` / `parser` | os=ubuntu-24.04, compiler=gcc, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-ownership.yml` / `parser` | os=ubuntu-24.04, compiler=clang, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `parser-ownership.yml` / `parser` | os=xcode-27, compiler=cc, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `proofs.yml` / `proofs` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `proofs.yml` / `implementation-bridge` | one declared runner/profile | 0 | remove zero-discovery leg; no documented discovery credited |
| `qualification-storage.yml` / `recovery` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `record-map-heap-controls.yml` / `controls` | os=ubuntu-latest, compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `record-map-heap-controls.yml` / `controls` | os=ubuntu-latest, compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `record-map-heap-controls.yml` / `controls` | os=xcode-27, compiler=cc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `release-publication.yml` / `publication` | os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `release-publication.yml` / `publication` | os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-changes` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=ubuntu-latest, corpus=retirement | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=ubuntu-latest, corpus=compiler-contracts | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=ubuntu-latest, corpus=contract-effects | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=ubuntu-latest, corpus=record-maps | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=xcode-27, corpus=retirement | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=xcode-27, corpus=compiler-contracts | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=xcode-27, corpus=contract-effects | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `qualification-documentation` | os=xcode-27, corpus=record-maps | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `retirement-qualification.yml` / `retirement` | os=ubuntu-latest, corpus=retirement | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049 |
| `retirement-qualification.yml` / `retirement` | os=ubuntu-latest, corpus=compiler-contracts | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049 |
| `retirement-qualification.yml` / `retirement` | os=ubuntu-latest, corpus=contract-effects | 1 | retain productive and mandatory native leg; #1057 |
| `retirement-qualification.yml` / `retirement` | os=ubuntu-latest, corpus=record-maps | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049 |
| `retirement-qualification.yml` / `retirement` | os=xcode-27, corpus=retirement | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049, #980 (unresolved refusal, not proved product cause) |
| `retirement-qualification.yml` / `retirement` | os=xcode-27, corpus=compiler-contracts | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049 |
| `retirement-qualification.yml` / `retirement` | os=xcode-27, corpus=contract-effects | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049 |
| `retirement-qualification.yml` / `retirement` | os=xcode-27, corpus=record-maps | 0 | retain expressly mandatory original native product acceptance; no discovery credit; #976, #1049 |
| `scalar-map-aot.yml` / `scalar-map-aot` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `scalar-map-aot.yml` / `scalar-map-aot` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `scalar-map-aot.yml` / `retained-map-key` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `scalar-map-aot.yml` / `retained-map-key` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `selfhosted-compound-candidate.yml` / `selfhosted` | driver=raw | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `selfhosted-compound-candidate.yml` / `selfhosted` | driver=native | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `selfhosted-compound-stage2.yml` / `selfhosted` | driver=raw, os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `selfhosted-compound-stage2.yml` / `selfhosted` | driver=raw, os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `selfhosted-compound-stage2.yml` / `selfhosted` | driver=native, os=ubuntu-latest | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `selfhosted-compound-stage2.yml` / `selfhosted` | driver=native, os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shadow-call-arguments.yml` / `shadow-call-arguments` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shadow-call-arguments.yml` / `shadow-call-arguments` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shadow-completion-diagnostic.yml` / `storage` | compiler=gcc, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shadow-completion-diagnostic.yml` / `storage` | compiler=gcc, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shadow-completion-diagnostic.yml` / `storage` | compiler=clang, profile=normal | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shadow-completion-diagnostic.yml` / `storage` | compiler=clang, profile=san | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `shape-flow-hosted-arm.yml` / `original-arm` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-array-bounds.yml` / `source-array-bounds` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-array-bounds.yml` / `source-array-bounds` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `linux-capture` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `selected-tools` | os=xcode-27 | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `fixed-assembler` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `fixed-capture` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `fixed-userguide` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `fixed-gcc-reuse` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `fixed-clang-capture` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `source-capture-toolchain-diagnostic.yml` / `capture-pair-profile` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `stage2-emitter-diagnostic.yml` / `observe` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `string-builtin-operands.yml` / `string-builtin-operands` | compiler=cc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `string-builtin-operands.yml` / `string-builtin-operands` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `string-builtin-operands.yml` / `string-builtin-operands` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `unit-prerequisite-recovery.yml` / `shadow-call-arguments` | compiler=gcc | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `unit-prerequisite-recovery.yml` / `shadow-call-arguments` | compiler=clang | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
| `userguide_pages.yml` / `build` | one declared runner/profile | 0 | publication or prerequisite, not a release acceptance gate; no documented discovery credited |
| `userguide_pages.yml` / `deploy` | one declared runner/profile | 0 | publication or prerequisite, not a release acceptance gate; no documented discovery credited |
| `wasmtime-execution-audit.yml` / `generated-programs` | one declared runner/profile | 0 | scoped regression/diagnostic/orchestration, not an additional global release gate; no documented discovery credited |
