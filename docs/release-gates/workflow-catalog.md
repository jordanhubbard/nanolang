# My complete workflow catalog

I record jobs and possible OS/compiler/profile legs separately. [My matrix-leg decisions](matrix-leg-decisions.md) apply my owner's explicit per-leg value rule; family labels in this structural catalog do not transfer discovery credit between legs. These are structural counts, not executed checks or independent bug discoveries. My JSON inventory retains every trigger, condition, dependency, command, permission, matrix and workflow environment. Dynamic expressions retain their source and use the union of their literal alternatives. User-supplied arbitrary matrix values are not additional static legs.

| Workflow | Job definitions | Declared possible legs | Disposition |
|---|---:|---:|---|
| `backend-matrix.yml` | 1 | 3 | remove zero-discovery automatic gate |
| `c-repair-original-gates.yml` | 1 | 4 | retain productive original deadline/native acceptance |
| `ci-capture-compiler-qualification.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `ci-image-graph-qualification.yml` | 2 | 2 | scoped regression or diagnostic; no global release gate |
| `ci.yml` | 15 | 20 | replace duplicate QA with change classifier; mutually exclusive documentation alias; retain productive validation; remove zero-discovery gate; retained validation prerequisite |
| `combined-fast-budget.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `combined-private-reads.yml` | 1 | 6 | scoped regression or diagnostic; no global release gate |
| `compiler-profile-audit.yml` | 2 | 4 | scoped regression or diagnostic; no global release gate |
| `compound-list-audit.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `compound-list-fixes.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `cseed-current-shadow-cleanup.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `cseed-kernel-exit-controls.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `cseed-kernel-exit.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `cseed-shadow-cleanup.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `cseed-shadow-lifecycle.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `cseed-source-comparison.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `cstr-substring-bounds.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `current-emitter-cpu.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `current-packed-stage2.yml` | 1 | 4 | scoped regression or diagnostic; no global release gate |
| `darwin-link-input-diagnostic.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `factory-verdict-controls.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `file-runtime-profile-audit.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `fresh-record-arguments.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `fresh-shadow-cpu-profile.yml` | 2 | 2 | scoped regression or diagnostic; no global release gate |
| `junit-route-audit.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `junit-seed-aot.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `litai-adoption-custody.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `map-prefix-cleanup-diagnostic.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `map-prefix-shadow-diagnostic.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `map-scalar-runtime.yml` | 1 | 3 | scoped regression or diagnostic; no global release gate |
| `merge-policy-audit.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `original-map-pair.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `packed-record-copy.yml` | 1 | 4 | scoped regression or diagnostic; no global release gate |
| `parser-caller-stage2.yml` | 1 | 4 | scoped regression or diagnostic; no global release gate |
| `parser-ownership.yml` | 1 | 5 | scoped regression or diagnostic; no global release gate |
| `proofs.yml` | 2 | 2 | remove zero-discovery automatic gate |
| `qualification-storage.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `record-map-heap-controls.yml` | 1 | 3 | scoped regression or diagnostic; no global release gate |
| `release-publication.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `retirement-qualification.yml` | 3 | 17 | orchestration or nonexecuting alias; preserve required native product acceptance |
| `scalar-map-aot.yml` | 2 | 4 | scoped regression or diagnostic; no global release gate |
| `selfhosted-compound-candidate.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `selfhosted-compound-stage2.yml` | 1 | 4 | scoped regression or diagnostic; no global release gate |
| `shadow-call-arguments.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `shadow-completion-diagnostic.yml` | 1 | 4 | scoped regression or diagnostic; no global release gate |
| `shape-flow-hosted-arm.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `source-array-bounds.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `source-capture-toolchain-diagnostic.yml` | 8 | 8 | scoped regression or diagnostic; no global release gate |
| `stage2-emitter-diagnostic.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |
| `string-builtin-operands.yml` | 1 | 3 | scoped regression or diagnostic; no global release gate |
| `unit-prerequisite-recovery.yml` | 1 | 2 | scoped regression or diagnostic; no global release gate |
| `userguide_pages.yml` | 2 | 2 | publication or publication prerequisite; no merge gate |
| `wasmtime-execution-audit.yml` | 1 | 1 | scoped regression or diagnostic; no global release gate |

## My individual jobs

| Workflow / job | Expanded legs | Check name |
|---|---:|---|
| `backend-matrix.yml` / `backend-matrix` | 3 | Compile tests (${{ matrix.backend }}) |
| `c-repair-original-gates.yml` / `original-gates` | 4 | C repair original gates (${{ matrix.os }}, ${{ matrix.gate }}) |
| `ci-capture-compiler-qualification.yml` / `capture` | 1 | capture |
| `ci-image-graph-qualification.yml` / `image` | 1 | image |
| `ci-image-graph-qualification.yml` / `consumer` | 1 | consumer |
| `ci.yml` / `fast-gate` | 1 | Fast gate (GCC and clang) |
| `ci.yml` / `build-and-test-skipped` | 3 | Build and Test (${{ matrix.os }}, ${{ matrix.arch &#124;&#124; 'x64' }}) |
| `ci.yml` / `build-and-test` | 3 | Build and Test (${{ matrix.os }}, ${{ matrix.arch &#124;&#124; 'x64' }}) |
| `ci.yml` / `examples` | 2 | Strict examples (${{ matrix.arch }}) |
| `ci.yml` / `docs` | 1 | Docs (link check) |
| `ci.yml` / `api-docs` | 1 | API Docs (nanodoc) |
| `ci.yml` / `instrumented-image` | 1 | Immutable instrumented toolchain |
| `ci.yml` / `sanitizers-stage1` | 1 | Memory Sanitizers Stage 1 |
| `ci.yml` / `sanitizers` | 1 | Memory Sanitizers |
| `ci.yml` / `coverage-bootstrap` | 1 | Coverage compiler generations |
| `ci.yml` / `coverage` | 1 | Code Coverage |
| `ci.yml` / `performance` | 1 | Performance Benchmarks |
| `ci.yml` / `concurrency` | 1 | Concurrency (clang + libdispatch) |
| `ci.yml` / `lint` | 1 | Code Quality |
| `ci.yml` / `bench` | 1 | Benchmark measurement check |
| `combined-fast-budget.yml` / `combined-budget` | 1 | Combined fast gate and profile budget |
| `combined-private-reads.yml` / `names` | 6 | My combined records (${{ matrix.os }}, ${{ matrix.compiler }}, ${{ matrix.profile }}) |
| `compiler-profile-audit.yml` / `profile-measurement` | 2 | Compiler profile measurement (${{ matrix.compiler }}) |
| `compiler-profile-audit.yml` / `binding-behavior` | 2 | Binding profile behavior (${{ matrix.compiler }}) |
| `compound-list-audit.yml` / `audit` | 1 | My compound-list diagnostic outcomes |
| `compound-list-fixes.yml` / `checked-dispatch` | 2 | List dispatch (${{ matrix.compiler }}) |
| `cseed-current-shadow-cleanup.yml` / `cleanup` | 1 | Current final-only cleanup (xcode-27) |
| `cseed-kernel-exit-controls.yml` / `controls` | 1 | Native lifecycle and full retained kernel replay |
| `cseed-kernel-exit.yml` / `observe` | 1 | One original GCC factory with kernel exit observation |
| `cseed-shadow-cleanup.yml` / `lifecycle` | 1 | C seed cleanup observation (xcode-27) |
| `cseed-shadow-lifecycle.yml` / `lifecycle` | 1 | C seed lifecycle observation (xcode-27) |
| `cseed-source-comparison.yml` / `compare` | 2 | Diagnostic only (${{ matrix.worker }}) |
| `cstr-substring-bounds.yml` / `bounds` | 2 | Signed C-string bounds (${{ matrix.compiler }}) |
| `current-emitter-cpu.yml` / `observe` | 1 | My exact retained Darwin C seed at original limits |
| `current-packed-stage2.yml` / `selfhosted` | 4 | My genuine Stage2 compound routes (${{ matrix.os }}, ${{ matrix.driver }}) |
| `darwin-link-input-diagnostic.yml` / `exact-link-inputs` | 1 | exact-link-inputs |
| `factory-verdict-controls.yml` / `metadata-controls` | 1 | My saved factory verdict controls (no native qualification) |
| `file-runtime-profile-audit.yml` / `file-runtime` | 2 | File plan and private VM profiles (${{ matrix.compiler }}) |
| `fresh-record-arguments.yml` / `arguments` | 2 | Fresh record arguments (${{ matrix.compiler }}) |
| `fresh-shadow-cpu-profile.yml` / `controls` | 1 | My normal and strict leak-enabled census accounting controls |
| `fresh-shadow-cpu-profile.yml` / `diagnostic` | 1 | My instrumented Darwin allocation census (qualification=false) |
| `junit-route-audit.yml` / `original-corpus` | 1 | Fresh compiler parity and complete original JUnit routes |
| `junit-seed-aot.yml` / `original237` | 2 | Original237 native corpus (${{ matrix.os }}) |
| `litai-adoption-custody.yml` / `source-custody` | 1 | Original source custody (metadata only) |
| `map-prefix-cleanup-diagnostic.yml` / `diagnostic` | 1 | My Linux final-only cleanup60 diagnostic (qualification=false) |
| `map-prefix-shadow-diagnostic.yml` / `diagnostic` | 1 | My Linux map-prefix shadow60 diagnostic (qualification=false) |
| `map-scalar-runtime.yml` / `scalar-runtime` | 3 | Map runtime (${{ matrix.os }}, ${{ matrix.compiler }}) |
| `merge-policy-audit.yml` / `controls` | 1 | Real Git classification and additive merge-policy controls |
| `original-map-pair.yml` / `original-map-pair` | 1 | Original paired five routes (GCC, retained Stage2) |
| `packed-record-copy.yml` / `storage` | 4 | My packed record copies (${{ matrix.compiler }}, ${{ matrix.profile }}) |
| `parser-caller-stage2.yml` / `selfhosted` | 4 | My genuine Stage2 compound routes (${{ matrix.os }}, ${{ matrix.driver }}) |
| `parser-ownership.yml` / `parser` | 5 | Parser ownership (${{ matrix.os }}, ${{ matrix.compiler }}, ${{ matrix.profile }}) |
| `proofs.yml` / `proofs` | 1 | NanoCore proof gate |
| `proofs.yml` / `implementation-bridge` | 1 | NanoCore implementation bridge |
| `qualification-storage.yml` / `recovery` | 1 | recovery |
| `record-map-heap-controls.yml` / `controls` | 3 | My original VM and fixture controls (${{ matrix.os }}, ${{ matrix.compiler }}) |
| `release-publication.yml` / `publication` | 2 | Publication controls (${{ matrix.os }}) |
| `retirement-qualification.yml` / `qualification-changes` | 1 | Qualification change classification |
| `retirement-qualification.yml` / `qualification-documentation` | 8 | Qualification (${{ matrix.corpus }}, ${{ matrix.os }}) |
| `retirement-qualification.yml` / `retirement` | 8 | Qualification (${{ matrix.corpus }}, ${{ matrix.os }}) |
| `scalar-map-aot.yml` / `scalar-map-aot` | 2 | Scalar map VM and C AOT (${{ matrix.compiler }}) |
| `scalar-map-aot.yml` / `retained-map-key` | 2 | Retained late map key (${{ matrix.compiler }}) |
| `selfhosted-compound-candidate.yml` / `selfhosted` | 2 | My fresh self-hosted compound routes (${{ matrix.driver }}) |
| `selfhosted-compound-stage2.yml` / `selfhosted` | 4 | My genuine Stage2 compound routes (${{ matrix.os }}, ${{ matrix.driver }}) |
| `shadow-call-arguments.yml` / `shadow-call-arguments` | 2 | Instrumented shadow calls (${{ matrix.compiler }}) |
| `shadow-completion-diagnostic.yml` / `storage` | 4 | My record-name copies (${{ matrix.compiler }}, ${{ matrix.profile }}) |
| `shape-flow-hosted-arm.yml` / `original-arm` | 1 | Original ARM17 native36 emitter12 consumer20 |
| `source-array-bounds.yml` / `source-array-bounds` | 2 | Source array bounds (${{ matrix.compiler }}) |
| `source-capture-toolchain-diagnostic.yml` / `linux-capture` | 1 | linux-capture |
| `source-capture-toolchain-diagnostic.yml` / `selected-tools` | 1 | selected-tools |
| `source-capture-toolchain-diagnostic.yml` / `fixed-assembler` | 1 | fixed-assembler |
| `source-capture-toolchain-diagnostic.yml` / `fixed-capture` | 1 | fixed-capture |
| `source-capture-toolchain-diagnostic.yml` / `fixed-userguide` | 1 | fixed-userguide |
| `source-capture-toolchain-diagnostic.yml` / `fixed-gcc-reuse` | 1 | fixed-gcc-reuse |
| `source-capture-toolchain-diagnostic.yml` / `fixed-clang-capture` | 1 | fixed-clang-capture |
| `source-capture-toolchain-diagnostic.yml` / `capture-pair-profile` | 1 | capture-pair-profile |
| `stage2-emitter-diagnostic.yml` / `observe` | 1 | observe |
| `string-builtin-operands.yml` / `string-builtin-operands` | 3 | Seed string operands, VM and C AOT (${{ matrix.compiler }}) |
| `unit-prerequisite-recovery.yml` / `shadow-call-arguments` | 2 | Instrumented shadow calls (${{ matrix.compiler }}) |
| `userguide_pages.yml` / `build` | 1 | build |
| `userguide_pages.yml` / `deploy` | 1 | deploy |
| `wasmtime-execution-audit.yml` / `generated-programs` | 1 | Wasmtime generated-program dependency qualification |
