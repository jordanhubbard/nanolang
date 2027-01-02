Auto packing the repository in background for optimum performance.
See "git help gc" for manual housekeeping.
# Changelog

I record notable changes here using [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

Release target: `v5.2.0`. I preserve `v5.1.0` and `v5.0.0` as published history.
[docs/RELEASE_5.2.md](docs/RELEASE_5.2.md) is the long form of these notes and
[docs/PLATFORMS.md](docs/PLATFORMS.md) is the platform compatibility matrix.

**Scope of this release.** v5.2.0 hardens 5.1.0. It fixes shipped language and
runtime defects, enforces a three-platform release matrix, and gates the tag on
the pinned literate-ai 1.5.2 SDLC cycle and the `make examples` qualification.
It does not claim the 20 primary 5.2 ownership, metadata and File/Socket
commitments approved under #1278 (delivery milestones M2–M4); they remain open.

### Added
- Required release platforms linux-amd64 (`ubuntu-24.04`), macos-arm64
  (`xcode-27`) and windows-arm64 (`windows-11-arm`), declared in
  `vteam.project.json`. `release-platform-matrix.yml` and
  `scripts/release_platform_gate.py` refuse partial-platform promotion
  (#1684); `make test-release-platform-gate`.
- Native PE ARM64 tools and the FFI runtime DLL in a checksummed Windows ZIP
  built with MSYS2 CLANGARM64 (#1685).
- literate-ai 1.5.2 as the pinned build and SDLC driver (#1687). The wheel,
  sha256 and commit are pinned in `tools/litai/pin.json`. The adoption is
  native (`litai/`). `scripts/litai_sdlc.py` runs authority → build → test →
  qualify → package → receipt. Make targets: `make litai-bootstrap`,
  `litai-authority`, `litai-sdlc`, `litai-sdlc-verify`, `test-litai-sdlc`.
  `litai-sdlc.yml` runs the cycle on all three required platforms and verifies
  the receipts together.
- `make examples` as a pre-release qualification gate (#1680):
  `pre-release-examples.yml` runs it on Linux x64, Linux ARM64, macOS ARM64 and
  Windows ARM64. I classify failures as build, test or infrastructure and
  require a passing aggregate receipt for the commit I tag (#1750).
- Linux `.deb` packaging: `make deb` and `make deb-smoke`.
- Daily Full Suite in twelve unit shards, one parallel job for the rest of
  `make test`, and one aggregate verdict (`full-suite.yml`, #1378). I also
  shard instrumented `test-units` (#1383).
- New examples for 5.2.0 (#1688): ownership and borrows, records and unions, a
  NanoISA tour in which native, `nano_vm` and `nvm2c` agree, NSI File and Socket
  services, a scripted REPL session and an example-local native FFI module.
  `make test-examples-index` keeps the example index and the user guide aligned.
- `src_nano/nvm2c/c_literals.nano`: my first C-emission leaf written in
  NanoLang. It produces the same bytes as `nvm2c` (#1142).
- `make docs-site-check`: `mkdocs build --strict` of `docs/` with a pinned
  toolchain (`tools/docs/requirements.txt`) and a link hook
  (`scripts/mkdocs_repo_links.py`). The `docs-site.yml` workflow runs it.
- Model-to-machine integer correspondence (#1286) and the F1 production-bridge
  model with its artifact checker (#1287) in the formal development.

### Changed
- `scripts/release.sh` gates on `make test-quick` and waits for the release
  PR's required checks (#1380). Use `RELEASE_TEST_TARGET=test` for the full suite.
- My release script stages the C version header, root package metadata, and
  every literate-ai version mirror declared in `tools/litai/pin.json`. It checks
  the landed versions against the release before tagging (#1694).
- Hosted Linux qualification and user-guide legs run on `ubuntu-24.04`
  because stock GNU as 2.46 is still refused (#1376, #1382, #1157).
- Per-PR `Strict examples (x64)` runs only `make test-examples-regressions`;
  the full `make examples` moved to pre-release qualification (#1680).
- I retired the never-built MAC-ledger demos and the duplicate
  `advanced/unsafe_demo.nano` (#1688).
- Contributor, user-guide and platform documentation describe the 5.2.0
  platform matrix, the literate-ai 1.5.2 SDLC cycle and the pre-release gates.

### Fixed
- Nominal record identity: I refuse a distinct, same-shaped record at declared
  returns (#1153), direct and qualified call arguments (#1146),
  `array_set`/`array_push` receivers (#1179), and a distinct named opaque
  handle at a record field (#1197), before publishing output.
- C interpreter: callee globals resolve by checked declaration (#1147). I release
  binding metadata (#1139), scalar callables (#1140), effect metadata (#1149),
  static-array argument temporaries (#1266) and constructor-owned HashMaps
  (#1295). Generic list stores keep literal array temporaries (#1649), and
  typed-list record roots survive binding replacement (#1211).
- REPL: `:reload` checks live signatures and cross-references (#1205), withdraws
  rejected declarations and imports (#1227) and keeps nominal annotations on
  live bindings (#1228).
- Native C and `nvm2c`: INT/U8 joins through integer-array writes (#1148), U8/INT
  promotion in source NanoISA (#1105), tagged array-read record fields (#1154,
  #1256), non-scalar `CAST_STRING` results (#1193), null opaque carriers (#1194),
  `std/regex` builtin ABI (#1187), C-keyword locals (#1254), complete and
  owner-distinct module record-list C helpers (#1248) and NanoVirt emission parameter scope (#1183).
- Pure toolchain: nonfunction lexical-binding calls are refused (#1184), public
  re-exports are forwarded (#1199), explicit root-module facts are retained
  (#1188), and the self-hosted closure stays within its import budget (#1363).
- Runtime and libraries: bounded `http_server` request parsing and a gated
  `/api/execute` (#1367, #1366); regex `replace_all` bounds (#1189);
  StringBuilder handle checks (#1192); C-string substring clamp (#1306);
  hash-cache record refusal (#1252); GC shutdown traversal (#1365); UTF-8 JSON
  diagnostics (#1374); a spurious E0036 for borrow arguments in emitted C (#1688).
- Toolchain capture: response-file grammar follows the selected driver (#1158),
  capture failures name the refused assembler (#1171), and module builds keep a
  module's own C headers (#1181).
- `bin/nano` tracing options and automatic shadows are restored (#1209).
- My C seed preserves control flow when a guarded match arm returns (#1689).
  It preserves union tags and payloads in array literals and iteration (#1690).
  Native record and union arrays support elements wider than 255 bytes (#1727).
- Both source producers lower bounded acyclic borrow calls for NanoVM and
  `nvm2c` (#1691).
- My Nano Emacs evaluator keeps its C and NanoLang command constants
  distinct at the module boundary (#1682).
- Broken links in the specification, debugging and namespace guides, and an
  evidence link to a receipt that is now only in history.

### Qualification and remaining work

I now build natively on Windows 11 ARM64 with MSYS2 CLANGARM64. In
[run 50579559463](https://github.com/jordanhubbard/nanolang/actions/runs/50579559463),
at `e28a75528620213aba668d171bdc30faf01f3d54`, I passed all 262 Windows suite runs
and ran my tools from the extracted, checksummed ZIP. Windows ARM64 stays
required, and I require fresh evidence from every required platform at the
commit I promote.

In [examples run 50579559110](https://github.com/jordanhubbard/nanolang/actions/runs/50579559110)
at the same commit I built 194 examples per leg with zero failures on the
then-current Linux x64, Linux ARM64 and macOS ARM64 matrix. I still need a
passing four-leg examples receipt that includes Windows ARM64 (#1750).

- I still need to qualify Windows ARM64 isolated FFI, my VM daemon and service
  shadows (#1716). I document my Linux build on Windows through WSL2 in
  [the platform matrix](docs/PLATFORMS.md#windows-on-arm64).
- The 20 primary 5.2 commitments (#1278: M2 ownership and lifetime, M3
  metadata and reconstruction, M4 File/Result and Socket) are open.
- I track hosted Full Suite qualification separately under #1378.
- I promoted [v5.1.0](https://github.com/jordanhubbard/nanolang/releases/tag/v5.1.0)
  to Production (#1630).

## [5.1.0] - 2026-12-11

### Added
- prepare copied non-admitting mixed execution plans
- define exact raw VM byte conversion
- retain counted File declarations in both source parsers
- prepare distinct every-target File startup plan
- prepare explicit granted cyclic File VM and native routes
- describe private ordinary array authority through shared ownership reader
- add private Wasm read-text thunk and real embedding hosts
- add private structural decoding for array-bearing record DAGs
- add private matched cyclic File VM and native dispatch
- compose every indirect File target with private ownership checks
- add private read-text host and borrowed managed-copy wrapper
- add private cyclic File carrier witnesses and finite fuel
- prepare copied cyclic File hosted facts without admission
- prepare opaque File host grants and shared C11 gate
- lower private checked File plans to native C control flow
- add macro-gated private File VM execution adapter
- implement typed SDL text input editing
- reconstruct exact U8 scalar transport
- stage private File frame transfers in the counted arena
- stage private File runtime carriers and terminal cleanup
- prepare private serialized File startup and storage facts
- lower exact owner-array mutation and length in both producers
- add private acyclic File body transfer query
- prepare private non-certifying File CODE and DAG plans
- prepare exact owned FLOAT array lowering
- delegate owner array public boundaries to fresh authority
- define exact owner array selection and admission boundary
- privately compose owner array lifetime authority
- privately summarize owner array field origins
- privately describe pending owned array layouts
- add private bounded CUDA buffer ownership adapter
- activate checked standalone mixed Samples execution
- prepare unselected mixed VM and native runtime paths
- add private checked local Socket lifecycle
- add private local-file ownership and checked stream transitions
- add private checked capability retirement and generation guard
- lower retained string fields in paired owned source producers
- privately compose mixed shape with independent owner state
- retain string fields in bounded owned value graphs
- stage exact inline child owners before packing
- analyze closed mixed FLOAT origins without admission
- admit exact collected nested owner helper results
- validate bounded exact nested owned result descriptors
- preserve float locals and unsafe owner lexical scopes
- describe mixed layout identities without admission
- admit exact owned operand-stack float instructions
- retain transitive scalar wrapper ownership in source lowering
- add private managed record module adapters and roots
- retain acyclic forward ordinary record authority
- analyze ordinary record field origins without admission
- lower bounded value blocks with typed statements
- reconstruct typed binary64 arithmetic with shared policy
- transfer exact helper results before publication
- inspect exact owned and void result descriptors
- apply canonical scalar arithmetic to VM native and LLVM routes
- add shared strict binary64 arithmetic policy helpers
- reconstruct exact typed float negation
- reconstruct exact typed float comparisons
- reconstruct exact float constants and bit transport
- add exact binary64 bit transport across scalar backends
- reconstruct exact scalar generic comparisons
- transport exact integer and boolean ROT3 natively
- reconstruct immutable scalar ROT3 order
- reconstruct generic arithmetic on exact integers
- reconstruct exact signed and unsigned wide products
- lower exact owned-source range loops in both producers
- reconstruct exact scalar casts and eager logic
- mirror owned loop transfers in selfhost producer
- lower exact owned-source loop transfer edges
- lower portable native integer result pairs
- retain explicit generic union constructor syntax
- reconstruct exact unsigned ordering with boolean results
- reconstruct exact typed integer bit patterns
- reconstruct typed shifts with portable masked-count helpers
- reconstruct guarded signed integer division and remainder
- emit total typed I64 multiplication
- preserve total I64 add sub and neg semantics
- lower declared scalar array callbacks
- lower exact scalar union constructors and statement matches
- join explicitly consumed borrowed resource paths
- preserve borrowed scalar return paths and fallthrough
- add non-admitting portable managed-string runtime core
- retain lexical scalar scopes in borrowed control flow
- meet scalar initialization through bounded affine propagation
- lower module-owned literal byte strings to LLVM and Wasm
- lower ownership-preserving borrowed source branches and loops
- lower finite owned trees and exact borrowed source paths
- transport scalar globals and initialization through LLVM
- lower generic numeric arithmetic in LLVM and Wasm
- lower exact multi-parameter borrowed source calls
- share verifier profiles with scalar translators
- retain lexical names in borrowed-source modules
- lower closed source resource borrows to checked NanoISA
- preserve generic scalar comparison semantics in LLVM and Wasm
- preserve unsigned byte scalar transport across backends
- infer supported ordinary local types
- retain guarded reference parameter and local contracts
- add checked reference place identity and overlap queries
- retain concrete ownership through generic selected payloads
- retain signed enum variant metadata in shared parser AST
- verify scalar passive eligibility metadata through v2

### Changed
- record the test-quick release gate and the unfinished full suite
- release: select the test gate with RELEASE_TEST_TARGET and show failure output
- give the prior-order owned fixture resource layouts
- link the compiler-input archive after its dependents in list_free_observer
- state 5.1.0 scope deferral in CHANGELOG and README
- Bind indexed CI images to their runnable config and retain sanitizer probes
- restore the admitted GNU assembler profile for productive checks
- record approved release-gate retirement and verified live settings
- retire matrix legs without documented discoveries
- remove release gates without documented product discoveries
- tests: normalize legitimate producer differences in test-source-borrow-emission (#1062) (#1064)
- Refuse functional array results that differ from the declared type (#1059)
- Integrate 5.1 compiler corrections and qualification coverage (#995)
- tests: own ASan leak policy in the harness; drop per-test detect_leaks=1
- selfhost: declare std/regex host ABI; demote rows 10663/10664; record bootstrap scope
- make coverage report-only; record decision
- Run the evaluator test in test-quick so hosted CI exercises row 10494
- Record the third reproduction of ten of eleven required checks green
- Record hosted CI enforcement of the row 10685 and 10688 invariants
- Run the product-invariants gate in test-quick so hosted CI enforces it
- Record hosted three-platform Stage 1 and Stage 2 byte-identity evidence for row 10686
- Record that ten of eleven required checks are green on a second commit
- Record that Code Coverage now fails only at its threshold (38.1 percent)
- Record the final result at e4ab9d3d0: ten of eleven required checks green
- Record the first fully green hosted Build and Test job at e4ab9d3d0
- Bound the coverage job's test-quick at 1800 seconds per command
- Record the hosted macOS user-guide result with the longer command bound
- Record two hosted ARM jobs that lost runner communication
- Declare the host clock reads in the self-hosted ABI tables
- Bound the user-guide check's legacy build on macOS and record the hosted verdict
- Record the arm64 Linux sanitizer datapoint and its limits under #976
- Record the first all-platform hosted suite pass at b384c4f7b
- Resolve top-level std/ imports in the self-hosted driver
- Lower to_string, cast_string and bool_to_string in the self-hosted codegen
- Teach the self-hosted codegen the str_equals builtin
- Record per-step Linux CI timings and the limits of parallelizing them
- Give the Build and Test job GitHub's 360-minute maximum and record why
- Record the hosted verification of the documentation-only CI skip
- Record the stand-in's hosted behavior on a code push
- Report the required Build and Test names when the long job is skipped
- Record the hosted classification step result under #976
- Skip the long CI jobs for documentation-only pushes
- Bound self-hosted compiles in the extern-declarations test separately
- Make the long CI jobs wait on the fast gate
- Add a fast pre-push gate: strict GCC and clang compiles in seconds
- Demote the LLVM and Wasm translators to optional for 5.1
- Void the write-only locals in generated owned entry code for GCC
- Add the hosted instrumented-seed comparison to the sanitizer profile row
- Record the Darwin instrumented bootstrap profile under #976
- Add a 2026-10-13 addendum to the 5.1 status inventory
- Add a gate that self-hosted C output derives from the emitted NanoISA module
- Add a repeatable gate for native products without a VM and no transpiler source
- Record verifier-profile recheck under #976
- Record evaluator shadow gate retest under #976
- Bound the instrumented emitter compile separately in the component test
- Bound the test-quick bootstrap rebuild like the bootstrap step
- Bound hosted component compiles separately and record sanitizer bootstrap finding
- Stub the websocket archive in the bootstrap relink fixture
- Record hosted coverage bootstrap pass and bootstrap-tools fixture gap under #976
- Fit hosted bootstrap time budgets to measured durations
- Restore the generated nrec_s kind member
- Record GCC recheck of the e3b896e43 CI failures under #976
- Initialize NanoISA translator and owner-origin locals for GCC -Werror
- Record compiler-product gate result: Darwin LSan blocks qualification
- Record Darwin bootstrap checkpoint at 881e49c9c under #976
- Size module shared-link command buffers for long checkout paths
- Record worktree-path bootstrap seed failure under #976
- Reject mismatched generic-union constructor payloads in contextual array effects
- Emit exact array effect contracts from the C source producer
- Retain exact empty array constructor types across effect analysis
- Preserve owner observation lifetime across moves and unpacking
- Analyze exact array values across instructions and effect boundaries
- Track typed array ownership and handler transitions in affine state
- Bind collection locals and function signatures to checked element types
- Retain exact nested array declarations at effect boundaries
- Record paired collection effect gaps and required ownership integration
- Verify global initialization across effect continuations and share native storage
- Separate resumed and lexical-return global transfer relations
- Preserve selected union aliases and remove duplicate foreign dispatch scans
- Implement Nano ownership effect lowering and avoid redundant type normalization
- Lower checked source ownership effects into verified executable NanoISA
- Execute affine effects with owned activation cleanup in VM and native C
- Analyze handler ownership and escaping effects across affine control flow
- Retain exact operation ownership signatures for affine effect verification
- Check self-hosted resource effect flow and preserve record spread ownership
- Track resource effect ownership and preserve array operation declarations
- Reject conflicting effect imports while preserving local shadowing
- Bind imported effects to module ownership and retain native result types
- Preserve effect signatures and union-array payload identity
- Borrow checked callable results during let signature comparison
- Qualify generic metadata and closure fixes through both compiler seeds
- Retain generic bindings and specialize nested callable signatures
- Preserve declared purity and distinct imported function identities
- Reconcile 5.1 headline scope with implementation and qualification evidence
- Retain byte and enum identity in finite native effect scalars
- Preserve tagged scalar arguments and resumptions across native effects
- Propagate ordinary HALT through native callers with cleanup
- Execute effect activations and lexical unwinding in native C
- Require native parity for effect execution and lexical returns
- Preserve complete row annotations across effect signature frontends
- Validate concrete effect signatures and lower void effect returns
- Carry effect handlers through the self-hosted NanoISA frontend
- Retain lexical names for effect handler parameters
- Preserve lexical function identity and recursive captures across NanoISA producers
- Respect legacy binding visibility and discard native body values
- Implement legacy independent binding groups in selfhost compiler
- Retain pattern binding names and settle forward scalar inference
- Preserve captured source names as advisory upvalue metadata
- Preserve nested-function parameter and local names
- Retain aggregate local names and canonical function layouts
- Specialize generic callback choices in every conditional branch
- Retain exact global array storage across checked mutations
- Preserve structural generic identities and order union tuple payloads
- Retain scalar array storage through record aliases and empty constructors
- Lower ordinary aggregate union payloads across self-hosted compiler products
- Validate C frontend value layouts before backend publication
- Validate self-hosted value layouts before native and NanoISA publication
- Reject cyclic native by-value layouts before artifact publication
- Preserve module filename identity in native function symbols
- Preserve module-owned union identity through parsing and both compiler routes
- Retain enum parameter identity and native reduce storage types
- Preserve concrete tuple layouts and imported callable values across compilers
- Preserve concrete generic unions and selected scalar payload provenance
- Preserve functional callback signatures through self-hosted compilation
- Preserve callable union signatures across compiler routes
- Check mixed service grants against the integrated publication contract
- Link native module providers once while retaining private shared support
- Avoid repeated static lookup and string dispatch during interpreted shadows
- Index function declarations to reduce interpreter shadow lookup cost
- Attribute compiler shadow timeout to cumulative suite execution
- Preserve returned callable signatures and foreign headers in compiler builds
- Resolve callable array parameter and invocation dependencies in C AOT
- Infer complete generic callbacks for functional array operations
- Carry callable values through functional array operations
- Admit unreachable callable sites with bounded constant flow
- Preserve callable loop bindings and inferred returned signatures
- Retain callable array values and enforce complete mutation signatures
- Restore checked array extraction from finite variant payloads
- Order native callback declarations with recursive aggregate layouts
- Retain complete native global types and initializer contexts
- Preserve contextual callbacks through aggregate storage and C AOT
- Specialize native generic bodies with complete metadata dependencies
- Infer generic callbacks after ordinary argument constraints
- Retain native contextual callback signatures and typedef dependencies
- Specialize contextual generic callbacks through both NanoISA producers
- Preserve signed string lengths in native C expressions
- Admit rich tuple elements consistently in the self-hosted compiler
- Retain recursive tuple identities through C generic checking and emission
- Preserve canonical enum identities through C checking and emission
- Preserve module-owned enum identities in the self-hosted compiler
- Qualify both structural generic compiler stages with a clean bootstrap
- Prepare enum identity candidate and retain module ownership failures
- Retain generic enum and tuple producer parity failures
- Qualify structural generics through the fresh full compiler seed
- Infer structural generic types across the C NanoISA producer
- Infer structural generic parameters in self-hosted checking and NanoISA emission
- Prepare tested structural type matcher and retain both producer baselines
- Record full compiler seed generic and module-loader qualification
- Retain structural generic inference failure for both-producer implementation
- Keep builtin tail calls out of source generic specialization
- Preserve full generic array identities across C NanoISA checking and emission
- Bound recursive generic specialization before artifact publication
- Bind and emit concrete generic calls in the self-hosted compiler
- Specialize direct generic calls in the C NanoISA producer
- Preserve concrete generic call results and verify integrated globals
- Fix native record name collisions and record callback source paths
- Qualify generated Wasm read allocation failure recovery
- Implement portable byte reads and complete byte builtin producer paths
- Preserve portable imports and complete standalone catalog dependencies
- Connect opt-in portable read calls to LLVM and Wasm execution
- Complete mixed WebSocket source and product permission paths
- Execute mixed WebSocket instances with checked VM and native policies
- Own explicit WebSocket policies in mixed host grants
- Carry mixed WebSocket values with bounded per-instance ownership
- Verify mixed WebSocket flow with distinct timeout and instance obligations
- Retain mixed WebSocket metadata with exact catalog counts
- Connect explicit WebSocket policy to compiler and executable products
- Lower WebSocket source through paired compilers and exact catalog wire
- Check owned WebSocket source contracts in both compiler paths
- Retain complete WebSocket companion contracts for compiler inputs
- Expose explicit WebSocket grants and installed execution providers
- Execute checked WebSocket bytecode in matched VM and native engines
- Execute private WebSocket carrier calls with bounded strings policy and deadlines
- Prepare exact WebSocket wire plans without widening public admission
- Check WebSocket bytecode bodies across branches loops and indirect calls
- Check WebSocket ownership flow with catalog-driven service arguments
- Track WebSocket connection ownership across moves borrows and invocation cleanup
- Share counted WebSocket transport with owned message copies and consuming cleanup
- Validate counted-string WebSocket nominal metadata without enabling execution
- Define the owned WebSocket catalog with counted messages and separate DNS authority
- Install the resolver and enforce DNS deadlines in WebSocket connections
- Bound private DNS resolution with an exec-based worker and validated result protocol
- Distinguish final Make tool hashes from earlier string qualification artifacts
- Carry counted strings through checked service helpers and both execution engines
- Fail closed on capability entropy loss and support exact WebSocket artifact ABI
- Replace unsafe WebSocket framing with checked protocol and owned sockets
- Separate existing CI bootstrap and generation test budgets
- Add explicit hostname resolution and owned socket buffer I/O
- Stub service archives in bootstrap relink fixture
- Retain full Nano File regression and WebSocket migration failures
- Publish mixed service products with fresh per-catalog grants
- Lower mixed service source graphs independently in C and Nano
- Authorize mixed service instances through public grants and installed runtime
- Execute mixed service instances through checked VM and native frames
- Preserve per-instance File and TCP value lifetimes in mixed carrier
- Check mixed service ownership and calls with instance-aware flow engines
- Preserve mixed service instance identity through nominal module transport
- Qualify TCP compiler bootstrap and test both service generations
- Authorize TCP source publication and supervised execution explicitly
- Lower checked TCP source through both compiler implementations
- Expose checked TCP execution through explicit public grants
- Execute checked TCP bytecode through matched VM and native engines
- Carry TCP values through shared runtime ownership and frame protocols
- Retain TCP transport and checked loop and indirect preparation
- Check TCP ownership across decoded acyclic bytecode bodies
- Validate distinct TCP nominal maps through the shared bounded engine
- Check TCP source ownership before admitting wire execution
- Retain File and TCP identities through paired source planning and namespaces
- Carry checked File and TCP inputs through both compiler generations
- Prepare checked TCP documents through the shared bounded binding engine
- Define checked TCP catalog and bridge numeric endpoints to owned values
- Carry TCP owners through affine results and checked borrows
- Own nonblocking TCP connections with explicit completion and cleanup
- Qualify File bootstrap generations and require paired source CI
- Retain bootstrap closure failure and isolate qualification cache
- Carry File callable source through paired compilers and canonical wire output
- Connect checked indirect File execution to public consumers
- Support explicit shared and exclusive indirect File borrows
- Carry callable File arguments and results through checked indirect plans
- Repair GCC carrier fixture and private File disassembly coverage
- Execute checked indirect File calls in matched VM and native adapters
- Align bootstrap and opcode coverage fixtures with File integration
- Add checked indirect File carriers and repair interrupted CI installs
- Run all indirect File query layers as one platform gate
- Integrate File host support and bounded shadows into bootstrap
- Qualify full File driver corpus and retain compiler deadline evidence
- Fix compiler warnings blocking Linux and Darwin CI
- Support shared File loans across both compiler pipelines
- Carry multiple exclusive File borrows through both compilers and runtimes
- Fit cyclic File source validation within its retained-state budget
- Publish independently lowered File programs through the Nano compiler
- Publish checked File programs through the C compiler drivers
- Supervise File shadow suites before compiler publication
- Lower checked File sources independently in Nano and bound native validation costs
- Lower checked File sources through verified VM and native consumers
- Retain independent File ownership transfers through source checking
- Check service bodies independently and retain qualified record call transport
- Include compiler service dependencies in generated wrapper links
- Retain service type identities through both parsed annotation pipelines
- Resolve complete service namespaces before source lowering
- Batch CI lookup and coverage repairs with combined acquisition qualification
- Retain C acquisition qualification and the remaining sanitizer timeout evidence
- Retain immutable companions in the C loader with environment-owned cleanup
- Qualify actual Nano companion acquisition through the full bootstrap
- Retain Nano acquisition tests and bootstrap host closure refusal evidence
- Pin the compiler input artifact in the guarded bootstrap host closure
- Acquire immutable service companions in the Nano compiler driver
- Qualify companion context ABI and owned string cleanup across VM and native AOT
- Expose immutable companion contexts through the typed compiler artifact ABI
- Size bounded CI shadow deadlines from retained execution timings
- Qualify service origins through raw bootstrap and all source drivers
- Retain per-shadow timings and isolated component logs for CI failures
- Retain canonical File service origins in both compiler drivers
- Preserve imported function source context and run C unit gates directly
- Fix qualified imported literals in C-seed shadows and native output
- Add bounded immutable File companion snapshots for source compilation
- Restore complete example compilation and preserve explicit module drivers
- Support metadata callables and owned direct calls across compiler producers
- Retain verified C owned-introspection candidate and refusal controls
- Prepare shared callable regression for both compiler producers
- Retain C metadata callable and declared-source identity candidates
- Retain validated self-hosted metadata callable candidate
- Qualify introspection fixed point and all installed producers
- Record remaining introspection callable and owned-route failures
- Lower source module introspection through self-hosted NanoISA
- Validate introspection declarations before reachability selection
- Expose self-hosted introspection gaps with shared producer checks
- Generate module index before freezing bootstrap inputs
- Retain bootstrap index ordering regression and prepared dependency fix
- Qualify indexed compiler fixed point and installed-stage regressions
- Distinguish current release qualification from historical checkpoints
- Index module bindings without changing owner identity or precedence
- Qualify indexed bindings through native execution and full-source profiling
- Preserve full-source profiling guard failure and corrected harness
- Measure module binding scans and retain indexed lookup candidate
- Retain Linux raw bootstrap timeout evidence for release diagnosis
- Preserve ordinary record identity beside resource ownership
- Preserve tested ordinary record verifier and native candidate
- Trace mixed record product refusals through shared verifier authority
- Record mixed ownership product and sanitizer bootstrap blockers
- Preserve managed imported globals and native product linker flags
- Invoke imported callable globals through their declaring storage
- Resolve qualified global writes through their declaring storage
- Reject conflicting self-hosted global imports while preserving local precedence
- Resolve explicit relative imports from their source directory
- Retain remaining import assignment path and alias conflict failures
- Resolve C-seed public global imports without duplicating storage
- Preserve C-seed module global storage and native function identity
- Resolve self-hosted public global aliases to declaring-module storage
- Qualify public-global parser metadata through bootstrap and regular gates
- Preserve explicit public global declarations in both frontend ASTs
- Retain public imported-global baseline and ordered implementation contract
- Allow bounded coverage dependency downloads without consuming test budget
- Carry imported header integers through both self-hosted compiler stages
- Carry effective linker flags into bootstrap native products
- Parse complete C-header integer literals and retain unsupported-value refusals
- Materialize checked C-header integers after lexical bytecode resolution
- Preserve shadow dependency diagnostics and qualify nested array contexts
- Complete typed SQLite native adapters and repair bootstrap host qualification
- Preserve explicit module functions over imported C header constants
- Qualify legacy emitter retirement with an isolated fixed point (#983)
- Retain bootstrap cache interference and Linux header collision evidence (#982)
- Preserve coverage linking and module compiler fixture selection (#982)
- Freeze extern regression as NanoISA test data and retire legacy emitter (#983)
- Retire obsolete compiler drivers while preserving phase regressions (#983)
- Lower selected-owned unions through the self-hosted producer (#981)
- Use selected sanitizer compiler in native fault-injection tests (#982)
- Honor sanitizer compiler selection and keep collection fixtures warning-clean (#982)
- Lower declared globals through the self-hosted ownership producer (#981)
- Record integrated C ownership and global source qualification (#981)
- Lower checked globals and complete C selected-owner corpus (#981)
- Execute scoped typed globals through VM and native C (#981)
- Analyze global initialization across owned helper calls (#981)
- Declare exact global storage types before owned execution (#981)
- Connect C source resource unions and retain global-state acceptance gap (#981)
- Execute selected resource union ownership through VM and native C (#981)
- Lower native ownership from converged instruction facts (#981)
- Qualify installed array slicing and retire legacy helper harness (#979)
- Track selected union ownership through atomic local transitions (#981)
- Retain exact owned union declarations before executable transfers (#981)
- Retain full scalar-match gate and C-seed ownership refusal (#981)
- Type trimmed strings before array checking and retain both ownership stages (#979, #981)
- Track installed ownership qualification failures in release scope (#981)
- Retain installed match success and ownership lowering failures (#981)
- Preserve array identity and checked literal context through NanoISA (#979)
- Replace legacy match backstop generation with verified NanoISA (#981)
- Lower integer and wildcard match guards with scoped block values (#981)
- Retain full passing parser and fresh bootstrap evidence (#978)
- Record passing snapshot diagnostics and start full qualification (#980)
- Retain snapshot ENOSPC diagnostic and distinct CI terminals (#980)
- Normalize exact and tagged record fields at array writes (#978)
- Preserve native nested array children and byte collection roots (#979)
- Preserve recursive array element context through both frontends (#979)
- Record final byte-array native regression
- Preserve native byte array tags, narrowing and tagged pop (#979)
- Pin byte-array tag and narrowing acceptance before native admission (#979)
- Record final Json native regression evidence
- Preserve Json artifact ownership and opaque null returns (#978)
- Give opaque comparison controls complete executable modules
- Retain exact Json artifact signatures and opaque comparison semantics
- Record terminal integrated list and full snapshot gates
- Record actual schema progression to Json host boundary
- Release managed list roots in both NanoISA producers
- Record fresh installed-stage opaque import qualification
- Retain opaque declarations and literal nulls through canonical compilation
- Record passing integrated byte-array component gate
- Lower byte-array storage and widen self-hosted integer operands
- Retain full parser progress and schema Json lowering blocker
- Preserve checked array literal storage across contextual type checks
- Retain byte-array literal backend mismatch and contextual typing prerequisite
- Trace selected shadows when NanoVM reaches their execution markers
- Retain full parser shadow-trace failure and assembler diagnostic evidence
- Preserve shell expansion in uncaptured compiler flag fragments
- Retain optional popped records and qualify native ownership paths
- Preserve scalar pop absence and retained closure environments
- Lower list removal and retain native pop qualification failures
- Preserve typed root cleanup when cleared locals cannot be observed
- Lower self-hosted list insertion and retain native record cleanup failure
- Retain paired parser failure exposing missing token list insertion
- Translate array slices with copied storage and retained callable environments
- Isolate File parser publisher Make from closed jobserver descriptors
- Use the assembler build target for array slice qualification
- Lower self-hosted array slices and expose remaining native parity gaps
- Record array slice NanoISA parity gaps before legacy retirement
- Record integrated compiler qualification and GitHub tracking activation
- Use GitHub Issues as the project task ledger (#975)
- Record lexical correction bootstrap fixed point and completed unit gates
- Qualify lexical callee correction against C checker and scope gates
- Honor lexical callees and replace legacy environment text tests
- Move File parser fixture emission checks onto NanoISA
- Retain core gate shadow deadline failure at unchanged input
- Execute supported callable roots and retain snapshot recovery evidence
- Exercise retired global names through all installed compiler stages
- Qualify checker retirement with a raw compiler fixed point
- Require source declarations for retired transpiler globals
- Move native shadow acceptance from legacy C emission to NanoISA
- Record complete compiler qualification for shared array writes
- Propagate actual writes through nested shared array handles
- Retain passing compiler-product and assembler recovery qualification
- Keep linker flags in link jobs and qualify the selected Darwin linker
- Retain checked record-array views inside copied compiler records
- Propagate shared record-array write shapes through guarded caller views
- Reduce mutable record-array call shape loss and retain rejected fix evidence
- Distinguish NanoISA lowering from backend diagnostic failures
- Replace legacy build component with the NanoISA emitter
- Retain capture qualification disk-space recovery evidence
- Lower lexical captures through self-hosted NanoISA products
- Retain clean native closure-array compiler qualification
- Check anonymous functions in their lexical creation scopes
- Retain distinct closure-array baseline abort evidence
- Retain owned closure environments through native function arrays
- Carry owned closure environments through native calls and records
- Trace callable targets through closure captures before native lowering
- Retain clean native function-container compiler qualification
- Lower named function containers through the self-hosted producer
- Preserve function array tags, aliases and target identity natively
- Preserve native function identity in aggregate fields
- Execute native function values through checked indirect dispatch
- Resolve native callable targets before representation inference
- Retain finite callable targets in native shape constraints
- Lower computed function values into verified NanoISA calls
- Retain complete product qualification and computed-call release gap
- Bootstrap through two raw NanoISA generations before native installation
- Route self-hosted compiler products through verified NanoISA
- Resolve field metadata without rebuilding its index per access
- Record clean Darwin raw VM compiler fixed point
- Amortize native collection over the complete retained heap
- Bound native record call frames and retain Darwin host-link evidence
- Include combined declared host objects in bootstrap qualification
- Pin retained native host inputs in the raw bootstrap guard
- Reconcile verified compiler repairs and order the NanoISA product cutover
- Reuse invocation-local module validation so compiler shadows meet their deadline
- Record sanitized shape coverage and the remaining self-hosted deadline failure
- Keep deferred array read results separate from native element storage
- Record pushed native qualification draft and recovered GitHub access
- Repair deferred native type inference and Darwin qualification
- nanolang 5.1: Keep `wrapper_gen` explicitly packaged-interpreter-only in the CLI and documentation. (task_7d654304b594442f9ca555658ab2b44a) (#973)
- nanolang 5.1: Complete WebAssembly translation from NanoISA rather than from the NanoLang AST. (task_469ca558b6e94964b05cf3eef5d89900) (#972)
- nanolang 5.1: Reconcile the legacy `string_from_char` alias so VM and AOT resolve the same host contract. (task_4dd0ab35820f4e57ad43d608af1bf395) (#971)
- Make nanolang's Memory Sanitizers job finish within its time budget (task_bb7a198c6d5c430baca291f999785f76) (#970)
- nanolang 5.1: Complete LLVM IR translation from NanoISA rather than from the NanoLang AST. (task_44cc86faa3d344a98b8bf4d12c38397b) (#968)
- nanolang 5.1: Lower `CALL_EXTERN` only through the declared host ABI and refuse unsupported imports. (task_61022d7777e741d9a067ac617ae9abc8) (#967)
- nanolang 5.1: Replace the C seed ownership prototype with path-sensitive analysis; both frontends need the sa… (task_2739cdd57fc94ee4a95514e96ebd3fee) (#966)
- nanolang 5.1: Define Boolean List syntax and backend parity before the compiler product claims list coverage. (task_1c415570e0904bf083a6274debc73fc1) (#965)
- Fix nanolang binary64 reconstruction refusal under sanitizers (task_c823774da05944e5b80e676b5bbe4958) (#964)
- Fix the two nanolang corpus programs that fail under sanitizers (u8/bytes) (task_a39c3a86cb8f4a1cb73a3ee82943f915) (#963)
- nanolang 5.1: Cover compiler functions, records, control flow, arrays, strings, modules, and declared host AB… (task_4b883e3f334e405f847546bdd773c18b) (#962)
- nanolang 5.1: Reclaim shared static arrays and owned elements at an alias-safe interpreter boundary. (task_f4b6e158fa424c278903ae8b7d4fec42) (#961)
- Ratchet the coverage gate at the measured 40% baseline (#959)
- nanolang 5.1: Propagate transitive foreign header paths through C-seed module compilation. (task_f8d1480bd20d48759f3f0ca34565a527) (#958)
- Raise CI shadow budget and fix wrapper object-root paths (task_63679411) (#956)
- nanolang 5.1: Make C11 the canonical AOT consumer of NanoISA without a VM process dependency. (task_9f95d78c2f4a47b8b53196ce4d7a2d91) (#957)
- nanolang 5.1: Infer C-seed loop element metadata for inline and computed arrays; compiler-source lowering dep… (task_b757c580964340b6a62c92a0385e81ec) (#955)
- Finish the nanolang 5.1 (One IR) roadmap items (task_224e827f2ed04cd5bae392c304a2ea2a) (#954)
- Make nanolang CI green so it can be the landing gate (task_941cb0d7c43b4d479188e42ea810dfe2) (#953)
- Stop the cache sync walk at an ancestor the sandbox may not open (#952)
- Declare the C library build deps in the MAC contract (#951)
- distinguish method count from assertion count
- seal corrected actual Make native-link acceptance
- classify final PR945 hosted terminals
- retain PR945 hosted link and verifier failures
- retain isolated RISC-V strict build and cross-backend checks
- scope isolated RISC-V strict build correction
- Record verified lossless Forth arithmetic archive
- Seal corrected Forth arithmetic across seven configurations
- retain arithmetic collector-tool inventory terminal
- require atomic floating double-cell publication
- define complete Forth arithmetic boundary policy
- retain original Forth narrative beside integration
- seal canonical Forth ordinary integration
- seal corrected Forth signed-double qualification
- retain Darwin Forth extraction interpreter terminal
- record Forth runtime carrier mismatch before correction
- Record fresh current-main artifact integration on both hosts
- Record full Forth snapshot closure and Darwin tool selection
- Seal instrumented artifact acceptance and native argument-state gates
- Retain missing Forth qualification spec prerequisite
- Use unsigned magnitude when printing the minimum Forth cell
- Record retained Forth decimal minimum-cell sanitizer failure
- Retain verifier diagnostics as scoped CI failure artifacts
- Scope hosted verifier diagnostic retention before implementation
- Link remaining double arithmetic policy task
- Check signed double packing and modular doubling boundaries
- Preserve imported native entry signatures while discarding unused arguments
- Preserve imported entry signature in native argument-state repair
- Double Forth cell bits using unsigned shifts and carry
- Specify unsigned two-cell modular doubling before correction
- Pack signed Forth double cells without negative shifts
- Record defined signed double packing and separate arithmetic boundary
- Emit process argument state only for consuming native hosts
- Record strict native argument-state emission prerequisite
- Retain strict UBSan evidence for empty code append semantics
- Return the current offset for empty NanoISA code appends
- Record empty NanoISA code append sanitizer repair before implementation
- Record compiler-selection qualification boundary before corrected gates
- Preserve selected compiler and instrumentation when linking artifact tests
- Record instrumented artifact link repair before implementation
- Record fresh current-main VM teardown qualification
- Release retained callable owners during VM destruction
- Record trapped callable teardown acceptance before independent landing
- Record generated-reference link gate evidence and remaining integration
- Preserve copied reference links against their original source
- seal private mixed VM matrix and corrected neighbors
- retain neighbor capacity and copy-metadata preflights
- pass explicit absent contexts in legacy proof controls
- seal paired private global-flow query qualification
- Retain Linux and Darwin source-location integration checks
- retain scanner order in global slice facts
- Report executing VM source locations across calls and fusion
- exercise precise private global flow and failure bounds
- Track precise private global paths and invalidatable type snapshots
- Design precise global flow prerequisite for private mixed VM
- Supply standalone argument globals for private VM fixture
- Correct nested VM fixture entry naming and strict formatting
- Preserve exact private VM fixture input snapshot bytes
- Prepare complete private mixed VM runtime fixture checkpoint
- Prepare mixed VM alias error and allocation fixture cases
- Guard private scalar operand tags before consumed-root error paths
- record private scalar wrong-tag ownership prerequisite
- Implement distinct private ordinary mixed VM activation and root lifecycle
- nanovm: retain immutable service code facts per invocation
- Prepare private copied image and bounded acyclic release infrastructure
- bound private acyclic heap release by exact layout edges
- narrow shadow classification cache lifetime
- record mandatory-shadow margin repair
- record mixed VM handler and collector prerequisites
- define distinct private ordinary mixed VM activation
- seal current byte-aware execution-plan integration
- require the expanded byte recipe inventory count
- retain stale recipe-count wrapper terminals
- nanoisa: describe byte conversion in copied mixed execution plans
- record post-byte query integration before recipe update
- Qualify current-main byte integration and retain compiler selection failure
- Retain byte backend cross-target qualification and historical failures
- Qualify Darwin stack policy on current main
- seal copied execution-plan query qualification
- include private mixed layout declarations
- retain plan fixture private-header compile terminal
- Clarify Darwin native flag boundary
- Bound Darwin self-host compiler stack frames
- Qualify imported scalar unions on current main
- assert current managed support and preserve genuine profile refusals
- record stale managed profile neighbor controls
- record copied-plan allocation classification prerequisite
- require exact memory status for plan allocation failures
- Select supported LSan contract gate explicitly
- Record explicit LSan harness boundary
- Record affine contract failure qualification
- Guard affine contract length backpatches
- Record frontend leak boundary in contract gate
- Plan contract backpatch failure safety
- Record imported union Darwin qualification
- Retain imported scalar union source identity
- Plan imported union source closure
- Record imported union source boundaries
- Define imported scalar union source parity
- Record mixed declaration union restack
- Record current canonical union integration
- Seal Darwin scalar union source parity
- Record source borrow producer prerequisite
- Record source borrow metadata prerequisite
- Record Darwin source borrow compiler boundary
- Record scalar union adjacent boundaries
- Implement observable scalar union source parity
- Scope observable affine union source parity
- prepare copied mixed execution-plan query controls
- record scalar LLVM target layout correction
- instrument emitted byte-conversion LLVM memory accesses explicitly
- record generated byte qualification findings before correction
- preserve trap failure evidence and optimize both Wasm routes
- record counted initializer identity disagreement
- retain cross-backend byte conversion acceptance cases
- Retain final parser provider integration evidence
- Lower exact byte conversion in generated C and LLVM
- Define generated byte conversion and ownership acceptance
- preserve existing dynamic VM frame depth in mixed consumers
- fix the generated mixed invocation frame bound
- define matched generated mixed graph admission dependencies
- Record raw conversion integration scope
- Qualify integrated File parser compiler and provider closure
- Retain verified module and unchanged output sentinel artifacts
- Seal raw byte conversion qualification and retained setup failures
- seal counted mixed storage qualification on both hosts
- Honor the selected compiler for the byte result guard
- retain counted neighbor selector prerequisite
- Record raw byte qualification setup prerequisites
- synchronize embedded counted runtime testing hooks
- preserve counted setup target and generated-input terminal
- Keep byte conversion test discovery scoped to its fixture
- Test raw byte conversion tags and owned argument recovery
- Keep publisher byte-path evidence portable across checkouts
- define counted mixed record-array native and Wasm corpus
- Qualify paired File declaration parsing and bounded match cleanup
- scope raw byte conversion checkpoint before implementation
- reconcile merged emitter and native diagnostic tasks
- expose guarded counted allocator observation callbacks
- retain exact allocator fault and peak requirements
- seal strict example qualification and setup histories
- define counted mixed record-array runtime acceptance
- record complete strict-example qualification on both hosts
- distinguish strict-example setup findings from product defects
- record Bullet capture language prerequisite
- seal paired private record array query qualification
- record strict REPL dependency shadow failure
- retain two-platform comparison grouping qualification
- retain first example runner inventory failures
- name retained union fixture declarations
- cover empty match cleanup and retained aliases
- scope remaining example time FFI repair into 5.1
- complete private origin relationship controls
- stage private record array origin fixture draft
- Clarify sealed report total including aggregate maps
- Seal both-host layout repair and complete source comparison evidence
- scope measured empty-match cleanup ownership repair
- scope C-seed binary operand grouping parity
- Record two newly reached verifier corpus blockers
- retain macOS CI tool selection controls
- retain both frontend diagnostic streams in refusal checks
- name expected parser comparison results explicitly
- select Homebrew LLVM for macOS sanitizer gates
- scope explicit macOS CI sanitizer tool selection
- Add private bounded record array origin preparation without admission
- Retain product-copy symlink preflight failure
- Rename private exports in embedded layout fault decoder
- Record canonical layout fixture duplicate-symbol failure
- bindings: avoid reserved byte keyword in generated shadow locals
- retain paired strict example timing qualification
- observe actual metadata destructor frees in parser fixture
- scope strict example and union contract review repairs
- isolate unchanged verifier checks before mixed origin query
- Record independent final admission integration audit
- qualify diagnostics helper in match parser shadow
- define record array origin consumer before mixed execution
- cover paired zero-field matches and direct backend refusal
- retain native compiler selector qualification and timeout evidence
- Retain Darwin public include-selection terminal
- Restore unrelated canonical Make comment bytes
- Retain Darwin public preflight quoting correction
- Retain public integration LLVM selection terminals
- parser: retain empty match bindings only for exact zero-field variants
- verify mixed declaration evidence and canonical integration
- preserve const token value in service parser fixture
- Seal private affine constructor repair and integrated admission gates
- Seal complete mixed declaration query qualification on both hosts
- honor selected native compiler for aggregate sanitizer gates
- record Darwin sanitizer startup diagnosis
- Retain owner authority caller linker selections
- Retain constructor driver link failure and exact provider correction
- scope retained Darwin native timeout diagnosis
- Separate mixed union cleanup from loop for strict Clang
- Record strict Clang mixed fixture formatting terminal before correction
- use first-person service list diagnostics
- trim copied service list provider whitespace
- Forward selected flags to affine constructor qualification
- Check private affine variant storage and allocation recovery
- record independent capture flag evidence review
- Qualify copied mixed declaration identities and bounded failures
- specify paired File declaration parser qualification
- retain assembler capture flag qualification
- specify assembler capture flag propagation repair
- Initialize variant storage in both private affine constructors
- Record missing private affine variant storage before repair
- retain independent cyclic File integration review
- Record first integrated mixed-admission crash before bounded diagnosis
- Attach independent original public cyclic seal audit
- Seal fresh canonical public cyclic integration on Linux and Darwin
- Seal service admission and unchanged emitter acceptance on Linux and puck
- Project complete copied mixed union and array declaration facts
- Count real service predicates across providers and retain transaction boundaries
- Record independently verified array integration and publication correction
- Specify mixed forward-layout prerequisite before decoder changes
- Share exact service facts only within a synchronous core admission
- specify paired File source implementation checkpoints
- Commit exact retained Darwin debug reports from array integration seal
- Record missing retained array integration Git reports
- Design stack-scoped service facts for one core admission transaction
- Record array query independence from token ABI integration
- Record independent token integration audits and current endpoints
- Seal paired public cyclic File qualification and retained terminals
- Pin mixed declaration flags and validation precedence before implementation
- Seal final token and schema provider closure after canonical integrations
- Define complete mixed declaration projection before consumer activation
- Preserve ordinary declaration scope after indirect plan integration
- Seal fresh token ABI integration with scalar union ownership
- Preserve array declaration acceptance across passive repair
- Record independent indirect hosted integration audit
- Preserve indirect plan acceptance across passive gate repair
- Seal ordinary array query against merged affine union core
- Seal indirect hosted plan against canonical affine union core
- Record independent current passive integration audit
- Seal passive CFG integration with current affine union core
- Link indirect integration correction to MAC ledger
- Record indirect integration sanitizer selector failure
- Seal fresh paired token and schema integration on Linux and Darwin
- Seal fresh passive CFG integration on both hosts
- Assert native public cyclic replay does not call VM bridge
- Record native cyclic bridge counter fixture prerequisite
- Make fixture loop boundaries explicit under strict warnings
- Record first admission fixture strict compilation terminal
- Track capture recipe flag propagation independently
- Seal current-main affine union restack
- Retain Clang package compiler selection terminal
- Record Darwin schema interpreter prerequisite
- Add focused ordinary admission lifetime and host-boundary controls
- Seal PR910-integrated affine union gates
- Record independent token and generator acceptance audit
- Retain paired installed header first terminals
- Preserve strict C and C++ ISA header inclusion
- Record installed C++ header prerequisite before correction
- Record independent passive qualification audit
- Describe private certificate storage without an unmeasured ABI count
- Reuse ordinary admission only across synchronous assertion resumes
- Seal bounded cyclic relink after canonical checker and Wasm merges
- Define ordinary assertion-resume admission lifetime before implementation
- Record independent paired indirect hosted plan audit
- Retain puck Python archive preparation terminal before explicit selection
- Seal paired passive CFG and strict native helper qualification
- Record two-host affine fixture correction
- Seal affine union Linux qualification
- Make affine union fixture strict-GCC clean
- Record affine union Linux fixture warning
- Reference optional binary64 parser in emitted hosted main
- Record first passive gates and strict native helper follow-up
- Seal paired token counts and complete schema generator qualification
- Record affine union verifier qualification
- seal paired indirect hosted qualification and first failures
- Document affine union identity qualification
- Check passive internal joins boundaries limits and allocation recovery
- Give schema prefix checks an explicit shadow target
- Record builtin shadow policy disagreement before generator correction
- pair indirect arity buffer with hosted allocation tracker
- Prove bounded forward control flow inside version-two passive nodes
- Retain integer lengths in schema name ordering
- Record strict generator ordering helper length mismatch
- Retain paired match repair qualification and distinct full-suite failures
- Tighten affine union identity and match proofs
- Use existing public wrappers in schema generator shadows
- Define bounded internal passive node control-flow proof
- Record preexisting generator shadow extern boundary failures
- qualify copied indirect File hosted plans before execution
- Retain fresh baseline attribution for two full-suite failures
- Use typed JSON boolean accessor in independent schema generator
- Record actual schema generator integer boolean mismatch
- Record passive-flow and emitter-shadow full-suite failures
- Track paired grammar keyword semantics beyond fixture rename
- Avoid reserved grammar keyword in token count fixture
- Record reserved grammar local fixture terminal before correction
- Retain future token producer C and record full source followups
- Make token fixture imports and integer length boundaries explicit
- Record token paired native declaration and length diagnostics
- retain Darwin transport sanitizer selector failure
- Check token removal through its source-level void contract
- Retain token copy setup and Nano fixture signature terminals
- specify cyclic public gate bounds and provider attribution
- retain independent array-query audit and Apple attribution limit
- Use the token list accessor across the opaque bridge boundary
- Retain token bridge incomplete-type compile terminals
- preserve service-first refusal in VM underflow corpus
- record service-first VM underflow fixture mismatch
- prepare granted cyclic File corpus and installed controls
- pin callable staging and candidate capacity formula
- Require isolated full schema parity and exact token test discovery
- scope exact indirect File startup and capacity conjunction
- Record token fixture discovery and full schema parity blockers
- Retain complete decoded token byte counts across paired compiler schema
- seal ordinary array declaration queries and corrected neighbors
- preserve missing selfhost compiler preparation terminal
- record generic union call match identity CI defect
- Record token bridge declaration and copy prerequisites
- Pin raw token count semantics and paired rebuild prerequisite
- match qualified resource-string declaration authority
- retain baseline resource-string fixture mismatch
- define explicit public cyclic File admission
- Specify paired File source parsing lowering and shadow acceptance
- distinguish preflight and checked decoder allocation failures
- Seal exclusive File publisher and explicit CLI platform qualification
- fault real ordinary authority decoder allocations
- seal canonical cyclic dispatch integration and independent audit
- record stale ordinary authority allocation injection
- retain Linux driver interpreter provenance limitation
- Qualify raw filename publication against exact filesystem support
- retain filesystem filename refusal before fixture correction
- retain fresh integrated read-text query provider acceptance
- Include Darwin entropy declaration for publisher and hooks
- record Darwin entropy declaration build failure
- Cover existing-target input symlink alongside dangling refusal
- qualify private read-text Wasm hosts on Linux and Darwin
- seal private matched cyclic File dispatch qualification
- cover complete array tables mixed envelopes and retained identities
- retain puck neighbor tool-discovery boundary
- Prepare publisher lifecycle fault and actual CLI qualification fixtures
- preserve wasm-ld invocation spelling
- exercise private ordinary array declaration and failure boundaries
- retain Wasm linker invocation preflight failure
- Track complete descriptor headers in publisher build
- record remaining publisher header prerequisites
- Build publisher providers with scoped compile flags and pin retry limit
- record publisher compile flags and interruption boundary findings
- record partial service claim query edge
- prepare real Wasm read-text boundary and lifetime controls
- separate cyclic replay registry return statement
- retain cyclic replay registry strict compilation failure
- Add anchored exclusive File binding publisher and explicit CLI
- terminate unreachable cyclic dispatch fixture code
- retain cyclic dispatch unreachable fallthrough refusal
- retain cyclic dispatch preparation launch ordering terminal
- pin ordinary array shared-reader implementation boundaries
- pin publisher byte diagnostics and actual binding merge
- retain actual strict binding merge without closing source parent
- pin anchored exclusive File binding publisher contract
- name the retained cyclic fixture entry without macro collision
- retain first cyclic dispatch fixture entry compilation failures
- seal private structural layout qualification
- isolate cyclic dispatch discovery and recover every emitter fault
- record cyclic dispatch fixture review corrections before gates
- seal strict File binding byte and allocation qualification
- retain independent indirect ownership audit and integration identity
- isolate private layout unittest discovery
- record private layout runner discovery correction
- assert absent fault injection in linked binding fixture
- record strict binding linked fixture warning before correction
- prepare matched private cyclic dispatch and native agreement controls
- reuse the retained runner present on the shared-envelope base
- cover private array layout profiles and bounded allocation failures
- pin real Wasm read-text embedding boundary before implementation
- seal private indirect ownership qualification and retained failures
- Prepare strict binding fault corpus and retained byte qualification runner
- record private retained-layout prerequisite for array authority
- keep cyclic allocation control in explicit original mode
- retain cyclic fixture compile failure after internal extension
- check successful candidate transfers allocate nothing
- Prepare bounded strict File document bytes and immutable binding render
- retain exact native adapter inputs across canonical integration
- align array authority with the agreed shared ownership envelope
- seal private native read-text adapter matrix and retained terminals
- cover indirect candidate ownership and complete preparation faults
- Bound strict binding allocation work and record partial NSI cleanup defect
- specify matched private cyclic File dispatch and fuel
- pin bounded Homebrew continuation and object identity checks
- assert unhooked host observer state remains untouched
- retain Homebrew unhooked observer warning before fixture correction
- Specify strict File binding publication and paired source prerequisites
- derive exact LLVM forwarding target from retained frontend IR
- preserve Darwin target normalization terminal before fixture correction
- retain configured LLVM selection in target probe
- retain missing LLVM selection in target probe
- retain adapter helper discovery preflight and narrow correction
- Seal ordinary source plan acceptance with canonical provider closure
- complete copied-path and host-context boundary controls
- seal cyclic carrier canonical integration gates
- Share the ownership v3 extension envelope
- Clarify indirect candidate state and original stack accounting
- retain private read-text native and LLVM boundary controls
- Record bounded source plan provider integration gates
- Specify every-candidate indirect File ownership composition
- seal private cyclic carrier qualification and first terminals
- Seal paired descriptive File plan qualification and retained failures
- Define shared ownership extension envelope
- clarify read-text error precedence and context disjointness
- pin borrowed read-text adapter and copied managed return contract
- Tighten affine union identity contract
- Retain independent indirect query seal and integration audit
- Emit exact affine scalar union instances
- Record unchanged indirect qualification inputs at integration
- Compare validated complete text spans with byte string equality
- Record measured boundary-shadow deadline before exact-span fast path
- retain root identities before expected carrier failures
- Seal private indirect target query qualification on Linux and macOS
- Record bounded shadow deadline diagnostic before changing the corpus
- preserve qualified read-text inputs across canonical integration
- assert cyclic carrier execution allocates no project storage
- Use canonical bridge header and explicit fixture result types
- Record first Darwin source-plan module and fixture diagnostics
- Brace generated corpus checks without changing predicates
- Record strict generated corpus formatting failure before correction
- Record indirect qualification extraction compatibility failure
- Seal bounded Linux and Darwin read-text query acceptance
- Isolate indirect candidate mismatch and sanitizer controls
- prepare private cyclic carrier and fuel qualification
- Execute affine scalar unions in VM and native C
- Stage private indirect File target acceptance fixtures
- Verify exact affine scalar union runtime
- Retain exact shadow selection and timeout-safe command output
- Check linked query observer remains free of injected failures
- Record first read-text query and neighbor terminal corrections
- Record descriptive fixture shadow and timeout evidence gaps
- Record read-text runtime-inventory preflight correction
- Prepare paired descriptive File plan qualification fixtures
- Prepare private read-text query controls and retained gates
- Prepare private bounded File callable target reports
- Retain exact scalar union variant facts
- Specify exact affine scalar union instances
- Add private bounded read-text declaration query for review
- Preserve counted text spans in the Nano descriptive plan
- Record counted Nano request extent gap before source fixtures
- bound callable query workspace and transfers
- distinguish unreachable and uninitialized callable flow
- Clarify read-text query proof and bounded validator delegation
- define closed-target File call checkpoints
- specify cyclic File physical witnesses and fuel protocol
- Prepare paired nonexecuting File source identity plans
- Scope portable read-text host linkage and managed result ownership
- seal cyclic hosted public-archive integration on both hosts
- reconcile original managed-string lifetime acceptance
- Pin staged binding-directory publication and descriptive request inputs
- specify cyclic hosted and public archive integration boundary
- Define paired File source declaration and NSI publication prerequisites
- retain current-main managed-string integration evidence
- seal nonexecuting cyclic hosted qualification on Linux and Darwin
- Distinguish original and final public File artifact totals
- Seal canonical public File package and cyclic refusal integration
- seal original and optimized managed-string acceptance
- Retain independent public File artifact and current-input audit
- prepare full cyclic hosted facts and allocation qualification
- Seal bounded public File API package and both-host qualification
- Record native IR tool selection before remaining File neighbors
- Assert linked public control observes no injected reentry hooks
- Record remaining public Clang fixture and compiler-selection terminals
- specify matched cyclic File execution before admission
- Preserve admitted managed neighbor programs as execution controls
- Assert public native replay never uses the VM bridge
- Record strict native replay counter finding before assertion
- Record remaining stale managed neighbor refusal expectations
- Keep strict public fixtures portable and unambiguous
- Record public registry and Darwin fixture compile terminals
- execute admitted global array and retain authority refusals
- retain stale scalar-global neighbor failure before correction
- Seal private cyclic File query qualification on Linux and Darwin
- Give the inherited native fixture an explicit entrypoint selector
- Record first public fixture entrypoint collision before correction
- Preserve first cyclic fixture compile failure and avoid exit shadow
- Complete installed File cleanup and terminal retention controls
- Retain cyclic query runner cleanup and complete swap budget controls
- Prepare complete public File corpus and installed package qualification
- select native Clang installation explicitly for managed gates
- Prepare cyclic File query boundary and allocation fixtures
- bound retention cleanup and cache command input inventories
- retain managed string optimization qualification checkpoints
- Add private finite cyclic File query without runtime admission
- Clarify release target in recovery review
- Record peer affine union integration requirements
- specify finite cyclic File query representation and bounds
- Add explicit grant-held public File byte APIs and installed package
- audit private File runtime and specify control dependencies
- Seal paired canonical guard qualification and retained first terminals
- pin actual native acceptance before joint public source
- resolve optimized string acceptance review findings
- retain actual grant merge and native header dependencies
- define joint File byte API and installed package checkpoints
- Record puck generated-cache boundary before unreached adjacency
- seal private generated-native File qualification
- scope original managed-string optimized acceptance
- Separate native match block directives and retain generated guard artifacts
- Record guard directive and raw fixture defects before correction
- preserve Darwin provider path normalization terminal
- separate native emitter branch completion for Clang
- Use mutable-read effect mask in guard purity shadow
- Retain both first guard bootstrap terminals and record read-mask correction
- seal grant-only Linux and Darwin lifecycle qualification
- preserve native Darwin preparation prerequisite failures
- Bound guard fixture process groups and separate sanitizer compiler
- separate registry refusal return under strict warnings
- Prepare canonical guard order and refusal qualification fixtures
- retain native timeout output and bound process cleanup
- bound grant compiler process groups before qualification
- Specify guard fixture matrix and exact owned-refusal migration
- Preserve canonical match guards and lower first-success arm order
- prepare unchanged File corpus for generated native replay
- record grant-only child and exact gate API before implementation
- specify generated File entry names and C11 gate ownership
- distinguish live grant revocation from destroyed pointers
- define explicit public File host-grant conjunction
- reconcile completed private acyclic File milestone
- Record corrective canonical match guard contract and recovered blockers
- point metadata closure at the published evidence report
- reconcile completed metadata leak acceptance
- bound private File native lowering before implementation
- seal integrated private File VM execution gates
- qualify unchanged full metadata fixture with leak detection
- record original full metadata sanitizer acceptance
- seal private File VM dispatch qualification
- seal fresh checker metadata lifecycle acceptance
- match private VM owner helper expected scalar
- retain private VM first scalar fixture terminal
- record exact Darwin merge identity in closure evidence
- reconcile measured owned managed families after canonical merge
- clear inherited leak suppressions before private VM gates
- prepare private File VM dispatch and failure qualification
- record checker-created metadata ownership repair
- seal independent union metadata lifecycle acceptance
- refresh measured supplement reference in parent audit
- pin private VM initializer to existing VOID contract
- include exact sealed wrapper cache records
- include exact sealed wrapper cache records
- seal complete Linux and Darwin module identity supplement
- define private File VM dispatch and cleanup contract
- map original owned managed parent criteria to merged evidence
- define independent union metadata lifetime repair
- scope remaining affine identity acceptance and parent audit
- seal canonical private File frame qualification
- seal fresh Linux and Darwin full affine script acceptance
- seal private File frame lifetime and overlap qualification
- retain measured record-first tuple parser acceptance
- retain full affine Darwin bootstrap dependency failure
- keep new File frame builders in the allocation tracker domain
- retain frame fixture allocation-domain terminals
- seal overwrite acceptance and plan full affine resumption
- retain qualified literal review and bootstrap failure
- require exact earlier CALL_REF shape refusal
- retain frame fixture refusal precedence before correction
- define record-first tuple parser acceptance
- reaffirm complete 5.1 execution and current release hold
- reconcile completed runtime roadmap rows
- reconcile completed borrow and union classifiers
- reconcile additional completed roadmap rows
- reconcile completed v5.1 roadmap rows
- reconcile native TCO merge
- record native TCO review blockers
- align native TCO boundary comments
- seal native TCO binding evidence
- define remaining native TCO binding contract
- seal co-process lifecycle isolation evidence
- isolate co-process lifecycle gate
- define co-process gate isolation contract
- seal SDL text input evidence
- record selfhost byte runtime prerequisite
- record selfhost byte array identity prerequisite
- define SDL text input editing contract
- close interpreter handler return boundary
- add native u8 range evidence
- retain native u8 range refusal
- seal native U8 recovery
- constrain recovered native U8 scope
- record native U8 recovery
- seal PR859 void-set correction
- record PR859 void-set regression
- record current canonical U8 restack
- seal current-main U8 qualification
- declare NanoVirt scalar prerequisite
- record scalar gate NanoVirt prerequisite
- seal U8 parameter metadata evidence
- record selfhost U8 parameter metadata gap
- seal current-main U8 integration
- seal exact U8 reconstruction evidence
- record selfhost U8 result gap
- record selfhost U8 widening gap
- record U8 fixture prerequisites
- separate selfhost native u8 follow-up
- retain u8 checker representation terminal
- retain first u8 bootstrap terminal
- record u8 source literal prerequisite
- bound exact u8 reconstruction
- prepare distinct-array overwrite lifetime controls
- prepare private File frame overlap and rooted failure controls
- contract distinct-array overwrite acceptance
- reconcile measured PR861 child milestones
- attach independent private OpenCL environment audit
- qualify released OpenCL teardown with a private loader
- attach independent paired mutation acceptance audit
- identify exact OpenCL loader allocation lifetime
- retain OpenCL loader missing YAML build prerequisite
- seal fresh paired mutation and match acceptance
- define isolated released OpenCL loader qualification
- require complete argument staging before callee installation
- specify checked private File frame and call transfers
- attach independent OpenCL mapping verification
- attribute retained OpenCL leak frames to installed loader
- preserve evaluator pass and correct binary retention
- attach independent carrier seal audit and ready identity
- capture OpenCL mappings before diagnostic loader unload
- define same-process OpenCL unload attribution diagnostic
- seal private File carrier lifecycle qualification
- freeze fresh mutation and match integration gate
- attach independent match evidence audit
- retain Darwin checkout sequencing failure before corrected qualification
- preserve first match gate failures and qualified Linux evidence
- report File carrier observation counters in both modes
- retain carrier qualification prerequisite terminals
- seal partial paired mutation qualification with evaluator hold
- record match fixture provider working directory correction
- retain successful Darwin gates and offload preflight stop
- avoid shared flow helper name in carrier counters
- use checked reduce order and execute its existing shadow
- record diagnosed integer reduce fixture drift
- pin isolated puck carrier qualification plan
- register unchecked match function before terminal backstop call
- record unchecked match fixture registration prerequisite
- separate payload assertions from following cleanup
- cover File carrier progress error payloads
- disambiguate carrier lifecycle fixture helper
- prepare private File carrier lifetime and host fault gates
- cover repeated wildcard ordering and preserve match diagnostics
- define remaining C-seed match ordering controls
- retain Darwin source setup storage boundary
- schedule independent source gates with evaluator hold
- retain evaluator ordering terminal and require PR855
- retain evaluator overlay pre-build guard terminal
- retain handler-order effects with exhaustive integer match
- record handler-order totality fixture correction
- retain evaluator handler-order initialization first terminal
- reconcile merged Forth literal output acceptance
- record declared push evaluator initializer prerequisite
- define private File carrier and matched runtime checkpoints
- require raw selfhost identity and deterministic canonical push outputs
- retain push comparison failure and canonical generation boundary
- seal combined CODE and hosted query qualification
- Align C-seed match selection with lexical policy
- Record C-seed lexical match runtime slice
- retain scoped scanner classification and reconstruction integration
- pin converter ready integration after reconstruction merge
- record ordinary canonical declared push identity prerequisite
- seal failure-atomic CODE conversion qualification
- preserve hosted qualification through additive canonical integration
- seal private hosted File plans on Linux and Darwin
- Record final carry integration equivalence
- Record File-body carry integration gates
- bound checked inverse conversion CODE publication
- record declared push native naming collision before correction
- distinguish File startup signature and sequential storage bounds
- seal owned-array bit and signed boundary qualification
- reconcile merged bounded OpenCL acceptance
- prepare serialized File startup and full-chain fault controls
- pin corrected Darwin setup driver before qualification
- mirror native managed context setup in bit probe
- bound declared push native argument ordering correction
- record declared array_push cross-backend identity prerequisite
- record unchecked bridge CODE growth before private containment
- prepare exact owned-array bit and extreme-index probes
- record legacy hosted reader allocation-status ambiguity
- Seal current-main carry integration evidence
- bound remaining owned-array bit and index acceptance
- reconcile bounded File bodies and record hosted allocation audit
- separate Darwin qualification from File body integration
- specify the File hosted entry and runtime conjunction
- seal Darwin prepared mutation runtime acceptance
- prepare ordered owner-array mutation source qualification
- record bounded Darwin driver timeout cleanup
- Document carry reconstruction acceptance
- retain Darwin pre-fixture archive failure
- seal integrated File body provider closure
- bound Darwin mutation runtime setup and qualification
- seal private File body qualification on Linux and Darwin
- pin paired source integration without runtime changes
- restore canonical Makefile comments after integration
- prepare private File body and allocation controls
- pin mutation acceptance canonical integration
- seal paired owner-array source qualification on both platforms
- seal prepared owner array mutation runtime acceptance
- Fix stale scalar refusal controls
- Record stale reconstruction refusal controls
- prepare ordered mutation runtime fault controls
- record reviewed private File body implementation boundary
- pin actual mutation allocation observer sites
- seal File preparation against canonical owner-array activation
- retain binaries in artifact archive and seal text reports only
- record duplicate executable report packaging before cleanup
- bound remaining owner mutation runtime acceptance
- seal private File CODE preparation and normal suite integration
- seal bounded Linux owner-array source qualification
- propose dependent File CODE transfer and body checks
- Reconstruct carry and borrow result pairs
- Record current carry reconstruction contract
- qualify exact Forth literal output on both platforms
- verify parser-only integration preserves qualified runtime
- seal integrated activation with phasewise tool identities
- keep parser and typed diagnostic assertions distinct
- freeze private File CODE preparation controls and entry scope
- preserve reserved not parser refusal explicitly
- check optional owner-array refusal at final assembly
- retain passing phases with corrected tool attribution
- record CODE structural parity correction before qualification
- record Forth string delimiter slicing defect
- include the pending service predicate declaration
- refuse pending File operations before owner array routing
- pin non-certifying File CODE preparation boundary
- qualify corrected Forth demo on Linux and Darwin
- seal public owner parameter bounds and acceptance scope
- bound public parameter preparation refusals
- seal bounded File encoding and refusal qualification
- seal frozen public owned array acceptance corpus
- seal PR827 canonical integration
- pin Forth demo stack-effect correction before editing
- preserve callable post-entry VOID convention
- retain callable fixture result mismatch
- pin held owner-array source integration prerequisites
- preserve Darwin schema checkout setup terminal
- qualify Forth provider links on Linux and Darwin
- qualify exact public parameter preparation and recovery
- strengthen owner-array shadows and STRING adjacency
- import complete v2 module API declarations
- use existing v2 container declaration header
- use valid ordinary v2 wrapper adjacency inputs
- specify current-container wrapper adjacency fixtures
- prepare held owner-array paired source qualification
- retain File module refusal and raw formatting coverage
- retain File fragment disassembly fixture terminal
- specify bounded owner parameter preparation
- record owner activation sidecar contract gap
- distinguish exact non-executing File opcode inventory
- retain non-executing File schema adjacency terminal
- assert checked owner serialization refusal
- retain public serialization fixture terminal
- retain first File encoding toolchain setup terminal
- freeze File encoding and non-executing consumer controls
- retain observed Forth demo stack acceptance gap
- record wrapper claim refusal prerequisite before correction
- include public VM and actual v2 headers explicitly
- retain activation fixture header compile terminal
- record missing Forth SEE provider closure
- qualify public owner array entry and refusal boundaries
- pin exact scalar opcode selection for owner arrays
- plan PR827 canonical integration
- record exact activation fixture expectation migration
- Decode exact File instructions while retaining execution refusals
- pin non-consuming direct owner core refusal
- seal affine follow-up terminal
- Pin File opcode consumer and branch-formatting boundaries
- record reviewed owner routing envelope gap
- record complete owner array activation production checkpoint
- require exact admitted owner parameter transport
- qualify checkout-local driver identities
- Specify staged File opcode and private CODE authority contract
- retain existing declared depth upper-bound convention
- pin direct owner array transport depth confirmation
- Seal private File flow and integrated provider acceptance
- seal explicit true-switch private runtime supplement
- select and prove true switch dispatch explicitly
- record driver environment mismatch
- correct private runtime dispatch evidence attribution
- reconcile merged mutation checker prerequisite
- contract exact array length in owned mutation source
- Retain File flow integration wrapper setup omission
- carry reviewed public activation contract onto canonical runtime
- Separate native fixture compiler selection
- Record native test compiler separation
- record unchanged private runtime canonical integration
- Retain first File flow Clang toolchain selection terminal
- Record Darwin LSan selector checkpoint
- seal private owned array runtime qualification
- Freeze private File flow transaction and lifetime controls
- seal lexical mutation checker qualification
- Correct parser observation manifest hash
- preserve mutation evidence packaging first terminal
- Record parser evidence hash correction
- preserve native SET failure status and log before assertions
- retain private native bounds-status fixture terminal
- retain mutation binding after nested scope
- Seal parser follow-up sanitizer terminal
- Add private File service and Result flow transitions
- separate array type from assignment token
- retain mutation fixture parse terminal before repair
- check growth accounting and failed allocation recovery
- qualify lexical mutation builtin identity
- record array growth accounting prerequisite and terminal
- Inventory parser qualification prerequisites
- Pin private File flow identity and obligation transactions
- balance mutation checker shadow parser expressions
- retain first mutation checker shadow parse terminal
- Seal iterative parser Darwin qualification
- audit private runtime roots before cycle collection
- Add private copied File declaration and transfer states
- retain private runtime baseline assertion terminal
- typecheck: preserve bound array mutation call identities
- define private runtime fixture CLI globals
- retain private runtime fixture link terminal
- specify owned array source mutation and binding prerequisites
- check public refusals before defensive private retain control
- prepare private owned array lifecycle gates
- Exercise iterative parser statement lists
- Contract private File Result flow states before execution authority
- contract paired owned FLOAT-array source lowering
- nanoisa: stage private owned array VM and native execution
- qualify standalone managed embedding on Darwin
- Parse sequential block statements iteratively
- reconcile operand query and pin private retain preflight
- Seal final private authority integration and current inventories
- Seal scoped wrapper integration with paired source producers
- seal optional owner array operand query gates
- reconcile merged Samples and affine example milestones
- Seal nominal transport and wrapper qualification across both targets
- delay optional branch to exercise obligation revisit
- retain first optional operand fixture terminal
- Define bounded selfhost parser stack repair
- freeze optional float operand query controls
- nanoisa: retain checked optional float comparison obligations
- seal mixed source private-authority integration
- Retain Darwin adjacent library search setup terminal
- Record affine Stage1 matrix terminal
- clarify C numeric comparison source reference
- contract optional float obligations and private owner array runtime
- seal same-source Darwin Samples and corrected sanitizer gates
- Grow complete quoted wrapper link closure with checked fragments
- Record Darwin wrapper closure capacity prerequisite
- seal private owned array authority qualification
- distinguish Darwin mixed sanitizer configuration evidence
- record service fixture compiler selector before correction
- Require affine selfhost output publication
- record Darwin adjacency compiler-selection correction
- Retain exact v2 service frame for full metadata validation
- Record exact nominal reader framing prerequisite before repair
- attribute shared structural allocation refusals
- Correct affine route evidence capture
- qualify private complete owner array queries
- Freeze nominal container retention and cleanup acceptance
- Amend the affine public C route contract
- Retain exact nominal service metadata without execution admission
- pin private authority API and independent budgets
- Record exact nominal transport verdict migration before integration
- qualify final mixed source provider closure
- stage owner array authority and runtime contracts
- Record the affine public C profile boundary
- reconcile corrected RET reporting checkbox
- Seal private nominal query and codec qualification
- seal bounded mixed source canonical integration
- seal private owner origin query qualification
- Freeze private nominal query and codec acceptance controls
- cover private owner origin summaries and rollback
- Assert the closed affine C-profile exception set
- seal corrected mixed Samples Linux source qualification
- record origin obligation location review finding
- Describe exact File nominal transport without execution authority
- Separate affine frontend and C profile authority
- Contract exact non-executing File nominal transport
- reconcile bounded owned string fields
- clarify origin entry and conditional summaries
- separate affine ownership profile authorities
- reconcile merged private query slice
- specify private owner array origin summaries
- Record unchanged private File gates after canonical integration
- Seal private File lifetime qualification on Linux and Darwin
- record current main query integration identities
- seal private owned array descriptor qualification
- Record private File Darwin SDK selection prerequisite
- retain owned array query gate artifacts
- qualify private owned array descriptor query
- Qualify exact mixed leaf patterns and preserve consumed-parent refusals
- Unpack complete mixed leaf patterns before binding exact field projections
- Prepare private File value lifecycle and fault qualification
- record current main fixture equivalence
- Record checked mixed leaf-pattern refusal and exact source correction contract
- Add private unique File and affine OpenResult lifetime core
- correct mixed samples evidence scope
- stage private owned FLOAT-array runtime foundation
- Prepare full-prefix mixed source qualification after fresh integrated bootstrap
- Pin private File value API ownership and serialized preconditions
- verify canonical OpenCL integration identity
- Contract opaque File and affine Result execution prerequisites
- record PR821 integration boundary for mixed samples
- seal bounded OpenCL identity and reader qualification
- Lower exact ordinary Samples alongside affine owners in paired producers
- retain OpenCL GPU leak and Clang setup terminals
- State remaining STRING field closure steps
- match retained OpenCL build options before freeze
- Seal Darwin mixed Samples linker qualification
- Seal combined required-service and mixed-runtime qualification
- verify source-reader cleanup before publication
- retain OpenCL compile refusal and reader prerequisite
- Restore allocated empty import table after borrowed service claims
- Record mixed service fixture import-table lifetime failure
- prepare separate OpenCL model and device qualification
- Prepare mixed service selection and recovery integration controls
- Contract paired Samples source lowering after runtime acceptance
- Pass resolved linker flags to mixed Samples fixture
- Record portable mixed Samples linker fixture
- require exact cached OpenCL kernel arity
- Seal required service retention and refusal qualification
- Seal unchanged integration inputs and explicit added injection objects
- Record integration inventory packaging failure before correcting seal
- Seal canonical mixed runtime integration with unchanged production
- Keep unknown feature control above required service bit
- contract stable legacy OpenCL buffer identity
- Record service feature boundary fixture migration before correction
- Supply executable-owned CLI globals in service fixture
- Record service fixture executable globals link omission
- Seal bounded mixed Samples runtime qualification and first terminals
- Supply the public FFI fixture include root and stop on first failure
- Record service fixture include-root build refusal before correction
- verify canonical integration preserves qualified GPU inputs
- classify adjacent executables separately in GPU seal
- Extend service controls to public CLI publication and loader state
- seal actual GPU lifecycle qualification and retained first outcome
- Record first transport bootstrap pass and focused toolchain setup stop
- Use exact integer addition in the closed mixed loop fixture
- Record exact loop fixture opcode refusal before correction
- Exercise mixed NaN control flow and repeated managed allocation sites
- target GPU rollback entry after allocation restoration
- retain first GPU gate and rollback fault-target mismatch
- freeze private real GPU lifecycle and isolated fault controls
- Record independently verified Darwin provider closure acceptance
- Prepare service transport roundtrip refusal and allocation controls
- Separate fresh admission allocation refusal from runtime heap faults
- Preserve the mixed-proof provider failures and corrected Linux gates
- Check mixed direct-core cleanup and VM heap allocation recovery
- record GPU rollback skip-cause precision before gates
- Emit mixed native cleanup conditions on separate lines
- Record generated cleanup footer compilation failure before correction
- Resolve service query header relative to the module facade
- Record facade header resolution gap before module qualification
- Retain mixed runtime artifacts when qualification requests a seal
- Qualify generated mixed native roots under allocation failures
- Include retained service catalog providers in module source closure
- Clarify bridge failure outputs and record service source closure omission
- record GPU per-buffer release accounting gap before repair
- Account exact internal edges before reclaiming mixed fixture graphs
- Include the mixed proof provider in the NanoISA module manifest
- Record the additional mixed proof module source closure failure
- Record deferred parent-child accounting before graph-check refinement
- Retain required file service catalog with combined consumer refusal
- Check buffered mixed roots before collecting deferred allocations
- Record mixed VM allocation-accounting terminal before fixture correction
- Link the mixed-proof provider into generated native wrappers
- Record generated wrapper mixed-proof link prerequisite
- Cover selected shadow graph and owner result forwarding in mixed runtime
- Record combined required service retention and consumer refusal checkpoint
- Separate unconditional native opcode break from conditional emission
- Record first mixed runtime build terminal before correction
- Prepare complete Samples routes and runtime lifecycle fixtures
- Restore qualified Makefile comments around additive Socket target
- distinguish serialized GPU precondition from runtime refusal
- pin GPU ABI and bound uncertain context ownership
- Record approved complete Samples fixture migration
- contract private real GPU buffer lifecycle before admission
- Record premerge Makefile comment churn before restoration
- Record additive Socket integration preserving codec qualification
- Seal private raw service codec qualification
- specify explicit mixed public activation routes
- seal Linux and Darwin private Socket qualification
- Freeze raw service codec golden and atomicity controls
- Add fixed private file-service binding codec without module admission
- Pin raw service codec limits and inherited FFI feature semantics
- prepare real private Socket lifecycle qualification
- Contract required file-service catalog transport and fail-closed consumers
- Seal private descriptor qualification without service admission
- seal standalone managed native embedding qualification
- inspect standalone Mach-O dependencies on Darwin
- record Darwin embedding inspection prerequisite
- Freeze private descriptor mutation and lifetime qualification
- exercise all embedded binary64 arithmetic helpers
- retain first standalone embedding harness refusal
- qualify managed native embedding bytes and standalone helpers
- fix private Socket platform and publication policy
- embed exact qualified managed runtime C source
- record standalone managed runtime embedding prerequisite
- contract private Socket lifecycle and record GPU identity gap
- Add private exact NSI file descriptor plan without execution admission
- Pin existing INT byte domain and canonical private file catalog
- prepare private mixed Samples runtime facts
- Pin private NSI plan inputs and forbid first-slice owner escape
- Contract verified NSI file ownership and Result prerequisites
- seal retained string canonical integration
- contract closed mixed Samples runtime admission
- seal paired retained string source qualification
- Clarify report count and pre-integration inventory scope
- Seal normal-suite file checks with GCC and Apple Clang
- Run private file checks in normal units with explicit sanitizer gate
- Record portable normal file-suite integration before Makefile changes
- match exact retained string ordering refusal
- preserve first owned string source qualification
- seal integrated private Samples composition checks
- Qualify private real-file ownership on Linux and Darwin
- seal private mixed composition query qualification
- retain synthetic shadows and weak allocation-site unions
- keep composition obligation count comparison unsigned
- state exact shell gate inventory boundaries
- cover private mixed composition and allocation atomicity
- narrow selfhost evidence inventory claims
- freeze private file lifecycle and deterministic failure controls
- separate file disposal from storage destruction
- reconcile selfhost artifact child evidence
- record selfhost caller artifact preservation finding
- seal selfhost caller preservation evidence
- preserve selfhost rejection artifacts
- distinguish unpublished outputs from prior visible effects
- contract retained FLOAT arrays inside unique owners
- record selfhost artifact preservation gap
- pin file direction transitions and saved cleanup errors
- contract private local-file service ownership
- clarify float-only field and signature exclusion
- retain original string Bundle and exact source boundaries
- record source string refusal migrations before qualification
- fix the paired source string admission boundary
- seal exact string initialization join controls
- qualify retained string initialization joins
- record string initialization join acceptance gap
- seal retained string runtime and failure qualification
- reconcile merged ownership checkpoint status
- qualify retained string fields and allocation cleanup
- seal installed match guard route
- seal combined inline owner qualification
- pin private transition and comparison boundaries
- contract mixed Samples authority composition before admission
- record exact string fixture migrations before runtime gates
- seal focused mixed proof integration after float locals
- retain rebased selfhost rejection seal
- distinguish float locals and enumerate string authority consumers
- seal selfhost rejection evidence
- require semantic selfhost rejections
- specify initial inline input inventory scope
- define retained string ownership inside affine records
- retain combined float and nested result runtime acceptance
- seal mixed proof integration after nested results
- seal inline owner source and cleanup qualification
- seal canonical float local integration gates
- seal integrated closed FLOAT proof qualification
- clarify reviewed source guard checkpoint
- preserve final tool-inventory path correction
- seal integrated nested result source qualification
- preserve package target-specific compiler selection
- preserve integrated Clang selection failure
- preserve query qualification and inventory runner outcome
- seal corrected float local and unsafe scope qualification
- preserve first mixed proof branch-offset refusal
- keep query fixture control statements explicit
- qualify closed FLOAT provenance queries and refusals
- seal paired nested owned result source acceptance
- pin held-owner adjacent acceptance
- pin owner-field and sample proof boundaries
- retain source suite success and inventory boundary failure
- record constructor staging refusal boundary
- seal C-seed match totality tools
- contract ordered inline owner construction
- retain admitted branch floats and mixed-tag refusal
- record obsolete branch float refusal migration
- contract closed mixed flat-array provenance proof
- prepare exact named-child source result qualification
- seal nested result runtime checkpoint before source admission
- retain runtime driver freeze-boundary correction
- record exact NanoISA float tag correction
- record C-seed match totality evidence
- preserve selected-shadow float qualification failure
- count required capacity in nested result fault budgets
- retain zero-capacity allocation harness boundary
- seal resolved tools and linked descriptor inputs
- qualify nested result DAGs and runtime ownership cleanup
- seal canonical mixed descriptor integration
- use supported decimal syntax for float overflow control
- seal mixed descriptor qualification
- qualify mixed descriptor maps and atomic failures
- qualify float locals and unsafe owner exits
- contract exact nested owned result qualification
- record mixed descriptor review corrections
- seal canonical wrapper integration and archive limits
- specify C-seed match totality controls
- state private mixed descriptor allocation budget
- retain typed source float comparison semantics
- contract float locals and unsafe owner lexical scope
- typecheck: retain match domain for C lowering
- contract mixed descriptor facts before admission
- record checked match domain lowering
- seal transitive wrapper qualification and retained boundaries
- typecheck: classify match domains from checked source
- qualify integrated NanoCore aggregate on Linux and Darwin
- require exact match domain classification
- typecheck: require a known match pattern domain
- record unchanged owned float production after integration
- seal owned binary64 qualification and retained failures
- seal Linux and Darwin reference child ownership gates
- qualify wrappers with exact named child construction
- typecheck: share C-seed match totality policy
- retain named-child constructor fixture boundary
- check exact reference children and preserve caller child
- cover owned nonfinite arithmetic policy
- record C-seed match totality gate
- correct owned float fixture API and arithmetic selectors
- preserve float declaration boundaries without execution
- define exact reference transport child ownership checks
- split local wrapper acceptance from nested result dependency
- retain nested owned result prerequisite and first gate
- correct owned float public admission contract
- retain owned verifier float local boundary
- separate owned fixture diagnostic from assertion
- retain wrapper gate setup failure and corrected Make context
- qualify owned binary64 comparisons and cleanup
- Seal strict Linux and Darwin export buffer fixture acceptance
- qualify Darwin compiler identity evidence
- retain installed match refusal gap
- retain first wrapper bootstrap identifier refusal
- contract owned native binary64 scalar parity
- Preserve Darwin formatter interception without macro redefinition
- observe relay ownership at its declared function index
- Contract strict Darwin export buffer fixture interception
- record reference transport child ownership diagnosis
- qualify unchanged affine wrappers and exact nested transfers
- retain independent mixed managed runtime findings
- propose mixed managed and owned shadow execution
- qualify selfhost match guard refusals
- name the actual callback collection guard
- distinguish final additive restack from qualified component pin
- record bounded routing and transitive type audit correction
- seal match payload HM boundary
- seal checked owner selection and retained first outcomes
- Seal forward ordinary record qualification and current profile boundaries
- qualify fresh Darwin managed parser sanitizer lifetime
- analysis: keep match payload guards opaque
- narrow match payload HM admission
- seal match short-path qualification
- Execute prior ordinary fixture under already-qualified record admission
- Record stale ordinary-record refusal before fixture correction
- Check forward field-origin identities without declaration reordering
- Freeze forward record descriptor and actual-target acceptance controls
- analysis: preserve match arm lexical bindings
- seal integrated native slice bootstrap and source qualification
- record match guard lexical scope correction
- contract exact transitive owned scalar wrappers
- parser: refuse unrepresented match guards precisely
- Validate exact forward ordinary DAGs before managed descriptor publication
- correct self-hosted match audit
- order self-hosted match parser boundary
- resolve the retained slice roadmap integration row
- reconcile canonical spread and exact opaque guard boundary
- Reconcile bounded record execution after canonical PR789
- Specify exact forward ordinary DAG managed execution before code
- audit original public C clauses and finite profile
- preserve mandatory owned shadows on scalar program publication
- retain owning-shadow routing expectation before migration
- seal native array slice recovery evidence
- seal record spread refusal qualification
- publish approved shared match semantics
- qualify record spread refusal and explicit fields
- Seal checked managed record execution and retained first-outcome evidence
- order normative match policy publication
- Keep transported forward record layouts outside managed admission
- define checked public C record spread boundary
- Compare record reentry and fresh instances through the actual VM API
- execute proved owner-free selected shadow controls
- record exact owner-free shadow expectation migration
- qualify native slice source shadows and generated helper
- clarify checked-signature boolean control wording
- seal boolean text qualification and remaining spread inventory
- require the observed exact boolean backend refusal
- Freeze record receiver errors and persistent global allocation controls
- Preserve guarded matches through analysis boundaries
- isolate checked selection suite and use supported owner patterns
- distinguish selection fixture errors and C exporter refusals
- record exact observed boolean source refusal phase
- record LSP match guard build prerequisite
- order match policy short paths
- define shared match semantics
- record shared match policy plan
- Format managed record casts with the VM empty-string default
- Record managed record formatting default defect before correction
- qualify boolean helper names and exact resolution paths
- Freeze actual managed record execution and selector controls
- define native array slice helper recovery
- seal forward record authority qualification and first failure
- use declared NanoISA assembler target and CLI
- retain second selection runner target refusal
- define private boolean text helper and resolution contract
- correct selection gate targets and require canonical equality
- retain selection harness target failure before correction
- seal FOR profile refusal and retained fixture evidence
- use supported conditional blocks for lexical scope observations
- Connect checked ordinary record selection and managed LLVM lowering
- retain full-source obligations during scalar closure selection
- retain first for profile fixture spelling failure
- retain a separate empty loop body in refusal controls
- qualify for refusal and retained while lexical scopes
- choose explicit for-loop refusal after normative audit
- specify the bounded acyclic record transport extension
- codegen: retain explicit selection dependencies and unknown node refusal
- qualify canonical integration with rebuilt C tools
- seal private record adapter target qualification
- record public C for-loop metadata scope contract
- codegen: prove scalar selected closures before ownership routing
- reset private module without freestanding memory imports
- record private record fixture Wasm reset linkage
- seal supported C type profile qualification
- qualify private record adapters and target lifecycle
- use canonical empty-variant discard spelling
- contract checked owner-free executable closure selection
- cover standalone owner refusals and empty union constructors
- record standalone constructor validation review correction
- prepare supported type inventory and record ordering controls
- retain first forward authority bootstrap failure
- seal bounded temporary owner qualification and remaining affine gaps
- contract checked managed record execution and lifetime
- require usable prior record declarations for C fields
- define complete public C type spelling boundary before repair
- seal public C callable profile qualification
- qualify forward ordinary facts across canonical producers
- attach owned fixture facts before verifier admission
- require checked refusal for unsupported bound callable paths
- record callable profile fixture correction before changes
- distinguish forward record transport from execution authority
- qualify original temporary owner sources through canonical producers
- cover callable profile identity and publication recovery
- define named callable public C profile refusal
- seal public C array refusal qualification
- retain prior-only owned execution for forward authority
- recognize exact incompatible owned factory result diagnostic
- retain temporary owner diagnostic oracle failure before correction
- distinguish reserved source builtins from exact C API declarations
- retain array builtin source reservation fixture outcome
- define forward record transport before authority changes
- remove guarded obsolete array pointer spelling
- separate generic type closers from assignment tokens
- cover array profile boundaries and scalar name preservation
- retain integrated record and prior profile verdicts
- seal record origin analysis and unchanged admission evidence
- retain first later-argument nominal failure diagnostic
- pin scalar field payload and ordinary resource refusal controls
- define checked public C array profile boundary
- cover temporary owner argument ordering and failure cleanup
- define forward ordinary record authority boundary
- retain public C array context portability boundary
- codegen: prepare exact temporary owners for consuming arguments
- encode exact layout kinds and bounded metadata chunks
- retain record fixture metadata encoding corrections
- track independent checked ownership closure prerequisite
- contract exact temporary ownership argument admission
- seal public C option and profile qualification
- retain exact nominal counts in record analysis fixtures
- retain record origin fixture count failure before correction
- observe static literal aliases and uncalled source entry
- qualify record origin identity joins and analysis limits
- retain actual canonical producer qualification pin
- qualify public C profile options and publication recovery
- seal canonical boolean producer qualification
- define public C option and expression profile contract
- use manifest file count for lifting evidence
- qualify integrated public C value lifting and remaining profile
- report retained codegen counters exactly
- contract non-admitting ordinary record field origins
- qualify canonical boolean branch effects and refusals
- qualify source logical selection and control completion
- reconcile original borrow frontend and runtime acceptance
- select corrected external source producer explicitly
- record original acceptance reconciliation boundary
- record logical operand control completion prerequisite
- define canonical source short-circuit repair
- cover both boolean source operand positions
- cover source short-circuit effects and enclosing exits
- reconcile qualified provenance roadmap and integration pin
- seal fresh selfhost foreign provenance qualification
- contract NanoVirt source boolean short-circuit lowering
- retain paired source short-circuit prerequisites
- cover lifted value order scope and enclosing control exits
- import extern-record fixture dependencies directly
- give both binary64 bit conversions distinct reference entries
- retain extern-record fixture import failure before correction
- record bit-conversion reference parity repair
- record lifted statement completion prerequisite
- qualify original reconstruction feasibility scope with a fresh module
- independently qualify compiler-specific leak policy on current main
- audit original reconstruction feasibility deliverables
- enable nominal owner before copied foreign name rewrite
- retain provenance shadow setup failure before correction
- contract statement-aware public C value lifting
- record explicit runtime IR tool selection for fresh ABI build
- seal exact public C union result qualification
- keep copied declaration owners distinct in provenance fixture
- qualify typed float reconstruction and retain first Clang failure
- observe copied foreign records without lexical provenance
- retain exact selected-constructor identity boundaries
- retain selected-constructor result resolution prerequisite
- retain frozen reconstruction gates and strict Clang failure
- qualify exact public C union results and refusals
- preserve accepted source and bound active AST provenance scope
- record strict Clang reconstruction helper prerequisite
- define retained selfhost foreign record provenance
- consolidate existing union-result roadmap row
- contract exact public C union-valued results
- retain discarded arithmetic calls and operand order
- seal direct array helper qualification on Linux and Darwin
- qualify integrated guarded public C matches
- qualify reconstructed typed float arithmetic with fresh producers
- retain bounded guarded match qualification
- qualify corrected match binding scope
- include complete emitted provider dependencies and orders
- retain emitted-helper harness prerequisite failures
- select corrected match producer explicitly
- cover match binding restoration after closed scopes
- execute actual emitted binary64 array helpers
- contract typed binary64 arithmetic reconstruction
- contract NanoVirt match binding scope restoration
- retain guarded match binding-scope prerequisite
- retain equal-length emitted array helper contract
- define direct emitted array policy qualification
- Seal integrated owned string source and constant ordering qualification
- freeze total guarded match control and profile gates
- contract total guarded public C matches and shared policy gaps
- Identify the merged reduce source prerequisite precisely
- Audit original callback acceptance and remaining scalar reconstruction dependency
- Defer owned local-name constants until all executable literals are interned
- Record owned source literal and advisory constant ordering prerequisite
- seal floating array policy platform and integration evidence
- retain qualified standard C union payload evidence
- freeze exact exhaustive match predicate boundaries
- contract precise exhaustive match termination prerequisite
- freeze standard C payload and exact identity controls
- qualify source owned string bytes and unchanged affine shadows
- Seal named callback and exact reduce qualification with preserved first outcomes
- replace Darwin fortified macro before formatting fault hook
- record Darwin formatting harness macro prerequisite
- contract standard union payload representation and match followup
- Lower exact owned string parameters and print effects in both producers
- Pin qualified string runtime and explicit literal normalization boundary
- distinguish retained aliases from loop allocation count
- retain qualified public C concatenation evidence
- freeze public C concatenation ownership and ordering gates
- record legacy direct array call selection prerequisite
- Retain explicit global callback signatures using the local AST owner
- seal owned entry path correction
- contract ordered public C concatenation ownership
- Record global callback annotation retention prerequisite before repair
- freeze legacy array representations and checked publication
- retain qualified integer conversion and length evidence
- qualify nested length conversion and strict binding boundaries
- refine owned runtime readiness hold
- scope shared array checks to flat numeric arithmetic
- Preserve nominal literal identities and require declaration argument counts
- contract exact string length typing prerequisite
- distinguish private helper from intentional name collision
- Cover retained enum identity and wrong empty accumulator
- Require an array accumulator before checking literal leaves
- Resolve retained nominal reduce identities across legacy kind erasure
- Separate nested type delimiters from assignment in checker fixtures
- retain owned admission review hold
- Qualify exact reduce checker identities and visible callback bindings
- Check reduce accumulator element and result identities exactly
- freeze integer conversion and shared ownership gates
- record paired array typing and opcode selection prerequisite
- contract portable integer conversion and remaining C ownership
- Preserve existing builtin-name refusal and use actual packed U8 input
- seal exact owned print boundaries
- Contract exact C-seed reduce checking before prerequisite repair
- retain exact array bits and ordered broadcast observations
- make owned print boundaries exact
- require exact owned print proof accounting
- seal owned constant readiness evidence
- require constants before owned core entry
- seal owned string admission review
- seal rebased string print evidence
- record owned string print qualification
- qualify owned string print runtime
- runtime: admit bounded owned string prints
- refine string print runtime boundaries
- define owned string print boundary
- Record U8 literal and exact reduce checker prerequisites from fresh qualification
- Exercise callback ordering through a retained local array alias
- seal integrated literal normalization parity
- Retain ordinary global-array return refusal before callback fixture isolation
- Make mutated global callback alias distinct from its named declaration
- Qualify named callbacks and retain indirect alias refusals
- retain native prerequisite outcome for literal qualification
- retain native literal and strict provider evidence
- Lower checked declared scalar collection callbacks as direct calls
- retain strict cast-only provider control
- define floating array policy and ordered broadcast qualification
- record strict generated formatting helper prerequisite
- Keep callback scalar subset paired with existing selfhost admission
- qualify trigraph-like literal byte preservation
- retain exact Darwin compiler and sanitizer invocation
- contract native literal trigraph preservation
- Contract named scalar callback specialization before canonical lowering
- qualify public C policy on Darwin and complete signed formatting boundary
- qualify literal bytes and checked decoder ownership
- retain final public C provider integration evidence
- contract exact public C literal normalization
- seal exact string equality qualification
- seal legacy signed formatting qualification on Linux and Darwin
- Seal post-integration tools and paired authority acceptance
- retain native emitter qualification dialect
- qualify exact string equality and ordered effects
- bound string equality to audited source representation
- preserve generated array finite formatting convention
- contract exact public C string equality and evaluation order
- Seal paired ordinary producer and integrated ownership routing evidence
- Reconcile merged shadow transport prerequisite without duplicate row
- Use the public extern token identity for conservative publication
- Check exact parameter/result descriptors and initializer ordering
- Exclude unresolved external and passive provenance from ordinary facts
- Qualify paired metadata and preserve plain field and slot boundaries
- Publish bounded ordinary record declarations from both source producers
- Pin paired ordinary producer publication and unknown slot boundary
- seal public C formatting and ownership evidence
- cover C-seed float array output through generated runtime
- isolate formatting bytes from recorded string equality defect
- correct formatting fixture assignment syntax
- qualify signed formatting and stable conversion ownership
- separate array type closing token from assignment
- preserve legacy finite output conventions and cover array formatting
- Define paired source string parameters without widening resource leaves
- contract public C formatting and conversion lifetime
- Record scoped integration after canonical shadow identifier repair
- Exercise exact legacy nonfinite values and captured scalar output
- Document qualified paired owned value source graphs
- seal integrated public C scalar results
- retain public C scalar qualification evidence
- Qualify all managed portability controls on Linux and Darwin
- require Homebrew LLVM leak qualification
- Record qualified canonical shadow identifier transport
- preserve exact field owner and unknown boundaries
- retain annotation-only field refusal
- Guard formatter publication before either runtime helper section
- Record formatter declaration ordering in generated modules
- Recognize generated names at symbolic operand and entry dispatch
- define field fixture before test runner
- qualify compiler-specific Darwin leak checks
- Qualify generated shadow identifiers and exact canonical cycles
- record exact C field inference prerequisite
- Accept generated dollar identifiers in canonical assembly
- Record canonical generated shadow identifier transport contract
- Use exact input bits for primitive format reference controls
- Record primitive format fixture signed NaN input gap
- select Darwin leak checks by compiler runtime
- Share signed nonfinite policy with interpreter and legacy runtime helpers
- require compiler-specific Darwin leak checks
- Qualify semantic wrapper refusals and nested consuming parameters
- Keep language main int64 behind the hosted C entry wrapper
- Define legacy signed nonfinite formatting checkpoint
- Record language-main result transport before hosted wrapper correction
- Record Linux and Darwin signed nonfinite formatting qualification
- Report first publication I/O failures and test initializer reentry
- Record final publication diagnostics and initialization reentry controls
- Freeze public C bit-observer and publication lifecycle controls
- Assert explicit owned routing for raw inline-owner refusals
- Detect inline ownership across lexical expression wrappers
- Test explicit nonfinite policy with exact bits and native VM display
- Initialize public C scalar globals once in declaration order
- Lower public C binary64 values with portable ordered operand slots
- Require positive owned source admission and qualify graph routing
- Record specialized owned admission boundary before correction
- Record qualified declaration-to-record authority adapter checkpoint
- Preserve signed nonfinite formatting in VM and native C
- Qualify ordinary descriptor authority and failure-atomic batch queries
- Keep binary64 storage guards constant-checked in C99 and C11
- record portable owned-result qualification
- Stage public C publication and resolve scalar call result declarations
- Define portable signed nonfinite formatting and print range contract
- keep owned-result sanitizers portable on Darwin
- Lower closed owned value graphs with exact arguments and results
- record Darwin owned-result sanitizer gate
- Preserve portable allocation gates and Darwin signed NaN failure
- Specify staged public C scalar transport and arithmetic qualification
- Adapt checked ordinary declarations into retained record plans
- Define failure-atomic ordinary descriptor authority adaptation
- Use portable allocation controls for binary64 format recovery
- Track remaining binary64 format allocation portability gap
- Record checked declaration qualification and pending ordinary producers
- Retain the integrated owned-value result signature diagnostic
- Match the current bounded owned-call signature refusal diagnostic
- Record existing owned-transfer diagnostic regression before repair
- Check ordinary declaration transport and unchanged resource boundaries
- Validate explicit ordinary string records without relaxing resource trees
- Correct authority contract roadmap linkage
- Define checked ordinary authority and paired producer prerequisites
- Define paired owned value graph source admission before implementation
- Qualify current main integration with retained compiler identities
- Retain exact reduce source gates and scoped callback boundaries
- Record integrated owned-result qualification and preserved incidents
- Replace stale inline reduce refusal with qualified exact result control
- Share portable module allocation controls across managed tests
- Define shared portable managed allocation test boundary
- preserve result qualification and allocation correction evidence
- Reconcile merged global initializer prototype evidence
- Add fresh reduce source ABI and publication controls
- Keep reduce callback identity strict without bootstrap wildcard compatibility
- Record strict reduce type relation review correction before qualification
- Record private record ownership target qualification without admission
- record scalar return allocation boundary before repair
- Check private record and array tag identities against the ISA
- Retain record output and owners through checked reference-count limits
- Qualify private record identities and mixed graph ownership on both targets
- Add private fixed-field record ownership and mixed graph traversal
- Specify private record binding and mixed graph traversal checkpoint
- Check exact reduce callback ABI and retain emission refusal before output
- Qualify portable harnesses on integrated Linux main
- qualify returned owner lifetimes and void calls
- Seal completed Darwin arithmetic and graph qualification
- Record reduce runtime namespace collision before binding repair
- Record scoped reduce child and first-diagnostic publication prerequisite
- Distinguish proposed callback contract from completed review
- Record exact reduce typing and helper dispatch contract before code
- Match exact allocation declaration and call symbols
- Redirect generated graph allocations without GNU linker wrapping
- Seal integrated scalar source gates without closing blocked routes
- Record checked empty-record allocation acceptance and preserved fixture failures
- Define portable generated graph allocation controls
- Compare live bytes after successful record teardown
- Use the existing VM cycle-drain API in record teardown controls
- Record Linux checks for native Darwin linker correction
- bound exact owned and void helper result contract
- Check corrected empty-record failure and invocation recovery
- Use native Darwin linker for arithmetic LTO tests
- Refuse failed STRUCT_NEW allocation before publishing a record
- Record Darwin LTO linker correction before implementation
- Define checked empty-record allocation prerequisite
- Record bounded scalar source evidence and unresolved route matrix
- Preserve independently verified Darwin prerequisite evidence
- qualify integrated owned graph runtime and proof reuse
- Record bounded descriptive record acceptance and remaining authority work
- Retain blocked legacy callback acceptance beside explicitly supported routes
- Keep descriptor allocation fault controls independent of linker wrapping
- Record explicit Darwin LLVM tool selection correction
- Qualify descriptive record plans and unchanged execution boundaries
- record complete instrumented owned graph corpus
- Keep callback refusals explicit beside supported typed observations
- Declare functions before effectful global initialization
- Record global declaration-order contract and callback acceptance boundaries
- Correct source gate setup and retain separate public C-target prerequisite
- Freeze runtime identity and optimized dynamic callback acceptance
- Describe retained record identities without inferring shared authority
- Record isolated Darwin Wasmtime prerequisite correction
- count fresh owned proofs across invocation boundaries
- record admission counter refusal expectation
- Keep descriptive record plans separate from ordinary ownership authority
- Export the generated runtime provider across the module boundary
- Freeze scalar arithmetic source and ordered initialization controls
- Propose authoritative managed record and mixed graph foundation
- Make Darwin first-failure commands explicit
- Apply scalar binary64 arithmetic policy to source execution and emission
- bound runtime owned proof to one public invocation
- Record bounded Darwin arithmetic and graph qualification
- record timed owned verification phase evidence
- record source arithmetic initialization and evaluation contract
- pin timed owned API diagnostic checkpoint
- Distinguish tested allocation budgets from actual failed allocations
- Record actual generated graph lifetime and integrated target acceptance
- Move qualified nested split cases from refusal to paired execution
- Match profile controls to admitted boxed graphs and refused packed children
- Qualify generated graph roots mode selection failure and bounded memory
- Connect graph eligibility to counted-root generated collection boundaries
- Define generated graph admission and acquired-entry cleanup contract
- qualify scalar arithmetic backends while retaining source prerequisite
- observe arithmetic float tags before boxed extraction
- Reuse completed owned proof in zero-link verification
- Record zero-link owned verification reuse boundary
- retain generated arithmetic policy schema descriptions
- Check independent owned verifier entries and advisory fallback
- freeze exact scalar arithmetic backend qualification
- begin reviewed scalar arithmetic backend stage
- Reuse completed owned verification within one invocation
- retain final explicit storage guard qualification
- Specify invocation-scoped owned verification reuse
- qualify shared arithmetic helper without backend claims
- qualify volatile rounding with contraction enabled
- freeze scalar arithmetic helper and standalone rounding gates
- Record target layout bounds and prepared graph lifetime acceptance
- Qualify prepared collection roots rollback and finite-memory target linkage
- Prepare reusable collection workspace without changing graph admission
- Track bounded collector preparation separately from generated admission
- Define prepared collector workspace and complete-owner safe points
- Expose optional ordinary graph qualification phases
- Record unresolved instrumented graph qualification before diagnosis
- inventory scalar arithmetic policy and staged rounding gates
- audit observable binary64 arithmetic policy prerequisite
- Select unchanged graph cases for bounded sanitizer qualification
- retain exact negation tool pin after graph integration
- qualify typed float negation on frozen tools and harness
- freeze typed float negation bit-observer gates
- Record unchanged graph source after reconstruction integration
- contract typed binary64 negation reconstruction
- Record integrated graph gates and bounded sanitizer outcome
- Qualify separate graph origins while retaining leaf admission
- Track complete nested array child origins through conservative graph queries
- Define separate graph provenance and generated collection prerequisites
- record typed float comparison qualification
- qualify typed float comparisons and retained operand bits
- contract typed binary64 comparison reconstruction
- Qualify owned graph contexts and deeper preflight cleanup
- Extend checked owned value calls to bounded acyclic graphs
- Order checked ownership prerequisites for unchanged affine example
- Record explicit graph collection acceptance without admission
- Collect unreachable managed array graphs after complete validation
- Qualify private nested edges before cycle collection
- Retain nested array edges and release zero-reference graphs iteratively
- Define nested managed array ownership and explicit collection before admission
- qualify canonical integration of float reconstruction
- retain exact float reconstruction qualification
- Close the original component execution evidence gap
- qualify float reconstruction with exact bit observers
- Retain canonical component shadow completion evidence
- contract exact float constant and transport reconstruction
- Qualify managed copy lowering on integrated main
- Record paired managed array copy acceptance and retained fixture corrections
- Lower checked array literals and fresh slices with consuming cleanup
- qualify main integration and preserve bit transport evidence
- retain complete binary64 transport qualification
- Record final shared-shape integration acceptance
- Qualify integrated consuming parameter lists with explicit sanitizer scope
- add intrinsic name controls and executable gate targets
- Record non-admitting copy shape evidence and remaining lowering
- Track literal inputs and fresh slice origins without admitting execution
- Bound separate sanitizer repetitions without changing ordinary lifecycle coverage
- qualify bit transport and guard bound intrinsic names
- Retain native publication on consuming-policy refusals and record gate scope
- Retain unchanged runtime source across documentation integration
- Qualify private literal and slice target checkpoint
- Prepare private leaf array literals and retained slice copies
- Pin non-admitting literal and slice runtime ABI checkpoint
- record exact bit global initializer prerequisite
- Keep refusal fixture parameter storage consistent with declared arity
- Track source admission after consuming runtime qualification
- Check positional owner transfer and preflight cleanup across eight arguments
- retain explicit C-seed component shadow completion
- Record integrated slice prerequisite gate
- Record corrected VM slice lifetime and sanitizer evidence
- Release array slice operands and check allocation before publication
- Define checked leaf array literal and slice ownership contract
- Transfer bounded consuming argument lists in positional order
- Propose complete binary64 bit transport API and opcode contract
- Define ordered multiple consuming-parameter runtime contract
- Qualify repaired hashmap keys with isolated transpiler component
- define explicit component shadow completion gate
- Qualify final shared-verifier and setup-budget integration
- qualify complete canonical borrowing setup
- Retain native gate results and isolated missing-tool setup evidence
- Record paired consuming source admission and integrated evidence
- Record final integrated mutable-array and canonical seed evidence
- Record mutable-array target gates and strengthen post-failure alias controls
- Close metadata dependency found by actual wrapper linkage
- Qualify mutable profile decisions and preserve unsupported-shape refusals
- Connect shape-checked mutable arrays to managed LLVM and Wasm
- Document optional map key storage and isolated component acceptance
- Exercise consuming calls across source stages and authority refusals
- Check optional string payloads at native hashmap key consumers
- Record checked optional string hashmap key contract
- inventory current component shadow execution boundaries
- Lower exact named owner arguments through consuming source calls
- Link facts checkpoint to subsequent canonical text repair
- Document exact F64 token gates and delimiter compatibility
- define current component shadow inventory
- Record paired consuming source-call contract after runtime qualification
- Roundtrip canonical F64 operands through exact hexadecimal bits
- Record exact canonical F64 token contract before implementation
- retain borrowed-source runner prerequisite omission
- Qualify integrated consuming calls and native regression suite
- Record instrumented VM completion and canonical integration
- Preserve consuming-call gate and failure-path evidence
- Qualify integrated mutable runtime and profile gates
- Record qualified mutable runtime checkpoint without admission claim
- Prepare VM-policy mutable array storage and scalar runtime adapters
- Clarify same-child transfer and capacity wording
- Contract VM-matched mutable leaf-array adapters before admission
- Preserve binary64 operand bits in reconstruction facts
- Preserve precise call and unconnected-opcode refusal controls
- Record exact binary64 facts and nonfinite text boundaries
- qualify range arity with integrated native label repair
- Qualify consuming-call values, refusals, and failure cleanup
- qualify additive native-label integration
- record complete referenced-label and range qualification
- give measured compiler setup its own bounded deadline
- Connect exact single-owned-parameter consuming calls
- retain unsupported classifier control after ROT3 support
- record stale ROT3 unsupported-control prerequisite
- Record exact consuming-call runtime contract
- Qualify integrated private array eligibility checks
- register native referenced-label regression gate
- Record bounded array analysis acceptance and precision limits
- Analyze portable array write shapes without admitting execution
- Contract portable mutable array eligibility before runtime admission
- seal exact Stage2 setup timeout before bounded measurement
- contract native referenced label selection
- Qualify helper-owner admission on integrated runtime tools
- retain native range label prerequisite and passing codegen evidence
- Record complete paired helper-owner source acceptance
- record exact scalar comparison acceptance and limits
- qualify borrowed-source canonical setup before changing budget
- contract canonical Boolean comparison reconstruction
- contract exact range arity across source lowering
- Separate if grammar audit from semantic helper-owner refusals
- contract exact scalar comparison reconstruction
- Use checked if-expression grammar in helper-owner refusal control
- retain qualified scalar ROT3 reconstruction evidence
- qualify scalar ROT3 through selected native translator
- Qualify packed core integration against reconstruction merge
- Record packed scalar target and allocator acceptance
- Retain packed scalar identity with checked portable coercions
- Define portable packed scalar storage and coercion core
- register and record native scalar ROT3 gates
- contract native scalar ROT3 prerequisite
- record checked native ROT3 prerequisite
- contract scalar ROT3 reconstruction
- Admit exact helper-owned source locals without shadowing formals
- Record bounded helper-owned source admission contract
- qualify additive generic reconstruction integration
- retain exact generic arithmetic gates and relocation limits
- Record qualified helper-local runtime provenance evidence
- isolate Forth file evidence from terminal input
- define deterministic Forth evidence gate
- Record unchanged leaf runtime after main integration
- Record actual target boxed leaf ownership acceptance
- Add owned tagged leaf arrays and transactional promotion
- Define tagged leaf ownership and transactional array promotion
- contract exact integer generic reconstruction
- Preserve caller and helper-local ownership provenance
- record qualified component entry assertions
- declare reconstruction native runtime prerequisites
- retain bounded wide-product acceptance and tool pins
- define helper-local owner provenance prerequisite
- import parser bindings in component drivers
- retain component parser binding failure
- Record unchanged split runtime after reconstruction integration
- record corrected range source and ownership acceptance
- retain range arity evidence and exact source contract
- exercise the innermost range break target
- require one iteration at the maximum range endpoint
- define exact owned-source range loop semantics
- Record paired managed split-array ownership acceptance
- Tie private array tag to ISA and retain unsupported mutation guards
- Record remaining pre-admission split refusal controls
- Preserve prior split-global case as admitted ownership control
- Record split admission update to prior global refusal control
- Lower owned split arrays and read-only access on LLVM and Wasm
- Record exact array-tag integration correction
- Define managed split-array ownership and read-only admission
- contract portable wide-product reconstruction
- declare component lexer dependency explicitly
- retain component driver import failure before correction
- execute component assertions from driver entries
- record completed scalar truthiness reconstruction gates
- contract explicit component entry assertions
- retain truthiness producer pins and focused acceptance
- Record checked array allocation and integrated VM acceptance
- contract exact scalar truthiness reconstruction
- Check cumulative heap counters across array recovery
- Record cumulative heap-counter fixture correction
- Check array allocation before VM value publication
- Define checked VM array construction prerequisite
- Record unchanged runtime after source-borrow integration
- record merged integer-pair integration gates
- complete bounded variant array qualification
- retain finite array carrier acceptance evidence
- contract finite integer-array variant carriers
- Record native and Wasm string-array core acceptance
- Add transactional shared string-array runtime storage
- Define shared managed string-array ownership foundation
- record paired loop exit and ownership acceptance
- link loop exit scope and reconcile merged pair acceptance
- define exact owned-source loop exit contract
- record integer pair parity and adjacent acceptance
- define portable native integer pair semantics
- Record consuming replacement target and allocator acceptance
- Keep the remaining aggregate refusal fixture stack-balanced
- Lower consuming managed replacement with checked scratch ownership
- Define consuming managed replacement and scratch lifetime contract
- Record indexed reconstruction integration and completed unsigned scope
- Record indexed stack parity and pinned tool integrity
- Identify exact compiler commands in independent reconstruction gates
- Reconstruct checked scalar PICK and ROLL operations
- Record exact indexed stack reconstruction contract
- record integer-pair verifier acceptance and native boundary
- retain valid VM pairs and native refusal boundary
- Record checked replacement arithmetic and lifecycle acceptance
- retain separate native integer-pair coverage boundary
- Bound replacement output arithmetic and check result allocation
- Record checked replacement bounds and ownership prerequisite
- define exact integer-pair verifier contract
- Record primitive formatting parity and retained locale scope
- Lower primitive numeric strings with exact-tag fallback and cleanup
- Define managed primitive numeric formatting and fallback ownership
- record canonical explicit constructor qualification
- Record unchanged reconstruction source after generic union integration
- Record unsigned reconstruction acceptance and tool integrity
- Retain unsupported reconstruction and operand-count controls
- Reconstruct exact unsigned division and remainder
- Record exact unsigned division reconstruction contract
- record unchanged affine decision acceptance
- retain explicit constructor corrected acceptance
- retain explicit string constructor acceptance
- record explicit constructor contextual type prerequisites
- define explicit generic constructor grammar parity
- Record primitive formatting lifecycle and VM acceptance
- record integrated generic union acceptance
- Check primitive numeric formatting and release operand owners
- Record primitive numeric formatting lifetime prerequisite
- retain generic union paired acceptance boundaries
- select paired native translator consistently
- Require exact union return instances and retain native prerequisite
- Cover all admitted scalar generic payload tags in one module
- Test explicit empty-variant context and track parser syntax boundary
- Lower concrete plain generic union instances through exact context
- Retain declaration wire IDs and exact source instance checks
- Record exact generic union instance lowering contract
- Clarify case evidence counts
- Record managed ASCII case target and allocator acceptance
- Lower managed ASCII case conversion with consuming ownership
- Define managed ASCII case ownership and interning boundary
- Record unchanged native source after main integration
- Record final native scalar variant acceptance
- Preserve optional variant payload obligations at shared storage
- record native scalar variant carrier contract
- Record corrected case-conversion allocation acceptance
- Check case-conversion allocation and preserve interned-result semantics
- Record string interning distinction exposed by ordinary case controls
- Record checked case allocation prerequisite before managed lowering
- Record managed character parity and retained scope boundaries
- Match managed character bytes and release both operand owners
- Define managed byte access after VM operand ownership repair
- record prefix-conversion integration check
- retain passing canonical emitter setup acceptance
- retain complete canonical prefix-conversion acceptance
- retain bounded source-emitter setup measurement
- Record corrected character lifecycle and full VM acceptance
- Release character index operands after their final use
- Define character operand lifetime correction before managed admission
- Record paired trim acceptance and retained runtime boundaries
- retain qualified conversion declaration identity
- bound canonical emitter setup separately from program checks
- record measured canonical emitter setup contract
- Lower managed trim with consuming fresh-result ownership
- Define managed trim ownership and record char operand prerequisite
- record inferred prefix-conversion metadata gap
- record unsigned comparison parity and retained correction
- specify canonical string-to-float lowering
- Record unchanged predicate source after main integration
- Record managed predicate target and cleanup acceptance
- Lower managed byte predicates with matched ownership cleanup
- Define managed predicate semantics and refresh runtime status
- record unsigned comparison reconstruction contract
- record bitwise reconstruction parity and tool integrity
- record typed integer bitwise reconstruction contract
- Retain paired owner reassignment acceptance and refusal correction
- Record final legacy parser integration and Darwin endpoints
- Record legacy parser acceptance and unresolved general evaluator gate
- Cover strict special-value endpoints and retain evaluator failure
- Preserve portable prefix values and strict legacy endpoints
- Define legacy parser routes and checked endpoint policy
- record typed shift parity and stable tool hashes
- Preserve terminal disposal provenance at assignment sources
- record portable typed shift reconstruction contract
- record signed division parity and exact tool evidence
- Lower exact moves into consumed mutable resource locals
- Record exact consumed-owner reassignment contract
- record typed signed division reconstruction contract
- Record canonical scalar match integration and reconcile prerequisites
- record multiplication gates and precise compiler pins
- Record integrated parser package and target acceptance
- Record portable parsing evidence and open platform companions
- Parse binary64 strings exactly across canonical targets
- Define exact portable parsing and cross-host NaN policy
- Require nested expression-arm refusal and preserve prior outputs
- Lower exact scalar union expression results with scoped payload bindings
- Specify exact scalar expression-match lowering before implementation
- define total integer multiplication reconstruction contract
- Record native terminal assertion and unchanged source acceptance
- record total reconstruction arithmetic gates
- Recognize same-block false assertions as terminal native paths
- Specify same-block terminal false-assertion proof
- Lower canonical tuple values through NanoISA
- define canonical tuple lowering contract
- define total integer reconstruction contract
- retain additive inline-call integration gates
- Record corrected expression-arm scope and generic ownership acceptance
- record merged-prerequisite bootstrap and callback acceptance
- record functional emitter and Clang gates
- retain functional array acceptance and native dependency
- Record canonical scalar array transformation contract
- Restore exact checked payload metadata during native match emission
- Record native payload metadata restoration companion
- record final union and string integration gates
- Record integrated binary64 formatter acceptance and current test scope
- Bound non-block match payload symbols to their parsed arm
- Format binary64 exactly with portable managed integer arithmetic
- Define exact portable binary64 formatting and reference gates
- record exact float storage acceptance
- check precise float storage refusals
- Record expression-arm lexical endpoint prerequisite
- record integrated string trim acceptance
- define optional float call storage contract
- Record integrated scalar union acceptance and refusal coverage
- Lower exact non-floating managed formatting with ownership transfer
- Retain trim acceptance checkpoints and direct-return finding
- Classify direct trim returns as inline NanoISA builtins
- Record direct-return trim path before final builtin completion
- Record bounded scalar formatting and required floating dependencies
- retain ambiguous nominal union refusal after integration
- retain exact union identity and resource constructor controls
- retain union constructor typing order evidence
- record match payload visibility prerequisite
- record union constructor field order prerequisite
- bound scalar union source lowering acceptance
- Parse managed decimal strings with matched LLVM and Wasm cleanup
- Record integrated float array acceptance and sole record root control
- Lower exact trim results through canonical VM and native products
- record native union padding regression acceptance
- Retain full native and corrected source gate evidence
- Check inferred and contextual float array identities
- Record float array representation and focused acceptance
- Preserve float array element identity and native bit transport
- Record exact float array transport prerequisite contract
- Define managed decimal conversion and ownership contract
- Record integrated managed substring target gates
- define absent union payload inference boundary
- Lower managed substring with matched ownership and target cleanup
- Record matched managed substring lifetime and target contract
- Bind array companions to their producer image and record acceptance
- Record canonical string builtin typing and checked trim contract
- Lower exact filesystem artifacts with owned array copies and string snapshots
- Record array artifact companion provenance contract before repair
- Record native filesystem adapter and string lowering prerequisites
- Check VM substring clipping and allocation ownership
- Honor checked allocation in quoted exports and verify public boundary
- Record reviewed quoted export path in buffer failure contract
- Define checked VM substring bounds and allocation contract before repair
- Record exact filesystem artifact coverage before lowering
- Record checked export buffer acceptance and retained setup evidence
- Verify dynamic return and nested allocation-error ownership cleanup
- Record managed LLVM/Wasm ownership acceptance and remaining boundaries
- Lower managed string ownership and propagate errors through LLVM frames
- Record terminal pre-entry disposal defect before repair
- Add private managed module ABI and first-error lifecycle helpers
- Specify managed helper status and emitted frame cleanup protocol
- Record bounded reference process transport sanitizer acceptance
- record paired explicit resource path and authority acceptance
- Invoke reference evaluator directly with concurrent pipe transport
- Supply runtime globals for the exporter buffer test
- Preserve exporter buffers across allocation and formatting failure
- Record direct reference evaluator process and ownership contract
- model built NanoISA bootstrap tools
- record bootstrap fixture contract
- connect source ownership path contracts
- Record exporter failure and process transport contracts
- Record map allocation failure and recovery sanitizer acceptance
- require explicit reaching-edge comparison sequencing
- Propagate checked hashmap allocation failures without losing owners
- Record checked map allocation and ownership contract before code
- Record declared map ownership sanitizer acceptance and allocation followup
- Enforce declared map write tags before mutating VM contents
- Record exact declared map write contract before implementation
- define explicit borrowed resource path joins
- record paired return cleanup and refusal acceptance
- Pin runtime package generator and record integrated prerequisite gates
- Prototype reproducible native and Wasm runtime IR packages
- Consume string concat inputs transactionally and test retained aliases
- Define managed concat ownership and LLVM runtime packaging contract
- Record paired conditional type and publication acceptance
- Record shared enum arithmetic acceptance and exact remaining limits
- record explicit pattern disposal prerequisite
- Reject conditional arm errors before canonical publication
- Record conditional arm error propagation failure
- retain explicit resource path continuation
- Check current byte result guard and enum arithmetic edges
- Record current U8 result guard acceptance boundary
- Retain optimized native equality prerequisite from enum acceptance
- Lower enum scalars with exact shared LLVM and Wasm semantics
- Pin shared LLVM and Wasm enum scalar contract before lowering
- Preserve exact common conditional expression types
- Record conditional expression type loss in product gate
- define bounded borrowed source return paths
- state exact byte sizes in allocator reuse evidence
- record native and Wasm managed core acceptance
- Record optimized tagged equality sanitizer acceptance
- verify lexical intervals and record paired acceptance
- Guard tagged string pointer equality before content comparison
- record non-admitting managed runtime core child
- pin allocator target ABI instead of assuming host pointer width
- specify reclaiming managed-string runtime and teardown contract
- Pin native tagged equality guard contract before correction
- define borrowed lexical scalar source contract
- record record-array and complete product acceptance
- cover generated scalar storage bridge and existing replacement admission
- retain final scalar storage integration acceptance
- record final definite initialization prerequisite gates
- retain scalar initialization and authority evidence
- execute definite scalar initialization joins with owned roots
- retain exact owned transfer admission diagnostics
- record owned transfer diagnostic harness boundary
- Qualify typed enum coercions with merged optional scalar storage
- define scalar initialization meet and source dependencies
- Record complete native typed-enum gate evidence
- Retain typed enum scalar acceptance and remaining target boundary
- Coerce enum ordinals only at typed binary integer operations
- Pin operation-specific typed integer enum coercion contract
- record record-array scalar representation contract
- record current scalar backend integration checks
- record passing storage bootstrap and retained export hold
- record bounded literal-string target acceptance
- distinguish typed verification from runtime numeric tag errors
- Clarify measured tail-result gate wording
- Record U8 tail-result paired sanitizer acceptance
- Retain checked U8 results across native tail relays
- verify numeric consumers reject literal-string handles
- pair implicit literal results with retained array-result refusal
- retain unsupported heap signature refusal after literal admission
- define literal-string target transport and managed runtime dependencies
- Pin checked U8 tail-result assignment contract
- cover nested present scalar record projection
- Record complete native enum acceptance
- Retain enum boundary and sanitizer evidence
- Preserve enum scalar tags and generic numeric coercions in native C
- Pin enum scalar transport and coercion contract before implementation
- record typed projection review after fresh bootstrap diagnostic
- retain integrated bootstrap diagnostic and storage gates
- record integrated source control flow gates
- align completed scalar roadmap rows with merged evidence
- retain bounded source control flow acceptance
- cover shared calls and Boolean loop state
- define ownership-preserving source branch and loop contract
- record scalar roadmap reconciliation contract
- Reconcile merged harness prerequisite and numeric integration evidence
- Record full numeric union acceptance with corrected standalone harness
- Retain standalone map harness failure from full native integration
- Retain numeric union solver and optional-storage compatibility evidence
- Check both call-site orders for numeric parameter storage
- Represent proved numeric union payloads without exact kind conflation
- Pin explicit numeric union storage invariants before implementation
- record corrected standalone map harness gate
- Supply invariant hook in standalone native map harness
- record integrated nested source borrow acceptance
- record standalone map diagnostic hook regression
- record scalar global lifetime target acceptance
- retain nested owner move and scope exit boundaries
- define checked nested source ownership and path bounds
- define bounded LLVM and Wasm scalar global lifetime
- record final invariant diagnostic acceptance
- retain native diagnostic evidence and scope
- Cover ordinary map and numeric helper invariant diagnostics
- Report generated function and line before native invariant aborts
- Record complete bounded boxed arithmetic gates
- record integrated generic numeric target acceptance
- Check typed consumers and retain boxed arithmetic acceptance
- Preserve checked boxed arithmetic result tags in native C
- define generic numeric LLVM and Wasm semantics
- define native invariant diagnostic acceptance
- Record boxed arithmetic and scalar union shape boundaries
- Retain strict arithmetic refusal and sanitizer acceptance evidence
- record paired multi-parameter source borrow evidence
- Preserve known float promotion in generic native arithmetic
- Record bounded native generic arithmetic contract
- retain both alias orders and duplicate formal refusal
- record shared profile acceptance and remaining boundaries
- define shared verifier profile admission boundary
- clarify scalar storage gate chronology
- Reconcile bounded roadmap milestones with merged acceptance evidence
- define multi-parameter borrowed source admission
- record paired borrowed-name acceptance
- retain final storage gates and unresolved compiler startup
- check borrowed helper scalar name intervals
- retain enum precedence and cross-frontend naming evidence
- Record bounded two-surface reconstruction finding and integrated evidence
- distinguish borrowed names from remaining reconstruction work
- Require declared entry and preserve advisory name identity in reconstruction
- record exact declared enum naming contract
- define borrowed-source lexical name intervals
- retain late optional projections at typed array writes
- Verify irreducible graph refusal preserves both source outputs
- record union naming gates and separate frontend boundaries
- Recover typed scalar regions into executable C and NanoLang
- identify integrated DEBUG transport checkpoint
- record integrated checked source borrow acceptance
- require standalone owned assertion exit status
- retain optional scalar storage repair evidence
- record declared union native naming contract
- record paired source borrow acceptance and advisory-name boundary
- retain explicit owned entry requirement in source profile
- pin initial straight-line source borrow grammar
- record imported union acceptance and naming boundary
- Define bounded executable scalar reconstruction contract
- carry projected scalars through typed consumers
- honor Darwin SDKROOT selection
- retain generic formal control and separate nominal naming failure
- record imported union declaration binding contract
- Record exact source DEBUG roundtrip and allocation evidence
- retain integrated callback gate evidence
- retain mixed scalar record projection failure
- record C-seed union callback acceptance
- Require real DEBUG entries in paired C-source roundtrip controls
- record C-seed union callback metadata contract
- Check assembler DEBUG append failures preserve publication boundary
- record optional scalar aggregate storage acceptance
- Preserve advisory DEBUG entries in canonical text and checked conversion
- record integrated optional read acceptance
- Define advisory DEBUG canonical text transport contract
- verify optional native array reads across consumers
- retain exact constructor context acceptance boundaries
- retain parenthesized constructor value contexts
- Record paired local-name producer and allocation cleanup evidence
- Release assembler module when startup buffer allocation fails
- pin nominal constructor argument context contract
- define current optional scalar array read contract
- Record assembler startup allocation cleanup prerequisite
- Check local-name consumer bounds and marker allocation cleanup
- verify native total integer boundaries with sanitizers
- Emit lexical names from paired ordinary NanoISA frontends
- Retain and interpret optional lexical local-name intervals
- Track source-map canonical text gap separately from lexical names
- record total native integer arithmetic contract
- Record optional lexical local-binding metadata contract
- complete bounded native host string inventory
- verify discarded union payloads and preserved outer bindings
- Record integrated advisory metadata acceptance evidence
- pin final native host string inventory contract
- Check public legacy refusal and synthesized source-key stability
- Retain advisory metadata through NanoISA module and text transport
- record filesystem path cleanup and NULL acceptance
- cover callable entry and resumed owned assertion failure
- record paired owned assertion and cleanup acceptance
- specify owned entry and borrowed-helper assertion lifecycle
- require owned assertion terminal cleanup before source admission
- define source borrow and owned assertion prerequisites
- define underscore payload discard acceptance
- record filesystem path result ownership contract
- verify nonfatal unreachable warnings across compiler stages
- Record advisory module metadata transport contract
- record passing empty diagnostic field acceptance
- Keep unreachable-code diagnostics at warning severity
- Specify nonfatal unreachable warning acceptance
- Record multi-parameter alias execution and integrated acceptance
- verify first diagnostic append through empty record fields
- record empty diagnostic field acceptance audit
- Record post-underscore integration acceptance
- Verify multi-parameter legacy metadata and exact descriptor bounds
- Record integrated artifact cleanup acceptance and retained failures
- Bind and execute bounded batches of caller reference descriptors
- record integrated underscore binding acceptance
- Preserve checked loop ownership and isolate legacy par-let warning
- track legacy C exporter cutover boundary
- retain distinct underscore pattern semantics boundary
- record checked loop metadata emission prerequisite
- define lexical underscore native binding contract
- Propose bounded multi-parameter caller alias contract
- Validate artifact cleanup failures and retain optional helper references
- Record final caller integration and translator gates
- Record measured one-parameter caller-reference acceptance
- Add explicit provider cleanup for artifact string results
- Execute checked caller references in paired VM and native helpers
- retain scalar comparison parity and exact remaining scope
- Record artifact string caller audit and explicit cleanup proposal
- track Darwin SDK and libffi warning
- record generic scalar comparison compatibility contract
- Bind checked caller places into affine helper analysis
- retain final scalar join integration evidence
- record native scalar join acceptance and boundaries
- preserve single scalar tag boundary at joins
- define scalar void join boxing contract
- Define bounded caller-origin reference contract before implementation
- retain string allocation failure and cleanup evidence
- Document verified bounded nested reference execution
- record scalar string allocation failure contract
- retain complete native regression evidence
- record byte formatting evidence and allocation followup
- Execute nested owner paths and region-scoped reborrows
- record decimal byte string conversion contract
- record verified byte scalar gates and remaining boundaries
- check byte call guards and retain string conversion boundary
- Retain bounded immutable ownership paths alongside version one contracts
- Define nested reference path transport and reborrow contract
- record unsigned byte scalar backend contract
- Preserve LLVM integration and final reference gate evidence
- retain failed-worklist verification evidence
- Record integrated same-frame reference acceptance
- record fail-fast lowering worklist contract
- Record shared implicit return execution and instrumented translator gates
- Lower zero-result calls and declared implicit exits through LLVM
- Record paired reference gates and suspension boundaries
- Record shared implicit scalar and void return admission contract
- Execute verified same-frame references against actual owners
- Preserve native entry boundary and record final implicit return gates
- Clarify projected global scope
- Check empty void entry and caller operand preservation
- Retain implicit return gate evidence and shared LLVM continuation
- Resume ordinary implicit returns through shared return cleanup
- define auxiliary backend reference cleanup contract
- record complete inferred-local integration evidence
- Persist projected global VM parity
- Close nested record-array global shapes
- Record declared-result implicit return and caller resumption contract
- Record integrated scalar and owned-runtime regression results
- Define same-frame reference instruction and lifetime contract
- record contextual enum integer-array prerequisite
- record checked enum-member inference prerequisite
- record defensive local lowering error-state contract
- record checked map access inference prerequisite
- record ordinary NanoISA local inference contract
- Record scalar truthiness execution and explicit join boundary
- Lower eager scalar truthiness and explicit native void values
- Record scalar truthiness parity and separate U8 numeric contracts
- Record integrated VM normalization ownership checks
- Resolve exact VM path normalization builtins with owned results
- record owned-runtime integration with F64 and Wasm gates
- record reviewed integrated owned-runtime acceptance
- Keep owned execution closed and local moves failure-atomic
- Execute verified standalone owned transfers in VM and native C
- define paired standalone owned-transfer runtime contract
- Validate shared F64 lowering through freestanding Wasm
- Record bounded native compiler full-source fixed point
- Record exact VM path-normalization alias contract
- Lower typed F64 and checked scalar casts through LLVM
- Record typed LLVM float and checked conversion contract
- Keep aggregate accounting helpers warning-clean
- Record integrated Wasm and LLVM execution gates
- Translate verified scalar NanoISA to freestanding Wasm
- Document paired float record transport acceptance
- record serial passive owner-call acceptance
- avoid reserved effect keyword in serial call fixture
- define bounded serial passive owner calls
- Record freestanding scalar Wasm translator contract
- Close LLVM scalar entry and return semantic boundaries
- Translate verified scalar NanoISA directly to LLVM IR
- Record verified scalar LLVM translator contract
- Separate nested projected record-array shape acceptance
- Exercise supported projected float and record-array globals
- Preserve float fields in NanoISA aggregate transport
- Retain exact record-array globals in nvm2c
- Record integrated scalar flow frontend acceptance
- record integrated owned-transfer and compiler-seed gates
- Encode owned transfers and connect affine verifier dataflow
- Assert shadow reset directly and retain discard-local boundary
- Define exact float aggregate transport acceptance
- allocate owned transfer wire and verifier contract
- Carry inferred scalar flow types into shared let lowering
- Record complete legacy conversion and helper gates
- Compare flow inference and lexical shadowing in both bytecode producers
- Keep optional host string helpers portable and record calculator checks
- Preserve both additive test target sets after merge
- Align interpreter and C emitters with checked float conversion
- Retain scalar flow graphs and stable serial lowering in both frontends
- Track missing C-seed string-to-float helper
- Track exact owned builtin host strings and copied facade snapshots
- Record exact host string adoption and borrowed artifact boundary
- Define legacy conversion alignment acceptance
- Verify checked conversion after integration under GCC and Clang
- Define checked float-to-int conversion across NanoISA producers and execution
- Analyze scalar bytecode joins and affine parameter observations
- specify bounded affine bytecode dataflow acceptance
- Record canonical scalar cast and host-result acceptance boundaries
- Record complete bounded map byte-debt validation
- Require explicit checked aborts for map accounting overflow
- Record integrated map byte-debt lifetime validation
- Batch native map collection using checked retained-byte debt
- Record checked native map byte-debt contract before implementation
- Record scalar flow frontend dependency and ordering contract
- Define checked NanoISA float-to-int conversion contract
- Verify local affine transfers and nested borrow region state
- order affine instruction provenance before execution
- Resolve flow source IDs into verified passive graph records
- Record structured flow marker contract before implementation
- Record integrated calculator ABI gates and float cast boundary
- Measure map-read collection cost on bounded ordinary roots
- Retain bounded native compiler timeout and artifact integrity evidence
- Pin native compiler acceptance after facade closure repair
- Verify calculator ABI and current emitter result boundaries
- Verify retained par calls across native stages and canonical bytecode
- Preserve closed scalar calls in checked par frontend emission
- Preserve preparatory scalar par frontend work pending callable compatibility
- close every explicit NanoISA host dependency list
- record remaining NanoISA explicit host-source closure
- Add exact strlen and atan native host adapters
- Record calculator host ABI boundary before implementation
- Keep generated float helpers warning-clean
- record reference parameter and root metadata contract
- Link retained layout implementation into the NanoISA facade
- Constrain typed integer record projections
- Retain canonical seed dependency failure before native acceptance
- Record bounded native full-source acceptance after aggregate reclamation
- Reclaim unreachable native aggregate owners at published-root safe points
- record complete layout transport prerequisite
- Require paired arctangent execution after verifier integration
- Lower native float conversion using actual scalar tags
- Record native aggregate pool retention design boundary
- define ordered NanoISA reference semantics prerequisite
- Preserve callback parameter signature metadata
- Validate callable block membership after all node proofs
- Retain native self-compilation resource boundary after string repair
- Record fresh bounded native self-compilation with string reclamation
- Record final NanoISA integration checks for nested borrow places
- Verify closed scalar calls before admitting passive nodes
- Validate integrated nested borrows and restore allocation failure gate
- Record stale ownership allocation harness repair before implementation
- Track nested resource borrow places and preserve actual field addresses
- record current-main shadow cutover integration gates
- track indexed NanoISA module introspection
- record full compiler VM-shadow fixed point
- Record nested borrow place identity and overlap acceptance before implementation
- Document native string adapter lifetime boundary
- Resolve structured par markers into verified passive records
- Reclaim unreachable native strings at published-root safepoints
- record native string retention audit and repair contract
- track native wrapper check string-data parity
- Track par frontend and authoritative assembler offset prerequisites
- preserve native host compiler identity queries
- retain bounded native self-compilation evidence
- Record bounded full native compiler generation acceptance
- Separate declared native host artifacts from forbidden AST-to-C bootstrap work
- Check unsupported guard tags with matching declarations
- Verify executable entry guards for passive scalar inputs
- Specify versioned guarded passive scalar inputs before implementation
- Record final raw-emitter and paired borrow acceptance
- Preserve read-only host cache validation under native code-generation guard
- Keep bootstrap host artifact identity stable while enforcing compiler guard
- Use instruction-relative branch targets for passive metadata
- Track passive branch target compatibility repair
- Refuse raw NanoISA field writes until reference lowering exists
- Record raw NanoISA field-place refusal gate before lowering
- Record integrated paired exclusive borrow evidence
- Distinguish observed compiler tests from formal proof
- Reject native compiler calls during VM bytecode fixed-point generations
- Distinguish heap publication evidence from resolved collector assertion
- Track supported scalar floats and retain aggregate refusal coverage
- Record sole focused shadow failure after facade integration
- Record remaining VM shadow prerequisites after filesystem repair
- Route canonical bytecode publication through VM shadows
- Record canonical bytecode shadow cutover acceptance
- Publish exact seeded and canonical native compiler product proof
- Record bounded refreshed native compiler acceptance evidence task
- Record complete integrated float formatting parity
- Record paired native-stage float formatting evidence
- Preserve source float formatting across native and NanoISA lowering
- Plan exact float formatting parity across compiler paths
- Record final integrated float gate after VM and branch repairs
- Implement exclusive scalar-field references with paired overlap guards
- Record integrated float parity and default bootstrap acceptance
- Record direct-return float checks and Stage2 assembly parity
- Reject float call results that disagree with declared return types
- Record float call-return type refusal requirement
- Keep direct float formatting returns on builtin lowering path
- Record direct float formatting return coverage
- Retain scalar float values and unary provenance in NanoISA lowering
- Record float unary provenance and shadow lowering prerequisites
- Record borrowed callback ABI gap before paired guard repair
- Retain initialization refusal and completed true-branch gates
- Verify both conditional polarities against VM truthiness
- Document and gate native true-branch parity
- Record repaired supervised compiler shadow acceptance
- Preserve native true-branch flow and representable VM truthiness
- Retain debug stack context when VM assertions fail
- Record native true-branch control flow and parity acceptance
- Restore outgoing counts before deferring trial-deleted VM roots
- Plan preservation of deferred VM collector edge counts
- Verify unordered float contracts and record complete native gates
- Exercise held borrows through supported paired branch expressions
- Publish updated VM heap edges before releasing previous owners
- Lower typed float operations and checked scalar native transport
- Record typed native float semantics and transport prerequisites
- Record borrowed interpreter identity and lifetime proof
- Retain borrowed interpreter record identity without owning caller storage
- Retain borrowed interpreter record identity without owning caller storage
- Record integrated shared-reference gates and copy regression
- Order explicit field places before exclusive reference mutation
- record completed default-budget symbol lookup checks
- Document symbol lookup timing and preservation boundaries
- Release owned import tracker containers during environment teardown
- Preserve shared-reference metadata in copied postconditions
- Index interpreter symbol names while preserving lexical scope restoration
- Record measured shadow lookup cost and index invariants
- Record paired shared-reference acceptance checkpoint
- Implement call-scoped shared references to fixed scalar resource records
- Record paired empty-array append acceptance
- Retain integrated native range bootstrap evidence
- Infer empty append receivers from supported value types
- Snapshot self-hosted native range bounds before loop binding
- Retain focused range checks after main reconciliation
- Verify facade imports with borrow parser prerequisite
- Record integrated range parity and remaining shadow boundaries
- Keep range bound temporaries hygienic and retain next shadow blocker
- Lower NanoISA range loops with scoped counters and ordered bounds
- Record C-seed loop binding restoration before range parity
- Record focused verification after borrow parser integration
- Record passing compiler products and independent shadow deadline evidence
- Record static baseline and initial compiler gate result
- Move native record locals to invocation-owned heap frames
- Record paired file facade artifact acceptance
- Order real shared and exclusive borrow semantics before wider shapes
- Lower declared NanoISA file assembly and disassembly imports
- Record guarded borrow annotation evidence and remaining semantics
- Preserve borrowed function referent signatures in parser metadata
- Retain guarded borrow parameter annotations across both parsers
- Record paired filesystem artifact validation
- Record paired call-scoped borrow implementation prerequisite
- Require LLVM and Wasm in selected full-roadmap v5.1 scope
- Retain typed filesystem artifact imports in NanoISA lowering
- Record remaining full v5.1 acceptance gates and stale evidence
- Record returned-map gates and portable free boundary
- Record filesystem artifact ABI closure prerequisite
- Retain returned map metadata and order native map arguments
- Retain temporary frame capacity in NanoISA global initialization
- Plan retained map result metadata and ordered argument evaluation
- Record native map lexical cleanup gates and remaining lifetime work
- Record integrated callback call-context acceptance
- Supervise verified standalone VM shadow execution
- Keep native match-arm cleanup within lexical scope
- Record self-hosted shadow API validation and initializer continuation
- Retain precise full compiler shadow refusal and range-loop continuation
- Document shadow module selection and supervision boundary
- Lower selected bound-parser shadows into a separate NanoISA module
- Plan bound-parser NanoISA shadow module lowering
- Record standalone VM shadow supervision prerequisite
- Compare nominal record identity for indirect literal arguments
- Retain indirect callback contexts and check qualified signatures
- Plan reviewed lexical map cleanup recovery and lifetime boundary
- Record paired resource callback boundary evidence
- Keep callback values separate from resource transfer contracts
- Record phantom callback classification prerequisite
- Guard generic resource callback transfer boundaries
- Plan generic resource callback ownership boundary
- Record full bootstrap evidence for generated metadata initialization
- Initialize generated list parameter metadata before extraction
- Record generated list signature initialization regression
- Keep generated map root helpers warning-clean
- Record integrated generic record field validation
- Document compiled signature ownership and tested call boundary
- Retain recursive callback metadata through compiled modules
- Plan recursive compiled module signature metadata
- Gate ordinary generic callbacks across compiler stages
- Check complete concrete union identities on typed record reads
- Retain concrete union metadata on record field reads
- Compare and lower retained function signature annotations
- Verify record growth after integration
- Record concrete record field-read identity prerequisite
- Close measured VM bootstrap budget acceptance
- Verify full VM compiler bytecode convergence on pinned source
- Plan reproducible VM bytecode fixedpoint acceptance
- Record completed native record growth gates
- Track realloc ownership and retain the independent native parser stack boundary
- Grow native record arrays with checked owned storage
- Preserve concrete generic union types in native record fields
- Plan paired concrete generic record-field native layouts
- Track Darwin shadow deadline regression
- Record final integrated global ownership boundary acceptance
- Record integrated concrete classifier and global boundary gates
- Repair resource flow allocation harness
- Preserve concrete union identity in selfhost callback types
- Avoid scalar ownership scans and isolate classifier shadow fixtures
- Record integrated shared classifier validation
- Share declaration ownership across compiler lowering paths
- Plan shared ownership classification for shadow generation
- Record both compiler product gates after collection scheduling
- Isolate the next native compiler failure at record array capacity
- Trace native roots only when collectible owner allocation creates debt
- Record integrated signature storage validation
- Record compiler product acceptance and remaining scan scheduling cost
- Own complete generic annotation trees in parsed function signatures
- record fixed record generic ownership classification prerequisite
- Retain the original translator as a scaling comparison control
- record explicit global resource boundary gates
- Index native roots and mark each owner once per collection
- Precompute selfhost global declaration ownership once
- Plan declaration ownership precomputation before lowering
- record integrated generic transfer acceptance
- preserve canonical selected array repair evidence
- Record integrated compiler product acceptance
- Record native full compiler root tracing cost
- Mark tested nominal bounds companion complete
- sequence explicit global resource ownership boundary
- Retain selected generic array metadata before boundary checks
- Record bounded VM bootstrap performance follow-up
- Require the selfhost emitted compiler to produce native NanoISA products
- record restacked generic transfer focused acceptance
- allow ignoring an ordinary selected sibling payload
- preserve selected generic array context gate failure
- Record nominal bounds parity and refusal evidence
- Preserve map field types and reject invalid operations before publication
- Declare parser nominal type counts in selfhost NanoISA
- Track selfhost nominal type count declarations
- retain explicit rejection of guarded generic owned matches
- Record signature repair proof and next native reconstruction boundary
- record aggregate match emission prerequisite
- Reject incompatible map tags at declared boundaries
- Clear undeclared parameter tags after signature pool rewind
- Remove unused map literal metadata and record final checks
- Report function assembly allocation and symbol failures explicitly
- Preserve compiler assembly literals and grow checked symbol tables
- Preserve tagged projected strings at forward native stack joins
- sequence generic transfer constructor contexts before acceptance
- Check empty map value extraction representation
- Carry checked map constructor types through declared contexts
- Record map gates and isolate fresh compiler join blocker
- Prove tagged map comparisons preserve VM behavior
- Preserve checked map globals and tagged map lifetime roots
- record combined selected pattern and constructor gates
- Record full compiler progress to assembly publication
- distinguish C-only constructor control in combined gate
- record integrated generic pattern gates and transfer dependency
- Reject mismatched typed map boundaries and record sanitizer evidence
- record native union context validation and limits
- Document typed map parity and explicit backend boundaries
- Preserve string-valued map types and expected constructor contexts
- Record integrated generic constructor validation
- Record prefix suffix compiler progress and string-map continuation
- Record prefix and suffix bytecode parity evidence
- Lower typed string prefix and suffix operations in NanoISA
- record integrated native compiler bytecode product
- Retain concrete native union constructor contexts
- require NanoISA output from the generated native compiler
- Record final alphanumeric gate and compiler continuation
- Record exact character classification parity evidence
- Bind is_alnum to the exact existing boolean host contract
- Record string concat parity and next compiler lowering boundary
- Lower typed string concatenation through the shared NanoISA emitter
- record paired instantiated ownership acceptance and next prerequisites
- record integrated primitive List field validation
- Record integrated assembly publication validation
- Lower exact assembly publication status and diagnostic artifact calls
- record instantiated ownership checkpoint and remaining gates
- Preserve concrete payload identities and unresolved ownership guards
- Preserve nested generic native specialization identity
- preserve unresolved generic payload ownership boundary
- record isolated nested annotation validation
- Keep native module metadata when root sources live outside the repository
- verify recursive generic annotation metadata and cleanup
- track recursive generic annotation parsing
- Record current integrated native compiler acceptance
- Retain concrete generic ownership identities and payload classification
- Convert projected string arguments into inferred parameter storage
- track nested generic annotation prerequisite
- Capture native record appends with declared array storage
- Record artifact lowering parity and native bootstrap evidence
- Preserve module ownership and exact artifact identities in NanoISA lowering
- Expose immutable module artifact builds to the compiler host
- Record native module link regression and bootstrap evidence
- track instantiated ownership metadata prerequisite
- reconcile native bridge task evidence (#443)
- Link module objects before libraries and avoid duplicate builtin sources
- verify guarded ownership boundary and integrated transfer gates
- Retain record identity on checked array projections
- Record independent current compiler shape rejection without weakening the gate
- Validate raw array read tags and preserve full-width missing values
- Track full-width tagged native array read parity
- Preserve enum scalar metadata in array access and native storage
- track direct-call match identity prerequisite
- Keep runtime PCH markers from vetoing module builder self capture
- Snapshot exact compiler module artifact facade results in native AOT
- Track exact native module artifact facade adapter
- Record integrated nominal layout and pattern validation
- Require mixed nominal layout regressions in unit gates
- Preserve primitive runtime list typedef identity in ordered layouts
- Order native record and union definitions by complete-value dependencies
- Track mixed native nominal definition ordering
- Expose the paired selected ownership gate without claiming acceptance
- Track selected nongeneric payload ownership across complete matches
- Record final union literal integration checkpoint
- Record passing integrated union literal context gates
- Retain concrete union payload context during native literal emission
- Plan shared concrete union literal emission context
- Reject full-width invalid tagged native array updates
- Keep selected-pattern gate in GNU make implementation
- Release returned record arrays and character strings after native entry
- Check complete qualified selected-variant patterns before ownership transfer
- Order selected union transfer prerequisites and paired acceptance
- Check concrete union record-array payload context
- Lower boolean arrays and validate typed append operands
- Lower typed filled arrays with ordered operands and count guards
- Evaluate native filled-array operands once before the count guard
- Retain tagged local storage across scalar assignments and call parameters
- Check fixed nominal record-array assignment contracts
- Resolve nested field facts before rejecting native global stores
- reconcile v5.1 task evidence (#420)
- Bind character classification imports to exact native host contracts
- Keep selected-variant transfer as an explicit separate obligation
- Record paired fixed-array ownership gates and follow-up literal context
- Lower string_from_char through its existing host contract
- Lower typed list replacement through the existing array ABI
- Classify fixed union array ownership and reject hidden collection boundaries
- Preserve primitive array identity across tagged call parameters
- refresh v5.1 release guidance
- Plan fixed union collection classification and transfer dependencies
- Construct native record-array literals with ordered value snapshots
- Record final payload gates and explicit tuple ownership boundary
- Record integrated payload gates and preserve Makefile formatting
- Verify field setters after C-seed nested-array repair
- Lower declared enum values from preserved compiler AST
- track typed array field mutation
- Reject invalid VM array-update indices with complete cleanup
- Preserve nominal array elements through direct record projection
- Preserve concrete union payload annotation ownership and substitution
- move full roadmap release to v5.1
- Preserve checked boxed indices in native array updates
- Lower scoped unsafe blocks with lexical bindings and exact termination
- Record selfhost global boundary and guard absent source metadata
- Bind purity global reads to retained source ownership
- Verify extern purity boundaries and record unresolved native prerequisites
- Reject explicit extern collisions in closed purity summaries
- Check closed transitive purity in both frontends
- Lower string-int map fields in finite records
- Keep one canonical artifact-binding roadmap entry after integration
- Bind native NanoISA facade imports with typed string snapshots
- Record compiler AOT artifact binding regression and required gate
- Plan concrete union payload metadata prerequisite
- execute enum metadata across bootstrap compilers
- track selfhost enum declaration metadata
- Record main401 integrated generic acceptance
- Lower finite record arrays required by compiler symbols
- Record integrated generic ownership conformance checkpoint
- Traverse ordinary union constructor fields in ownership checks
- track passive metadata text preservation
- Lower finite nested compiler records and typed list fields
- Retain inline union identity in ownership flow
- Check ownership across ordinary self-hosted match branches
- Report precise canonical NanoISA lowering failures
- Preserve generic union formal scope through ownership and native emission
- Preserve computed scalar array element tags
- Preserve scalar array fields through NanoISA records
- track global initializer type context repair
- Infer typed array and list element access results
- Use executable reachability for canonical NanoISA output
- Lower ordered NanoISA globals and preserve initializer dependencies
- Record generic conformance and retained compiler AOT blocker
- Record compiler AOT artifact binding regression and required gate
- Build qualified type names portably
- Report precise NanoISA refusals and fix Clang helper warnings
- track passive eligibility metadata slice
- Preserve concrete union payload types and reject unsupported generic owners
- Select explicit executable NanoISA call closure without dropping roots
- Add paired generic payload and ownership boundary regressions
- Record paired generic payload prerequisites and ownership boundary
- Initialize generic type metadata before nominal traversal
- Decode and escape source strings for NanoISA assembly
- Record generic constructor and payload substitution blockers
- Track concrete generic ownership prerequisites before implementation
- Preserve scalar array results and declared literal element types
- Keep mixed-array push helpers valid under strict C warnings
- Link nominal identity support into NanoVirt runtime wrappers
- Record native module identity acceptance and foreign ABI boundaries
- Record passing canonical NanoISA route acceptance
- Cover ordinary calls within imported module identities
- Check distinct module owners and record native compatibility evidence
- Supply native string prefix runtime required by emitter bootstrap
- Route checked canonical frontend to explicit NanoISA output
- Lower string-to-integer conversion in self-hosted NanoISA
- Resolve module-bound calls in NanoISA lowering
- Bind colliding module records through both frontends and native emission
- track map constructor diagnostic mismatch
- Lower string-keyed integer maps in self-hosted NanoISA
- record successful emitter build diagnostic defect
- track emitter source preservation
- Share NanoISA lowering through parsed-program entrypoint
- Lower explicit scalar host imports in self-hosted NanoISA
- Check shadow failure when temporary storage is unavailable
- Exercise concurrent NanoISA facade shadows and cleanup
- Give NanoISA facade shadows exclusive temporary directories
- State module verification and linking boundaries precisely
- Publish verified NanoISA modules atomically from driver
- track inline union match metadata repair
- prepare v5.0.1 release (#362)
- Fix lexical callee capture lookup
- Respect lexical function bindings over global callees
- Capture mutable native callees before their arguments
- Preserve source order for ordinary native call arguments
- Lower scoped break and continue in self-hosted NanoISA
- Infer scalar expression types in self-hosted NanoISA lowering
- Separate module declaration registration from imported struct lookup
- Lower zero-result functions and calls in self-hosted NanoISA
- track VM and interpreter callee snapshot defect
- Pin failing cross-module affine identity acceptance and repair order
- Support bool fields and flat-record results in NanoISA emitter
- distinguish existing presentation from full v5.0.1 acceptance
- state unfinished v5.0.1 architecture gates in README
- Track module-owned affine classification continuation
- track bytecode compiler guest argument prerequisite
- require full NanoISA roadmap acceptance for v5.0.1
- isolate release documentation acknowledgements
- Adapt native root tracing to the released 5.0 ABI
- Preserve live native roots across map reclamation safepoints
- record PR359 baseline regression before repair
- Audit native call argument evaluation order across backends (task_8bee9e1410ad44c2ab714b8dab98fdfa) (#359)

### Fixed
- preserve host-selected POSIX features before evaluator headers
- unbox boxed record projections at scalar union match joins (#1061) (#1063)
- pass exact Make link flags to artifact acceptance
- select exact bounded RISC-V argument register names
- define arithmetic ranges and checked publication
- match the runtime bridge scalar FFI carrier
- initialize private mixed root source location
- distinguish private mixed layout allocation refusal
- publish scalar LLVM target ABI before optimization
- preserve finite byte branch carriers and isolate native controls
- refuse ambiguous counted function names in private plan
- use typed epoch timing in remaining examples
- retire fresh empty-match temporaries and scoped metadata
- preserve C-seed binary operand grouping
- bound private rescans and flat array content
- guard private origin result boundaries
- seed Game of Life through typed epoch timing
- avoid reserved byte name in parser UTF-8 helper
- explicitly refuse service nodes in exhaustive inference
- complete service AST list runtime provider closure
- preserve caller flags in assembler capture builds
- validate service UTF-8 and bound lambda hoist cleanup
- retain declared generic return facts in match coverage
- retain unknown authority for partial service claims
- retain explicit ownership of checker metadata allocations
- own and release copied union metadata independently
- retain named literal identity in tuple and group heads
- parse record-first tuples through the expression path
- narrow native TCO aggregate admission
- preserve native TCO bindings
- emit selfhost byte conversion runtime
- lower scalar u8 in selfhost C
- retain void local assignment materialization
- preserve selfhost U8 parameter tags
- resolve declared push values past retained checker placeholders
- retain declared push result and call identity in canonical emission
- publish inverse conversion only after complete CODE copy
- separate declared push native symbols from retained runtime helpers
- preserve declared array_push identity through checking and native calls
- contain incomplete legacy CODE bridge publication privately
- preserve ambiguous hosted reader failure classification
- retain structural signature bounds in private CODE preparation
- exclude closing Forth string delimiter from output
- consume the Forth countdown demo argument exactly once
- prepare exact owner parameter tags without input mutation
- keep one owner-array profile guard
- refuse File claims before wrapper staging
- restore Forth SEE NanoISA provider closure
- preserve caller state on direct owner core refusal
- validate the owner array routing envelope
- charge successful array capacity growth
- retain exact locations for every origin obligation
- fit reader diagnostics within CUDA buffer
- check source reads before module publication
- require complete OpenCL kernel argument lists
- preserve OpenCL buffer identities through retirement
- retain exact GPU rollback bracket failure cause
- retain bounded per-buffer GPU release outcomes
- route installed match guard refusal
- use opcode-relative branch targets in private proof
- keep opaque owner fields within qualified scalar subset
- retain managed initialization and combined cell budgets
- retain the exact FLOAT tag in owned source descriptors
- preserve borrowed leaf and incomplete descriptor boundaries
- lower owned native binary64 scalar operations
- avoid reserved byte alias in ownership type scanner
- bound visited transitive owner routing and inspect concrete payloads
- refuse public C record spread before dropping its base
- emit native array slice helper from the selfhosted transpiler
- isolate boolean text helper and exact builtin dispatch
- refuse unqualified for-loop lowering before publication
- validate exact union constructor owners before emission
- bound forward DFS stack without native slice helper
- guard unsupported storage kinds and nominal declaration order
- refuse named callable values without public C storage ABI
- cover registered array-producing and consuming calls
- refuse unqualified array storage and call contexts in public C
- bound combined instruction and record field analysis storage
- honor public C entry option and refuse unimplemented profiles
- preserve logical operand control completion in interpreter
- emit conditional canonical source boolean operands
- short-circuit exact source boolean operands
- propagate lifted operand completion to statement tails
- resolve exact dotted union result constructors
- retain foreign record identity through selfhost AST copies
- retain exact embedded arithmetic helpers in strict builds
- reset nominal result context after planning
- preserve exact declared union result identity
- restore match arm lexical binding scope
- lower total guarded matches with scoped fallthrough
- retain exact exhaustive match termination
- name exact union payload copies in standard C
- preserve untyped lexical bindings in array call selection
- select legacy array operations for declared call results
- sequence and retain checked concatenation results
- scope owned readiness to required execution
- retain exact numeric array types and generic VM arithmetic
- retain exact string length result typing
- close owned string admission predicates
- preserve portable integer conversion snapshots
- require constants before owned core execution
- keep owned string admission bounded
- apply binary64 helpers to array leaves and preserve broadcast order
- retain shared formatting helpers under strict Clang
- protect string question marks from C trigraphs
- normalize literals through the shared source decoder
- compare exact strings with ordered operand snapshots
- preserve signed nonfinite output and conversion aliases
- guard optional variant field name metadata
- retain scoped field declaration identities
- consume checked scalar field annotations
- keep scalar returns free of owned layout allocations
- reuse owned admission within a private invocation
- retain arithmetic helper emission state through footer
- enforce explicit eight-byte arithmetic storage contract
- keep arithmetic helpers outside ordinary function prefix
- initialize exact bit globals and reserve intrinsic declarations
- retain only referenced native PC label prefixes
- canonicalize Boolean equality through exact integer values
- require explicit range bounds in raw C lowering
- preserve two-bound checked-source range grammar
- convert finite variant record join storage
- preserve finite integer-array variant payloads
- verify exact integer-pair operands and result tags
- preserve explicit generic instances before context inference
- preserve scalar variant provenance through checked joins
- retain tagged scalar payloads across native union variants
- keep declared conversion function types ahead of builtin inference
- retain inferred float type for prefix conversion
- lower canonical string-to-float calls with exact types
- keep unsigned helpers compatible with strict legacy C emission
- preserve optional float call and local storage
- check named union payloads against declared field types
- restore checked match payload types during emission
- keep absent union payload fields uninferred
- sequence loop ownership comparison only on reaching paths
- distinguish explicit pattern holders at early returns
- retain strict compiler compatibility for storage helper emission
- compare present scalar tags across record-array storage forms
- check boxed scalar tags at exact record projections
- preserve function-name pool order before advisory records
- retain known tagged payload constraints at array writes
- preserve first-write array inference and payload refusal
- retain declared enum names in native emission context
- check projected scalar writes without rewriting source storage
- retain independent inferred scalar local storage
- distinguish declared union names from free type variables
- refuse missing retained names and require assertion failure status
- retain owned entry and shadow name bounds in source lowering
- separate inferred scalar storage from checked return types
- bind union declaration kinds before module registration
- preserve scalar tags through optional record projections
- resolve declared union kinds in callback annotations
- widen inferred scalar aggregate payload storage
- check optional scalar payloads at typed array writes
- retain explicit constructor generic identity
- preserve unresolved duplicate union constructor names
- preserve declared union constructors across call boundaries
- retain optional scalar values at native array reads
- align Darwin module and libffi toolchains
- emit defined wrapping and total native integer operations
- execute owned assertions through checked terminal cleanup
- discard underscore union payloads consistently
- expose cleanup companions for owned filesystem path results
- preserve lexical underscore bindings across native stages
- retain proven scalar tags across void joins
- reject failed scalar string allocations before publication
- convert unsigned bytes to managed decimal strings
- stop NanoISA worklists after lowering failure
- retire stale auxiliary AST backend build promises
- contextualize fresh enum integer-array literals
- stop local lowering on the first error
- preserve declared enum-member inference
- retain declared map access result types
- permit serial calls outside passive nodes
- refuse unsupported ownership through direct execution APIs
- preserve complete layouts through module transport
- retain indexed module facts in NanoISA products
- distinguish native wrapper structure from string data
- classify concrete generic payloads retained in record fields
- reject unsupported global resource ownership before emission
- name nongeneric union match results by declaration
- retain concrete aggregate match result declarations
- prove pure matches and function references
- retain concrete native union payloads and global values
- retain concrete types through generic selected patterns
- retain primitive List field types in native lowering
- keep compiler artifact paths portable
- preserve shared interpreter arrays on first append
- preserve recursive generic annotation argument trees
- preserve recursive generic annotation argument trees
- preserve opaque null call arguments (#438)
- infer union return identity for direct-call matches
- retain array receiver types for native field setters
- retain nested arrays in C seed literals
- retain passive metadata through canonical assembly text
- propagate declared types to global initializers
- reject diagnosed map constructor errors
- retain declared native parameter record identity
- preserve emitter input through output aliases
- retain inline union variant identity in match lowering
- retain callees before argument side effects
- pass compiler arguments through standalone NanoVM
- restore released compiler tree and full 5.0 acceptance scope

Release target: `v5.1.0`. I preserve `v5.0.0` as published history.

**Scope of this release, by owner decision.** I publish 5.1.0 with its full
planned scope deferred. All 126 issues and 28 pull requests that were scoped to
the 5.1.0 milestone moved to 5.2.0 on 2026-12-10, including the 5.1 release-root
issue #976. I do not claim that the unfinished 5.0 roadmap is complete.

Known state at publication:
- My `Release qualification` workflow failed on all eight legs on `main`
  (`517a6abef`). The Linux legs failed at the bootstrap seed because
  `ubuntu-latest` now ships GNU as 2.46, which my capture predicate refuses;
  PR #1376 pins those legs to Ubuntu 24.04 and was unverified when I published.
  The Darwin legs failed on a stale capture-clang identity pin.
- The release gate for this tag was `make test-quick`, which is what CI qualifies
  on `main`. The full `make test` did not complete: it exceeds four hours and
  `make -k test` showed failures in `test-affine-scalar-union-source` (a
  hardcoded macOS clang path) and `test-nanoisa-functional-arrays` (a missing
  `FUNCREF dep_a_value`), with the remainder of the suite unrun. Two earlier
  full-suite failures, a `list_free_observer` link-order defect and a stale
  `test_ordinary_record_authority` fixture, are fixed in this release.
- The Darwin C-seed emitter setup still misses its original 10 second shadow
  deadline, and I did not raise it.
- Sanitizer qualification (#1053), the historical GitGuardian findings (#1076)
  and the final publication handoff (#1280) are open and carried to 5.2.

### Changed
- I make the `nvm2llvm` and `nvm2wasm` translators optional for 5.1. They remain in the tree as
  translators of verified NanoISA and are not release targets or release gates.
- I add sanitizer regressions for caller frames, globals, nested and mutable
  aggregates, scalar safepoints, loop backedges and tail-call teardown.
- I retain the native map reclamation repair as one part of 5.1.0. It does not
  define the release scope; the full One IR contract remains mandatory.

### Fixed
- I keep caller-owned native maps and reachable strings alive across generated
  calls, extern calls, loop backedges and tail calls.
- I trace globals and nested aggregates during native map reclamation without
  interpreting float or integer-array storage as pointers.

## [5.0.0] - 2026-09-16

### Changed
- I make `return` exit the enclosing function inside match arms; expressions
  supply match values separately.
- I run transitive dependency shadows by default. `--root-shadows-only`
  opts out; source-only C emission does not execute shadows.
- I retain original source-line diagnostics through self-hosted import merging
  without replacing module identity with textual alias rewriting.

### Fixed
- I track included C headers in incremental builds (#211).
- I retain independent interpreter union-string payloads across function
  cleanup and prepare example shadow fixtures in either supported build directory.
- I protect source and diagnostic destinations, reject failed imports before
  bytecode publication, preserve lexical function bindings, and link packaged
  interpreter wrappers with their runtime dependencies.
- I publish native module artifacts in immutable generations, retain supported
  compilation inputs, and bound external capture with explicit failure recovery.
  Exact strict/no-strict-aliasing flags preserve snapshot eligibility.
- I update NanoISA facade shadows to the explicit function-result assembly header.
- I execute nested-array shadows in the interpreter, preserve nested literal
  tags in bytecode, supply coverage timing, and repair dormant dependency
  shadow fixtures.
- I execute imported retained-callback shadows through my shared VM bridge,
  preserve callback signatures and lexical captures, and honor dispatch
  availability on each host.
- I replay retained C++ module inputs with their selected language and link
  packaged wrappers against instrumented runtime objects.
- I preserve scalar synchronous async lowering and verify all 175 selected
  bytecode corpus programs, with matching execution in both VM dispatch modes.

### Added
- I execute synchronous native C and NanoVM effect handlers with lexical
  captures, resumption, nonlocal returns and tested ownership cleanup. My
  native AOT translator and foreign callback unwinding retain explicit limits.
- I include the Scheme, ML, Actor, Dataflow, Object, Shell and Logic laboratory
  frontends with their documented restrictions.
- I expand NanoISA verification and native AOT aggregate/control-flow coverage.
  Passing supported cases does not establish full backend parity.

### Boundaries
- I still bootstrap through C transpilation. NanoISA-only self-hosting,
  complete ownership checking, broader snapshot coverage and production
  service isolation remain unfinished roadmap work.
- I regenerate the local 5.0 deck and narrative. The Google publication links
  still identify the historical 4.5 edition; local generation does not update
  those external artifacts.
- See [my release scope and evidence](docs/RELEASE_5.0.md).

## [4.5.0] - 2026-09-07

### Added
- 4.1–4.5 public-release bar (docs, runtime, leftover 4.1) (#247)
- 4.1–4.4 Forth evidence, catalogs, NSI, and POSIX fabric
- close interpreter example failures and enable nanoc --bench
- add a lit OpenGL atelier of high-polygon GLUT solids
- replace the GPU ocean window with an animated Julia set
- ship an SDL editor with a persistent NanoLang session
- close Forth kernel defects and remaining Core words
- compile Forth colon words to verified NanoISA
- add Forth dictionary headers and nested input sources
- add a Forth session runtime on NanoISA

### Changed
- record 4.4 product merge and coverage skip on main (#246)
- fan out the Forth 2012 Core suite work
- record the OpenGL atelier as an addition, not a change
- pin Forth 2012 suites, licensing, and Gforth differentials
- Refresh documentation before tagging, not after (#232)
- Document the verification rules 4.0 added (#231)
- Give the deck a thesis and cover the hardening it omitted (#230)
- Publish the 4.0 deck and narrative with link sharing (#229)
- regenerate the developer deck for 4.0 (#228)

### Fixed
- Linux shared objects and `libnano_session.so` now compile with `-fPIC` so
  TLS in `transpiler.o` links on Ubuntu. i18n user-guide drafts keep
  English relative links to `generated/*.md`; the markdown link checker
  accepts `userguide/generated/` as the target instead of requiring copies
  under each language directory.

### Added
- 4.5 effects-to-policy, trap journal, and observability library
  (`src/nsi_policy.c`, `src/nsi_journal.c`, `src/nsi_obs.c`,
  `schema/nsi/effect_map.v0.json`, `docs/NSI_EFFECTS.md`). Inventory and
  deployment manifest from declared effects; reject uncovered grants.
  Journal record/replay/mock/fault with SHA-256 and HMAC-SHA256. Trace
  and provenance across NanoVM, router, service, and host. The journal
  is a tested library, not a hook on every `vm.c` trap.
  `make test-nsi-policy test-nsi-journal test-nsi-obs`.
- Release tooling accepts an explicit `X.Y.Z` version so product phases
  4.1–4.5 can ship as `v4.5.0` instead of five minor bumps from `v4.0.0`
  (`./scripts/release.sh 4.5.0`). `make nanoc` aliases `bin/nanoc` for
  the CI bench job.
- NSI v0: stable interface, method, type, error, capability, and
  parameter ids (`schema/nsi/examples/log.nsi.json`, `src/nsi.c`,
  `docs/NSI.md`). Parameter direction, ownership, lifetime, mutability,
  optionality, and streaming fail closed. Typed payloads (record, variant,
  array, string, binary, resource, callback, async) and versioned errors
  are in the same loader. `nl_nsi_compat` answers whether a client of an
  older document can call a newer one. Omitted `params`, omitted `kind`,
  `opaque`, and unknown keys such as `c_type` fail closed.
  `src/nsi_gen.c` emits NanoLang, Forth, Python, Rust, and C++ stubs,
  dispatch, frames, validation, docs, mocks, compatibility comments, and
  NanoISA imports (`make test-nsi-gen`). Module manifests carry a portable
  `nsi` block; `module.json` stays build metadata
  (`make test-nsi-manifest`, `schema/nsi/inventory.json`).
  `src/nsi_runtime.c` invokes by method id over in-process, mock, and
  local-process adapters with hello, queues, idempotence, auth, and typed
  handles (`make test-nsi-runtime`, `docs/NSI_TCB.md`). `make test-nsi`.
- Isolated SDL editor walker (`bin/nano_emacs_worker`): length-prefixed
  pipe protocol, crash-restart that keeps buffers, freeze-defun via
  `nano_vm` grandchild (`docs/NANO_EMACS.md`, `make test-nano-emacs-worker`).
  The frame does not `dlopen` the interpreter. I do not claim GNU Emacs
  compatibility.
- Capability runtime and POSIX service fabric (4.4): unforgeable `NlCap`
  tokens, rights attenuation, transfer, revocation, generation bump
  (`src/nsi_cap.c`, `make test-nsi-cap`). Capability-scoped shared
  memory with copy fallback and payload-size benches (`src/nsi_shm.c`,
  `make test-nsi-shm`). Supervisor, `NlHost` POSIX/inproc adapters,
  scoped log/fs/process/net/audio/graphics/gpu/python services, remote
  cap denial, and the SDL editor as a fabric client of `editor.walker`
  / `editor.freeze` (`src/nsi_fabric.c`, `docs/NSI_FABRIC.md`,
  `make test-nsi-fabric`). I do not claim a kernel, GNU Emacs
  compatibility, or a CUDA/CPython wrap.
- UTF-8 message catalogs for `en`, `zh`, `hi`, `es`, `ar`, and `fr`
  (`catalogs/messages/`, `src/catalog.c`). Human stderr looks up the
  process locale; JSON/TOON stay English. `make test-catalog` and
  `make test-locale-catalog` (CIO01 for six languages, L0003 for zh).
  Logs carry event ids (`LOG01`–`LOG04`) and drop bidi overrides and ANSI
  (`make test-log-utf8`). Lexer unexpected bytes are `L0003`; the
  self-hosted lexer fails closed to match C. `nanoc` accepts flags before
  the input file. User-guide builder emits six editions with
  `lang`/`dir`/`hreflang`, translated navigation titles, translation
  memory, and machine drafts under `userguide/i18n/`. RTL editions isolate
  code fences LTR so braces stay source order. I do not call the
  system internationalized.
- UTF-8 at JSON/TOON diagnostic emit (invalid fields become
  `<invalid UTF-8>`), `module.json` fail closed, and Markdown docgen
  source/module name fail closed. Identifiers are ASCII
  `[A-Za-z_][A-Za-z0-9_]*`; non-ASCII fails closed (`L0003`). Typechecker
  `emit_context_error` titles are unique `E001`–`E034`. Unicode FFI:
  grapheme, NFC/NFD, casefold, display width (`make test-unicode-ffi`).
  Logs, catalogs, and translated guides landed in later Unreleased items.
  I do not call the system internationalized.
- Strict UTF-8 of `.nano` source at compile (`CSRC01`, `src/utf8.c`). I
  reject overlong encodings, surrogates, truncated sequences, and code
  points above U+10FFFF. `nl_string` and `bstr_validate_utf8` share the
  walker. User-program `cc` links `src/utf8.c`. JSON/TOON emit, `module.json`,
  and Markdown docgen also require UTF-8.
- Pipeline compiler diagnostic IDs (`src/diag_id.c`, `diag_en` in
  `src_nano/compiler/diagnostics.nano`). English is a lookup. Typechecker
  `emit_context_error` titles are unique `E001`–`E034`.
- 5.0 compilation contract: I emit one verified `.nvm`; C11/LLVM/Wasm/GPU
  are translators; bootstrap compares `.nvm`; native AOT does not embed
  `nano_vm` (`docs/NANOISA_ONLY.md`, Phase 20). I do not execute that
  rewrite in 4.x. The former 5.0 operating-environment theme is 6.0.
- Process locale: `nanoc --locale <tag>` and `--print-locale`, with
  `NANO_LOCALE` then POSIX `LC_ALL`/`LANG` then `en` (`src/locale.c`).
  Invalid CLI/`NANO_LOCALE` fail closed. Diagnostics still render English.
- Forth 2012 Core Ext words `VALUE`/`TO`, `MARKER`, `CASE`, `PARSE-NAME`,
  `BUFFER:`, `DEFER`/`IS`/`ACTION-OF`, `HOLDS`, `S\"`, `C"`, `.R`/`U.R`,
  `UNUSED`, `SAVE-INPUT`/`RESTORE-INPUT`, `REFILL`, and `SOURCE-ID` on the
  NanoISA session. Jackson `coreexttest.fth` passes under
  `make test-forth-coreext`. Passing a suite is evidence; I still do not
  claim Core Ext as a banner.
- Jackson Double Number words (`D+`, `D-`, `D2*`, `D2/`, `M*/`, `2CONSTANT`,
  `2VALUE`/`TO`, trailing-`.` double literals, and the rest of Jackson's
  Double list) on the NanoISA session. Jackson `doubletest.fth` passes under
  `make test-forth-double`. Passing a suite is evidence; I still do not
  claim Double as a banner.
- Jackson String words (`-TRAILING`, `/STRING`, `BLANK`, `CMOVE`, `CMOVE>`,
  `COMPARE`, `SEARCH`, `SLITERAL`, `UNESCAPE`, `REPLACES`, `SUBSTITUTE`) on
  the NanoISA session. Jackson `stringtest.fth` passes under
  `make test-forth-string`. Passing a suite is evidence; I still do not
  claim String as a banner.
- Jackson Search Order words (`WORDLIST`, `GET-ORDER`/`SET-ORDER`,
  `FORTH-WORDLIST`, `ALSO`/`ONLY`/`PREVIOUS`/`FORTH`/`DEFINITIONS`,
  `SEARCH-WORDLIST`) on the NanoISA session. Jackson `searchordertest.fth`
  passes under `make test-forth-searchorder`. Passing a suite is evidence;
  I still do not claim Search Order as a banner.
- Jackson File Access words (`CREATE-FILE`, `OPEN-FILE`, `READ-LINE`,
  `INCLUDED`/`INCLUDE`/`REQUIRED`/`REQUIRE`, and the rest of Jackson's File
  list) on the NanoISA session. Jackson `filetest.fth` passes under
  `make test-forth-file`. Passing a suite is evidence; I still do not
  claim File Access as a banner.
- Jackson Memory-Allocation words (`ALLOCATE`, `FREE`, `RESIZE`) on the
  NanoISA session. Heap allocations do not move `HERE`. Jackson
  `memorytest.fth` passes under `make test-forth-memory`. Passing a suite
  is evidence; I still do not claim Memory-Allocation as a banner.
- Jackson Locals words (`{:`, `(LOCAL)`, `TO` of a local) on the NanoISA
  session. Locals are per-call NanoISA slots, so they are recursive and
  reentrant. Jackson `localstest.fth` passes under `make test-forth-locals`.
  Passing a suite is evidence; I still do not claim Locals as a banner.
- Jackson Facility structure words (`BEGIN-STRUCTURE`, `END-STRUCTURE`,
  `+FIELD`, `FIELD:`, `CFIELD:`) on the NanoISA session. Jackson
  `facilitytest.fth` passes under `make test-forth-facility`. Passing a
  suite is evidence; I still do not claim Facility as a banner.
- Jackson Programming Tools words (`AHEAD`, `[IF]`/`[ELSE]`/`[THEN]`,
  `CS-PICK`/`CS-ROLL`, `[DEFINED]`/`[UNDEFINED]`, `N>R`/`NR>`, `SYNONYM`,
  `TRAVERSE-WORDLIST`, `NAME>COMPILE`/`NAME>INTERPRET`/`NAME>STRING`) on
  the NanoISA session. Jackson `toolstest.fth` passes under
  `make test-forth-tools`. Passing a suite is evidence; I still do not
  claim Programming Tools as a banner.
- Jackson Floating-Point words (IEEE binary64 stack, `D>F`/`F>D`,
  `FLITERAL`, `>FLOAT`, `F~`, `REPRESENT`, and the Jackson `ak-fp-test.fth`
  arithmetic/trig/exp set) on the NanoISA session. Jackson `ak-fp-test.fth`
  passes under `make test-forth-float`. Passing a suite is evidence; I still
  do not claim Floating-Point as a banner.
- UTF-8 Extended Character words (`CHAR`/`[CHAR]` decode a code point,
  `XC@+`, `X-SIZE`, `+X/STRING`, `XC-SIZE`, and the rest of the Xchar hosts)
  on the NanoISA session. Jackson has no xchar file. Session tests under
  `make test-forth-session` are the evidence. I still do not claim Extended
  Character as a banner.
- Block and Block Ext words (`BLOCK`/`BUFFER`/`UPDATE`/`FLUSH`/`LOAD`/`LIST`/`THRU`,
  block `REFILL`/`SAVE-INPUT`, and `\` to the next 64-character line) on a
  disposable 32-block RAM image. Jackson `blocktest.fth` passes under
  `make test-forth-block`. Passing a suite is evidence; I still do not claim
  Block as a banner.
- `vm_sync_new_functions` appends decode/dispatch for newly published NanoISA
  functions without freeing a running caller's decoded instructions, so a
  colon defined inside `EVALUATE` is invokable (Jackson `SSQ7`/`SSQ9`).
- pin Forth 2012 revisions, licensing, and Gforth 0.7.3 pi.fs differentials
- own one NvmModule and persistent VmState per Forth session, with Forth stacks, virtual addresses, and file handles
- keep Forth dictionary headers, word lists, and nested input sources on the session
- compile colon definitions privately to verified NanoISA, publish atomically, and bind `OP_CALL` / `RECURSE` to reserved execution tokens
- compile Forth `IF`/`ELSE`/`THEN`, `BEGIN`/`UNTIL`/`AGAIN`, and `WHILE`/`REPEAT` with a checked control stack
- restore Forth stacks and input sources on `CATCH`/`THROW`; dictionary words
  `CATCH` and `THROW` nest invoke and HALT the outer NanoISA function
- `BYE` is a Forth word; the NanoISA REPL does not special-case the line `bye`
- Forth 2012 Core words `>BODY`, `>NUMBER`, `POSTPONE`, `ABORT"`, `KEY`,
  `ACCEPT`, and `QUIT` on the NanoISA session (`COMPILE,` exists because
  `POSTPONE` of a non-immediate word compiles it)
- add `bin/nano_forth` as the NanoISA session REPL and copy it to `bin/forth` so `sdl_forth_ide` always has its PTY child
- ship a windowed SDL editor (`examples/emacs/nano_emacs.nano`) that evaluates NanoLang in a persistent tree-walker session
- add an OpenGL atelier of high-polygon GLUT solids under four moving lights
- ship `examples/language/data/words.txt` and a built-in fallback so `nl_random_sentence.nano` does not need `/usr/share/dict/words`
- add `examples/bench_sample.nano` with two zero-parameter `bench_*` workloads
- `make test-forth-examples` runs 280 T{ cases from `examples/language/forth/`
  through Jackson `tester.fr`; `make test-forth-ide-smoke` compiles
  `sdl_forth_ide` when SDL2 is present
- `tests/forth/forth2012_skips.txt` records forth200x and Jackson gaps I do
  not treat as banners
- BCP 47 tag parse, fallback chains, and separate language / script / region /
  encoding / collation / direction fields (`src/bcp47.c`, `make test-bcp47`).
- `nvm2c` translates a closed NanoISA subset (i64 arithmetic, locals, `CALL`,
  `RET`/`HALT`) to structured C11 that `cc` compiles; `make test-nvm2c` pins
  `add(40, 2)` exiting 42 without embedding `nano_vm`. This is not a product
  CLI and does not replace `transpiler.nano` or `wrapper_gen`.
- `docs/NANOISA_HL_ROUNDTRIP.md` records whether NanoISA metadata is rich
  enough to reconstruct high-level languages; I do not claim that it is.
  Diagnostics and guides still render English. I do not call the system
  internationalized.

### Changed
- split the Forth 2012 Core gate into four parallel suite items (Jackson vendor, forth200x inventory, `make test-forth-jackson`, coverage matrix)
- `examples/language/forth/` T{ cases use Forth 2012 stack pictures (`S>D`
  before `FM/MOD`/`SM/REM`, `CREATE` for comma'd cells, `RECURSE`, `DEFER`
  for mutual recursion)
- replace the GPU ocean window with an animated OpenCL/CUDA Julia set
- `bin/nano` sets `NANO_INTERPRETER=1`; the sieve and Game of Life use a smaller workload under the interpreter
- libdispatch examples print `SKIP:` and exit 0 when GCD is not available, and also under `bin/nano` because the tree-walker cannot run GCD callbacks
- enable the CI `bench` job: `nanoc --bench` measures the tree-walker and fails on a zero ns/op; it does not compare against a stored 2× baseline
- `nvm2c` translates a closed NanoISA subset (i64 arithmetic, locals, `CALL`,
  `RET`/`HALT`) to structured C11 that `cc` compiles; `make test-nvm2c` pins
  `add(40, 2)` exiting 42 without embedding `nano_vm`. This is not a product
  CLI and does not replace `transpiler.nano` or `wrapper_gen`
- record whether NanoISA metadata is rich enough to reconstruct high-level
  languages in `docs/NANOISA_HL_ROUNDTRIP.md`; I do not claim that it is

### Fixed
- `VARIABLE` allots the data cell after the name, matching `CREATE`
- `forth_take_word` consumes the trailing blank so `S"` does not include a
  leading space; interpret `S"` still uses one transient `WORD` buffer
- a runtime host that returns `0` while interpreting fails closed instead of
  re-entering its trampoline
- `EXECUTE` of a compile-only word is rejected
- aborting an unclosed colon sets `STATE` to interpret
- unsigned single-cell number parse accepts `2^64-1` as all-bits-one

## [4.0.0] - 2026-09-03

### Added
- infer operand types through every basic block (#224)
- check ownership effects and frame depth (#221)
- collect reference cycles (#220)
- add tested symbolic assembly examples (#219)
- make canonical disassembly lossless (#215)
- prove return shape statically (#214)
- make the v2 module format the default (#210)
- compute and check max operand depth (#208)
- emit and load v2 modules behind --emit-nvm-v2 (#207)
- convert between NvmModule and the v2 container (#209)
- whole-module v2 serialization and cross-section validation (#205)
- encode and decode the v2 IMPORTS, LINKS, METADATA and DEBUG sections (#204)
- encode and decode the v2 FUNCTIONS and GLOBALS sections (#203)
- encode and decode the v2 LAYOUTS section (#202)
- encode and decode the v2 SIGNATURES section (#201)
- encode and decode the v2 CONSTANTS section (#200)
- add the bounds-checked cursor for v2 section decoding (#199)
- harden function ranges and branch targets (#128)

### Changed
- dispatch through a label table where the compiler allows (#225)
- measure execution instead of process startup (#222)
- pin the wire byte layout and test the large-payload path (#216)
- measure computed-goto dispatch and record the decision against it (#198)
- name the right branch in the plan's Task 13 collision note (#197)
- MAC task task_e65fad401e65d182556b185627ffb07d: Verify linked-module calls and every opcode family rather than selected operands only (#196)
- write the 4.0 release document and bring the changelog up to date (#195)
- Implementation plan for the NanoISA v2 module format (#194)
- Implement the v2 module container: header and section directory (#193)
- cover the extern-call argument limit on the execution path (#192)
- MAC task task_b8c2e917cfa7532a0914fcfde71877d3: Make argument limits consistent across imports, traps, direct FFI, and co-process calls (#169)
- Bundle a generated WAV so sdl_audio_wav has a default (#179)
- cover non-wrapping over-long code ranges and valid import signatures (#173)
- Specify the NanoISA v2 module format (#172)
- scope module signing explicitly to 5.0 (#191)
- clean NanoLang presentation authoring package (#134)
- make the pyyaml install survive PEP 668 runners (#183)
- install pyyaml so schema-check can run (#182)
- record the integration benchmark for the recovered work
- drop local .claude settings swept in by an over-broad git add
- recover: validate complete operand consumption (task_ef9e2d44, approved but never published)
- Make generated-C tracing and profiling dynamically selectable at process startup, with one shared hook mechanism and ... (task_c2cd6757ca772d96fe31bd7982d41333) (#175)
- Replace chained hash-map entries with a measured contiguous implementation (task_dc7b8b55c544fe5a6591d6d1cee27fff) (#155)
- Batch high-frequency host work rather than cross the process boundary for each element (task_23b3c6ceb7c4d6b6fcad219ee27fa97e) (#170)
- Document the portable ISA separately from verified and optimized runtime representations (task_4f706c20951735ab246462ba68853ea2) (#178)
- Use generated typed stubs or a general ABI layer for mixed integer and floating signatures (task_d5b6ebd1146e789c114037cda9fff9d9) (#177)
- Choose one coherent flattened or separately linked module model and test it end to end (task_b25fc1d1d6fcc3ed416974df94f73491) (#166)
- Add an exhaustive coverage check tying every opcode to schema, VM behavior, verifier rules, assembly, disassembly, an... (task_5eaea82338c6eaad7b9ebd2a883e5714) (#165)
- Add malformed-bytecode tests and fuzz the decoder, loader, verifier, assembler, disassembler, and co-process protocol (task_34f40c67d0579535b820f91bb57d00c0) (#164)
- MAC task task_c7dbefc25811eded67074bf807cb3132: Record why every public instruction belongs in the ISA rather than a runtime library
- Make symbolic functions, imports, fields, types, constants, and labels first-class assembler operands (task_de09eed3382c75b6306461634000211f) (#162)
- MAC task task_497f43bf1fabcc1d3ffbe19b6227dbc8: Resolve imports once into typed call descriptors
- Eliminate integer-overflow and overlap gaps in code-range and section validation (task_9a9fb97d491f5ecf38c3ea11e65f92cd) (#160)
- MAC task task_4ffa2d2afab91335d5e5d333ed25b5fe: Remove or justify opcodes that no frontend emits, including no-op GC scopes and duplicated closure/string operations
- MAC task task_4ae13273aed3dd8cce7524500d64bf76: Correct disassembler import annotations, branch operand roles, label construction, and binary-string handling
- Verify call arity, result shape, aggregate counts, local/global/upvalue bounds, type tags, and import signatures (task_8ace2f517a3254eac3744561fb3bfb8f) (#158)
- MAC task task_b9423dba41b3c1cb9c99caa77f8cd860: Rewrite verified operations to unchecked private handlers where the proof permits it
- Add unboxed homogeneous arrays for integer, float, boolean, and byte elements (task_cfc51a97dd37b93a2cee7a1080406a04) (#161)
- Replace linear transient-string interning or stop interning transient values (task_17ccd24fce8b2b6f7bd305ce31e92876) (#157)
- MAC task task_1e7b2d8a0eabe16b338e1abf0fa36f13: Consistently use stored string lengths and preserve embedded zero bytes
- Dynamically size globals from serialized declarations instead of embedding 4,096 values in every VM (task_6cac13465b0a9acafe0d0d845b1afe16) (#153)
- MAC task task_deba0dbe48cf9797aae9aab814e5baca: Preinstantiate module constants so string literals do not allocate and search the intern table on every execution
- Initially evaluate local-field load, local increment, compare-branch, union-tag branch, and tail-call fusions (task_c035d8c695fefe01213666c883d50d7e) (#152)
- MAC task task_fc36a92356c08a07fda74fa773684916: Add profile-selected private superinstructions without exposing frontend bookkeeping as portable opcodes
- MAC task task_b5ad6c4b9baaa8fce18d3c739a266d34: Move trimming, case conversion, splitting, replacement, formatting, parsing, and collection algorithms from the ISA i... (#148)
- MAC task task_2885f0a720489b5d3f83f8e5b0cf6e47: Replace special print, assert, and host operations with typed traps where that improves composition (#147)
- MAC task task_2601fac15e38ad2c0f9d3e8f5f861654: Retain only primitive string and aggregate operations justified by representation or measured cost (#146)
- MAC task task_95a5d10435ec578fed9a3395efe74f35: Give each portable instruction one comprehensible meaning and keep operand forms symmetric (#143)
- MAC task task_0fd9121fa91d7b9208e9ea79d09d843c: Separate compact serialized bytecode, verified instruction IR, and optimized dispatch IR (#144)
- MAC task task_ee63b2c32c5b600e16289566bab6ea3b: Build instruction-boundary maps and resolve branches plus direct and tail calls during instantiation; layouts, consta... (#142)
- MAC task task_c0fe61a767e9e204f823d879d50d1757: Define a clean extended-opcode space without treating an opcode value as an instruction count (#140)
- MAC task task_b7c534c9150ee4bb4b8bca62b37b50dd: Add compact constants, short local forms, and compact general operands without making assembly irregular (#139)
- Resolve linked calls to callable handles (#137)
- Regularize calls around verified signatures (#136)
- Implement NanoISA verifier stack-height propagation (#132)
- add NanoLang developer presentation package (#131)
- use indexed decoded dispatch (#130)
- cover malformed container ranges and debug records (#127)
- MAC task task_647c015a6b4b4e76a3c223a6f920b7a1: 4.0 module format and tools workstream (#126)
- publish NanoLang 3.5 release presentation (#125)

### Fixed
- confine symbol visibility to one file (#226)
- repair stack discipline the verifier now checks (#218)
- fix reference ownership at four leaking sites (#217)
- stop treating an unknown stack effect as a verified one (#213)
- keep generated GPU kernels out of source tree (#190)
- reject a quoted string ending in a backslash (#189)
- keep -rdynamic when LDFLAGS is overridden on the command line (#188)
- align the RC heap base and pad the header so payloads are 8-byte aligned (#187)
- initialize four Environment fields that were never set (#186)
- link the verifier everywhere the assembler is linked
- bound format conversions that GCC rejects under -Werror (#184)
- list the verifier routes #158 added so the coverage check passes (#180)
- give modules/nanoisa the verifier its assembler now needs
- assert the replace result while the VM is still alive
- separate verified assembly from fragment assembly
- list the verifier routes #158 added so the coverage check passes
- encode co-process wire fields as little endian (#129)

Work toward 4.0 (NanoISA v2 and NanoVM v2). See [docs/RELEASE_4.0.md](docs/RELEASE_4.0.md)
for what 4.0 is and what remains.

### Added

#### Portable ISA
- Each portable instruction has one comprehensible meaning, with symmetric operand forms; the schema generator refuses to emit a design that breaks either rule.
- Extended-opcode space defined without treating an opcode value as an instruction count.
- Compact constants, short local forms, and compact general operands, without making assembly irregular.
- Signed and unsigned division, remainder, comparison, shifts, carry, borrow, and wide multiplication primitives required by Forth double cells.
- Indexed `PICK` and `ROLL` alongside the basic stack operations.
- Byte-addressed little-endian memory loads and stores at 8, 16, 32 and 64 bits, with unaligned access explicitly supported.
- Layout-driven `AGG_PACK`, `AGG_GET`, `AGG_SET` and `AGG_TAG` replace language-specific struct, tuple and union lowering.
- Direct function references and heap closures separated into unambiguous value tags and constructors.
- Every public instruction records why it belongs in the ISA rather than a runtime library, as a per-opcode justification.

#### Verifier
- Control-flow verification with instruction-boundary validation: branch targets resolve against a real decoded boundary map.
- Stack-height propagation through every basic block, requiring compatible merge states.
- Call arity, result shape, aggregate counts, local/global/upvalue bounds, type tags and import signatures are verified.
- Verified operations rewrite to unchecked private handlers where the proof permits.
- Malformed-bytecode tests and fuzzing for the decoder, loader, verifier, assembler, disassembler and co-process protocol.

#### Runtime and execution
- Indexed predecoded dispatch, with serialized bytecode, verified instruction IR and optimized dispatch IR kept separate.
- Profile-selected private superinstructions, without exposing frontend bookkeeping as portable opcodes.
- Unboxed homogeneous arrays for integer, float, boolean and byte elements.
- Globals sized dynamically from serialized declarations instead of embedding 4,096 values in every VM.
- Module constants preinstantiated so string literals do not allocate and search the intern table on every execution.
- Chained hash-map entries replaced with a measured contiguous implementation.
- Linear transient-string interning replaced.
- Generated-C tracing and profiling selectable at process startup through one shared hook mechanism, with no per-event environment lookups.

#### FFI and modules
- Mixed integer and floating call signatures dispatch through generated typed stubs (`scripts/gen_ffi_dispatch.py` → `src/nanovm/ffi_dispatch_generated.h`), placing integer and pointer arguments in general-purpose registers and floating-point arguments in FP registers per the platform ABI, without depending on libffi.
- Imports resolve once into typed call descriptors.
- High-frequency host work is batched rather than crossing the process boundary per element.
- Separately linked module model, tested end to end.
- Symbolic functions, imports, fields, types, constants and labels are first-class assembler operands.
- Exhaustive coverage check tying every opcode to schema, VM behaviour, verifier rules, assembly, disassembly and tests.
- NanoISA v2 module container, now the default on-disk format (`NVM\x02`): a 40-byte header with independent format and ISA versions, feature-bit negotiation, and a 64-bit section directory bounded by subtraction so an offset near the top of the range cannot wrap into it. All ten sections encode and decode -- METADATA, CONSTANTS, SIGNATURES, LAYOUTS, FUNCTIONS, CODE, GLOBALS, IMPORTS, LINKS and optional DEBUG. Constants carry explicit lengths, so a string holding an embedded zero survives; signatures are deduplicated, so comparing signature indices is a valid equality test; layouts nest only downward, so the table is acyclic by construction. See `docs/superpowers/specs/2026-09-01-nanoisa-v2-module-format.md`.
- `examples/audio/nanolang-test-tone.wav`, generated by `scripts/generate_test_tone.py`, so the WAV playback example runs without arguments.

### Changed
- `--emit-nvm` writes the v2 container; `--emit-nvm-v2` remains accepted as a retired alias. The loader dispatches on the container byte and refuses a v1 module with `module was built for NanoISA v1 (NVM\x01); rebuild it with nanoc 4.0 or later`. `.nvm` files are build artifacts rather than distributed packages, so the fix is to rebuild instead of carrying a compatibility path that would have to stay correct forever.
- Function entries record a verifier-confirmed `max_stack`. The producer computes the maximum operand depth and the loader confirms it, rejecting a module that declares less depth than it uses; a disagreement between producer and verifier otherwise surfaces as a stack overflow at run time.
- Higher-level string and collection algorithms moved out of the ISA into runtime libraries; only representation- or cost-justified primitives remain.
- Special print, assert and host operations replaced with typed traps.
- Separate-module `CALL_MODULE` calls resolve to callable handles during linking instead of carrying module and function index pairs through dispatch.
- Direct, indirect, tail, imported and linked calls regularized around verified signatures.
- Instruction-boundary maps built and branches, direct calls and tail calls resolved during instantiation.
- Opcodes no frontend emits removed: `GC_SCOPE_ENTER`, `GC_SCOPE_EXIT` and `CLOSURE_CALL`.
- Assembly is verified by default; `asm_assemble_unverified` is available for callers that legitimately assemble a fragment rather than a program.
- Stored string lengths used consistently, so embedded zero bytes are preserved.
- Argument limits are consistent across imports, traps, direct FFI and co-process calls, sharing a single `NANO_MAX_FFI_ARGS`.

### Fixed
- `OP_CALL_EXTERN` no longer silently truncates an over-long argument list. It clamped the declared count and popped only that many, dropping the remaining arguments *and* leaving them on the operand stack, which desynchronized it for every instruction that followed.
- Four `Environment` fields (`trace`, `gpu_target`, `profile_runtime`, `profile_flamegraph_path`) were never initialized. Reading an uninitialized `_Bool` is undefined behaviour a compiler may optimize on, and one of the four is a pointer.
- The reference-counted heap handed out payloads that were only 4-byte aligned: the header was 12 bytes and the heap base had alignment 1. Any object holding a pointer or a double was under-aligned.
- Heap-buffer-overflow in the assembler on a quoted string ending in a backslash; the escape branch consumed the terminator and the loop then read past the end of the line buffer.
- Co-process wire fields encode as little endian.
- Function ranges and branch targets hardened in the verifier; integer-overflow and overlap gaps eliminated in code-range and section validation.
- Disassembler import annotations, branch operand roles, label construction and binary-string handling corrected.
- Build and CI: `pyyaml` installed so `schema-check` can run; `-rdynamic` preserved when `LDFLAGS` is overridden; the verifier linked everywhere the assembler is; format conversions bounded where GCC rejects them under `-Werror`; generated GPU kernels kept out of the source tree.

## [3.5.0] - 2026-08-30

Release presentation: [NanoLang 3.5](docs/RELEASE_3.5.md)
Current project README: [README.md](README.md)
GitHub release: [v3.5.0](https://github.com/jordanhubbard/nanolang/releases/tag/v3.5.0)

### Added
- add runtime-selectable diagnostics (#120)

### Changed
- scope remaining Phase 12 work to 4.0 (#123)
- scope NanoISA v2 completion to 4.0 (#122)
- record verified 3.5 diagnostics work (#121)

## [3.4.14] - 2026-08-30

### Added
- add tail-call support
- make function results explicit
- predecode verifier boundaries
- separate function references and closures
- add integer and memory primitives
- introduce typed scalar operations
- add typed scalar instructions
- complete baseline profiling counters
- establish measured v2 roadmap
- add integer pi example
- support persistent language sessions

### Changed
- require AI-scoped release workflows
- Integrate predecoded NanoVM dispatch (task_133994191eff4025969f236aca8cb6c5) (#117)
- dispatch predecoded instructions
- add multi-language NanoISA laboratory
- map Nano platform releases
- retire direct LLVM and Wasm paths
- regularize aggregate operations
- finish typed arithmetic lowering
- isolate array arithmetic
- generate metadata from schema
- define v2 measurement contract
- remove executable debug metadata

### Fixed
- expose cache rebuild helpers
- rebuild caches after idle mutation
- render default colors safely
- discard array set result

## [3.4.13] - 2026-08-30

### Fixed
- keep Forth IDE interpreter alive (#111)

## [3.4.12] - 2026-08-28

### Added
- turn ocean demo into a compute stress scene

### Changed
- release.sh pushes main directly, so make release always fails at the final step (task_89709a53b78f4b5f83466c2a4fb14013) (#108)

## [3.4.11] - 2026-08-27

### Changed
- stop launching the GLUT examples during test and release runs; `make test-glut-launch` runs them on demand

### Fixed
- reject use-after-consume of a resource instead of reporting it and compiling anyway (#106)
- probe installed apt packages with dpkg-query so the check never stalls in the system pager (#105)
- stop dropping commits from the generated changelog

## [3.4.10] - 2026-08-27

### Fixed
- auto-install SDL dependencies on Linux instead of dying in the C compiler (#102)

## [3.4.9] - 2026-08-26

### Fixed
- stop dpkg from paging Linux module-install probes through a TTY pager
- find Homebrew keg-only readline on macOS and print brew hints instead of apt-get
- keep the Darwin module-validator regression from failing when optional Homebrew formulae are absent

## [3.4.8] - 2026-08-26

### Added
- rebuild GPU Ocean as a two-dimensional CUDA/OpenCL surface with perspective rendering, distributed hull response, and a vessel wake

### Changed
- build the complete native example set before opening the example launcher
- document the GPU runtime and generated-kernel requirements used by GPU Ocean

### Fixed
- launch prebuilt examples without recompiling them synchronously on the SDL event thread
- include launcher-visible GPU artifacts in the normal example build

## [3.4.7] - 2026-08-25

### Fixed
- keep strict example builds warning-free
- remove recursive playground shadow execution
- eliminate example compiler warnings

## [3.4.6] - 2026-08-25

### Added
- first-class Performance Monitoring and LLM Optimization documentation for `-pg`

## [3.4.5] - 2026-08-24

### Added
- document native `-pg` profiling, child-process collection, and evidence-based LLM performance tuning in the published user guide

### Changed
- install binaries under `$HOME/.local` by default while preserving `PREFIX` overrides for installation and removal

### Fixed
- compile SDL NanoAmp examples that use arrays of opaque `Mix_Music` handles

## [3.4.4] - 2026-08-24

### Fixed
- honor NANO_BUILD_CACHE and keep tracker samples in Downloads

## [3.4.3] - 2026-08-24

### Fixed
- gate strict example builds in CI
- retire stale runtime claims (#85)
- publish release dependency metadata (#84)
- make scalar WASM programs executable (#82)

## [3.4.2] - 2026-08-23

### Changed
- consolidate staged REPL, Forth, logging, HashMap, prime, SDL_image, and large
  project examples around one maintained implementation per lesson
- replace placeholder tracing, texture, file pipeline, SQLite, libevent, libuv,
  sprite animation, and verified-boundary demonstrations with working examples

### Fixed
- restore visible GPU Ocean output on macOS with generated OpenCL kernels, a
  stable kernel path, renderer fallback, and explicit SDL diagnostics
- restore the Code Display Widget demo with portable font lookup, renderer
  fallback, and initialization diagnostics
- repair Checkers multi-jumps, Asteroids wave resets, rotated Bullet geometry,
  raytracer quit controls, NanoAmp track ownership, and GPU Ocean fallback

## [3.4.1] - 2026-08-23

### Fixed
- stop complete launcher process groups, clean up examples on exit, and provide
  tailored icons for every launcher-visible graphical example
- generate and load the `matmul` PTX and OpenCL kernels from stable repository
  paths so the example runs through the launcher on OpenCL systems

## [3.4.0] - 2026-08-22

### Added
- make nanoisa_print assembler-canonical
- add NanoISA I/O facade and dump CLI

### Fixed
- snap carried ball to gripper site in robot sorter example
- repair MuJoCo regressions and harden module cache invalidation
- GNU Make treats # as comment inside \$(shell ...) — remove #include probes

### Fixed
- initialize GLUT once through `modules/glut` so the GLFW-owned OpenGL examples
  (`opengl_solar_system`, `opengl_teapot`) stop aborting with "glutSolidSphere
  called without first calling glutInit"
- scope `--profile-runtime` to the backends that implement it. The flamegraph
  counters and the `.nano.prof` writer are injected into the C the transpiler
  emits, so only the native backend can produce a profile. `--target
  wasm|ptx|opencl|c|riscv` and `--llvm` used to accept the flag and silently
  emit an unprofiled artifact; they now fail with an explicit
  unsupported-backend diagnostic. `--help` and the 3.3.x entry for #51 are
  qualified to match.

### Removed
- `src/wasm_profiler.{c,h}`, a stub whose header claimed the real
  implementation "lives in feat/wasm-runtime-profiler (PR #51, merged)" and was
  lost in the merge. PR #51 touched only `Makefile.gnu`, `src/main.c`,
  `src/nanolang.h`, `src/stdlib_runtime.{c,h}`, `src/transpiler.c` and
  `tests/unit/test_profile_runtime.nano` — no WASM profiler source ever existed
  to restore. `wasm_profiler_create()` returned `NULL` and nothing called it.
  `tests/test_wasm_profiler.c` is now a real test of the backend support policy.

## [3.3.8] - 2026-05-30

### Added
- restrict catalog to graphical, non-trivial demos
- api_lessons coverage + Makefile wiring + bullet/handle fix
- honor install_command/test_command from packages.json
- add nanoc add command and persist dependencies on save
- enhance disassembly and add debug-info stripping

### Fixed
- wire auto-install + framework-cask runtime lookup
- nl-1f3 — keep stderr off the JSON pipe in bd list --json
- nl-phi — track current block label, fix phi predecessor after return
- nl-d7n — remove dead nano_* declares, fix lli compatibility
- nl-cuc — restore is_union_construct guard
- nl-3du — replace silent i64.const-0 stubs with hard errors
- restore generated C compilation
- transpiler header resolution, fs/process linkage, beads.nano stdlib completions
- Backend Matrix — C/LLVM/WASM/parser failures across 5 test programs
- add pure keyword support to self-hosted lexer and parser

## [3.3.7] - 2026-04-20

### Added
- shared-memory mailbox fast path for nano_cop FFI
- apply pure fn across codebase; fix BUILTIN_PURE and module import propagation
- phase 2+3 — pure extern fn and auto-TCO for pure functions
- add 'pure fn' annotation with compile-time purity enforcement
- add OpenCL C backend — --target opencl + transparent CPU fallback
- add ocean.nano — GPU ocean simulation with Archimedes ship physics
- add matmul.nano — 2D GPU operations demo using gpu_launch2d
- gpu_load/gpu_store PTX intrinsics + saxpy/reduce_sum/vector_scale examples
- full CUDA GPU support — PTX builtins, runtime module, and example
- REPL persistent history and session save/load

### Fixed
- correct upvalue index validation and add struct/enum/union def_idx bounds checking
- transpiler variable shadowing, SDL quit, profiling CWD, and process capture
- handle zero-capacity ModuleList in module_list_add
- initialize env->effect_registry = NULL in create_environment()
- resolve both CI failures — ASAN stack-use-after-return + add GPU intrinsic tests
- add gpu_launch5 for 5-arg kernels; fix saxpy missing n arg
- correct DynArray layout in cuda_runtime.c + atom.global.add.u64
- use atom.global.add.u64 for gpu_atomic_add
- C forward decls for GPU intrinsics + shadow tests for gpu.nano
- use u32 register pool (%r) for special register reads
- replace em-dash with colon in PTX header comment
- fix -Werror=type-limits for uint32_t >= 0 comparison
- increase code buffer size to prevent overflow in test_add_array_array
- resolve isatty type clash in nl_forth_interpreter

## [3.3.6] - 2026-04-02

### Added
- source-mapped stack trace tests + multi-frame coverage

### Fixed
- sdl_forth_ide native binary path + nl_forth_interpreter TTY REPL

## [3.3.5] - 2026-04-02

### Added
- forth REPL + release sync fix
- add FIG-Forth interpreter example (token-threaded, ~2500 lines)
- generic function monomorphization (type-variable T in fn signatures)
- --doc-md flag — GFM Markdown doc export from triple-slash comments
- CodeMirror 6 editor, share permalink, AgentFS hosting
- nanolang interactive playground (browser editor + eval server, port 8792)
- complete installable .vsix — semantic tokens, format-on-save, tasks, packaging
- VS Code extension for nanolang (LSP, syntax highlighting, format-on-save)
- hot-reload — :load, :save, :reload commands
- REPL hot-reload (:reload <module>) — live module reloading without restart

### Changed
- make release script non-interactive by default

### Fixed
- effects tests — mut variable and missing shadow stubs

## [3.3.4] - 2026-04-02

### Added
- add FIG-Forth interpreter example (token-threaded, ~2500 lines)
- generic function monomorphization (type-variable T in fn signatures)
- or-patterns in match, stdlib docs site, match completeness tests
- DWARF debug info emission (--debug/-g flag for LLVM IR and RISC-V backends)
- nanolang benchmark suite — optimizer comparison + regression tracking
- REPL persistent history and session save/load
- WASM SIMD128 auto-vectorization — emit v128 opcodes for numeric patterns
- WASM SIMD128 auto-vectorization for numeric array loops
- property-based test oracle (@property, --proptest, QuickCheck-style shrinking)
- property-based test oracle (@property, --proptest, QuickCheck-style shrinking)
- REPL scripting — nano --script <file> and nano -e '<expr>' modes
- RISC-V assembly backend (riscv_backend.c)
- nano-docs static site generator — make docs builds HTML from userguide/**/*.md
- nano-bench micro-benchmark harness (--bench mode)
- nano-docs — documentation search CLI for nanolang
- typechecker generics — per-call type variable unification with consistency checking
- nano-fmt — canonical code formatter with LSP textDocument/formatting support
- agentOS typed shared-memory ringbuffer library (ringbuf.h)
- nano-to-C transpiler backend (--target c)
- nano-to-C transpiler — nanoc --target c emits clean C99 for seL4 PD embedding
- nano-to-C transpiler backend (c_backend.c)
- standard library — Option, Result, List, Map, Set, Iterator, String
- LLVM IR backend — nanoc --llvm emits .ll for ARM64/x86-64 native code
- LSP semantic tokens (textDocument/semanticTokens/full)
- LSP hover types show row-polymorphic records and type-scheme generalization
- hover displays row-polymorphic HM types
- nano package registry — HTTP server, nanoc pkg CLI, semver resolution, lockfile
- nano package registry + nanoc install/publish subcommands
- generational GC — tri-color mark-sweep cycle collection (Bacon-Rajan)
- PGO (profile-guided inlining) pass — nanoc --pgo <file>.nano.prof
- nanodoc — mdoc-style HTML doc generator for .nano modules
- cooperative scheduler runtime for async/await
- async/await syntax — CPS transform pass, cooperative async functions
- WASM reference-counting GC (refcount_gc.h) + transpiler integration
- algebraic effect system — effect declarations, handlers, effect polymorphism
- coroutine runtime — cooperative scheduler for async/await continuations
- async/await syntax — CPS transform pass, cooperative async functions
- row-polymorphic records — fix build compatibility with main branch
- PTX backend — nanoc --target ptx emits NVIDIA PTX assembly for gpu fn kernels
- PTX backend — nanoc --target ptx emits NVIDIA PTX assembly for gpu fn kernels (#50)
- PTX backend — nanoc --target ptx emits NVIDIA PTX assembly for gpu fn kernels
- native runtime profiler — --profile-runtime emits flamegraph collapsed-stack .nano.prof
- native runtime profiler — --profile-runtime emits flamegraph collapsed-stack .nano.prof (#51)
  (native backend only; see Unreleased → Fixed. #51 was titled "WASM runtime
  profiler" but shipped no WASM support.)
- row-polymorphic records — row var unification, spread, open patterns
- f-string string interpolation — comprehensive tests and userguide docs (#49)
- coverage tracking — --coverage flag, 80% CI threshold, coverage-check target (#48)
- add format/string interpolation builtin to stdlib (closes wq-API-1774937552439)
- coroutine runtime — cooperative scheduler for async/await continuations
- async/await syntax — CPS transform pass, cooperative async functions
- algebraic effect system — effect declarations, handle expressions, type checking
- add package manager (nanoc-pkg) with lockfile support
- structured output formatter — JUnit XML and TAP for CI
- NanoLang interpreter compiled to WASM via Emscripten
- WASM source maps — .wasm.map JSON + sourceMappingURL custom section
- add shadow tests for missing functions; fix stdlib redefinitions
- add WASM binary emit backend (--target wasm)
- DAP-compatible debugger server (breakpoints, step, inspect)
- nanolang Language Server Protocol server (hover, definition, completion, diagnostics)
- add --profile-output flag for structured benchmark JSON
- implement par { } blocks
- improve compiler error messages with structured Note/Hint format
- add guard clauses to match expressions (#20)
- complete stdlib expansion — 7 new builtins + bootstrap rename (#23)
- update extension to v0.2.0 for NanoLang v3.3
- implement module system – circular import detection, private visibility, shadow tests
- add 8 new string stdlib builtins (#23)
- implement ? error propagation operator in C compiler

### Changed
- make release script non-interactive by default

### Fixed
- `generate_effect_perform_stubs()` in transpiler.c: NULL deref on `op_param_types` — falls back to `op_params[j][0].type`
- Free type variable `T` in `get_prefixed_type_name()` now maps to `void*` instead of `nl_T`
- `test_effects.nano` infinite loop: `let i = (+ i 1)` inside while shadowed outer i; fixed with `let mut` + `set`
- `test_generics.nano`: rewrote to exercise real T-parameterized monomorphization; removed undefined symbols
- Stale `modules/std/json/.build/source_hashes.json` cache invalidated to pick up `nl_json_as_float`
- effects tests — mut variable and missing shadow stubs
- remove duplicate AST_EFFECT_OP cases and guard unfinished SIMD block
- resolve CI compile errors from overnight branch merges
- remove stale validate-topology dependency from bench job
- merge-branches.sh use git branch -r for existence check
- resolve main build failures — missing sources, riscv bug, tidy/format collision
- wire algebraic effects syntax — comma parsing, handle forms, perform keyword
- wire full coroutine scheduler for PR #47 rebase
- transpile AST_ASYNC_FN and AST_AWAIT nodes
- add libssl-dev to all apt jobs + -lcrypto to sanitizer/coverage LDFLAGS
- resolve CI test failures — missing test sources + f-string float formatting
- resolve merge conflicts and restore real pass implementations
- row-poly spread syntax, typechecker usage tracking, test_optimizer stub
- cross-platform random seed in sign.c for macOS/FreeBSD
- remove invalid sprint2 test; add macOS OpenSSL paths for sign.c
- add -lcrypto to sanitizer and coverage LDFLAGS for OpenSSL sign.c
- float_to_string preserves decimal point for whole-number floats
- restore missing source files and fix build for algebraic effects integration
- add fn main stubs to ug_fstring_basic and ug_fstring_exprs snippets
- move nl-snippet markers outside [?2004h)0[1;24r[m(B[4l[?7h[?25l[H[J[22;35H[0;7m(B[ New File ][m(B[?25h[24;1H
[?2004lnano fences instead of before them. The userguide_snippets_check scanner does not track fence state, so it found these markers inside fenced blocks and then hit the bare nano and <!--nl-snippet ...--> lines so the marker precedes the fence, as required by the checker.
- add AST_ASYNC_FN/AST_AWAIT cases to type_infer.c
- cross-platform random seed in sign.c for macOS/FreeBSD
- transpile AST_ASYNC_FN and AST_AWAIT nodes
- add TOKEN_ASYNC/AWAIT and PNODE_ASYNC_FN to schema so they survive schema regeneration
- tco_pass.c — suppress unused-function warning on make_return helper
- add stub sources and macOS OpenSSL path so main builds
- build on Linux/GCC — strncpy/strncat warnings and NULL guards
- add checks:write permission and continue-on-error for test reporter
- rename 'handle' in pybridge test; add main to stdlib strings test
- rename 'handle' identifier to avoid collision with new keyword
- cross-platform random seed in sign.c for macOS/FreeBSD
- transpile AST_ASYNC_FN and AST_AWAIT nodes
- regenerate compiler schema — add TOKEN_BAR (shifts EFFECT/HANDLE/WITH/RESUME by 1)
- remove test_str_split from main() accumulator — returns array_length (3), not pass/fail count
- rename local str_index_of_from to avoid conflict with new builtin (#46)
- unblock CI after stdlib expansion (#43)
- forward-declare g_typecheck_error_count before first use in typechecker.c
- add TOKEN_ASYNC/AWAIT and PNODE_ASYNC_FN to schema so they survive schema regeneration
- remove string-returning functions from main() accumulator in test_stdlib_strings
- add missing comma after AST_PAR_BLOCK in ASTNodeType enum
- resolve CI breakages blocking PR merges (#31)
- tco_pass.c — suppress unused-function warning on make_return helper
- remove local str_trim/str_starts_with from vars_repl.nano
- fix examples-full build failures on all platforms
- remove redundant str_trim from simple_repl.nano
- add _POSIX_C_SOURCE=200809L for module compilation on Linux/FreeBSD
- add non-Apple sequential fallback in nano_dispatch.h
- guard Blocks/GCD code with #ifdef __APPLE__, add stubs for Linux/FreeBSD
- initialize env->profile in create_environment(); add platform-specific cflags support
- correct smoke test assertions to match actual REPL output
- use public fs.read/write/exists instead of private file_* variants (#38)
- use GITHUB_REPOSITORY env var instead of context.repo for PR comments
- remove userguide local redefinitions of stdlib builtins (str_starts_with, str_ends_with, str_index_of)
- repair test_stdlib_strings.nano — dedupe fn main()
- remove remaining local redefinitions of str_starts_with/str_ends_with builtins
- resolve two CI breakages on main
- resolve two CI breakages blocking PR merges (#31)

## [3.3.4] - 2026-03-30

### Added
- WebAssembly binary emit backend: `./bin/nanoc program.nano --target wasm -o program.wasm`
  supports int/float/bool types, arithmetic, comparisons, function calls, if/else, and recursion
- DAP-compatible debugger server (`bin/nanolang-dap`, `make dap`): breakpoints, step/next/stepIn/stepOut,
  variable inspection, and stack traces over JSON-RPC stdio — compatible with VS Code and any DAP client
- VS Code extension updated with DAP debug launch configuration
- Shadow tests added for all previously-untested functions across
  nl_forth_interpreter.nano, transpiler.nano, module_loader.nano, and nanoc_v06.nano
- Enable previously-disabled shadow tests for nl_path_dirname and parse_import_path_from_line in nanoc_v06.nano

### Fixed
- Remove local `str_trim` definition in example_discovery.nano (stdlib builtin conflict)
- Remove local `str_starts_with` definition in nl_forth_interpreter.nano (stdlib builtin conflict)

## [3.3.3] - 2026-03-28

### Added
- Fill in all 27 placeholder user guide pages in Part 3 (text processing,
  data formats, web/networking, graphics, OpenGL, game dev, terminal UI,
  testing, configuration) with full API references, examples, and best practices
- Fill in 3 previously-empty API reference pages (StringBuilder, coverage,
  vector2d) by marking their public functions as pub fn

### Fixed
- Reconcile user guide and API doc generator with v3.3.2 stdlib refactor:
  update stringbuilder.md to new sb_* API, update regex.md import paths,
  fix generate_all_api_docs.sh module paths
- Fix pre-existing StringBuilder_to_string shadow test (discarded append
  return value under immutable semantics)
- Fix userguide_build_html HashMap: module pub fn unreachable from regular
  functions; replace with inline get_theme_color() lookup

## [3.3.2] - 2026-03-28

### Changed
- remove redundant stdlib/std, std/json, and unused stdlib files
- retire stdlib/regex.nano in favour of std/regex/regex.nano
- modernize all test files to current nanolang syntax

### Fixed
- mark public APIs as pub fn so API reference generator picks them up
- resolve three CI failures introduced by modernize-tests commit
- restore explicit type annotations for array_pop calls in test_dynamic_arrays.nano
- resolve stage3 bootstrap blockers
- make libdispatch-dev install optional in Concurrency CI job
- add out_path null guard in ffi_loader_find_library
- use memcpy instead of snprintf in nl_walkdir_rec to avoid format-truncation
- suppress GCC format-truncation false positive in eval_io.c
- typechecker null-guard and regex test private API usage
- update .nano files to use public fs.nano API
- correct CI failures — typechecker exit code and module.c truncation
- resolve module paths correctly when cwd is not repo root

## [3.3.1] - 2026-03-27

### Added
- @pure/@associative annotations, frozen let, par blocks — C compiler + .nano sources
- f-string interpolation with automatic type conversion
- Option A dispatch wrapping for module-scope let mut primitives

### Fixed
- array_remove_at return type void→array in builtins registry
- resolve -Werror build failures (fread/system/fgets unused return, strncpy truncation)
- resolve all CI failures
- add explicit Makefile rule for nl_forth_interpreter_vm

## [3.3.1] - 2026-03-27

### Added
- @pure/@associative annotations, frozen let, par blocks — C compiler + .nano sources
- f-string interpolation with automatic type conversion
- Option A dispatch wrapping for module-scope let mut primitives

### Fixed
- resolve -Werror build failures (fread/system/fgets unused return, strncpy truncation)
- resolve all CI failures
- add explicit Makefile rule for nl_forth_interpreter_vm

## [3.3.0] - 2026-03-23

### Added
- complete roadmap features 1-11 with self-hosting pipeline
- dispatch module + parallel physics in sdl_boids and sdl_falling_sand
- add automatic zero-boilerplate concurrency via libdispatch
- add intrinsic PEG grammar support (std/peg2)

### Fixed
- make test use nanoc_c; remove debugging artifact test
- pre-populate module-level float arrays with 0.0 to set ELEM_FLOAT type
- resolve peg2 crashes, union match bindings, and example build failures

## [3.2.0] - 2026-03-11

### Added
- Local type inference: `let x = 42` infers type from RHS (no annotation required)
- Pipe operator `|>`: `x |> f |> g` desugars to `(g (f x))` for readable chains
- String interpolation `f"..."`: `f"Hello {name}!"` desugars to str_concat at compile time
- Tuple destructuring: `let (q, r) = (divmod 17 5)` binds each element directly
- Wildcard `_` in match: catch-all arm `_ => { ... }` for exhaustive pattern matching
- Anonymous functions (lambdas): `fn(x: int) -> int { return (* x 2) }` as expressions
- `for x in List<T>`: iterate List<int>, List<string>, and List<struct> directly
- `--emit-typed-ast-json`: compiler flag emitting type-annotated AST as JSON for tooling
- All 8 features implemented in both C reference compiler and NanoLang self-hosted compiler

## [3.1.12] - 2026-03-07

### Fixed
- harden module dependency auto-install across platforms
- replace static buffers in fs.c path functions; fix gc_mark for ELEM_STRUCT arrays
- make examples now builds SDL/NCurses/network examples correctly
- correct array broadcast misidentification of float literals as identifiers

## [3.1.11] - 2026-03-04

### Added
- add module metadata support to stage1 compiler

### Fixed
- resolve make examples hang and black-on-black docs styling
- work around two stage1 transpiler bugs in examples and launcher
- restore original PNG icons for example launcher
- resolve 3 pre-existing stage1 transpiler failures
- eliminate 152+ -Wparentheses-equality warnings in self-hosted transpiler

## [3.1.10] - 2026-03-01

### Fixed
- resolve make examples build failures

## [3.1.9] - 2026-03-01

## [3.1.8] - 2026-03-01

## [3.1.6] - 2026-02-25

### Fixed
- eliminate const-qualifier warnings across build pipeline

## [3.1.5] - 2026-02-23

### Added
- add inline source editor with text input and syntax highlighting

## [3.1.4] - 2026-02-23

### Added
- add default args support for examples

## [3.1.3] - 2026-02-23

### Fixed
- run from repo root so icons and source code resolve

## [3.1.2] - 2026-02-23

### Changed
- gate verbose/debug output behind --verbose flag

## [3.1.1] - 2026-02-22

### Added
- infer anonymous struct literal names from function parameter types

### Changed
- rewrite SDL launcher with modular architecture
- replace str_concat with + operator in stdlib/timing.nano, update stale TODOs

### Fixed
- resolve conflicting types and missing nl_get_time_ms in stdlib
- eliminate all -Wdiscarded-qualifiers warnings from clean build and bootstrap
- resolve remaining TODOs in self-hosted compiler
- implement outstanding TODOs across compiler and examples
- reject pure expression statements, validate function arg types in self-hosted typechecker

## [3.1.0] - 2026-01-31

### Added
- shadow test audit: add ~167 missing shadow tests across compiler files
- generic union type support in test suite

### Fixed
- reject pure expression statements in self-hosted typechecker
- validate function argument types in self-hosted typechecker
- implement outstanding TODOs across compiler and examples
- resolve remaining TODOs in self-hosted compiler

### Changed
- replace str_concat with + operator in stdlib/timing.nano
- consolidate generic_union tests

## [3.0.2] - 2025-12

### Fixed
- bootstrap stability improvements

## [3.0.1] - 2025-12

### Fixed
- self-hosting bootstrap fixes

## [3.0.0] - 2025-12

### Added
- true 100% self-hosting achieved
- complete 3-stage bootstrap verified
- NanoLang compiler written entirely in NanoLang
- [2026-12-17T01:10:36Z] #1257: confirmed legacy C-seed native generic owner/recursion cohort passes on main; test-cseed-generic-functions now also runs the nanoc_c native route (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T01:25:51Z] Release v5.1.0: completed the DemoPacket on developers v5.1.0-dev.1, promoted the exact digest 03b9209b…6b6c to staging v5.1.0-rc.1 (01a2819a-20d0-7fe8-ac72-cbcb10e96352), and requested Production (human decision 01a2819a-84a5-7d87-9e47-d9306e27b650, #1630) (task:01a274bb, by:Software Engineer/software_engineer)
- [2026-12-17T02:03:44Z] #1256: nvm2c joins a tagged and an exact scalar record-array literal field (the typechecker NSType literal that refused natively) through the checked ARR_PUSH conversion; new test-nvm2c-record-literal-join plus negative unit cases (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T02:44:01Z] #1254: C-seed native emission gives legal NanoLang locals/parameters that are C keywords (e.g. `signed`) a private __nl_kw_ C spelling via src/native_local_names.h; new test-native-c-keyword-locals; follow-ups #1632 (keyword field names), #1633 (shadowing initializer) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T03:21:34Z] Reject directory/FIFO/non-regular, empty and short/growing hash-cache records before allocation in load_hash_cache (#1252), with a C admission regression in test-module-builder-cache (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T03:56:39Z] Issue #1251: free NanoVirt's private extern lookup names after code generation; add leaks(1)-backed regression test-nanovirt-extern-name-ownership (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T04:18:51Z] Issue #1250: check shadow and native-compile completion clocks after reaping the child, so a delayed polling wakeup cannot admit late work; new test-native-compile-clock and a stopped-supervisor shadow regression (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T04:41:35Z] Issue #1249: C-seed, nano_virt and runtime shadow supervisors share nl_shadow_supervise_child, which checks the deadline clock on the reaping poll so a parent paused past its deadline rejects late clean completion; new tests/test_shadow_late_completion.py in test-vm-shadow-supervision (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T05:16:43Z] Issue #1248: generated record-list C now has pop/insert/remove/clear helpers, file-local helper linkage across module objects, inferred element types for untyped list locals, and an E001 refusal for same-spelled cross-module record lists (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T06:02:11Z] Issue #1234: add read-only provider-recovery cross-check (docs/evidence/provider-recovery-crosscheck-20261216) re-verifying 12 journal hashes, 1,957 recovered mappings/791 blobs against archive manifests, and that 104 unpublished prototype paths have no recorded digest; ROADMAP row added, issue stays open (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T06:18:59Z] Issue #1229: record current-source (bc4fae87) terminal-phase diagnosis on sparky; nanoc_v06 C-seed qualification passes 600/10 unchanged limits, post-flush gap is child exit teardown (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T06:47:54Z] Issue #1228: REPL keeps checked nominal annotations on live bindings (checker placeholders dropped, nominal name moved onto evaluated binding), :load is now type checked, src/repl.c builds again on main; make test-repl-nominal-bindings (8 cases, 2 mutations caught) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T07:20:47Z] Issue #1227: rejected REPL admissions (interactive, :load, :reload new functions, failed imports) withdraw every declaration, generic instance, import alias and newly cached module via a ReplCheckpoint; prior bindings/values/modules keep identity, :save records only accepted input; make test-repl-admission-rollback (12 cases, normal + ASan/UBSan, 2 mutations caught) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T07:37:31Z] Interpreter: lease an already-read STRING identifier operand across a sibling that rebinds it, fixing the ordinary-mode use-after-free in (+ shared_text (change_text)); add test_eval_string_sibling_mutation_lease (#1217) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T08:02:48Z] #1213: fresh STRING literals/concat/field-copy/user-call temporaries consumed by read-only interpreter operations are now released (PR #1644 from main, commit 8515882c1; new test_eval_string_literal_temporaries_retired). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T08:19:14Z] #1211: interpreter List_T_push record roots survive owning-binding replacement; env adopts rooted headers and frees them once at teardown (new test_eval_typed_list_record_roots; eval_io_faults.o now depends on headers) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T08:31:48Z] #1209: native bin/nano now links tracing and honors --trace-all/--trace-function/--trace-var/--trace-scope/--trace-regex before the script only, keeps script argv stable, traces main and nested scopes with pre-assignment old values, and runs shadows automatically under nanoc's supervised deadline, refusing the run on failure (new make test-nano-cli-tracing) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T08:40:15Z] #1205: REPL :reload checks against borrowed live function signatures (cross-references resolve), rejects signature changes, checks new functions with their shadows and drops checker placeholders; new test-repl-callable-lifetimes gate (9 cases) in test-units (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T08:51:33Z] #1204: nvm2c widens exact-array vs boxed record-result fields (empty-factory branch + nested-array element, either order) to boxed storage and boxes exact array tags on boxed field reads; new make test-nested-array-record-results (24 valid sanitized cases + wrong-element refusal) in test-one-ir-compiler (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T09:03:40Z] #1203: nvm_ownership_union_variant refuses the NO_INDEX validation-only sentinel (INDEX_RANGE, output bytes preserved, after full declaration validation) instead of publishing an uninitialized fact; regressions in test-ownership-contracts (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T09:28:07Z] #1199: pure driver forwards public callables through re-exporting modules (bind_public_reexports, ported from PR #1168) and keeps declared map_* signatures over generic builtin results, so a std/lib.nano re-exported map_put yields HashMap, not void (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T09:44:54Z] #1197: typechecker refuses distinct named opaque handles at record/union-variant fields (Set{raw:hm.raw} and reverse), visiting every if/cond/match/block/alias arm, before artifact publication; same-handle and null/generic rules unchanged; new make test-named-opaque-record-fields; follow-up #1650 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T09:55:32Z] Issue #1194: nvm2c constructs checked null opaque carriers (OPAQUE_NULL) in canonical C AOT; added make test-nvm2c-opaque-null; filed #1652 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T10:08:35Z] Issue #1193: nvm2c matches the VM CAST_STRING empty-text contract for typed arrays/records/maps/functions (was 'CAST_STRING: expected int value'); <string.h> for LOAD_UPVALUE-only modules; new make test-native-cast-string-carriers and active-main collection fixture (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T10:39:55Z] Issue #1192: native StringBuilder handles are kind/liveness-checked, non-recycled registry identities; stale/wrong-kind/unknown/repeated-free builder handles no longer dereference memory; added make test-builder-handles (plain/ASan+UBSan/TSan/exhaustion/mutation) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T11:31:58Z] Issue #1190: dispatched native CI 50042795838 on fix/5.1-capture-toolchain@e07b984a75 to qualify bounded v2/v3 checkpoint export/restore and the original instrumented coverage/sanitizer consumers (cap unchanged; issue stays open pending logs) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T11:40:43Z] Issue #1189: regex replace_all copies suffixes in original-text coordinates; fixes ASan heap-buffer-overflow for growing replacements ("a a"->"long long") in src/runtime/regex.c and std/regex/regex_impl.c; adds make test-regex-replace-all-bounds (sanitized) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T11:48:33Z] Issue #1188: pure driver retains explicitly declared root-module introspection facts (name/path/exported inventory/unsafe/FFI) before flattening; undeclared roots unchanged; added root fixture/collision/undeclared tests; filed #1656 for nano_virt root path/unsafe/collision gaps (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T12:10:40Z] Issue #1187: nvm2c binds the nine std/regex runtime exports by exact builtin ABI (opaque identity, int/string array snapshots, owned/borrowed replacement text) against regex.o now linked into nano_aot_runtime.o; nano_virt and the pure producer emit exact std/regex declarations in the empty builtin namespace (manifest providers, wrong families and struct Regex stay refused); #1647 declared List<T> locals keep their element owner so the nano_virt seed type-checks again; new make test-native-regex-host-abi, test-native-regex-host-abi-pure, test-list-owner-same-name-local (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T13:13:14Z] Issue #1186: re-verified exact builtin HashMap value joins (tc_constructor_value_exact, 4e6adb1a6) on feat/5.1-service-module-integration tip bc4fae875: clang bootstrap, four-family fixture via seed-VM/stage2/ASan-UBSan C AOT, mutation reproduces E0010; filed #1658 for glibc 2.43 _POSIX_C_SOURCE harness failure; ROADMAP rows added (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T13:18:40Z] Issue #1185: recorded declared-Clang capture compiler-binding fix (3116f8f87d, PR #1176) and passing focused native qualification 45036754742 in ROADMAP (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T13:48:06Z] Issue #1184: pure source checker refuses scalar/string/record/array (non-function) lexical bindings at any call arity, incl. qualified values, dead functions and branches, before publication; new make test-selfhost-nonfunction-calls (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T14:00:18Z] Issue #1183: NanoVirt bounds emission-time parameter and function-body bindings to their top-level/nested function scope so an earlier `compute: bool` parameter no longer hides a later `fn compute() -> float`; new make test-nanovirt-parameter-scope (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T14:05:19Z] Issue #1182: recorded retained original OCI-index failure (CI45028698749/job137228228132), focused native qualification 45030266230 and integrated main CI49967203412 image/consumer terminals in ROADMAP; stage-2 ASan compile timeout routed to #1383/#1050 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T14:11:54Z] Issue #1181: nanoc_c includes a C-backed module's own module.json headers when compiling that module's NanoLang implementation (fixes unknown Uint32/SDL types); native own-header + undeclared-header regressions in tests/test_imported_callback_typedefs.py (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T14:54:59Z] Issue #1179: C frontend refuses distinct nominal records stored by array_set/array_push through direct, alias, block, if/cond/match (selected/unselected, nonlocal-return) and imported receivers on nanoc_c and nano_virt; follow-up #1660 for backend lowering of matching control-flow receivers (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T15:44:25Z] Issue #1178: user-guide Pages workflow concurrency group is per-PR (userguide-pages-pr-<n>) for pull_request and shared userguide-pages-deploy for push/workflow_dispatch; regression in tests/test_ci_workflow.py; follow-up #1661 for pre-existing CIWorkflowTests drift (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T15:53:08Z] Issue #1171: classify compiler_support capture refusal (GCC short-escape .string declines literal capture, then GNU as 2.46 refused by #1157 allowlist); module_builder now names the refused assembler and banner; short-escape regression in test_module_builder_self_capture (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T16:50:54Z] Issue #1166: record-array VM reuses its per-invocation admission proof across ASSERT resumes instead of re-running nvm_record_array_admit on every core entry (public mutation allocation-prefix campaign 69s→0.7s/tag, make test-record-array-public 436s→85s); guard _POSIX_C_SOURCE in verifier.c/value.c/vm_builtins.c for glibc 2.43 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T17:13:49Z] Issue #1159: retained private Ubuntu Clang 21.1.8 report qualification evidence on feat/5.1-nanolang-translator d75f8c423 (8/8 original methods, actual report decode/execution, GAS 2.46 debug-name reproducer); production admission unchanged (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T17:22:11Z] Issue #1158: compiler response-file capture classifies the selected driver's observed response grammar (escaped vs GCC 15 POSIX quoting) with a probe, not a version; quoted backslashes now match the real driver, unclassified/unobserved forms keep the original @file path; new real-driver grammar/limit/refusal tests (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T18:47:02Z] Issue #1157: assembler-version controls now pin the refusal of exact and malformed GNU as 2.46 banners (older/unknown refusals and 2.40/2.42 acceptance unchanged; the admit-2.46 mutation fails them); production admission unchanged (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T19:05:01Z] Issue #1156: evaluator feature-macro test now pins the guarded _POSIX_C_SOURCE request ahead of every include in src/eval.c and eval_io.c, with a late-include refusal control (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T19:46:08Z] Issue #1154: nvm2c joins a record field built from a typed array read (tagged ARR_GET carrier) with the same declared record's exact scalar field from a helper, in either branch order; payload shape and other aggregate-field refusals kept; new make test-nvm2c-record-field-array-join (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T22:09:19Z] Issue #1153: checker refuses a declared nominal record return of a distinct same-shaped record (literal/local/forwarded-call/if/cond) before C or NanoISA publication; new make test-return-record-identity; follow-up #1666 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-17T22:33:30Z] Issue #1149: free_environment releases owned effect metadata via env_free_effect_def; rejected duplicate effects and REPL rollback release theirs; new make test-env-effect-metadata (leaks/LSan); follow-up #1667 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T00:29:26Z] Issue #1147: C interpreter resolves callee globals by checked declaration identity so caller locals no longer shadow them; new make test-eval-global-bindings / test-eval-global-binding-ownership (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T00:51:15Z] Issue #1148: nvm2c keeps accepted INT/U8 control-flow joins written to array<int> via an exact BYTE_INTEGER shape leaf and checked nvalue_require_byte_integer writes; new make test-nvm2c-byte-integer-join (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T01:34:53Z] Issue #1146: C checker and NanoLang qualified calls refuse distinct same-named record arguments before publication; #1145 declared-owner alias binding without collapsing qualified names onto local records; new make test-direct-call-record-identity (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T01:51:09Z] Issue #1145: focused declared-module annotation owner regression (C unit for context restore + cross-module return/parameter/container controls on nanoc_c, nano_virt/nano_vm, nvm2c and the NanoLang producer), original-decoder evidence and #1671 follow-up (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T01:57:57Z] Issue #1142: first pure NanoLang C-emission leaf (src_nano/nvm2c/c_literals.nano) spelling NanoISA constant operands byte-identical to nvm2c, run in NanoVM and native; new make test-nvm2c-c-literals (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T02:10:37Z] Issue #1140: release block-local callable bindings and adopt fresh identifier-created callables at parameter/return boundaries in the C interpreter (0 retained bytes per scalar first-class call, LSan-clean); add test-eval-scalar-callable-allocations (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T02:22:13Z] Issue #1139: release activation-owned binding type metadata on named/first-class call, handler and for-in exits in the C interpreter (ported from PR #1141); exact strdup/free ledger test in test-eval (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T02:37:32Z] Issue #1133: JSON/filesystem native array adapters call producers/cleanups through the runtime's actual DynArray C types (shared NANO_DYN_ARRAY_ABI_TYPES declaration, ABI v1 unchanged); Clang function-type UBSan regression make test-array-adapter-function-types; follow-up #1673 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T03:01:40Z] Fix #1649: count generic list_T_push/set/insert record stores as opaque retention so the interpreter keeps #1266 literal array temporaries; src_nano dependency shadows (parse_record_spread and 10 more) pass under bin/nanoc_c, unblocking fresh source producers for #1127 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T04:21:34Z] Issue #1105: source NanoISA result query promotes checked U8/INT scalar arithmetic to INT (explicit CAST_INT operands, CAST_U8 byte narrowing), clearer string-operand refusal, new emitter shadows and make test-u8-scalar-arithmetic-source VM/native controls (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T04:35:17Z] PR #1497: verified fix/5.1-owned-pretest-loops is preserved on GitHub at 9071eadb (both the original and preserve/puck refs); triaged GitGuardian hits as SHA-256 provider digests (false positives); PR kept as archival draft (task:01a274f0, by:Software Engineer/software_engineer)
- [2026-12-18T04:36:58Z] PR #1496: verified fix/5.1-owned-observation-pretests is preserved on GitHub at 2954ec0e (both the original and preserve/puck refs); triaged 7 GitGuardian hits as SHA-256 build-provider digests (false positives); PR kept as archival draft (task:01a274f0, by:Software Engineer/software_engineer)
- [2026-12-18T04:40:33Z] PR #1495: verified fix/5.1-owned-nested-paths is preserved on GitHub at 3422f6fb (both the original and preserve/puck refs); NanoCore proof gate passes; PR kept as archival draft (task:01a274f0, by:Software Engineer/software_engineer)
- [2026-12-18T06:56:25Z] PR #1607: verified sparky missing-workspace archive (135 contexts) at e22140d0: bundle sha256 matches manifest, restores independently from GitHub prerequisite 85df6126, 134 HEAD/index-tree GitHub matches plus 1 bundle-carried context, 1544 exported blobs credential-clean; PR kept as archival draft per #1678 (task:01a278d7, by:Software Engineer/software_engineer)
- [2026-12-18T06:58:56Z] Moved `make examples` out of per-PR CI into the pre-release qualification workflow pre-release-examples.yml (Linux x64, Linux ARM64, macOS ARM64) with build/test/infra failure classification and an aggregated release receipt; per-PR 'Strict examples (x64)' now runs only escaped-example regressions (task:01a287cb, by:QA Engineer/qa_engineer)
- [2026-12-18T07:36:08Z] Recorded the passing v5.2.0 `make examples` pre-release receipt (run 50247892769 at 5c023d77: linux-x64, linux-arm64, macos-arm64 each 180 examples, zero failures); macOS leg exports the keg-only readline pkgconfig path; classifier treats nanoc module package refusals as infra (task:01a287cb, by:QA Engineer/qa_engineer)
- [2026-12-18T07:53:20Z] Declared v5.2.0 required release platforms linux/amd64, macos/arm64 (xcode-27) and windows/arm64 with release targets and release/pre-release workflows in vteam.project.json; added release-platform-matrix.yml and scripts/release_platform_gate.py, which refuse partial-platform promotion from leg receipts and live hub ci/status; make test-release-platform-gate (#1684, follow-up #1685) (task:01a287c8, by:Operations Engineer/operations_engineer)
- [2026-12-18T08:13:31Z] Adopt literate-ai 1.5.2 as the pinned build & SDLC driver: native litai/ adoption, sha256-pinned wheel + constraints (tools/litai), scripts/litai_sdlc.py authority->build->test->qualify->package->receipt cycle, make litai-* targets, litai-sdlc.yml on linux-amd64/macos-arm64/windows-arm64 with all-platform receipt verification (#1687) (task:01a287cb, by:Operations Engineer/operations_engineer)
- [2026-12-18T10:27:05Z] v5.2.0 examples refresh (#1688): retired the MAC-ledger advanced/mac_* demos and the duplicate advanced/unsafe_demo; rebuilt 8 silently-excluded language examples; added ownership/borrows, records/unions, NanoISA tour (native = nano_vm = nvm2c), NSI File and Socket service, scripted REPL session and example-local native FFI examples; `# Grants:` headers drive service builds and VM coverage; `make test-examples-index` keeps docs/EXAMPLES_INDEX.md and the userguide pages aligned; fixed a spurious E0036 for borrow arguments in emitted C bodies (task:01a287cb, by:Software Engineer/software_engineer)
- [2026-12-18T10:58:35Z] v5.2.0 documentation (#1693): docs/PLATFORMS.md platform matrix (linux-amd64, macos-arm64 pass; windows-arm64 required, not yet native #1685), docs/RELEASE_5.2.md and complete 5.2.0 notes under [Unreleased]; CONTRIBUTING/userguide/releasing skill describe the literate-ai 1.5.2 SDLC cycle and pre-release gates; stale 4.5/5.0/5.1 claims fixed in README, MEMORY.md, FEATURES.md, SPECIFICATION (nominal records), RELEASE_5.0, NANOISA_ONLY and the deck README; `make docs-site-check` (mkdocs --strict, zero warnings) with a repo-link hook, docs-site.yml and test-mkdocs-repo-links; follow-up #1694 (task:01a287cb, by:Software Engineer/software_engineer)
- [2026-12-18T11:06:40Z] Issue #1678: merge main's evidence cleanup (#1679) into vteam/nanolang-work; remove the 111 evidence files the branch added after its fork point (docs/evidence now absent), move the only consumed collection metadata-counter-views-1357 byte-for-byte to tests/fixtures/legacy-evidence and repoint its test (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-18T11:20:18Z] Issue #1612: re-verified make deb / make deb-smoke / tests/test_package_deb.sh at 16ea2acf and shipped nanolang_5.1.0_amd64.deb built from a clean v5.1.0 tag worktree (--root); real apt install beside GNU nano and purge verified (task:01a2790f, by:Software Engineer/software_engineer)
- [2026-12-18T11:43:18Z] Issue #1611: resolve my project root from my own executable (/proc/self/exe, _NSGetExecutablePath) before argv[0] via one shared src/self_exe.h used by nanoc, nano, the REPL, LSP, DAP, service drivers and catalog lookup, so a bare `nanoc` run from PATH through a symlink keeps its runtime; new tests/test_self_exe_path.sh (make test-self-exe-path) (task:01a2790f, by:Software Engineer/software_engineer)
- [2026-12-18T11:54:11Z] PR #1614 (#1374): rebased fix/1374-json-utf8 onto main (ROADMAP append conflict resolved), declared _POSIX_C_SOURCE in tests/test_diagnostics.c; UTF-8 JSON diagnostics regression passes under -fsigned-char and -funsigned-char with -Werror (task:01a2797f, by:Software Engineer/software_engineer)
- [2026-12-18T12:55:47Z] PR #1617 (#1365 gc shutdown saved-next UAF fix) rebased onto main 79b1b469b as e40c7cbc8c; re-verified repro, normal+ASan/UBSan test, 4 mutations, regressions and check-fast; auto-merge pending CI (task:01a279b7, by:Software Engineer/software_engineer)
- [2026-12-18T13:03:07Z] PR #1615 (#1367): rebased HTTP boundary repair onto main 79b1b469bb, added unterminated request-line fragment control, re-verified O3/ASan/mutants/check-fast/HTTP examples (task:01a279b7, by:Software Engineer/software_engineer)
- [2026-12-18T13:28:42Z] PR #1618 (#1303): replant source `at` bounds route test onto rewritten main as 2447ee6008; 8 tests OK (expected failures=1, 0 skipped), check-fast OK (task:01a279ef, by:Software Engineer/software_engineer)
- [2026-12-18T13:53:18Z] PR #1619 (#1363): rebased parser_with_position/error record-update port onto main 79b1b469bb (ROADMAP conflict resolved, parser diff unchanged); make stage1 and check-fast pass; hosted CI re-run (task:01a27a27, by:Software Engineer/software_engineer)
- [2026-12-18T14:09:27Z] Issue #1622: compile_expr (src/nanovirt/codegen.c) fixes the F1 operand order. The original swap witness was mirror-symmetric, and a two-line swap cancelled itself in _mutant. Added a real operand-swap lowering mutation control that the checker rejects (PR #1697) (task:01a27a5f, by:Software Engineer/software_engineer)
- [2026-12-18T15:15:32Z] Issue #1280: replant PR #1624 publication handoff onto rewritten main as d94c369e4b; 58/58 controls pass, dispatch mutant fails (task:01a27a97, by:Software Engineer/software_engineer)
- [2026-12-18T15:57:59Z] Issue #1626: nvm2c checks HM_* map keys through a separate checked-payload shape view and binds vm_bytes_from_string to an exact integer-array host ABI; the retained #1263 Symbol-prefix module now translates and runs SCOPE-COPY-OK natively (ordinary + ASan/UBSan) (task:01a27b07, by:Software Engineer/software_engineer)
- [2026-12-18T16:05:35Z] PR #1627 (#1259): rebased the qualified-call projection fix onto main (77b30e66da) and re-verified it with the projection test (reverting the fix makes it fail), test-nanovirt 92/92 and check-fast (task:01a27b07, by:Software Engineer/software_engineer)
- [2026-12-18T16:11:25Z] Issue #1630: verified v5.1.0 production release publishes staging digest 03b9209b…6b6c (download + apt quickstart); filed #1699 for an unpromoted second production-channel .deb (task:01a281a4, by:Software Engineer/software_engineer)
- [2026-12-18T16:17:34Z] Issue #1257: rebased PR #1629 (legacy nanoc_c route added to test-cseed-generic-functions) onto main 4561e65191; both routes 23/23 OK and check-fast OK at 9ae7bf7b81 (task:01a281a4, by:Software Engineer/software_engineer)
- [2026-12-18T16:26:43Z] Issue #1256: rebased PR #1631 (nvm2c tagged/exact record-array literal field join) onto main at b444d17ade; re-verified test-nvm2c-record-literal-join (fails without fix), test-nvm2c 2447/0, check-fast; CI failures were macOS clang requalification and sanitizer timeout (task:01a281dd, by:Software Engineer/software_engineer)
- [2026-12-18T16:35:59Z] Issue #1638: typechecker module-context strings and enum module names are environment-owned and released (root type_check 16 B, type_check_module std/env 8 B leaks gone under LSan); new test-typechecker-module-context-ownership leak gate (task:01a28259, by:Software Engineer/software_engineer)
- [2026-12-18T16:50:26Z] Issue #1637: NanoVirt refuses emission when its expression recheck raises a type diagnostic (no more printed E001 with exit 0); std/env shadows compile and run with their argv local intact; new test-nanovirt-shadow-diagnostics + test_codegen fail-closed regression (task:01a28259, by:Software Engineer/software_engineer)
- [2026-12-18T17:30:52Z] Issue #1635: type result_unwrap payloads of module-bound std Result so native == on Result<string,...> lowers to strcmp (clang -Wstring-compare, GCC pointer compare); add make test-native-result-string-equality; split macOS-only resource-effect-checker shadow failure to #1702 (task:01a28259, by:Software Engineer/software_engineer)
- [2026-12-18T18:07:35Z] Issue #1633: C-seed native let evaluates a self-mentioning shadowing initializer into a private __nl_shadow_init_ temporary, so it reads the outer binding (native matches NanoVirt/VM); native_c_keyword_locals fixtures gain self-referential nested shadows plus shadow_initializers.nano (task:01a28259, by:Software Engineer/software_engineer)
- [2026-12-18T18:42:07Z] Issue #1632: give C-keyword struct and union field names the private __nl_kw_ native C member spelling (nl_native_c_field_name) across declarations, reads, set writes, constructors, spread, match payloads, generic unions and to-string helpers; existing record layouts unchanged; make test-native-c-keyword-fields; follow-ups #1704-#1707 (task:01a28259, by:Software Engineer/software_engineer)
- [2026-12-18T19:07:20Z] PR #1636 (#1252 hash-cache admission): rebased onto main (CHANGELOG conflict resolved keeping both sides) so CI finally runs; re-verified on Linux x86_64 (test-module-builder-cache, ASan/UBSan detect_leaks=1 admission test, unfixed-loader 0x8000000000000000 abort control, check-fast, original BytecodeShadows foreign-cache tests); squash auto-merge enabled (task:01a28259, by:Software Engineer/software_engineer)
- [2026-12-18T19:33:05Z] Issue #1639: interpreter list_<Record>_insert/set now store a create_struct copy like push (shared eval_list_record_slot, #1649 retention kept) instead of aliasing the caller's record, which crashed on read-back after rebinding; tests/test_list_record_insert_set_copy.nano plus make test-list-record-insert-set-copy check interpreter, native nanoc_c and VM parity (task:01a28292, by:Software Engineer/software_engineer)
- [2026-12-18T20:32:25Z] PR #1640 (Issue #1248): rebased onto main and fixed stage2/bootstrap E001 by making list bindings record their own element identity; pushed fix/1248-record-list-helpers at 944679d4f1 (task:01a28292, by:Software Engineer/software_engineer)
- [2026-12-19T03:47:01Z] I preserve compiler setup diagnostics in my pre-release examples receipts and repair the Nano Emacs module header collision. (task:01a287cb, by:QA Engineer/qa_engineer)
- [2026-12-19T03:50:29Z] Issue #1641: I report unchanged REPL function reloads, list public functions under :modules, and run the hot-reload suite in test-units (task:01a282ca, by:Software Engineer/software_engineer)
- [2026-12-19T03:57:05Z] I expose the shared runtime clocks to interpreter FFI and restore the random sentence example (#1643) (task:01a28303, by:Software Engineer/software_engineer)
- [2026-12-19T04:25:09Z] I link tracing into NanoVirt packaged interpreters so they can use my evaluator (#1209, #1667) (task:01a2833b, by:Software Engineer/software_engineer)
- [2026-12-19T05:03:58Z] I retire fresh STRING operands beyond sixteen record fields and in dedicated union construction in PR #1644 (#1213). (task:01a2833b, by:Software Engineer/software_engineer)
- [2026-12-19T05:33:47Z] I refuse nonzero integers at NanoVM opaque foreign parameters and still accept integer zero and OPAQUE_NULL (#1652). (task:01a28373, by:Software Engineer/software_engineer)
- [2026-12-19T05:42:30Z] I check and lower if-expression record field values in NanoVirt and native C, and emit opaque match results as native pointers (#1650). (task:01a28373, by:Software Engineer/software_engineer)
- [2026-12-19T06:05:38Z] I record my #1649 shadow verification and track default-deadline qualification under #1298. (task:01a28373, by:Software Engineer/software_engineer)
- [2026-12-19T06:12:17Z] I verify literal-zero opaque argument publication and preserve prior output for a nonzero argument (#1197), and track local opaque relabeling separately (#1711). (task:01a28373, by:Software Engineer/software_engineer)
- [2026-12-19T06:25:32Z] I read C bool extern results at their declared width in NanoVM and verify my collections shadows with Clang (#1653). (task:01a283ab, by:Software Engineer/software_engineer)
- [2026-12-19T06:30:36Z] I retain explicit root module paths and unsafe markers in NanoVirt and reject ambiguous module identities before publication (#1656). (task:01a283e3, by:Software Engineer/software_engineer)
- [2026-12-19T06:33:13Z] I copy split segments and capture groups in my legacy regex implementation and test both C implementations with the full bounds harness (#1654). (task:01a283e3, by:Software Engineer/software_engineer)
- [2026-12-19T06:38:51Z] I require the undeclared-root introspection probe to publish and return empty facts on NanoVM and sanitized native (#1188, PR #1657). (task:01a283e3, by:Software Engineer/software_engineer)
- [2026-12-19T06:57:56Z] I preserve a preselected POSIX feature level in my generated C and native runtime builds (#1658). (task:01a2841b, by:Software Engineer/software_engineer)
- [2026-12-19T07:35:59Z] I lower control-flow array_set and array_push receivers in C and NanoVirt, preserving their element layout, selected bindings, and lexical returns (#1660). (task:01a2848c, by:Software Engineer/software_engineer)
- [2026-12-19T07:43:51Z] I check my current CI workflow policy with `make test-ci-workflow` before building in CI (#1661). (task:01a284c3, by:Software Engineer/software_engineer)
- [2026-12-19T07:50:07Z] I verify my per-PR Pages groups and shared deployment group against current main (#1178, PR #1662). (task:01a284c4, by:Software Engineer/software_engineer)
- [2026-12-19T08:20:56Z] I match GNU linker response capture to the selected toolchain's observed quoting grammar (#1664) (task:01a28562, by:Software Engineer/software_engineer)
- [2026-12-19T08:27:07Z] I preserve the selected driver's response-file quoting on main and exercise versioned Clang 23 in the driver comparison (task:01a28562, by:Software Engineer/software_engineer)
- [2026-12-19T08:59:54Z] I verify that refusing an INT/FLOAT array write preserves prior native output (#1148). (task:01a286ac, by:Software Engineer/software_engineer)
- [2026-12-19T09:13:16Z] I emit the byte-integer helper for marked array writes and use my shared DynArray type for regex adapters (#1675). (task:01a2871c, by:Software Engineer/software_engineer)
- [2026-12-19T09:26:45Z] I refuse qualified extern function values before emitting C (#1673). (task:01a2871c, by:Software Engineer/software_engineer)
- [2026-12-19T09:50:03Z] I refuse qualified access to private imported records before publishing native code or NanoISA (#1671). (task:01a2871c, by:Software Engineer/software_engineer)
- [2026-12-19T10:04:48Z] I verify the #1139 activation metadata fix on the team branch and carry PR #1672 forward onto current main (task:01a2871c, by:Software Engineer/software_engineer)
- [2026-12-19T10:16:06Z] I resolve the main-branch conflicts for #1146 in PR #1670 and verify the direct-call refusal, prior-output, and valid controls on Linux (task:01a2871d, by:Software Engineer/software_engineer)

- [2026-12-19T10:25:30Z] I reduce C-seed shadow setup cost and add an xcode-27 qualification receipt at the original 10-second deadline (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-19T10:55:41Z] I add native Windows ARM64 release qualification for my C toolchain, interpreter, NanoVM, and NanoVirt (task:01a287cb, by:Software Engineer/software_engineer)
- [2026-12-19T11:26:36Z] I integrate the reviewed #1280 publication handoff with current main and verify my shell refusal controls (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T11:45:11Z] I use the C seed and module index for my NanoISA module test and prepare hosted sharded sanitizer qualification under #1053 and #1383. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T11:51:27Z] I record the live merge rules and proposed qualification contexts and audit both against GitHub under #1051 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T11:59:54Z] I restore the replay-qualified Darwin capture tools and Apple ld response grammar, and record why I keep the hosted gate non-blocking under #1049. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T12:15:55Z] I classify hosted CI failures, bound targeted reruns, and retain qualification logs and resource measurements. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T12:55:55Z] I reproduce the original GCC diagnostic and verify my merged disassembly fixture repair under Linux sanitizers (#1036). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T13:05:20Z] I resolve my NanoISA foreign-build FFI path header and recheck my GCC and leak-enabled sanitizer harnesses (#982). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T13:24:06Z] I record my approved Production installer identity and exact-tag acceptance failures under #976. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T13:28:27Z] I remove the affine test’s platform-specific compiler path, reuse its self-hosted emitter, balance the full-suite shards with hosted timings, and repair test setup, service fixture linkage, and NanoVirt effect shadow lowering (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-19T14:03:25Z] I extend my fast compiler gate with native Make test recipes, shared private union flags and fortified sanitizer diagnostics (#1046). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T14:19:20Z] I select the native Windows ARM64 toolchain for the pinned SDLC and restore the VM example reporting gate (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T14:49:28Z] I record my passing native Windows ARM64 suite and checksummed v5.2.0 candidate archives (#1685). (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T15:08:37Z] I require my pinned SDLC release label to match my source version before build (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T15:23:26Z] I require a completed release CI run at an identified commit and reject ambiguous platform or gate job evidence (#1684) (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T15:26:11Z] I resolve Homebrew SDL2_mixer’s keg-only readline dependency during macOS module builds (#1683) (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T15:51:33Z] I refresh my draft release platform matrix against main and require a completed run, unique passing platform jobs, and aggregate verification (#1684, PR #1686). (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T15:55:16Z] I bind pinned SDLC receipts to my selected release, source version and build plan, and record the native Windows authority pass and parser shadow failure (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T16:02:18Z] I replay downloaded SDLC receipts alongside their aggregate report and still require receipts for qualification (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-19T16:36:08Z] I lower mixed borrow and value calls with control flow, string output and executable main shadows, and run my VM example shadows from the repository root (#1691, #1725) (task:01a288bf, by:Software Engineer/software_engineer)
- [2026-12-19T17:02:38Z] I preserve user union tags and payloads through C-seed array literals and iteration (#1690) (task:01a288bf, by:Software Engineer/software_engineer)
- [2026-12-19T17:18:51Z] I emit exhaustive guarded match statements with explicit native control flow so returning arms compile under default -Werror (#1689). (task:01a288bf, by:Software Engineer/software_engineer)
- [2026-12-19T17:50:10Z] I record working-branch examples verification and the examples PR qualification run on current main under #1688 (task:01a288bf, by:Software Engineer/software_engineer)
- [2026-12-19T18:06:48Z] I repair Full Suite fixtures and native collection checks and rebalance my v5.2.0 test gate. (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-19T18:06:50Z] Eliminate redundant module list generation and Windows shadow-child module rebuilds (#1724), and complete the pinned literate-ai 1.5.2 SDLC plan for Linux, Darwin, and Windows ARM64 (#1687). (task:01a287cb, by:Operations Engineer/operations_engineer)
- [2026-12-19T18:29:11Z] Link -lcrypt32 and -lpthread into Windows shared C modules so compiler_support links under MSYS2 CLANGARM64 (#1687, #1724). (task:01a287cb, by:Operations Engineer/operations_engineer)
- [2026-12-20T04:20:06Z] I record my native Windows ARM64 build, suite receipt and verified v5.2.0 candidate ZIP from run 50579559463. (task:01a287cb, by:Software Engineer/software_engineer)
- [2026-12-20T04:28:16Z] I record my historical evidence purge plan, rehearsal, and release-tag test dependency under #1695 (task:01a288f7, by:Software Engineer/software_engineer)
- [2026-12-20T04:32:45Z] I stage every pinned release version mirror and require version agreement again before tagging (#1694). (task:01a288f7, by:Software Engineer/software_engineer)
- [2026-12-20T04:38:10Z] I update my [v5.2.0 release notes](docs/RELEASE_5.2.md) and supersede the earlier candidate snapshot: Linux amd64, macOS arm64 and native Windows arm64 passed the checksummed platform matrix at e28a755286, all 194 examples passed on each examples leg at that source, the C-seed match and union-array fixes, bounded NanoISA borrow calls and Nano Emacs build repair landed, my release script updates every version mirror, and v5.1.0 reached Production. My Full Suite workflow uses twelve unit shards and a parallel tail while hosted qualification remains open. I restore strict MkDocs links to pinned historical evidence. (task:01a288f7, by:Software Engineer/software_engineer)
- [2026-12-20T04:57:36Z] I reclaim nested interpreter record copies and fresh builtin callables, and check deferred array ownership with LeakSanitizer (task:01a2899f, by:Software Engineer/software_engineer)
- [2026-12-20T13:16:24Z] I exercise owned TCP in my live File and WebSocket fixture and check standalone and mixed WebSocket source through both compiler generations in CI (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T14:17:14Z] I verify my #1318 POSIX feature guard and paired source custody and record the strict VM string-boundary refusal under #1731. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T14:36:18Z] I keep C-keyword locals and parameters distinct from source names that use my native spelling prefix (#1254) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T14:50:28Z] Record my original Linux shadow failure archive and the remaining #1251 sanitizer and #1249 completion gates (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T15:06:11Z] I release the #1249 shadow regression through a file gate after observing its supervisor stop so sanitizer speed leaves the three-second control intact (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T15:41:20Z] I restore my native Stage2 shadow-only products, source-only notice, and supervised foreign shadow calls (#1738) (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T16:39:33Z] I release C-seed import metadata after collecting native headers, including for C modules without a header list (#1739). (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T16:45:41Z] I release my imported parameter record temporaries and NanoVirt qualified lookup names (#1737, #1251) (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T16:50:59Z] I check the logged sanitizer shell and known host shells in my immutable image smoke test (#1736). (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T17:05:06Z] I lower str_join as a string-producing NanoVM host call in my self-hosted NanoISA emitter and verify the historical C-text record (#1735). (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T17:17:33Z] I translate the exact vm_str_join builtin ABI to native C and check VM and sanitized native parity (#1733). (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T18:27:39Z] I release the creating environment's interpreter HashMap custody when a second environment or C destroys the map (#1732). (task:01a2940d, by:Software Engineer/software_engineer)
- [2026-12-20T19:09:09Z] I record the #1295 main merge and track the #1732 destructor follow-up through PR #1741 and final-candidate qualification. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T19:23:19Z] I resolve late nested-array write shapes and retain the nonrecursive regression and callerless refusal under #1262 (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-20T20:18:25Z] I verify the #1741 HashMap destructor port with the focused sanitizer and full normal evaluator gates. (task:01a294ed, by:Software Engineer/software_engineer)
- [2026-12-20T21:31:55Z] I qualify my PR #1168 affine projection repair with all 20 original consumer methods using my hosted Stage 2 (#1742). (task:01a294ed, by:Software Engineer/software_engineer)
- [2026-12-20T21:54:21Z] I retire owned callable results after standalone REPL display and computed dispatch, and run the three unchanged original callable controls in ordinary units (#1205). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T22:26:26Z] I run the #1204 nested-array record regression with an explicitly selected native Stage 2 producer and check each frontend preserves prior output when it refuses the wrong element type. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T23:23:47Z] I verify my original standard-root, direct collection and import-alias fixtures on PR #1168 through legacy native and both NanoVM producers (#1199). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T23:39:29Z] I qualify the original collection and checked Builder thread assertions with native Linux ARM64 GCC 13 at unchanged flags and limits (#1198). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-20T23:45:36Z] I retain standalone REPL ASTs and sources beyond 4,096 inputs and release them at session teardown (#1743). (task:01a29595, by:Software Engineer/software_engineer)
- [2026-12-20T23:54:42Z] I keep unsupported-opcode refusal and prior-output preservation under test beside my opaque-null C AOT checks (#1194). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T00:11:33Z] I verify my full advanced collection assertion body on NanoVM and sanitized C AOT and extend my CAST_STRING guards for byte and boxed values, source effects, and prior output (#1193). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T00:40:02Z] I route declared StringBuilder calls through my checked provider and require canonical collection owners and exact artifact signatures in my pure producer (#1192). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T00:54:46Z] Issue #1190: I verify the original pack refusal and bounded metadata round trip, and retry the pinned hosted checkpoint jobs after an Ubuntu Snapshot outage (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T01:12:56Z] Issue #1187: I replay my exact pre-repair split module in NanoVM and keep its C-AOT refusal, run the unchanged regex sources in place, and use canonical print calls in my generated controls (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T01:52:32Z] Issue #1745: I parse unparenthesized conditional returns in my pure producer and verify scalar and record branch results and prior-output preservation. (task:01a2963d, by:Software Engineer/software_engineer)

- [2026-12-21T02:07:24Z] I verify exact HashMap joins on the pinned integration source and record the separate NanoVirt source-alias defect (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T02:49:49Z] I qualify my NanoVirt lexical scope repair on Linux and Darwin and record a separate NanoVM argument dispatch UBSan failure (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T02:58:16Z] I preserve NanoVirt source files when bytecode or wrapper output names the same file (#1747). (task:01a29675, by:Software Engineer/software_engineer)
- [2026-12-21T03:48:02Z] I record the isolated Linux Stage 1 timeout and the separate hosted cached-link refusal (#1746, #1749). (task:01a29675, by:Software Engineer/software_engineer)
- [2026-12-21T03:57:36Z] I retain bootstrap compiler refusals and reproduce the cached file_source_inputs link rejection after host generation changes (task:01a296b8, by:Software Engineer/software_engineer)
- [2026-12-21T05:24:12Z] I keep the nominal record declaration through ordinary array mutation receivers, reject conflicting continuing arms, and check contextual records on native C, NanoVirt, and my self-hosted source route. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T06:07:04Z] I require passing candidate examples before tagging, classify GNU Make deadlines, and add Windows ARM64 to the matrix (task:01a287cb, by:QA Engineer/qa_engineer)
- [2026-12-21T06:17:46Z] I bind my v5.1.1 publication handoff to exact release work, reviewed readiness, and checksummed assets (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T06:37:32Z] I propagate failures from my Memory Sanitizers bootstrap and unit shards to the aggregate CI check (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T06:50:58Z] I record the Darwin qualification failures and keep the gate non-blocking while I qualify the lexical handler repair on the integrated source. (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T07:07:06Z] I verify my hosted Ubuntu qualification resource and log receipts and classify stalled snapshot downloads and Darwin capture-tool refusals (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T07:50:52Z] I expand my fast gate to replay sanitizer builds and share private harness compile profiles, and bound my cyclic report variant lookup. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T08:58:54Z] I bind my final publication handoff to the reviewed issue discussion, landed release PR and hosted pre-tag evidence (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T09:34:00Z] I schedule all proposed merge checks on documentation-only pull requests and test the workflow names against the ruleset proposal. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T09:49:21Z] I enforce leak detection in my native sanitizer fixtures and qualify them on hosted Linux and Darwin (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T10:41:08Z] I verify the #980 source-snapshot corrections and record the remaining Darwin and reconstruction gates (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T18:00:38Z] I verify Linux and Darwin corpus receipts and record hosted sanitizer shard failures and outstanding Production verification (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T18:29:23Z] I replay standalone hosted C fixtures and their private defines in check-fast (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T19:16:59Z] I restore LLVM runtime IR verification, default shadow deadlines, and native link flags in my sanitizer fixtures (#1053, #1757) (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T19:20:59Z] I restore the pinned LLVM, LLD, Wasmtime, and Node closure and preserve sanitizer link flags for managed fixtures (#1757) (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T19:22:44Z] I build position-independent runtime providers for my instrumented artifact string fixtures (#1757) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T19:34:59Z] I check the active bootstrap shadow deadlines and reconcile my proposed merge-check workflows with main (#1051). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T19:38:33Z] I read ANSI job logs with current and older GitHub CLI versions and report unexpected retrieval errors (#1048). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T20:20:43Z] I qualify my expanded GCC fast gate against the 1,200-second budget and make my OpenCL kernel cache copy bounds explicit (#1046). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T20:53:33Z] I link my Windows Readline module with Termcap for strict examples qualification (#1750). (task:01a287cb, by:QA Engineer/qa_engineer)
- [2026-12-21T21:00:17Z] Record verified literate-ai 1.5.2 SDLC receipts for Linux, Darwin, and Windows ARM64 (run 50579559207 at e28a755286; docs/release-gates/litai-sdlc-v5.2.0.json) and repair two subsequent SDLC regressions on vteam/nanolang-work (move Win32 file identity into nl_win_file_identity to avoid TokenType collision in src/nanovirt/main.c; treat if/else tails as value-leaving in src/nanovirt/codegen.c so nl_result_propagation.nano passes test-vm-examples) (#1687, #1724) (task:01a287cb, by:Operations Engineer/operations_engineer)

- [2026-12-21T21:59:00Z] I build the flat-array query fixture as PIC and load ASan before Python opens it (#1757). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T23:01:33Z] I wait for delayed release PR checks and require a successful sanitizer verdict under the proposed merge policy (#1051, #1755). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T23:02:46Z] I size the sanitizer registration wait for both bootstrap stages and the unit-shard stage in the #1053 producer (#1755). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T23:21:35Z] I honor hosted optimization flags in my fast gate, share equivalent compiler inputs, and clear GCC 15 diagnostics (#1046). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-21T23:26:16Z] I verify both complete Darwin snapshot receipts, locate the October refusal at the selected cc1as hash check, and record the integrated rerun for #980. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T23:45:04Z] I package an exact pre-tag release candidate with version checks, a fresh-extraction quickstart and checksummed archives (#1610). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T06:52:43Z] I keep the mixed-service dispatch driver warning-clean and record the hosted sanitizer results (#1053, #1757). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-22T09:18:38Z] I retire NanoVM file-read buffers after copying the text and record producer timings in two sanitizer fixtures (#1053, #1383, #1760). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T09:38:07Z] I document how I verify hosted merge-check registration on a prose-only PR. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T09:39:58Z] I record the hosted prose-only merge-check evidence and the recurring Darwin One IR deadline in my roadmap. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T10:03:20Z] I verify the #980 Linux and Darwin retirement receipts and update the Darwin qualification draft against main. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T10:17:02Z] I rebalance my instrumented unit suite across eight shards using hosted timings and retain the 120-minute step limit. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T10:26:54Z] I reuse resolved shape roots during C translation and preserve the generated C in both public-global controls. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T12:46:19Z] I verify the #980 shell-fragment correction, bound the October hash diagnosis, and record my current Ubuntu retirement receipts. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T13:12:37Z] I isolate the longest Full Suite shard, preserve live borrow paths across ordinary calls, and repair the calculator and release-gate fixtures. (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-22T14:25:50Z] I restore jq to my pinned sanitizer image, run the release workflow controls at image admission, and refuse a missing fixture dependency before polling. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T15:31:03Z] I record the sanitizer checkout failure after the PR merge ref moves and pin the active runs' exact commits (#1053, #1763). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T16:28:06Z] I verify all eleven proposed merge-check names on code and prose-only PRs, including delayed sanitizer registration. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T17:48:09Z] I isolate dispatch-equivalence VM builds and order rebuilt socket fixture objects before their compiler archives (#1053, #1383, #1757). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T19:42:03Z] I retain the exact sanitizer run source for delayed jobs (#1763). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T19:53:17Z] I admit the retained-source host steps in my instrumented image smoke check (#1763). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T20:40:58Z] I record the hosted #1051 registration evidence and the outstanding sanitizer wait and producer requirements. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-22T21:59:06Z] I isolate my native-link fixtures from bootstrap inputs and retain timing reports before my first shard target finishes (#1053, #1383). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T00:09:05Z] I retain the hosted pinned-image timeout and the exact sanitizer qualification still due (#1053, #1048). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T02:12:38Z] I reuse one signed snapshot index refresh for both instrumented-image installs and record my hosted sanitizer retry (#1053, #1048). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T04:28:52Z] I retire C parser record-spread operands and statements in rejected blocks (#1765, #1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T05:42:26Z] I record native Windows ARM64 qualification in my Unreleased notes and retain the original blocker as history (#1685). (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-23T05:48:56Z] I build and test my checked StringBuilder provider before the Forth interpreter case in the native release suite (#1685, #1192). (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-23T06:47:33Z] I drain deferred NanoVM arrays before tearing down the VM heap (#1766, #1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T08:49:20Z] I inherit native link flags in my mixed-layout descriptor fixture and record the hosted sanitizer cutoff (#1757, #1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T09:01:51Z] I replay my three-platform release gate (#1684) against passing and partial GitHub runs and record the remaining main integration and hub verification. (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-23T09:05:28Z] I declare Windows ARM64 in my pre-release examples workflow metadata and worker evidence and check that my project profile matches the examples matrix (#1684, #1750). (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-23T10:15:03Z] I verify the three-platform release gate at the work-branch candidate and reconcile the main integration draft (#1684). (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-23T11:30:36Z] I preserve wide record and union elements in native arrays and check the version 2 layout at foreign boundaries (#1690, #1727). (task:01a288bf, by:Software Engineer/software_engineer)
- [2026-12-23T12:04:12Z] I verify my NanoVirt and checker ownership port locally and record the exact hosted qualification for my blocking sanitizer check (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T12:08:05Z] I record my remaining standalone NanoVirt C leak control under #1149. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T13:00:55Z] I verify my NanoVirt checked handler-result repair for the sanitizer candidate and record the retained effects leaks and compiler deadlines (#1053, #1718). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T13:12:46Z] I release generated list metadata, retain one checked list result name, and borrow nested field type names for my leak-enabled record gates (#1053, #1149). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T13:16:43Z] I reproduce both installed enum compiler deadlines from my exact hosted sanitizer checkpoint and record the remaining fixture cutoffs (#1053, #1065, #1378). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T13:26:54Z] I reconcile my 5.2.0 release notes, platform guidance and pre-release gates with the current candidate (#1693). (task:01a288f7, by:Software Engineer/software_engineer)
- [2026-12-23T14:02:49Z] I resolve record fields directly from parsed declarations and verify my Linux Stage 1 and regex targets at the original deadlines (#1746). (task:01a29675, by:Software Engineer/software_engineer)
- [2026-12-23T14:11:53Z] I bind pre-release examples receipts to the landed commit and repair strict examples portability for v5.2.0 (task:01a2973a, by:Software Engineer/software_engineer)
- [2026-12-23T15:32:22Z] I resolve Windows widget text input through my loaded SDL helpers and link my SDL_ttf consumers with libc++ (task:01a2973a, by:Software Engineer/software_engineer)
- [2026-12-23T16:02:27Z] I forward Windows SDL-family FFI exports to the installed package DLLs and share SDL state across module DLLs (task:01a2973a, by:Software Engineer/software_engineer)
- [2026-12-23T16:19:37Z] I give my ConPTY child console-owned standard streams when the host redirects its own (task:01a2973a, by:Software Engineer/software_engineer)
- [2026-12-23T16:54:03Z] I record the direct field lookup port and its exact sanitizer qualification under my unchanged shard limits (#1053, #1383). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T18:01:33Z] I retain fresh Linux Stage 1 replay evidence, verify the field lookup fix, and compare deadline behavior under a fixed CPU budget (#1746). (task:01a29675, by:Software Engineer/software_engineer)

- [2026-12-23T18:38:39Z] I link and compile my Windows NCurses examples against the installed CLANGARM64 package. (task:01a2973a, by:Software Engineer/software_engineer)
- [2026-12-23T19:41:34Z] I update my field lookup fixture for parser declarations and record the #1053 hosted qualification. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T21:28:29Z] I retain the inferred loop type tree and qualify the C seed ownership repairs for the sanitizer gate (#1053, #1214, #1739). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T21:48:06Z] I emit bounded layout and ownership metadata chunks in my self-hosted borrow compiler (#1756) (task:01a29853, by:Software Engineer/software_engineer)
- [2026-12-23T22:54:43Z] I build the Forth SEE closure fixture in a private directory so it preserves my sanitizer bootstrap prerequisites. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-23T23:09:20Z] I verify the hosted sanitizer fixture setup repairs and record the remaining compile deadlines (#1757, #1383). (task:01a29a36, by:Software Engineer/software_engineer)
- [2026-12-23T23:27:41Z] I verify my instrumented shape conversion on all three hosted fixtures within their original translator deadlines (#1762). (task:01a29d61, by:Software Engineer/software_engineer)
- [2026-12-23T23:48:04Z] I verify the retained sanitizer checkout, checkpoint and receipt contract after the PR merge ref moves (#1763). (task:01a29e93, by:Software Engineer/software_engineer)

- [2026-12-23T23:54:29Z] I recognize apt package progress before the pinned image build deadline (#1775) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T00:40:19Z] I bind ordinary record array elements in C-seed shadows and native for-in loops (#1768). (task:01a2a2d8, by:Software Engineer/software_engineer)
- [2026-12-24T01:06:35Z] I retry the exact sanitizer image after the pinned snapshot cutoff and verify all eight preceding shard reports (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T01:29:13Z] I record the exhausted pinned-image retry and reproduce the generic shadow stack overflow with the hosted C seed (#1053, #1257). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T01:47:04Z] I restore my compiled-in walkdir and other static OS array shims and enforce native array ABI 2 for linked foreign providers (#1769). (task:01a2a349, by:Software Engineer/software_engineer)
- [2026-12-24T03:42:41Z] I fetch my instrumented image packages concurrently from the signed Ubuntu snapshot and install them from the verified cache (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T03:53:03Z] I verify hosted instrumented image admission and offline source restoration for my blocking sanitizer candidate (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T05:50:45Z] I record Darwin capture-tool admission and the pending blocking sanitizer qualification (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T07:44:24Z] I retain the guarded #1746 deadline reproduction and verify the unchanged Linux regex targets from a clean Stage 1 build. (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T08:22:24Z] I record my passing four-platform examples receipt for the v5.2.0 work-branch candidate. (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T09:22:14Z] I retain my dedicated Linux Stage 1 deadline replay, verified corrected module, and unchanged regex test receipts (#1746). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T09:43:07Z] I verify the shared evaluator fixture on the main port in PR #1776 (#1753). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T09:46:37Z] I verify the incremental evaluator fixture upgrade and record the separate sanitizer AOT link failure (#1753, #1777). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T09:55:59Z] I link the array-bounds AOT fixture with the active sanitizer flags and record the remaining qualification failures (#1777, #1053). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:02:19Z] I verify sanitizer timing reports against my checked-out Make shard plan (#1778). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:06:00Z] I verify that a renamed and moved #976 blocks both 5.1 release paths and give my publication suite the release timeout (#1280) (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:24:44Z] I stop release PR checks when I cannot read the required-check policy and verify refusal of a hosted failed sanitizer verdict (#1755). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:27:20Z] I extend my release Make targets to accommodate delayed sanitizer check registration. (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:35:04Z] I verify all 334 unchanged reconstruction methods on Ubuntu and Darwin at my repaired shared source and PR #1720 integration. #1756 (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:38:37Z] I verify the pinned-image fixture reports and record the remaining compiler deadlines under #1383 (#1757). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T10:54:34Z] I verify file-text retirement and all six original JSON artifact methods under ASan/UBSan with leak detection (#1760). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T11:21:02Z] I account for the original parenthesized parser fixture leaks and verify the unchanged assertions under ASan/UBSan with leak detection (#1767). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T11:48:51Z] I verify my compiled-in walkdir fix and foreign array ABI refusals on Ubuntu 24.04 x86-64 (#1769). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-24T11:57:16Z] I replay the sanitizer aggregate and measure the six-shard budget gap (#1053, #1778). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T12:06:43Z] I measure repeated Clang driver hashing in my NanoAmp build and verify my GCC focused suite at the original deadline (#1772). (task:01a2a381, by:Software Engineer/software_engineer)

- [2026-12-24T12:11:59Z] I supervise my Nano Emacs worker and freeze tools on Windows and restore editor buffers after a worker deadline (task:01a2a381, by:Software Engineer/software_engineer)
- [2026-12-24T12:20:51Z] I bind SDL-family error clears, verify the mixer channel query, and document the TGA loader (task:01a2a3b9, by:Software Engineer/software_engineer)
- [2026-12-24T12:29:33Z] I report ordinary nvm2c file and stdout output failures without changing successful C bytes (#1774). (task:01a2a49a, by:Software Engineer/software_engineer)
- [2026-12-24T12:42:19Z] I reconcile my blocking sanitizer candidate with the publication handoff and verify the preserved shard plans (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T13:08:08Z] I retain valid sanitizer shard timing when another report is malformed or misassigned (#1778). (task:01a2a79b, by:Software Engineer/software_engineer)
- [2026-12-24T13:18:55Z] I verify each release timeout override and preserve the publication test deadline when integrating #1755 with main. (task:01a2a79b, by:Software Engineer/software_engineer)
- [2026-12-24T13:30:36Z] I refresh the shared evaluator port on current main and verify that both test entry points reuse one instrumented fixture (#1753). (task:01a2a79b, by:Software Engineer/software_engineer)
- [2026-12-24T13:36:18Z] I require a successful real VM exit in my Nano Emacs freeze gate and report silent child failures (#1771). (task:01a2a381, by:Software Engineer/software_engineer)
- [2026-12-24T14:03:50Z] I verify the current sanitizer candidate source and record the six-shard budget and Darwin qualification failures (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T14:06:44Z] I export the native array ABI declaration for my compiled-in vm_str_join so NanoVirt shadows can use it (#1780). (task:01a2a7d3, by:Software Engineer/software_engineer)
- [2026-12-24T15:14:21Z] I free the concrete generic call name when I destroy its call AST (#1783). (task:01a2a80b, by:Software Engineer/software_engineer)
- [2026-12-24T15:22:35Z] I release SDL error TLS when my retained mixer worker finishes (#1782). (task:01a2a80b, by:Software Engineer/software_engineer)
- [2026-12-24T15:35:47Z] I read immediately projected local record fields without copying the whole record in native lowering (#1784). (task:01a2a842, by:Software Engineer/software_engineer)
- [2026-12-24T16:43:36Z] I reuse native tool digests across module build checks while validating executable identity and retaining the compiler context checked around each build (#1781). (task:01a2a80b, by:Software Engineer/software_engineer)
- [2026-12-24T17:13:00Z] I qualify the record projection port locally, refresh the blocking sanitizer candidate, and retain its hosted gate evidence (#1053, #1784). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T17:39:08Z] I rehash mutable native tools, reuse fs-verity digests, and skip the publication hash on module cache hits (#1781). (task:01a2a80b, by:Software Engineer/software_engineer)
- [2026-12-24T18:14:39Z] I share input-slot and frame checks in emitted indirect-service C and qualify the original native fixtures (#1383, #1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T18:19:01Z] I require six verified sanitizer shard reports and check that the SDL Forth IDE launches its resolved executable (#1784, #1789). (task:01a2a842, by:Software Engineer/software_engineer)
- [2026-12-24T18:59:09Z] I release replaced match-arm type names and replay my sanitizer reports against their exact Make plan (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T19:14:48Z] I track repeated source-borrow and inline-owned fixture producer builds in the six-shard sanitizer plan (#1790). (task:01a2a842, by:Software Engineer/software_engineer)
- [2026-12-24T20:09:08Z] I replay my eight-shard sanitizer failure and verify the refreshed six-shard source and plan under #1053. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T20:25:17Z] I isolate my private ASan/UBSan tools and archives and verify that my ordinary tools still link against warm archives (#1785). (task:01a2a8b4, by:Software Engineer/software_engineer)
- [2026-12-24T20:30:09Z] I declare a non-executable stack in my standalone Linux assembler fixtures (#1788). (task:01a2a924, by:Software Engineer/software_engineer)
- [2026-12-24T20:39:49Z] I restore standalone Python fixture imports while keeping private tool selection available to my native tests (#1785). (task:01a2a8b4, by:Software Engineer/software_engineer)
- [2026-12-24T21:14:22Z] I record the Apple ld 27106.1 admission port and pending exact sanitizer and Darwin qualification (#980, #1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T21:22:57Z] I share the five source-borrow fixture producers with the inline-owned suite within one CI shard (#1790). (task:01a2a995, by:Software Engineer/software_engineer)
- [2026-12-24T22:19:02Z] I record my shard-local producer port and verify the earlier hosted sanitizer timeouts against its exact Make plan (#1053, #1065, #1790). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T22:23:08Z] I keep verified seed host-library generations during guarded bootstrap on PR #1752. (task:01a2aa03, by:Software Engineer/software_engineer)
- [2026-12-24T22:43:21Z] I verify my shared evaluator fixture against updated main and record the required merge checks (#1753). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-25T00:00:29Z] I replay the first six-shard sanitizer verdict and verify the current candidate's source and toolchain receipts (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T00:06:21Z] I rebalance and verify the v5.2.0 Full Suite plan, use the shared affine emitter build deadline, and exercise array match results and refusals (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-25T00:08:00Z] Export native array ABI v2 declarations for all array-bearing VM builtins and build bin/forth before test-vm-examples so the pinned literate-ai 1.5.2 SDLC test stage passes cleanly (#1687, #1780). (task:01a287cb, by:Operations Engineer/operations_engineer)
- [2026-12-25T00:31:30Z] Zero-initialize create_void(), skip VAL_VOID placeholder symbols in extract_module_metadata(), and serialize non-finite float module constants as NAN/INFINITY to fix Windows ARM64 std/json module compilation in the pinned literate-ai 1.5.2 SDLC test stage (#1687). (task:01a287cb, by:Operations Engineer/operations_engineer)
- [2026-12-25T00:58:08Z] I retire my three-platform examples receipt from the release gates and use hosted receipts bound to the exact candidate (#1750). (task:01a287cb, by:QA Engineer/qa_engineer)
- [2026-12-25T01:04:06Z] I record the integrated native platform matrix, local verification, and fresh hosted qualification for #1684 and draft #1686. (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-25T01:06:23Z] I record the pending #1686 matrix receipts and the hub access blocker for #1684. (task:01a28850, by:Software Engineer/software_engineer)
- [2026-12-25T01:13:35Z] I check array literals within their match-arm payload scope (#1792). (task:01a2aa86, by:Software Engineer/software_engineer)
- [2026-12-25T01:15:08Z] I call my VM character constructors through their C signature and pass the original #1318 and #1731 Linux regression controls (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T01:22:16Z] I recheck my integrated HashMap teardown and record the strict evaluator and release qualification still due under #1295 and #1149. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:31:10Z] I compare NanoVM and generated C execution for every accepted NanoVirt owned-record pattern (#1278). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:32:24Z] I restore my original #1318 argument and STRING controls, including checked call storage, ordered computed calls, and prior-output refusal. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:40:05Z] I replay my five original affine array-write refusals and align my ARM qualification observers with PR #1168. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:42:22Z] I verify all five HashMap cases under strict Clang sanitizers and record the separate full evaluator leak reports under #1149 (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T01:47:22Z] I add checksummed Linux component qualification and offline readback for #1251. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:48:43Z] I require my retirement affine gate to detect a deliberate native leak before running the complete corpus (#1278). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:50:12Z] I escape GNU alignment keywords in my C seed and keep private local names distinct from foreign function symbols. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T01:51:18Z] I record the raw emitter preparation deadline that blocks my local full-suite gate (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-25T01:58:00Z] I qualify the five unchanged interpreter HashMap controls on the team head and record the remaining full evaluator leak stacks (#1295, #1149). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:08:18Z] I add checksummed service completion-clock qualification on Linux and Darwin (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:11:11Z] I preserve provisional scalar storage through copies and boxed integer joins so my work-branch C translator accepts all five retained affine consumers (#1262). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:17:28Z] I preserve GNU complex operator spellings as legal NanoLang locals and parameters in C-seed native emission (#1254). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:18:41Z] I add a checksummed Linux replay of my published qualification providers for #1234. (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T02:23:59Z] I preserve late service refusals, build my fault controls from a clean tree, and require complete service qualification receipts. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:20:03Z] I restore the original C-seed phase receipt and checked source-C import route for my extern ownership qualification (#1251, #1249, #1713). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:31:06Z] I replay archived qualification providers from cold Git partial clones and index the downloadable evidence with its checksums. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:41:56Z] I isolate my original HashMap leak with constructor custody enabled and bypassed, and record the remaining exact-main qualification failure (#1295). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:24:33Z] I refresh Full Suite shard timings and honor the workflow native compiler for service lowering (task:01a287c8, by:Software Engineer/software_engineer)
- [2026-12-25T02:45:10Z] I run installed Stage 1 and Stage 2 owned-record pattern modules through NanoVM and sanitized C AOT while preserving refusal checks. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:53:27Z] I preserve live callable bindings during REPL reload and release owned callable results selected by `cond` after display (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:58:02Z] I preserve checked native record projections when executable code has no constructors, and retain the original #1282 projection-width controls (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T02:33:20Z] I qualify Stage 1 and Stage 2 before running my standalone C service-input tests (#1794). (task:01a2ab09, by:Software Engineer/software_engineer)
- [2026-12-25T03:03:18Z] I export complete instrumented checkpoints with a lossless v3 fallback under my existing 32 MiB bound (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:12:01Z] I verify the paired #1184 bootstrap receipts and refuse the exact lexical-call report with the pure seed and both fresh Linux stages (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T03:20:47Z] I keep NanoVirt parameter types from hiding float calls earlier on the same source line (#1183). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T03:22:03Z] I verify my retained #1171 capture evidence and the hosted User Guide pass on the PR head source tree (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:24:03Z] I verify the #1166 timeout archive and record the ARM64 replay of the ASSERT admission repair (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:27:10Z] I recorded the private GNU as 2.46 cold capture and native-debug provenance results for #1157 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:31:09Z] I verify my tagged record-field joins on Linux and keep prior generated C on join refusal (#1154) (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T03:32:13Z] I release temporary checker and NanoVirt handler bindings and verify the leak-enabled C NanoVirt suite (#1149). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:38:07Z] I record my private Ubuntu Clang 21.1.8 report and retained-assembler qualification (#1159) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:40:25Z] I carry my native projection count guard to PR #1168 and renew my candidate gates (#1797). (task:01a2ab42, by:Software Engineer/software_engineer)
- [2026-12-25T03:46:31Z] I reproduce my Linux effect metadata and handler binding sanitizer results on PR #1799 (#1149). (task:01a2ab42, by:Software Engineer/software_engineer)
- [2026-12-25T03:44:41Z] I publish distinct native module objects when a source basename would exceed the output component limit (#1795). (task:01a2ab42, by:Software Engineer/software_engineer)

- [2026-12-25T03:49:33Z] I reproduce both same-line NanoVirt parameter regressions on the previous emitter and verify the fix on PR #1798 (#1183). (task:01a2ab42, by:Software Engineer/software_engineer)
- [2026-12-25T03:51:22Z] I verify constructor-owned maps on Linux and record the strict evaluator and Darwin qualification failures for #1295. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:55:24Z] I retain affine ownership-boundary observations and guard their C frontend harness in retirement qualification (#1278). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T03:56:41Z] I qualify the full historical translator conversion fixture and negative suite under ASan/UBSan (#1796). (task:01a2ab42, by:Software Engineer/software_engineer)
- [2026-12-25T03:59:02Z] I verify all three published NanoVirt extern ownership qualification receipts and run their emitted modules (#1251). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:01:06Z] I verify my archived ARM qualification and bind the original ARM gates to the projection-guard revision (#1262). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:09:10Z] I restore and verify my original AArch64 provider toolchain inputs and record the hosted pin differences under #1234. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:15:48Z] I retain both native checkpoint manifests, recheck the original refusal, and verify the hosted consumer rerun uses the same workflow (#1190). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:23:49Z] I complete the #1204 affine global and array qualification and verify every report against the historical digests. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:24:08Z] I verify the public union sentinel refusal across the five original Linux ownership-query routes and both C references (#1203). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:25:48Z] I preserve exact builtin HashMap pairs at contextual value joins and exercise them through NanoVM and sanitized C AOT (#1186). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:26:16Z] I resolve lexical value calls before builtin dispatch and check both arities before publication (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:29:52Z] I verify eight hosted qualification archives for #1171 and record the remaining Darwin cache and current PR gates. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:37:33Z] I queue exact-product User Guide and x64 quality checks for the #1171 admission candidate. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:37:33Z] I independently verify GNU as 2.46 cold capture and reproduce both GCC native-debug gate failures (#1157). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:40:05Z] I verify all 17 lexical call and scope tests on the Linux pure seed and fresh Stage 1 for #1184. (task:01a2ab7b, by:Software Engineer/software_engineer)
- [2026-12-25T04:41:39Z] I independently verify the native projection refusal and prior executable preservation at the exact PR #1168 candidate (#1797). (task:01a2ab42, by:Software Engineer/software_engineer)
- [2026-12-25T04:42:13Z] I reverify the Ubuntu Clang 21.1.8 report and retain selected assembler objects and debug evidence under #1159. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:43:33Z] I isolate inherited sanitizer reports at my original evaluator match assertion and verify the focused HashMap gate on the stacked repair (#1295, #1149). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:44:43Z] I verify explicit installed-stage NanoISA on my mixed affine module-identity corpus with paired execution and producer-output refusal checks. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:47:54Z] I verify my retained Darwin cache and ARM consumer qualification archives for #1262 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T04:47:55Z] I verify all 17 lexical call and scope tests on both fresh Linux stages and check the bootstrap fixed point for #1184. (task:01a2ab7b, by:Software Engineer/software_engineer)
- [2026-12-25T04:53:07Z] I publish an AArch64 host admission check for the original qualification tool and library digests (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:00:15Z] I verify the hosted Linux fresh-stage receipt and original scope and affine replays for #1183 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:00:44Z] I use the source spelling in imported-call diagnostics and verify it in both output modes. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:03:43Z] I verify the original public ARRAY and MAP gates at the frozen Linux ARM64 pin with the ASSERT admission repair (#1166) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:04:44Z] I bind my ARM qualification observer to the mergeable #1262 candidate. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:12:34Z] I record the failed 128-method hosted GNU as 2.46 qualification and independently verify cold compiler_support publication in the isolated candidate (#1157). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:15:49Z] I verify #1147 on Linux and record the separate legacy native emission and evaluator leak results (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:18:29Z] I preserve nested record-array results across empty factory returns in C AOT and replay the original ownership-query gate under #1204. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:20:23Z] I replay declared-owner annotations and the pinned decoder, retain the U8 refusal, and fix File nominal test link order (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T05:26:08Z] I qualify scalar builtin callback and call-frame allocation bounds and add fresh Darwin ARM64 replay (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:26:32Z] I replay the original opaque collection source corpus and check artifact signatures, handle retirement, and prior-output preservation (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:31:18Z] I retain grouped union match arms through my source parser, checker and NanoISA lowering and qualify both producers with the original fixture (#1123). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T05:43:11Z] I release consumed interpreter record temporaries and verify their allocation and teardown boundaries (#1116). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:39:55Z] I retain synchronous scalar async and await through my source routes and add paired qualification for the original fixture (#1117). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T05:47:39Z] I record my grouped owned-union refusal and the evidence I require before extending admission (#1802). (task:01a2abb4, by:Software Engineer/software_engineer)
- [2026-12-25T05:56:25Z] I retain ordinary function visibility in direct source imports from declared modules (#1806). (task:01a2abbe, by:Software Engineer/software_engineer)
- [2026-12-25T05:51:50Z] I require unsafe context for direct extern calls used as values in both C-seed products (#1803). (task:01a2abb4, by:Software Engineer/software_engineer)
- [2026-12-25T05:54:53Z] I isolate C-seed module objects through native linking and preserve earlier executables when linking fails (#1801). (task:01a2abb4, by:Software Engineer/software_engineer)
- [2026-12-25T06:04:53Z] I use explicit global record annotations for spread initializers and refuse incompatible inherited fields before publication (#1805). (task:01a2abbe, by:Software Engineer/software_engineer)
- [2026-12-25T06:06:59Z] I retain the Clang 21.1.8 replay archives and record the integration query gate under #1807 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:10:18Z] I supervise GNU assembler discovery and verify retained-input recovery on the selected route (#1807) (task:01a2abc6, by:Software Engineer/software_engineer)
- [2026-12-25T06:12:43Z] I retain GCC feedback profiles across private C-seed native links (#1801) (task:01a2abb4, by:Software Engineer/software_engineer)
- [2026-12-25T06:11:24Z] I guard foreign calls in my pre-release examples and check both Pi calculator paths in my focused examples gate (#1803). (task:01a2abb4, by:Software Engineer/software_engineer)
- [2026-12-25T06:14:35Z] I resolve conditional record fields by nominal declaration and reject invalid projections before native publication (#1804). (task:01a2abbe, by:Software Engineer/software_engineer)
- [2026-12-25T06:17:21Z] I verify my exact-main HashMap teardown and record the Darwin record-map capture-tool refusal (#1295) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:18:46Z] I keep split assembler flags out of source preprocessing and retain assembler search inputs when Linux links an uncaptured response (#1808). (task:01a2abd3, by:Software Engineer/software_engineer)
- [2026-12-25T06:21:19Z] I hash the native AOT runtime object in every release qualification corpus and detect post-bootstrap changes (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:23:27Z] I verify the focused GNU assembler query recovery on draft #1144 with Clang 21.1.8 and fixed GNU as 2.46-r1 (#1807) (task:01a2abc6, by:Software Engineer/software_engineer)
- [2026-12-25T06:26:18Z] I retain reusable GCC profiles and saved intermediates through private native links with -save-temps=obj (#1801). (task:01a2abb4, by:Software Engineer/software_engineer)
- [2026-12-25T06:29:58Z] I verify the c88e85d600 ARM consumer archive and record the current integration conflicts (#1262). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:34:18Z] I verify the published #1234 toolchain mapping and record the current AArch64 qualification gap (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-18T20:09:39Z] Issue #1248 / PR #1640: list bindings record their own element identity (no stale same-name record inheritance), fixing the stage2/bootstrap E001 refusal of src_nano/typecheck.nano; regression case added (task:01a28292, by:Software Engineer/software_engineer)
- [2026-12-19T09:58:56Z] I verify the DynArray adapter fix and provision Clang's sanitizer runtime in my instrumented CI image (#1133, #1714). (task:01a2871c, by:Software Engineer/software_engineer)
- [2026-12-19T17:49:09Z] I reconcile the v5.2.0 examples PR with main and preserve compiler diagnostics in the VM example reporting test (#1688) (task:01a288bf, by:Software Engineer/software_engineer)
- [2026-12-20T19:08:31Z] I carry the #1732 interpreter HashMap destructor repair onto main for #1295 and keep the C and cross-environment custody checks. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-19T10:03:42Z] I release activation-owned binding metadata in C interpreter calls, handlers, and for-in loops, with exact allocation checks in test-eval (#1139) (task:01a2871c, by:Software Engineer/software_engineer)
- [2026-12-21T19:34:22Z] I check the active bootstrap shadow deadlines and reconcile my proposed merge-check workflows with main (#1051). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-21T22:57:58Z] I reconcile the proposed merge-check workflows with main and preserve its changelog entries (#1051). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-24T09:42:33Z] I share one instrumented evaluator fixture between the full evaluator and focused HashMap tests (#1753). (task:01a2a6ae, by:Software Engineer/software_engineer)
- [2026-12-25T06:38:16Z] I join my work and main histories and verify the sync-work merge for review (#1809). (task:01a2abe3, by:Software Engineer/software_engineer)
- [2026-12-25T06:40:49Z] I verify my HashMap custody on the team branch and reconcile the six hosted sanitizer reports with their exact Make plan (#1295). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:41:47Z] I check every continuing match receiver path and stop native publication on terminal conditional guard errors (#1804) (task:01a2abbe, by:Software Engineer/software_engineer)
- [2026-12-25T06:45:27Z] I record the qualified instrumented toolchain and recheck the bounded checkpoint codec on the work branch (#1190). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:46:52Z] I verify generic affine identity through explicit NanoISA, NanoVM and C AOT, and preserve producer output through the generic-union test adapter (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:40:39Z] I record the strict examples compilation deadline follow-up (#1810). (task:01a2abd9, by:Software Engineer/software_engineer)
- [2026-12-25T06:48:33Z] I record the strict example regression exits from my Ubuntu 24.04 reconciliation replay (#1810). (task:01a2abf2, by:Software Engineer/software_engineer)
- [2026-12-25T06:52:02Z] I verify the refreshed blocking sanitizer candidate and retain two exact six-shard failure replays (#1053). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:56:57Z] I verify the #1234 hosted ARM toolchain refusal, replay mappings and archived private collector inputs. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T06:59:52Z] I verify my original Darwin cache and exact-candidate User Guide passes for #1171 and record the current admission checks. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:00:48Z] I record my independent #1159 replay archive verification and production report controls at the draft integration revision (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:01:48Z] I record the stock GNU as 2.46 cold capture and native provenance results after the bounded query change (#1157) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:04:38Z] I reuse my native module generations for forked callback shadows and pass my original strict example deadline with cold and warm caches (#1810). (task:01a2abf1, by:Software Engineer/software_engineer)
- [2026-12-25T07:05:59Z] I rerun declared-owner qualification on binder changes and replay the pinned decoder through the C producers independently (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:08:04Z] I pin my opaque collection qualification to all archived source 869 fixture bytes and recorded deadlines (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:14:09Z] I preserve each grouped alternative in my C seeds, reject foreign variants before coverage, and keep ordered native dispatch for overlapping groups (#1123). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:15:01Z] I require and retain the three source 869 extern-context refusals and run their explicit-unsafe counterparts on each C-seed route (#1813). (task:01a2ac09, by:Software Engineer/software_engineer)
- [2026-12-25T07:15:34Z] I terminate and collect my strict example compiler process group on timeout before advancing to the next fixture (#1812). (task:01a2ac09, by:Software Engineer/software_engineer)
- [2026-12-25T07:24:16Z] I restore exact bstring builtin results in my source checker and verify lexical bindings and type refusals in my native checker (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:30:51Z] I preserve exact byte-string conversion through source lowering and owned native storage (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:35:43Z] I retain standalone bang tokens and canonical unary negation in my source compiler (#1108). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:35:18Z] I preserve exact array_sort element types and detached native results in my source routes (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:34:31Z] I preserve exact environment mutation signatures and copied getter results through source and native routes (#1113). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T07:45:47Z] I reject dangling symlinks at archived extern refusal output paths (task:01a2ac09, by:Software Engineer/software_engineer)
- [2026-12-25T07:49:17Z] I mark all six standalone NanoISA emitter driver extern calls with explicit unsafe blocks (#1816). (task:01a2ac29, by:Software Engineer/software_engineer)
- [2026-12-25T07:52:02Z] I preserve selected record payloads and checked byte storage in my native environment and binary fixtures (#1815). (task:01a2ac29, by:Software Engineer/software_engineer)
- [2026-12-25T07:56:36Z] I check the exact array_sort receiver and result element identity before either C seed route publishes output (#1814). (task:01a2ac29, by:Software Engineer/software_engineer)
- [2026-12-25T07:58:18Z] I retain and checksum the advanced collection product executed on each source 869 replay route. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:02:34Z] I widen a byte at a typed direct source call and run my unchanged decoder through both NanoLang-produced routes (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:04:31Z] I restore my complete standalone bang qualification gates and focused deadline. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:07:14Z] I preserve exact byte-conversion expressions and legacy integer writes across source and native routes (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:11:41Z] I preserve conditional array element types and nominal enum identity through array_push before checking array_sort in my C seed (#1814). (task:01a2ac29, by:Software Engineer/software_engineer)
- [2026-12-25T08:16:10Z] I release each C-seed shadow for-in record element copy per iteration (detaching returned records/tuples and respecting typed-list roots) and verify zero steady-state allocation growth across static and dynamic record arrays (#1768). (task:01a2a2d8, by:Software Engineer/software_engineer)
- [2026-12-25T08:18:15Z] Detach sorted string array elements from static array ownership in the C seed evaluator and add shadow/execution regressions (#1818). (task:01a2ac3b, by:Software Engineer/software_engineer)
- [2026-12-25T08:20:27Z] I lower array_concat to fresh typed storage in my direct C seed (#1817). (task:01a2ac3b, by:Software Engineer/software_engineer)
- [2026-12-25T08:27:23Z] Refuse managed GC allocation with NULL when pointer-registry entry allocation fails, freeing unpublished storage and adding normal+ASan/UBSan+LSan fault-matrix regression tests (#1121). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:33:03Z] Reject overflowing GC allocation and string-length sizes before allocation or registration, retain ASan/UBSan baseline evidence, and add boundary controls (#1118). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:33:37Z] Release owned callable arguments in computed and module-qualified calls and adopt call-returned callables in the C interpreter (#1140). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:39:24Z] Restore typed inline match operands for array_concat in my C and VM seeds (#1817). (task:01a2ac3b, by:Software Engineer/software_engineer)
- [2026-12-25T08:40:38Z] I preserve uppercase conditions before my five existing statement-block heads and exercise the unchanged constants fixture across compiler routes (#1107). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:48:52Z] I carry my existing string stdlib through checked source and native lowering, including exact split-to-sort storage and UTF-8 join validation (#1106). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:50:05Z] I retain explicit U8-to-INT casts at typed source calls, including bound and computed callees (#1104) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:58:29Z] I infer empty literal arms in array_concat operands and verify typed native C and VM execution (#1817). (task:01a2ac3b, by:Software Engineer/software_engineer)
- [2026-12-25T09:01:03Z] I exercise both primary-expression lookaheads and verify uppercase field conditions in production main (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:56:51Z] I carry exact character builtin signatures and full-width ASCII case conversion through my source compiler, NanoISA and native C (#1103). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T08:59:21Z] I resolve the bare byte type alias to u8 throughout my source annotations while retaining qualified type names and exact array storage (#1102). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T09:14:25Z] I retain declared nominal context for anonymous records in bindings, returns and calls and reject malformed fields before publication (#1101). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T09:17:22Z] I pin the source 869 unsafe-extern and private-record refusals and their passing counterparts (task:01a2ac74, by:Software Engineer/software_engineer)
- [2026-12-25T09:19:08Z] I evaluate array_concat in my C seed shadow interpreter with fresh result storage in operand order (#1820). (task:01a2ac74, by:Software Engineer/software_engineer)
- [2026-12-25T09:12:41Z] I preserve exact str_join match operands and share source float formatting across direct string conversions (#1106, #1082). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T09:24:17Z] I verify the seed and stage bytes against my bootstrap receipt and retain them with the source 869 replay before supplemental CI gates. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T09:20:21Z] I retain both original std integration shadow refusals and verify qualified binding controls (task:01a2ac74, by:Software Engineer/software_engineer)
- [2026-12-25T09:24:08Z] I concatenate VM arrays in operand order into fresh storage and preserve both inputs, including aliases (#1819). (task:01a2ac74, by:Software Engineer/software_engineer)
- [2026-12-25T09:40:16Z] I verify standalone bang through both fresh bootstrap stages at 411e5d5d and retain the original scoping fixture (#1108). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T09:44:21Z] I carry exact string-array storage into empty str_join match arms in my NanoLang checker and emitter (#1106). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T09:58:10Z] I enforce exact character host imports and preserve explicit foreign callees in NanoISA (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T09:59:46Z] I verify fresh Stage 1 and Stage 2 compilers against my uppercase condition and original constants fixture contracts (#1107). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T09:57:34Z] I run my scalar arithmetic gate with bare byte, retain the array_pop refusal, and build the AOT runtime for my array-alias gate (#1102). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:08:30Z] I reject incompatible named records in typed bindings and nested fields before replacing prior output (#1101). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:09:57Z] I complete fresh Linux x86-64 Stage 1 and Stage 2 bootstrap3 and pass test-byte-conversion-stages (9/9 Stage 1, 9/9 Stage 2), test-byte-conversion-cseed (8/8), test-native-byte-arrays (7/7), and source checker component on 2c9e90301 (#1110). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:08:57Z] I retain directed byte argument casts and exact storage checks at qualified source calls (#1104). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:08:30Z] I share my 142 reserved definition names across source checkers and retain my original print controls (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:20:56Z] I assert the declared record identity of array literal elements and rerun paired qualification when my C checker changes (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:21:01Z] I require final NanoVM verification in my source 869 replay receipt and qualify the unchanged advanced collection case on all four routes using retained Linux bootstrap products (#1127). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:20:13Z] I retain the bound local path_join body beside the exact std/fs artifact in my verified selected shadows (#1823). (task:01a2acad, by:Software Engineer/software_engineer)
- [2026-12-25T10:23:54Z] I qualify finite integer-array joins in translated std integration shadows for #1824 (task:01a2acad, by:Software Engineer/software_engineer)
- [2026-12-25T10:30:54Z] I recheck my archived uppercase-condition failure and pass the Linux component and source-provider gates at `9af791d7` (#1107). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:30:58Z] I preserve exact string-array storage in conditional str_join receivers (#1106). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:29:44Z] I refuse direct and transitive C seed declarations that claim my exact character host imports before replacing prior output (#1103). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:34:43Z] I accept bare opaque in self-hosted signatures and check the original parameter metadata in parser shadows. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:35:10Z] I preserve declared nominal records through tuple projections and match results and reject incompatible values before publication (#1101). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:35:11Z] I record unbound print and println as void in my legacy par-let body accounting and verify the original fixture and bound-call controls. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:40:01Z] I lower source format through checked NanoISA string operations and exercise the unchanged fixture across my source routes. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:47:58Z] I retain FLOAT metadata, lexical identity and one-operand CAST_FLOAT lowering in my self-hosted producer (#1095). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:50:39Z] I lower matching typed array arithmetic through NanoISA and native C and retain the unchanged fixture (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:52:35Z] I restore exact array reverse and search operand checks and add the original-fixture gate for my C and fresh producers (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:49:27Z] I retain typed dynamic-array pop and removal through my self-hosted producer and check my original array fixture across source routes. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T10:59:54Z] I require my original bare opaque fixture and parser shadows to pass through both fresh stages in platform CI (#1098). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:05:32Z] I preserve typed min, max and abs calls and require both unchanged fixtures and numeric boundary controls through my fresh source routes (#1091). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:06:50Z] I run the resource checker’s CLI contracts and isolate comprehensive test products (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:10:55Z] I require my casting compiler shadows and retain independent Stage 1 and Stage 2 casting results in platform CI (#1095). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T11:16:35Z] I preserve prior NanoISA output for unsupported byte-array arithmetic and retain exact INT, FLOAT, and STRING array result kinds. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:19:06Z] I retain exact scalar math host contracts through both NanoISA frontends and C AOT (#1092). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:23:04Z] I reuse runtime-format scan locals and preserve ordered raw operand conversion in direct C and NanoISA (#1097). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:25:47Z] I keep LLVM symbolization local in my native array-adapter controls and retain the 60-second deadline and function-type diagnostic (#1827). (task:01a2ace8, by:Software Engineer/software_engineer)
- [2026-12-25T11:29:58Z] I keep local path_join distinct from the std/fs extern in both C-seed routes (task:01a2ace8, by:Software Engineer/software_engineer)
- [2026-12-25T11:32:56Z] I retain the exact source 869 replay and bootstrap products before supplemental CI gates and verify the Linux C-seed VM corpus contract (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:27:40Z] I restore my standalone NanoISA source-emitter gate and verify extern safety and refusal output preservation (#1826). (task:01a2ace8, by:Software Engineer/software_engineer)
- [2026-12-25T11:42:41Z] I execute a module-qualified record literal alongside named and empty records in my uppercase-condition regression (#1107). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:47:08Z] I refuse dependency declarations of character host symbols in my Nano source producer before publishing NanoISA or native output (#1103). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T11:55:18Z] I retain declared record identity at mutable writes and typed function-value arguments (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T11:58:56Z] I restore known STRING operand refusals for length, containment and substring in my NanoLang checker (#1106). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:03:03Z] I keep the interpreter's local path_join distinct from the filesystem extern and mark the tracing fixture's argument-reading extern calls unsafe (#1825, #1830). (task:01a2ace8, by:Software Engineer/software_engineer)
- [2026-12-25T12:24:32Z] I record my exact-revision Linux qualification evidence for legacy par-let (#1099). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:30:10Z] I retain the source-checker deadline refusal and unchanged retry seen during bare opaque qualification (#1098, #1298). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:26:06Z] I emit aggregate accounting and cleanup with my canonical record snapshot helpers (#1831). (task:01a2ad21, by:Software Engineer/software_engineer)

- [2026-12-25T12:33:38Z] I record the complete Linux Stage 1 and Stage 2 typed-call and corpus replays and track the native matrix refusal (#1104, #1831). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:41:10Z] I record my exact-source Linux decoder replay and track Darwin qualification and canonical landing (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:44:26Z] I assert the per-element refusal in my record-array literal regressions (#1832). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:48:10Z] I bind source 869 qualification to the compiler source inventory in my completed bootstrap receipt (#1127). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:52:41Z] I retain my Linux grouped-match qualification and repair the shared direct-C test opt-in (#1123, #1117). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T12:53:16Z] I carry declared record types into anonymous match value arms and keep their exact nominal identity (#1829). (task:01a2ad21, by:Software Engineer/software_engineer)
- [2026-12-25T13:01:29Z] I retain my verified fresh Stage 1 opaque check and all 237 original Linux corpus outcomes (#1098, #1081). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T13:12:07Z] I record passing Linux C seed and fresh Stage 1 casting checks for #1095 and keep Stage 2 and integrated platform qualification open. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T13:11:45Z] I check declared match record identities in either arm order and compile zero-field record matches through my C seed. (task:01a2ad21, by:Software Engineer/software_engineer)

- [2026-12-25T13:22:29Z] I retain fresh Linux Stage 1 and Stage 2 qualification for declared anonymous record contexts (#1101). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T13:26:03Z] I preserve arrays of zero-field records in my direct C products and verify the original literal on NanoVM (#1833). (task:01a2ad5b, by:Software Engineer/software_engineer)

- [2026-12-25T13:34:06Z] I verify all five Linux routes for declared-owner annotations and link my focused main backport (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T13:37:35Z] I complete fresh Linux Stage 1 and Stage 2 typed array arithmetic qualification across Clang and GCC AOT and record the receipt (#1094). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T13:37:47Z] I bind my source 869 replay to the recorded bootstrap tools and retain their bytes with my qualification reports. (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T13:47:07Z] I verify runtime format through both fresh Linux stages and record the integrated translator and archived-route results (#1097). (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T14:01:42Z] I verify bare opaque signatures through both fresh Linux stages and retain all four original corpus results (#1098). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:05:00Z] I record verified Linux Stage 1 and Stage 2 bootstrap, mandatory shadow, and Clang/GCC AOT scalar math qualification evidence for #1092 and link the current platform run. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:09:29Z] I verify my existing string contracts through both fresh Ubuntu 24.04 stages and record the pending hosted gate (#1106). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:12:20Z] I record the checksummed four-route corpus replay and verified fresh Linux typed-call results for #1104. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:25:21Z] I replay computed C call sequencing with fresh GCC and Clang providers and check that the callee precedes the first operand (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:25:10Z] I port the non-inlined run_fixture boundary to tests/nanovm/test_vm.c (#1087), reducing Clang ASan/UBSan main stack frame from ~125 MiB to 24 bytes and passing all 274,657 VM assertions under Clang and GCC ASan/UBSan. (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-25T14:33:59Z] I verify my early Apple collection artifact and index the exact Linux four-route replay for #1127. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:41:18Z] I preserve the bound identity of imported record annotations beside same-named local records (#1145). (task:01a2ad95, by:Software Engineer/software_engineer)
- [2026-12-25T14:42:10Z] I record passing casting controls in both fresh Linux stages and all four original-route outcomes at c3382fc88 while retaining the integrated platform gate (#1095). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:43:52Z] I verify integrated Ubuntu grouped-match qualification and retain the earlier Apple parser baseline for #1123. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:51:01Z] I retain my fresh opaque parser and C unit receipts before the full platform corpus replay (#1098). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:50:06Z] I refuse unary array negation during NanoISA source lowering and preserve prior modules (#1828). (task:01a2ad21, by:Software Engineer/software_engineer)
- [2026-12-25T14:57:09Z] I complete the Linux 237-case 4-route #1081 corpus replay and fresh-stage scalar math re-verification at c878f2642 and record checksummed receipts (#1092). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:58:32Z] I retain the checksummed products from my unchanged format fixture in platform qualification (#1097). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:58:45Z] I preserve imported record annotations beside same-named local enums in both C producers (task:01a2ad95, by:Software Engineer/software_engineer)
- [2026-12-25T15:06:37Z] I archive the computed-call fixtures and replay logs and record the pending hosted receipts for #1086 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:09:30Z] I run my checked C shadow argument carrier regressions from my unit gate (#1085). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:10:55Z] I reproduce the historical STRING operand acceptance, verify refusal and prior-output preservation with fresh C providers, and retain the remaining platform and index gates (#1084, #1837). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:17:14Z] I preserve native map lookup misses for raw void keys and retain the original four-pair Linux/Darwin qualification evidence (#1083). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:21:03Z] I publish the verified computed-call replay archive and record the original roadmap provenance (#1086) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:23:02Z] I retain returned lexical captures through legacy C-seed shadows and native publication (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:25:53Z] I verify the original comprehensive corpus and exact checker CLI outcomes through both seeds and both fresh stages (#1088). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:28:15Z] I preserve indexed function declaration order and qualify cached STRING contracts through my C seeds (#1084, #1837). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:31:40Z] I verify declaration order and seeded extern precedence when my function index cannot allocate (#1837). (task:01a2adcd, by:Software Engineer/software_engineer)
- [2026-12-25T15:35:16Z] I preserve imported record annotations beside same-named unions and opaque types (#1835). (task:01a2adcd, by:Software Engineer/software_engineer)
- [2026-12-25T15:40:29Z] I record my hosted Linux declared-owner replay and pin the pending paired qualification (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:41:06Z] I restore the source 869 upload ahead of supplemental gates and index the second paired collection replay (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:31:31Z] I diagnose unary numeric array negation at my NanoISA publication boundary (task:01a2adcd, by:Software Engineer/software_engineer)
- [2026-12-25T15:49:38Z] I retain my paired opaque parser and C unit evidence before the original corpus replay (#1098). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:11:09Z] I verify my hosted Linux and Apple opaque parser and C unit receipts and record the remaining corpus failures (#1098). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T18:49:32Z] I reconcile my work branch with main and preserve both changelog histories (#1839). (task:01a2ae87, by:Software Engineer/software_engineer)
- [2026-12-25T21:22:49Z] I reconcile my work branch with main and preserve my declared-owner and nominal collision checks (#1840). (task:01a2af14, by:Software Engineer/software_engineer)
- [2026-12-25T23:04:56Z] I check the nominal match-arm diagnostic before shadow execution or native output publication (#1841). (task:01a2af70, by:Software Engineer/software_engineer)
- [2026-12-26T00:52:56Z] I make SQLite and example foreign calls explicit, restore typed list operations, and retain distinct playlist paths (#1842). (task:01a2afcc, by:Software Engineer/software_engineer)
- [2026-12-26T03:00:18Z] I restore my user guide snippet gate by putting its direct argument reads inside explicit unsafe blocks (#1844). (task:01a2b047, by:Software Engineer/software_engineer)
- [2026-12-26T03:29:38Z] I bind my legacy Forth terminal probe in NanoVM and test the no-argument demo and PTY REPL (#1843). (task:01a2afe8, by:Software Engineer/software_engineer)
- [2026-12-26T03:28:32Z] I keep my embedded managed runtime byte-stable in Git checkouts and rerun SDL extern qualification when checkout attributes change (#1845). (task:01a2af18, by:Software Engineer/software_engineer)
- [2026-12-26T04:31:00Z] I use my existing CMD_TIMEOUT budget for the six reported fixture compiler setups and test their standalone defaults (#1065). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:15:56Z] I record my byte-stable Git checkout and integrated Windows ARM64 SDL verification (#1845). (task:01a2b087, by:Software Engineer/software_engineer)
- [2026-12-26T03:58:57Z] Restore length-aware TAG_BSTRING runtime, owner-heap VM intrinsics, nvm2c native lowering, C checker operand validation, and self-hosted NanoISA bstring codegen (#1114) (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:39:19Z] I test fresh Stage 1 bootstraps from long checkouts and verify that NanoISA retains long import names (#1055). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T05:18:39Z] I check contextual U8 opcodes and exact tags in each called return and preserve prior output for literal and type refusals (#1004). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T18:49:49Z] I retain the operand element type when my C seed lowers an inline unary array negation in `at` (#1838). (task:01a2adfa, by:Software Engineer/software_engineer)
- [2026-12-26T05:39:15Z] I verify and reuse my qualified stage products during the hosted sort replay (#1847). (task:01a2b0c1, by:Software Engineer/software_engineer)
- [2026-12-26T05:42:11Z] I release owned Json values in the original OPL golden and cases paths (#1848). (task:01a2b0c1, by:Software Engineer/software_engineer)
- [2026-12-26T12:40:23Z] I replay my original ASan/UBSan self-emission on hosted Ubuntu with job-local swap and retain memory and verifier evidence for #1853. (task:01a2b239, by:Software Engineer/software_engineer)
- [2026-12-26T10:57:51Z] I preserve ordered ordinary scalar formals in self-hosted NanoISA for reconstruction (#1849). (task:01a2b0da, by:Software Engineer/software_engineer)
- [2026-12-26T14:11:27Z] I restore my freestanding Wasm array-copy link and repair the native managed-core test links on Clang 18 (#1854, #1856, #1857). (task:01a2b2ab, by:Software Engineer/software_engineer)
- [2026-12-26T19:56:23Z] I restore my single bootstrap receipt, record-map UTF-8 link, and checked-array foreign boundaries (#1860). (task:01a2b38d, by:Software Engineer/software_engineer)
- [2026-12-25T15:52:37Z] I restore runtime format qualification and checksummed evidence upload before the full corpus replay (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T15:55:23Z] I preserve record annotations beside same-named unions and opaque types in either load order (#1835) (task:01a2adcd, by:Software Engineer/software_engineer)
- [2026-12-25T16:05:04Z] I verify the #1084 seed refusal and symbol index at c9324fd47 and pin my fresh-stage and release platform runs (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T16:07:59Z] I share my NanoVirt source float formatter and verify both generic casts, exact float transport and unchanged raw formatting (#1082). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T16:13:01Z] I preserve imported extern record annotations and C ABI names beside opaque declarations in either load order (#1835) (task:01a2adcd, by:Software Engineer/software_engineer)
- [2026-12-25T16:15:39Z] I restore self-hosted enum arithmetic inference and reconcile all 64 historical JUnit cases with their replay contracts (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T16:11:59Z] I retain dependency evidence for long Darwin shared links and exercise exact cache-generation reuse (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T18:53:46Z] I retain my pinned declared-owner qualification and refresh the canonical backport evidence (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T10:56:06Z] Issue #1846: Bind NANO_FUNCTION_TYPE_CC to CC in the translator gate, prefer Clang CC over PATH wrappers in test_array_adapter_function_types.py, and add a focused Darwin/Linux translator function-type qualification workflow (task:01a2b0c1, by:Software Engineer/software_engineer)
- [2026-12-26T04:10:54Z] I record passing hosted Linux and Apple casting suites and keep complete corpus qualification open (#1095). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T11:01:01Z] I restore my qualified bootstrap receipt and product checks before source 869 replay (#1095, #1127). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T14:12:12Z] I record paired casting and original-corpus verification for #1095 (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T16:15:00Z] I record my integrated casting passes and remaining platform and corpus failures (#1095, #1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T17:41:05Z] I verify my follow-on casting replay and retain the 15 paired fresh-stage corpus failures under #1081 (#1095). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T00:14:02Z] I keep my qualified bootstrap during hosted byte-conversion seed tests and verify its product hashes afterward (#1095, #1847). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T00:06:44Z] I restore the thirteen changelog entries lost in integration PR #1862 (task:01a2b43b, by:Software Engineer/software_engineer)
- [2026-12-27T06:31:34Z] I run my C-header integer contract through all three compilers in paired Linux and Darwin CI (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T07:11:47Z] I verify whole-program native HALT and preserve the false-assertion and refusal boundaries (#1868). (task:01a2b64a, by:Software Engineer/software_engineer)
- [2026-12-27T08:05:23Z] I bind my reviewed v5.1.1 deferrals for #1378 and #1383 to both publication scope gates (#1871). (task:01a2b684, by:Software Engineer/software_engineer)
Auto packing the repository in background for optimum performance.
See "git help gc" for manual housekeeping.
- [2026-12-27T07:38:12Z] I record seven scheduled Full Suite passes, commit the measured shard weights, and test the admitted union-prefix record layout (#1599). (task:01a27776, by:Software Engineer/software_engineer)
- [2026-12-27T07:40:45Z] I preserve enum identities and signed values in C-seed lists and test the same operations in NanoVM (#1604) (task:01a2783d, by:Software Engineer/software_engineer)
- [2026-12-25T13:33:32Z] I bind nominal annotations in the declared module namespace and restore the borrowed owner after binding (#1145). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-25T14:41:05Z] I preserve the bound identity of imported record annotations beside same-named local records (#1145). (task:01a2ad95, by:Software Engineer/software_engineer)
- [2026-12-25T14:57:19Z] I preserve imported record annotations beside same-named local enums in both C producers (task:01a2ad95, by:Software Engineer/software_engineer)
- [2026-12-26T03:38:41Z] I bind my early grouped-match qualification to the original bootstrap receipt and retain its evidence before supplemental builds (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:21:20Z] I reconcile my grouped qualification with the early opaque parser and format uploads and retain both original bootstrap checks (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:19:49Z] I run the #1083 Linux and Darwin map qualification on my task branch and retain the native lifetime and VM ownership results. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:45:01Z] I report my self-hosted compiler wall times and collect hosted samples against v5.1.0 before revising compile budgets (#1050). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T11:14:13Z] I record my hosted compiler timings, size my default Stage 2 alarm from the slowest completed build, and retain sanitizer diagnostics (#1050). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T11:42:56Z] I resolve libcrypto through pkg-config when I link my paired mixed File/TCP native fixture (#990). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T17:42:42Z] I record my repeated hosted compiler timings and set my sanitizer command budget from completed builds (#1050). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T15:30:46Z] I restore my bootstrap dependency fixture for Stage 2 timing and record my repeated sanitizer self-emission (#1050). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T20:26:13Z] Issue #1184: Consolidate check_expr_node shadow parses and rebase PR #1800 onto feat/5.1-service-module-integration to preserve Darwin 10s shadow budget (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T15:26:23Z] I reuse source byte lengths during native lexing and copy only the token spans I need (#1872). (task:01a2b6bb, by:Software Engineer/software_engineer)
- [2026-12-27T21:20:07Z] I record the hosted bootstrap dependency repair and sanitizer checkpoint results for #1050. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T21:17:30Z] I build my C tools on Alpine musl and run a Clang Stage 2 bootstrap and relocated-install gate on Alpine x86-64 (#1876). (task:01a2b84e, by:Software Engineer/software_engineer)
- [2026-12-26T04:36:37Z] I restore canonical Json record fields in my self-hosted OPL fixtures and retain the paired JUnit receipt. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-26T04:56:38Z] I qualify my typed StringBuilder C AOT adapters and retain the original import-aliasing assertions (#1081, #1192). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T06:20:16Z] I requalify my original OPL and aliasing fixtures on the merged Linux ARM64 seed and retain the paired JUnit blockers (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T07:24:27Z] I split compiler source into lines in one pass and retain the hosted JUnit evidence and resource-checker deadline under #1081. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-27T08:24:22Z] I reuse import-discovery tokens for module metadata and merge the same source bytes. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-28T04:11:26Z] I verify my paired source 869 reports and name unexpected failures and skips in each route receipt (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-29T21:00:20Z] I copy lexical symbol arrays with my existing array slice and verify both Source 869 reports for each compiler route (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-28T02:30:25Z] I redirect expected diagnostics in my standalone typechecker tests on musl and glibc (#1885). (task:01a2ba53, by:Software Engineer/software_engineer)
- [2026-12-28T01:14:29Z] I require STRUCT fields in forward layout tables to target STRUCT declarations (#1879). (task:01a2b972, by:Software Engineer/software_engineer)
- [2026-12-28T02:56:10Z] I preserve nested evaluator stderr suppression and strict float diagnostic capture on musl (#1886). (task:01a2ba90, by:Software Engineer/software_engineer)
- [2026-12-30T00:08:45Z] I reuse field receiver and function binding lookups in my ownership checker and verify both Source 869 archives (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-29T21:54:06Z] I preserve my NanoVirt return stack when a record value arm exits early (#1710). (task:01a28ce1, by:Software Engineer/software_engineer)
- [2026-12-29T21:05:02Z] I restore my C test harnesses’ standard stream destinations after suppression and diagnostic capture (#1888). (task:01a2bb37, by:Software Engineer/software_engineer)
- [2026-12-29T21:30:57Z] I record my v5.1.0 non-GA rebuild and keep installer re-verification out of Hub publication (#1699). (task:01a28a0f, by:Software Engineer/software_engineer)
- [2026-12-29T21:52:47Z] I check callable return and empty static array teardown in my standalone interpreter (#1709). (task:01a28ca7, by:Software Engineer/software_engineer)
- My C seed recognizes its built-in native array shims. The guide's
  `std/fs.walkdir` call runs with ABI 2, and I still check the markers of
  independently compiled foreign providers (#1769).
then-current Linux x64, Linux ARM64 and macOS ARM64 matrix. I also built all
194 on each of those platforms and Windows ARM64 at `bd3e4c477517` and
verified the aggregate receipt. I require another passing receipt at the
landed release commit (#1750).
[Four-platform run](https://github.com/jordanhubbard/nanolang/actions/runs/51538977139)
- [2026-12-29T21:45:56Z] I print structs and union variants with their source names across my C seed, NanoVirt/VM, and interpreter (#1704). (task:01a28a83, by:Software Engineer/software_engineer)
- [2026-12-29T21:56:05Z] I keep source record names inside array fields across my C seed, NanoVirt/VM, and interpreter (#1704). (task:01a28a83, by:Software Engineer/software_engineer)
- [2026-12-28T04:39:14Z] I add a Linux x86-64 and Darwin arm64 regression gate for my NanoVirt native-effect wrapper (#1667) (task:01a28634, by:Software Engineer/software_engineer)
- [2026-12-30T00:26:01Z] I restore strict Clang and GCC compile recipes for my GC shutdown and module generation probes (#1728). (task:01a28f56, by:Software Engineer/software_engineer)
- [2026-12-29T23:30:41Z] I exercise Clang function-type instrumentation across the shared-provider boundary in my pinned image smoke (#1714). (task:01a28de7, by:Software Engineer/software_engineer)
- [2026-12-29T23:21:48Z] I accept matching inline generic union constructors and typed bindings in array literals and reject incompatible instances (#1892). (task:01a2c407, by:Software Engineer/software_engineer)
- [2026-12-30T01:12:17Z] I report missing retained source and producer results before restoring my sanitizer aggregate checkout. (task:01a2c47b, by:Software Engineer/software_engineer)
- [2026-12-30T01:19:46Z] I restore strict native emitter builds, unsafe extern diagnostics, and private record-map allocation refusals for PR #1893. (task:01a2c47b, by:Software Engineer/software_engineer)
- [2026-12-30T01:56:23Z] I give my C seed globals private storage names so SDL headers and NanoLang bindings compile together. (task:01a2c4a5, by:Software Engineer/software_engineer)
- [2026-12-30T04:18:30Z] I avoid repeated lexical lookup scans and empty builtin output, and verify my paired Source 869 reports (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T05:49:27Z] I restore the source and C AOT process-capture routes used by my original JUnit fixtures. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T05:59:47Z] I stop my Memory Sanitizers aggregate when its workflow is canceled and continue checking sanitizer evidence in active runs. (task:01a2c584, by:Software Engineer/software_engineer)
- [2026-12-30T08:28:10Z] I restore open-row projection, contextual record spread and selected MAC process shadows for the original JUnit corpus. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T04:49:19Z] I verify that my parallel user-guide checker build waits for the C seed (#1730). (task:01a28fc5, by:Software Engineer/software_engineer)
- [2026-12-30T05:59:47Z] I stop my Memory Sanitizers aggregate when its workflow is canceled and continue checking sanitizer evidence in active runs. (task:01a2c584, by:Software Engineer/software_engineer)
- [2026-12-30T06:55:43Z] Call NanoVM get_argv host import through its declared C signature and route declared foreign signatures through typed libffi dispatch under UBSan (#1748). (task:01a296ad, by:Software Engineer/software_engineer)
- [2026-12-30T04:23:10Z] I record the integrated qualification results for #1894 and track the remaining Darwin deadline and publication fixture checks. (task:01a2c4a6, by:Software Engineer/software_engineer)
- [2026-12-30T05:48:07Z] I restore WebSocket artifact coverage under unsafe extern checking and build its native runtime and resolver on demand. (task:01a2c554, by:Software Engineer/software_engineer)
- [2026-12-30T06:19:52Z] I qualify the original MAC process shadows through the existing shell ABI and their owning process module (task:01a2c58f, by:Software Engineer/software_engineer)
- [2026-12-30T05:58:54Z] I add Windows process transports and termination checks for isolated FFI, the VM daemon, and service shadows. (task:01a28e1e, by:Software Engineer/software_engineer)
- [2026-12-30T06:33:29Z] I preserve my Windows service-shadow timeout after terminating the worker's Job Object. (task:01a28e1e, by:Software Engineer/software_engineer)
- [2026-12-29T23:21:29Z] I bind both field projections to their infix operands in my C and self-hosted parsers (#1891). (task:01a2c3cc, by:Software Engineer/software_engineer)
- [2026-12-30T06:10:09Z] I carry the NanoVM opaque foreign-argument guard into PR #1168 and check direct, isolated, and C AOT boundary behavior (#1744). (task:01a29605, by:Software Engineer/software_engineer)
- [2026-12-30T08:44:18Z] I verify both original installed-stage NanoVM array leak fixtures in hosted sanitizer shards (#1766). (task:01a2a150, by:Software Engineer/software_engineer)
- [2026-12-30T08:36:24Z] I remove the legacy bootstrap prerequisite from my executable-path unit fixture and verify the six-shard Make graph (task:01a29772, by:Software Engineer/software_engineer)
- [2026-12-30T08:37:55Z] I bind my release PR sanitizer verdict and squash merge to the pushed release commit (#1755). (task:01a2981a, by:Software Engineer/software_engineer)
- [2026-12-30T10:33:55Z] I preserve checked array projections from tagged record fields when translating my independent service lowerer (#1904). (task:01a2c661, by:Software Engineer/software_engineer)
- [2026-12-30T14:00:14Z] I skip the intermediate operand copy when returning an immediately loaded local record by value (task:01a2a842, by:Software Engineer/software_engineer)
- [2026-12-30T13:47:57Z] I restore my original readline history fixture and selected dependency shadows through the source driver and C AOT (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T14:43:08Z] I bind my PEG provider through the source driver and release native capture snapshots after copying them. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T16:45:52Z] I restored the original launcher capture fixture through my source and native routes. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T17:56:23Z] I restore my original filesystem and binary Result shadows through the source compiler. (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T13:49:30Z] I preserve sanitizer timing rankings and passing weights when a report exceeds my JSON decoder recursion limit (#1778). (task:01a2a79b, by:Software Engineer/software_engineer)
- [2026-12-30T14:42:34Z] I retain runtime tag checks at string calls for global arrays projected through nested records (#1907). (task:01a2c75c, by:Software Engineer/software_engineer)
- [2026-12-30T13:41:12Z] I scope a GCC switch-table workaround to my Linux ARM64 ASan NanoISA object and add an opt-in managed fixture replay. (task:01a2c645, by:Software Engineer/software_engineer)
- [2026-12-30T15:00:32Z] I drain my Windows service-shadow jobs before returning so descendants release the log (task:01a2c75c, by:Software Engineer/software_engineer)
- [2026-12-30T15:18:06Z] I wait on Windows service-shadow job members before releasing the shadow log. (task:01a2c75c, by:Software Engineer/software_engineer)
- [2026-12-30T16:29:42Z] I carry my verified Windows service-shadow job cleanup onto my current integration base (#1716, #1908). (task:01a2c796, by:Software Engineer/software_engineer)
- [2026-12-30T16:34:34Z] I share one second between draining my Windows service-shadow job and reaping its worker (#1716). (task:01a2c796, by:Software Engineer/software_engineer)
- [2026-12-30T18:48:05Z] I carry the #1898 raw map driver repair into my #1784 sanitizer candidate. (task:01a2a842, by:Software Engineer/software_engineer)
- [2026-12-30T18:52:08Z] I put my raw record-map publication driver extern calls inside explicit unsafe blocks (#1898). (task:01a2c554, by:Software Engineer/software_engineer)
- [2026-12-29T21:05:15Z] I test strict native compilation of exact integer-array writes and verify that only marked INT/U8 writes need the widening helper (#1148). (task:01a286ac, by:Software Engineer/software_engineer)
- [2026-12-30T22:26:36Z] I retain nested float and int array fills in my C interpreter and check them in a CLI shadow (#1912). (task:01a2c90c, by:Software Engineer/software_engineer)
- [2026-12-30T18:53:02Z] I restore the original Python bridge smoke and full fixtures through my source driver and release owned response text after copying it. (task:01a274ef, by:Software Engineer/software_engineer)

- [2026-12-30T19:57:28Z] I restore live Matplotlib PNG rendering through my Python bridge on NanoVM and native routes (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T22:31:47Z] I defer native root deduplication to collection and verify the Ubuntu Source 869 receipt after the Matplotlib repair (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-30T23:33:59Z] I register native frame-local roots once and trace their current values during collection (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-31T01:42:57Z] I carry my original JUnit fixes onto the indexed checker and import-prefix parser and retain the Ubuntu deadline receipt (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-31T01:48:03Z] I restore my C-interpreter string split lifetimes for my original compiler shadows (#1081, #1269). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-31T03:08:30Z] I index visited native shape conversions and retain my paired Source 869 reports (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-31T05:04:20Z] I preserve C checker array element types through unary negation and Result extraction and retain my paired Source 869 deadline receipts (#1081). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-31T06:02:09Z] I retain my Ubuntu Source 869 acceptance and standalone grouped-match deadline receipts (#1081, #1123). (task:01a274ef, by:Software Engineer/software_engineer)
- [2026-12-29T23:20:54Z] I preserve named opaque handle identity in local initializers and reassignments (#1711). (task:01a28cf7, by:Software Engineer/software_engineer)
- [2026-12-31T08:29:11Z] I resolve qualified and unqualified opaque handle spellings to their declaration when checking local bindings and continuing value arms (#1711). (task:01a28cf7, by:Software Engineer/software_engineer)
- [2026-12-31T08:39:48Z] I retain the inferred opaque declaration across mixed module qualification and check it on mutable reassignment (#1711). (task:01a28cf7, by:Software Engineer/software_engineer)
- [2026-12-31T00:34:49Z] I keep keyword and private-prefix struct and union fields distinct in my native C-seed output (#1914). (task:01a2c981, by:Software Engineer/software_engineer)
- [2026-12-31T00:42:27Z] I keep native C-seed member spellings consistent across providers and importers while preserving C-owned field spellings (#1914). (task:01a2c981, by:Software Engineer/software_engineer)
- [2026-12-30T04:28:21Z] I record my passing hosted strict examples verdict for the merged SDL global-storage fix (#1896). (task:01a2c4df, by:Software Engineer/software_engineer)
- [2026-12-31T01:50:39Z] I preserve inferred nested-array element types and restore my #1898 changelog entry for PR #1915. (task:01a2c9b9, by:Software Engineer/software_engineer)
- [2026-12-31T02:16:06Z] I preserve scalar getter types through nested C seed accesses on function results (#1917). (task:01a2c9de, by:Software Engineer/software_engineer)
- [2026-12-31T21:41:21Z] I preserve both changelog histories for PR #1918 and restore my Alpine bootstrap evidence upload (#1919, #1876). (task:01a2ce0a, by:Software Engineer/software_engineer)
- [2026-12-31T22:42:32Z] I carry my changelog and Alpine evidence repair for PR #1918 through my isolated integration branch (#1919). (task:01a2ce43, by:Software Engineer/software_engineer)
- [2027-01-01T04:27:19Z] I independently verify both changelog histories and guard my Alpine evidence staging for PR #1918. (task:01a2cf7e, by:Software Engineer/software_engineer)
- [2027-01-01T09:42:14Z] I preserve both incoming changelog histories for integration PR #1920 (#1921). (task:01a2d09f, by:Software Engineer/software_engineer)
- [2027-01-01T10:44:34Z] I verify and carry both changelog histories for integration PR #1920 (#1921). (task:01a2d0d8, by:Software Engineer/software_engineer)
- [2027-01-01T11:29:43Z] I independently verify both incoming changelog histories and both sanitizer-cancellation placements for integration PR #1920 (#1921). (task:01a2d101, by:Software Engineer/software_engineer)
