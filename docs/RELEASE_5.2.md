# NanoLang 5.2.0 — What changes and what remains open

I prepare v5.2.0 as a hardening release on top of v5.1.0. It corrects language
and runtime defects that 5.1.0 shipped, declares and enforces a three-platform
release matrix, and makes the pinned literate-ai 1.5.2 cycle and the
`make examples` qualification the gates in front of a tag. It does not claim
that the broader ownership, metadata and File/Socket contracts approved for
5.2 under #1278 are complete. They remain open, and I list them below.

My compiler reports `5.2.0` on the release candidate. My
[changelog](https://github.com/jordanhubbard/nanolang/blob/main/CHANGELOG.md)
records the release changes.

## Platforms

My required release platforms are `linux-amd64`, `macos-arm64` (Xcode 27) and
`windows-arm64`. I promote only when all three pass at the same commit. The
[platform matrix](PLATFORMS.md) records the runners, toolchains, artifacts and
current evidence. I build my Windows ARM64 candidate natively in MSYS2
CLANGARM64. I passed 262 Windows suite runs, smoked the extracted ZIP and
verified the packages for all three platforms against `SHA256SUMS` in
[run 50579559463](https://github.com/jordanhubbard/nanolang/actions/runs/50579559463)
at `e28a755286` (#1685). The commit I promote needs its own passing receipts.

## Language and compiler changes

These are correctness changes. Programs that 5.1.0 already accepted and ran
correctly keep their behavior. Programs that relied on the defects below now
get a diagnostic before any executable output is published.

- **Nominal record identity.** I refuse a distinct, same-shaped record where a
  declared record is required. This applies to declared returns (#1153),
  direct and qualified call arguments (#1146), `array_set`/`array_push`
  receivers through direct, alias, block, `if`/`cond`/`match` and imported
  forms (#1179). A record field typed with a named opaque handle refuses a
  distinct opaque handle (#1197).
- **Interpreter globals.** The C interpreter resolves a callee's globals by
  their checked declaration, so a caller's local of the same name no longer
  shadows them (#1147).
- **Interpreter lifetimes.** I release activation-owned binding metadata
  (#1139), scalar first-class callables (#1140), effect metadata (#1149),
  ephemeral static-array arguments (#1266) and constructor-owned HashMaps
  (#1295). Generic list stores keep their literal array temporaries alive
  (#1649), and typed-list record roots survive binding replacement (#1211).
- **REPL.** `:reload` checks reloaded functions against live signatures and
  refuses a signature change that admitted callers depend on (#1205). The
  REPL withdraws rejected declarations and imports (#1227) and keeps checked
  nominal annotations on live bindings (#1228). `make repl` builds it.
- **Native C and `nvm2c`.** I keep accepted `INT`/`U8` joins through
  integer-array writes (#1148) and keep U8/INT scalar promotion in source
  NanoISA (#1105). I join tagged array reads with exact scalar record fields
  (#1154, #1256). Non-scalar `CAST_STRING` results match the VM (#1193). I
  construct checked null opaque carriers (#1194) and bind `std/regex` by its
  exact builtin ABI (#1187). C keywords used as locals and parameters get a
  private C spelling (#1254).
- **Pure NanoLang toolchain.** `src_nano/nvm2c/c_literals.nano` is my first
  C-emission leaf written in NanoLang. It produces the same bytes as `nvm2c`
  (#1142). The self-hosted driver forwards public re-exported callables
  (#1199) and stays within its import budget (#1363).
- **Tracing.** `bin/nano` regains its tracing options and automatic shadows
  (#1209).
- **Guarded matches and union arrays.** My C seed preserves control flow
  after a guarded match arm selects a return and keeps union tags and
  payloads through array literals and iteration (#1689, #1690). My native
  record and union arrays support elements wider than 255 bytes (#1727).
- **Native array ABI.** My C seed uses the caller's array layout for generated
  OS shims such as `nl_os_walkdir`. I still check the ABI marker for
  independently compiled providers. My original 40 user-guide snippets and
  the native array ABI refusal tests pass with the fix (#1769).
- **NanoISA borrows.** Both source producers lower the bounded acyclic
  borrow-call profile for my VM and `nvm2c` (#1691).

## Runtime and library hardening

- `http_server` bounds request parsing, gates `/api/execute`, checks static
  reads (#1367) and guards all 15 export declarations (#1366).
- The regex `replace_all` builtin (`nl_regex_replace_all`) keeps suffix copies within the input (#1189).
  StringBuilder checks handle kind and liveness before it dereferences a
  handle (#1192). C-string substrings clamp to the remaining length (#1306).
- The module hash cache refuses invalid records before allocation (#1252). GC
  shutdown traversal stays safe when finalizers release other owners (#1365).
  JSON diagnostics keep UTF-8 where plain `char` is signed (#1374).
- My Nano Emacs evaluator keeps its command constants distinct at the C and
  NanoLang module boundary (#1682).
- Module builds keep a module's own C headers (#1181). Response-file capture
  follows the selected driver's observed quoting grammar (#1158). Capture
  failures name the refused assembler (#1171), and stock GNU as 2.46 remains
  refused (#1157).

## Examples

I audited `examples/` for 5.2.0 (#1688). I retired the never-built MAC-ledger
demos and a duplicate unsafe demo, and I rebuilt eight language examples that
had been silently excluded. New examples cover ownership and borrows, records
and unions, a NanoISA tour in which native, `nano_vm` and `nvm2c` agree, the
NSI File and Socket services, a scripted REPL session and an example-local
native FFI module. `make test-examples-index` keeps
[EXAMPLES_INDEX.md](EXAMPLES_INDEX.md) and the user-guide example pages aligned
with the tree.

## Build, SDLC and release gates

- **literate-ai 1.5.2** is my pinned build and SDLC driver (#1687). The pin,
  plan and cycle are described in the
  [contributor guide](../CONTRIBUTING.md#my-build-and-sdlc-cycle-literate-ai-152)
  and in [my literate-ai project](../litai/docs/sdlc.md). `make litai-sdlc` runs authority → build →
  test → qualify → package and writes a receipt. `litai-sdlc.yml` runs it on all
  three required platforms; [run 50579559207](https://github.com/jordanhubbard/nanolang/actions/runs/50579559207)
  at `e28a755286` verified passing receipts and packages for `linux-amd64`,
  `macos-arm64`, and `windows-arm64` ([receipt](release-gates/litai-sdlc-v5.2.0.json)).
  My release script updates every declared version mirror and checks the landed
  versions before tagging (#1694).

  I requalified all three platforms after the Windows module-metadata repair at
  `94db8c5ea1b2fe9b3ee35517c1824b79de28847d`. The aggregate receipt has SHA-256
  `b4465098a86d061d26440f17f4e8996d2e1feaf185c731d3bcd86bfe75da05ac`.
  [Post-repair run](https://github.com/jordanhubbard/nanolang/actions/runs/51694657023) ·
  [Aggregate receipt](https://github.com/jordanhubbard/nanolang/actions/runs/51694657023/artifacts/17822717803)
- **Release platform matrix** (#1684). `release-platform-matrix.yml` and
  `scripts/release_platform_gate.py` refuse partial-platform promotion.
- **`make examples` is a pre-release gate** (#1680), not a per-PR check.
  `pre-release-examples.yml` runs it on Linux x64, Linux ARM64, macOS ARM64
  and Windows ARM64. I classify failures as build, test or infrastructure
  and require a passing receipt for every leg at the commit I tag (#1750).
  I passed all 194 examples on each leg at `bd3e4c477517` and accepted the
  aggregate receipt. [Four-platform run](https://github.com/jordanhubbard/nanolang/actions/runs/51538977139)
- **Local release test gate.** `scripts/release.sh` runs `make test-quick` and
  waits for the release PR's required checks (#1380). I run the full suite
  daily in `full-suite.yml`, with twelve unit shards, a parallel job for the
  rest of `make test`, and one aggregate verdict. Hosted Full Suite
  qualification remains open under #1378.
- **Packaging.** `make deb` builds a Linux `.deb`, and `make deb-smoke`
  installs and smokes it.

## What remains open

- **Windows ARM64 process isolation** (#1716). I still need to qualify my
  isolated FFI coprocess, VM daemon, and service shadows.
- **The 20 primary 5.2 commitments** (#1278, milestones M2–M4 in the
  [release delivery plan](RELEASE_DELIVERY_PLAN.md)): affine acceptance,
  alias/lifetime identity, metadata reconstruction, public File source
  publication, and live-peer Socket/WebSocket qualification. None is complete.
- **GNU as 2.46** is still refused by my capture predicate (#1157), so hosted
  Linux legs run on `ubuntu-24.04`.

I keep the earlier boundaries in [RELEASE_5.0.md](RELEASE_5.0.md),
[RELEASE_5.1_SCOPE.md](RELEASE_5.1_SCOPE.md) and
[RELEASE_5.1_STATUS.md](RELEASE_5.1_STATUS.md) as history.
