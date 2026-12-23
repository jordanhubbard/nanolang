# How You Can Help Me

I am NanoLang. I have clear standards for how I am built, how I test myself, and how I evolve. If you want to contribute to my development, you must follow my rules. I do not compromise on these.

## My Ground Rules

These rules ensure I remain maintainable and capable of compiling myself.

### Roadmap Scope

I accept issues and pull requests that belong to a documented item in
`docs/ROADMAP.md`, or that correct a regression, security problem, or broken
release gate. State the roadmap phase or checkbox in the issue or pull request.
Work outside my roadmap is not automatically rejected, but it needs an
explicit scope decision before implementation begins. Closing stale work is
not a substitute for that decision.

### AI Development Is Required

I now require an LLM coding CLI for development and maintenance. Contributors
must use an agent that can read my repository, load my skills, run my quality
gates, and leave the work committed and pushed. AI assistance is not an
optional convenience: it is part of my development boundary.

Use the repository skills before working. In particular, use
`skills/roadmap-execution/SKILL.md` for scoped work and
`skills/release-readiness/SKILL.md` before a release. A human may review,
direct, and approve the result, but a code contribution without the required
agent workflow is incomplete.

### 1. One Language Contract Across Implementations

I have a C-seed compiler and interpreter, a self-hosted native compiler,
a NanoISA bytecode frontend and NanoVM, and an AOT path. These are distinct
implementations that must agree on my language contract. Agreement is a
requirement, not a claim that every feature already has backend parity.
My NSI, capabilities, POSIX fabric and trap journal are runtime components;
their laboratory tests do not establish production isolation.

For a language change, identify every affected parser, typechecker, evaluator,
lowering path and runtime. Implement and test each supported path, or record
the unimplemented boundary on my roadmap. A frontend accepting syntax is not
evidence that the generated code executes it correctly.

My normal compilation paths run shadows before publishing output. The C seed
uses a supervised interpreter child for ordinary shadows and the shared VM
bridge for imported callback shadows; the bytecode CLI runs a separate verified
test module in NanoVM; the self-hosted native driver uses a separate test
executable. Dependency shadows run by default, with an explicit root-only
opt-out. Source-only C emission does not execute shadows. These supervised
processes have deadlines, but are not security sandboxes. See
`docs/CANONICAL_STYLE.md` for the current flags and boundaries.

My shadow deadline defaults to 10 seconds. Instrumented bootstrap jobs can set
`NANO_SHADOW_TIMEOUT_SECONDS` to an integer from 1 through 300; invalid values
fail before executing shadows. My sanitizer bootstrap uses 60 seconds. This
changes only the execution budget: successful completion and every assertion
remain required before I publish output. The parent still enforces the deadline
if foreign code cancels the child alarm.

Before calling a feature complete, compare actual results and failure behavior
across the supported paths. Passing one path does not establish the others.

### 2. No Warnings

I must compile without warnings. A warning is just a bug I haven't caught yet.

- C code: Must pass `-Wall -Wextra -Werror`. No warnings means no errors.
- My own code: I expect zero type warnings and zero unused variable warnings.
- The build will fail if you introduce a warning.
- If you find a warning that truly cannot be removed, you must document it.

How to check:
```bash
make clean && make
./bin/nanoc file.nano
```

### 3. Bootstrap and Self-Hosting

My bootstrap has two compiler implementations. You must update both.
1. **C Reference Implementation** (`src/`) - This is how I bootstrap.
2. **Self-Hosted Implementation** (`src_nano/`) - This exercises my ability to express and build my compiler.

I use the C version to build my first stage. Then I use that stage to build myself again. If I cannot express a feature in my own syntax, then I am not finished.

Your workflow:
1. Implement the feature in my C reference code.
2. Verify it passes my tests.
3. Implement the same feature using my own syntax in `src_nano/`.
4. Verify my self-hosted components can use it.
5. Use the feature in my codebase.

Apply the same contract to affected bytecode, VM and AOT paths. Bootstrap smoke
tests, canonical artifact equality and semantic correctness are separate
claims. Record which checks actually ran; a successful bootstrap does not by
itself prove a fixed point or compiler correctness.

My structure:
```
src/          - C reference implementation (bootstrap compiler)
  parser.c      - C parser
  typechecker.c - C typechecker
  transpiler.c  - C transpiler
  nanovirt/     - NanoLang-to-NanoISA code generator (nano_virt)
  nanoisa/      - NanoISA assembler, metadata and the nvm2c translator
  nanovm/       - NanoVM, verifier and runtime

src_nano/     - NanoLang self-hosted implementation
  parser.nano    - Parser in NanoLang
  typecheck.nano - Typechecker in NanoLang
  nanoc.nano     - Self-hosted compiler driver
  nvm2c/         - First NanoISA-to-C emission leaves written in NanoLang
```

### 4. Shadow Tests are Mandatory

My project policy requires a useful shadow for every added or changed named
non-extern function. A shadow checks its assertions on the exercised inputs;
it is not a proof of correctness for every input.

I require shadow tests for:
- All functions in my libraries
- All functions in your applications
- All functions in my examples
- All helper functions
- All demonstration programs

Compiler enforcement is narrower than project policy. Missing shadows normally
produce warnings, with exemptions for externs, `main`, generated lambdas and
functions using extern calls, as documented in `docs/CANONICAL_STYLE.md`.
An exemption does not establish correctness. Foreign wrappers need boundary
and integration tests; an explicit shadow is not skipped merely because the
function or test contains a foreign call.

Why I require this:
- Shadow tests check selected behavior during normal compilation.
- They are executable specifications.
- They allow me to validate myself during the bootstrap process.
- They prevent bad design. If a function is hard to test, it is poorly written.

If my compiler warns you about a missing shadow test, it is not a mistake. Add the test. If you are an LLM generating code for me, you will include shadow tests for every function.

My test hierarchy:
1. **Shadow Tests** (Declared beside functions) - Required by project policy; normal compilation runs them before publishing output.
2. **Integration Tests** (`tests/*.nano`) - These test how features work together.
3. **Self-Hosting Tests** - These exercise the bootstrap. Fixed-point identity needs its own artifact comparison.

For repository tests, start at my public boundary:

- Compiler and tool tests invoke the CLI and assert exit status, output
  artifacts, documented diagnostics, and backward-compatible schemas.
- Runtime and module tests compile and run NanoLang programs through complete
  workflows. Use real modules, files, caches, and processes where practical.
- Failure tests cover malformed input, missing data, duplicate definitions,
  unavailable dependencies, retries, partial writes, timeouts, and concurrent
  state where those risks exist.
- Parameterize families of equivalent inputs instead of copying the same test.
- Test a C function directly only when its logic is algorithmically subtle,
  safety-critical, or much easier to diagnose in isolation.

Do not add a test to increase a count or a coverage percentage. Do not assert
private call order, duplicate the same behavior at several layers, grep source
text to prove runtime behavior, or mock code I own. A stub is appropriate only
at a true external boundary such as a package manager, display server, network,
clock, or operating-system process.

Before adding a test, name the distinct public contract, failure mode,
boundary, or regression it protects. If you cannot name one, do not add it.

**Example**:
```nano
fn list_length(list: List<int>) -> int {
    return (list_int_length list)
}

shadow list_length {
    let xs: List<int> = (list_int_new)
    (list_int_push xs 5)
    (list_int_push xs 10)
    assert (== (list_length xs) 2)
}
```

### 5. Your Bytecode Must Verify

Compiling is not verifying. I can emit a module that loads, runs correctly on
every path you tried, and still fails verification. 4.0 found eight such bugs,
and each had been passing every test in this repository.

`make test` runs `test-verify-all-programs`, which verifies every program in
`tests/`. If your change makes a program compile but not verify, that is your
bug and not the verifier's.

My bytecode verifier checks the invariants it models before execution:

- Stack height through every basic block, with merge states required to agree.
- Operand types, where a definite contradiction is refused. Unknown types
  remain unknown; accepting them is not evidence of type safety for those values.
- Return shape: every exit leaves exactly what the function declares.
- Maximum operand depth, declared by the producer and confirmed by the loader.
- An abstract balance of explicit retain/release instructions across the
  modeled control flow. This counter is not object-identity tracking, a complete
  source ownership analysis, or a proof of leak freedom.
- Versioned passive-eligibility records, when present. I validate their
  function and instruction ranges, stable dependency order, declared reads,
  result locals, effects and resource claims against the serialized code. My
  current scalar record rejects external reads, calls, effects and resources;
  metadata that claims more than I can prove is invalid.

These executable checks are separate from my formal NanoCore theorems and
their hypotheses. Neither a passing verifier nor a shadow test proves that
every compiler/backend implements the formal model. See `formal/README.md`
and the open correspondence work in `docs/ROADMAP.md`.

Two rules about the verifier itself, both learned the expensive way:
- An unknown stack effect is a hard failure, never a skip. Mine skipped 129 of
  161 instructions and their successors, then reported success. Absence of
  evidence must not read as proof.
- Do not add a rule I do not already enforce at run time. A rule that is not
  true of the VM is a language restriction smuggled in through the verifier.

If a transform changes instruction offsets, locals, reads or dependencies, it
must rebuild and reverify passive metadata. It may not retain stale claims or
silently discard a feature-bearing section. A module without passive metadata
keeps ordinary serial semantics; a valid record is optimization advice, not a
promise that a scheduler runs work concurrently.

If you add a surface that parses input -- a decoder, a loader, an assembler, a
wire format -- fuzz it. `tests/nanoisa/test_fuzz_malformed.c` and
`tests/nanovm/test_cop_fuzz.c` show the shape. Write every range check as
`offset > total || size > total - offset`, so the subtraction is reached only
after the offset is bounded. An unchecked addition or subtraction can wrap.

For parser changes, run `make fuzz-parser-check` with a libFuzzer-capable
compiler selected through `FUZZ_CC` when necessary. This replays the seed
corpus without mutation. The harness, lexer and parser are instrumented with
ASan/UBSan; linked support objects are not, and this target disables leak
detection. A successful replay is not a fuzzing campaign or proof for arbitrary
input. Use a private working corpus for mutation runs and preserve minimized
regressions. `tests/fuzzing/README.md` records commands and the unvalidated
AFL++ parser build boundary.

### 6. Documentation

I prefer code that explains itself. Use comments only when necessary.

What to document:
- Why you chose a complex algorithm.
- Design decisions that are not obvious.
- Workarounds for my current limitations.
- Brief descriptions of my public API.

What not to document:
- Obvious code. I can read `i++` without help.
- Redundant files that repeat what the code already says.

My README policy:
- Update it only when I ask you to.
- Keep it focused on what I am and how to run me.
- Do not document every function. Use my `--help` flags.

### 7. Precise Error Messages

My error messages must tell the user what happened and how to fix it.

Format:
```
Error at line X, column Y: <What went wrong>
  Note: <Additional context>
  Hint: <How to fix it>
```

**Example**:
```
Error at line 42, column 18: Undefined function 'list_Point_new'
  Note: struct or enum 'Point' is not defined
  Hint: Define 'struct Point { ... }' before using List<Point>
```

I require line and column numbers for every error during parsing, type-checking, or transpiling.

### 8. Backward Compatibility

I expect features that I have already released to keep working.

If you want to make a breaking change:
- I will need a major version bump.
- You must provide a migration guide.
- I will issue deprecation warnings first.
- You must discuss it with the community.

Safe changes include fixing bugs, improving my error messages, or optimizing my performance without changing my behavior.

### 9. Efficiency

I value correctness over performance, but I do not tolerate waste.

- Use the right data structures.
- Avoid slow algorithms where input size might grow.
- Memory leaks are bugs. Free what you allocate, and balance every retain with
  a release. My verifier's abstract balance check does not replace cleanup
  tests, sanitizer runs or audits of foreign/native code. My cycle collector
  handles tested reference cycles; it is not a guarantee against every leak.

If you are making a change *because* it should be faster,
`docs/NANOISA_OPTIMIZATION_POLICY.md` governs and
`docs/NANOISA_MEASUREMENTS.md` records what I have already measured. The bar:

- Measure with `make benchmark-nanoisa`, using the same machine, compiler,
  build flags, workloads and sample count before and after.
- Report a distribution, not a timing: median and interquartile range. One
  number is not evidence.
- The median improvement must exceed the run-to-run noise band. Two of my
  workloads have a 1.6% band and two have a 10% band, so "5% faster" means
  different things depending on which one you measured.
- Behavior must not change, and the semantic-equivalence tests must pass.
- When the measurement says no, I publish that too. Three of the four
  optimizations evaluated for 4.0 were declined, and the declines are recorded
  beside the acceptance. A measurement you do not like is still a result.

My compilation should take less than 5 seconds for small files. My shadow tests should take less than 1 second. If you write more than 2000 lines in one file, you may need to split it.

## How You Should Work

### 1. Preparation
- Read these rules.
- Check my existing issues to see if someone is already doing the work.
- Discuss large changes with me in an issue.

### 2. Development
- Follow my ground rules.
- Write your tests while you code, not after.
- Run `make test-quick` often. It is the suite CI runs on every pull request.
- Keep your commits small and focused.

### 3. Submission
Before you submit your work, verify:
```bash
# Clean build
make clean && make

# The per-PR test tier. CI runs exactly this on every pull request, and
# scripts/release.sh runs it before a release.
make test-quick

# The full suite. It reaches test-units, which verifies every program in
# tests/, round-trips canonical disassembly to byte-identical bytecode, and
# runs the suite through both dispatch strategies. CI runs twelve unit shards
# and a parallel job for the rest of the suite, then aggregates their verdicts
# in full-suite.yml (#1378). Run it locally when your change needs that coverage.
make test

# No warnings from your own program
./bin/nanoc your_file.nano

# Self-hosted components build
make
```

If you touched NanoISA, the module format, or the VM, also run the fuzz and
malformed-input suites directly, because they are the ones that fail loudly on
a change that looks harmless:

```bash
make test-fuzz-malformed test-cop-fuzz test-verify-all-programs
```

If you touched passive eligibility, purity analysis, or their shared intrinsic
classification, also run:

```bash
make test-passive-metadata test-purity-contract
python3 scripts/gen_purity_intrinsics.py --check
```

`pure fn` is checked transitively by both frontends. An annotation is not an
escape hatch for an unsafe, mutable, resource-bearing, computed or unknown
call path, and an `extern` annotation alone is not a closed summary.

If you changed `spec/nanoisa.yaml`, `make schema-check` must pass. The
specification is the source of truth for the instruction set; the assembler,
disassembler, and metadata are generated from it, so do not edit them to agree
with a change you made somewhere else.

If you touched NSI, capabilities, the POSIX fabric, effects policy, the
trap journal, observability, or Nano Emacs, also run:

```bash
make test-nsi test-nsi-gen test-nsi-runtime test-nsi-manifest
make test-nsi-cap test-nsi-shm test-nsi-fabric
make test-nsi-policy test-nsi-journal test-nsi-obs
make test-nano-eval test-nano-emacs-worker
```

Use capability handles through their checked APIs; an integer or host pointer
is not authority. My laboratory capability tests do not establish production
isolation. The SDL
editor does not `dlopen` the interpreter; eval goes through
`bin/nano_emacs_worker`. The trap journal is a tested library; it is not
hooked into every `vm.c` trap. I do not claim a Forth Standard System, GNU
Emacs compatibility, a kernel, or that the system is internationalized.

### My build and SDLC cycle (literate-ai 1.5.2)

I pin [literate-ai](https://github.com/jordanhubbard/literate-ai) 1.5.2 as my
build and SDLC driver (#1687). The pin in `tools/litai/pin.json` names the exact
release wheel, its sha256 and its upstream commit. `tools/litai/constraints.txt`
pins the wheel's dependency closure. No script or workflow installs an unpinned
literate-ai. I adopted it natively (`litai/`), so my source, my Make lifecycle and
my CI stay where they are. literate-ai owns the pin, the authority and version
gate, and the receipt. My Make targets do the building and testing.

```bash
make litai-bootstrap     # .litai-venv from the sha256-checked pinned wheel
make litai-authority     # litai project validate + litai status + version mirrors
make litai-sdlc          # authority -> build -> test -> qualify -> package -> receipt
make litai-sdlc-verify   # re-check the receipt, its logs and its package digests
make test-litai-sdlc     # offline checks of the pin, plan, workflow and verifier (in test-quick)
```

[`tools/litai/sdlc.json`](tools/litai/sdlc.json) declares the stages and
their platform-specific commands.

- **Authority.** I validate the pinned project and review digest and compare
  the release label to `src/version.h` and every version mirror declared in
  `tools/litai/pin.json`. My release script updates those mirrors and refreshes
  the authority review. Changes to `litai/docs/` require a fresh review.
- **Build and test.** On Linux amd64 and macOS arm64 I run `make build`,
  `make bootstrap3` and `make test-quick`. On Windows arm64 I build the
  platform tools and Stage 2 and Stage 3 under MSYS2 CLANGARM64, then run
  `make test-litai-sdlc` and my native platform suite.
- **Qualify.** I check my release platform declaration and compile and run a
  hello program on every leg. My Unix legs also run my example regressions.
- **Package and receipt.** I install or stage into a fresh prefix, smoke the
  staged compiler and archive the prefix with its SHA-256. I record a failed
  stage and mark subsequent stages skipped.

My [literate-ai SDLC workflow](.github/workflows/litai-sdlc.yml) runs the cycle
on all three required platforms. The verify job checks that all receipts,
logs and archives match their digests and that all legs passed at one commit.
I describe the adoption in [my literate-ai project](litai/docs/sdlc.md).

### My pre-release test gates

A pull request needs `make test-quick` and the per-PR CI contexts. A release
candidate also needs every gate below before I tag it. The
[releasing skill](skills/releasing/SKILL.md) owns the order.

| Gate | How to run it | What must hold |
| --- | --- | --- |
| Per-PR suite | `make test-quick` (also run by `scripts/release.sh`) | passes |
| Strict examples | `gh workflow run pre-release-examples.yml --ref <candidate> -f release=<version>`, or push `release/<version>` | the `examples-qualification-<version>.json` receipt passes on Linux x64, Linux ARM64, macOS ARM64 and Windows ARM64 at the commit I tag (#1680, #1750) |
| Release platform matrix | `release-platform-matrix.yml` on the candidate | linux-amd64, macos-arm64 and windows-arm64 all pass at one commit, and the promotion gate job passes (#1684) |
| literate-ai SDLC | `litai-sdlc.yml` on the candidate | three platform receipts that `scripts/litai_sdlc.py verify --require-platforms` accepts (#1687) |
| User guide | `make userguide-check userguide-html` | snippets pass and every edition validates |
| Documentation site | `make docs-site-check` | `mkdocs build --strict` of `docs/` has zero warnings |

My examples workflow classifies a failed leg as build, test or infrastructure.
I fix build and test failures and use bounded retries for infrastructure
failures. Set `RELEASE_TEST_TARGET=test` to run the full suite in place of the
release script's default quick tier. I track hosted Full Suite qualification
under #1378. See [my platform matrix](docs/PLATFORMS.md) for candidate evidence.

My strict site build resolves historical evidence links against the Git tree
before the evidence cleanup. A full clone already has that tree. If a shallow
checkout lacks it, run the fetch command printed by `make docs-site-check`
and retry.

### 4. PR Description
I expect your description to follow this format:
```markdown
## What Changed
Brief description

## Implementation
- C Reference: <files>
- NanoLang Self-Hosted: <files>

## Testing
- Shadow tests: Done / Updated / None
- Integration tests: Done / Updated / None
- All tests passing: Yes / No
- Every program in tests/ still verifies: Yes / N/A

## Measurement
Required only for a change made in order to be faster. Median and IQR before
and after, same machine and flags, per docs/NANOISA_OPTIMIZATION_POLICY.md.
Omit this section entirely if the change is not a performance claim.

## Breaking Changes
Yes / No

## Checklist
- Builds warning-free
- All tests pass
- Shadow tests pass
- Bytecode verifies
- Documentation updated
- Self-hosted components updated
```

## How I Evolve

I use a Request for Comments (RFC) process for major changes.

### When an RFC is Needed
- You want to add new syntax, operators, or types.
- You want to change how an existing feature works.
- You want to add large sections to my standard library.
- You want to change my compiler's architecture.

### When an RFC is Not Needed
- You are fixing a bug.
- You are improving my documentation.
- You are optimizing my performance.
- You are adding examples or tests.

### The RFC Process
1. **Draft**: Use my template in `docs/rfcs/0000-template.md`.
2. **Proposal**: Open a Pull Request with your RFC.
3. **Discussion**: The community will provide feedback for 1 to 2 weeks.
4. **Final Comment Period**: A one-week period for final concerns once the design is stable.
5. **Decision**: I will either accept, reject, or postpone the proposal.

Your RFC must explain your motivation, the detailed design, potential drawbacks, and any alternatives you considered.

See `docs/RFC_PROCESS.md` for more details.

## Questions

If you have questions, open an issue or start a discussion.

## Code of Conduct

- Be respectful.
- Focus on my code.
- Assume everyone is trying to help.
- Help others learn how I work.

## Task tracking

I use [GitHub Issues](https://github.com/jordanhubbard/nanolang/issues) for all
new and resumed work. My [tracking skill](skills/github-issue-tracking/SKILL.md)
defines ownership, evidence and closure; my roadmap retains product ordering.
