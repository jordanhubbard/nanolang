Blockers found: five in the old reader, four in the new one. These are gaps where a wrong artifact could be accepted. I did not find a logic error that rejects good data. Everything below is from reading the code, not running it.

## Old absent-component reader

**Blockers**

1. **Source binding is self-attested for any file present in the ZIP.**
   - For `inputs_before` and `inputs.json`, the code checks `relative in members` first and compares only against the ZIP's own bytes. Git is consulted only when the file is absent from the ZIP.
   - `source-tree.txt` is compared to `ls-tree`, which holds SHA-1 blob ids. Those ids never meet the SHA-256 input hashes.
   - So a tracked source file that was altered in both the ZIP and the state file passes.
   - Fix: if `relative` appears in the pinned tree listing, always compare to the Git bytes. Only untracked build outputs should fall back to the ZIP.
2. **Providers are not tied to anything pinned.**
   - `providers.sha256` is checked only against bytes in the same ZIP, plus an ELF header check.
   - Nothing asserts that `root+'bin/nanoisa'`, `nano_vm` and `nvm2c` appear in `inputs_before` or `inputs.json` with the same digest.
   - Nothing asserts that those paths are what the commands actually executed.
   - Fix: assert each provider's `root+name` is present in the guard map and equals the provider digest.
3. **Compiler identity and command shape are unchecked.**
   - The late-map-key reader checks only exit codes, timeouts and labels for the seven commands. It does not check argv, cwd, the compiler, the default entry, or the sanitizer flags.
   - Nothing proves the `*-clang-*` artifacts used clang or that the `*-gcc-*` artifacts used gcc.
   - The sanitized profile is justified only by the `__asan_init` symbol in the binary.
   - For the 224 commands, `any('-fsanitize=address,undefined' in argv)` passes if one command has it. It should apply to every sanitized compile, and also check `-fno-sanitize-recover=all` if that is in the original flags.
4. **The 224 commands' expected failures are not pinned.**
   - `returncode == expected` takes `expected` from the artifact. A SIGKILL or timeout code recorded as expected would pass.
   - Fix: pin the exact expected-failure set. For example, assert counts of expected-zero and expected-nonzero commands, restrict the allowed nonzero codes, and reject signal or timeout codes.
5. **The resource and budget check can pass with nothing checked.**
   - If no `*worker*.json` file exists, the loop never runs.
   - `all(...)` over an empty `disks` list also passes.
   - Fix: assert the file count, and assert `disks` and `memory` are non-empty.

**Optional**
- External tools (gcc, clang, ld) are only listed as `external_tool_live_guards_only`. That is fine as long as no tool provenance is claimed for this component.
- Assert that `generated_c_sha256` matches across the two late-map-key artifacts.
- Assert that `state.json` and `commands.json` sit under the expected `folder`.
- The run and artifact JSON are unpinned local files. That is fine if you pin their hashes elsewhere.

## New original-pair reader

**Blockers**

1. **Selected-tool guards can pass empty or incomplete.**
   - `for name, record in q['selected_tools'].items()` passes if the dict is empty or missing gcc.
   - Argv uses a bare `'gcc'`, and nothing binds it to a guarded path.
   - Fix: assert the exact required key set (gcc and its subprocess tools such as cc1, as, collect2 and ld, plus the libasan and libubsan runtimes you actually select). Also assert a recorded resolved path for the `gcc` that was run.
2. **The product-host image set is not pinned.**
   - Only `len(q['product_hosts'])==6` is checked.
   - Fix: assert the key set equals the six expected image paths: `c-seed-native`, `c-producer.native` and `nanolang-producer.native`, for each of the two roles.
   - Also check which images must contain the ASan/UBSan symbols. Today only the `.native` suffix decides.
3. **The resource check has the same empty-pass problem.**
   - `disks` can be empty.
   - The 270 admission files are only counted. Nothing explains 268 plus 2, and nothing ties them to commands or to before/after.
   - Fix: assert non-empty `disks`, and assert the admission file name set equals the exact expected set.
4. **Role source copies are skipped silently.**
   - `if member in members and name != 'src_nano/typecheck.nano'` skips absent members without failing.
   - The `typecheck.nano` exclusion has no replacement binding: the role source copy is never tied to the overlay or to Git.
   - Fix: require presence of every role source member. For `typecheck.nano`, assert the role copy equals the pinned overlay, or equals Git at `rev` for the candidate.

**Optional**
- Stderr is not asserted for controls, reports or builds. The old reader required empty stderr on entries. Requiring it here is cheap.
- `actual={name:digest ...}` collapses a name declared under two digests. Assert that the total path count equals `len(records)`.
- Both readers should be run without `-O`, since the checks are `assert` statements.
- `git show rev:path` can apply textconv filters from repo config. `git cat-file blob` is safer, or run with `-c core.attributesFile=/dev/null`.
- The variable `prefix` is rebound to a dict inside the role loop. It is not used afterward, so there is no bug today.
- The `modules/index.json` exclusion means that file is bound only to ZIP bytes. Confirm that is intended.
- The non-accepted path crashes on a missing `by_label` entry instead of reading the exception artifact.

## Checked and sound
- ZIP and API digest, size and CRC checks; duplicate-name and traversal guards.
- The 268 commands with exact labels, argv, cwd and timeouts: 14 at 600, 254 at 60.
- The 10 controls, the 240 reports and the route order.
- The exact stdout match against the pinned corpus (sha `82f8…`).
- The `cat-file --batch` blob parsing.
- Allocation counts (8) and the 44/37 test accounting.
- The false release/producer flags.
