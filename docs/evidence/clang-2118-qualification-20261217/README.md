# My private Ubuntu Clang 21.1.8 report qualification (#1159)

I ran this on 2026-12-17 against `74644c29f` (draft #1144, under
#1152/#1157/#982/#976). It is a private candidate observation. My production
report table still admits only Apple Clang 21.0.0/15.0.0, Debian Clang 14.0.6 and
Ubuntu Clang 18.1.3 (1ubuntu1). I promote nothing here.

## Host and tools

The host is Ubuntu 26.04.1 LTS on x86_64. It has the same toolchain identities as
the hosted image that refused candidate 44930824853:

| Tool | Identity | sha256 |
| --- | --- | --- |
| Selected `clang` | `Ubuntu clang version 21.1.8 (6ubuntu1)`, `/usr/lib/llvm-21/bin/clang` (package `clang-21 1:21.1.8-6ubuntu1`) | `412bbe8c…e932` |
| `cc` | GCC 15.2.0-16ubuntu1 | see `linux-capture/observation.json` |
| `as` | GNU assembler (GNU Binutils for Ubuntu) 2.46 | see `linux-capture/observation.json` |

I selected `clang` with a PATH entry for the Ubuntu driver only. I did not change
`cc`.

## Steps, in workflow order

1. `scripts/ci_source_capture_diagnostic.py` passes.
2. `make -f Makefile.gnu obj/test_module_generation_probe bin/nano_as_capture.so`
   passes.
3. `scripts/ci_source_capture_linux.py` passes. The production cold capture still
   refuses GNU as 2.46 (`supported_version_decision: 1`, `returncode: 1`). That is
   the retained fail-closed boundary. Evidence: `linux-capture/`.
4. `scripts/ci_qualify_as246.py --clang-2118-only` passes. **8 of 8 original
   methods ran, with 0 failures, 0 errors and 0 skips, in 119.6 s**:
   - report boundaries
   - integrated native-unit post-capture reads, failure recovery and debug
     identity
   - C assembler-search preservation
   - integrated instruction/location provenance
   - equals-path post-capture reads (external and integrated)
   - selected-tool FIFO failure recovery

   Checkout restoration is `true`. Evidence: `candidate/` (patch sha256
   `305b1c99…d421`, `result.json`, `tests.json`, full unittest log).
5. `check_reports.py` checks the actual driver reports. The modes are integrated,
   integrated `-fPIC`, integrated `-g`, external (`-fno-integrated-as`) and
   external `-g`. In every mode:
   - the report contains exactly one quoted command
   - the candidate probe decodes it to exactly the `shlex` argv
   - the production probe (`62b1254a…`, rebuilt reproducibly) refuses it with
     exit 1
   - running the decoded argv directly, with no shell, gives an object
     byte-identical to the driver's own `-c` output

   The integrated mode selects `/usr/lib/llvm-21/bin/clang -cc1as`. The external
   mode selects `/bin/as --64`. Evidence: `reports/`.

The actual report grammar is the same as Ubuntu 18.1.3's: banner, `Target:`,
`Thread model:`, `InstalledDir:`, an optional ` (in-process)`, then one quoted
command. The candidate adds only the exact 39-byte banner token. Version,
package-revision and duplicate-command near-misses still refuse, as do all older
malformed, shell and unbounded controls.

## Native-debug observations (#1157, kept separate)

`--native-debug-only` applies only the GNU as 2.46 token. It reproduces all
four errors (`native-debug/`):

- **The two integrated methods** fail at production build evidence
  (`tool-spawn-ms observed=0`) because the Clang 21.1.8 report is unadmitted.
  The same two methods **pass** in step 4 once the report is admitted. Their
  original error was the report boundary, not native debug provenance.
- **The two GCC/GAS methods** retain native objects whose `DW_AT_name` is
  `/tmp/cc….s`, not `payload.S`. `gas246_debug_name.sh` reproduces this with
  plain `cc -g -c` and no NanoLang code (`native-debug/gas246_debug_name.out`).
  Plain, include-only and local-macro `.S` units keep their names. Only a `.S`
  unit that `.include`s a macro file and invokes its `.incbin` macro gets the
  temporary name. This is host GCC 15.2 / GAS 2.46 behaviour, not a NanoLang
  product cause. I preserve the original assertion. Any admission of GAS 2.46
  needs a decision on this guard under #1157.

## What remains before product admission

These are not done here:

- The complete 128-method source-snapshot suite, with the Clang token and the
  GAS 2.46 token together
- The cold compiler-support gate
- The response-word grammar (#1158)
- The #1157 decision above

Matching the banner alone admits nothing.

## Reproduce

```sh
sudo apt-get install --no-install-recommends clang-21   # 1:21.1.8-6ubuntu1
mkdir -p /tmp/c21bin && ln -sf /usr/lib/llvm-21/bin/clang /tmp/c21bin/clang
export PATH=/tmp/c21bin:$PATH
python3 scripts/ci_source_capture_diagnostic.py
make -f Makefile.gnu obj/test_module_generation_probe bin/nano_as_capture.so
python3 scripts/ci_source_capture_linux.py
python3 scripts/ci_qualify_as246.py --clang-2118-only
mv .test_output/source-capture-diagnostic/as246-candidate /tmp/clang2118-candidate
make -f Makefile.gnu obj/test_module_generation_probe     # restore production probe
python3 docs/evidence/clang-2118-qualification-20261217/check_reports.py \
  /usr/lib/llvm-21/bin/clang /tmp/clang2118-candidate/test_module_generation_probe \
  obj/test_module_generation_probe /tmp/clang2118-reports
sh docs/evidence/clang-2118-qualification-20261217/gas246_debug_name.sh
```
