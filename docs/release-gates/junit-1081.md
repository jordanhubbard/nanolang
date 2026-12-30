# My original 5.1 JUnit failures

I recover the raw Linux x64 job log for run `42397278342`, job
`128477711690`. The requested head is `435dae34cc2ce74d5210806d26ef1ebb9f9e4b7a`.
The job checks out `a6ba0d210667fcc65d91778fcfcccaa8b2cfb917`. Both commits
have tree `6f0a4a71268ce3e22f611363d7befa83461b260c`. The raw log SHA-256 is
`d415b2357acb06a7e7ae86f0fa0b0e731ef04f00327338f161b456857c8235f6`.
After stripping ANSI color, I match the complete JUnit step byte for byte
against my archived step and verify all 64 failure names and diagnostic
records in order. [Job](https://github.com/jordanhubbard/nanolang/actions/runs/42397278342/job/128477711690) · [Archive](https://github.com/jordanhubbard/nanolang/tree/2f31bb7c9/docs/evidence/junit-failures-20261107)

| Command | Runner selection | Terminal result |
| --- | --- | --- |
| `make test-quick TEST_TIMEOUT=3600 CMD_TIMEOUT=1800` | `run_all_tests.sh --lang` plus separate Make gates | Blocking step succeeds. The runner passes all 19 cases. |
| `make test-junit` | `run_all_tests.sh --format=junit --output=test-results.xml` | The runner exits 1 and Make exits 2. GitHub applies `continue-on-error: true` and reports step and job conclusion `success`. |

The second invocation counts 19 language passes, 124 application passes plus
55 failures, and 30 unit passes plus nine failures. It writes the XML with
173 passes, 64 compile failures and zero skips. Both invocations report
backend `c` and the native compiler path `./bin/nanoc`. I install
`nanoc_stage2` at that path after bootstrap verification earlier in the
job. The Makefile and install message identify the driver. The log gives
no digest of the executable invoked during JUnit. The Stage 2 driver
publishes via NanoISA and C AOT.

## My case contracts

I compare the original 64 identities with my four full reports at
`e018e5b18893` and match their original source blobs to the replay's pin
`869f11634`. All 64 blobs match. Each cell holds the results of C native,
C NanoVM, Stage 1 and Stage 2 in order. I use **P** for pass, **R** for a
verified refusal, and **F** for a failure outside the replay contract.
The historical diagnostics remain in the archive. The cells are out of
the 237-case Linux replay at that pin. [Full reports and checksums](https://github.com/jordanhubbard/nanolang/issues/1104#issuecomment-8068380310)

I apply the following existing contracts.

- **Source** covers the positive original corpus. My One IR compiler,
  aggregate and metadata requirements apply where the case exercises
  those behaviors. I retain original assertions through each applicable
  route.
- **Host** requires the exact declared host ABI and refuses unsupported
  imports under rows 10278 and 10280. I retain these positive fixtures
  in the full corpus. Every unexpected host refusal still needs an
  admitted implementation or an existing authority contract with an
  executable refusal and a passing positive counterpart. I find no
  existing replay exception for the process, launcher, MAC, Python or PEG
  cases.
- **Archived boundary** follows the exact refusal and positive-counterpart
  contracts in `scripts/qualify_collection_corpus.py`. The C seeds check
  archived extern-context diagnostics and run the reviewed counterparts.
  Both fresh stages require the exact private-record refusal and run the
  public-record counterpart. Any different diagnostic remains a failure.
- **Deferred prototype** applies to row-polymorphic records under the
  roadmap's existing postponement (`task_a39aac00600aa77b55ad92ac70a2d1bf`).
  I retain the case and its failed stage outcomes under the existing
  replay contract pending executable boundary coverage.
- **Deadline** requires the original resource checker CLI statuses and
  ownership diagnostic at the 120-second corpus compile deadline under
  #1065 and #1088. A result from the longer focused budget establishes
  behavior at that budget.

[5.1 scope](../RELEASE_5.1_SCOPE.md) · [Roadmap](../ROADMAP.md)

| Original case | Contract | Linux replay at `e018e5b18893` |
| --- | --- | --- |
| `test_algebraic_effects.nano` | Source | P / P / P / P |
| `test_all_imports.nano` | Source | P / P / P / P |
| `test_anonymous_struct_function_args.nano` | Source | P / P / P / P |
| `test_anonymous_struct_literal.nano` | Source | P / P / P / P |
| `test_array_operators.nano` | Source | P / P / P / P |
| `test_array_search_reverse.nano` | Source | P / P / P / P |
| `test_async.nano` | Source | P / P / P / P |
| `test_bstring.nano` | Source | P / P / F / F |
| `test_builtins_phase1.nano` | Source | P / P / P / P |
| `test_bytes_conversion.nano` | Source | P / P / P / P |
| `test_casting.nano` | Source | P / P / P / P |
| `test_complex.nano` | Source | P / P / P / P |
| `test_dynamic_arrays.nano` | Source | P / P / P / P |
| `test_env.nano` | Host | P / P / P / P |
| `test_format.nano` | Source | P / P / P / P |
| `test_generic_result.nano` | Source | P / P / P / P |
| `test_hashmap_generic_core.nano` | Source | P / P / P / P |
| `test_hashmap_set_advanced.nano` | Source | P / P / P / P |
| `test_hm_inference.nano` | Source | P / P / P / P |
| `test_import_aliasing.nano` | Host | P / P / F / F |
| `test_matrix4.nano` | Source | P / P / P / P |
| `test_module_introspection.nano` | Archived boundary | R / R / P / P |
| `test_module_struct_qualification.nano` | Archived boundary | R / R / R / R |
| `test_opaque_basic.nano` | Source | P / P / P / P |
| `test_opl_cases_runner.nano` | Source | P / P / F / F |
| `test_opl_compile_golden.nano` | Source | P / P / F / F |
| `test_par_let.nano` | Source | P / P / P / P |
| `test_process.nano` | Host | P / P / F / F |
| `test_pybridge_full.nano` | Host | P / P / F / F |
| `test_pybridge_matplotlib_smoke.nano` | Host | P / P / F / F |
| `test_pybridge_smoke.nano` | Host | P / P / F / F |
| `test_quaternion.nano` | Source | P / P / P / P |
| `test_repl_history.nano` | Archived boundary | R / R / F / F |
| `test_resource_effect_checker.nano` | Deadline | P / P / F / F |
| `test_result_syntax.nano` | Source | P / P / P / P |
| `test_row_poly.nano` | Deferred prototype | P / P / F / F |
| `test_setenv_shadow.nano` | Host | P / P / P / P |
| `test_split2.nano` | Host | P / P / P / P |
| `test_std_collections.nano` | Host | P / P / P / P |
| `test_std_lib_collections.nano` | Host | P / P / P / P |
| `test_std_math_extended.nano` | Archived boundary | R / R / P / P |
| `test_std_math_extended_full.nano` | Archived boundary | R / R / P / P |
| `test_std_modules_env_process_fs_binary.nano` | Archived boundary | R / R / F / F |
| `test_std_modules_simple.nano` | Host | P / P / P / P |
| `test_std_peg.nano` | Host | P / P / F / F |
| `test_stdlib_arrays.nano` | Source | P / P / F / F |
| `test_stdlib_result.nano` | Source | P / P / P / P |
| `test_stdlib_strings.nano` | Source | P / P / P / P |
| `test_symbol_scoping.nano` | Source | P / P / P / P |
| `test_top_level_constants.nano` | Source | P / P / P / P |
| `test_u8_basic.nano` | Source | P / P / P / P |
| `test_unsafe_basic.nano` | Host | P / P / P / P |
| `test_vector2d.nano` | Source | P / P / P / P |
| `test_vector3d.nano` | Source | P / P / P / P |
| `test_vector4d.nano` | Source | P / P / P / P |
| `unit/test_enums_comprehensive.nano` | Source | P / P / F / F |
| `unit/test_c_backend.nano` | Source | P / P / P / P |
| `unit/test_fstring_comprehensive.nano` | Source | P / P / P / P |
| `unit/test_mac_exec_once_vm.nano` | Host | P / P / F / F |
| `unit/test_map_constructor_contexts.nano` | Source | P / P / P / P |
| `unit/test_launcher_capture.nano` | Host | P / P / F / F |
| `unit/test_match_orpatterns.nano` | Source | P / P / P / P |
| `unit/test_mac_exec_once.nano` | Host | P / P / F / F |
| `unit/test_stdlib_comprehensive.nano` | Source | P / P / P / P |

## My enum arithmetic repair

I reproduce `unsupported local type unknown` through my verified Linux
NanoLang seed at `54e9f0238`. For an inferred local initialized by enum
arithmetic, my checker writes an unknown type into the AST before the
NanoISA emitter reads it. I infer `int` for arithmetic on two enum or
integer operands, matching the C frontend. I keep each operand's own
type. The checker shadow checks all five operators, both mixed operand
orders and a bool refusal.

| Verified Linux NanoISA module | SHA-256 |
| --- | --- |
| Baseline compiler seed | `575ee07034463663651e6d121ad0bf562c99b97cefba059fb0839a742789a87e` |
| Corrected compiler seed | `27cad616409dfc8958e8e1350f50f2fbbce1a0f8f4858d7599ca7bb044b8e8de` |
| Unchanged `tests/unit/test_enums_comprehensive.nano` from corrected seed | `d081e3136953467b1c7cb30004f546bd041f8f35049e155aaabb67c94fac59de` |
| Mixed enum and integer control from corrected seed | `dd3592b5e1034764e5a40b7733c0cd5bfab5747f4a8ced7be2ff3257d8fd6a66` |

The baseline refuses the original whole fixture and preserves prior output
containing a NUL byte. The corrected seed emits both fixture and control.
Each module verifies and runs in NanoVM and in C AOT under Clang ASan and
UBSan with leak detection. Each pair exits zero, matches stdout and has
empty stderr. Both seeds refuse the bool operand at `I64_ADD` verification
and preserve prior output. My 13 native enum methods and 27 runner
controls pass. The full fresh-stage and platform gates remain open.

## My selected MAC process shadows ([#1901](https://github.com/jordanhubbard/nanolang/issues/1901))

I bind `std/process.exec` through its explicit unsafe declaration
`nl_os_system(command: string) -> int`. The C ABI is
`int64_t (const char *)`. My existing `nl_exec_shell` VM and native
adapters invoke `system()` with the caller's environment, working
directory, inherited streams, and process privileges. I retain `-1` on
a `system()` error and the raw POSIX wait status otherwise,
including `1792` for `exit 7` and `15` for a shell terminated by
`SIGTERM`. My capture and child wait APIs return decoded exit codes.

I resolve the seven stateful process and pipe imports for selected shadows
from the owning `std/process` artifact with exact arity, parameter and
result types. The supervised VM child runs the selected dependency and
root shadows in one process, so spawn, wait and pipe operations share the
same child and descriptor tables. My program lowering still refuses
these seven imports. I retain the launcher and complete corpus under
#1081.
