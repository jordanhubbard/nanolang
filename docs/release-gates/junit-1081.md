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
173 passes, 64 compile failures and zero skips. For the resource checker,
the runner's alarm is the only diagnostic I capture. Both invocations report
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

## My paired 237-case receipt

I verify all eight complete JUnit reports at
`9c47ed0ec6846ef193857d6e874344784b226bb5` against the archived order.
Both C routes on each platform pass 226 cases and match 11 expected
refusals. Both fresh stages on each platform pass 219 cases, match the
private-record refusal and report the same 17 unexpected failures. No
route skips a case. The unchanged enum fixture passes on all eight routes.

| Platform | Stage 1 JUnit SHA-256 | Stage 2 JUnit SHA-256 |
| --- | --- | --- |
| Ubuntu 24.04 | `16b8df5d66078e9e910699fec3d32515d6841dcc3fbff2fbaf1f3bef11d8ceb6` | `9f73784698f7815455fe6cb8b9039fcb7e02bb2598438937c54ce724e8fef001` |
| Darwin Xcode 27 | `4ea05d18ee64021968de888cfdfe78cf493760141b2439cd0dddd71010c71325` | `b9f49d9e76bd63319c43da92f8b0bfa9c1a3cd42627bed8226cf54498c060d4e` |

I retain the reports and process logs in my hosted artifacts.
[Linux](https://github.com/jordanhubbard/nanolang/actions/runs/51832158330/artifacts/17868808971) ·
[Darwin](https://github.com/jordanhubbard/nanolang/actions/runs/51832158330/artifacts/17871659556)

## My OPL parser result

Both fresh stages at the paired pin refuse the two original OPL fixtures
with `unsupported local type OplParseResult`. The record contains the
canonical `Json` handle and a nested `OplError` record. I recognize the
Json field by the physical owner of its opaque declaration and use my
existing aggregate transport and Json artifact ABI.

At work base `29d468c16` with my owner check, my verified Linux compiler
seed has SHA-256
`295ff8c9847de187d31cc4be4ff4c4666517044c3bc387586a8f2383f34e27cb`.
It executes the selected shadows and both unchanged fixtures through
NanoVM and normal native publication in the original 120-second compile
and 60-second run budgets. I verify these emitted NanoISA modules.

| Fixture | NanoISA SHA-256 |
| --- | --- |
| `test_opl_cases_runner` | `2859e30a18c43848b1e323ce112aa1cd770013566fa8f1b0f6fd3c2a5e949dd3` |
| `test_opl_compile_golden` | `8b4db62a62fd317e09fa49432b1b241fb9ecba3d6e52f21fc8272a7933993469` |

I pass all eight Json artifact methods through NanoVirt and the compiler
seed where applicable. My focused record test executes with leak-enabled
ASan and UBSan. My unrelated same-name declaration refuses before
replacing an output containing a NUL byte. LeakSanitizer reports the same
allocation counts in both whole OPL fixtures from NanoVirt and my seed.
I track those lifetimes under [#1848](https://github.com/jordanhubbard/nanolang/issues/1848)
and retain full fresh-stage qualification under #1081.

## My StringBuilder native route

At `d2d7eb14a` my verified NanoVirt module for the unchanged
`tests/test_import_aliasing.nano` fails C AOT translation at import 0,
`nl_sb_new`. The fixture has Git blob `879b2833f88fb55ef232ed461d0d099a58295eac`
in both my checkout and the original 869 corpus. I add the nine exact
StringBuilder signatures to my typed artifact adapters. I copy the result of
`nl_sb_to_string` and release the original snapshot through a companion in the
same loaded image. My checked provider retains handle identity and liveness.

My six Builder methods pass through NanoVirt and my verified NanoLang seed
on Linux x86-64. The unchanged aliasing fixture and the checked Builder
fixture verify and execute through NanoVM and Clang C AOT with ASan, UBSan
and leak detection. I also pass the three C-producer methods with GCC for the
generated C and Clang for retained module compilation. Malformed signatures
leave prior C output containing a NUL byte intact. My source controls retain
the copied-provider and wrong-handle-kind refusals. My seed also publishes and
runs the original aliasing executable and both original OPL executables by
the normal native route.

| Linux NanoISA module | SHA-256 |
| --- | --- |
| NanoVirt input to the original `nl_sb_new` translation refusal | `7d4b4ad0a896aad11681950747559581241f4c42903ac1d7f8f0fbce28ae3957` |
| Verified NanoLang seed | `d4d11018055cb43c215abc218633f48b0fbbd0cf70bcd01eb9f1cb6e050db1fc` |
| Original aliasing fixture from that seed | `fd009f721c83ea60bd35f310d6fef5e88ba1e7aaccebc4596bcbb0ab2dbad522` |

My earlier hosted OPL replay at `d2d7eb14a` was cancelled during bootstrap
on Linux and before execution on Darwin. It produced no complete JUnit
report. I keep the full archived selection, original deadlines and platform
qualification open. [Cancelled paired run](https://github.com/jordanhubbard/nanolang/actions/runs/51897686511)

## My integrated baseline before the OPL and Builder repairs

I verify all eight complete reports at
`c9c04419bc8047b31af134bae202f0e511947fa2` on Ubuntu 24.04 and Xcode 27.
Each report retains all 237 archived identities in order with zero skips.
Each C route has 226 passes and 11 verified refusals. Each fresh stage
has 221 passes, the required E009 refusal and the same 15 unexpected
compile failures. I retain the original 120-second compile and 60-second
execution deadlines. I also verify the recorded producer digests, five
bootstrap products and 17 bootstrap logs per host, with 5,400-second
stage and 120-second shadow limits.
[Terminal jobs](https://github.com/jordanhubbard/nanolang/actions/runs/52052169494)

| Platform and route | JUnit SHA-256 |
| --- | --- |
| Ubuntu C native | `06c03cdb7e2e7b33f84e24ed514993726dab62f7d7b1a42e8f1785efc617ddc6` |
| Ubuntu C NanoVM | `69ef4120f9fc7aaffd15987d048cd357355f3ab9f3a73274bf35a497cf7711b0` |
| Ubuntu Stage 1 | `3e548785a320931a54d796af121ab581531e0e024c5100d649d441767c39ce36` |
| Ubuntu Stage 2 | `f9818e2f687618a3b616d6b01891d666e1ee3e613db75780483c0ab771ab4f7b` |
| Darwin C native | `bbaaccc5a735b389070af9ac189c2f6cd3038654b118695c9fad3ae8e4123065` |
| Darwin C NanoVM | `9598f30ba48c098eaa3f8631f56c2dc13a4e762a900967263ba66002fb0fa431` |
| Darwin Stage 1 | `cb671696d5725e1b3beeeeeb0b242a61a996d9ebf546028538f72728e7bf5be6` |
| Darwin Stage 2 | `3b7bac52edf2121470506b373cb1d56aa67c76c72dbac74efbda8af06f6b21e4` |

My [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52052169494/artifacts/17954882399)
has SHA-256 `76b9a93f53268bc7998fb50281e5e36de4cf67345a38c3ad4b965a8bb6f13dfd`.
My [Darwin archive](https://github.com/jordanhubbard/nanolang/actions/runs/52052169494/artifacts/17956421672)
has SHA-256 `18e46be703c48b492404e10eefa75f29e67c73aa798b1c3aa33797910b842100`.

| Failure | Original cases |
| --- | --- |
| Typed adapter refusal for `nl_sb_new` | `test_import_aliasing` |
| Unsupported local type `OplParseResult` | `test_opl_cases_runner`, `test_opl_compile_golden` |
| Unsupported extern lowering | `test_process`, `test_pybridge_full`, `test_pybridge_matplotlib_smoke`, `test_pybridge_smoke`, `test_repl_history`, `test_std_peg`, `test_mac_exec_once_vm`, `test_launcher_capture`, `test_mac_exec_once` |
| Row-record checker diagnostics E0001 and E0010 | `test_row_poly` |
| Unbound artifact call in `std_fs_walkdir_glob_normalize` | `test_std_modules_env_process_fs_binary` |
| 120-second compile deadline | `test_resource_effect_checker` |

The two archives contain the full diagnostics and compiler invocations.
I keep each failure in my replay contract.

## My focused replay after merging main

I merge main at `ae417b17905a0e3ada61bbc42da329e0c20cd57a` into my work
branch. My verified Linux ARM64 compiler seed has SHA-256
`63a25b01e8fd120b46267e18708683cc12a666b97955241949b6e13abf663890`.
I match the three fixtures to my source 869 input hashes. With default shadow
selection, each original fixture passes NanoVM and native publication and
execution with the corpus's 120-second compile and 60-second run limits.

| Original fixture | Verified NanoISA SHA-256 |
| --- | --- |
| `test_import_aliasing` | `cffe0b481d94090dea3e37e760bf7c860ce6d0f0759be0b4c210b349eb4783ae` |
| `test_opl_cases_runner` | `7dcf8a98ca2082b79b7ae2b746d87a54de8cfba046e10924d861b257d4dbf333` |
| `test_opl_compile_golden` | `a26e8bd967fd58326e1e45a5f28157c6f49fc32017c4d80f8e67004d22c60d56` |

My current aliasing fixture and both current OPL fixtures with the #1848
ownership changes also verify and execute in NanoVM and in translated
Clang ASan/UBSan C with leak detection. My six Builder and eight Json
methods pass, including the malformed-signature and unrelated-owner
controls. Both OPL archived fixtures still have their original bytes.
I retain both fresh-stage and complete paired qualification under #1081.

## My hosted replay after the OPL and Builder repairs

I verify my [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52068149021/artifacts/17961147866)
for `7f9da31168a63215829389132a5f89c41d957ab5` at SHA-256
`1443f0db5f98df4873182935591b581f1be9356274fd56a9f31d18b88a94018e`.
I rehash all five bootstrap products, all 17 bootstrap logs and the route
providers. I verify my original 5,400-second bootstrap and 120-second
shadow budgets and my 120-second compile and 60-second run deadlines.
Each report retains all 237 archived identities in order with zero skips.

| Ubuntu route | Passed | Verified refusals | Unexpected failures | JUnit SHA-256 |
| --- | ---: | ---: | ---: | --- |
| C native | 226 | 11 | 0 | `3837e8d83527b4fc7d2e1bd37dd66168315b50c1188a0bcfdadefe2c3c6dda42` |
| C NanoVM | 226 | 11 | 0 | `1fea044c8fec0e5c1aa404d610ca06ec7378c4825786e0689440495ce2ff5727` |
| Stage 1 | 224 | 1 | 12 | `92f92167edfb2444e096e7aca108123abe0b52b121f614cd068c5d48d2849852` |
| Stage 2 | 224 | 1 | 12 | `3e2d8ec9520ab85bca49a8e179e244f717161cb6521b6389404e5997a43f6028` |

Both fresh stages pass my original `test_import_aliasing`,
`test_opl_cases_runner` and `test_opl_compile_golden`. Both match the E009
private-record refusal and retain the nine extern lowering failures, the
row-record checker failure, the unbound filesystem shadow call and the
resource checker compile timeout from my paired baseline. My
[paired run](https://github.com/jordanhubbard/nanolang/actions/runs/52068149021)
was cancelled. I verify the [partial Darwin archive](https://github.com/jordanhubbard/nanolang/actions/runs/52068149021/artifacts/17962816176)
at SHA-256 `2d6a9247199c4236fb9d8904c3981c963b8d77b1f87f45d97e54e11f1ad87bfa`.
Its manifest records the seed and Stage 1, with eight successful bootstrap
commands. The Stage 2 log has no terminal manifest result. The Darwin
corpus step was skipped. Its eight audit XMLs come from historical inputs.

## My resource checker compile trace

My native import scanner used `str_substring` at each byte offset to find
line breaks. My native substring helper scans the source length on each
call. I use `str_split` with a newline delimiter and check that I retain
empty input, empty fields, UTF-8 text, carriage returns and the field after
a final newline.

I compile two local NanoVirt-produced, verified drivers with Clang 21 at
`-O0` for diagnosis. They process the same archived resource checker source
and produce the same 1,302,174-byte merged input. In one measured pair,
import resolution falls from 47.6 to 40.2 seconds. My hosted stages use
`-O1`. I retain the original deadline and require a fresh paired replay
before accepting the resource-checker row.

## My import discovery snapshot

I reuse the import walk's token stream for module metadata, then merge the
bytes from that same read. I keep dependency-first order, explicit root
identity, public inventories, lexical diagnostics, and line mappings. My
verified Linux NanoVirt seed executes the new metadata, import graph, and
merged source shadows.

I sample the unchanged resource CLI with a Clang 21 `-O0` diagnostic
driver built from `e29ac1e98dc7`. During import discovery and merged
lexing, debugger frames show `strlen` inside `nstr_char_at`. I track
the remaining repeated scans under [#1872](https://github.com/jordanhubbard/nanolang/issues/1872).

## My paired replay after import discovery reuse

I rehash the two terminal source 869 archives from run `52081381227` at
`44af185730241acee8bcec956b29b708ffbfdbca`. I check member CRCs, the five
bootstrap product digests per host, all eight current report digests and
their compiler providers. Each report retains the exact ordered 237-case
selection from its archived route and the original 120-second compile and
60-second run limits.

| Host | Source 869 ZIP SHA-256 |
| --- | --- |
| [Ubuntu 24.04](https://github.com/jordanhubbard/nanolang/actions/runs/52081381227/artifacts/17967737654) | `5cd3a5f2898387dbefe5badfc479be162cae096706f859f47cb5a77e5bb98fac` |
| [Darwin, Xcode 27](https://github.com/jordanhubbard/nanolang/actions/runs/52081381227/artifacts/17972005076) | `0bba174504451f78a3dec2186b97acbc057e2478b7686fd3ed6a4e45d2822b4b` |

On each host I record 226 passes and 11 matched refusals per C route.
I record 224 passes, one matched E009 refusal and the same 12 unexpected
failures per fresh stage. All eight reports have zero skips. The latter
failures appear in this order on both hosts and both fresh stages.

1. `test_process`
2. `test_pybridge_full`
3. `test_pybridge_matplotlib_smoke`
4. `test_pybridge_smoke`
5. `test_repl_history`
6. `test_resource_effect_checker`
7. `test_row_poly`
8. `test_std_modules_env_process_fs_binary`
9. `test_std_peg`
10. `test_mac_exec_once_vm`
11. `test_launcher_capture`
12. `test_mac_exec_once`

The filesystem case has the bound-declaration diagnostic already tested
under #1822. I still count it as unexpected in my full replay contract.
The resource checker reaches the 120-second compile deadline on both hosts.
The separately submitted process candidate at `20b395a82bf0` has a
cancelled run. Its Ubuntu ZIP contains the historical audit and an
intermediate bootstrap, with no current corpus XML. [Process candidate run](https://github.com/jordanhubbard/nanolang/actions/runs/52205300516)

I record unexpected failures and skipped cases by ordered JUnit identity in
my route summaries. My XML, command logs and exact refusal checks retain
their existing roles.
My installed-stage corpus still requires the original 120-second compile
and 60-second run limits.

## My paired replay on `d150b01e`

I rehash both Source 869 archives, check their member CRCs, and verify the
five bootstrap products and the recorded compiler providers for all eight
JUnit reports. I compare the ordered identities against each archived route.
All reports retain 237 cases, zero skips and the original 120-second compile
and 60-second run limits.

| Host | Source 869 ZIP SHA-256 |
| --- | --- |
| [Ubuntu 24.04](https://github.com/jordanhubbard/nanolang/actions/runs/52222416792/artifacts/18023683873) | `1d7614a22af3cc063afa652c73ea3334a5304bff9071136780b214883a1eeee6` |
| [Darwin, Xcode 27](https://github.com/jordanhubbard/nanolang/actions/runs/52222416792/artifacts/18025572315) | `10beaf740ae439ef95a4e95d7ece9805dc0061263131c15ac89853df5d88febf` |

Both C routes record 226 passes and 11 verified refusals. Both fresh stages
record 224 passes, one verified refusal and the same 12 unexpected case
identities as my paired replay at `44af18573024`. Both Source 869 acceptance
steps fail. The separate resource CLI steps pass at their extended compile
budget. The resource case reaches the 120-second compile deadline in all
four installed-stage corpus reports. [Hosted run](https://github.com/jordanhubbard/nanolang/actions/runs/52222416792)

## My lexical scope copy

I use `array_slice` to copy the symbol array for a new lexical scope. My
translated compiler uses the existing record-array slice path, which
reserves the destination and copies the occupied range in bulk. My shadow
checks an empty scope, two declarations with the same name, and independent
element replacement and append. My verified Linux NanoVirt seed executes
all 1,332 selected shadows. My seed-derived native compiler passes the
original symbol-scoping and top-level-constant fixtures and rejects a
reference to an exited binding with the same E0011 and prior output as the
baseline compiler.

## My paired replay on 75a6708d5e42

I check both Source 869 ZIP digests and member CRCs from
[run 52612764853](https://github.com/jordanhubbard/nanolang/actions/runs/52612764853).
I rehash all five retained bootstrap products per host, the recorded
compiler providers and all eight JUnit reports. Each report retains the
original 237 ordered case identities, zero skips and the 120-second compile
and 60-second execution limits. I verify 17 bootstrap log digests per host
and all eight passing counterpart reports.

| Host | Source 869 ZIP SHA-256 |
| --- | --- |
| [Ubuntu 24.04](https://github.com/jordanhubbard/nanolang/actions/runs/52612764853/artifacts/18188241646) | `2be49b0ff41ddea0342c5717fa2e2a58c9ea46bd45a9821223c193a4678b0e1e` |
| [Darwin, Xcode 27](https://github.com/jordanhubbard/nanolang/actions/runs/52612764853/artifacts/18193220569) | `0940b3c8e223e54aad1de863a843167a243c949cd03e712bf04236ba44d85670` |

Each C route has 226 passes and 11 verified refusals. Each fresh stage has
224 passes, one verified refusal and the same 12 unexpected failures in the
same order as my replay at `44af18573024`. Both corpus steps fail.
The resource CLI passes its separate gate at the extended budget and
reaches the original compile deadline in each of the four stage reports.

## My resource value type lookups

My ownership checker resolves a field receiver once before checking record
and union fields. It resolves a module-bound function spelling once before
scanning declarations. My Linux NanoVirt seed executes 1,332 shadows.
The resource value type shadow checks a union payload, a nested record
field, an absent field, a bound function alias and its unbound spelling.

My original resource checker fixture and its three companion inputs match
Source 869. Both C routes compile it within 120 seconds and pass its four
CLI cases within the 60-second execution budget. I observe statuses
`2/0/1/2`, including the original live-resource diagnostic for the
ownership refusal.

My seed-derived Clang 21 compiler emits a verified module for the valid
ownership fixture. NanoVM returns 7. The compiler refuses the unconsumed
resource fixture with E0036 and preserves that module byte for byte.
Both the previous and corrected seed-derived Clang 21 `-O0` diagnostic
drivers reach the 120-second deadline on the original CLI source and
preserve prior output. Their last progress line precedes a combined
checking and emission call. In a separate debugger run I sample both
NSType checking and NanoISA emission in the corrected driver. I still
require passing installed stages at the corpus deadline.
[Paired replay of my compiler change](https://github.com/jordanhubbard/nanolang/actions/runs/52643128042)

## My paired replay on e35c40772d82

I verify both archive digests and member CRCs, all five bootstrap products
and 17 bootstrap logs on each host, and each route's compiler provider.
I rehash the eight corpus reports and eight passing refusal counterparts.
Every corpus report matches its archived 237-case order, has zero skips and
uses the original 120-second compile and 60-second execution limits.

| Host | Source 869 ZIP SHA-256 |
| --- | --- |
| [Ubuntu 24.04](https://github.com/jordanhubbard/nanolang/actions/runs/52643128042/artifacts/18198988464) | `ff9832b37298d4527a55f250f6c21fa4917d1e03af0ec506c84d7348e0ed3a51` |
| [Darwin, Xcode 27](https://github.com/jordanhubbard/nanolang/actions/runs/52643128042/artifacts/18205236565) | `ba2cb6c2af15892ee0319fc7c46118485127b0768621f618213f0f22ec4ffa90` |

Each C route has 226 passes and 11 verified refusals. Each fresh stage has
224 passes, one verified refusal and the same 12 unexpected failures as
the preceding paired replay. Both corpus steps fail. The resource CLI
again reaches the 120-second limit in all four stage reports and passes
the separate extended-budget gate. [Paired workflow](https://github.com/jordanhubbard/nanolang/actions/runs/52643128042)

I also verify that both original `test_process` and `test_row_poly` pass
on all four routes in the independent #1878 candidate at `49e06a448467`.
Its Ubuntu archive matches SHA-256
`5c4a6cbcc3255bb30577276ac95acac142da59c9087fe24a1133085479041c8a`.
All four reports retain the original order, deadlines and zero skips.
Each fresh stage has 223 passes and 14 failures, including the verified
private-record refusal. The Darwin job was cancelled. I require both
fixtures to pass on the integrated candidate on both hosts.
[Ubuntu candidate archive](https://github.com/jordanhubbard/nanolang/actions/runs/52211699483/artifacts/18019795149)

## My lexical binding and builtin lookup checks

I resolve the module spelling first. If it equals the requested spelling,
I can return it without an extra lexical symbol scan. When the spellings
differ, I still let the most recent non-function binding keep its local
name. My shadows check renamed declarations, unbound names and duplicate
lexical names. I remove empty print calls from lexical and builtin
lookups. My native translation had emitted both `fputs` and `fflush` for
each of those calls.

I verify my Linux NanoVirt seed and run 1,333 shadows. My seed-derived
Clang 21 native compiler publishes verified NanoISA for the unchanged
symbol-scoping and top-level-constant fixtures. It executes the valid
ownership control in NanoVM, refuses the unconsumed resource with E0036,
and preserves the prior verified module. Both C routes pass the four
original Source 869 resource CLI cases at 120/60 seconds with statuses
`2/0/1/2` and the original ownership diagnostic.
I also reproduce E0011 for a reference to an exited lexical binding and
retain the prior verified module. My full Clang 21 build passes with the
hosted shadow allowance of 120 seconds. Its first run reaches the local
10-second shadow deadline, which I retain in my workspace build log.

My seed-derived `-O0` driver reaches the 120-second compile limit on
the archived resource CLI when emitting both NanoISA and a native
executable. Both runs preserve the previous output. I keep the original
corpus limit and require passing installed-stage reports under #1065
and #1081.

## My Ubuntu replay on 0e5c57926f7b

I match the original job metadata and raw log digest again. The complete
34,925-byte JUnit step and all 64 ordered failure records match my archive.
I recover the same exit status 2 and successful GitHub job conclusion.

I verify the Ubuntu archive SHA-256
`3b4c66e0aafc5dbc889bbf090b34a778a19adfb2f8433d339636d25cd1e80be5`,
member CRCs, the five bootstrap products, and all 17 bootstrap log digests.
I match the provider hashes, report hashes, exact order and zero skips for
all four 237-case reports. Each C route reports 226 passes and 11 verified
refusals. Each fresh stage reports 224 passes, one verified refusal and the
same 12 unexpected failures as at `e35c40772d82`. All four refusal
counterpart reports pass. Both fresh stages reach the original 120-second
compile limit on the resource checker. The Ubuntu corpus step fails.
[Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52678134961/artifacts/18213718935)

## My process-capture repair

I carry the #1878 source and C AOT process-capture repair into my current
compiler. I bind exact `process_run` and `nl_os_process_run` declarations to
the existing `vm_process_run` import. My native adapter copies the owned
result into a NanoISA string array and releases the provider result.

On Linux x86-64 I execute and verify my 1,333 compiler shadows. My verified
compiler seed has SHA-256
`70596891c76269c1fe46d203105b03427df2ff4330e65db96ad96058bd3e0361`.
My unchanged `tests/test_process.nano` matches Source 869 blob
`eba86c5a9b8fa032832004772ca9758c7ece4bf3`. I pass its selected shadows and
original program in NanoVM, Clang ASan/UBSan native execution and my driver's
native publication path. My positive control checks `7`, `out` and `err`
through both declarations. My wrong result type reaches the host ABI refusal
and preserves the prior verified module. I keep the original 120-second
compile and 60-second run limits for the positive and refusal controls.

Both original MAC fixtures advance to the `std/process.exec` dependency
shadow and refuse `nl_os_system`. Both preserve prior verified output. I
keep the selected shadows and track the next refusal under [#1901](https://github.com/jordanhubbard/nanolang/issues/1901).
I require the complete paired installed-stage replay under #1081.

## My paired replay on d2dea9978841

I match the historical job log hash, the complete 34,925-byte JUnit step
and its 64 diagnostic records. Both test steps and the job conclude
success. The JUnit command exits 2 with 173 passes, 64 failures and zero
skips. I keep the historical driver and selection details above.

I match both ZIP digests, all five bootstrap products and 17 bootstrap
log digests on each host, the compiler provider digests, all eight
JUnit report digests and all eight passing refusal counterpart reports.

| Host | Source 869 ZIP SHA-256 |
| --- | --- |
| [Ubuntu 24.04](https://github.com/jordanhubbard/nanolang/actions/runs/52689912875/artifacts/18217263813) | `376c03abd651261dbbed6a06865bf3e02c6177e4818d5d9cf5c0f8d01ebdaf1f` |
| [Darwin, Xcode 27](https://github.com/jordanhubbard/nanolang/actions/runs/52689912875/artifacts/18218932972) | `5fe90d78e66c768275736ae7c6063441f1b1dc91e7048d777f1655a68e1f8e1e` |

My original `test_process` passes on all four routes on both hosts.
Every replay retains 237 ordered identities with zero skips and the
120-second compile and 60-second run limits. Each C route has 226
passes and 11 verified refusals. Each fresh stage has 225 passes, the
verified E009 refusal and the same 11 unexpected failures. Both corpus
steps fail. The resource CLI reaches its original compile limit in
the corpus and passes the extended-budget gate on both hosts.
[Paired replay](https://github.com/jordanhubbard/nanolang/actions/runs/52689912875)

## My integrated row and MAC checks

I carry my row projection and contextual spread repair from
[#1878](https://github.com/jordanhubbard/nanolang/commit/49e06a448467).
I retain the caller's declared field types and project fields by name.
My unchanged `tests/test_row_poly.nano` passes its selected shadows,
NanoVM verification and execution, and native publication and
execution. A wrong row field refuses with E0010 and a wrong inherited
spread field refuses with E0001. Both preserve the prior verified
module.

I carry the [#1901 process-shadow repair](https://github.com/jordanhubbard/nanolang/commit/eb59987baaaf)
over my existing capture adapter. My `nl_os_system` binding keeps raw
POSIX wait status. My selected `std/process` shadows bind the seven
stateful process and pipe calls to their declaring provider. I verify
both unchanged MAC fixtures with their original dependency and root
shadows, native and NanoVM execution, raw shell statuses, and capture
through sanitized native C AOT. Inexact declarations, a forged
provider and stateful application lowering refuse while preserving
previous verified output.

My seed runs 1,339 shadows on Linux arm64. I keep the original
120-second fixture compile and 60-second execution deadlines and
require fresh Stage 1 and Stage 2 reports on both hosted platforms.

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

## My paired replay on c7a9a09051f0

I match the historical raw job log hash and retain the complete
34,925-byte JUnit step with 64 named failure records. The original job
and both test steps conclude successfully. The JUnit command exits 2
with 173 passes, 64 compile failures and zero skips.

I match both ZIP digests and member CRCs. I rehash five bootstrap
products and 17 successful bootstrap logs per host, the compiler
providers, all eight corpus reports and all eight passing refusal
counterpart reports. The unchanged row fixture and both original MAC
fixtures pass on all eight routes. Both focused MAC steps also pass,
including NanoVM verification, native execution and the prior-output
refusal controls.

| Host | Source 869 ZIP SHA-256 |
| --- | --- |
| [Ubuntu 24.04](https://github.com/jordanhubbard/nanolang/actions/runs/52712124049/artifacts/18227424825) | `0a04f0d4a409946f33521d87570f47462e0d24a57430cc0655d3ece24cfc86ec` |
| [Darwin, Xcode 27](https://github.com/jordanhubbard/nanolang/actions/runs/52712124049/artifacts/18230276475) | `e0be73d2da23802d60ac1faada85f05db92eeb694015b0ffeaca0b3e2e8a3051` |

All eight corpus reports retain the 237 archived case identities in
order, zero skips and the original 120-second compile and 60-second
run limits. Each C route records 226 passes and 11 verified refusals.
Each fresh stage records 228 passes, one verified private-record
refusal and the same eight unexpected failures.

| Case | First reported failure |
| --- | --- |
| `test_pybridge_full` | Unsupported extern `nl_pybridge_init` |
| `test_pybridge_matplotlib_smoke` | Unsupported extern `mpl_init` |
| `test_pybridge_smoke` | Unsupported extern `nl_pybridge_init` |
| `test_repl_history` | Unsupported extern `rl_stifle_history_wrapper` |
| `test_resource_effect_checker` | Compile deadline |
| `test_std_modules_env_process_fs_binary` | Bound artifact declaration required in `std_fs_walkdir_glob_normalize` |
| `test_std_peg` | Unsupported extern `nl_peg_match` in `peg_literal_sequence` |
| `test_launcher_capture` | Unsupported extern `nl_os_process_spawn` |

Both corpus steps fail. My resource CLI passes the separate gate with
its extended compile budget and reaches its original compile deadline
in the corpus. [Paired run](https://github.com/jordanhubbard/nanolang/actions/runs/52712124049)

## My readline history route

I bind `rl_read_history_wrapper`, `rl_write_history_wrapper` and
`rl_stifle_history_wrapper` to their exact signatures in the declaring
readline artifact. I bind the six additional non-interactive operations
called by my readline dependency shadows during selected shadow lowering.
My application emitter refuses a call that requires one of those
shadow-only bindings.

On Linux x86-64 my verified compiler seed runs 1,340 shadows and has
SHA-256 `bbf910b605dc59fa166c25ffb1f18055947bfbdc8d9af68dd2eb37b2d1fb0ffe`.
I compile and execute the unchanged Source 869 history fixture through
NanoVM and native publication within 120 and 60 seconds, respectively.
I verify the readline dependency shadows and all five fixture shadows
on both routes. My file round trip keeps the newest of two entries
after stifling history to one entry. I also run that round trip through
Clang ASan/UBSan C AOT with the same provider.

My lookalike provider, inexact result, wrong operand and unsupported
calls refuse while preserving verified NanoISA output. I keep the
existing C-route archival refusal and counterpart checks. I require the
fresh Linux and Darwin stages and the full corpus replay under #1081.

My paired readline run at `95e3645624d3` was cancelled. Ubuntu built
both stages and passed the focused original readline fixture and refusal
controls. Darwin started no steps. Ubuntu's corpus step was in progress
at cancellation and neither platform published a Source 869 archive.
[Cancelled run](https://github.com/jordanhubbard/nanolang/actions/runs/52763219627)

## My PEG provider route

Both fresh stages on both hosts at `c7a9a09051f0` refuse
`nl_peg_match` in the original `peg_literal_sequence` shadow.
I bind the four exact PEG declarations to the canonical `NlPeg` owner.
My native adapter copies capture strings before releasing the owned
array through the provider's versioned companion.

My Linux x86-64 seed runs 1,340 shadows and passes all three unchanged
Source 869 PEG shadows through NanoVM and native publication. The fixture
blob is `65a9340a301334c65fd7ce4452e52b20246cb9b4`. My application
control checks a bad pattern, an empty result on a miss, and a capture
that survives freeing the parser. The same control passes NanoVM,
native publication and Clang ASan/UBSan C AOT. My C provider tests
exercise allocation failures and refusal to release a non-provider
array. A lookalike PEG provider and a wrong result type refuse before
replacing a previously verified module.

I require both fresh stages and the full Source 869 reports on Linux and
Darwin at the original 120-second compile and 60-second run limits.

## My Ubuntu replay on 0189c4cdb8f0

I verify my Ubuntu 24.04 Source 869 archive at
`0189c4cdb8f028f3e58a36edc349be8ebc8a5761`. Its SHA-256 is
`f7151ad5c33cdb07e0751d40f7ed869534332f1f562af6e79bd59a9d804060a1`.
I verify all five bootstrap product digests, 17 bootstrap step logs,
four ordered 237-case reports and four refusal counterpart reports.
All routes retain zero skips and the 120-second compile and 60-second
run limits. [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52772821474/artifacts/18254776140)

Both C routes record 226 passes and 11 verified refusals. Both fresh
stages record 230 passes, one verified private-record refusal and six
unexpected failures. The original readline and PEG cases and their
focused controls pass both fresh stages. I still reach the resource
checker compile deadline and refuse the launcher, all three Python
bridge cases and the original filesystem fixture. The corpus step
fails. My separate resource CLI replay passes at the extended
1,800-second compile limit. [Ubuntu job](https://github.com/jordanhubbard/nanolang/actions/runs/52772821474/job/163341689664)

My Darwin job is cancelled before its first step and has no archive
for this revision. [Darwin job](https://github.com/jordanhubbard/nanolang/actions/runs/52772821474/job/163341690047)

## My launcher process route

I reproduce the application refusal `unsupported extern result or symbol
nl_os_process_spawn` with my verified Linux x86-64 seed before the
repair. I bind spawn, poll and reap from their canonical std/process
declarations and translate those three scalar signatures through my
existing typed C AOT artifact adapter. My pipe, descriptor and process
group operations retain their selected-shadow contracts.

I replay the exact Source 869 launcher fixture, SHA-256
`2b8d2a5a2cc138d2c4d4c42b466d4bbe59ac67379622de823be10e2bf5d19280`.
My Clang 18 Linux x86-64 seed passes 1,340 compiler shadows. The launcher
passes its 67 selected dependency and root shadows, VM verification and
execution, and native execution. My separate Clang ASan/UBSan C AOT
run with leak detection emits the same `launcher capture OK` line as
NanoVM and leaves stderr empty. Both C seed routes pass the archived
fixture. My lookalike provider, inexact result and application call to a
shadow-only descriptor operation refuse and preserve runnable prior
output. I require the paired fresh stages and complete corpus replay.

## My Ubuntu replay on 36f75279

I verify the Ubuntu 24.04 Source 869 archive at
`36f75279ccfe8a5084eb8bc60959b7480e7b7fd2` against SHA-256
`4dc24cc6f55c14006b2332728b32e29bdc71b07598482637d253c81a268002b9`.
I rehash the four reports and their compiler products, check the four
refusal counterparts, and match all 237 ordered case identities and
the original 120-second compile and 60-second run deadlines. No case
is skipped. [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52795179623/artifacts/18264580696)

Both C routes retain 226 passes and 11 verified refusals. Both fresh
stages improve to 231 passes, one verified private-record refusal,
and five unexpected failures. All four routes pass the original
launcher. The focused launcher, readline and PEG checks pass both
fresh stages. The corpus step fails on three Python bridge cases,
the original filesystem case and the resource checker deadline.
[Ubuntu job](https://github.com/jordanhubbard/nanolang/actions/runs/52795179623/job/163418335257)

## My legacy filesystem and Result calls

My baseline source driver refuses the unqualified builtin `path_join`
in the original Source 869 filesystem shadow. I lower that builtin
with string instructions and preserve the declaring provider for
explicitly bound filesystem calls. My path control evaluates each
argument once, in source order, and checks empty and slash-terminated
paths.

I type the two Result predicates and infer `result_unwrap` from the
declared `Ok.value` field of the concrete instance. I project that
field only after checking the variant tag. My controls refuse a
non-Result input and keep the previous NanoISA output runnable. I
exercise `Ok` and an `Err` trap in NanoVM and Clang ASan/UBSan C AOT.

My Linux x86-64 seed runs 1,346 compiler shadows and verifies in
NanoVM. It exercises the selected dependency and root shadows of the
exact Source 869 filesystem input, SHA-256
`8554bea37da33a70c9caa108e25926364fcb134737c048e5f9905605f6ceaad9`,
and the unchanged self-host integration fixture. Both verified
modules and both published native programs exit zero. I retain the
two C seed refusals for the archived filesystem input and require
passing fresh-stage results on Linux and Darwin.

## My Ubuntu replay on 88ab6c44

I verify five bootstrap products, 17 bootstrap logs, four ordered
237-case reports and four passing refusal counterpart reports at
`88ab6c44ec23`. Each C route records 226 passes and 11 verified
refusals. Both fresh stages pass the original filesystem fixture and
record 232 passes, one verified refusal and four unexpected failures.
I keep the original 120/60-second deadlines and zero skips. The three
Python bridge cases and my resource checker remain unexpected failures
in this archive. Darwin was queued when I verified the Ubuntu archive.

My ZIP SHA-256 is
`3a694e880656b4e751011457deb978e10e9f2e8bc29cf31946056a6c27399cd3`.
[Ubuntu Source 869 archive](https://github.com/jordanhubbard/nanolang/actions/runs/52807740127/artifacts/18268855729)

## My Python bridge smoke and full fixtures

I bind ten exact extern signatures to my declaring Python bridge
provider. I start the helper through the bound provider in place of
checking a workspace-relative shared library filename. My VM and
native translator snapshot each owned response before calling its
provider's release function.

My Linux x86-64 compiler seed runs 1,347 shadows and verifies in NanoVM
at SHA-256 `73ad32d86ab2de82b7dc052510d2b3c52dc8010356b1a86b8675309723d9f46f`.
Both unchanged fixtures execute through both C seed routes, my verified
NanoVM route and my native publication route. I check live requests
during the source shadows and application execution because the legacy
fixtures can return early if initialization fails. My independent
control reads the saved square-root and pi results after shutdown.
A wrong provider or inexact declaration refuses and preserves a
runnable module. Clang ASan/UBSan C AOT also runs the original full
fixture with leak detection and a live helper.

I require fresh Linux and Darwin reports for this change. My
Matplotlib adapter and the resource checker deadline stay open under
#1081.

## My Ubuntu replay on 9e912357d001

I verify the [Source 869 archive](https://github.com/jordanhubbard/nanolang/actions/runs/52817564222/artifacts/18272491369)
against SHA-256 `92ca4cf702a5fe05ee1a18d2a78ccf7e7e257e6c87f8b5de5a2f956a1441a243`.
I rehash five bootstrap products and 17 bootstrap logs. My four
reports retain 237 ordered cases each, zero skips and the original
120-second compile and 60-second execution deadlines. Both C routes
pass 226 cases and match 11 refusals. Both fresh stages pass 234
cases and match one refusal. My original Python bridge smoke and full
cases and their live-helper controls pass on both fresh stages. My
Matplotlib case still refuses `mpl_init` during lowering. My resource
checker reaches the compile deadline on both installed routes.

## My Matplotlib adapter through the Python bridge

I keep the original Matplotlib fixture at SHA-256
`1a67c5d15814831e0d2241c9ea543125277dfb555a2d4e25ee94ea394c74f840`.
I implement its existing three entry points through the declaring
Python provider, which owns helper state and response storage. I bind
only the fixed render operation and require its exact signature.
NanoVM and native translation copy its reply before invoking the
provider's release function.

My focused gate checks for a render request during the selected
shadows, validates decoded PNG signatures at execution, and reads
the inline reply after helper shutdown. I also refuse a declaration
outside the provider and verify that the previous module remains runnable.
My verified Linux seed passes all four Python bridge methods through
NanoVM and native publication. My Clang ASan/UBSan native run of the
original fixture passes with leak detection and a live helper.

## My Ubuntu replay on 0f75bc6b6f46

I verify the [Ubuntu Source 869 archive](https://github.com/jordanhubbard/nanolang/actions/runs/52828565992/artifacts/18274984487)
with SHA-256 `88e2b9c8145f52f4ee62c1b3328da3d79387c797e3597ac2e906c94d266ea8ee`.
I verify its five bootstrap products, 17 bootstrap log digests and four
passing counterpart reports. Each original report retains 237 ordered cases,
zero skips and the 120-second compile and 60-second execution limits.

| Route | Passes | Verified refusals | Unexpected failures |
| --- | ---: | ---: | ---: |
| C native seed | 226 | 11 | 0 |
| C VM seed | 226 | 11 | 0 |
| Stage 1 | 235 | 1 | 1 |
| Stage 2 | 235 | 1 | 1 |

Both stages pass the original Matplotlib fixture. The remaining unexpected
failure, `test_resource_effect_checker`, reaches the compile deadline on
both stages. [The Darwin job](https://github.com/jordanhubbard/nanolang/actions/runs/52828565992/job/163532149085)
is cancelled before starting its first step.

## My native frame snapshots

I append each live frame reference at a safepoint. I deduplicate exact
`(storage kind, pointer)` identities when the collector walks those frames.
The closure value remains reachable through its caller's operand slot.
My sanitized root-scaling control checks that aliased frame entries require
zero identity probes before collection. It also checks that the collector
keeps reachable values and reclaims them when I drop those roots.

I run the archived Ubuntu Stage 2 binary locally with its missing hosted
library paths redirected to locally built providers. It reaches the
120-second limit in parsing. In a separate exploratory run, a Clang
`-O0` seed-derived prototype with append-only frame snapshots reaches
NSType checking within 120 seconds but still reaches the deadline.
The concurrently running baseline is killed. That pair gives no
matched end-to-end timing. I retain the original deadlines and keep
qualification of both installed stages open.

## My frame-local root checks

At `e5c3dfcb9719`, I verify the [interrupted Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52853687675/artifacts/18284676936)
against the Actions digest and check the five completed bootstrap step
log hashes. Ubuntu stops during Stage 1 native compilation and retains
the verified Stage 1 NanoISA module, four original 237-case inventories
and 240 input hashes. It produces zero fresh corpus reports. The paired
Darwin job runs zero steps.

I translate the same verified Stage 1 module before and after registering
local addresses once per invocation. My generated C falls from 22,031,015
to 11,315,065 bytes. At each safepoint I still save live operand slots.
At collection I read current local values through their declared C
storage types and trace the closure environment. My sanitizer controls
check a reassigned string after collection, mutable caller roots, nested
calls, tail calls and reclamation under allocation churn.

My local Clang 18 `-O0` baseline with rebuilt host libraries reaches
NSType checking and the 120-second compile deadline for the unchanged
resource checker. I retain the four original CLI assertions and require
completed Linux and Darwin reports at the original 120/60-second limits.

## My Ubuntu replay on `7651a6a18e5e`

I match the original Linux x64 terminal metadata, raw log and complete
34,925-byte JUnit step with all 64 named failures and diagnostics. Both
commands invoked the installed Stage 2 driver at `./bin/nanoc`. The
blocking language selection passed 19 of 19. JUnit exited 2 with 173
passes, 64 compile failures and zero skips. GitHub recorded success for
both steps and the job. [Original terminal job](https://github.com/jordanhubbard/nanolang/actions/runs/42397278342/job/128477711690)

I verify the Ubuntu archive SHA-256
`4f0460d438c2ea9234690fc3d569c9c5919f9f8945db38941c9e51551687ee2f`,
five bootstrap products and all 17 successful bootstrap logs. My Stage 1
and Stage 2 NanoISA modules match byte for byte. The archive preserves
the 240 input hashes, four full JUnit reports and four passing refusal
counterpart reports. Every full report has the same 237 ordered cases,
zero skips and the original 120-second compile and 60-second run limits.
Both C routes have 226 passes and 11 verified refusals. Each installed
stage has 235 passes, one verified refusal and one unexpected compile
timeout in `test_resource_effect_checker`. The Darwin job was cancelled
before its first step. [Paired run](https://github.com/jordanhubbard/nanolang/actions/runs/52863044355) · [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52863044355/artifacts/18291140223)

My later focused Linux resource step passes all four CLI assertions
through all four routes with a separate 1,800-second compile limit. My
full corpus still requires the checker to compile within 120 seconds.
I carry main's #1715 indexed global bindings and import-prefix parser
alongside my diagnostic capture, row and record spread checks, and
legacy Result helpers. I require passing full reports at the original
deadlines on Linux and Darwin.

## My local resource and C-interpreter replay after merging main

I build and verify a new NanoISA seed on Linux ARM64 after integrating
`533655cdd33c`. My seed executes the byte-identical archived row fixture
and the archived filesystem fixture through NanoVM. I translate the
seed to native C with Clang `-O0`. That compiler builds the original
resource checker at its archived path within 120 seconds and passes all
four CLI assertions at the 60-second limit. The accepted and refused
ownership inputs retain their archived bytes and the refusal retains
its exact diagnostic.

My prior Ubuntu grouped-match component archive records failing
`split_lines` and `bind_header_lines` shadows in the C producer. I
reproduce the string split failure in a small C-seed shadow and restore
my managed segment, empty-delimiter byte and tail lifetimes from the
[#1269 contract](https://github.com/jordanhubbard/nanolang/issues/1269).
My corrected C seed builds `bin/nanoc_match_or_source` with the original
compiler shadows. My evaluator suite and all nine historical lifetime
cases pass, including a replay with Clang ASan/UBSan on the evaluator
and leak detection enabled. My paired replay still requires both
installed stages and all four corpus reports per host.
[Prior grouped-match logs](https://github.com/jordanhubbard/nanolang/actions/runs/52863044355/artifacts/18290801361)

## My paired replay on `68edf9cd70a3`

I verify both [Source 869 archives](https://github.com/jordanhubbard/nanolang/actions/runs/52881416844)
against their Actions digests. I rehash five bootstrap products and 17
successful bootstrap logs per host. Each host has byte-identical Stage 1
and Stage 2 NanoISA modules. I verify all 240 archived input hashes and
all 237 ordered identities in each full report at the original 120-second
compile and 60-second execution limits. All eight full reports have zero
skips. All eight current refusal counterpart reports pass.

| Host | Route | Passes | Verified refusals | Unexpected failures |
| --- | --- | ---: | ---: | ---: |
| Ubuntu x64 | C native seed | 226 | 11 | 0 |
| Ubuntu x64 | C VM seed | 226 | 11 | 0 |
| Ubuntu x64 | Stage 1 | 235 | 1 | 1 |
| Ubuntu x64 | Stage 2 | 235 | 1 | 1 |
| Darwin ARM64 | C native seed | 226 | 11 | 0 |
| Darwin ARM64 | C VM seed | 226 | 11 | 0 |
| Darwin ARM64 | Stage 1 | 235 | 1 | 1 |
| Darwin ARM64 | Stage 2 | 236 | 1 | 0 |

The three unexpected failures are all `test_resource_effect_checker`.
Each compile returns 124. Its full log shows the harness reaching the
`main` shadow and the command reaching its deadline. Each failing route
retains a staged `program.c`. My Darwin Stage 2
report records 109.719 seconds for the case and retains all four CLI
results, including the exact ownership refusal. I track the remaining
compile deadline under #1065 and require passing full reports on both
hosts.

- [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52881416844/artifacts/18296983264) SHA-256 `1abd9a2696e55ed08ec1b846da21e3c89b901e57b1521d378bfa050426518b6c`
- [Darwin archive](https://github.com/jordanhubbard/nanolang/actions/runs/52881416844/artifacts/18298784312) SHA-256 `17e9ee8a4cb904647d2248b4efd30d9c2389ac667489fd5db7142485f5914976`

## My native shape conversion timing

I profile native translation of the verified Ubuntu Stage 1 NanoISA
module on Linux ARM64. Checks for already visited shape pairs account
for 52% of sampled CPU time. I index visited pairs by source node
within each conversion walk and keep the queue's traversal order and
the three conversion modes in the pair comparison.

With Clang on the same host, elapsed translation time for that module
falls from 19.96 to 7.61 seconds. Both translators emit identical C
with SHA-256
`f755a9c32a93d354ece397e8670fdaf21f66c8dd393c8b8287b5f0ada04dbfd6`.
I pass all 3,334 shape checks with and without ASan and UBSan.

My local seed-derived compiler emits byte-identical NanoISA for the
unchanged resource checker across both runs. Its native translator
takes 10.64 seconds before the change and 4.70 seconds after it.
The complete local compiles take 82.55 and 71.57 seconds. Both pass
the four original CLI assertions at 120/60 seconds, with statuses
`2/0/1/2` and the exact ownership diagnostic.
I qualify the installed products separately at the original deadlines.

## My paired replay on `94eb24fe30b0`

I verify each Actions archive digest, five bootstrap products and 17
successful bootstrap logs per host. Each host's Stage 1 and Stage 2
NanoISA modules match byte for byte. I rehash all 240 archived inputs and
check the 237 ordered identities, zero skips and the original 120-second
compile and 60-second execution limits in each of the eight full reports.
All eight refusal counterpart reports meet their contract.

| Host | Route | Passes | Verified refusals | Unexpected failures |
| --- | --- | ---: | ---: | ---: |
| Ubuntu x64 | C native seed | 226 | 11 | 0 |
| Ubuntu x64 | C VM seed | 226 | 11 | 0 |
| Ubuntu x64 | Stage 1 | 235 | 1 | 1 |
| Ubuntu x64 | Stage 2 | 235 | 1 | 1 |
| Darwin ARM64 | C native seed | 226 | 11 | 0 |
| Darwin ARM64 | C VM seed | 226 | 11 | 0 |
| Darwin ARM64 | Stage 1 | 235 | 1 | 1 |
| Darwin ARM64 | Stage 2 | 235 | 1 | 1 |

My four unexpected failures are all `test_resource_effect_checker`.
Each compile exits 124 after the harness reaches the `main` shadow and
retains its staged C. Stages 1 and 2 retain identical C on each host.
The Ubuntu C also matches the C from my earlier Linux ARM64 diagnostic
byte for byte. My separate focused resource step passes on both hosts
with its 1,800-second compile limit. On Ubuntu the focused Stage 1 and
Stage 2 cases take 156.036 and 151.826 seconds including execution. I
keep the 120-second failures open under #1065.

- [Ubuntu archive](https://github.com/jordanhubbard/nanolang/actions/runs/52891742689/artifacts/18301409366) SHA-256 `ace3318d30736e5f49c0e71578b8075df565dc978670efea23dacef4939221c3`
- [Darwin archive](https://github.com/jordanhubbard/nanolang/actions/runs/52891742689/artifacts/18304340190) SHA-256 `bad03d2530635ebf1d4a7df7e071aef48b8827bfcc8298ea7dfbc43be3233707`

I retranslate the Ubuntu Stage 1 module on Linux ARM64 and bind the
generated compiler to local host libraries. Under the original
deadlines it compiles the archived checker in 70.789 seconds and passes
all four CLI assertions, including the ownership refusal. My local
trace measures 0.537 seconds in the shadow VM, 5.011 in native
translation and 19.520 in Clang. I still require hosted measurements and
passing reports on the original platform products.

My supplemental gates expose two C checker regressions. I lose the
element type of the inline int and float array negations in #1838 and
of the extracted Result array in the original std/binary fixture.
My record-equality check then rejects scalar comparisons. I recover
the array type from the negated operand and the complete payload type
from the existing Result contract. My Linux C-seed array, original
record-variant and binary tests, C typechecker and record-equality
refusals pass with the original assertions.
[Ubuntu supplemental archive](https://github.com/jordanhubbard/nanolang/actions/runs/52891742689/artifacts/18303879255)

## My Ubuntu replay on `ec96b2d0eb32`

I verify the Source 869 archive against its Actions digest and ZIP member
checksums. I rehash five bootstrap products, 17 successful bootstrap logs
and all 240 original inputs. The installed Stage 1 and Stage 2 NanoISA
modules match byte for byte. Each full report preserves all 237 ordered
cases at the original 120-second compile and 60-second execution limits.
I verify the exact refusals and all four counterpart reports.

| Route | Passes | Verified refusals | Unexpected failures | Skips |
| --- | ---: | ---: | ---: | ---: |
| C native seed | 226 | 11 | 0 | 0 |
| C VM seed | 226 | 11 | 0 | 0 |
| Stage 1 | 236 | 1 | 0 | 0 |
| Stage 2 | 236 | 1 | 0 | 0 |

Both installed stages pass the original resource checker CLI at the
corpus deadlines. The full cases take 105.397 and 103.984 seconds,
including execution. Each records statuses `2/0/1/2` and the exact
ownership diagnostic. I require the Darwin archive from the same run.

My separate grouped-match and match component steps both reach the
10-second shadow deadline while building the standalone C-seed-produced
source driver. The traced build stops after entering
`service_wire_serialize`. The eight focused grouped-match methods pass
on the C seed and each installed stage. The original grouped-match
fixture passes on all four full-corpus routes. I track the standalone
build under #1123 and #1065. My local Linux ARM64 build completes all
1,363 dependency and root shadows within the default ten-second
deadline. The traced shadow bodies total 6.553 seconds.

- [Ubuntu Source 869 archive](https://github.com/jordanhubbard/nanolang/actions/runs/52905843310/artifacts/18307433523) SHA-256 `1116ccd75eda59f419febe376882d0ad55858a985c8ae0aa3b925b316b12a57c`
- [Ubuntu grouped-match archive](https://github.com/jordanhubbard/nanolang/actions/runs/52905843310/artifacts/18306434334) SHA-256 `d73764da3e9f045abcddf82f5084702e8323c22008085e594a346dbbda47634d`
