# My source 869 acceptance contract

I retain all 237 ordered cases from `869f11634fea9a618416a3173e92d36e3a59aad2`.
My [four archived reports](https://github.com/jordanhubbard/nanolang/tree/dbc82d6b814ad6200ab07d2da6778766633ad05d/docs/evidence/fresh-source-contracts-20261109/869-routes)
record 237 passes on each C-seed route and 215 passes on each historical
stage. My historical stage reports include a refusal in the advanced HashMap
and Set test. I require that test to pass in current qualification.

I run the archived fixture bytes and three resource-checker inputs at their
original paths. I retain the 120-second compile and 60-second execution
limits, and the 120-second shadow and 5,400-second bootstrap limits.
Before the full replay I match my compiler source inventory, bootstrap
tools and all five bootstrap products to the completed receipt.

| Current route | Required archived outcomes | Required current counterparts |
| --- | --- | --- |
| C seed native and C seed VM, each | 226 passes, ten E037 refusals and one E009 refusal | Eleven passes on the same route |
| Fresh Stage 1 and Stage 2, each | 236 passes and one E009 refusal | One pass on the same route |

I apply each disposition to the exact archived bytes at its original path.
For each refusal, I require a compiler exit of 1, the specified diagnostic,
and no emitted or executed product.
I require the native output, VM output and execution log paths to have no
directory entry, including a dangling symlink.

On both C-seed routes I require E037 at the archived source path for these
externs. I require one diagnostic per named call unless a count is given.

| Archived fixture under `tests/` | Externs in the required E037 refusal |
| --- | --- |
| `nl_functions_audio_examples_default_args.nano` | `nl_fs_list_files_ci` ×4, `nl_fs_is_directory`, `nl_fs_file_exists` |
| `nl_functions_module_metadata.nano` | `___module_function_name_metadata_probe` ×4, `___module_struct_name_metadata_probe` ×3, and one each of the other six declared `___module_*_metadata_probe` externs |
| `nl_functions_nanoamp_default_args.nano` | `nl_fs_list_files_ci` ×4 |
| `test_module_introspection.nano` | `___module_*_test_math` probes for `function_count`, `has_ffi`, `is_unsafe`, and `struct_count` |
| `test_module_introspection_import.nano` and `test_simple_math_introspection.nano`, each | `___module_*_simple_math` probes for `function_count`, `has_ffi`, `is_unsafe`, and `struct_count` |
| `test_repl_history.nano` | `file_read`, `file_write`, `nl_os_getenv` |
| `test_std_math_extended.nano` | `cbrt`, `copysign`, `exp2`, `expm1`, `hypot`, `log1p`, `log2` |
| `test_std_math_extended_full.nano` | `acosh`, `cosh`, `rint`, and `trunc` ×2 each, and one each of `acos`, `asin`, `asinh`, `atan`, `atanh`, `copysign`, `exp`, `fabs`, `fmax`, `fmin`, `fmod`, `log`, `log10`, `nearbyint`, `remainder`, `sinh`, `tanh` |
| `test_std_modules_env_process_fs_binary.nano` | `file_write` ×2, `path_join` ×2 |

On all four routes I require `E009 PRIVATE ACCESS: I cannot name private record 'Vec.Vector2D'.`
for `tests/test_module_struct_qualification.nano`. I bind that diagnostic to
the original path through the archived runner's ordered case, compile exit
record, and per-case log. My E009 diagnostic names the qualified record.

After restoring the working tree, I rerun the refusal cases selected for
each route at their original paths. My #1803 and #1821 extern counterparts
give the original calls explicit unsafe contexts. The REPL history write
asserts its return value inside that context. My #1722 record counterpart
uses a test-only public record and keeps both field assertions and the
`main` shadow. I pin every counterpart and the public record provider by
SHA-256. I retain their input manifest and separate raw reports.
I keep the archived JUnit failures, runner exit codes, compiler logs and
report digests. I report contract matches alongside those outcomes.
I retain the native executable or NanoISA module that each route runs for
`tests/test_hashmap_set_advanced.nano`. Each route's `summary.json` entry
names the retained product and records its SHA-256 and the fixture SHA-256.

I treat unexpected compilation failures, execution failures, timeouts, skips,
missing cases and acceptance of an archived refusal case as qualification
failures. My independent #1803 controls check call-site refusals, prior
output and authorized calls on both C-seed routes. My private-record controls
check prior output and successful use of a public record through both C-seed
routes and my self-hosted seed. I track the generic-context shadow failures
under #1090. I require terminal results from both Linux and Apple for #1127.
My evidence and remaining
qualification work are tracked in [#1127](https://github.com/jordanhubbard/nanolang/issues/1127),
[#1813](https://github.com/jordanhubbard/nanolang/issues/1813),
[#1821](https://github.com/jordanhubbard/nanolang/issues/1821) and the
[original paired replay](https://github.com/jordanhubbard/nanolang/actions/runs/51744903993).

I can audit the historical evidence and exercise both checked boundaries without
building fresh stages.

```sh
python3 -m unittest -v tests.test_qualify_collection_corpus
git fetch --no-tags --depth=1 --filter=blob:none origin \
  869f11634fea9a618416a3173e92d36e3a59aad2 dbc82d6b814ad6200ab07d2da6778766633ad05d
python3 scripts/qualify_collection_corpus.py --audit-only
make -f Makefile.gnu test-cseed-extern-unsafe-context
python3 -m unittest -v tests.test_private_imported_records
python3 scripts/qualify_collection_corpus.py --boundary-only
```

I write reports under `.test_output/collection-original-corpus/`. I require
a fresh route output directory for each replay. With fresh stages installed,
I can replay the full contract with `python3 scripts/qualify_collection_corpus.py`.
