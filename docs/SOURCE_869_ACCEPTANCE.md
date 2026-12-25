# My source 869 acceptance contract

I retain all 237 ordered cases from `869f11634fea9a618416a3173e92d36e3a59aad2`.
My [four archived reports](https://github.com/jordanhubbard/nanolang/tree/dbc82d6b814ad6200ab07d2da6778766633ad05d/docs/evidence/fresh-source-contracts-20261109/869-routes)
record 237 passes on each C-seed route and 215 passes on each historical
stage. My historical stage reports include a refusal in the advanced HashMap
and Set test. I require that test to pass in current qualification.

I run the archived fixture bytes and three resource-checker inputs at their
original paths. I retain the 120-second compile and 60-second execution
limits, and the 120-second shadow and 5,400-second bootstrap limits.

| Current route | Required archived outcomes | Required current counterparts |
| --- | --- | --- |
| C seed native and C seed VM, each | 234 passes and the three compile refusals below | Three passes on the same route |
| Fresh Stage 1 and Stage 2, each | 237 passes | |

My three exceptions apply to the exact archived bytes on the C-seed routes.
For each, I require a compiler exit of 1, the case's E037 diagnostic at the
original source path and no emitted or executed product.
I require the native output, VM output and execution log paths to have no
directory entry, including a dangling symlink.

| Archived fixture under `tests/` | Externs in the required refusal |
| --- | --- |
| `nl_functions_audio_examples_default_args.nano` | `nl_fs_list_files_ci`, `nl_fs_is_directory`, `nl_fs_file_exists` |
| `nl_functions_module_metadata.nano` | The eight declared `___module_*_metadata_probe` externs |
| `nl_functions_nanoamp_default_args.nano` | `nl_fs_list_files_ci` |

I rerun these cases at their original paths with my reviewed #1803 sources
after restoring the working tree. These sources add the explicit unsafe
contexts and preserve the original calls and assertions. I pin each
counterpart's bytes and retain its separate run report and input digest.
I keep the archived JUnit failures, runner exit codes, compiler logs and
report digests. I report contract matches alongside those outcomes.
I retain the native executable or NanoISA module that each route runs for
`tests/test_hashmap_set_advanced.nano`. Each route's `summary.json` entry
names the retained product and records its SHA-256 and the fixture SHA-256.

I treat unexpected compilation failures, execution failures, timeouts, skips,
missing cases and acceptance of an archived refusal case as qualification
failures. I require the independent #1803 controls to check call-site refusals,
prior output and authorized calls on both C-seed routes. I require terminal
results from both Linux and Apple for #1127. My evidence and remaining
qualification work are tracked in [#1127](https://github.com/jordanhubbard/nanolang/issues/1127),
[#1813](https://github.com/jordanhubbard/nanolang/issues/1813) and the
[original paired replay](https://github.com/jordanhubbard/nanolang/actions/runs/51744903993).

I can audit the historical evidence and exercise the extern contract without
building fresh stages.

```sh
python3 -m unittest -v tests.test_qualify_collection_corpus
git fetch --no-tags --depth=1 --filter=blob:none origin \
  869f11634fea9a618416a3173e92d36e3a59aad2 dbc82d6b814ad6200ab07d2da6778766633ad05d
python3 scripts/qualify_collection_corpus.py --audit-only
make -f Makefile.gnu test-cseed-extern-unsafe-context
python3 scripts/qualify_collection_corpus.py --extern-context-only
```

I write reports under `.test_output/collection-original-corpus/`. I require
a fresh route output directory for each replay.
