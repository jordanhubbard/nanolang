# My carrier-owned field replacements

I repair two field-store lifetime defects on an isolated branch based on
`5be26e7477bbca021c9d37b459a835bf267773c5`. I keep #1213, #1149 and the
native deadline issue #1298 open. This is a draft qualification checkpoint,
not a release or canonical integration result.

For STRING fields on a proven carrier-owned record, I acquire an independent
field reference before replacing and releasing the old managed or raw field.
The frame still retires its temporary reference. For callable fields on such
a record, the evaluated replacement already owns its metadata; I install it,
then free the old callable name and signature. Other stores retain their
existing path. I leave the default journal's immutable resource history and
source borrow/type admission unchanged.

## What I executed

| Variant and check | Normal | Strict ASan/UBSan with leak detection |
| --- | --- | --- |
| Unfixed baseline, original two STRING stores restored | abort | invalid free |
| STRING-only repair, original parser/spread/ownership/interpreter/storage | pass, 75 parser and 134 evaluator methods | pass, same methods |
| STRING-only repair, twelve original neighboring targets | pass | pass |
| STRING-only repair, two callable stores added | metadata imbalance 433/431 | 168 bytes/eight signature allocations leaked |
| Combined repair, expanded fresh-record target | pass, 433/433 metadata | pass, 433/433 metadata |

The first one-callable-store probe separately reports84 leaked bytes/four
signature allocations. I preserve both failing controls. The final target
keeps every original assertion and restores both STRING mutations formerly
blanked only in the carrier lane. It adds identifier/field-alias callable
replacement, 128 STRING replacements with flat live GC storage, tracked
same-pointer references, raw old fields with identical and distinct inputs,
stack/untracked managed inputs, non-owned/invalid-field refusal and an explicit
private-carrier nested C export whose field survives environment close at
reference count1. Its final zero-GC checks run before global GC shutdown.

The STRING-only original cohorts cold-build all dependencies. The combined
focused controls rebuild the changed evaluator/runtime objects and reuse
source-pinned, unchanged dependencies separately for each compiler profile.
Those focused passes do not qualify the complete compiler or the final
original cohort. Exact-head hosted CI must cold-build and execute the original
and expanded targets before I claim that component accepted.

Both final lanes report433 callable metadata acquisitions, all released.
The default lane still observes418 GC objects/20462bytes before global
shutdown; I do not describe shutdown's zero counters as leak proof. The
carrier lane observes zero survivors, registered294/destroyed290/transferred4.

## My retained refusals and boundaries

My first new source escape fixture was correctly refused: ordinary function
source cannot mutate an owned STRING field. I preserve that source and error;
I change no admission rule. A subsequent C escape control incorrectly used
the default export API on a private carrier and produced an ASan use-after-free.
I preserve its source and raw failure, then use the required explicit
`env_carrier_export` boundary. No product policy changes to make either
control pass.

My first combined-log reader expected evaluator-only output and refused209
methods against134; the log also contains75 parser methods. It also initially
mistook other ownership JSON cases for spread rows. The corrected reader
checks the complete original parser/evaluator selections and their separate
source order, then checks exactly the five spread cases by their registered
family. I rerun no product check for these reader corrections.

Actual Claude reviews the design, implementation and final callable repair;
I retain its findings verbatim. It finds no correctness blocker to draft
publication for CI. Source admission limits mutable record borrows to fixed
resource records with numeric/boolean fields (`src/nominal_types.c`); this
prevents an ordinary STRING/callable-bearing borrowed-record function route.
I claim no broader correctness for non-owned shadow/synthetic/private C
field stores. Their remaining boundary review stays on the roadmap.

My full local execution trees, compiled images and guards remain at
`/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/carrier-string-field-stores-1213-20261201`.
Completed normal objects/images are losslessly compressed there with exact
roundtrip/hash maps; I do not claim their original paths remain runnable
without restoration. I publish the raw logs/guards in compressed form with
`raw-file-storage.json`, plus the source binding, independent reader and actual
reviews. My approved33/20/1/1 split, future formal #1286/#1287, unresolved#1293,
Puck-owned#1252 and all original test/deadline/platform/publication gates remain.
