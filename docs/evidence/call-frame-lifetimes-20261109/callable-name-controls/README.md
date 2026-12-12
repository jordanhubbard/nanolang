# My separate callable allocation witness

I forward actual `strdup`, `calloc` and `free` operations in freshly compiled
current env/eval translation units. I count names duplicated by `create_function`
for the scalar function `clean`, and annotation allocations made by `payload_alloc`.
My fixed pointer table matches each observed free to a still-live allocation;
forwarding functions use the real allocator and do not allocate tracker storage.

Two5000-call indirect batches create10000 callable names and40000 annotation
allocations, with no matching frees observed during the batches or interpreter
teardown. Two interleaved5000-call direct batches add none. Every scalar result
and restored symbol count passes. My real2MiB allocation/free control passes;
the indirect live-byte deltas are652960 and653104. Counts describe the observed
allocation sites, not every allocator in the process or a complete leak scan.

The actual source path reconstructs an owned signature and name when reading a
function declaration. A local binding keeps that value, then `eval_scoped_block`
pops local symbols without releasing callable values. My record/union constructors
can retain borrowed callable fields, so blanket freeing local functions would
need separate escaped-value ownership qualification. I have not changed cleanup.

I retain the complete unit, forwarding header, commands, streams and stable
selected source/object/native-image hashes in the compressed report. These
controls use cached dependency objects; they do not establish complete fresh
provider, sanitizer, nested-signature, escaped-record or NativeSDK acceptance.
My underlying compiler executable was not measured before this diagnostic;
I do not claim a complete toolchain identity receipt. #1140 remains open.

My subsequent positive-control plan adds one independently owned global callable
binding after the fixed batches. Real environment teardown releases its one
observed name and four annotation allocations. The tracker therefore observes
both actual allocation and actual reclamation. The10000 indirect-call names and
40000 annotations remain unmatched. I retain both plans, with distinct observed
heap-size deltas; allocator variation does not change these exact counts.

My subsequent fixed64-call nine-route cohort runs useful shadows and checks
actual scalar/callable results, independent returned signature/name pointers,
caller survival, restored symbol counts, a real2MiB allocator control and a
successful global-callable release. It leaves576 observed names and2304
annotation allocations unmatched through teardown. The complete unit, header,
commands, stable selected source/object/image hashes and before/after compiler
driver identity remain in `nine-route-cohort.json.gz`.

| Route,64 C API invocations each | Name allocations/releases | Annotation allocations/releases |
| --- | --- | --- |
| Direct scalar | 0/0 | 0/0 |
| Wrapper with bound callable | 64/0 | 256/0 |
| Returned declaration reference | 128/64 | 512/256 |
| Returned bound callable | 128/64 | 512/256 |
| Scalar recursion reaching the wrapper through a language call | 64/64 | 256/256 |
| Depth3 recursive callable return | 320/64 | 1280/256 |
| Callable parameter invocation | 64/64 | 256/256 |
| Callable parameter forwarding | 128/128 | 512/512 |
| Computed call of returned declaration reference | 128/0 | 512/0 |

I distinguish paths: my C API executes a function's AST block, whose lexical
cleanup drops local function values without releasing them. Ordinary language
calls iterate the root body and release their remaining callable locals in
activation cleanup. The recursive scalar control therefore balances, even
though direct C API invocation of the same bound wrapper does not. Computed
callee values and returned temporary ownership introduce additional unmatched
allocations. I do not infer that every bound language call leaks or that these
counts explain the source deadline. Nested signatures, escaped containers and
complete fresh-provider sanitizer acceptance remain required before correction.
