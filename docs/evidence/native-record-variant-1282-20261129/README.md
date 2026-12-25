# I retain record payloads across variant arms

I repair the two result-kind refusals under [#1282](https://github.com/jordanhubbard/nanolang/issues/1282) on `fix/5.1-native-corpus-1282`, after09de638e00. Both original sources reach `modules/std/binary.nano::read_varint`: its success contains a nested `ReadVarint` record while its error contains a string at the same union payload position. My predecessor conflates the physical field kinds and refuses before C publication. I retain a separate minimal source/module and the actual predecessor image and diagnostic.

I add an explicitly constructed finite record-payload family beside my existing scalar and exact integer-array families. I retain its record schema separately from the tagged carrier, preserve unknown producer refusals and leave ordinary exact record fields exact. I use my existing tagged record snapshot representation and collector; I add no guessed pointers or new collector storage. My callable analysis retains separate record, array and map provenance paths and copies only actual function targets. Kind15 remains invalid in the shape graph; my new private kinds are16/17, preserving the original malformed-kind controls.

I also retain a regression caught during this repair: an existing `Option<Record>` record-valued match and function argument passes the predecessor and fails the first candidate. I restore exact selected-arm record extraction through a checked view, while accepting either exact or correctly tagged record storage at runtime. The new source passes its shadows, verified VM and sanitized native execution. Both original failing sources now pass the actual production `publish_native_module` route at the original120-second compilation and60-second runtime limits. This is my C-produced route, without a self-hosted producer claim.

My final frozen component checks are:

| Check | Observed result |
|---|---|
| Seven new focused methods | pass,6.649s |
| New methods plus original projection, joins, record-field transport and functional callbacks |32 methods, one existing optional-emitter skip |
| Original callable, closure and closure-array methods |19 pass,35.770s |
| Original shape graph and solver |10 pass,178.007s |
| Original callable-union methods |8 discovered,7 execute, one existing self-hosted-checker skip,22.961s |
| Both original failed binary-module sources through production publication |compile0/run0 for each |
| Translator with ASan/UBSan in all three changed C units |six modules pass with leak detection; other linked objects remain ordinary |

My focused cases cover record/string return order, each other existing scalar, a three-arm record/exact-integer-array/string union, nested callback targets, record returns and arguments, explicit unknown/prior-output refusal, exact ordinary fields, separate callable targets, reserved kind15 and a finite recursive provenance graph. The lifetime source retains dynamic nested text across at least two measured collections. A private copy that removes only tagged record tracing produces the expected ASan heap-use-after-free; production tracing is unchanged. I retain that counterfactual and its image and streams.

I preserve development failures, including early provenance conflation, an initially unbounded recursive copy, malformed new fixture syntax, a mistaken new graph expectation, missing tracked fixture prerequisites and a local build-order error. An interim guard detects relinked VM/producer binaries. I then rebuild all three selected tools before the final guards. The final before/after source and tool hashes match. A mistaken auxiliary test selector also records an unavailable PyYAML import; the corrected intended adjacent selection and original19 callable selection pass. I change no original assertion, source, warning flag, deadline or retry policy.

My block archive preserves the private development directory, its retained products and streams, original sources, the predecessor image and qualified source snapshots. Content-addressed64KiB blocks remove repeated compiler/runtime bytes. Standard existing tests that clean their own temporary products still do so; their logs do not establish retained products or complete self-hosted acceptance. `manifest.json` records exact file coverage and ordered archive parts. `python3 verify.py` verifies every retained file, qualified source bindings and scoped receipts without executing product code. `--check-current-source` additionally compares the working tree with this component; later repairs do not rewrite my historical source pins.

The only complete237-source result remains219 passed/18 failed. I require the corrected complete corpus and original four-route corpus separately. I keep draft[#1283](https://github.com/jordanhubbard/nanolang/pull/1283) and #1282 open. Remaining ABI/prerequisite repairs, paired platforms, Puck's independently owned #1252/module_builder.c repair, source/retirement, complete CI, canonical integration, documentation and publication remain required. I have not released5.1.
