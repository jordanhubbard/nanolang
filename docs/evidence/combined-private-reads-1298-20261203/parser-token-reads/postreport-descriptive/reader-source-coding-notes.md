# My approved source-reader boundaries

My actual restricted design review approves coding and identifies clarifications.
I preserve reader_git_tree.py byte-for-byte. reader_source calls its verify_original
through the module attribute exactly once, then makes one bounded defensive pass
over the SAME exact immutable tree bytes. I reuse _decode/_parts/HEX, check row
format/ordering/uniqueness/MAX_ROWS/MAX_LINE again, and tie the second count to the
Git Result. I do not treat a caller-provided Result as an API input. Model tests
patch that one module function explicitly; their results confer no actual-root
claim. Full-size integration uses the actual gate. Helper-drift controls refuse.

The catalog root is {kind,product,tree,sources}; sources is a name-keyed object of
{mode,git_blob,sha256,size} objects (maximum object depth3). The reported source
subobject is name->{git_blob,sha256,size} (depth2). Bootstrap policy and reported
bootstrap subobjects are name->SHA256 objects (depth1). No input requires arrays.
The two policy byte strings have fixed code pins. Both source input subobjects
are models of future producer projections: a full-document strict parser must
reject duplicate keys before projecting them. This kernel claims no full document
or storage/outcome/provenance acceptance.

JSON preflight counts encoded token bytes (maximum4096between string quotes) and
structural punctuation only outside strings. Parsed keys/string values separately
must encode as strict UTF8 in at most4096bytes; lone surrogates refuse. Therefore
a4096decoded-byte path with JSON escaping above4096encoded bytes refuses by design.
String-bracket/brace/escaped-quote fixtures test the scanner. Integers are signed64bit;
floats, nonfinite constants, duplicates and arrays refuse. Parser caps bound inputs
and structure, not exact allocator/RSS. Other cap boundaries use reduced constants.

I encode catalog names as strict UTF8 and compare byte-exactly to decoded Git names,
without normalization or case folding. Only b'docs/evidence/' is excluded. Bare
docs/evidence and docs/evidence-x are not excluded and must appear in the catalog;
privately re-pinned data models exercise both boundaries. Case changes fail exact
cohort equality. The generated modules/index.json appears in neither the original
catalog nor its non-evidence listing. It is bound only by63328bytes and pinned
SHA256, never by a fabricated Git row. Policy count1395and its1394subset agreement
are checked explicitly. Negative models cover a catalog/tree index entry and a
privately re-pinned subset hash conflict.

Every public negative mutation family has a successful paired control with the
same modeled Git path and an external exact call-count assertion. Private parser
boundaries use their own passing fixtures. Deep malformed-tree models reach the
second pass after exactly one mocked gate. Authored guard-disabled variants expose
source digest, bootstrap digest and mode mismatches; no artifact source executes.
Policy hash patching is private test code, not a runtime option or authority claim.

All existing runtime/native/C/Puck source remains unchanged. I grant no transported
source-content, full provider packet/outcome, full-reader, whole-main, native or
release acceptance. All55commitments/allthree#1322paths5.1/product9d/originalbounds/
failedjob/security/adoption/release gates remain. No native build/preprocess/execute,
workflow installation or hosted dispatch occurs.

My first actual source review found no runtime defect but rejected parser-test
isolation. Tiny malformed replacement objects also failed the5465-record schema.
I preserve that review, its inputs/535-check outputs and the prior replay. I now
append an identical duplicate record to an otherwise valid full source object,
duplicate one valid size field, and inject an array into one otherwise valid row.
Private _json pairs isolate duplicate/nested duplicate/array/NaN/invalidUTF8
refusals before cohort shape can mask them. Guard-disabled authored variants
accept the duplicate full records/fields and private arrays/NaN/floats; their
absence would therefore be observed. Public arrays still independently fail field
types when the parser guard is disabled, which is intentional defense in depth.

I add missing-row and case-swapped-path tree controls after exactly one modeled
gate, a privately re-pinned forbidden evidence catalog row before Git, and a
completeness-disabled authored variant. The actual full-size integration now wraps
the real Git gate, checks exactly one call and derives its printed count flag
from that measurement. The282-byte cheap commit precheck deliberately duplicates
the fixed Git-reader contract; the package must pin both modules together.
reader_source.py itself remains byte-identical after the first implementation
review. These are coverage repairs, not new runtime acceptance or relaxed guards.
