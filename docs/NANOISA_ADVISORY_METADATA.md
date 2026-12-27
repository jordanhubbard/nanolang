# Advisory module metadata transport

I retain ordered v2 METADATA key/value pairs through my in-memory module and
canonical assembly. I use this transport for the source facts mapped below.

I use existing string-pool indices and lengths, including empty strings and
embedded zero bytes. Duplicate keys remain ordered entries. I give the last
`nano.source_file` entry precedence for the legacy source-file view. My append
API updates that view; serialization refuses a contradictory independently
modified view. With no explicit source entry, I preserve the existing legacy
source-file behavior by synthesizing one pair. I reuse an existing key string.

I strip all source-file entries when explicitly stripping debug information,
while retaining unrelated advisory entries.

I preserve unknown keys without interpreting them. Advisory entries never grant
ownership authority, pure-call eligibility, capabilities, or execution support.
My typed ownership and passive verifiers remain authoritative.

I reject metadata-bearing v1 serialization instead of dropping entries. Ordinary
v1 modules retain their encoding. My canonical `.metadata` directive uses two
string-pool indices so every byte is carried by the existing escaped `.string`
representation. It appears outside functions, after its strings are declared.

## My frontend fact map for row 10407

I emit the mapped facts from my C NanoVirt frontend and my self-hosted NanoISA
frontend. My C emitter appends records to the module. My self-hosted emitter
uses typed assembler directives that call the same codecs. My canonical dump
and assembler transport each record as `.metadata` with its exact payload
bytes. The lookup APIs below interpret one version at a time.

| Fact | Where I obtain it | Wire key | Lookup |
| --- | --- | --- | --- |
| Declared purity | I retain the emitted function's source `is_pure` flag. | `nano.purity.v1` | `nvm_function_purity` |
| Inferred purity and possible effects | I analyze bounded reachable bodies and retain checked global bindings when the producer has that context. A closed empty effect mask is my inferred pure result. | `nano.effects.v1` | `nvm_function_effects` |
| Generic bindings | I retain each resolved type variable from the emitted specialization and its original declaration identity. | `nano.generic.v1` | `nvm_generic_binding_at` |
| Match exhaustiveness | I retain the ordinary checker's result or the ownership-aware checker's complete named-union coverage at an emitted match site. | `nano.match.v1` | `nvm_match_coverage_at` |
| Affine completion | I retain successful resource-flow completion for the checked source function. | `nano.affine.v1` | `nvm_function_affine` |
| Affine binding use | I retain the resource-flow checker's observation or consumption at the emitted identifier site. | `nano.affine-use.v1` | `nvm_affine_use_at` |
| Call borrow | I pair the checker's accepted call-argument hold with the actual emitted occurrence. | `nano.borrow-place.v1` | `nvm_borrow_place_at` |
| Resource field read | I pair the checked projection and lexical root category with the actual emitted read. | `nano.field-read.v1` | `nvm_field_read_at` |
| Exclusive resource field write | I pair the checked destination projection with the actual emitted assignment after the existing RHS check. | `nano.field-write.v1` | `nvm_field_write_at` |
| Local and capture names (row 10400) | I retain lexical names from local-slot intervals and capture slots. | `nano.local.v1`, `nano.upvalue.v1` | `nvm_local_name_at`, `nvm_upvalue_name_at` |

My advisory field and borrow records reuse the checker invocation's owner and
epoch. I publish positive records only for matched, completed source sites.
Unchecked lowering, stale contexts and unsupported specializations can leave
these records absent. I use explicit UNKNOWN states where the format defines
them. Absence and UNKNOWN never imply a closed empty effect mask, proved
totality, or an exhaustive inventory of uses. I keep the tracked coverage
limits for generic matches, borrowed places and resource projections.
[Call borrows](NANOISA_CHECKED_CALL_BORROW_FACTS.md) · [Field reads](NANOISA_CHECKED_FIELD_READ_FACTS.md) · [Field writes](NANOISA_CHECKED_FIELD_WRITE_FACTS.md)

I cover imported declaration identity in the purity and generic corpora,
imported bound globals in the effects corpus, and same-spelled imported
bindings in the affine corpus. The checked-borrow corpus exercises the
caller's place for an imported helper, two imported helpers, and ownership
refusals that preserve prior output. I retain those fixture boundaries.

In the Linux and Darwin `contract-effects` legs I build my C seed and both
installed stages from the checked-out candidate. I require identical raw
Stage 1 and Stage 2 modules. I run the mapped source tests and the advisory
codec, allocation and public-artifact controls against the same providers. I
check canonical byte round trips, unchanged VM/native behavior after advisory
stripping or tampering, and unchanged provider hashes. I record the exact
hosted results under [#998](https://github.com/jordanhubbard/nanolang/issues/998).

## Shadow execution markers

Inside a function, `.shadow "target"` emits one `NOP` and retains the target
under the advisory key `nanolang.shadow.offset.<absolute-bytecode-offset>`.
I require a nonempty target without control bytes. My ordinary and owned
self-hosted shadow emitters place this marker immediately before each selected
shadow. With `NANO_SHADOW_TRACE` present, NanoVM reports
`I am testing shadow <target>` to stderr when execution reaches that NOP.
A failed shadow therefore does not report later unreachable shadows. With the
environment variable absent, the marker has ordinary NOP behavior.

These names are diagnostics, not verified source identity or permission to
execute. They neither grant capabilities nor change ownership admission.
Raw-bytecode consumers may author advisory metadata themselves. A bytecode
rewriter that relocates instructions must relocate or discard these offset
keys; copying them across a changed code layout cannot preserve trace meaning.
Native translation preserves execution semantics but does not currently emit
this optional diagnostic; my self-hosted compiler executes shadows in NanoVM.

## Declared function purity

I retain each emitted function's frontend `is_pure` flag under `nano.purity.v1`.
Its eight-byte value contains a little-endian u32 function-table index, one
byte (`0` for no pure declaration, `1` for a pure declaration), and three zero
reserved bytes. A synthetic function with no declaration carries zero when it
passes through the ordinary source emitter. Functions produced through other
paths may have no record. Zero does not assert that a function has effects.
Extern imports have no function-body entry; this convention does not encode
import annotations. Unconstrained generic pure inputs still fail the existing
purity check; admitted ordinary specializations retain zero.

My assembler accepts `.function_purity 0` or `.function_purity 1` inside a
function, once. Canonical assembly retains raw `.metadata` entries instead.
My lookup API returns `-1` for absent metadata, an invalid function index, a
malformed v1 record anywhere in the table, or duplicate records for the queried
function. Unknown versions remain uninterpreted. My append API refuses malformed
v1 tables and an existing record for the target function; allocation failure
publishes no partial metadata entry, though unused strings may remain.

These records describe frontend declarations. They do not certify inferred or
verified purity, permit calls, or replace the ownership/passive verifiers.
Stripping, forging or duplicating them cannot change executable behavior.
A linker or rewriter that changes function-table indices must remap or discard
these records. Exact module transport preserves them; general fact-aware linking
and reconstruction remain separate requirements.

## Generic specialization bindings

I retain one `nano.generic.v1` entry per bound type variable of an emitted
specialization. Its value starts with five little-endian u32 fields: the
function-table index, then byte lengths for the original declaration name,
source path, variable name and resolved type spelling. Those four UTF-8 strings
follow inline, without terminators or padding. The source path may be empty
when the producer has no filename; the other fields must be nonempty. No field
may contain NUL. The codec treats the counted strings as descriptive bytes; it
does not certify UTF-8 or parse the type spelling.

My C producer retains its checked `TypeInfo` spelling, including internal
nominal owner names. My selfhosted producer retains its resolved, whitespace-free
type spelling and recovers the original declaration name before module renaming.
These frontend spellings can differ. They preserve the frontend's identity;
they do not replace canonical layout identities or recover original type aliases.
Calls and contextual function values sharing one specialization share its
binding records. Ordinary functions have no generic binding record.

Inside a function, `.generic_binding "declaration" "path" "variable" "type"`
constructs an entry. Canonical assembly transports the raw `.metadata` bytes.
My lookup borrows counted fields and leaves its output unchanged on failure.
Unknown versions remain uninterpreted. A malformed v1 record makes lookup fail;
duplicate variables or inconsistent declaration origins for the queried function
make its records ambiguous. Missing records do not imply a complete binding set.
Appending refuses an ambiguous target binding, inconsistent origin or malformed
v1 record. Allocation failure publishes no partial entry; unused pooled strings
may remain available for retry.

I do not use these strings to authorize execution, substitute executable types,
choose layouts or transfer ownership. Stripping and forging them leave execution
unchanged. A function-table rewriter must remap indices or discard the records.
Because fields are inline bytes, string-pool relocation needs no hidden index
rewrite. Complete generic signatures, fact-aware linking and source reconstruction
remain separate obligations.

## Conservative frontend effect summaries

I retain `nano.effects.v1` independently of declared `nano.purity.v1`. Its
8-byte payload is a little-endian `u32` function index, one mask byte, and three
zero reserved bytes. The mask uses I/O `1`, mutable read `2`, mutation `4`,
unknown `8`, unsafe `16`, and resource `32`. Zero means my frontend analysis
closed an empty summary; a nonzero bit records a possible effect or an analysis
boundary, not proof that an effect occurs. An absent record is not a zero mask.

My lookup returns `-1` for absent, malformed, or duplicate records. I reject
out-of-range indices, reserved bits/bytes, and wrong payload lengths when
interpreting this key. I transport unknown versions without interpreting them.
My assembler accepts `.function_effects 0` through `.function_effects 63` inside
a function and canonical assembly retains the raw metadata representation.
Rewriters must remap function indices or discard these records.

I reuse the purity checker's reachable-body analysis for
ordinary functions, including direct calls and recursion. I bound advisory work
at 64 source bodies and 4096 visited AST nodes; larger modules or exhausted
budgets retain unknown. My self-hosted producer also bounds local scratch slots
at 4096 and retains unknown for global identifiers without a symbol context.
My declared-pure checking remains unchanged and does not use this advisory
budget. My checked producer path resolves globals by bound identity, including
imported globals and local shadowing. I retain UNKNOWN when I lack a qualified
summary, including raw contexts without that binding and unresolved call targets.

I do not consume these records as verifier, native lowering, optimization,
handler, ownership, or runtime authority. Stripping, duplicating, changing, or
forging them must not change accepted execution or generated native code.
`test-function-effects-metadata` checks actual emitted summaries, canonical
round trips, VM/native execution, and those negative controls. Set
`NANOLANG_EFFECTS_COMPILERS` to colon-separated fresh producer paths to exercise
both the C seed and self-hosted stages.

## My checked match-site coverage

I retain `nano.match.v1` only as an advisory checker result. My payload is
little-endian: function index u32, line u32, column u32, coverage u8,
coordinate provenance u8, two zero reserved bytes, source-path byte count
u32, then the counted source-path bytes without a terminator or string-pool
reference. A rewriter must remap function indices or discard these records.

Coverage 0 is UNKNOWN, 1 is checked total integer coverage, and 2 is checked
total named-union coverage. In ordinary lowering I initialize the parsed field
to UNKNOWN and retain success from my coverage checker. My C return lowering
can invoke the expression checker before emitting a match and retain its
result. Ordinary case lowering without a checker result and ordinary generic
function instantiations retain UNKNOWN.

In both ownership-aware lowerers I resolve the scrutinee's concrete union
layout and check every declared variant before emitting coverage 2 for a
statement or value match. I require unguarded arms for a resource-bearing
union. This fact records totality over variants. My ownership, type, and
verifier checks still decide whether I publish the module.
I exercise local and imported resource matches and two concrete generic
union layouts in `test-match-coverage-metadata`.

For global initializers I retain the declaring file and the emitting
function. Ordinary lowering emits their matches in `__init__`. Ownership-aware
lowering emits them in the entry function. I exercise typed union bindings in
matches at the same original position in two dependencies and the root. I also
exercise an inline constructor scrutinee and the refusal of its incomplete
match, which preserves the prior output.

Coordinate provenance 1 means original C-frontend source coordinates.
Provenance 2 means positions in my self-hosted flattened parser input; the
path identifies the owning source when available, but the line is **not** an
original imported-file line. Empty paths explicitly mean unknown source.
Lines and columns are positive. Missing records are UNKNOWN, never evidence
that a function has no matches. Other producer families and unretained
specializations may omit facts. I make no collection-completeness claim.

I emit `.match_coverage line column coverage coordinates "source-path"` at
actual match lowering. The assembler stores the corresponding ordinary
metadata entry; canonical assembly transports the bytes through `.metadata`.
I reject duplicate site identities when adding records. Lookup rejects any
malformed known-version record and duplicate identity (function, path,
coordinates, line, column), leaving its output unchanged. Unknown versions
remain uninterpreted ordinary metadata.

My verifier, runtime, ownership and optimization admission use their own
authority. Stripping, forging, or duplicating match records cannot make an
invalid program valid.

## My retained affine checker completion

I retain `nano.affine.v1` as eight bytes: a little-endian `u32` function
index, a one-byte completion state, and three zero reserved bytes. State 0
is UNKNOWN; state 1 means my existing resource-flow traversal and exit checks
completed without new diagnostics for that exact source function. It does
not describe individual moves, borrows, branch joins, or lifetime paths, and
it is not runtime ownership authority. My full per-use/path obligation in
#998 remains open.

I initialize parsed functions to UNKNOWN and reset the retained result on a
new check. An absent resource declaration skips this checker and stays
UNKNOWN, as do external declarations without bodies. My C checker additionally
requires a clean incoming error flag; my Nano checker records its own
function-local diagnostic delta. Neither fact certifies whole-program
validity, and failed overall checking still prevents artifact publication.
Generic specializations and synthesized shadow functions do not inherit a
shared source body's completion. Raw unchecked emitters retain UNKNOWN.

I publish the retained result in ordinary functions, nested functions, and my
actual resource producer. For the resource route I append advisory records
after executable literals and lexical-name storage, preserving those earlier
string indices. My assembler accepts `.function_affine 0|1` inside a function
or `.affine_completion <existing-function-index> 0|1` outside functions.
Both use the same checked codec and reject duplicate records.

My lookup returns -1 for absent, malformed, duplicate, or unknown-version
facts. Reserved bytes, lengths, state values and function indices are checked
before interpretation. Unknown versions remain transportable and opaque.
Consumers must remap function indices when rewriting a module. Stripping,
forging or duplicating these advisory records cannot change verification,
execution, ownership admission or generated native code.
