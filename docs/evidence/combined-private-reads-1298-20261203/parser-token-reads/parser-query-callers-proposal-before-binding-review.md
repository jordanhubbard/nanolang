# My direct internal token-query proposal

I propose another isolated #1298 parser experiment using the already qualified source `0f6dd5c800aae08255eb2723ff558d79ebb0ed82`,parser SHA `da61fa4621151d673f81a81c5b57d99a5a4c9a19dc91ba5a95a62d14c1cd4064`. I keep all55approved 5.1 commitments and all three #1322 paths. My prior C-component and Stage2 packets pass;both original emitter factories still fail their10-second limit. I claim no speedup and have no valid current matched comparison.

My source/data survey finds357real internal call expressions in52function bodies:211parser_current and146parser_is_at_end calls with one bare identifier argument. It lexically excludes strings/comments,all279shadow blocks,nested arguments and dotted expressions. It writes no Nano source. The exact sites and every shadow hash are in parser-query-caller-survey.json;parser-qualified-before-callers.nano.txt is a byte-identical review copy of qualified0f.

I propose only these literal substitutions inside those verified function bodies:

```
(parser_current cur)
(parser_token_read_current cur.tokens cur.position cur.token_count)

(parser_is_at_end cur)
(parser_token_read_at_end cur.tokens cur.position cur.token_count)
```

The existing wrappers already delegate to those exact helpers with those fields,in that order. I eliminate only the extra full-Parser wrapper argument/binding at each internal query. All three private helper bodies/shadows and all279existing shadow bodies/order remain byte-identical. I retain every public/private wrapper name,visibility,signature and body,all80Parser fields,and all other declarations. I add no public ABI,borrowing,COW or shared-mutation shortcut. List get count/order,negative/logical-bound behavior,canonical EOF,token payload/UTF8/value_bytes,caller list ownership,error state and position remain the existing helper contracts. parser_match/advance/expect and nested/dotted query operands remain unchanged. Bare arguments avoid duplicated evaluation of calls/projections;the helper arguments are pure field reads. I must confirm no parameter/local/global binding shadows either wrapper or replacement helper before applying a site.

I preserve line counts and explicit types. I generate a complete forward/inverse patch manifest and independently recover the qualified0f parser byte-for-byte. My implementation proof must show357sites in52functions,unchanged declarations/wrappers/helpers and all279shadow hashes/order,plus lexical exclusion of every non-code/shadow region. Any unexpected count,binding or span fails before writing product source. I require actual design approval before Nano edits and actual implementation review before hosted qualification.

I use a new isolated experiment branch,retaining every existing branch and receipt. To avoid this host's inode pressure,I may reuse this clean owned worktree after pushing all current work instead of creating another5465-file checkout. The product ancestry remains the selected6da C composition;I copy current ROADMAP/evidence as metadata only,and apply the qualified0f helpers plus this caller routing as my sole Nano product change. I leave src/module_builder.c with Puck and make no C/runtime/test/Make edits. I update branch ownership in #1298 before edits and keep heavy fence226 untouched.

Before adoption I require fresh hash-bound six-profile C/ownership/alias/strict-sanitizer controls on the exact new Nano blob,all four unchanged original platform gates,all four genuine #1322 Stage2 roles,and the complete existing failure/suppression-free contracts. I preserve every original assertion,selection and deadline,including300outer/10shadow. Any C-composition matched comparison uses identical new Nano source in enabled/disabled roles and requires valid original factories in both roles;an invalid disabled role cannot admit the C composition. A Nano-only landing would require its own fresh canonical-source qualification. I transfer no counts,timings or acceptance from source0f to this new source.

The post-report sampler remains an unimplemented optional diagnostic with recorded design findings. It is not a prerequisite for this separately reviewed source-composition hypothesis. This proposal changes no release commitment or acceptance condition.
