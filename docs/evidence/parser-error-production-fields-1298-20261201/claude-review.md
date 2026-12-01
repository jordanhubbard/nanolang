**Static verdict: no concrete blockers found in the diff itself.** One unresolved risk remains from the earlier `shadow10` failure (item 1 under required validation).

## What I checked

**Helper and types.**
- `parser_has_error` at `parser.nano:606` is `return p.has_error`, so the substitution is exactly equivalent for a Parser value.
- `Parser` is `extern struct Parser { …, has_error: bool, … }` in `generated/compiler_ast.nano:395`. It is not a `resource` struct, so a field read versus a by-value helper call changes no move or ownership behaviour.
- Imports are untouched and the helper stays `pub` with its shadow.
- Every converted variable is a Parser-typed local or parameter. Nominal and type resolution is unaffected, and a mistyped one would be a compile error, not a silent change.
- The `body`, `fields`, `selected`, `value`, `next` and `cursor` cases are all declared `: Parser`. I didn't read the declaration for every one of the 112 names, such as `p_work`, so the type checker covers those.

**Parsing and short-circuit.**
- All 112 substitutions are exact `(parser_has_error <identifier>)` rewrites. No argument expression was removed, so no side effect or evaluation was dropped.
- A field read is pure. In the `and`/`or` sites (`3435`, `3537`, `5804`, `6739`, `6964`, `6984`, `9330`, `9335`) the operand order is unchanged.
- The main parse risk is `if x.has_error {`. The postfix code at `parser.nano:3865-3869` treats `x.field {` as union construction only when the object name starts with an uppercase letter (A–Z). All the substituted names are lowercase.
- `if item.is_pub {` and `if node.is_unary { return … }` already appear elsewhere in `src_nano`.
- A bare field as an operand of `not`, as in `(not alternatives.ok)`, also has precedent.

**Scope and mutation.**
- `cursor`, `body`, `operand` and `p_work` are `let mut`. A read of `v.has_error` sees the same current value as the old by-value call.

**Shadow preservation.** `prepare-broader.py` is a self-check: it builds the shadow spans and then re-checks them with the same tokenizer. So I cross-checked independently by line position.
- The diff has 112 `-` and 112 `+` lines.
- The worktree `parser.nano` has 152 `parser_has_error` occurrences, and the candidate has 40, so 152 − 40 = 112.
- All 40 remaining occurrences are the helper (606–613) or `assert`s inside shadow ranges.
- All 112 changed lines fall inside `fn` bodies, between a function start and the next `shadow`.
- No shadow line is edited.
- The script only reads the reference commit and writes into the new candidate directory. `shadow-preservation.json` is in the new `parser-error-production-fields-1298-20261201` directory, not the sibling. Its fields match the figures you gave: 276 sections, equal hashes, 112 substitutions and equal line counts.
- The hard-coded `worker['expires']` in the script is a harness lease detail, not a test or deadline change.

**Base.** The candidate is built from `faeddf3e`, but this branch is at `9c206afb`. The occurrence count matches, which is consistent with the same `parser.nano`. It is not proof of byte identity.

## Required validation (not run, per your constraints)

1. **Explain the earlier `shadow10` failure.** The two-loop-only candidate failed untraced `shadow10`, and this candidate contains the same `(and … (not X.has_error))` loop forms. Static review can't rule out a codegen interaction in the self-hosted `and`/`while` path. Re-run that exact shadow, untraced, on both the base and this candidate with identical prerequisites, and identify the cause before attributing anything to this diff.
2. **Confirm the base.** Run `git apply --check` of `candidate.diff` against `9c206afb`, or a byte-compare of the base file.
3. **Bootstrap.** Compile the candidate with `nanoc_c`, then stage1 and stage2, with no new warnings. Check that the stage2 and stage3 outputs are identical.
4. **Full shadow suite.** Run all 276 parser shadows, untraced, at the original deadlines and with the original tests.
5. **Self-host short-circuit.** Run `tests/test_selfhost_short_circuit.py`.
6. **Error-path corpus.** `has_error` is only taken on failures, so run a malformed-input corpus as well as valid programs. Compare AST, diagnostics and emitted output between the base and candidate parsers.
7. **Performance.** Judge any speedup only from separate, same-conditions timing against the base, as you said.
