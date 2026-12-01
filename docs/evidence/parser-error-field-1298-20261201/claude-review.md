I'm finishing a static read of the diff, the two functions and the Parser struct. I've also checked how the interpreter binds a field access.

**Verdict: no blockers.**

**Semantic equivalence**
- `parser_has_error` (`parser.nano:606`) is `return p.has_error`. Its only difference from `cursor.has_error` is the call frame and argument passing.
- `cursor` is `let mut cursor: Parser = p`, and `has_error: bool` is a plain field (`generated/compiler_ast.nano:400`). It is read at the top of each iteration, so both forms see the same value for the same `cursor`.
- Nothing else in either function changes: the owned-pattern branch, the at-end error, the `}` handling, the statement push and the tuple-destructure path in the block variant are untouched. The unsafe variant has the same loop shape.
- The diff is two single-line edits. Both keep `{ return cursor }` and the same braces.

**Safety**
- The `if <field-access> { ... }` form already exists in this file with a `let mut` Parser local. See `if cur.has_error { return cur }` at `parser.nano:2485` and the `while (not cur.has_error)` use at `parser.nano:999` and `:1009`. So parser and typechecker support for this shape is already exercised.
- Interpreter (`src/eval.c:6220-6291`): the receiver is an `AST_IDENTIFIER` bound to a `VAL_STRUCT`. The code evaluates the receiver and returns `eval_borrowed_value(field)`, so a bool field is read directly. If the binding isn't treated as a live record, it falls through to the import-literal and enum checks. Those are skipped for a visible local, so the result is the same.
- I found no C runtime change and no new interpreter feature needed.

**Source-level cost rationale**
- `Parser` is a very wide struct with dozens of list and count fields (`parser_store_unsafe_block` reconstructs all of them). `parser_has_error cursor` therefore passes that struct by value and builds a call frame on every loop iteration. The field read avoids both.
- This is only a source-level argument. I have no performance measurement, and none is claimed.

**Test sufficiency**
- The existing shadows cover the success paths: 520 asserts plus a return (521 statements), the shaped destructure case, and the 520-statement unsafe block.
- They also cover the incomplete cases. Those end through the at-end `parser_with_error` or `parse_statement` error returns, not the loop-top check.
- The loop-top true branch is only hit when `parse_owned_pattern` or `parse_tuple_destructure` returns an errored cursor. The existing shadows don't clearly exercise that. Because the change is a pure read substitution, that gap is acceptable. Adding a new shadow would change the shadow set, so I'd leave it out.

**Required next validation**
1. Confirm the diff is exactly these two lines and that no other `parser.nano` or generated-file bytes changed.
2. Run the same shadow selection, in the same order, with the same 520 workload and the unchanged original deadline. That means the same non-root-only invocation, not a root-only run and not weakened tests or timeouts. Record the result and whether any shadow exceeded the deadline.
3. Rebuild any bootstrap artifacts that consume `parser.nano`, per the stage 1–3 notes. Don't treat a stage-0-only pass as sufficient.
4. Report the outcome of step 2 as the evidence. Keep the cost rationale labelled as source-level reasoning unless a measurement is collected under the existing protocol.
