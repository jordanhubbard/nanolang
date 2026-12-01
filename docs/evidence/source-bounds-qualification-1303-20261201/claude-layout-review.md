I found no consumer that is sensitive to the stale metadata, so no restoration is required for correctness. I only read code; nothing was executed or edited.

**What the skipped routine actually does**
- On a literal index, `borrow_expr` (`borrow_codegen.inc:720`) and `nb_expr` (`nanoisa_borrows.nano:1712`) do no reset of `expression_layout` or `expression_identity`.
  - The number branches only emit the push and return the tag (`borrow_codegen.inc:745`, `nanoisa_borrows.nano:1730-1732`).
  - Layout and identity are written only in the identifier, global, aggregate and call paths (for example `:753`, `:760`, `:1746-1754`).
- The entry hooks `borrow_affine_use` and `nb_affine_use` return immediately unless the node is an identifier (`borrow_codegen.inc:91`, `nanoisa_borrows.nano:1605`). Skipping them for a literal is a no-op.
- So the fold leaves layout and identity exactly as the old path did for a literal index. The old literal path already returned `TAG_FLOAT` with the receiver's layout still in place.
- The only difference is against a dynamic identifier index. That sets layout and identity incidentally to the index local's values (`NO_INDEX` and `""` for an int local), which the literal and zero-fold paths never did.

**Consumers of a scalar (FLOAT) result are insensitive**
- C:
  - `borrow_owned_type` loops only when the tag is `TAG_ARRAY` and returns true only for struct or union tags (`:330-336`). It returns false for FLOAT whatever the layout.
  - The let-binding consumer uses `expression_layout` only for struct, union or effect-array tags (`:1482-1485`). Scalar locals are created with `NVM_V2_NO_INDEX` (`:1491`).
  - Layout comparisons are gated on aggregate tags: `:648`, `:1077`, `:1094`, `:1141`, `:1214`, `:1515`, `:1610`.
  - The explicit-consumption check at `:1579` uses `borrow_owned_type`, which is false for FLOAT.
- Nano:
  - `nb_owned_type` looks at the layout only for tags 8 and 10 (`:544-548`).
  - The inferred-binding path reads `nb_expression_layout` only when the tag is 8 or 10 (`:2239-2246`).
  - The match result comparison (`:1226`) is gated on those tags. Match copies the stale layout through (`:1224`, `:1245`), but nothing reads it for a scalar tag.
- The generic `borrow_array_builtin` already sets `b->expression_layout=element.layout` explicitly for `ARR_GET` (`borrow_array_codegen.inc:113`). Only the FLOAT `at` special branch (`borrow_codegen.inc:908-917`, `nanoisa_borrows.nano:1902-1937`) returns a scalar without touching the metadata.

**Recommendation**
- No change is needed for correctness or ownership.
- If you want determinism between the literal and dynamic cases, the minimal metadata-only restoration is in the special FLOAT branch just before it returns the scalar:
  - C: `b->expression_layout = NVM_V2_NO_INDEX;`
  - Nano: `set nb_expression_layout 4294967295` and `set nb_expression_identity ""`

  That matches what an int-identifier index already leaves, adds no runtime effect, and no instruction change.
- I would not add a test, since there is no observable difference for any supported consumer, and your instruction not to invent FLOAT-or-VOID tests stands.

No release approval is implied.