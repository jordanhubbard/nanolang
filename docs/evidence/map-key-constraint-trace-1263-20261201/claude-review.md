**Verdict:** it closes the missing link at the HM-key site, so the earlier "not shown to be the cause" caveat is retired. It supports the key-only checked-use proposal as the fix for this refusal. It does not explain why the field became OPTIONAL, and it does not touch the runtime-guard concern.

**What the trace establishes** (`observe.stderr`, `nvm2c.c.patch`, `nvm2c_shape.c.patch`)
- The refusal is "string to optional at nodes 791584/732546". Because the message prints `kind_name(from)` then `kind_name(to)`, 791584 is the STRING source and 732546 is the OPTIONAL target. The pair is exact (`exact=1`, `alias=0`, `optional_payload=0`) and non-final (`final=0`). The exact flag is why the "present scalar into optional" injection (`nvm2c_shape.c:584`) does not apply.
- The only recorded key use touching those roots is function 663 `tc_global_prefix_begin`, offset 93, opcode 122, kind 1.
- On that use, `operand = checked = 732546`, and `map_key = 732552` has root 732546. This shows two things:
  - In the original code, the static-STR key never got a fresh checked view. `checked` is simply the operand.
  - `shape_equal` merged the map's key child into that same node. The refused target is therefore the HM key's own shape.
- Together with the key-only candidate (which translates), this supports your hypothesis. Direct unification pins the producer's shape to the map key, so the exact STRING→OPTIONAL flow has nowhere to go. The cause is now traced, not just inferred.
- Kind 1 matching STR is consistent with the emitted C. That code maps record kind byte `1` to value tag 5 (string) at `focused-emitted-prefix.c:2023`.
- Observation: at this use, analysis sees the key as STR. The emitted function for the same site (candidate output) took the VALUE path. So the static kind at analysis and the final kind at emission really do diverge. That makes it harder to rely on the static kind to decide whether an unguarded path is safe.

**Observer mutation and provenance**
- **Mutation.** I see none that affects graph state. The track call only copies metadata into a static array, and the failure dump only reads nodes and prints. `shape_child` runs exactly once, just hoisted into a local before the same `shape_equal`, so call count and order are unchanged. `guard.json` reports 930 inputs equal, and the source proof shows `inverse_equal` for both patched files.
- **Capacity.** The 8192-entry array had 31 uses and no overflow.
- **Pointer reuse.** The static metadata is keyed by graph pointer. If a graph is re-created at the same address across passes, stale uses could match. That is not evident here, since the single printed use is consistent with the failing roots.
- **Provenance gaps (important):**
  - Nothing records why root 732546 is OPTIONAL. The trace shows the state at failure, not the flow that widened it.
  - The conversion source and target (732507 and 732550, from `conversion.source` and `conversion.target`) and the pair source 791584 are not mapped to functions or producers. Only HM-key uses are indexed. A pair from some record-to-record conversion is not tied to a source site.
  - The dump stops at the first failure. Other uses touching the same root may exist, and any further refusals the candidate would hit are not enumerated.
  - Only one pass state (`final=0`) is shown.
  - I did not verify that opcode 122 is an HM opcode. I take that from your summary.

**What it supports and what it does not**
- **Supported:** the original refusal passes through the HM key `shape_equal` at `nvm2c.c:2558` for this use, and detaching the key by a checked use removes it. This is consistent with your earlier translation result (15.43 s, 11.4 MB).
- **Not supported:** that every static STR/INT HM key should be detached, that values need no change, that emission is guarded wherever the final kind is STR or INT, or any native, VM or qualification claim. Those remain exactly as listed in my previous review.
- A narrower alternative is now also open: detach only when the producer is a record field or a shape that can still widen. The trace does not rule it out.

Next evidence to ask for: a provenance trace of the flow that made 732546 OPTIONAL, with conversion indices mapped to sites.