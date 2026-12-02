# My invalid setter fixture refusal

At389d11af403, run46859419019 passes native compilation, selector/private ownership controls and the first12 default-lane semantic/admission cases with complete shutdown bookkeeping. My setter fixture then fails typechecking: direct field mutation requires an exclusive borrowed owner, but its parameter is an ordinary record. The census never starts.

I replace that invalid source with supported array_set on the record array field, returning its first element. I preserve expected7, one subject binding and zero eligible bindings. This exercises actual mutation while retaining the ordinary parameter-copy boundary. Both bodies fail the single-return shape requirement; neither establishes separate write-effect analysis coverage. All17 cases in both carrier modes remain selected. Original product assertions and deadlines do not change.
