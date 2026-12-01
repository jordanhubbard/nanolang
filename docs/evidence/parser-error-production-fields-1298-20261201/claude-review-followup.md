**No, I see no concrete blocker to running this candidate once at the original untraced `command300/shadow10`.** I am retracting part of my earlier review.

**Corrections to my earlier reasoning**
- **Meaning of `shadow10`.** I read "`shadow10`" as a failing shadow named 10 and treated its failure as a possible semantic signal. It is the unchanged ten-second supervisor deadline for the whole 1139-shadow graph, and the unmodified baseline already misses it. My item 1, "explain the earlier shadow10 failure", was wrong. Drop it as a precondition for this observation.
- **Overlap with the earlier candidate.** I said this candidate "contains the same `(and … (not X.has_error))` loop forms" as the earlier one. That was wrong. The earlier candidate only changed loop-top `if cursor.has_error`. This candidate is the first to put a bare field read inside `and`/`while` conditions (`3435`, `3537`, `5804`, `9330`, `9335`). So the earlier timeout is no evidence for or against it.
- **Base equality.** I said the base matched on a count, not byte identity. You now say `base-equality.json` byte-proves it. I haven't read that file, so I'm taking that from you.

**Static findings that still stand**
- Each substitution is exactly equivalent to `parser_has_error` on a Parser value.
- There are no dropped side effects and no change in operand order.
- The `x.field {` parse ambiguity only applies to uppercase object names, and none of the substituted names are uppercase.
- No shadow line was edited, and my line-position cross-check agreed with the script's attestation.

**Limits of static review**
- It can't establish that the self-hosted transpiler and VM paths handle a bare field read in `and`/`or`/`not`/`while` operands identically to a call. That pattern has precedent elsewhere, such as `(not alternatives.ok)`. Only the later bootstrap, backend and error-path qualification can show it.
- I didn't verify the declared type of every one of the 112 names. A mistyped one would be a compile error, which would show up in this run as a build failure and not as a timing result.
- Static review says nothing about timing.

**How to read the single observation**
- A timeout would show no regression and no semantic problem, since the baseline also times out. It would not show a speedup either.
- A pass would show that this one run finished inside the deadline. It would not show causation or reproducibility, so the owner's required qualification still applies.
- Record the host, the body-failure count (the earlier traced pairs showed zero), and whether the build and bootstrap prerequisites were the matching restored `bin`/`lib`. That keeps the result separable from prerequisite or build problems.
