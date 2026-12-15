# Metadata readback counter views (#1357)

- `readback1356.frozen.py.txt` is a byte-identical copy of the accepted reader
  (sha256 `293efbf0d399fb2910d1a90bafaad5a402c7646f84c12a27612e3b3ad6d2bb38`,
  branch `work/5.1-parser-query-callers-1298-20261204`). I do not change it.
- `readback1357.candidate.py.txt` is the corrected reader. It changes only the
  report tail: the final pin loop runs first, then every counter view is
  built from one frozen copy of CHECKS, checked for consistency, and frozen
  again so the report includes that check. Nothing has run it against real
  inputs.
- `scripts/metadata_counter_views.py` writes a separate refreshed-views
  document for an existing raw report. It does not rerun the reader.

Before any metadata execution against the retained cohort, an independent
reviewer writes an approval like this one:

```json
{"kind": "metadata-counter-refresh-approval-1357", "approved": true,
 "raw_report_sha256": "0fc6384b35ee8019c9e089522db77df6ca920c7c877e9d9c36f150a640cb23f2",
 "target_or_worker_replay_authorized": false, "reviewer": "<name>"}
```

and then on the source host:

```sh
python3 scripts/metadata_counter_views.py \
  .../fourpub1355b20261206/readback.json \
  .../fourpub1355b20261206/readback-counter-views-1357.json \
  --approval approval-1357.json
```

The refreshed document should report 1564120 calls and 14452 labels, and
record the superseded header (1559511/9843) and a late delta of 4609/4609.
Every count here is metadata bookkeeping, not an independent assertion.
