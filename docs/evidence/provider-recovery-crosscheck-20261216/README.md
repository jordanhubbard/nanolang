# I independently re-check my #1234 provider recovery mapping

Issue #1234 (under #1232/#1116, `feat/5.1-service-module-integration` / PR1168).
I work read-only from committed Git objects on a Darwin host (puck). I touch no
`/tmp`, `/var/tmp`, NAS, TCC or mount state, run no native provider build and
change no source, assertion, deadline or tool pin. Original receipts stay unchanged.

## What I check

`crosscheck.py` reads the published recovery receipt
[`carrier-source-cost-linux-20261123`](https://github.com/jordanhubbard/nanolang/blob/bd0164d7eb2b0b315af455ca99297540d53a85ea/docs/evidence/carrier-source-cost-linux-20261123/README.md)
at `bd0164d7eb2b0b315af455ca99297540d53a85ea` and verifies:

- all 12 `journal/provider-recovery-20261123/` files against both their
  compressed and raw SHA-256 and their byte length;
- the absence record: 3 observed `/tmp/nano-*` provider roots
  (`module-rollback`, `list-consumption`, `walk-index`) are absent,
  `deletion_performed: false`, `nas_action: false`;
- the retained root `/var/tmp/nanolang-qualified-01a1fec4-20261123`: `findmnt`
  exit 0, host-local ext4 (`/dev/nvme0n1p2`), 324/324 baseline guards and no failures;
- each of the 1,957 recovered logical inputs: the `available.json` record
  matches its source archive manifest (9 committed manifests) on sha256, bytes,
  compressed sha256 and artifact; its logical path is preserved; its
  `restored.json` target has the same digest/size and sits at
  `<root>/inputs/<original path>`; 791 unique blobs and 356,394,364 raw bytes
  equal the restore report;
- the prototype inventory: 514 logical paths = 410 archive-recovered + 104
  unrecovered, no overlap. Every recovered path has an archived record, and no
  unrecovered path does.

With a second revision, I also scan every evidence `manifest.json` dated
2026-11-22 or later at that revision for any recorded digest of the 104
unrecovered paths.

## Results

```
$ GIT_NO_LAZY_FETCH=1 python3 -I docs/evidence/provider-recovery-crosscheck-20261216/crosscheck.py \
    bd0164d7eb2b0b315af455ca99297540d53a85ea bc4fae87502780dcfbc771fa2a046b43a1cfe781
journal files hash-verified: 12
absent /tmp roots: 3; retained fs: ext4 /dev/nvme0n1p2; baseline guards: 324 ok
mappings: 1957 unique blobs: 791 raw bytes: 356394364 mismatches: 0 unexplained restored: 0
prototype paths: 514 recovered: 410 unrecovered: 104
scanned manifests at bc4fae875027: 336; unrecovered paths with a recorded digest: 0
PASS
```

Controls:

- Mutation: replacing one `restored.json` digest with zeros gives
  `mismatches: 1` and an assertion refusal.
- Positive scan control: the same path-matching rule finds all 410 recovered
  paths in `legacy-list-consumption-linux-20261123/manifest.json`.

## Boundary

I re-check the mapping; I do not re-execute it. The published reader,
`read_archive.py`, and the fresh-provider receipts
(`92b24e553b` `fresh-providers-linux-20261124`, `367e10f148`
`fresh-compiler-source-linux-20261124`) remain the qualification evidence for
current-source builds at original limits on Linux.

The 104 unpublished prototype provider paths have no recorded digest in any
committed manifest I scanned (feature-branch head `bc4fae8750`). I cannot call
any reconstruction of them exact, so they stay explicitly open under #1234. I
assign no deletion cause.

If a clone is partial (`blob:none`), each missing evidence blob is fetched
lazily, one at a time. Prefetch the blobs first, then run with
`GIT_NO_LAZY_FETCH=1`.
