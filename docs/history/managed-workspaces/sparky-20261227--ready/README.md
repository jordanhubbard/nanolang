# Preserved managed workspaces

This archive retains distinct original histories, staged trees and complete working trees found during the user-directed source-workspace cleanup. Existing exact public commit/tree matches are identified in the manifest; other states are retained without declaring them obsolete or implementation-ready. Original file bytes, modes and staged/working separation are preserved. Original indexes and the private source-path map remain in the local migration evidence and retained source data.

The commit adds archival data only. Recovery commits are inside the bundle, not merge parents, so they do not become integrated implementation ancestry.

## Restore

Use a disposable full clone of the repository.

```sh
git bundle verify /path/to/recovered.bundle
git fetch /path/to/recovered.bundle 'refs/recovery/*:refs/recovery/*'
git switch --detach <working-recovery-commit>
```

To reconstruct an original staged/working split in the disposable clone, start at the working recovery commit, use `git reset --soft <original-head>`, then `git read-tree <index-tree>`. Original status and index hashes are recorded in the manifest. Cached stat fields and special index flags remain available in the retained raw index.

Validation: full checkout/Git-control inactivity checks, exact original HEAD/status/index capture, complete working-tree construction, credential-pattern scan of all newly exported history blobs, bundle SHA-256, independent restoration into a public-only Git store, and exact remote archive commit verification. No application builds or implementation tests were rerun for this archival operation.

Contexts marked metadata_only or working_state_unavailable refer to directories already absent before this audit. Only their surviving HEAD histories and staged index trees were available. No recovery of missing unstaged or untracked files is claimed. Raw original indexes remain in private evidence. No registrations were pruned.
