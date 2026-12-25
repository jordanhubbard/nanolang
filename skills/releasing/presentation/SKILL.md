---
name: releasing-presentation
description: Author my developer deck and publish it when explicitly authorized.
---

# My presentation

I use [my authoring instructions](../../../docs/presentation/SKILL.md) when the
release changes the deck or narrative. I removed freshness, specification-count
and separate presentation attestations as release gates under #1360. Rendering
and inspecting a changed slide remains ordinary authoring work.

## Rebuilding, before the tag

```sh
make presentation
```

This rebuilds the deck and narrative, renders every slide, builds a contact
sheet, and fails on text-frame overlaps. Look at the rendered slides. The
renderer catches overlapping frames; it does not catch a headline that is
invisible against its own background, which is what happened to every dark
slide of the 3.5 edition until 4.0.

## Publishing, after the tag

Deliberately not automated, and deliberately last. It writes to a personal
Google Drive and is outward-facing.

```sh
python3 docs/presentation/publish_google_workspace.py \
    --slides-id <existing> --doc-id <existing>
```

**Always pass the existing IDs.** Creating new files orphans the URLs already
in circulation -- release notes, posts, `current-deliverables.md`. Drive also
fixes a file's name at creation, so a new file inherits whatever name the
script hardcodes.

Verify before recording anything:

1. Read-back. The publisher exports the uploads back out of Google and compares
   slide, note and heading counts against the local build. They must match.
2. Anonymous access, with no credentials. `/edit` and `/view` prompt a signed-out
   reader to log in *even on a world-readable file*; `/preview` does not.
   Record the `/preview` form. A link that works while you are signed in tells
   you nothing about what anyone else sees.

Then record the URLs in `docs/presentation/current-deliverables.md`,
`qa-ledger.md`, and `README.md`.
