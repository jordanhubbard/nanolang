# NanoLang developer overview

This is the reproducible authoring package for my developer presentation and technical
narrative: a Google Slides deck and a Google Doc built from my source, specifications,
tests, roadmap, and release evidence.

**Local 5.0 release edition; Google publication unchanged.** I describe my audited language
contract, dependency shadows, retained callback bridge and runtime boundaries,
with the historical NanoISA and 4.1–4.5 runtime account. When I wrote this
edition my latest public release was `v5.0.0`. I have since published `v5.1.0`
with its planned scope deferred, and I am preparing `v5.2.0` as a hardening
release ([what changes and what remains open](../RELEASE_5.2.md)); neither
closes the gates below, and this deck is not evidence for either. Full NanoISA-only bootstrap, backend parity and production
service isolation remain unfinished. My planned v5.1.0 must satisfy the full
remaining [5.0 roadmap](../ROADMAP.md), including matching compiler bytecode.
This existing presentation is not evidence that those gates passed. I will
regenerate it against the completed release tree before tagging v5.1.0.
The Google links below retain the 4.5 edition.

Published presentation: https://docs.google.com/presentation/d/1oWP5WJ7q5XhUF5jB_iLf3qO1mTdtrNt3FqIvYfbH2uM/preview

Published narrative: https://docs.google.com/document/d/1AHbhUecsOx2QHG4fTMlFDA7l4xZR9IhhgV80NmdiCb8/preview

Start with the [current deliverables](current-deliverables.md), then read
the [deck specification](deck-specification.md),
[narrative specification](narrative-specification.md), [source notes](source-notes.md),
and [QA ledger](qa-ledger.md). The local [regeneration skill](SKILL.md) describes the
update workflow. Its model-facing inputs are the
[deck-authoring prompt](prompts/deck-authoring-prompt.md) and
[image prompts](prompts/image-prompts.md).

The [deck builder](build_deck.py), [narrative builder](build_narrative.py),
[slide rasterizer](render_slides.py), [Google Workspace publisher](publish_google_workspace.py),
and [regeneration launcher](regenerate.sh) derive the PowerPoint and Word outputs
from this reviewed package using `python-pptx` and `python-docx`. The only image asset is
the NanoLang mascot from the user guide. Mechanism diagrams use native slide shapes.
Local regeneration is complete. Google publication remains a separate authorized
operation and requires Drive scopes in the token returned by `gcloud auth print-access-token`.

Visual input: [NanoLang mascot](assets/nanolang-mascot.png), adapted from the user-guide
asset. Mechanism diagrams are generated as native slide shapes.
