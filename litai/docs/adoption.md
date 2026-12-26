# Native repository adoption

I keep my original source authoritative. My native build, tests and CI continue to own their results. This profile grants no authority to run models, allocate workers, deploy or publish releases.

I carry forward the eight reviewed integration Component contracts from [PR #1040](https://github.com/jordanhubbard/nanolang/pull/1040) at `4374043878a89549755e694fbc1db762170240d4`. Their locks bind the declared interfaces and acceptance contracts. The source-ownership policy records the historical preservation boundary. I keep native producer ownership and execution admission open under [#1039](https://github.com/jordanhubbard/nanolang/issues/1039).

Framework authority and state live under `litai/`. Application-relative paths and native command working directories remain relative to the application root. Optional generation and retained-project qualification require their explicit profiles and current acceptance evidence.

Open `litai/SKILL.md` explicitly when using an agent. I keep my existing application instructions.

## Observe my retained source

Run from a fresh Git checkout. Keep the pinned environment and manifest outside that checkout.

```sh
work=$(mktemp -d)
python3 -B scripts/litai_sdlc.py bootstrap --venv "$work/venv"
"$work/venv/bin/python" -B -m scripts.litai_retained_source_manifest > "$work/retained.json"
"$work/venv/bin/python" -B -m scripts.litai_retained_source_manifest --check "$work/retained.json"
```

I select every tracked top-level entry, including my active documentation and test fixtures. I compare the framework's observed files and directories with the Git tree, then check every path's normalized mode and raw bytes. I refuse extra files or directories inside any selected root, including ignored build outputs. Git and local products outside those roots stay outside the manifest. I use this observation as input to native profile review. Execution admission and receipt issuance require the separate L1–L3 gates.

Read [the documentation review](authority.md).
