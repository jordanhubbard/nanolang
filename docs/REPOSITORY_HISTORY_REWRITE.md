# My historical evidence purge rehearsal

I track this work in [#1695](https://github.com/jordanhubbard/nanolang/issues/1695).
I remove `docs/evidence` from the history reachable from my branches and tags
while keeping the files my tests read under `tests/fixtures/legacy-evidence`.
The work below prepares the owner review and maintenance window.

## My local measurement

I use Git and git-filter-repo 2.47.0. I use a new private directory on a volume
with space for the complete original repository, its disposable mirror and the
rewritten clone. I keep logs and maps there or in the operator's agreed evidence
store.

```sh
set -euo pipefail
umask 077
audit=$(mktemp -d)
source_url=https://github.com/jordanhubbard/nanolang

git ls-remote --refs --heads --tags "$source_url" |
    LC_ALL=C sort -k2 > "$audit/advertised.tsv"
git init --bare --initial-branch=main "$audit/before.git"
git -C "$audit/before.git" -c fetch.unpackLimit=1 fetch --no-tags "$source_url" \
    '+refs/heads/*:refs/heads/*' '+refs/tags/*:refs/tags/*'
git -C "$audit/before.git" for-each-ref --format='%(objectname)%09%(refname)' \
    refs/heads refs/tags | LC_ALL=C sort -k2 > "$audit/fetched.tsv"
cmp "$audit/advertised.tsv" "$audit/fetched.tsv"

gh api --paginate 'repos/jordanhubbard/nanolang/pulls?state=open&per_page=100' \
    --jq '.[] | {number, url: .html_url, author: .user.login, head: {repo: .head.repo.full_name, ref: .head.ref, sha: .head.sha}, base: {repo: .base.repo.full_name, ref: .base.ref, sha: .base.sha}}' \
    > "$audit/open-prs.jsonl"
gh api --paginate 'repos/jordanhubbard/nanolang/forks?per_page=100' \
    --jq '.[] | {full_name, html_url, pushed_at, archived, default_branch}' \
    > "$audit/forks.jsonl"

git clone --mirror --no-local "$audit/before.git" "$audit/rewrite.git"
git -C "$audit/rewrite.git" filter-repo --path docs/evidence --invert-paths \
    --prune-empty never --prune-degenerate never \
    --preserve-commit-hashes --preserve-commit-encoding
git clone --bare --no-local "$audit/before.git" "$audit/before-clone.git"
git clone --bare --no-local "$audit/rewrite.git" "$audit/after-clone.git"

# I compare complete, fresh clones using the same protocol and size metric.
for side in before after; do
    git -C "$audit/$side-clone.git" rev-list --objects --all --missing=error >/dev/null
    git -C "$audit/$side-clone.git" fsck --connectivity-only --no-reflogs
    find "$audit/$side-clone.git/objects" -type f -printf '%s\n' |
        awk '{total += $1} END {printf "%.0f\n", total}' > "$audit/$side.bytes"
done
python3 scripts/verify_evidence_rewrite.py "$audit/before.git" "$audit/rewrite.git" \
    "$audit/open-prs.jsonl" "$audit" | tee "$audit/verification.log"
git -C "$audit/rewrite.git" for-each-ref --format='%(objectname)%09%(refname)' \
    refs/heads refs/tags | LC_ALL=C sort -k2 > "$audit/rewritten.tsv"
for side in before after; do
    git -C "$audit/$side-clone.git" for-each-ref --format='%(objectname)%09%(refname)' \
        refs/heads refs/tags | LC_ALL=C sort -k2 > "$audit/$side-cloned.tsv"
done
cmp "$audit/fetched.tsv" "$audit/before-cloned.tsv"
cmp "$audit/rewritten.tsv" "$audit/after-cloned.tsv"
```

I take a new snapshot if branch or tag writes move refs during the fetch. The
paired clones must contain the same ref inventory as their respective inputs.
If the full network transfer stalls, I can fetch missing objects into a private
copy of a complete, pinned blobless ref snapshot in bounded batches. With lazy
fetch disabled, I require an empty missing-object list before removing the
promisor configuration. Then I verify and measure fresh clones with the same
commands above. I retain the original ref manifest and fetch receipts.

My completed local rehearsal measured the 945-ref **fetched** manifest with
SHA-256 `2dc3d79875dffe8c6e7a6fb3deb83f041f4f0da4dfe3812dba72374ce33f0cdb`.
One task branch appeared between the 944-ref advertisement and the fetch. My
hydrated source, original-ref backup and fresh full baseline clone all contain
the same 945 refs. My fresh rewritten clone matches its rewritten manifest.
I retain both inventories and the measurements in the private rehearsal
archive recorded in [#1695](https://github.com/jordanhubbard/nanolang/issues/1695#issuecomment-8201093078).

The PR report keeps GitHub's API SHAs and compares patches using the base and head
tips in the pinned ref manifest. If a PR's base or head is absent from that
manifest, I record it for coordination. An empty patch needs a disposition even
when the comparison passes.

For `main` and the current release tips I check out the mapped commits from
`after-clone.git` and run the release platform gate's local build and hello smoke.
This builds the current `main` release binaries on Linux x86-64.

```sh
git clone --depth=1 --branch main "file://$audit/after-clone.git" "$audit/smoke-main"
tip=$(git -C "$audit/smoke-main" rev-parse HEAD)
python3 scripts/release_platform_gate.py leg --platform linux-amd64 \
    --release main --commit "$tip" --root "$audit/smoke-main" \
    --build-cmd 'make -f Makefile.gnu -j8 platform-release-binaries' \
    --out "$audit/smoke-main-result"
```

I use the corresponding build target for each release tag. I retain the source
ref, mapped commit, host, build command, exit status and smoke receipt for each
checkout. The historical fixture and documentation checks also run before
cutover. My [historical citation page](HISTORICAL_EVIDENCE.md) keeps the original
revision and path visible while the owner reviews archive custody. I run
`make test-mkdocs-repo-links docs-site-check` in a fresh shallow checkout that
lacks both the old Git tree and `docs/evidence`.

## My cutover review

I need the owner's signed-off disposition for commit signature loss, tag
movement, historical release test inputs and the archived documentation links.
For a recovery drill I export the historical test inputs from the pinned
original tag, compare their Git blob IDs and SHA-256 digests to the inventory,
restore them into a disposable rewritten checkout, and run the affected tests.
I verify the agreed archive's availability before I move a tag. I also build
the documentation in a shallow rewritten checkout using the agreed evidence
destinations and verify those destinations independently of the old Git tree.

At the freeze I require the advertised heads and tags, fetched baseline and
rollback backup to agree on every ref name and OID. If an inventory differs,
I refresh the snapshot, rewrite and measurements before requesting approval
of the update. I pin the PR and fork inventories at the same freeze. I record
who owns each PR disposition, what happened to empty or replacement PRs, and
where I rerun required checks. I record the approved communication, window and
recovery instructions for fork maintainers. I record each active fork's
acknowledgement or maintainer disposition. I put the manifest and evidence
checksums where the owner and cutover operator can retrieve them.

I capture the full active `sanity` ruleset (ID `21250292`), other applicable
rulesets, branch protection and tag restrictions. The captured `sanity` ruleset
has a non-fast-forward restriction on my default branch and an empty bypass
list. Its pull request and required status checks also apply to updates of
`main`. I have the owner review the exact temporary settings for all affected
rules and the restoration commands, and name the operator who applies them.
I confirm that the write freeze also covers merges and automations. I record
the state of every workflow that can publish
or qualify a release from a moved tag, including `pre-release-examples.yml`,
`release-platform-matrix.yml` and `litai-sdlc.yml` on the current integration
branch. During the freeze I verify the approved suppression is in effect before
updating refs. I compare release IDs, tag pins, asset digests and any source
attestations with the pre-cutover snapshot.

I verify the off-remote backup can restore the exact original refs. I confirm
the host can accept the planned atomic update and rollback, including pack size,
immutable tags and the expected old object retention. I stop at a rejected
lease, unsupported atomic push or blocked tag. A different cutover method needs
a new owner-reviewed plan that specifies partial-update recovery and maintains
the write freeze. I keep hosted pull refs and the Dolt ref outside the update.

I apply the original plan's per-ref leases against the frozen OIDs only in the
owner-authorized window. I reconcile the published refs and run the fresh
GitHub clone, fixture and smoke checks before restoring the saved protection and
workflow settings. I record hosted retention separately from the ordinary clone
measurement and keep the maintenance freeze in effect if publication fails
verification.
