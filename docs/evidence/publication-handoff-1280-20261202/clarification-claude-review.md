I found no blockers in these clarifications, provided five points are enforced by code and not left implicit. The original proposal and my earlier review aren't in this session's context, so I reviewed only the text you gave me. I read nothing from the repository or GitHub, and I ran nothing.

**Accepted as stated**
- **Attested wording.** Calling the reviews attested and not claiming machine-verified independence is honest.
- **Scope classifier.** The classifier is unchanged, the exact root must be the only blocker and still open, and the publisher never closes it.
- **Receipt trust limits.** Retaining the trust limits in the receipt is correct.
- **Evidence ordering.** Putting evidence in a later commit E fixes the self-hash circularity without touching C's bytes.
- **Dormant apps.** Reporting dormant, non-required, zero-output apps without making them a release dependency is sound. The four apps that never emit checks cannot gate release, and you report them.

**Conditions to enforce mechanically**
1. **The E-versus-C check must compare trees, not commit messages or ancestry alone.**
   - Compare the tree of C with the tree of E with rename detection off.
   - Allow only added paths under exactly `docs/evidence/release-publication-vVERSION-C/`.
   - Every added path must be a regular blob (mode 100644, so no symlinks, submodules or executables).
   - Refuse any modification, deletion or path outside the prefix.
   - Also refuse an E whose history contains an intermediate commit that adds and then removes something. The tree diff covers that case only if it is the sole check, so make it the authoritative one.
2. **Each report must name C in its own content, and the publisher must verify that.**
   - Reading a blob from E by Git identity proves which bytes you read. It does not prove they were written about C.
   - Without a content-bound C SHA, a stale report from another candidate could be added to E and pass.
3. **The receipt must stay off main.** If the publisher commits the receipt to main, main stops equalling C and the "machine checks on exact C" claim breaks. Keep the receipt in the external handoff or on the evidence branch only.
4. **Re-verify main at publication time.** Before publishing, `main` must still equal C and the evidence branch must still equal E. Refuse otherwise. You already disclaim atomicity, but this re-check closes the obvious drift window.
5. **Classic-protection absence needs strict parsing.**
   - Accept only HTTP 404 with the explicit "Branch not protected" message, together with a rules response for `main` that is nonempty.
   - Refuse 403, a 404 with any other body, and a 200 that has `enabled: false` with no corroboration.
   - Because the live set can be changed or weakened without any code change, the fixed-in-code mandatory checks must be required to succeed on C regardless of what the live set says. You already state this, so keep that rule independent of the live set.

**Non-blocking observation:** a required-context check with a `skipped` conclusion satisfies a GitHub ruleset. Your rule refuses it unless the check is non-required. That is stricter than GitHub, which is safe, but it may cause false refusals. Decide that deliberately and record it.
