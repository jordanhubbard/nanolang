#!/usr/bin/env python3
"""Independently re-check my #1234 provider-recovery mapping from Git objects.

Read-only. I touch no /tmp or /var/tmp provider path; I only read committed
evidence blobs with `git cat-file` and compare them with each other.

Usage (from the repository root, run with `python3 -I`):
    python3 -I docs/evidence/provider-recovery-crosscheck-20261216/crosscheck.py \
        [RECOVERY_REV] [SCAN_REV]

RECOVERY_REV defaults to bd0164d7eb2b0b315af455ca99297540d53a85ea (the
published carrier-source-cost receipt). If SCAN_REV is given, I also scan every
evidence manifest.json dated 2026-11-22 or later at SCAN_REV for a recorded
digest of any unrecovered prototype provider path.
"""
import gzip
import hashlib
import json
import re
import subprocess
import sys

RECEIPT = "docs/evidence/carrier-source-cost-linux-20261123"
JOURNAL = "journal/provider-recovery-20261123/"
ROOT = "/var/tmp/nanolang-qualified-01a1fec4-20261123"


def blob(rev, path):
    return subprocess.run(["git", "cat-file", "blob", f"{rev}:{path}"],
                          capture_output=True, check=True, timeout=600).stdout


def sha(b):
    return hashlib.sha256(b).hexdigest()


def journal(rev, manifest):
    out = {}
    for f in manifest["files"]:
        if not f["path"].startswith(JOURNAL):
            continue
        z = blob(rev, f"{RECEIPT}/{f['artifact']}")
        raw = gzip.decompress(z)
        assert sha(z) == f["compressed_sha256"], f["path"]
        assert sha(raw) == f["sha256"] and len(raw) == f["bytes"], f["path"]
        out[f["path"][len(JOURNAL):]] = raw
    return out


def main():
    rev = sys.argv[1] if len(sys.argv) > 1 else "bd0164d7eb2b0b315af455ca99297540d53a85ea"
    scan = sys.argv[2] if len(sys.argv) > 2 else None
    manifest = json.loads(blob(rev, f"{RECEIPT}/manifest.json"))
    j = journal(rev, manifest)
    print(f"journal files hash-verified: {len(j)}")

    missing = json.loads(j["missing.json"])
    assert missing["deletion_performed"] is False and missing["nas_action"] is False
    assert all(o["exists"] is False for o in missing["observed"])
    storage = json.loads(j["retained-storage.json"])
    fs = storage["mount"]["filesystems"][0]
    assert storage["exit"] == 0 and fs["fstype"] == "ext4" and storage["nas_action"] is False
    guards = json.loads(j["baseline-guards.json"])
    assert guards["bad"] == [] and guards["root"] == ROOT
    print(f"absent /tmp roots: {len(missing['observed'])}; retained fs: {fs['fstype']} {fs['source']}; "
          f"baseline guards: {guards['checked']} ok")

    avail = json.loads(j["available.json"])
    restored = json.loads(j["restored.json"])
    mapping = restored["mapping"]
    proto = json.loads(j["prototype-inventory.json"])
    cache, bad, uniq = {}, [], {}
    for origin, q in avail.items():
        rel = q["manifest"].split("/docs/evidence/")[1]
        if rel not in cache:
            cache[rel] = {f["path"]: f for f in json.loads(blob(rev, f"docs/evidence/{rel}"))["files"]}
        rec, src = q["record"], cache[rel].get(q["record"]["path"])
        if src is None or any(src[k] != rec[k] for k in ("sha256", "bytes", "compressed_sha256", "artifact")):
            bad.append(("manifest", origin))
            continue
        if rec["path"] != "provider/" + origin:
            bad.append(("logical", origin))
        t = mapping.get(origin)
        if (not t or t["sha256"] != rec["sha256"] or t["bytes"] != rec["bytes"]
                or t["path"] != f"{ROOT}/inputs/{origin.lstrip('/')}"):
            bad.append(("restored", origin))
        uniq[rec["sha256"]] = rec["bytes"]
    extra = set(mapping) - set(avail)
    rec_set, un = set(proto["archive_recovered"]), set(proto["unrecovered"])
    print(f"mappings: {len(avail)} unique blobs: {len(uniq)} raw bytes: {sum(uniq.values())} "
          f"mismatches: {len(bad)} unexplained restored: {len(extra)}")
    print(f"prototype paths: {proto['logical_paths']} recovered: {len(rec_set)} unrecovered: {len(un)}")
    assert not bad and not extra
    assert len(uniq) == len(restored["blobs"]) and sum(uniq.values()) == restored["unique_bytes"]
    assert len(rec_set) + len(un) == proto["logical_paths"] and not rec_set & un
    assert rec_set <= set(avail) and not un & set(avail)
    assert all(u.startswith("/tmp/") for u in un)
    assert all(t["path"].startswith("/var/tmp/") for t in mapping.values())

    if scan:
        names = subprocess.run(["git", "ls-tree", "-r", "--name-only", scan, "docs/evidence"],
                               capture_output=True, check=True, text=True, timeout=600).stdout.split()
        dated = [n for n in names if n.endswith("/manifest.json")
                 and re.search(r"202611(2[2-9]|30)|202612", n)]
        hits = {}
        for n in dated:
            try:
                files = json.loads(blob(scan, n)).get("files", [])
            except (ValueError, subprocess.CalledProcessError):
                continue
            for f in files if isinstance(files, list) else []:
                p = f.get("path", "") if isinstance(f, dict) else ""
                if p.startswith("provider/") and "/" + p[len("provider/"):].lstrip("/") in un:
                    hits.setdefault(p, []).append((n, f.get("sha256")))
        print(f"scanned manifests at {scan[:12]}: {len(dated)}; unrecovered paths with a recorded digest: {len(hits)}")
        for p, v in sorted(hits.items()):
            print(f"  DIGEST {p} {v}")
    print("PASS")


if __name__ == "__main__":
    main()
