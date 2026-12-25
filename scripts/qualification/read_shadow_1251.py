#!/usr/bin/env python3
"""I verify the component receipt offline and print each original gate result."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

COUNTS = {"completion": 13, "imports": 10, "vm": 6, "bytecode": 42,
          "late-reap": 3, "ownership": 2, "source-c-imports": 20}
PRODUCERS = {"bin/nano_virt", "bin/nano_vm", "bin/nanoisa", "bin/nvm2c", "bin/nanoc_c"}
PRIOR = b"I retain the prior output after late completion.\n"


def check(condition, detail):
    if not condition:
        raise SystemExit(f"I cannot verify {detail}.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root, expected_sum, expected_source):
    sums = root / "SHA256SUMS"
    manifest_hash = digest(sums)
    if expected_sum:
        check(manifest_hash == expected_sum, "the external manifest SHA-256")
    hashes = {}
    for line in sums.read_text().splitlines():
        recorded, name = line.split("  ", 1)
        path = root / name
        check(path.resolve().is_relative_to(root) and name not in hashes, name)
        check(path.is_file() and not path.is_symlink() and digest(path) == recorded, name)
        hashes[name] = recorded
    actual = {str(path.relative_to(root)) for path in root.rglob("*")
              if path.is_file() and not path.is_symlink()}
    check(actual == hashes.keys() | {"SHA256SUMS"}, "the complete product inventory")
    receipt = json.loads((root / "result.json").read_text())
    if expected_source:
        check(receipt["source"] == expected_source, "the external source pin")
    with tarfile.open(root / "source.tar") as tar:
        check(tar.pax_headers.get("comment") == receipt["source"], "the source archive pin")
        archive_hashes = {
            member.name: hashlib.file_digest(tar.extractfile(member), "sha256").hexdigest()
            for member in tar if member.isfile()
        }
    check(archive_hashes == receipt["source_before"] == receipt["source_after"], "the source guard")
    check(receipt["tools_before"] == receipt["tools_after"], "the host tool guard")
    images = receipt["images_before"]
    check(images == receipt["images_after"], "the producer image guard")
    if images:
        check(images.keys() == PRODUCERS, "the five actual producer images")
        check(all(hashes.get(name) == checksum for name, checksum in images.items()),
              "the five published producer hashes")
        for name in PRODUCERS:
            with (root / name).open("rb") as stream:
                check(stream.read(4) == b"\x7fELF", name)
    print(f'I verify {receipt["source"]} ({receipt["profile"]}), manifest {manifest_hash}.')
    if receipt["profile"] == "san":
        check(receipt["sanitizers"] == {"ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                                       "UBSAN_OPTIONS": "halt_on_error=1"}, "fatal LSan/UBSan settings")
    commands = receipt["commands"]
    for name, count in COUNTS.items():
        if name not in commands:
            print(f"I have no {name} result.")
            continue
        err = (root / f"{name}.stderr").read_text(errors="replace")
        match = re.search(rf"^Ran {count} tests? in .*\n\n(.*)$", err, re.M)
        status = match[1] if match else "incomplete cohort"
        clean = not any(report in err for report in ("LeakSanitizer", "AddressSanitizer", "runtime error:"))
        if commands[name]["exit"] == 0:
            ok = status == "OK" or (name == "ownership" and status == "OK (skipped=1)")
            check(ok and clean, name)
        print(f'I ran {name} ({count} expected). {status}, exit {commands[name]["exit"]}.')
    observations = root / "observations"
    branches = {}
    for record in sorted(observations.glob("shadow-reap-*/*/process.json")):
        data = json.loads(record.read_text())
        if "observations" not in data:
            continue
        consumer = record.parent.name
        state = data["observations"]
        if "child_finished_monotonic" not in state:
            print(f"I have an incomplete late-reap observation for {consumer}.")
            continue
        elapsed = state["child_finished_monotonic"] - state["parent_stopped_monotonic"]
        error = record.with_name("stderr").read_bytes()
        check(elapsed > 1 and data["deadline_seconds"] == 1 and data["returncode"] == 1
              and b"after 1 seconds" in error, f"{consumer} late-reap refusal")
        if consumer != "runtime":
            check(record.with_name("product").read_bytes() == PRIOR, f"{consumer} prior output")
        branches[consumer] = elapsed
        print(f"I reject {consumer} clean completion {elapsed:.3f} s after the parent stop.")
    if commands.get("late-reap", {}).get("exit") == 0:
        check(branches.keys() == {"cseed", "nanovirt", "runtime"}, "all late-reap observations")
    product_ok = all(commands.get(name, {}).get("exit") == 0
                     for name in ("emit", "dump", "verify", "execute"))
    if product_ok:
        print(f'I emitted, dumped, verified and ran pub-extern.nvm, SHA-256 {hashes["pub-extern.nvm"]}.')
    gates_passed = product_ok and all(commands.get(name, {}).get("exit") == 0 for name in COUNTS)
    check(receipt["component_passed"] == gates_passed, "declared component status")
    print("I pass the component gates." if gates_passed else "I retain a partial component result.")
    return gates_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--source")
    parser.add_argument("--require-pass", action="store_true")
    args = parser.parse_args()
    passed = verify(args.receipt.resolve(), args.manifest_sha256, args.source)
    raise SystemExit(1 if args.require_pass and not passed else 0)
