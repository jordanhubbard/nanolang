#!/usr/bin/env python3
"""I restore the published #1234 provider inputs and record the replay."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import posixpath
import shutil
import stat
import subprocess
import tempfile


RECEIPT = "bd0164d7eb2b0b315af455ca99297540d53a85ea"
TOOL_RECEIPT = "92b24e553ba74a728e825c4350a8aa1f4f8ff3ba"
EVIDENCE = "docs/evidence"
CARRIER = f"{EVIDENCE}/carrier-source-cost-linux-20261123/manifest.json"
TOOL_MANIFEST = f"{EVIDENCE}/fresh-providers-linux-20261124/manifest.json"
TOOL_RESULT = "journal/repaired/result.json"
JOURNAL = "journal/provider-recovery-20261123/"
LINK_STDERR = "journal/carrier-walk-index-20261123/normal-walk-link.stderr"
IDENTITY_FIELDS = ("artifact", "bytes", "sha256", "compressed_sha256")
NATIVE_PATH = "/usr/bin:/bin:/home/jkh/.cargo/bin"
NATIVE_COMMANDS = ("cc", "as", "ld", "ar", "make", "strace")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def git(*args, **kwargs):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1")
    return subprocess.check_output(["git", *args], env=env, **kwargs)


class Archive:
    def __init__(self, fetch_missing, revision=RECEIPT):
        self.fetch_missing = fetch_missing
        self.revision = revision
        self.objects = {}
        try:
            git("cat-file", "-e", f"{revision}^{{commit}}", stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            require(fetch_missing, f"I lack my pinned receipt {revision}; use --fetch-missing")
            git("-c", "remote.origin.promisor=true", "fetch", "--no-tags", "--depth=1",
                "--filter=blob:none", "origin", revision)

    def prepare(self, paths):
        paths = sorted(set(paths) - self.objects.keys())
        if not paths:
            return
        listing = git("ls-tree", "-rz", self.revision, "--", *paths)
        objects = {}
        for entry in listing.rstrip(b"\0").split(b"\0") if listing else ():
            header, path = entry.split(b"\t", 1)
            _, kind, oid = header.decode().split()
            require(kind == "blob", f"I expected a Git blob for {path!r}")
            objects[path.decode()] = oid
        require(set(paths) == objects.keys(), f"I lack Git paths: {set(paths) - objects.keys()}")
        # I enumerate local objects so Git 2.43 never looks up a promised blob
        # before I can submit the entire missing set in one fetch.
        local = git("cat-file", "--batch-all-objects", "--unordered",
                    "--batch-check=%(objectname)").decode().splitlines()
        missing = sorted(set(objects.values()).difference(local))
        if missing:
            require(self.fetch_missing, f"I lack {len(missing)} Git blobs; use --fetch-missing")
            git("-c", "fetch.negotiationAlgorithm=noop", "-c", "remote.origin.promisor=true",
                "fetch", "origin",
                "--no-tags", "--no-write-fetch-head", "--no-recurse-submodules",
                "--filter=blob:none", "--stdin", input=("\n".join(missing) + "\n").encode())
        self.objects.update(objects)

    def read(self, path):
        return git("cat-file", "blob", self.objects[path])

    def manifest(self, path):
        return {row["path"]: row for row in json.loads(self.read(path))["files"]}

    def raw(self, manifest, row):
        member = member_path(manifest, row)
        compressed = self.read(member)
        require(sha256(compressed) == row["compressed_sha256"],
                f"I refuse a compressed digest mismatch for {member}")
        raw = gzip.decompress(compressed)
        require(len(raw) == row["bytes"] and sha256(raw) == row["sha256"],
                f"I refuse a raw identity mismatch for {member}")
        return raw


def member_path(manifest, row):
    member = posixpath.normpath(posixpath.join(posixpath.dirname(manifest), row["artifact"]))
    require(member.startswith(EVIDENCE + "/"), f"I refuse a member outside my evidence tree: {member}")
    return member


def retained_relative(logical):
    path = PurePosixPath(logical)
    require(logical.startswith("/tmp/nano-") and str(path) == logical and ".." not in path.parts,
            f"I refuse an invalid logical path: {logical}")
    return "inputs/" + logical[1:]


def publish(path, payload, mode=0o600):
    """I install complete bytes without replacing an existing destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, scratch = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            os.fchmod(output.fileno(), mode)
            output.write(payload)
        try:
            os.link(scratch, path)
        except FileExistsError:
            require(stat.S_ISREG(path.lstat().st_mode) and path.read_bytes() == payload,
                    f"I refuse to overwrite a mismatching artifact: {path}")
    finally:
        os.unlink(scratch)


def map_input(root, mapping, operand):
    require(operand in mapping, f"I have no published input for {operand}")
    row = mapping[operand]
    path = root / row["retained_relative"]
    require(path.is_file() and not path.is_symlink(), f"I lack my retained input: {path}")
    data = path.read_bytes()
    require(len(data) == row["bytes"] and sha256(data) == row["sha256"],
            f"I refuse a retained digest mismatch for {path}")
    return str(path)


def publish_checksums(report):
    checksums = "".join(f"{sha256(path.read_bytes())}  {path.relative_to(report)}\n"
                        for path in sorted(report.rglob("*"))
                        if path.is_file() and path != report / "SHA256SUMS")
    publish(report / "SHA256SUMS", checksums.encode())


def restore_toolchain(root, archive):
    archive.prepare([TOOL_MANIFEST])
    records = archive.manifest(TOOL_MANIFEST)
    result = records[TOOL_RESULT]
    archive.prepare([member_path(TOOL_MANIFEST, result)])
    receipt = json.loads(archive.raw(TOOL_MANIFEST, result))
    pins = receipt["tools"]
    require(len(pins) == 22 and pins == receipt["tools_after"],
            "I require all 22 original tool digests before and after the build.")

    rows = {path: records["provider/" + path] for path in pins}
    archive.prepare(member_path(TOOL_MANIFEST, row) for row in rows.values())
    mapping = {}
    for logical, row in sorted(rows.items()):
        path = PurePosixPath(logical)
        require(logical.startswith("/") and not logical.startswith("//") and
                str(path) == logical and ".." not in path.parts and path.name,
                f"I refuse an invalid tool path: {logical}")
        require(row["sha256"] == pins[logical], f"I refuse a mismatching tool pin: {logical}")
        relative = "toolchain/inputs/" + logical[1:]
        publish(root / relative, archive.raw(TOOL_MANIFEST, row))
        mapping[logical] = {"source_path": row["path"], "retained_relative": relative,
                            **{key: row[key] for key in IDENTITY_FIELDS}}
    for logical in mapping:
        map_input(root, mapping, logical)

    report = root / "toolchain" / "journal"
    publish(report / "mapping.json", json_bytes({
        "receipt": archive.revision, "manifest": TOOL_MANIFEST,
        "original_result": {key: result[key] for key in ("path", *IDENTITY_FIELDS)},
        "inputs": mapping,
    }))
    publish_checksums(report)
    return mapping


def admit_native_toolchain(root, mapping):
    """I check the host tools in place before any qualification build."""
    report = root / "toolchain" / "admission"
    env = dict(os.environ, PATH=NATIVE_PATH)
    system, machine = platform.system(), platform.machine()
    native = system == "Linux" and machine == "aarch64"
    failures = []
    active = {}
    program_paths = {}
    loader_paths = {}
    if not native:
        failures.append(f"I require native Linux AArch64. This host reports {system} {machine}.")
    for logical, row in mapping.items():
        path = Path(logical)
        actual = {"expected_sha256": row["sha256"], "expected_bytes": row["bytes"]}
        try:
            payload = path.read_bytes()
            actual.update(resolved=str(path.resolve()), sha256=sha256(payload), bytes=len(payload))
            if (actual["sha256"], actual["bytes"]) != (row["sha256"], row["bytes"]):
                failures.append(f"I refuse a mismatching host tool or library: {logical}")
        except OSError as exc:
            actual["error"] = str(exc)
            failures.append(f"I cannot read my host tool or library: {logical}")
        active[logical] = actual

    def select(label, name, expected):
        selected = shutil.which(name, path=NATIVE_PATH)
        program_paths[label] = {"selected": selected, "expected": expected}
        if selected is None or Path(selected).resolve() != Path(expected).resolve():
            failures.append(f"I refuse the selected {label}: {selected}")

    def inspect(label, args):
        try:
            result = subprocess.run(args, cwd=root / "outputs", env=env, capture_output=True,
                                    text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(f"I cannot inspect {label}: {exc}")
            return ""
        publish(report / (label + ".stdout"), result.stdout.encode())
        publish(report / (label + ".stderr"), result.stderr.encode())
        if result.returncode:
            failures.append(f"My {label} inspection exits {result.returncode}.")
        return result.stdout

    for name in NATIVE_COMMANDS:
        select("PATH-" + name, name, "/usr/bin/" + name)

    if not failures:
        drivers = ["/usr/bin/" + name for name in NATIVE_COMMANDS if name != "strace"]
        for name in ("as", "ld", "cc1", "collect2"):
            expected, = (path for path in mapping if Path(path).name == name)
            program = inspect("gcc-" + name, ["/usr/bin/cc", "-print-prog-name=" + name]).strip()
            select("gcc-" + name, program, expected)
            if name in ("cc1", "collect2"):
                drivers.append(expected)
        libraries = set(mapping) - set(drivers) - {"/usr/bin/strace"}
        loaded = set()
        for driver in drivers:
            output = inspect("ldd-" + Path(driver).name, ["/usr/bin/ldd", driver])
            paths = {word for word in output.split() if word.startswith("/")}
            if "not found" in output or not paths:
                failures.append(f"I could not resolve the recorded loader closure for {driver}.")
            loader_paths[driver] = sorted(paths)
            loaded.update(paths)
        if loaded != libraries:
            failures.append(f"My loader closure differs. Missing {sorted(libraries - loaded)}. "
                            f"Unexpected {sorted(loaded - libraries)}.")

    publish(report / "admission.json", json_bytes({
        "tool_receipt": TOOL_RECEIPT,
        "toolchain_mapping_sha256": sha256((root / "toolchain/journal/mapping.json").read_bytes()),
        "system": system, "machine": machine, "path": NATIVE_PATH, "result": "refused" if failures else "pass",
        "failures": failures, "active": active, "selected_programs": program_paths,
        "loader_paths": loader_paths,
    }))
    publish_checksums(report)
    if failures:
        raise SystemExit(f"I refuse native qualification on this host. See {report / 'admission.json'}.")


def controls(root, mapping, lexer):
    logical_args = ["readelf", "-h", lexer]
    actual_args = [*logical_args[:2], map_input(root, mapping, logical_args[2])]
    readelf = subprocess.run(actual_args, capture_output=True, text=True, timeout=10)
    require(readelf.returncode == 0 and "AArch64" in readelf.stdout,
            f"I could not read the archived AArch64 lexer header: {readelf.stderr}")
    logs = {"readelf": {"logical_args": logical_args, "actual_args": actual_args,
                       "exit": readelf.returncode, "stdout": readelf.stdout, "stderr": readelf.stderr}}

    target = root / "outputs" / "overwrite-control"
    publish(target, b"prior bytes\n")
    cases = [
        ("missing_mapping", "no published input", lambda: map_input(root, mapping, lexer + ".missing")),
        ("missing_file", "lack my retained input",
         lambda: map_input(root / "outputs", mapping, lexer)),
        ("mismatching_destination", "refuse to overwrite",
         lambda: publish(target, b"replacement bytes\n")),
        ("tampered_input", "retained digest mismatch",
         lambda: map_input(root, {lexer: dict(mapping[lexer], retained_relative="outputs/overwrite-control",
                                            bytes=target.stat().st_size)}, lexer)),
    ]
    for label, diagnostic, call in cases:
        try:
            call()
        except ValueError as exc:
            require(diagnostic in str(exc), f"I got a different refusal for {label}: {exc}")
            logs[label] = {"refusal": str(exc)}
        else:
            raise ValueError(f"I expected a refusal for {label}")
    require(target.read_bytes() == b"prior bytes\n", "My overwrite control lost the original bytes")
    logs["preserved_bytes_sha256"] = sha256(target.read_bytes())
    return logs


def replay(root, filesystem, archive):
    archive.prepare([CARRIER])
    carrier = archive.manifest(CARRIER)
    journal = {name: row for name, row in carrier.items() if name.startswith(JOURNAL)}
    require(len(journal) == 12, "I expected twelve original recovery journal records")
    originals = {**journal, LINK_STDERR: carrier[LINK_STDERR]}
    archive.prepare(member_path(CARRIER, row) for row in originals.values())
    original_bytes = {name: archive.raw(CARRIER, row) for name, row in originals.items()}

    def original_json(name):
        return json.loads(original_bytes[JOURNAL + name + ".json"])

    absent = original_json("missing")
    require(len(absent["observed"]) == 3 and all(not item["exists"] for item in absent["observed"]),
            "I lack the three recorded absences")
    require(absent["deletion_performed"] is False and absent["nas_action"] is False,
            "My historical observation record differs")
    guards = original_json("baseline-guards")
    require(guards["checked"] == 324 and guards["bad"] == [], "My original baseline guards differ")

    available = original_json("available")
    old_root = Path(guards["root"])
    extras = original_json("extras")
    require(len(available) == 1957 and len(extras) == 1 and not available.keys() & extras.keys(),
            "My published provider inventory differs")
    lexer, extra = next(iter(extras.items()))
    lexer_manifest = extra["manifest"]
    sources = {logical: f"{EVIDENCE}/{row['manifest'].split('/docs/evidence/', 1)[1]}"
               for logical, row in available.items()}
    sources[lexer] = lexer_manifest
    archive.prepare(sources.values())
    manifests = {manifest: archive.manifest(manifest) for manifest in set(sources.values())}
    old_mapping = original_json("restored")["mapping"]
    require(old_mapping.keys() == available.keys(), "My original mapping has a different inventory")
    mapping = {}
    for logical, manifest in sorted(sources.items()):
        relative = retained_relative(logical)
        record = manifests[manifest]["provider/" + logical]
        if logical != lexer:
            require(record == available[logical]["record"], f"My source manifest differs for {logical}")
        old = extra if logical == lexer else old_mapping[logical]
        require(old["path"] == str(old_root / relative)
                and all(old[key] == record[key] for key in ("bytes", "sha256")),
                f"My original retained mapping differs for {logical}")
        if logical == lexer:
            require(record["artifact"] == extra["artifact"], "My original lexer artifact differs")
        mapping[logical] = {"manifest": manifest, "source_path": record["path"],
                            "retained_relative": relative,
                            **{key: record[key] for key in IDENTITY_FIELDS}}

    prototype = original_json("prototype-inventory")
    recovered = set(prototype["archive_recovered"])
    unrecovered = set(prototype["unrecovered"])
    require(len(recovered) == 410 and len(unrecovered) == 104
            and recovered <= mapping.keys() and not unrecovered & mapping.keys(),
            "My prototype inventory differs")

    archive.prepare(member_path(row["manifest"], row) for row in mapping.values())
    verified = {}
    sizes = {}
    for logical, row in mapping.items():
        manifest = row["manifest"]
        key = (member_path(manifest, row), row["compressed_sha256"], row["sha256"], row["bytes"])
        if key in verified:
            raw = verified[key].read_bytes()
            require(len(raw) == row["bytes"] and sha256(raw) == row["sha256"],
                    f"I refuse a previously restored artifact with different bytes: {verified[key]}")
        else:
            raw = archive.raw(manifest, row)
        target = root / row["retained_relative"]
        publish(target, raw, mode=0o700 if logical == lexer else 0o600)
        verified[key] = target
        sizes[row["sha256"]] = row["bytes"]
    for logical in mapping:
        map_input(root, mapping, logical)
    require(len(sizes) == 792 and sum(sizes.values()) == 356512956,
            "My unique restored bytes differ")

    report = root / "journal"
    for name in (*[JOURNAL + value for value in ("missing.json", "baseline-guards.json",
                                                 "retained-storage.json", "prototype-inventory.json")],
                 LINK_STDERR):
        publish(report / "original" / Path(name).name, original_bytes[name])
    publish(report / "mapping.json", json_bytes({"receipt": RECEIPT, "inputs": mapping}))
    publish(report / "controls.json", json_bytes(controls(root, mapping, lexer)))
    summary = {"receipt": RECEIPT, "root": str(root), "filesystem": filesystem,
               "worker": os.uname().machine, "journal_records_verified": len(journal),
               "historical_baseline_guards": guards["checked"], "inputs": len(mapping),
               "compressed_identities_verified": len(verified), "unique_raw_digests": len(sizes),
               "unique_raw_bytes": sum(sizes.values()), "unrecovered": len(unrecovered)}
    publish(report / "summary.json", json_bytes(summary))
    publish_checksums(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-missing", action="store_true",
                        help="I fetch missing pinned Git blobs from origin in batches.")
    toolchain = parser.add_mutually_exclusive_group()
    toolchain.add_argument("--restore-toolchain", action="store_true",
                           help="I also retain the archived AArch64 tools and libraries as input files.")
    toolchain.add_argument("--admit-native-toolchain", action="store_true",
                           help="I restore only the toolchain and check the original pins on a native host.")
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="nanolang-1234-", dir="/var/tmp"))
    print(root, flush=True)
    mounts = subprocess.check_output(
        ["findmnt", "--json", "--target", str(root), "--output", "SOURCE,FSTYPE,TARGET"],
        text=True,
    )
    filesystem, = json.loads(mounts)["filesystems"]
    require(filesystem["fstype"] == "ext4" and filesystem["source"].startswith("/dev/"),
            f"I require host-local ext4 for {root}: {filesystem}")
    (root / "outputs").mkdir()
    if args.admit_native_toolchain:
        mapping = restore_toolchain(root, Archive(args.fetch_missing, TOOL_RECEIPT))
        admit_native_toolchain(root, mapping)
        print(f"I admit the active host tools. My receipt is in {root / 'toolchain' / 'admission'}.")
        return
    replay(root, filesystem, Archive(args.fetch_missing))
    print(f"I verified my published provider replay. My receipts are in {root / 'journal'}.")
    if args.restore_toolchain:
        restore_toolchain(root, Archive(args.fetch_missing, TOOL_RECEIPT))
        print(f"I verified 22 archived tool paths. My mapping is in {root / 'toolchain' / 'journal'}.")


if __name__ == "__main__":
    main()
