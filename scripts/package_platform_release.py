#!/usr/bin/env python3
"""I package one release platform's toolchain as an archive plus SHA256SUMS.

The layout mirrors scripts/package-deb.sh (/usr/lib/nanolang): the C reference
compiler resolves its runtime from the directory above bin/, so I ship

  nanolang-<release>-<platform>/
    bin/          nanoc, nanoc_c, nanoc-ffi, nano, nano_virt, nano_vm (+ .exe)
    src/ modules/ std/ stdlib/ include/   runtime sources and modules (git-tracked)
    LICENSE README.md CHANGELOG.md PLATFORM.md

and write SHA256SUMS (sha256sum format) for the archive beside it. On Windows
the archive is a zip and PLATFORM.md states the runtime requirements (a clang
and a POSIX sh, as in MSYS2 CLANGARM64). I verify the checksum file against
the archive before I exit 0.

Usage:
  package_platform_release.py --platform windows-arm64 --release v5.2.0 \
      --format zip --out dist/
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import struct
import sys
import tarfile
import calendar
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_BINS = ("nanoc", "nanoc_c", "nanoc-ffi", "nano", "nano_virt", "nano_vm")
TREES = ("src", "modules", "std", "stdlib", "include")
DOCS = ("LICENSE", "README.md", "CHANGELOG.md")
# Deterministic archive timestamps (zip cannot store dates before 1980).
EPOCH = (2026, 1, 1, 0, 0, 0)

PLATFORM_NOTES = {
    "windows": """# NanoLang {release} for Windows ARM64

I ship my C reference compiler, FFI binding generator, interpreter, NanoVirt
and NanoVM as native Windows ARM64 executables. Keep `nano_ffi_runtime.dll`
beside my executables and keep the import library under `lib/windows/`.

I build programs using clang and a POSIX shell. Open an MSYS2 CLANGARM64
shell and install my compiler and native module dependencies.

    pacman -S mingw-w64-clang-aarch64-clang mingw-w64-clang-aarch64-libffi \\
              mingw-w64-clang-aarch64-dlfcn mingw-w64-clang-aarch64-libsystre
    export CC=clang
    ./bin/nanoc.exe --version

I use `NANO_SH` to select a particular POSIX shell when needed. My Windows
process-group API uses jobs. A termination request stops the job and my wait
API reports the requested signal as a negative exit status.

My isolated FFI coprocess, VM daemon, and service-shadow support on Windows
are tracked under #1716.
""",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_pe_machine(path: Path) -> int | None:
    with path.open("rb") as image:
        if image.read(2) != b"MZ":
            return None
        image.seek(0x3C)
        offset = image.read(4)
        if len(offset) != 4:
            return None
        image.seek(struct.unpack("<I", offset)[0])
        header = image.read(6)
        if len(header) != 6 or header[:4] != b"PE\0\0":
            return None
        return struct.unpack_from("<H", header, 4)[0]


def find_bin(root: Path, name: str) -> Path | None:
    for candidate in (root / "bin" / f"{name}.exe", root / "bin" / name):
        if candidate.is_file():
            return candidate
    return None


def tracked_files(root: Path) -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", *TREES], cwd=root, check=True,
                             stdout=subprocess.PIPE).stdout
        files = [f for f in out.decode("utf-8").split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        files = []
        for tree in TREES:
            for p in (root / tree).rglob("*"):
                if p.is_file():
                    files.append(p.relative_to(root).as_posix())
    return sorted(f for f in files if (root / f).is_file())


def collect(root: Path, platform: str, release: str) -> list[tuple[str, bytes | Path, int]]:
    """Return (archive path, source, mode) entries in a stable order."""
    entries: list[tuple[str, bytes | Path, int]] = []
    missing = []
    for name in REQUIRED_BINS:
        found = find_bin(root, name)
        if not found:
            missing.append(name)
            continue
        entries.append((f"bin/{found.name}", found, 0o755))
    if missing:
        raise SystemExit(f"package: missing built binaries in bin/: {', '.join(missing)}")
    if platform.startswith("windows-"):
        for rel in ("bin/nano_ffi_runtime.dll", "lib/windows/libnano_ffi_runtime.dll.a"):
            source = root / rel
            if not source.is_file():
                raise SystemExit(f"I could not package the Windows FFI runtime. Missing {rel}.")
            entries.append((rel, source, 0o755 if rel.endswith(".dll") else 0o644))
    for rel in tracked_files(root):
        mode = 0o755 if os.access(root / rel, os.X_OK) and not rel.endswith((".c", ".h")) else 0o644
        entries.append((rel, root / rel, mode))
    for doc in DOCS:
        if (root / doc).is_file():
            entries.append((doc, root / doc, 0o644))
    os_name = platform.split("-", 1)[0]
    note = PLATFORM_NOTES.get(os_name)
    if note:
        entries.append(("PLATFORM.md", note.format(release=release).encode("utf-8"), 0o644))
    manifest = {"release": release, "platform": platform,
                "binaries": [e[0] for e in entries if e[0].startswith("bin/")]}
    entries.append(("RELEASE.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"), 0o644))
    return entries


def _data(source: bytes | Path) -> bytes:
    return source if isinstance(source, bytes) else Path(source).read_bytes()


def write_zip(dest: Path, prefix: str, entries) -> None:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel, source, mode in entries:
            info = zipfile.ZipInfo(f"{prefix}/{rel}", date_time=EPOCH)
            info.external_attr = (0o100000 | mode) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, _data(source))


def write_tar_gz(dest: Path, prefix: str, entries) -> None:
    mtime = calendar.timegm(EPOCH)
    with open(dest, "wb") as raw:
        import gzip
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=mtime) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as t:
                for rel, source, mode in entries:
                    data = _data(source)
                    info = tarfile.TarInfo(f"{prefix}/{rel}")
                    info.size = len(data)
                    info.mode = mode
                    info.mtime = mtime
                    info.uid = info.gid = 0
                    info.uname = info.gname = "root"
                    t.addfile(info, io.BytesIO(data))


def verify_sums(sums: Path) -> list[str]:
    problems = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.lstrip("*")
        target = sums.parent / name
        if not target.is_file():
            problems.append(f"{name}: missing")
        elif sha256(target) != digest:
            problems.append(f"{name}: checksum mismatch")
    return problems


def package(root: Path, platform: str, release: str, fmt: str, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"nanolang-{release}-{platform}"
    entries = collect(root, platform, release)
    dest = out / f"{prefix}.{fmt}"
    (write_zip if fmt == "zip" else write_tar_gz)(dest, prefix, entries)
    digest = sha256(dest)
    sums = out / "SHA256SUMS"
    lines = []
    if sums.is_file():
        lines = [l for l in sums.read_text(encoding="utf-8").splitlines()
                 if l.strip() and not l.rstrip().endswith(dest.name)]
    lines.append(f"{digest}  {dest.name}")
    sums.write_text("\n".join(sorted(lines, key=lambda l: l.split()[-1])) + "\n", encoding="utf-8")
    problems = verify_sums(sums)
    if problems:
        raise SystemExit("package: SHA256SUMS does not verify: " + "; ".join(problems))
    return {"archive": dest.name, "sha256": digest, "bytes": dest.stat().st_size,
            "entries": len(entries), "sha256sums": sums.name,
            "binaries": [e[0] for e in entries if e[0].startswith("bin/")]}


def stage(root: Path, platform: str, release: str, dest: Path) -> dict:
    """Materialize a complete relocatable release prefix into dest."""
    entries = collect(root, platform, release)
    dest.mkdir(parents=True, exist_ok=True)
    for rel, source, mode in entries:
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        data = _data(source)
        target.write_bytes(data)
        if os.name != "nt":
            os.chmod(target, mode)
    if platform == "windows-arm64":
        for rel, _source, _mode in entries:
            if rel.startswith("bin/") and rel.endswith((".exe", ".dll")):
                machine = read_pe_machine(dest / rel)
                if machine != 0xAA64:
                    raise SystemExit(
                        f"I require a Windows ARM64 PE image (0xAA64) for {rel}, found {machine!r}."
                    )
    return {"stage_dir": str(dest), "entries": len(entries),
            "binaries": [e[0] for e in entries if e[0].startswith("bin/")]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", required=True)
    ap.add_argument("--release", required=True)
    ap.add_argument("--format", choices=("zip", "tar.gz"))
    ap.add_argument("--out")
    ap.add_argument("--stage-dir", help="materialize the relocatable prefix into this directory")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)
    if not args.stage_dir and not (args.format and args.out):
        ap.error("provide --stage-dir or both --format and --out")
    root = Path(args.root).resolve()
    result: dict = {}
    if args.stage_dir:
        result["staged"] = stage(root, args.platform, args.release, Path(args.stage_dir))
    if args.format and args.out:
        result.update(package(root, args.platform, args.release, args.format, Path(args.out)))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
