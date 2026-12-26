#!/usr/bin/env python3
"""Generate root dependency metadata for GitHub's dependency graph."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "vscode/package.json"
DEFAULT_OUTPUT = ROOT / "package.json"


def _set_json_pointer(doc: dict, pointer: str, value: str) -> None:
    if not pointer.startswith("/"):
        raise ValueError(f"invalid JSON pointer: {pointer!r}")
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer[1:].split("/")]
    node = doc
    for part in parts[:-1]:
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(f"JSON pointer {pointer!r} does not target an existing key")
    node[parts[-1]] = value


def _write_json_atomic(path: Path, data: dict, *, sort_keys: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as handle:
        json.dump(data, handle, indent=2, sort_keys=sort_keys)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def generate(version: str, source: Path = DEFAULT_SOURCE, output: Path = DEFAULT_OUTPUT,
             version_header: Path | None = None, litai_pin: Path | None = None,
             repo_root: Path | None = None) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", version):
        raise ValueError(f"invalid release version: {version}")
    extension = json.loads(source.read_text())
    package = {
        "name": "nanolang-repository",
        "version": version,
        "private": True,
        "description": "NanoLang repository dependency metadata for GitHub dependency analysis",
        "dependencies": extension.get("dependencies", {}),
        "devDependencies": extension.get("devDependencies", {}),
    }
    output = output.absolute()
    mirror_updates = {output: package}
    if litai_pin is not None:
        pin = json.loads(litai_pin.read_text(encoding="utf-8"))
        base = repo_root if repo_root is not None else ROOT
        for mirror in pin["version_authority"].get("mirrors", []):
            mirror_path = (base / mirror["path"]).absolute()
            if mirror_path not in mirror_updates:
                mirror_updates[mirror_path] = json.loads(mirror_path.read_text(encoding="utf-8"))
            _set_json_pointer(mirror_updates[mirror_path], mirror["json_pointer"], version)
    del mirror_updates[output]
    _write_json_atomic(output, package, sort_keys=True)
    if version_header is not None:
        core, separator, suffix = version.partition("-")
        major, minor, patch = (int(part) for part in core.split("."))
        header = f'''#ifndef NANOLANG_VERSION_H
#define NANOLANG_VERSION_H

#define NANOLANG_VERSION_MAJOR {major}
#define NANOLANG_VERSION_MINOR {minor}
#define NANOLANG_VERSION_PATCH {patch}
#define NANOLANG_VERSION_SUFFIX "{separator}{suffix}"

#define NANOLANG_VERSION "{version}"
#define NANOLANG_BUILD_DATE __DATE__
#define NANOLANG_BUILD_TIME __TIME__

#endif /* NANOLANG_VERSION_H */
'''
        version_header.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=version_header.parent, delete=False
        ) as handle:
            handle.write(header)
            temporary = Path(handle.name)
        os.replace(temporary, version_header)
    for mirror_path, mirror_doc in mirror_updates.items():
        _write_json_atomic(mirror_path, mirror_doc, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", help="I use the version in --output when this is omitted")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--version-header", type=Path, help="I also update the public C version header")
    parser.add_argument("--litai-pin", type=Path, help="I also update every version_authority.mirrors entry declared in this litai pin")
    parser.add_argument("--root", type=Path, help="Repository root for resolving relative mirror paths (defaults to repo root)")
    args = parser.parse_args()
    version = args.version
    if version is None:
        try:
            version = json.loads(args.output.read_text(encoding="utf-8"))["version"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"I cannot read the version from {args.output}. {exc}")
        if not isinstance(version, str):
            parser.error(f"I require a version string in {args.output}.")
    generate(version, args.source, args.output, args.version_header, args.litai_pin, args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
