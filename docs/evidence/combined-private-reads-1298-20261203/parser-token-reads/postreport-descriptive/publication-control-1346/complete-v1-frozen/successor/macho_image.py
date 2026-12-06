"""I read only Mach-O metadata needed to bind a descriptive sample image.

I do not verify a complete executable, execute code, or grant an observation.
My ABI fields follow Apple's EXTERNAL_HEADERS/mach-o/loader.h.
I deliberately leave CPU subtype/capability bits and file flags unqualified.
My slid ranges alone prove neither a runtime mapping nor report identity.
"""
import hashlib
import importlib.util
from pathlib import Path
import struct
import uuid

_spec = importlib.util.spec_from_file_location("macho_identity_boundary", Path(__file__).with_name("identity.py"))
_identity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_identity)
require, integer, Refusal = _identity.require, _identity.integer, _identity.Refusal


def image_metadata(raw):
    require(type(raw) is bytes and len(raw) >= 32, "I refuse a truncated Mach-O header")
    magic, cpu, subtype, kind, commands, command_bytes, flags, reserved = struct.unpack_from("<8I", raw)
    require(magic == 0xFEEDFACF and cpu == 0x0100000C and kind == 2 and reserved == 0,
            "I refuse a non-ARM64 executable Mach-O")
    require(0 < commands <= command_bytes // 8 and command_bytes % 8 == 0 and
            32 + command_bytes <= len(raw), "I refuse invalid Mach-O load-command bounds")
    limit = 32 + command_bytes
    offset = 32
    uuids, segments, segment_names = [], [], set()
    for _ in range(commands):
        require(offset + 8 <= limit, "I refuse a truncated Mach-O load command")
        command, size = struct.unpack_from("<II", raw, offset)
        require(size >= 8 and size % 8 == 0 and offset + size <= limit,
                "I refuse an invalid Mach-O command size")
        if command == 0x1B:
            require(size == 24, "I refuse an invalid LC_UUID size")
            token = raw[offset+8:offset+24]
            require(any(token), "I refuse a zero Mach-O UUID")
            uuids.append(str(uuid.UUID(bytes=token)).upper())
        elif command == 0x19:
            require(size >= 72, "I refuse a truncated LC_SEGMENT_64")
            name, vm, virtual_size, file_offset, file_size, maximum, initial, sections, segment_flags = struct.unpack_from(
                "<16sQQQQiiII", raw, offset+8)
            require(size == 72 + sections * 80, "I refuse an inconsistent Mach-O section count")
            name = name.rstrip(b"\0")
            require(name and all(32 <= b < 127 for b in name), "I refuse an invalid Mach-O segment name")
            name = name.decode("ascii")
            require(name not in segment_names, "I refuse duplicate Mach-O segment names")
            segment_names.add(name)
            require(virtual_size > 0 and vm + virtual_size <= 2**64 and
                    file_offset + file_size <= len(raw) and file_size <= virtual_size,
                    "I refuse invalid Mach-O segment ranges")
            require(0 <= initial <= maximum <= 7 and initial & ~maximum == 0,
                    "I refuse invalid Mach-O segment protections")
            segments.append(dict(name=name, vmaddr=vm, vmsize=virtual_size,
                                 fileoff=file_offset, filesize=file_size, initprot=initial))
        offset += size
    require(offset == limit, "I refuse unused Mach-O command bytes")
    require(len(uuids) == 1, "I refuse a missing or ambiguous Mach-O UUID")
    require(segments, "I refuse a Mach-O without segment metadata")
    for field, length in (("vmaddr", "vmsize"), ("fileoff", "filesize")):
        spans = sorted((s[field], s[field]+s[length]) for s in segments if s[length])
        require(all(left[1] <= right[0] for left, right in zip(spans, spans[1:])),
                "I refuse overlapping Mach-O " + field + " ranges")
    text = [s for s in segments if s["name"] == "__TEXT"]
    require(len(text) == 1 and text[0]["fileoff"] == 0 and
            text[0]["filesize"] >= limit and text[0]["initprot"] & 4,
            "I refuse an unbound Mach-O text base")
    executable = [[s["vmaddr"], s["vmaddr"]+s["filesize"]]
                  for s in segments if s["initprot"] & 4 and s["filesize"]]
    require(executable, "I refuse missing file-backed executable ranges")
    return {"kind": "arm64_macho_image_metadata", "sha256": hashlib.sha256(raw).hexdigest(),
            "uuid": uuids[0], "preferred_load_address": text[0]["vmaddr"],
            "text_file_backed_vm_range": [text[0]["vmaddr"], text[0]["vmaddr"]+text[0]["filesize"]],
            "file_backed_executable_vm_ranges": executable, "segments": segments,
            "full_executable_verification": False, "descriptive_raw_report_valid": False}


def runtime_ranges(metadata, load_address):
    integer(load_address, "sample image load address")
    require(load_address < 2**64, "I refuse an overflowing sample load address")
    slide = load_address - metadata["preferred_load_address"]
    ranges = [[start+slide, end+slide] for start, end in metadata["file_backed_executable_vm_ranges"]]
    require(all(0 <= start < end <= 2**64 for start, end in ranges),
            "I refuse overflowing slid executable ranges")
    return ranges
