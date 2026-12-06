"""I check descriptive report data; I never grant a native observation."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, BASE/filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


identity = _load("sample_identity_boundary", "identity.py")
macho = _load("sample_macho_metadata", "macho_image.py")
Refusal, require, integer = identity.Refusal, identity.require, identity.integer
MAX_REPORT = 64 * 1024 * 1024
MAX_LINE = 64 * 1024
MAX_NODES, MAX_DEPTH, MAX_IMAGES = 200000, 8192, 4096
MAIN = re.compile(r"^ {4}([1-9][0-9]*) Thread_([0-9]+) +DispatchQueue_([0-9]+): com[.]apple[.]main-thread  [(]serial[)]$")
THREAD = re.compile(r"^ {4}([1-9][0-9]*) Thread_([0-9]+)(?: +[^\r\n]+)?$")
FRAME = re.compile(r"^([ +!:|]*)([1-9][0-9]*) (.+?)  \(in ([^()\r\n]+)\)(?: \+ ([0-9.,]+))?  \[([^]\r\n]+)\]$")
IMAGE = re.compile(r"^\s*(0x[0-9a-fA-F]+) -\s*(0x[0-9a-fA-F]+)\s+\+?(.+?) \(([^()]*)\) <([0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12})> (/.+)$")
WATCHED = ("env_clear_variables", "env_reclaim_static_arrays", "env_release_value_arrays",
           "env_release_binding_value", "env_journal_clear", "nl_owned_identity_spin")


def _number(text, label, hex_value=False):
    pattern = r"0x[0-9a-fA-F]{1,16}" if hex_value else r"[0-9]{1,20}"
    require(type(text) is str and re.fullmatch(pattern, text) is not None,
            "I refuse invalid " + label)
    value = int(text, 16 if hex_value else 10)
    require(value < 2**64, "I refuse overflowing " + label)
    return value


def verified_bytes(name):
    """I read my admitted bundle; an unbound standalone caller must refuse."""
    try:
        reader=globals().get('_bundle_data')
        body=reader.verified_bytes(name)
        require(type(body) is bytes,'I refuse missing or invalid verified bundle data.')
        return body
    except Exception:
        require(False,'I refuse missing or invalid verified bundle data.')


def _contract():
    binding = json.loads(verified_bytes("sample-identity-design-binding.json"))
    for filename, key in (("design.md", "bound_design_sha256"),
                          ("sample-identity-amendment.md", "bound_amendment_sha256")):
        require(hashlib.sha256(verified_bytes(filename)).hexdigest() == binding[key],
                "I refuse changed bound sample design")
    require(binding["old_0f_observation_stays_refused"] is True and
            binding["native_execution_approved"] is False and binding["observation_accepted"] is False,
            "I refuse an inflated sample design binding")


def _inputs(image, pre_packet, post_packet, pre_context, post_context, start, end, disk, basename):
    pre, post = identity.parse_query(pre_packet), identity.parse_query(post_packet)
    pair = identity.validate_pair(pre, post, pre_context=pre_context, post_context=post_context,
                                  sample_start_ns=start, sample_end_ns=end)
    # These values come from records just validated above, not a success dict
    # or separate caller-supplied PID/path/name assertion.
    pid = pre["child"]["pid"]
    parent = pre["child"]["first_bsd"]["ppid"]
    path_hex = pre["child"]["path"]["bytes_hex"]
    require(path_hex == post["child"]["path"]["bytes_hex"], "I refuse changed native report path")
    path = bytes.fromhex(path_hex)
    require(path.rsplit(b"/", 1)[-1] == basename.encode(), "I refuse wrong fixed sample basename")
    identity.object_keys(disk, "clock realpath_before_hex realpath_after_hex realpath_before_ns realpath_after_ns "
                         "sha256_before sha256_after sha256_before_ns sha256_after_ns original_launch_ns original_terminal_ns",
                         "sample disk guard")
    require(disk["clock"] == "CLOCK_MONOTONIC", "I refuse a foreign disk-guard clock")
    for key in ("realpath_before_ns", "realpath_after_ns", "sha256_before_ns", "sha256_after_ns",
                "original_launch_ns", "original_terminal_ns"):
        integer(disk[key], key)
    require(all(type(disk[key]) is str for key in ("realpath_before_hex", "realpath_after_hex",
                "sha256_before", "sha256_after")), "I refuse untyped disk guard strings")
    require(disk["realpath_before_hex"] == disk["realpath_after_hex"] == path_hex,
            "I refuse missing controller realpath equality")
    require(disk["realpath_before_ns"] <= disk["original_launch_ns"] < pair["pre_outer_bracket_ns"][0] and
            disk["sha256_before_ns"] <= disk["original_launch_ns"] and
            disk["realpath_after_ns"] >= pair["post_outer_bracket_ns"][1] and
            pair["post_outer_bracket_ns"][1] <= disk["original_terminal_ns"] <= disk["sha256_after_ns"],
            "I refuse mistimed controller disk guards")
    try:
        metadata = macho.image_metadata(image)
    except ValueError as error:
        raise Refusal("I refuse image metadata: " + str(error)) from error
    require(disk["sha256_before"] == disk["sha256_after"] == metadata["sha256"],
            "I refuse changed on-disk sample image")
    return pid, parent, path, metadata


def _path_kind(reported, native, basename, header):
    if os.fsencode(reported) == native:
        return "literal_native_path"
    template = ("/Users/USER/*/" if header else "/Users/*/") + basename
    parts = [part for part in native.split(b"/") if part]
    require(native.startswith(b"/Users/") and len(parts) >= (4 if header else 3) and
            reported == template, "I refuse an unknown or ineligible sample privacy path")
    return "privacy_template_basename_only"


def _one(lines, predicate, label):
    positions = [i for i, line in enumerate(lines) if predicate(line)]
    require(len(positions) == 1, "I refuse missing or duplicate " + label)
    return positions[0]


def _header(lines, separator, graph, pid, parent, basename):
    expected = f"Analysis of sampling {basename} (pid {pid}) every 10 milliseconds"
    require(lines[0] == expected, "I refuse a foreign sample introduction")
    require(all(not line for line in lines[separator+1:graph]), "I refuse unexpected pre-graph text")
    header = {}
    for line in lines[1:separator]:
        if not line:
            continue
        require(":" in line, "I refuse unknown sample header grammar")
        key, value = line.split(":", 1)
        require(key not in header, "I refuse duplicate sample header fields")
        header[key] = value.strip()
    require(header.get("Process") == f"{basename} [{pid}]" and
            header.get("Parent Process") == f"{basename} [{parent}]",
            "I refuse mismatched report PID or parent")
    for key, value in (("Identifier", basename), ("Code Type", "ARM64"), ("Platform", "macOS"),
                       ("Target Type", "live task"), ("Report Version", "7"), ("Analysis Tool", "/usr/bin/sample")):
        require(header.get(key) == value, "I refuse unsupported sample " + key)
    require("Path" in header and "OS Version" in header, "I refuse incomplete sample identity header")
    return header


def _images(lines, basename, metadata, load):
    images = []
    for line in lines:
        if not line:
            continue
        match = IMAGE.fullmatch(line)
        require(match is not None, "I refuse unknown binary-image grammar")
        low, high = [_number(match[i], "image address", True) for i in (1, 2)]
        require(low <= high, "I refuse reversed binary-image range")
        images.append(dict(start=low, end=high, name=match[3], uuid=match[5].upper(), path=match[6]))
        require(len(images) <= MAX_IMAGES, "I refuse too many binary images")
    ordered = sorted(images, key=lambda row: row["start"])
    require(all(a["end"] < b["start"] for a, b in zip(ordered, ordered[1:])),
            "I refuse overlapping binary-image ranges")
    selected = [row for row in images if row["name"] == basename]
    require(len(selected) == 1, "I refuse missing or duplicate program image")
    program = selected[0]
    require(program["uuid"] == metadata["uuid"] and program["start"] == load and
            sum(row["uuid"] == metadata["uuid"] for row in images) == 1 and
            sum(row["start"] == load for row in images) == 1,
            "I refuse ambiguous program UUID or load address")
    require(load % 16384 == 0 and (load - metadata["preferred_load_address"]) % 16384 == 0,
            "I refuse unaligned sample load or slide")
    text_start, text_end = metadata["text_file_backed_vm_range"]
    slide = load - metadata["preferred_load_address"]
    runtime_text = [text_start+slide, text_end+slide]
    require(0 <= runtime_text[0] < runtime_text[1] <= 2**64,
            "I refuse overflowing sample text range")
    return program, runtime_text, images


def _pc_lists(offsets, addresses):
    pc_tokens = addresses.split(",")
    elided = pc_tokens[-1] == "..."
    if elided:
        pc_tokens.pop()
    require(pc_tokens, "I refuse missing visible frame PCs")
    pcs = [_number(token, "frame PC", True) for token in pc_tokens]
    if offsets is None:
        require(len(pcs) == 1 and not elided, "I refuse missing frame offset list")
    else:
        offset_tokens = offsets.split(",")
        offsets_elided = offset_tokens[-1] == "..."
        if offsets_elided:
            offset_tokens.pop()
        require(offsets_elided == elided and len(offset_tokens) == len(pcs),
                "I refuse inconsistent frame PC/offset lists")
        for token in offset_tokens:
            _number(token, "frame offset")
    return pcs, elided


def _tree(lines, program, text_range, basename):
    nodes, threads, stack, thread_ids = [], [], [], set()
    for line in lines:
        if not line:
            continue
        thread = THREAD.fullmatch(line)
        if thread:
            count, tid = _number(thread[1], "thread count"), _number(thread[2], "thread id")
            require(tid not in thread_ids, "I refuse duplicate thread ids")
            thread_ids.add(tid)
            require(len(thread_ids) <= MAX_NODES, "I refuse too many sample threads")
            threads.append(dict(id=tid, count=count, main=MAIN.fullmatch(line) is not None, nodes=0))
            stack = [dict(depth=4, count=count, children=0, node=None, qualified=True)]
            continue
        match = FRAME.fullmatch(line)
        require(match is not None and stack, "I refuse unknown or unowned frame grammar")
        depth, count = len(match[1]), _number(match[2], "frame count")
        require(depth >= 6 and depth % 2 == 0 and (depth-4)//2 <= MAX_DEPTH,
                "I refuse invalid frame depth")
        prefix = match[1]
        require(prefix[:6] == "      " and all(prefix[i] in " +!:|" and prefix[i+1] == " "
                for i in range(6, len(prefix), 2)), "I refuse invalid aggregate drawing columns")
        while stack and stack[-1]["depth"] >= depth:
            stack.pop()
        require(stack and depth == stack[-1]["depth"]+2, "I refuse broken tree indentation")
        parent = stack[-1]
        parent["children"] += count
        require(count <= parent["count"] and parent["children"] <= parent["count"],
                "I refuse inconsistent aggregate frame counts")
        pcs, elided = _pc_lists(match[5], match[6])
        is_program = match[4] == basename
        for pc in pcs:
            in_report = program["start"] <= pc <= program["end"]
            in_text = text_range[0] <= pc < text_range[1]
            require((in_report and in_text) if is_program else not (in_report or in_text),
                    "I refuse a program PC range or image-label mismatch")
        qualified = parent["qualified"] and not (is_program and elided)
        node_id = len(nodes)
        nodes.append(dict(parent=parent["node"], thread_id=threads[-1]["id"], count=count,
                          symbol=match[3], image=match[4], visible_pcs=pcs, addresses_elided=elided,
                          program_symbol_eligible=is_program and not elided and qualified))
        require(len(nodes) <= MAX_NODES, "I refuse too many aggregate frames")
        threads[-1]["nodes"] += 1
        stack.append(dict(depth=depth, count=count, children=0, node=node_id, qualified=qualified))
    main = [row for row in threads if row["main"]]
    require(len(main) == 1 and main[0]["nodes"] > 0, "I refuse missing or ambiguous labeled main thread")
    tid = main[0]["id"]
    eligible = [(i, node) for i, node in enumerate(nodes)
                if node["thread_id"] == tid and node["program_symbol_eligible"]]
    watched = {symbol: [i for i, node in eligible if node["symbol"] == symbol] for symbol in WATCHED}
    # A parent-index chain encodes every path without quadratic string copies.
    return nodes, threads, sorted({node["symbol"] for _, node in eligible}), watched


def _read(raw, image, *, pre_packet, post_packet, pre_context, post_context,
          sample_start_ns, sample_end_ns, disk_guard, basename):
    _contract()
    pid, parent, native_path, metadata = _inputs(image, pre_packet, post_packet, pre_context,
        post_context, sample_start_ns, sample_end_ns, disk_guard, basename)
    require(type(raw) is bytes and 0 < len(raw) <= MAX_REPORT and raw.endswith(b"\n") and b"\0" not in raw,
            "I refuse oversized, incomplete or NUL-bearing sample data")
    try:
        decoded = raw.decode("utf-8")
    except UnicodeError as error:
        raise Refusal("I refuse non-UTF8 sample data") from error
    require(not any((ord(ch) < 32 and ch != "\n") or 127 <= ord(ch) <= 159 or
                    ch in "\u2028\u2029" for ch in decoded), "I refuse non-LF sample control characters")
    lines = decoded[:-1].split("\n")
    require(all(len(line.encode("utf-8")) <= MAX_LINE for line in lines), "I refuse oversized sample lines")
    separator = _one(lines, lambda line: line == "----", "header separator")
    graph = _one(lines, lambda line: line == "Call graph:", "Call graph section")
    total = _one(lines, lambda line: line == "Total number in stack (recursive counted multiple, when >=5):", "total summary")
    top = _one(lines, lambda line: line == "Sort by top of stack, same collapsed (when >= 5):", "top summary")
    images_at = _one(lines, lambda line: line == "Binary Images:", "Binary Images section")
    require(0 < separator < graph < total < top < images_at, "I refuse reordered sample sections")
    header = _header(lines, separator, graph, pid, parent, basename)
    header_path_kind = _path_kind(header["Path"], native_path, basename, True)
    load = _number(header.get("Load Address"), "header load address", True)
    program, text_range, images = _images(lines[images_at+1:], basename, metadata, load)
    image_path_kind = _path_kind(program["path"], native_path, basename, False)
    nodes, threads, symbols, watched = _tree(lines[graph+1:total], program, text_range, basename)
    return {"kind": "sample_report_data_only", "report_sha256": hashlib.sha256(raw).hexdigest(),
            "image_sha256": metadata["sha256"], "image_uuid": metadata["uuid"],
            "derived_child_pid": pid, "derived_parent_pid": parent, "native_path_hex": native_path.hex(),
            "reported_header_path": header["Path"], "header_path_identity": header_path_kind,
            "reported_image_path": program["path"], "image_path_identity": image_path_kind,
            "os_version": header["OS Version"], "report_version": 7, "load_address": load,
            "program_image_range_inclusive": [program["start"], program["end"]],
            "slid_file_backed_text_range": text_range, "binary_image_count": len(images),
            "threads": threads, "nodes": nodes, "eligible_reported_program_symbols": symbols,
            "opaque_header_utf8": "\n".join(lines[:graph])+"\n",
            "opaque_total_summary_utf8": "\n".join(lines[total:top])+"\n",
            "opaque_top_summary_utf8": "\n".join(lines[top:images_at])+"\n",
            "watched_aggregate_path_endpoints": watched,
            "path_scope": "reported aggregate ancestry via node parents; elided program ancestry excluded",
            "provider_custody_not_checked": True, "native_execution_not_checked": True,
            "descriptive_raw_report_valid": False}


def read_product_report(raw, image, *, pre_packet, post_packet, pre_context, post_context,
                        sample_start_ns, sample_end_ns, disk_guard):
    return _read(raw, image, pre_packet=pre_packet, post_packet=post_packet,
                 pre_context=pre_context, post_context=post_context, sample_start_ns=sample_start_ns,
                 sample_end_ns=sample_end_ns, disk_guard=disk_guard, basename="nanoc_c")


def read_fixture_report(raw, image, *, pre_packet, post_packet, pre_context, post_context,
                        sample_start_ns, sample_end_ns, disk_guard):
    return _read(raw, image, pre_packet=pre_packet, post_packet=post_packet,
                 pre_context=pre_context, post_context=post_context, sample_start_ns=sample_start_ns,
                 sample_end_ns=sample_end_ns, disk_guard=disk_guard, basename="owned_fixture")
