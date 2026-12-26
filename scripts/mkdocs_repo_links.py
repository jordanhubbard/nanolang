"""MkDocs hook: resolve my repository links that leave `docs/`.

My Markdown under `docs/` is written for GitHub, where a link such as
`../examples/README.md` or `../formal/` resolves inside the repository. The
MkDocs site only publishes `docs/`, so those links would be broken there and
`mkdocs build --strict` refuses them. This hook rewrites, at build time only:

* a relative link whose target exists in the repository but outside `docs/`
  to its GitHub `blob/` (file) or `tree/` (directory) URL on `main`;
* a relative link to a directory inside `docs/` to that directory's
  `README.md` or `index.md` when one exists, and otherwise to its GitHub
  `tree/` URL;
* a historical `docs/evidence/` link to the pinned pre-cleanup Git tree
  when that tree contains the target.

I never rewrite a link whose target does not exist, so a genuinely broken link
still fails the strict build. Fenced and inline code is left untouched. The
source files are not modified.
"""

from __future__ import annotations

import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_BASE = "https://github.com/jordanhubbard/nanolang"
BRANCH = "main"
# Parent of the generated-evidence cleanup (#1679).
EVIDENCE_REVISION = "49e9f24abf90c28473c1c117110cdfb51d8bef7b"
EVIDENCE_ROOT = Path("docs/evidence")

# [text](target) or ![alt](target), with an optional "title". Targets with
# spaces or nested parentheses are not used by my docs.
LINK_RE = re.compile(r"(!?\[[^\]\n]*\]\()([^)\s]+)((?:\s+\"[^\"\n]*\")?\))")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)+?\1")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


@lru_cache(maxsize=1)
def _evidence_entries() -> dict[Path, str]:
    result = subprocess.run(
        ["git", "ls-tree", "-rtz", EVIDENCE_REVISION, "--", EVIDENCE_ROOT.as_posix()],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"I cannot read my archived evidence tree. "
            f"Run git fetch --depth=1 --filter=blob:none origin {EVIDENCE_REVISION}."
        )
    entries = {}
    for entry in result.stdout.split("\0"):
        if entry:
            metadata, path = entry.split("\t", 1)
            entries[Path(path)] = metadata.split()[1]
    return entries


def _github_url(path: Path, kind: str, revision: str, suffix: str) -> str:
    return f"{GITHUB_BASE}/{kind}/{revision}/{quote(path.as_posix())}{suffix}"


def rewrite_target(target: str, page_src: Path, docs_dir: Path) -> str:
    """Return the published form of one link target from page_src."""
    if not target or target.startswith(("#", "/")) or SCHEME_RE.match(target):
        return target
    path_part, hash_mark, fragment = target.partition("#")
    path_part, query_mark, query = path_part.partition("?")
    if not path_part:
        return target
    suffix = query_mark + query + hash_mark + fragment
    resolved = Path(os.path.normpath(page_src.parent / path_part))
    try:
        repo_path = resolved.relative_to(REPO_ROOT)
    except ValueError:
        return target
    if not resolved.exists():
        if repo_path == EVIDENCE_ROOT or EVIDENCE_ROOT in repo_path.parents:
            kind = _evidence_entries().get(repo_path)
            if kind in ("blob", "tree"):
                return _github_url(repo_path, kind, EVIDENCE_REVISION, suffix)
        return target
    inside_docs = resolved == docs_dir or docs_dir in resolved.parents
    if inside_docs and resolved.is_file():
        return target
    if inside_docs and resolved.is_dir():
        for index in ("README.md", "index.md"):
            if (resolved / index).is_file():
                rel = os.path.relpath(resolved / index, page_src.parent)
                return Path(rel).as_posix() + suffix
    kind = "tree" if resolved.is_dir() else "blob"
    return _github_url(repo_path, kind, BRANCH, suffix)


def rewrite_markdown(markdown: str, page_src: Path, docs_dir: Path) -> str:
    out: list[str] = []
    in_fence = False
    fence = ""
    for line in markdown.splitlines(keepends=True):
        match = FENCE_RE.match(line)
        if match:
            if not in_fence:
                in_fence, fence = True, match.group(1)
            elif match.group(1) == fence:
                in_fence = False
            out.append(line)
            continue
        if in_fence or "](" not in line:
            out.append(line)
            continue
        # Protect inline code spans, rewrite links, then restore the spans.
        spans: list[str] = []

        def stash(m: re.Match[str]) -> str:
            spans.append(m.group(0))
            return f"\x00{len(spans) - 1}\x00"

        protected = INLINE_CODE_RE.sub(stash, line)
        rewritten = LINK_RE.sub(
            lambda m: m.group(1) + rewrite_target(m.group(2), page_src, docs_dir) + m.group(3),
            protected,
        )
        out.append(re.sub(r"\x00(\d+)\x00", lambda m: spans[int(m.group(1))], rewritten))
    return "".join(out)


def on_page_markdown(markdown, page, config, files):  # noqa: D401 - MkDocs hook API
    docs_dir = Path(config["docs_dir"]).resolve()
    page_src = Path(page.file.abs_src_path).resolve()
    return rewrite_markdown(markdown, page_src, docs_dir)
