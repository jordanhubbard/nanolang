"""MkDocs hook: resolve my repository links that leave `docs/`.

My Markdown under `docs/` is written for GitHub, where a link such as
`../examples/README.md` or `../formal/` resolves inside the repository. The
MkDocs site only publishes `docs/`, so those links would be broken there and
`mkdocs build --strict` refuses them. This hook rewrites, at build time only:

* a relative link whose target exists in the repository but outside `docs/`
  to its GitHub `blob/` (file) or `tree/` (directory) URL on `main`;
* a relative link to a directory inside `docs/` to that directory's
  `README.md` or `index.md` when one exists, and otherwise to its GitHub
  `tree/` URL.

I never rewrite a link whose target does not exist, so a genuinely broken link
still fails the strict build. Fenced and inline code is left untouched. The
source files are not modified.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB_BASE = "https://github.com/jordanhubbard/nanolang"
BRANCH = "main"

# [text](target) or ![alt](target), with an optional "title". Targets with
# spaces or nested parentheses are not used by my docs.
LINK_RE = re.compile(r"(!?\[[^\]\n]*\]\()([^)\s]+)((?:\s+\"[^\"\n]*\")?\))")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
INLINE_CODE_RE = re.compile(r"(`+)(?:(?!\1).)+?\1")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


def _github_url(path: Path, fragment: str) -> str:
    rel = path.relative_to(REPO_ROOT).as_posix()
    kind = "tree" if path.is_dir() else "blob"
    return f"{GITHUB_BASE}/{kind}/{BRANCH}/{rel}{fragment}"


def rewrite_target(target: str, page_src: Path, docs_dir: Path) -> str:
    """Return the published form of one link target from page_src."""
    if not target or target.startswith(("#", "/")) or SCHEME_RE.match(target):
        return target
    path_part, hash_mark, fragment = target.partition("#")
    path_part, query_mark, query = path_part.partition("?")
    if not path_part:
        return target
    fragment = f"#{fragment}" if hash_mark else ""
    resolved = Path(os.path.normpath(page_src.parent / path_part))
    if not resolved.exists():
        return target
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError:
        return target
    inside_docs = resolved == docs_dir or docs_dir in resolved.parents
    if inside_docs and resolved.is_file():
        return target
    if inside_docs and resolved.is_dir():
        for index in ("README.md", "index.md"):
            if (resolved / index).is_file():
                rel = os.path.relpath(resolved / index, page_src.parent)
                return Path(rel).as_posix() + fragment
    return _github_url(resolved, fragment)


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
