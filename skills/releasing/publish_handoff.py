#!/usr/bin/env python3
"""I verify or publish an exact final candidate without closing my release root."""
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from releasing.lib.publication import Publisher, atomic_receipt, ordinary_scope


def main():
    root = Path(__file__).resolve().parents[2]
    if len(sys.argv) == 3 and sys.argv[1] == "ordinary-scope":
        try:
            ordinary_scope(root, sys.argv[2])
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
            print(f"I refuse ordinary release: {error}", file=sys.stderr)
            return 1
    if len(sys.argv) != 3 or sys.argv[1] not in {"verify", "publish"}:
        print("I require verify|publish and one external handoff file.", file=sys.stderr)
        return 2
    mode, source = sys.argv[1:]
    receipt = Path(source).absolute().with_name(
        Path(source).name + (".publication.json" if mode == "publish" else ".verification.json"))
    publisher = None
    receipt_allowed = False
    try:
        receipt_allowed = not receipt.parent.resolve().is_relative_to(root)
        publisher = Publisher(root, source)
        result = publisher.run(publish=mode == "publish")
        atomic_receipt(receipt, result)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"I refuse publication: {error}", file=sys.stderr)
        if receipt_allowed:
            try:
                atomic_receipt(receipt, {
                    "schema": 1, "state": "refused",
                    "candidate": publisher.candidate if publisher else None,
                    "root_closed": False, "coordination_closed": False,
                    "attempted": publisher.attempted if publisher else [],
                    "publication_may_have_started": bool(publisher and publisher.attempted),
                    "error": str(error),
                })
            except OSError:
                print("I could not write my refusal receipt; remote state remains authoritative.",
                      file=sys.stderr)
        return 1
    print(f"I {result['state']}; my root remains open. Receipt: {receipt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
