#!/usr/bin/env python3
"""Write the release version into codemeta.json and .zenodo.json.

These are JSON, so they carry no cogapp markers. Each value is replaced
in place, so the hand layout of the files is kept, and the result is
parsed again to confirm it. The version and date come from
rgmin_version.py, as for the cogapp copies. `--check` fails when either
file differs.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgmin_version as v  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TREE = "https://github.com/OmniPotentRPC/rgmin/tree/v"

# (file, pattern with one group for the value, value, top-level key or None)
EDITS = {
    "codemeta.json": [
        (r'^  "version": "([^"]*)"', v.VERSION, "version"),
        (r'^  "datePublished": "([^"]*)"', v.RELEASE_DATE, "datePublished"),
    ],
    ".zenodo.json": [
        (r'^  "version": "([^"]*)"', v.VERSION, "version"),
        (r'"identifier": "' + re.escape(TREE) + r'([^"]*)"', v.VERSION, None),
    ],
}


def rendered(path: Path, edits: list) -> str:
    text = path.read_text(encoding="utf-8")
    for pattern, value, key in edits:
        found = list(re.finditer(pattern, text, re.MULTILINE))
        if len(found) != 1:
            raise ValueError(f"{path.name}: {pattern!r} matches {len(found)} times, not once")
        span = found[0].span(1)
        text = text[: span[0]] + value + text[span[1] :]
        data = json.loads(text)
        if key is not None and data[key] != value:
            raise ValueError(f"{path.name}: {key} did not take {value}")
    return text


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: sync_json_versions.py [--check]", file=sys.stderr)
        return 2
    stale = []
    for name, edits in EDITS.items():
        path = ROOT / name
        text = rendered(path, edits)
        if path.read_text(encoding="utf-8") != text:
            if argv:
                stale.append(name)
            else:
                path.write_text(text, encoding="utf-8")
                print(f"wrote {name}")
    if stale:
        print(f"version or date differs from {v.VERSION} ({v.RELEASE_DATE}) in " + ", ".join(stale), file=sys.stderr)
        return 1
    if argv:
        print(f"codemeta.json and .zenodo.json match {v.VERSION} ({v.RELEASE_DATE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
