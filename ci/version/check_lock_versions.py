#!/usr/bin/env python3
"""Fail when a lock file names another version of an rgmin package.

The release bump runs `cargo update --workspace --offline` at the top
and in `python/`, which moves the workspace packages in `Cargo.lock` and
`python/Cargo.lock` to the new version. This reads the lock files as
TOML, so CI checks them without a Rust toolchain.
"""

import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rgmin_version as v  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOCKS = {
    "Cargo.lock": ["rgmin"],
    "python/Cargo.lock": ["rgmin", "rgmin-py"],
}


def main(argv: list[str]) -> int:
    if argv not in ([], ["--check"]):
        print("usage: check_lock_versions.py [--check]", file=sys.stderr)
        return 2
    wrong = []
    for name, packages in LOCKS.items():
        lock = tomllib.loads((ROOT / name).read_text(encoding="utf-8"))
        # Registry packages carry a source; the path packages do not.
        local = {p["name"]: p["version"] for p in lock.get("package", []) if "source" not in p}
        for package in packages:
            found = local.get(package)
            if found != v.VERSION:
                wrong.append(f"{name}: {package} is {found}, not {v.VERSION}")
    for line in wrong:
        print(line, file=sys.stderr)
    if wrong:
        print("run: cargo update --workspace --offline (at the top and in python/)", file=sys.stderr)
        return 1
    print(f"Cargo.lock and python/Cargo.lock name {v.VERSION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
