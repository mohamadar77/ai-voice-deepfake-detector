"""Read-only check that the frozen Phase 1 files in Git are unchanged.

Usage, from the repository root: python3 .claude/skills/shared/check_frozen.py
Exits 0 if all match, 1 if a file differs, 2 if a check could not be made.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

TAG = "v0.1.0"
RECORD = "reports/evaluation_freeze_g2.json"
RECORDS = (RECORD, "reports/dev_reservation_frozen.json")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parents[3]
    status = 0

    def report(name: str, outcome: str, code: int) -> None:
        nonlocal status
        status = max(status, code)
        print(f"{outcome:<11} {name}")

    tagged = {}
    for name in RECORDS:
        shown = subprocess.run(
            ["git", "-C", str(root), "show", f"{TAG}:{name}"], capture_output=True, check=False
        )
        if shown.returncode != 0:
            report(f"{name} (tag {TAG} not readable)", "NOT CHECKED", 2)
            continue
        tagged[name] = shown.stdout
        path = root / name
        same = path.is_file() and path.read_bytes() == shown.stdout
        report(name, "ok" if same else "DIFFERS", 0 if same else 1)

    if RECORD in tagged:
        for name, expected in json.loads(tagged[RECORD])["config_hashes"].items():
            path = root / "configs" / name
            same = path.is_file() and sha256(path.read_bytes()) == expected
            report(f"configs/{name}", "ok" if same else "DIFFERS", 0 if same else 1)

    print("Not covered: the archive outside Git, configs/serving.yaml, numbers in documents.")
    return status


if __name__ == "__main__":
    sys.exit(main())
