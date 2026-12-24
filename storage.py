"""Local, single-user record storage. Never interpret a broken file as empty."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def read_records(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
            return rows
    except (ValueError, UnicodeError):
        pass
    raise ValueError(f"Cannot read {path.name}. Restore a valid JSON list before editing.")


def write_records(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        temp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
