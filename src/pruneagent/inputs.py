"""What a run reads before it starts, in the project database (ADR-010): the quick tests (`pruneagent probe`), the
measured per-layer damage (scripts/damage_table.py) and device profiles (`pruneagent device-test`).

Tables are named as their files were: `<model>__<device>__<dtype>` for quick tests, the same plus `__c4` for damage
measured on the C4 gate passages. A run's setup still records them as paths (`results/probes/<name>.json`); only
the name is used to look them up. `root` is the runs folder that holds the database.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

from pruneagent import db, importer

DEFAULT_ROOT = Path("runs")


def _root(root: Path | str | None) -> Path:
    return Path(root) if root is not None else DEFAULT_ROOT


def name_of(path: Path | str) -> str:
    return Path(path).name.removesuffix(".json")


def load(kind: str, path: Path | str, root: Path | str | None = None) -> dict | None:
    """The quick-test (`kind` "probes") or damage ("damage") table named by `path`, or None."""
    if not db.path(_root(root)).exists():
        return None
    with closing(db.connect(_root(root))) as con:
        return importer.read_input(con, kind, name_of(path))


def exists(kind: str, path: Path | str, root: Path | str | None = None) -> bool:
    return load(kind, path, root) is not None


def save(kind: str, path: Path | str, content: dict, root: Path | str | None = None) -> None:
    with closing(db.connect(_root(root))) as con, con:
        importer.write_input(con, kind, name_of(path), content)


def names(kind: str, root: Path | str | None = None) -> list[str]:
    if not db.path(_root(root)).exists():
        return []
    with closing(db.connect(_root(root))) as con:
        return [r[0] for r in con.execute("SELECT name FROM input_table WHERE kind = ? ORDER BY name", (kind,))]


def device(name: str, root: Path | str | None = None) -> dict | None:
    """The newest `device-test` measurement saved as `name` ("m4", "t4"), or None."""
    if not db.path(_root(root)).exists():
        return None
    with closing(db.connect(_root(root))) as con:
        return importer.read_device(con, name)


def save_device(record: dict, name: str, root: Path | str | None = None) -> None:
    with closing(db.connect(_root(root))) as con, con:
        importer.write_device(con, record, name)
