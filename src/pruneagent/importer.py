"""Read the files PruneAgent used to write into the project database (ADR-010 step 1), and write them back out
as exports.

`import_all` can run any number of times: a run already in the database keeps its own rows (it is written there
now), and each check, speed sitting, curve, input table, device, job and the final experiment is replaced by what
its file says. Files are not changed. Run folders with an old `run.sqlite` are imported once; files that a tool
still writes outside the database (a speed test on Colab) are picked up each time.

Old layout, per run `runs/<run>/`: run.sqlite (tables run, checkpoint, accepted), plans/accepted-NNN.json,
decisions.jsonl, now.json, setup.json, heldout.json, accuracy.json, mmlu.json, tuning.json. Shared:
runs/agent_usage.jsonl, runs/workflows.sqlite, results/final_speed/*.json (+ devices/), results/speed/devices/,
results/flap_curve/*.json, results/probes/*.json, results/damage_table/*.json, results/final/experiment.json.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from pruneagent import db, evals
from pruneagent import runstore as R

log = logging.getLogger(__name__)

OLD_RUN_DB = "run.sqlite"
CHECK_FILES = {kind: f"{kind}.json" for kind in evals.CHECKS}
ARCHIVE = "archive-pre-010"


def _newer(path: Path, stored: str | None) -> bool:
    """The file was written after the database rows it would replace (or there are none)."""
    if stored is None:
        return True
    from datetime import UTC, datetime

    # whole seconds, as the database keeps them: a file from the same second as the rows is not newer
    return datetime.fromtimestamp(int(path.stat().st_mtime), UTC) > datetime.fromisoformat(stored)


def _json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------------------------------------- runs


def import_run(con: sqlite3.Connection, run_dir: Path) -> bool:
    """One old run folder (run.sqlite, its plans, decision log, setup and live state). False when the run is
    already in the database."""
    run_id = run_dir.name
    if con.execute("SELECT 1 FROM run WHERE run_id = ?", (run_id,)).fetchone():
        return False
    with closing(sqlite3.connect(f"file:{run_dir / OLD_RUN_DB}?mode=ro", uri=True)) as old:
        old.row_factory = sqlite3.Row
        r = old.execute("SELECT * FROM run").fetchone()
        cols = r.keys()
        accepted = old.execute("SELECT * FROM accepted ORDER BY idx").fetchall()
        checkpoints = old.execute("SELECT * FROM checkpoint ORDER BY seq").fetchall()
    from pruneagent.schema import RunConfig

    cfg = RunConfig.model_validate_json(r["config"])
    setup = _json(run_dir / "setup.json")
    db.ensure_model(con, cfg.model_id, revision=(setup or {}).get("revision"))
    now_file = run_dir / "now.json"
    con.execute(
        "INSERT INTO run (run_id, model_id, backend, search, memory_limit_bytes, status, reason, round, host, pid, "
        "created, updated, config, deps_factory, setup, now) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, cfg.model_id, cfg.agent_backend, cfg.search, cfg.limit_bytes, r["status"], r["reason"], r["round"],
         r["host"], r["pid"], r["created"], r["updated"], r["config"],
         r["deps_factory"] if "deps_factory" in cols else None,
         json.dumps(setup) if setup is not None else None,
         now_file.read_text() if now_file.exists() else None))
    for a in accepted:
        rec = json.loads((run_dir / a["file"]).read_text())
        con.execute("INSERT INTO kept_plan (run_id, idx, round, val_ppl, weight_bytes, plan, created) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, a["idx"], a["round"], a["val_ppl"], a["weight_bytes"], json.dumps(rec["plan"]),
                     a["created"]))
    for c in checkpoints:
        con.execute("INSERT INTO checkpoint (run_id, round, created, state) VALUES (?, ?, ?, ?)",
                    (run_id, c["round"], c["created"], c["state"]))
    log_file = run_dir / "decisions.jsonl"
    if log_file.exists():
        for line in log_file.read_text().splitlines():
            if line.strip():
                R.insert_round(con, run_id, line)
    zip_file = run_dir / "model.zip"
    if zip_file.exists():
        _blob(con, "model_zip", zip_file)
    return True


def _blob(con: sqlite3.Connection, kind: str, path: Path) -> None:
    con.execute("INSERT OR IGNORE INTO blob (kind, path, bytes, created) VALUES (?, ?, ?, ?)",
                (kind, str(path), path.stat().st_size, db.now()))


def import_checks(con: sqlite3.Connection, run_dir: Path) -> list[str]:
    """The run's check files, each replacing what the database has for that check when the file is newer."""
    done = []
    for kind, name in CHECK_FILES.items():
        rec = _json(run_dir / name)
        stored = con.execute("SELECT MAX(e.created) FROM evaluation e JOIN variant v USING (variant_id) "
                             "WHERE v.run_id = ? AND e.kind = ?", (run_dir.name, kind)).fetchone()[0]
        if rec is not None and _newer(run_dir / name, stored):
            evals.write_check(con, run_dir.name, kind, rec)
            done.append(kind)
    return done


def catch_up(root: Path | str, run_id: str) -> None:
    """A run's files written by a release from before ADR-010 (its run folder, its checks), if any."""
    d = Path(root) / run_id
    if not d.is_dir():
        return
    with closing(db.connect(root)) as con, con:
        if (d / OLD_RUN_DB).is_file():
            import_run(con, d)
        if con.execute("SELECT 1 FROM run WHERE run_id = ?", (run_id,)).fetchone():
            import_checks(con, d)


# ---------------------------------------------------------------------------------------------- the rest


def import_speed(con: sqlite3.Connection, speed_dir: Path) -> int:
    """Speed sittings (results/final_speed/<model>__<method>__<device>__<dtype>__<tag>.json) of runs in the
    database. Bundles from Colab (no "run" field) and sittings of unknown runs are skipped."""
    runs = {r[0] for r in con.execute("SELECT run_id FROM run")}
    n = 0
    for p in sorted(speed_dir.glob("*.json")):
        rec = _json(p)
        if not rec or "run" not in rec or "method" not in rec:
            continue
        if rec["run"] not in runs:
            log.warning("speed file %s: run %s is not in the database", p.name, rec["run"])
            continue
        tag = p.stem.split("__")[-1]
        stored = con.execute("SELECT MAX(e.created) FROM evaluation e JOIN variant v USING (variant_id) "
                             "WHERE v.run_id = ? AND e.kind = 'speed' AND e.tag = ? AND v.method = ? "
                             "AND e.torch_device = ?", (rec["run"], tag, evals.SPEED_METHOD[rec["method"]],
                                                        rec.get("device"))).fetchone()[0]
        if stored is None:  # the committed files are exports: they add what is missing, never replace
            evals.write_speed(con, rec, tag)
            n += 1
    return n


def import_devices(con: sqlite3.Connection, *dirs: Path) -> int:
    n = 0
    for d in dirs:
        for p in sorted(d.glob("*.json")):
            rec = _json(p)
            if not rec or "bandwidth_gbs" not in rec:
                continue
            write_device(con, rec, p.stem)
            n += 1
    return n


def write_device(con: sqlite3.Connection, rec: dict, name: str | None = None) -> None:
    """A device-test measurement; `name` is what runs look it up by ("m4", "t4", "t4_10pct")."""
    keep = ("name", "device", "device_name", "bandwidth_gbs", "compute_tflops", "memory_total_gb", "measured_at")
    con.execute("DELETE FROM device WHERE name = ? AND measured_at = ?", (name or rec["name"], rec["measured_at"]))
    con.execute("INSERT INTO device (name, torch_device, device_name, bandwidth_gbs, compute_tflops, "
                "memory_total_gb, measured_at, environment) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (name or rec["name"], rec.get("device") or "", rec.get("device_name"), rec.get("bandwidth_gbs"),
                 rec.get("compute_tflops"), rec.get("memory_total_gb"), rec["measured_at"],
                 json.dumps({k: v for k, v in rec.items() if k not in keep[3:] and k != "device"})))


def read_device(con: sqlite3.Connection, name: str) -> dict | None:
    """The newest measurement of device `name`, as device-test writes it."""
    row = con.execute("SELECT * FROM device WHERE name = ? ORDER BY measured_at DESC LIMIT 1", (name,)).fetchone()
    if row is None:
        return None
    env = json.loads(row["environment"])
    return {**env, "bandwidth_gbs": row["bandwidth_gbs"], "compute_tflops": row["compute_tflops"],
            "measured_at": row["measured_at"], "device": row["torch_device"],
            **({"device_name": row["device_name"]} if row["device_name"] is not None else {}),
            **({"memory_total_gb": row["memory_total_gb"]} if row["memory_total_gb"] is not None else {})}


def import_inputs(con: sqlite3.Connection, probes_dir: Path, damage_dir: Path) -> int:
    n = 0
    for kind, d in (("probes", probes_dir), ("damage", damage_dir)):
        for p in sorted(d.glob("*.json")):
            rec = _json(p)
            if rec is None or read_input(con, kind, p.stem) is not None:  # tables are made once per model
                continue
            write_input(con, kind, p.stem, rec)
            n += 1
    return n


def write_input(con: sqlite3.Connection, kind: str, name: str, content: dict) -> None:
    """A quick-test or per-layer damage table, under its name ("<model>__<device>__<dtype>[__c4]")."""
    parts = name.split("__")
    con.execute("DELETE FROM input_table WHERE kind = ? AND name = ?", (kind, name))
    con.execute("INSERT INTO input_table (kind, name, model_id, torch_device, dtype, created, content) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (kind, name, content.get("model"), parts[1] if len(parts) > 1 else None,
                 parts[2] if len(parts) > 2 else None, content.get("created") or db.now(), json.dumps(content)))


def read_input(con: sqlite3.Connection, kind: str, name: str) -> dict | None:
    row = con.execute("SELECT content FROM input_table WHERE kind = ? AND name = ?", (kind, name)).fetchone()
    return json.loads(row[0]) if row else None


def import_calls(con: sqlite3.Connection, ledger: Path) -> int:
    from pruneagent.agent_client import insert_call

    if not ledger.exists():
        return 0
    con.execute("DELETE FROM ai_call WHERE imported = 1")
    n = 0
    for line in ledger.read_text().splitlines():
        if line.strip():
            insert_call(con, json.loads(line), imported=True)
            n += 1
    return n


def import_workflows(con: sqlite3.Connection, old: Path) -> int:
    if not old.exists():
        return 0
    with closing(sqlite3.connect(f"file:{old}?mode=ro", uri=True)) as src:
        src.row_factory = sqlite3.Row
        wfs = src.execute("SELECT * FROM workflows ORDER BY id").fetchall()
        steps = src.execute("SELECT * FROM steps ORDER BY workflow_id, idx").fetchall()
    for w in wfs:  # a job already here is the service's: it may have changed since
        con.execute(f"INSERT OR IGNORE INTO workflow ({', '.join(w.keys())}) VALUES ({', '.join('?' * len(w.keys()))})",
                    tuple(w))
    for s in steps:
        con.execute(f"INSERT OR IGNORE INTO workflow_step ({', '.join(s.keys())}) VALUES ({', '.join('?' * len(s.keys()))})",
                    tuple(s))
    return len(wfs)


def write_experiment(con: sqlite3.Connection, name: str, exp: dict) -> None:
    """The final experiment (results/final/experiment.json's shape): runs in order, the scored one, criteria."""
    con.execute("DELETE FROM experiment WHERE name = ?", (name,))
    con.execute("INSERT INTO experiment (name, about, model_id, created) VALUES (?, ?, ?, ?)",
                (name, exp.get("about"), exp["model"], db.now()))
    known = {r[0] for r in con.execute("SELECT run_id FROM run")}
    for pos, run_id in enumerate(exp.get("runs", [])):
        if run_id not in known:
            log.warning("experiment %s: run %s is not in the database", name, run_id)
            continue
        con.execute("INSERT INTO experiment_run (name, run_id, pos, scored) VALUES (?, ?, ?, ?)",
                    (name, run_id, pos, int(run_id == exp.get("criteria_run"))))
    for pos, c in enumerate(exp.get("criteria", [])):
        con.execute("INSERT INTO criterion (name, id, pos, text, verdict, detail) VALUES (?, ?, ?, ?, ?, ?)",
                    (name, c["id"], pos, c["criterion"], c["verdict"], c["detail"]))


def read_experiment(con: sqlite3.Connection, name: str) -> dict | None:
    e = con.execute("SELECT * FROM experiment WHERE name = ?", (name,)).fetchone()
    if e is None:
        return None
    runs = con.execute("SELECT run_id, scored FROM experiment_run WHERE name = ? ORDER BY pos", (name,)).fetchall()
    crit = con.execute("SELECT * FROM criterion WHERE name = ? ORDER BY pos", (name,)).fetchall()
    return {"about": e["about"], "model": e["model_id"], "runs": [r["run_id"] for r in runs],
            "criteria_run": next((r["run_id"] for r in runs if r["scored"]), None),
            "criteria": [{"id": c["id"], "criterion": c["text"], "verdict": c["verdict"], "detail": c["detail"]}
                         for c in crit]}


# ------------------------------------------------------------------------------------------------ everything


def import_all(root: Path | str, repo: Path | str) -> dict:
    """Every old file under the runs folder `root` and the project folder `repo` into `root`'s database."""
    root, repo = Path(root), Path(repo)
    results = repo / "results"
    out: dict = {"runs": [], "checks": {}}
    with closing(db.connect(root)) as con, con:
        for d in sorted(p for p in root.iterdir() if (p / OLD_RUN_DB).is_file()):
            if import_run(con, d):
                out["runs"].append(d.name)
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            known = con.execute("SELECT 1 FROM run WHERE run_id = ?", (d.name,)).fetchone()
            if known and (found := import_checks(con, d)):
                out["checks"][d.name] = found
        out["speed_sittings"] = import_speed(con, results / "final_speed")
        out["devices"] = import_devices(con, results / "speed" / "devices", results / "final_speed" / "devices")
        out["input_tables"] = import_inputs(con, results / "probes", results / "damage_table")
        out["flap_curves"] = 0
        for p in sorted((results / "flap_curve").glob("*.json")):
            rec = _json(p)
            stored = con.execute("SELECT MAX(e.created) FROM evaluation e JOIN variant v USING (variant_id) "
                                 "WHERE e.kind = 'flap_curve' AND v.model_id = ?",
                                 ((rec or {}).get("model"),)).fetchone()[0]
            if rec and "model" in rec and "results" in rec and stored is None:
                evals.write_flap_curve(con, rec)
                out["flap_curves"] += 1
        reg = _json(root / "models.json")
        for m in reg if isinstance(reg, list) else []:
            db.ensure_model(con, m, added_by="user")
            con.execute("UPDATE model SET added_by = 'user' WHERE model_id = ? AND added_by = 'run'", (m,))
        out["ai_calls"] = import_calls(con, root / "agent_usage.jsonl")
        out["workflows"] = import_workflows(con, root / "workflows.sqlite")
        exp_file = results / "final" / "experiment.json"
        exp = _json(exp_file)
        stored = con.execute("SELECT created FROM experiment WHERE name = 'final'").fetchone()
        if exp and _newer(exp_file, stored[0] if stored else None):
            write_experiment(con, "final", exp)
            out["experiment"] = "final"
    return out


# --------------------------------------------------------------------------------------- export and archive

EXPORT_FORMAT = "pruneagent-run-export"


def export_run(root: Path | str, run_id: str, out: Path | str, *, checkpoints: bool = True,
               model: bool = True) -> Path:
    """One run as a folder people can read and hand on: run.json (status, settings, setup), decisions.jsonl,
    plans/accepted-NNN.json, checkpoints.jsonl, one JSON per check, speed/<method>__<device>__<tag>.json, and the
    saved model (model.zip, linked when possible). `import_export` reads it back."""
    import os
    import shutil

    root, out = Path(root), Path(out)
    store = R.RunStore.open(run_id, root)
    out.mkdir(parents=True, exist_ok=True)
    with closing(db.connect(root)) as con:
        row = dict(con.execute("SELECT * FROM run WHERE run_id = ?", (run_id,)).fetchone())
        saved = con.execute("SELECT round, created, state FROM checkpoint WHERE run_id = ? ORDER BY seq",
                            (run_id,)).fetchall()
        checks = {k: evals.read_check(con, run_id, k) for k in evals.CHECKS}
    for k in ("config", "setup", "now"):
        row[k] = json.loads(row[k]) if row[k] else None
    if not checkpoints:  # the repo copy: which machine and process ran it is not needed to read the run
        row["host"], row["pid"] = None, None
    (out / "run.json").write_text(json.dumps({"format": EXPORT_FORMAT, "version": 1, **row}, indent=1) + "\n")
    (out / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in store.log_records()))
    (out / "plans").mkdir(exist_ok=True)
    for i, a in enumerate(store.accepted()):
        (out / "plans" / f"accepted-{i:03d}.json").write_text(json.dumps(R.plan_record(i, a), indent=1) + "\n")
    if checkpoints:  # resume points: only needed to resume a stopped run
        kept_points = [(c, json.loads(c["state"])) for c in saved]
    else:  # the repo copy: only what the pages read from the last one (FLAP at the same size), not the whole state
        kept_points = [(c, {k: v for k, v in json.loads(c["state"]).items() if k in ("round", "baseline")})
                       for c in saved[-1:]]
    (out / "checkpoints.jsonl").write_text("".join(
        json.dumps({"round": c["round"], "created": c["created"], "state": st}) + "\n" for c, st in kept_points))
    for kind, rec in checks.items():
        if rec is not None:
            (out / f"{kind}.json").write_text(json.dumps(rec, indent=2) + "\n")
    speed = evals.load_speed(root, run_id)
    if speed:
        (out / "speed").mkdir(exist_ok=True)
        for rec in speed:
            tag = rec.pop("tag")
            (out / "speed" / f"{rec['method']}__{rec['device']}__{tag}.json").write_text(json.dumps(rec, indent=2) + "\n")
    zip_file = store.dir / "model.zip"
    if model and zip_file.exists() and not (out / "model.zip").exists():
        try:
            os.link(zip_file, out / "model.zip")
        except OSError:
            shutil.copy2(zip_file, out / "model.zip")
    return out


def import_export(root: Path | str, folder: Path | str) -> str:
    """A folder written by `export_run`, as a run in `root`'s database (refused when the run is already there)."""
    import shutil

    root, folder = Path(root), Path(folder)
    head = json.loads((folder / "run.json").read_text())
    if head.get("format") != EXPORT_FORMAT:
        raise ValueError(f"{folder} is not a run export")
    run_id = head["run_id"]
    with closing(db.connect(root)) as con, con:
        if con.execute("SELECT 1 FROM run WHERE run_id = ?", (run_id,)).fetchone():
            raise ValueError(f"run {run_id} is already in {db.path(root)}")
        db.ensure_model(con, head["model_id"], revision=(head.get("setup") or {}).get("revision"))
        cols = ("run_id", "model_id", "backend", "search", "memory_limit_bytes", "status", "reason", "round", "host",
                "pid", "created", "updated", "config", "deps_factory", "setup", "now")
        vals = [json.dumps(head[c]) if c in ("config", "setup", "now") and head.get(c) is not None else head.get(c)
                for c in cols]
        con.execute(f"INSERT INTO run ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", vals)
        for p in sorted((folder / "plans").glob("accepted-*.json")):
            r = json.loads(p.read_text())
            con.execute("INSERT INTO kept_plan (run_id, idx, round, val_ppl, weight_bytes, plan, created) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)", (run_id, r["index"], r["round"], r["val_ppl"],
                                                         r["weight_bytes"], json.dumps(r["plan"]), db.now()))
        cp = folder / "checkpoints.jsonl"
        for line in (cp.read_text().splitlines() if cp.exists() else []):
            if line.strip():
                c = json.loads(line)
                con.execute("INSERT INTO checkpoint (run_id, round, created, state) VALUES (?, ?, ?, ?)",
                            (run_id, c["round"], c["created"], json.dumps(c["state"])))
        for line in (folder / "decisions.jsonl").read_text().splitlines():
            if line.strip():
                R.insert_round(con, run_id, json.dumps(json.loads(line)))
        for kind in evals.CHECKS:
            rec = _json(folder / f"{kind}.json")
            if rec is not None:
                evals.write_check(con, run_id, kind, rec)
        for p in sorted((folder / "speed").glob("*.json")):
            evals.write_speed(con, json.loads(p.read_text()), p.stem.split("__")[-1])
    (root / run_id).mkdir(exist_ok=True)
    if (folder / "model.zip").exists() and not (root / run_id / "model.zip").exists():
        shutil.copy2(folder / "model.zip", root / run_id / "model.zip")
    return run_id


REPO_RUNS = Path("results") / "runs"  # the committed copy of every run (no models, no resume points)


def export_all(root: Path | str, out: Path | str) -> list[str]:
    """Every finished run, as `export_run` folders without the saved model or resume points: the copy kept in the
    repo, from which `seed` rebuilds the database."""
    import shutil

    out = Path(out)
    done = []
    for info in R.list_runs(root):
        if info.state != "finished":
            continue
        folder = out / info.run_id
        if folder.exists():
            shutil.rmtree(folder)
        export_run(root, info.run_id, folder, checkpoints=False, model=False)
        done.append(info.run_id)
    return done


def seed(root: Path | str, repo: Path | str) -> dict:
    """A database from the repo alone: every run under results/runs/, then the committed results files (speed
    tests, FLAP curve, quick tests, damage tables, device profiles, the final experiment). Runs already in the
    database are kept."""
    root, repo = Path(root), Path(repo)
    added = []
    with closing(db.connect(root)) as con:
        have = {r[0] for r in con.execute("SELECT run_id FROM run")}
    for folder in sorted(p for p in (repo / REPO_RUNS).glob("*") if (p / "run.json").exists()):
        if folder.name not in have:
            added.append(import_export(root, folder))
    return {**import_all(root, repo), "runs": added}


def archive(root: Path | str) -> list[str]:
    """ADR-010 step 4: move the old files under the runs folder that the database replaced into
    `<root>/archive-pre-010/` (same relative paths), after checking each run is in the database. Returns what
    moved."""
    import shutil

    root = Path(root)
    with closing(db.connect(root)) as con:
        runs = {r[0] for r in con.execute("SELECT run_id FROM run")}
    moved: list[str] = []
    dest = root / ARCHIVE

    def move(p: Path, base: Path, label: str) -> None:
        target = dest / label / p.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(target))
        moved.append(f"{label}/{p.relative_to(base)}")

    for d in sorted(p for p in root.iterdir() if p.is_dir() and p.name != ARCHIVE):
        if (d / OLD_RUN_DB).exists() and d.name not in runs:
            raise RuntimeError(f"run {d.name} is not in the database: run `pruneagent db import` first")
        for name in (OLD_RUN_DB, "decisions.jsonl", "now.json", "setup.json", "plans", *CHECK_FILES.values()):
            if (d / name).exists():
                move(d / name, root, "runs")
    for name in ("agent_usage.jsonl", "workflows.sqlite", "workflows.sqlite-wal", "workflows.sqlite-shm",
                 "models.json"):
        if (root / name).exists():
            move(root / name, root, "runs")
    # results/ is committed: its files stay, as exports people read (the database adds what they lack, never
    # the other way round)
    return moved
