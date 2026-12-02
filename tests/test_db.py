"""ADR-010: one project database. Old files import without loss and without duplicates; exports read back the same;
measurements keep each sitting apart."""

import json
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from fastapi.testclient import TestClient
from test_kill_resume import setup_for  # noqa: F401  (fixture)
from test_web import finished_run  # noqa: F401  (fixture)

from pruneagent import db, evals, importer
from pruneagent import runstore as R
from pruneagent.service import workflows as W
from pruneagent.service.api import create_app


def responses(runs, repo) -> dict:
    api = TestClient(create_app(root=runs, repo=repo, store=W.Store(runs)))
    return {p: api.get(p).json() for p in ("/api/runs", "/api/runs/r1", "/api/runs/r1/results", "/api/compare")}


def old_layout(runs, run_id, out):
    """A run written the way the tools wrote runs before ADR-010 (run.sqlite, plans/, decisions.jsonl, ...)."""
    store = R.RunStore.open(run_id, runs)
    d = out / run_id
    (d / "plans").mkdir(parents=True)
    with closing(sqlite3.connect(d / importer.OLD_RUN_DB)) as con, con:
        con.executescript("""
            CREATE TABLE run (id INTEGER PRIMARY KEY, run_id TEXT, status TEXT, reason TEXT, created TEXT, updated TEXT,
                              host TEXT, pid INTEGER, round INTEGER, config TEXT, deps_factory TEXT);
            CREATE TABLE checkpoint (seq INTEGER PRIMARY KEY AUTOINCREMENT, round INTEGER, created TEXT, state TEXT);
            CREATE TABLE accepted (idx INTEGER PRIMARY KEY, round INTEGER, val_ppl REAL, weight_bytes INTEGER,
                                   file TEXT, created TEXT);""")
        with closing(db.connect(runs)) as src:
            r = src.execute("SELECT * FROM run WHERE run_id = ?", (run_id,)).fetchone()
            con.execute("INSERT INTO run VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (run_id, r["status"], r["reason"], r["created"], r["updated"], r["host"], r["pid"], r["round"],
                         r["config"], r["deps_factory"]))
            for c in src.execute("SELECT round, created, state FROM checkpoint WHERE run_id = ? ORDER BY seq", (run_id,)):
                con.execute("INSERT INTO checkpoint (round, created, state) VALUES (?, ?, ?)", tuple(c))
        for i, a in enumerate(store.accepted()):
            name = f"plans/accepted-{i:03d}.json"
            (d / name).write_text(json.dumps(R.plan_record(i, a), indent=1))
            con.execute("INSERT INTO accepted VALUES (?, ?, ?, ?, ?, ?)", (i, a.round, a.val_ppl, a.weight_bytes, name, "t"))
    (d / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in store.log_records()))
    (d / "setup.json").write_text(json.dumps(store.setup()))
    (d / "heldout.json").write_text(json.dumps(evals.load_check(runs, run_id, "heldout")))
    return d


def test_old_files_import_to_the_same_answers_and_only_once(finished_run, tmp_path):  # noqa: F811
    want = responses(finished_run, tmp_path)
    old = tmp_path / "old_runs"
    old_layout(finished_run, "r1", old)
    first = importer.import_all(old, tmp_path)
    assert first["runs"] == ["r1"] and first["checks"] == {"r1": ["heldout"]}
    assert responses(old, tmp_path) == want  # every answer the app gives is the same as before the move
    count = "SELECT (SELECT COUNT(*) FROM round), (SELECT COUNT(*) FROM kept_plan), (SELECT COUNT(*) FROM score)"
    with closing(db.connect(old)) as con:
        before = tuple(con.execute(count).fetchone())
    again = importer.import_all(old, tmp_path)
    assert again["runs"] == [] and again["checks"] == {}  # nothing new, nothing doubled
    with closing(db.connect(old)) as con:
        assert tuple(con.execute(count).fetchone()) == before
    moved = importer.archive(old)
    assert "runs/r1/run.sqlite" in moved and not (old / "r1" / "decisions.jsonl").exists()
    assert responses(old, tmp_path) == want  # the app no longer needs the files


def test_an_old_file_never_replaces_a_newer_result(finished_run, tmp_path):  # noqa: F811
    stale = finished_run / "r1" / "heldout.json"
    stale.write_text(json.dumps({"results": {"agent": {"weight_bytes": 1, "val_unseen_ppl": 99.0, "test_ppl": 99.0}}}))
    past = time.time() - 3600
    os.utime(stale, (past, past))
    importer.import_all(finished_run, tmp_path)
    assert evals.load_check(finished_run, "r1", "heldout")["results"]["agent"]["test_ppl"] == 12.0


def test_an_export_reads_back_as_the_same_run(finished_run, tmp_path):  # noqa: F811
    want = responses(finished_run, tmp_path)
    folder = importer.export_run(finished_run, "r1", tmp_path / "export")
    assert (folder / "plans" / "accepted-000.json").exists() and (folder / "heldout.json").exists()
    other = tmp_path / "other_runs"
    assert importer.import_export(other, folder) == "r1"
    assert responses(other, tmp_path) == want


def test_speed_sittings_on_two_machines_stay_apart(finished_run):  # noqa: F811
    for device, x in (("mps", 20.0), ("cuda", 30.0)):
        rec = {"run": "r1", "method": "agent", "device": device, "weight_bytes": 5,
               "decode_tok_s": {"runs": [x, x + 1]}, "prefill_tok_s": {"runs": [x]}, "peak_memory_bytes": 7}
        evals.save_speed(finished_run, rec, "a")  # the same sitting name on both machines
    got = {r["device"]: r["decode_tok_s"]["median"] for r in evals.load_speed(finished_run, "r1")}
    assert got == {"mps": 20.5, "cuda": 30.5}


def test_processes_opening_a_new_database_together_make_it_once(tmp_path):
    def version(_):
        with closing(db.connect(tmp_path)) as con:
            return con.execute("PRAGMA user_version").fetchone()[0]

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(version, range(8))) == {len(db.MIGRATIONS)}
    assert db.backup(tmp_path, "test").exists()


def test_a_fresh_clone_seeds_the_same_database_from_the_repo(finished_run, tmp_path):  # noqa: F811
    want = responses(finished_run, tmp_path)
    repo = tmp_path / "clone"
    assert importer.export_all(finished_run, repo / importer.REPO_RUNS) == ["r1"]
    out = importer.seed(repo / "runs", repo)
    assert out["runs"] == ["r1"]
    got = responses(repo / "runs", repo)

    def without_model(x):  # the saved model is not in the repo
        if isinstance(x, dict):
            return {k: without_model(v) for k, v in x.items() if k not in ("has_model", "model_mb")}
        return [without_model(v) for v in x] if isinstance(x, list) else x

    assert without_model(got) == without_model(want)
    assert importer.seed(repo / "runs", repo)["runs"] == []  # seeding again adds nothing
