"""Measurements in the project database (ADR-010): the checks after a run and the speed tests.

Every check measures a **variant** of a run's model (the original, the agent's, FLAP's at the same size). One
sitting of one check is an `evaluation` row; each number it gives is a `score` row (metric, subset, value, standard
error, number of questions, repeat). A check script builds its record as before (a dict, resumed from what is
already measured) and saves it with `save_check` after each model, in one transaction; `load_check` gives the same
dict back. Aggregates that follow from stored numbers (the question-weighted accuracy over the seven sets, speed
medians) are not stored; MMLU's subject groups are, since lm-eval decides the grouping.

Check kinds and their record shape (as the JSON files had it, now an export):
- heldout:  {"run", <settings>, "results": {name: {"weight_bytes", "val_unseen_ppl", "test_ppl", "c4_unseen_ppl", "seconds"}}}
- accuracy: {"run", <settings>, "results": {name: {"weight_bytes", "tasks": {set: {"acc", "acc_norm", "acc_stderr"}}, "seconds"}}}
- mmlu:     {"run", <settings>, "results": {name: {"weight_bytes", "overall", "groups", "subjects", "questions", "seconds"}}}
- tuning:   {"run", <settings>, "weight_bytes", "val_unseen_ppl", "seconds"} (the agent's model only)
- speed:    one record per model and sitting (scripts/final_speed.py)
`name` is "unpruned", "agent" or "Baseline: FLAP".
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from pruneagent import db

METHOD = {"unpruned": "original", "agent": "agent", "Baseline: FLAP": "flap"}
NAME = {v: k for k, v in METHOD.items()}
SPEED_METHOD = {"unpruned": "original", "agent": "agent", "flap": "flap"}
SPEED_NAME = {v: k for k, v in SPEED_METHOD.items()}
CHECKS = ("heldout", "accuracy", "mmlu", "tuning")

_PPL = {"val_unseen_ppl": "wikitext2_val_unseen", "test_ppl": "wikitext2_test", "c4_unseen_ppl": "c4_unseen"}


# ------------------------------------------------------------------------------------------------- variants


def _model_id(con: sqlite3.Connection, run_id: str) -> str:
    row = con.execute("SELECT model_id FROM run WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise KeyError(f"no run {run_id}")
    return row[0]


def variant(con: sqlite3.Connection, run_id: str, method: str, weight_bytes: int, target_bytes: int = 0) -> int:
    """The variant's id, made when new. `target_bytes`: FLAP's size target (0 for the original and the agent's)."""
    model_id = _model_id(con, run_id)
    key = (run_id, model_id, method, target_bytes)
    row = con.execute("SELECT variant_id FROM variant WHERE COALESCE(run_id, '') = ? AND model_id = ? AND method = ? "
                      "AND target_bytes = ?", key).fetchone()
    if row:
        return row[0]
    return con.execute("INSERT INTO variant (run_id, model_id, method, target_bytes, weight_bytes) "
                       "VALUES (?, ?, ?, ?, ?)", (*key, weight_bytes)).lastrowid


def _add_eval(con, kind, variant_id, settings, *, weight_bytes=None, seconds=None, torch_device=None, tag="",
              created=None) -> int:
    con.execute("DELETE FROM evaluation WHERE kind = ? AND variant_id = ? AND COALESCE(torch_device, '') = ? "
                "AND tag = ?", (kind, variant_id, torch_device or "", tag))
    return con.execute(
        "INSERT INTO evaluation (kind, variant_id, torch_device, tag, weight_bytes, settings, seconds, created) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (kind, variant_id, torch_device, tag, weight_bytes, json.dumps(settings), seconds, created or db.now()),
    ).lastrowid


def _score(con, eval_id, metric, subset, value, stderr=None, n=None, rep=0) -> None:
    con.execute("INSERT INTO score (eval_id, metric, subset, value, stderr, n, rep) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (eval_id, metric, subset, value, stderr, n, rep))


def _scores(con, eval_id) -> list[sqlite3.Row]:
    return con.execute("SELECT metric, subset, value, stderr, n, rep FROM score WHERE eval_id = ? ORDER BY rowid",
                       (eval_id,)).fetchall()


# ------------------------------------------------------------------------------------- checks after a run


def _flap_target(record: dict) -> int:
    return int(record.get("flap_target_bytes") or record.get("memory_limit_bytes") or 0)


def write_check(con: sqlite3.Connection, run_id: str, kind: str, record: dict) -> None:
    """Replace this run's `kind` check with `record` (inside the caller's transaction)."""
    for (eid,) in con.execute("SELECT e.eval_id FROM evaluation e JOIN variant v USING (variant_id) "
                              "WHERE v.run_id = ? AND e.kind = ?", (run_id, kind)).fetchall():
        con.execute("DELETE FROM evaluation WHERE eval_id = ?", (eid,))
    if kind == "tuning":
        top = {k: v for k, v in record.items() if k not in ("run", "weight_bytes", "val_unseen_ppl", "seconds")}
        vid = variant(con, run_id, "agent", record["weight_bytes"])
        eid = _add_eval(con, kind, vid, {"record": top}, weight_bytes=record["weight_bytes"],
                        seconds=record.get("seconds"))
        _score(con, eid, "ppl", _PPL["val_unseen_ppl"], record["val_unseen_ppl"])
        return
    top = {k: v for k, v in record.items() if k not in ("run", "results")}
    for pos, (name, r) in enumerate(record.get("results", {}).items()):
        method = METHOD[name]
        vid = variant(con, run_id, method, r["weight_bytes"], _flap_target(record) if method == "flap" else 0)
        settings: dict = {"record": top, "pos": pos}
        if kind == "mmlu":
            settings["groups"] = list(r.get("groups", {}))
        eid = _add_eval(con, kind, vid, settings, weight_bytes=r["weight_bytes"], seconds=r.get("seconds"),
                        torch_device=record.get("device"))
        if kind == "heldout":
            for field, subset in _PPL.items():
                if field in r:
                    _score(con, eid, "ppl", subset, r[field])
        elif kind == "accuracy":
            from pruneagent.mc import TASK_SIZES

            for task, t in r["tasks"].items():
                _score(con, eid, "acc", task, t["acc"], t.get("acc_stderr"), TASK_SIZES.get(task))
                if t.get("acc_norm") is not None:
                    _score(con, eid, "acc_norm", task, t["acc_norm"])
        elif kind == "mmlu":
            o = r["overall"]
            _score(con, eid, "acc", "all", o["acc"], o.get("stderr"), o.get("questions"))
            for g, x in r.get("groups", {}).items():
                _score(con, eid, "acc", g, x["acc"], x.get("stderr"), x.get("questions"))
            for t, x in r.get("subjects", {}).items():
                _score(con, eid, "acc", t, x["acc"], x.get("acc_stderr"), r.get("questions", {}).get(t))
        else:
            raise ValueError(f"unknown check {kind!r}")


def read_check(con: sqlite3.Connection, run_id: str, kind: str) -> dict | None:
    """This run's `kind` check as a record (the shape the check script writes), or None when not measured."""
    evals = con.execute(
        "SELECT e.eval_id, e.settings, e.seconds, e.weight_bytes, v.method FROM evaluation e "
        "JOIN variant v USING (variant_id) WHERE v.run_id = ? AND e.kind = ? ORDER BY e.eval_id",
        (run_id, kind)).fetchall()
    if not evals:
        return None
    if kind == "tuning":
        e = evals[0]
        (s,) = _scores(con, e["eval_id"])
        rec = {"run": run_id, **json.loads(e["settings"])["record"], "weight_bytes": e["weight_bytes"],
               "val_unseen_ppl": s["value"]}
        if e["seconds"] is not None:
            rec["seconds"] = e["seconds"]
        return rec
    settings = [json.loads(e["settings"]) for e in evals]
    order = sorted(range(len(evals)), key=lambda i: settings[i].get("pos", i))
    results = {}
    for i in order:
        e, st = evals[i], settings[i]
        rows = _scores(con, e["eval_id"])
        r: dict = {"weight_bytes": e["weight_bytes"]}
        if kind == "heldout":
            by = {x["subset"]: x["value"] for x in rows}
            r.update({field: by[subset] for field, subset in _PPL.items() if subset in by})
        elif kind == "accuracy":
            tasks: dict = {}
            for x in rows:
                t = tasks.setdefault(x["subset"], {"acc": None, "acc_norm": None, "acc_stderr": None})
                if x["metric"] == "acc":
                    t["acc"], t["acc_stderr"] = x["value"], x["stderr"]
                else:
                    t["acc_norm"] = x["value"]
            r["tasks"] = tasks
        elif kind == "mmlu":
            groups = set(st.get("groups", []))
            r["overall"], r["groups"], r["subjects"], r["questions"] = None, {}, {}, {}
            for x in rows:
                if x["subset"] == "all":
                    r["overall"] = {"acc": x["value"], "stderr": x["stderr"], "questions": x["n"]}
                elif x["subset"] in groups:
                    r["groups"][x["subset"]] = {"acc": x["value"], "stderr": x["stderr"], "questions": x["n"]}
                else:
                    r["subjects"][x["subset"]] = {"acc": x["value"], "acc_stderr": x["stderr"]}
                    r["questions"][x["subset"]] = x["n"]
        if e["seconds"] is not None:
            r["seconds"] = e["seconds"]
        results[NAME[e["method"]]] = r
    return {"run": run_id, **settings[order[0]]["record"], "results": results}


def save_check(root: Path | str, run_id: str, kind: str, record: dict) -> None:
    """Replace this run's `kind` check with `record`, in one transaction (a check that dies leaves the last
    saved state, never half of one)."""
    with closing(db.connect(root)) as con, con:
        write_check(con, run_id, kind, record)


def load_check(root: Path | str, run_id: str, kind: str) -> dict | None:
    with closing(db.connect(root)) as con:
        return read_check(con, run_id, kind)


def checks_of(root: Path | str, run_id: str) -> set[str]:
    """The checks this run has results for."""
    with closing(db.connect(root)) as con:
        return {r[0] for r in con.execute("SELECT DISTINCT e.kind FROM evaluation e JOIN variant v USING (variant_id) "
                                          "WHERE v.run_id = ?", (run_id,))}


# ---------------------------------------------------------------------------------------------- speed tests

_SPEED_SCORES = ("prefill_tok_s", "decode_tok_s")


def _stats(runs: list[float]) -> dict:
    xs = sorted(runs)
    mid = len(xs) // 2
    median = xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2
    return {"median": median, "min": xs[0], "max": xs[-1], "spread": (xs[-1] - xs[0]) / median, "runs": list(runs)}


def write_speed(con: sqlite3.Connection, record: dict, tag: str) -> None:
    """One sitting of the speed test of one model (scripts/final_speed.py), as sitting `tag` ("a", "10pct-b")."""
    run_id, method = record["run"], SPEED_METHOD[record["method"]]
    target = 0
    if method == "flap":  # the same model the run's checks measured: FLAP at the agent's size
        row = con.execute("SELECT target_bytes FROM variant WHERE run_id = ? AND method = 'flap' "
                          "ORDER BY variant_id DESC LIMIT 1", (run_id,)).fetchone()
        target = row[0] if row else 0
    vid = variant(con, run_id, method, record["weight_bytes"], target)
    rest = {k: v for k, v in record.items() if k not in (*_SPEED_SCORES, "peak_memory_bytes", "weight_bytes")}
    eid = _add_eval(con, "speed", vid, {"record": rest}, weight_bytes=record["weight_bytes"],
                    torch_device=record.get("device"), tag=tag, created=record.get("created_at"))
    for metric in _SPEED_SCORES:
        for rep, x in enumerate(record[metric]["runs"]):
            _score(con, eid, metric, "all", x, rep=rep)
    _score(con, eid, "peak_memory_bytes", "all", record["peak_memory_bytes"])


def save_speed(root: Path | str, record: dict, tag: str) -> None:
    with closing(db.connect(root)) as con, con:
        write_speed(con, record, tag)


def load_speed(root: Path | str, run_id: str) -> list[dict]:
    """Every speed sitting of this run's models, as records (the shape final_speed.py writes), with "tag"."""
    with closing(db.connect(root)) as con:
        evals = con.execute("SELECT e.eval_id, e.settings, e.tag, e.weight_bytes FROM evaluation e "
                            "JOIN variant v USING (variant_id) WHERE v.run_id = ? AND e.kind = 'speed' "
                            "ORDER BY e.tag, e.eval_id", (run_id,)).fetchall()
        out = []
        for e in evals:
            rows = _scores(con, e["eval_id"])
            rec = {**json.loads(e["settings"])["record"], "weight_bytes": e["weight_bytes"], "tag": e["tag"]}
            for metric in _SPEED_SCORES:
                rec[metric] = _stats([x["value"] for x in sorted(rows, key=lambda x: x["rep"]) if x["metric"] == metric])
            rec["peak_memory_bytes"] = int(next(x["value"] for x in rows if x["metric"] == "peak_memory_bytes"))
            out.append(rec)
    return out


# ------------------------------------------------------------------------------------------------ FLAP curve


def write_flap_curve(con: sqlite3.Connection, record: dict) -> None:
    """FLAP at several cuts of one model (scripts/flap_curve.py): one variant per size, outside any run."""
    model_id = record["model"]
    db.ensure_model(con, model_id, weight_bytes=record.get("dense_bytes"))
    top = {k: v for k, v in record.items() if k not in ("model", "results")}
    for (eid,) in con.execute("SELECT e.eval_id FROM evaluation e JOIN variant v USING (variant_id) "
                              "WHERE v.run_id IS NULL AND v.model_id = ? AND e.kind = 'flap_curve'",
                              (model_id,)).fetchall():
        con.execute("DELETE FROM evaluation WHERE eval_id = ?", (eid,))
    for pos, (key, r) in enumerate(record["results"].items()):
        row = con.execute("SELECT variant_id FROM variant WHERE run_id IS NULL AND model_id = ? AND method = 'flap' "
                          "AND target_bytes = ?", (model_id, r["limit_bytes"])).fetchone()
        vid = row[0] if row else con.execute(
            "INSERT INTO variant (run_id, model_id, method, target_bytes, weight_bytes) VALUES (NULL, ?, 'flap', ?, ?)",
            (model_id, r["limit_bytes"], r["weight_bytes"])).lastrowid
        eid = _add_eval(con, "flap_curve", vid, {"record": top, "key": key, "pos": pos, "memory_cut": r["memory_cut"]},
                        weight_bytes=r["weight_bytes"], seconds=r.get("seconds"))
        for field, subset in _PPL.items():
            if field in r:
                _score(con, eid, "ppl", subset, r[field])


def read_flap_curve(con: sqlite3.Connection, model_id: str) -> dict | None:
    evals = con.execute("SELECT e.eval_id, e.settings, e.seconds, e.weight_bytes, v.target_bytes FROM evaluation e "
                        "JOIN variant v USING (variant_id) WHERE v.run_id IS NULL AND v.model_id = ? "
                        "AND e.kind = 'flap_curve' ORDER BY e.eval_id", (model_id,)).fetchall()
    if not evals:
        return None
    rows = sorted(((json.loads(e["settings"]), e) for e in evals), key=lambda x: x[0]["pos"])
    results = {}
    for st, e in rows:
        by = {x["subset"]: x["value"] for x in _scores(con, e["eval_id"])}
        r = {"memory_cut": st["memory_cut"], "limit_bytes": e["target_bytes"], "weight_bytes": e["weight_bytes"],
             **{field: by[subset] for field, subset in _PPL.items() if subset in by}}
        if e["seconds"] is not None:
            r["seconds"] = e["seconds"]
        results[st["key"]] = r
    return {"model": model_id, **rows[0][0]["record"], "results": results}


def curve_models(con: sqlite3.Connection) -> list[str]:
    return [r[0] for r in con.execute("SELECT DISTINCT v.model_id FROM evaluation e JOIN variant v USING (variant_id) "
                                      "WHERE e.kind = 'flap_curve' ORDER BY v.model_id")]
