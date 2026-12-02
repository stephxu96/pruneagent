"""Run storage (tasks 2.7 and 2.8, ADR-010): checkpoints, accepted plans for rollback, and the decision log.

Everything is in the project database (`db.py`, `runs/pruneagent.sqlite`): the `run` row (status, settings,
where the inputs came from, what the current round is doing), one `round` row per decision-log record (with its
`candidate` and `cut` rows for questions across runs), the accepted-plan history in `kept_plan` (plans only, no
weights: a plan rebuilds from the cached scores, ADR-002; index 0 is the original model) and one `checkpoint` per
round. The run's folder `runs/<run-id>/` holds only large files (the saved model, logs).

The run id is readable, e.g. `20261116-1432-qwen3-0.6b-codex` (ADR-005).

`RunStore` has the same methods as `graph.MemoryStore`, so the graph uses either. The graph checkpoints at the
end of every round (`stop_check`) and once more in `final`. A run killed mid-round resumes from its last
checkpoint: `sync` first removes what the unfinished round wrote (its log records, a plan it accepted or a rollback
it made), then the round is replayed; its agent call comes from the agent cache, so no call is repeated.

Status: `running` while the graph runs; `paused: <reason>` when it stopped on an error or an interruption it could
catch (a usage limit, Ctrl-C); `finished: <stop reason>` at the end. A run whose process died without a word (a
Colab runtime stopped) still says `running`; `RunInfo.state` reports it as `interrupted` once its process is gone
(same machine) or it has not written for `STALE_MINUTES` (another machine). Paused and interrupted runs can resume.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypedDict

from pydantic import TypeAdapter

from pruneagent import db
from pruneagent import plan as P
from pruneagent.schema import (
    AcceptedPlan,
    Baseline,
    CandidateResult,
    DeviceWarning,
    Plan,
    RunConfig,
    SensitivityTable,
    StepRecord,
    Usage,
)

DEFAULT_ROOT = Path("runs")
PLAN_FORMAT = "pruneagent-accepted-plan"
STALE_MINUTES = 30  # a run on another machine that has not written for this long counts as interrupted


class Saved(TypedDict, total=False):
    """The part of the graph state a checkpoint keeps: everything the next round reads. Per-round fields (the
    reply, its check, the gate) are rebuilt by the replayed round."""

    run: RunConfig
    baseline: Baseline
    sensitivity: SensitivityTable
    plan: Plan
    accepted: list[AcceptedPlan]
    candidates: list[CandidateResult]
    history: list[StepRecord]
    warnings: list[DeviceWarning]
    usage: Usage
    eval_seconds: list[float]
    round: int
    invalid_in_row: int
    since_accept: int
    feedback: str | None
    stop_reason: str | None
    final: dict | None


_SAVED = TypeAdapter(Saved)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def make_run_id(run_cfg: RunConfig, root: Path | str = DEFAULT_ROOT, now: datetime | None = None) -> str:
    """`<yyyymmdd-hhmm>-<model>-<backend>`, e.g. `20261116-1432-qwen3-0.6b-codex`; `-2`, `-3` ... when taken."""
    return new_run_id(run_cfg.model_id, run_cfg.agent_backend, root, now)


def new_run_id(model_id: str, backend: str, root: Path | str = DEFAULT_ROOT, now: datetime | None = None,
               taken: set[str] | frozenset[str] = frozenset()) -> str:
    """A free run id for this model and backend (`make_run_id`); `taken` adds ids reserved but not yet made."""
    now = now or datetime.now()
    model = model_id.rsplit("/", 1)[-1].lower().removesuffix("-base")
    base = re.sub(r"[^a-z0-9.\-]+", "-", f"{now:%Y%m%d-%H%M}-{model}-{backend}")
    known = set(_run_ids(root))
    run_id, n = base, 1
    while (Path(root) / run_id).exists() or run_id in taken or run_id in known:
        n += 1
        run_id = f"{base}-{n}"
    return run_id


def _alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class RunInfo:
    run_id: str
    status: str  # as stored: running, paused, finished
    reason: str | None
    round: int
    created: str
    updated: str
    host: str | None
    pid: int | None
    n_accepted: int
    deps_factory: str | None

    @property
    def state(self) -> str:
        """running, interrupted (a `running` run whose process is gone), paused or finished."""
        if self.status != "running":
            return self.status
        if self.host == socket.gethostname():
            return "running" if self.pid == os.getpid() or _alive(self.pid) else "interrupted"
        idle = datetime.now(UTC) - datetime.fromisoformat(self.updated)
        return "interrupted" if idle > timedelta(minutes=STALE_MINUTES) else "running"

    @property
    def resumable(self) -> bool:
        return self.state in ("paused", "interrupted")

    def describe(self) -> str:
        s = self.state
        if s == "running" and self.host != socket.gethostname():
            s = f"running on {self.host}"
        return f"{s}: {self.reason}" if self.reason and s in ("paused", "finished") else s


# ------------------------------------------------------------------------------------- one decision-log record


def insert_round(con: sqlite3.Connection, run_id: str, record: str) -> None:
    """One decision-log record (a StepRecord as JSON, kept exactly) with its candidates and their single steps.

    Candidates are the AI's proposals in the order it gave them; each says whether it passed the rule check and,
    when measured, its perplexity and size."""
    r = json.loads(record)
    gate = r.get("gate") or {}
    con.execute(
        "INSERT INTO round (run_id, round, action, outcome, chosen, rationale, ai_tokens, ai_seconds, ai_cost_usd, "
        "gpu_seconds, record, created) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, r["round"], r.get("action"), r.get("outcome"),
         gate.get("chosen_candidate") if r.get("outcome") == "ACCEPT" else None, r.get("rationale"),
         r.get("llm_tokens"), r.get("llm_seconds"), r.get("llm_cost_usd"), r.get("gpu_seconds"), record, _now()))
    proposed = ((r.get("reply") or {}).get("candidates")) or []
    measured = {c["candidate_id"]: c for c in r.get("candidates") or []}
    checked = {c["index"]: c for c in (r.get("check") or {}).get("candidates") or []}
    for idx in sorted(set(range(len(proposed))) | set(measured)):
        c = measured.get(idx) or (proposed[idx] if idx < len(proposed) else {})
        ok = checked.get(idx, {}).get("ok")
        m = measured.get(idx) or {}
        con.execute("INSERT INTO candidate (run_id, round, idx, rationale, passed_rules, val_ppl, weight_bytes) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, r["round"], idx, c.get("rationale"), None if ok is None else int(ok), m.get("val_ppl"),
                     (m.get("estimate") or {}).get("weight_bytes")))
        for seq, ch in enumerate(c.get("choices") or []):
            if isinstance(ch, dict) and isinstance(ch.get("layer"), int) and ch.get("strategy"):
                con.execute("INSERT INTO cut (run_id, round, idx, seq, layer, strategy) VALUES (?, ?, ?, ?, ?, ?)",
                            (run_id, r["round"], idx, seq, ch["layer"], ch["strategy"]))


def plan_record(index: int, a: AcceptedPlan) -> dict:
    """An accepted plan as the plan-JSON export people download (`accepted-NNN.json`)."""
    return {"format": PLAN_FORMAT, "version": 1, "index": index, "round": a.round, "val_ppl": a.val_ppl,
            "weight_bytes": a.weight_bytes, "plan": P.to_json(a.plan)}


class RunStore:
    """Checkpoints, accepted plans and the decision log of one run, in the project database under `root`. The
    run's folder (`root/<run-id>/`) holds its large files."""

    def __init__(self, run_dir: Path | str):
        self.dir = Path(run_dir)
        self.root = self.dir.parent
        with closing(self._db()) as con:
            if con.execute("SELECT 1 FROM run WHERE run_id = ?", (self.run_id,)).fetchone() is None:
                raise FileNotFoundError(f"no run {self.run_id} in {db.path(self.root)}")

    # ------------------------------------------------------------------------------------------ open and create

    @classmethod
    def create(cls, run_cfg: RunConfig, root: Path | str = DEFAULT_ROOT, run_id: str | None = None,
               deps_factory: str | None = None) -> RunStore:
        """A new run. `deps_factory` ("module:function", called as fn(RunConfig, run_dir) -> Deps) lets
        `pruneagent resume` rebuild the model, evaluator and agent for this run."""
        run_id = run_id or make_run_id(run_cfg, root)
        run_dir = Path(root) / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        with closing(db.connect(root)) as con, con:
            db.ensure_model(con, run_cfg.model_id)
            con.execute("INSERT INTO run (run_id, model_id, backend, search, memory_limit_bytes, status, created, "
                        "updated, host, pid, config, deps_factory) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?, ?, ?, ?)",
                        (run_id, run_cfg.model_id, run_cfg.agent_backend, run_cfg.search, run_cfg.limit_bytes,
                         _now(), _now(), socket.gethostname(), os.getpid(), run_cfg.model_dump_json(),
                         deps_factory))
        return cls(run_dir)

    @classmethod
    def open(cls, run_id: str, root: Path | str = DEFAULT_ROOT) -> RunStore:
        return cls(Path(root) / run_id)

    def _db(self) -> sqlite3.Connection:
        # one connection per operation: graph nodes may run on different threads
        return db.connect(self.root)

    @property
    def run_id(self) -> str:
        return self.dir.name

    def run_config(self) -> RunConfig:
        with closing(self._db()) as con:
            (config,) = con.execute("SELECT config FROM run WHERE run_id = ?", (self.run_id,)).fetchone()
        return RunConfig.model_validate_json(config)

    def info(self) -> RunInfo:
        with closing(self._db()) as con:
            row = con.execute("SELECT run_id, status, reason, round, created, updated, host, pid, deps_factory "
                              "FROM run WHERE run_id = ?", (self.run_id,)).fetchone()
            (n,) = con.execute("SELECT COUNT(*) FROM kept_plan WHERE run_id = ?", (self.run_id,)).fetchone()
        run_id, status, reason, rnd, created, updated, host, pid, factory = tuple(row)
        return RunInfo(run_id=run_id, status=status, reason=reason, round=rnd, created=created, updated=updated,
                       host=host, pid=pid, n_accepted=n, deps_factory=factory)

    def set_config(self, run_cfg: RunConfig) -> None:
        """Replace the run's config (resuming on the other agent backend)."""
        with closing(self._db()) as con, con:
            con.execute("UPDATE run SET config = ?, backend = ?, updated = ? WHERE run_id = ?",
                        (run_cfg.model_dump_json(), run_cfg.agent_backend, _now(), self.run_id))

    def set_status(self, status: str, reason: str | None = None) -> None:
        """running (also records this process, so another machine can take a run over), paused or finished."""
        with closing(self._db()) as con, con:
            con.execute("UPDATE run SET status = ?, reason = ?, updated = ?, host = ?, pid = ? WHERE run_id = ?",
                        (status, reason, _now(), socket.gethostname(), os.getpid(), self.run_id))

    def setup(self) -> dict | None:
        """Where the run's inputs come from (realrun.Setup, as a dict); None before it is saved."""
        with closing(self._db()) as con:
            (setup,) = con.execute("SELECT setup FROM run WHERE run_id = ?", (self.run_id,)).fetchone()
        return json.loads(setup) if setup else None

    def set_setup(self, setup: dict) -> None:
        with closing(self._db()) as con, con:
            con.execute("UPDATE run SET setup = ? WHERE run_id = ?", (json.dumps(setup), self.run_id))

    # ------------------------------------------------------------------------- the graph's four store methods

    def set_now(self, now: dict | None) -> None:
        """What the current round is doing (none between rounds), for the live view."""
        with closing(self._db()) as con, con:
            con.execute("UPDATE run SET now = ? WHERE run_id = ?",
                        (None if now is None else json.dumps({**now, "since": _now()}), self.run_id))

    def now(self) -> dict | None:
        with closing(self._db()) as con:
            (now,) = con.execute("SELECT now FROM run WHERE run_id = ?", (self.run_id,)).fetchone()
        return json.loads(now) if now else None

    def append_log(self, record: StepRecord) -> None:
        """One record of the decision log, committed before the graph moves on."""
        with closing(self._db()) as con, con:
            insert_round(con, self.run_id, record.model_dump_json())

    def checkpoint(self, state: dict) -> None:
        saved = {k: state[k] for k in Saved.__annotations__ if k in state}
        blob = _SAVED.dump_json(saved).decode()
        rnd = state.get("round") or 0
        with closing(self._db()) as con, con:
            con.execute("INSERT INTO checkpoint (run_id, round, created, state) VALUES (?, ?, ?, ?)",
                        (self.run_id, rnd, _now(), blob))
            con.execute("UPDATE run SET round = ?, updated = ? WHERE run_id = ?", (rnd, _now(), self.run_id))

    def save_accepted(self, index: int, accepted: AcceptedPlan) -> None:
        """Accepted plan `index`; any later index is discarded."""
        with closing(self._db()) as con, con:
            con.execute("DELETE FROM kept_plan WHERE run_id = ? AND idx >= ?", (self.run_id, index))
            con.execute("INSERT INTO kept_plan (run_id, idx, round, val_ppl, weight_bytes, plan, created) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (self.run_id, index, accepted.round, accepted.val_ppl, accepted.weight_bytes,
                         json.dumps(P.to_json(accepted.plan)), _now()))

    def restore(self, index: int) -> AcceptedPlan:
        """Rollback: accepted plan `index`; every later accepted plan is discarded."""
        with closing(self._db()) as con, con:
            row = con.execute("SELECT round, val_ppl, weight_bytes, plan FROM kept_plan WHERE run_id = ? AND idx = ?",
                              (self.run_id, index)).fetchone()
            if row is None:
                raise KeyError(f"no accepted plan {index} in run {self.run_id}")
            con.execute("DELETE FROM kept_plan WHERE run_id = ? AND idx > ?", (self.run_id, index))
        return _accepted(row)

    # ---------------------------------------------------------------------------------------- reading back

    def accepted(self) -> list[AcceptedPlan]:
        """The accepted-plan history, oldest first (index 0 is the unpruned model)."""
        with closing(self._db()) as con:
            rows = con.execute("SELECT round, val_ppl, weight_bytes, plan FROM kept_plan WHERE run_id = ? "
                               "ORDER BY idx", (self.run_id,)).fetchall()
        return [_accepted(r) for r in rows]

    def log_records(self) -> list[dict]:
        """The decision log as stored (one dict per round, the JSON as logged), oldest first."""
        with closing(self._db()) as con:
            rows = con.execute("SELECT record FROM round WHERE run_id = ? ORDER BY round", (self.run_id,)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def log(self) -> list[StepRecord]:
        """The decision log, one record per round."""
        with closing(self._db()) as con:
            rows = con.execute("SELECT record FROM round WHERE run_id = ? ORDER BY round", (self.run_id,)).fetchall()
        return [StepRecord.model_validate_json(r[0]) for r in rows]

    def load_checkpoint(self) -> dict | None:
        """The state at the last checkpoint, or None when the run never finished a round."""
        with closing(self._db()) as con:
            row = con.execute("SELECT state FROM checkpoint WHERE run_id = ? ORDER BY seq DESC LIMIT 1",
                              (self.run_id,)).fetchone()
        return dict(_SAVED.validate_json(row[0])) if row else None

    def sync(self, state: dict) -> None:
        """Before resuming from `state`: drop what an unfinished round wrote after it. Log records of later rounds
        go, and the accepted plans are made to match the checkpoint's."""
        last = state.get("round") or 0
        with closing(self._db()) as con, con:
            con.execute("DELETE FROM round WHERE run_id = ? AND round > ?", (self.run_id, last))
        accepted = state.get("accepted") or []
        for i, a in enumerate(accepted):
            self.save_accepted(i, a)
        with closing(self._db()) as con, con:
            con.execute("DELETE FROM kept_plan WHERE run_id = ? AND idx >= ?", (self.run_id, len(accepted)))


def _accepted(row) -> AcceptedPlan:
    rnd, val_ppl, weight_bytes, plan = tuple(row)
    return AcceptedPlan(round=rnd, plan=json.loads(plan), val_ppl=val_ppl, weight_bytes=weight_bytes)


# ------------------------------------------------------------------------------------------------ all runs


def _run_ids(root: Path | str) -> list[str]:
    if not db.path(root).exists():
        return []
    with closing(db.connect(root)) as con:
        return [r[0] for r in con.execute("SELECT run_id FROM run ORDER BY run_id")]


def list_runs(root: Path | str = DEFAULT_ROOT) -> list[RunInfo]:
    """Every run under `root`, oldest first."""
    return [RunStore.open(r, root).info() for r in _run_ids(root)]




class ResumeError(Exception):
    """No run to resume, or more than one and no id given. The message says which and lists them."""


def pick_run(root: Path | str = DEFAULT_ROOT, run_id: str | None = None) -> RunStore:
    """The run to resume: `run_id`, or the only paused (or interrupted) run when no id is given. Refuses, listing
    the candidates, when several are paused; refuses a finished run or one still running."""
    if run_id is not None:
        try:
            store = RunStore.open(run_id, root)
        except FileNotFoundError:
            raise ResumeError(f"no run {run_id!r} under {root}") from None
        info = store.info()
        if not info.resumable:
            raise ResumeError(f"run {run_id} is {info.describe()}: nothing to resume")
        return store
    paused = [r for r in list_runs(root) if r.resumable]
    if not paused:
        raise ResumeError(f"no paused run under {root}")
    if len(paused) > 1:
        listing = "\n".join(f"  {r.run_id}  ({r.describe()}, round {r.round})" for r in paused)
        raise ResumeError(f"{len(paused)} runs are paused; give the id of the one to resume:\n{listing}")
    return RunStore.open(paused[0].run_id, root)


def past_rates(root: Path | str, model_id: str) -> list[dict]:
    """Active time and rounds per MB cut in this model's finished runs (agent time + candidate checks, from the
    decision logs; pauses not counted). Used to say how long a new run will take."""
    out = []
    for info in list_runs(root):
        if info.state != "finished":
            continue
        store = RunStore.open(info.run_id, root)
        try:
            if store.run_config().model_id != model_id:
                continue
            kept = store.accepted()
            log = store.log()
        except (OSError, ValueError):
            continue
        mb = (kept[0].weight_bytes - kept[-1].weight_bytes) / 1e6 if len(kept) > 1 else 0
        if mb <= 0 or not log:
            continue
        seconds = sum(r.llm_seconds + r.gpu_seconds for r in log)
        out.append({"run": info.run_id, "minutes_per_mb": seconds / 60 / mb, "rounds_per_mb": len(log) / mb,
                    "minutes_per_round": seconds / 60 / len(log)})
    return out


def time_estimate(rates: list[dict], to_free_mb: float, max_rounds: int, sweep_layers: int | None = None) -> dict | None:
    """How long a new run will take. `minutes` is the usual range (fastest and slowest past pace per MB cut);
    `worst_minutes` is the round cap at the slowest past pace per round, which a run reaches when it undoes its own
    work or stalls near the limit. Both are capped by the round cap.

    A sweep (search.py) has exactly one round per layer (`sweep_layers`), so its range is that many rounds at the
    fastest and slowest past pace per round."""
    if not rates:
        return None
    if sweep_layers:
        paces = [r["minutes_per_round"] for r in rates]
        # worst case: the pass ends above the limit and the run continues with several layers per step
        worst = sweep_layers + max_rounds
        return {"minutes": [min(paces) * sweep_layers, max(paces) * sweep_layers],
                "rounds": [sweep_layers, sweep_layers], "worst_minutes": max(paces) * worst,
                "max_rounds": worst, "based_on_runs": len(rates)}
    per_round = max(r["minutes_per_round"] for r in rates)
    worst = max_rounds * per_round
    return {"minutes": [min(min(r["minutes_per_mb"] for r in rates) * to_free_mb, worst),
                        min(max(r["minutes_per_mb"] for r in rates) * to_free_mb, worst)],
            "rounds": [min(min(r["rounds_per_mb"] for r in rates) * to_free_mb, max_rounds),
                       min(max(r["rounds_per_mb"] for r in rates) * to_free_mb, max_rounds)],
            "worst_minutes": worst, "max_rounds": max_rounds, "based_on_runs": len(rates)}


RECENT_ROUNDS = 10


def _sweep_layers(cfg, kept) -> int | None:
    """The number of layers when the run is a sweep (search.py: one round per layer), else None."""
    from pruneagent.search import get

    return len(kept[0].plan) if kept and get(cfg.search).order == "sweep" else None


def time_left(store: RunStore, rates: list[dict]) -> dict | None:
    """How long a running run still needs, from its own progress: MB still to cut times its own pace so far, and
    the slowest past pace for the upper end. Pace per round is the last RECENT_ROUNDS rounds (the agent slows as
    its history grows). Capped by the rounds left."""
    cfg = store.run_config()
    kept, log = store.accepted(), store.log()
    if len(kept) < 1 or not log:
        return None
    limit_mb = cfg.device.memory_limit_gb * 1e9 / 1e6
    left_mb = max(0.0, kept[-1].weight_bytes / 1e6 - limit_mb)
    recent = log[-RECENT_ROUNDS:]
    per_round = sum(r.llm_seconds + r.gpu_seconds for r in recent) / 60 / len(recent)
    sweep, before = _sweep_layers(cfg, kept), 0
    if sweep:  # one round per layer: what's left is the layers not yet decided
        decided = 0
        for i, r in enumerate(log):
            decided += r.outcome in ("ACCEPT", "ROLLBACK", "LEFT")
            if decided >= sweep:  # the pass ended above the limit: several layers per step from here (search.py)
                before = i + 1
                break
        else:
            rounds_left = max(0, sweep - decided)
            return {"minutes": [rounds_left * per_round, rounds_left * per_round],
                    "worst_minutes": rounds_left * per_round, "rounds_left": rounds_left, "mb_left": left_mb}
    rounds_left = max(0, cfg.rules.max_rounds - (len(log) - before))
    cap = rounds_left * per_round
    cut_mb = (kept[0].weight_bytes - kept[-1].weight_bytes) / 1e6
    paces = [r["minutes_per_mb"] for r in rates]
    if cut_mb > 0:
        paces.append(sum(r.llm_seconds + r.gpu_seconds for r in log) / 60 / cut_mb)
    if not paces:
        return {"minutes": None, "worst_minutes": cap, "rounds_left": rounds_left, "mb_left": left_mb}
    return {"minutes": [min(min(paces) * left_mb, cap), min(max(paces) * left_mb, cap)],
            "worst_minutes": cap, "rounds_left": rounds_left, "mb_left": left_mb}
