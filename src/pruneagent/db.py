"""The project database (ADR-010): every record and every measurement, in one SQLite file, `runs/pruneagent.sqlite`.

Files hold only large binary data (model weights, usage scores, the data cache, process logs); the database keeps
their paths. Code reads records only from here; JSON files are exports for people (`pruneagent db export`).

Several processes write at once (the tools service, a run, a check), so the database runs in WAL mode with a
10-second busy timeout and foreign keys on. The schema version is `PRAGMA user_version`; `MIGRATIONS` holds one
script per version, applied in order when a connection opens, after an online backup to `runs/backups/`.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

NAME = "pruneagent.sqlite"
BACKUPS = "backups"
KEEP_BACKUPS = 7

_V1 = """
CREATE TABLE model (                      -- a model PruneAgent can prune (built in, or added by the user)
  model_id      TEXT PRIMARY KEY,
  revision      TEXT,                     -- pinned commit, when known
  weight_bytes  INTEGER,
  added_by      TEXT NOT NULL,            -- 'built_in' | 'user' | 'run'
  added_at      TEXT NOT NULL);

CREATE TABLE device (                     -- a measured machine (device-test)
  device_id       INTEGER PRIMARY KEY,
  name            TEXT NOT NULL,          -- "m4", "t4", "t4_10pct"
  torch_device    TEXT NOT NULL,
  device_name     TEXT,
  bandwidth_gbs   REAL,
  compute_tflops  REAL,
  memory_total_gb REAL,
  measured_at     TEXT NOT NULL,
  environment     JSON NOT NULL,          -- the rest of the measurement record
  UNIQUE (name, measured_at));

CREATE TABLE input_table (                -- quick tests and per-layer damage, measured once per model and device
  input_id     INTEGER PRIMARY KEY,
  kind         TEXT NOT NULL CHECK (kind IN ('probes', 'damage')),
  name         TEXT NOT NULL,             -- "<model>__<device>__<dtype>", the name runs look it up by
  model_id     TEXT,
  torch_device TEXT, dtype TEXT,
  created      TEXT NOT NULL,
  content      JSON NOT NULL,             -- the table as the agent's prompt reads it
  UNIQUE (kind, name));

CREATE TABLE blob (                       -- large files the database points to
  blob_id  INTEGER PRIMARY KEY,
  kind     TEXT NOT NULL,                 -- 'scores' | 'model_zip' | 'log'
  path     TEXT NOT NULL UNIQUE,
  sha256   TEXT, bytes INTEGER, created TEXT NOT NULL);

CREATE TABLE run (
  run_id        TEXT PRIMARY KEY,
  model_id      TEXT NOT NULL REFERENCES model,
  backend       TEXT NOT NULL,
  search        TEXT NOT NULL,
  memory_limit_bytes INTEGER NOT NULL,
  status        TEXT NOT NULL,            -- running | paused | finished
  reason        TEXT,
  round         INTEGER NOT NULL DEFAULT 0,
  host TEXT, pid INTEGER,
  created TEXT NOT NULL, updated TEXT NOT NULL,
  config        JSON NOT NULL,            -- the full RunConfig
  deps_factory  TEXT,                     -- "module:function" that rebuilds the run's parts on resume
  setup         JSON,                     -- where the run's inputs come from (realrun.Setup)
  now           JSON);                    -- what the current round is doing; NULL between rounds

CREATE TABLE round (                      -- one record of the decision log
  run_id     TEXT NOT NULL REFERENCES run ON DELETE CASCADE,
  round      INTEGER NOT NULL,
  action     TEXT,                        -- the AI's action; NULL when its reply could not be read
  outcome    TEXT,                        -- ACCEPT | ROLLBACK | INVALID | LEFT | NULL
  chosen     INTEGER,                     -- candidate kept, if any
  rationale  TEXT,
  ai_tokens  INTEGER, ai_seconds REAL, ai_cost_usd REAL, gpu_seconds REAL,
  record     JSON NOT NULL,               -- the whole StepRecord, exactly as logged
  created    TEXT NOT NULL,
  PRIMARY KEY (run_id, round));

CREATE TABLE candidate (                  -- one idea the AI proposed in a round, and what it measured
  run_id     TEXT NOT NULL, round INTEGER NOT NULL, idx INTEGER NOT NULL,
  rationale  TEXT,
  passed_rules INTEGER,                   -- 0/1; NULL when the reply was refused as a whole
  val_ppl    REAL,                        -- NULL when not measured
  weight_bytes INTEGER,
  PRIMARY KEY (run_id, round, idx),
  FOREIGN KEY (run_id, round) REFERENCES round ON DELETE CASCADE);

CREATE TABLE cut (                        -- one single step inside a candidate
  run_id TEXT NOT NULL, round INTEGER NOT NULL, idx INTEGER NOT NULL, seq INTEGER NOT NULL,
  layer    INTEGER NOT NULL,              -- 0-based
  strategy TEXT NOT NULL,
  PRIMARY KEY (run_id, round, idx, seq),
  FOREIGN KEY (run_id, round, idx) REFERENCES candidate ON DELETE CASCADE);

CREATE TABLE kept_plan (                  -- the accepted-plan history (ADR-002); idx 0 is the original model
  run_id TEXT NOT NULL REFERENCES run ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  round INTEGER NOT NULL,
  val_ppl REAL NOT NULL, weight_bytes INTEGER NOT NULL,
  plan JSON NOT NULL,
  created TEXT NOT NULL,
  PRIMARY KEY (run_id, idx));

CREATE TABLE checkpoint (                 -- resume points (ADR-001)
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL REFERENCES run ON DELETE CASCADE,
  round INTEGER NOT NULL, created TEXT NOT NULL,
  state JSON NOT NULL);
CREATE INDEX checkpoint_run ON checkpoint (run_id, seq);

CREATE TABLE ai_call (                    -- every AI call
  call_id INTEGER PRIMARY KEY,
  run_id  TEXT,                           -- the run it was for, when known
  tag TEXT, key TEXT, backend TEXT, model TEXT, reasoning_effort TEXT,
  instructions_sha TEXT, cached INTEGER, ok INTEGER, attempt INTEGER,
  seconds REAL, input_tokens INTEGER, cached_input_tokens INTEGER, output_tokens INTEGER,
  reasoning_tokens INTEGER,
  extra   JSON,                           -- any other field of the call record
  imported INTEGER NOT NULL DEFAULT 0,    -- 1: read from the old runs/agent_usage.jsonl
  created TEXT NOT NULL);
CREATE INDEX ai_call_run ON ai_call (run_id);

CREATE TABLE variant (                    -- a model a check measured: the original, the agent's, or FLAP's
  variant_id   INTEGER PRIMARY KEY,
  run_id       TEXT REFERENCES run ON DELETE CASCADE,  -- NULL for a model outside a run (a FLAP-curve point)
  method       TEXT NOT NULL CHECK (method IN ('original', 'agent', 'flap')),
  model_id     TEXT NOT NULL REFERENCES model,
  target_bytes INTEGER NOT NULL DEFAULT 0,  -- FLAP: the size it was cut to; 0 for the original and the agent's
  weight_bytes INTEGER NOT NULL);
CREATE UNIQUE INDEX variant_key ON variant (COALESCE(run_id, ''), model_id, method, target_bytes);

CREATE TABLE evaluation (                 -- one sitting of one check: heldout | accuracy | mmlu | tuning | speed | flap_curve
  eval_id    INTEGER PRIMARY KEY,
  kind       TEXT NOT NULL,
  variant_id INTEGER NOT NULL REFERENCES variant ON DELETE CASCADE,
  device_id  INTEGER REFERENCES device,
  torch_device TEXT,
  tag        TEXT NOT NULL DEFAULT '',    -- speed: the sitting ("10pct-a"); '' for one-sitting checks
  weight_bytes INTEGER,                   -- the size this check measured (counting rules differ slightly)
  settings   JSON NOT NULL,               -- everything about how it was measured
  seconds    REAL,
  created    TEXT NOT NULL);
CREATE UNIQUE INDEX evaluation_key ON evaluation (kind, variant_id, COALESCE(torch_device, ''), tag);

CREATE TABLE score (                      -- one number from an evaluation
  eval_id  INTEGER NOT NULL REFERENCES evaluation ON DELETE CASCADE,
  metric   TEXT NOT NULL,                 -- ppl | acc | acc_norm | decode_tok_s | prefill_tok_s | peak_memory_bytes
  subset   TEXT NOT NULL,                 -- wikitext2_test | c4_unseen | boolq | mmlu_stem | all ...
  value    REAL NOT NULL,
  stderr   REAL,
  n        INTEGER,                       -- questions behind the number
  rep      INTEGER NOT NULL DEFAULT 0,    -- speed: one row per timed repeat
  PRIMARY KEY (eval_id, metric, subset, rep));

CREATE TABLE workflow (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, params JSON NOT NULL,
  state TEXT NOT NULL, reason TEXT, run_id TEXT, release TEXT, step INTEGER NOT NULL DEFAULT 0,
  want TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE workflow_step (workflow_id INTEGER NOT NULL REFERENCES workflow ON DELETE CASCADE, idx INTEGER NOT NULL,
  name TEXT NOT NULL, state TEXT NOT NULL, pid INTEGER, started TEXT, ended TEXT, exit_code INTEGER,
  log TEXT, attempts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (workflow_id, idx));

CREATE TABLE experiment (
  name TEXT PRIMARY KEY,                  -- "final"
  about TEXT, model_id TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE experiment_run (
  name TEXT NOT NULL REFERENCES experiment ON DELETE CASCADE, run_id TEXT NOT NULL REFERENCES run,
  pos INTEGER NOT NULL,
  scored INTEGER NOT NULL DEFAULT 0,      -- 1 = the cut the criteria are scored on
  PRIMARY KEY (name, run_id));
CREATE TABLE criterion (
  name TEXT NOT NULL REFERENCES experiment ON DELETE CASCADE, id TEXT NOT NULL,
  pos INTEGER NOT NULL,
  text TEXT NOT NULL, verdict TEXT NOT NULL, detail TEXT NOT NULL,
  PRIMARY KEY (name, id));
"""

MIGRATIONS = [_V1]  # MIGRATIONS[i] takes the database from version i to i + 1


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def path(root: Path | str) -> Path:
    """The database under a runs folder."""
    return Path(root) / NAME


def connect(root: Path | str) -> sqlite3.Connection:
    """A connection to `<root>/pruneagent.sqlite`, created or brought up to date first. One per operation: callers
    use it as `with closing(connect(root)) as con, con:` (one transaction)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path(root), timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 10000")
    con.execute("PRAGMA foreign_keys = ON")
    (version,) = con.execute("PRAGMA user_version").fetchone()
    if version < len(MIGRATIONS):
        _migrate(con, root, version)
    return con


def _statements(script: str) -> list[str]:
    out, buf = [], ""
    for part in script.split(";"):
        buf += part + ";"
        if sqlite3.complete_statement(buf):  # a ";" inside a comment does not end the statement
            if buf.strip(" \n;"):
                out.append(buf)
            buf = ""
    return out


def _migrate(con: sqlite3.Connection, root: Path, version: int) -> None:
    con.execute("PRAGMA journal_mode = WAL")
    if version > 0:
        backup(root, f"before-v{version + 1}")
    level, con.isolation_level = con.isolation_level, None  # transactions by hand
    try:
        for v in range(version, len(MIGRATIONS)):
            con.execute("BEGIN IMMEDIATE")  # one process migrates; the others wait here, then skip
            if con.execute("PRAGMA user_version").fetchone()[0] != v:
                con.execute("COMMIT")
                continue
            try:
                for stmt in _statements(MIGRATIONS[v]):
                    con.execute(stmt)
                con.execute(f"PRAGMA user_version = {v + 1}")
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
    finally:
        con.isolation_level = level


def backup(root: Path | str, label: str = "daily") -> Path | None:
    """An online copy of the database to `<root>/backups/` (SQLite's backup API: consistent while others write).
    Keeps the last KEEP_BACKUPS copies. None when there is no database yet."""
    root = Path(root)
    if not path(root).exists():
        return None
    out_dir = root / BACKUPS
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"pruneagent-{datetime.now(UTC):%Y%m%d-%H%M%S}-{label}.sqlite"
    with closing(sqlite3.connect(path(root), timeout=10)) as src, closing(sqlite3.connect(out)) as dst:
        src.backup(dst)
    for old in sorted(out_dir.glob("pruneagent-*.sqlite"))[:-KEEP_BACKUPS]:
        old.unlink(missing_ok=True)
    return out


def ensure_model(con: sqlite3.Connection, model_id: str, added_by: str = "run", revision: str | None = None,
                 weight_bytes: int | None = None) -> None:
    """The model's row, made if missing; known revision and size filled in when given."""
    con.execute("INSERT OR IGNORE INTO model (model_id, revision, weight_bytes, added_by, added_at) "
                "VALUES (?, ?, ?, ?, ?)", (model_id, revision, weight_bytes, added_by, now()))
    if revision is not None:
        con.execute("UPDATE model SET revision = ? WHERE model_id = ? AND revision IS NULL", (revision, model_id))
    if weight_bytes is not None:
        con.execute("UPDATE model SET weight_bytes = ? WHERE model_id = ? AND weight_bytes IS NULL",
                    (weight_bytes, model_id))
