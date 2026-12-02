# ADR-010: One Database for Every Record and Result

- **Status:** Done (2026-12-01): steps 1–4 below, after the 10% run's perplexity and question checks
- **Date:** 2026-12-01
- **Deciders:** Steph Xu
- **Related:** ADR-001 (resume), ADR-002 (plans and undo), ADR-004 (evaluation), ADR-005 (logging), ADR-008 (web application)

## Context

What PruneAgent records is spread over three kinds of storage, with no single rule for which goes where:

| Data | Where it is today | Written by |
|---|---|---|
| Run status, settings, resume points, kept steps | `runs/<run>/run.sqlite` (one database per run) | the run |
| Each kept plan | `runs/<run>/plans/*.json` | the run |
| Every round: the AI's reply, the rule check, the keep-or-undo decision, usage | `runs/<run>/decisions.jsonl` | the run |
| What the run is doing now | `runs/<run>/now.json` | the run |
| Where the run's inputs came from | `runs/<run>/setup.json` | the run |
| Perplexity, 7 question sets, MMLU, tuning check | `runs/<run>/heldout.json`, `accuracy.json`, `mmlu.json`, `tuning.json` | check scripts |
| Speed and memory of a run's models | `results/final_speed/*.json`, linked by a `"run"` field inside | `final_speed.py` |
| Device profiles | `results/speed/devices/*.json`, `results/final_speed/devices/*.json` | `device-test` |
| Quick tests and per-layer damage the agent reads | `results/probes/*.json`, `results/damage_table/*.json` | `probe`, `damage_table.py` |
| FLAP at each cut | `results/flap_curve/*.json` | `flap_curve.py` |
| Models a user added | a JSON list (`models.py`) | the app |
| Every AI call | `runs/agent_usage.jsonl` | the agent client |
| Workflows (jobs) and their steps | `runs/workflows.sqlite` | the tools service |
| Which runs are the final experiment, criteria verdicts | `results/final/experiment.json` | by hand |

Consequences:

- **Every reader parses its own format.** `service/views.py` reads seven formats; the report reads others. A changed field breaks a reader only at run time.
- **Nothing checks the data.** A results file can name a run that does not exist, or miss a field, and nothing notices.
- **Links are by file name or by a field inside the file.** Speed results find their run through a `"run"` field. Damage tables are found by building a file name.
- **No question across runs is cheap.** "Every 1.7B run with MMLU below 30%" means opening every folder.
- **A result written halfway is possible.** A JSON file written while a process dies is lost or cut short (some writers use a temporary file and rename, some do not).

## Principle

**Every record and every measurement lives in one SQLite database, `runs/pruneagent.sqlite`. Files hold only large binary data: model weights, usage-score tensors, the data cache and process logs. The database stores each file's path and SHA-256. Code reads records only from the database; JSON files are exports for people, never read back by code.**

## Options

| Option | For | Against |
|---|---|---|
| A. Keep files, add a schema check on each | Least change | Still seven formats, still no links or questions across runs |
| B. One database per run (extend `run.sqlite`) | A run folder stays self-contained | Questions across runs still open every file; speed, devices and the final experiment have no run to live in |
| **C. One database for the project** | One schema, real links, questions across runs, transactions | One file to back up; a run is shared by export, not by copying its folder |
| D. A database server (Postgres) | Many users and machines | A server to run for one person on one Mac (see ADR-008: local and single user) |

## Decision

Option C. SQLite in WAL mode (several processes write: the tools service, the run, the checks), `busy_timeout` 10 s, foreign keys on, schema version in `PRAGMA user_version` with numbered migrations in code.

## Schema

Names in `snake_case`. `TEXT` times are UTC ISO 8601. `JSON` columns hold data that is read whole and never queried inside (an AI reply, a full plan, a resume state); everything that is compared or counted is a column.

### Models and devices

```sql
CREATE TABLE model (                      -- a model PruneAgent can prune (built in, or added by the user)
  model_id      TEXT PRIMARY KEY,         -- "Qwen/Qwen3-1.7B-Base"
  revision      TEXT NOT NULL,            -- pinned commit
  weight_bytes  INTEGER,                  -- original size
  added_by      TEXT NOT NULL,            -- 'built_in' | 'user'
  added_at      TEXT NOT NULL);

CREATE TABLE device (                     -- a measured machine (device-test)
  device_id       INTEGER PRIMARY KEY,
  name            TEXT NOT NULL,          -- "m4", "t4"
  torch_device    TEXT NOT NULL,          -- "mps", "cuda"
  device_name     TEXT,                   -- "Apple M4 GPU", "Tesla T4"
  bandwidth_gbs   REAL NOT NULL,
  compute_tflops  REAL NOT NULL,
  memory_total_gb REAL,
  measured_at     TEXT NOT NULL,
  environment     JSON NOT NULL,          -- platform, torch version, raw test repeats
  UNIQUE (name, measured_at));
```

### Inputs a run reads

```sql
CREATE TABLE input_table (                -- quick tests and per-layer damage, measured once per model and device
  input_id    INTEGER PRIMARY KEY,
  kind        TEXT NOT NULL CHECK (kind IN ('probes', 'damage')),
  model_id    TEXT NOT NULL REFERENCES model,
  torch_device TEXT NOT NULL, dtype TEXT NOT NULL,
  data        TEXT NOT NULL,              -- "c4" (calibration source)
  created     TEXT NOT NULL,
  content     JSON NOT NULL,              -- the table as the agent's prompt reads it
  UNIQUE (kind, model_id, torch_device, dtype, data, created));

CREATE TABLE blob (                       -- large files the database points to
  blob_id  INTEGER PRIMARY KEY,
  kind     TEXT NOT NULL,                 -- 'scores' | 'model_dir' | 'model_zip' | 'data' | 'log'
  path     TEXT NOT NULL UNIQUE,          -- relative to the project folder
  sha256   TEXT, bytes INTEGER, created TEXT NOT NULL);
```

### Runs

```sql
CREATE TABLE run (
  run_id        TEXT PRIMARY KEY,         -- "20261122-1608-qwen3-1.7b-codex"
  model_id      TEXT NOT NULL REFERENCES model,
  revision      TEXT NOT NULL,
  backend       TEXT NOT NULL,            -- "codex"
  search        TEXT NOT NULL,            -- "multi_layer" | "layer_by_layer"
  memory_limit_bytes INTEGER NOT NULL,
  device_id     INTEGER REFERENCES device,
  status        TEXT NOT NULL,            -- running | paused | finished | failed
  reason        TEXT,
  round         INTEGER NOT NULL DEFAULT 0,
  host TEXT, pid INTEGER,
  created TEXT NOT NULL, updated TEXT NOT NULL,
  config        JSON NOT NULL,            -- the full RunConfig
  probes_id     INTEGER REFERENCES input_table,
  damage_id     INTEGER REFERENCES input_table,
  scores_blob   INTEGER REFERENCES blob,
  setup         JSON NOT NULL,            -- the rest of setup.json (prompt builder, data dir)
  now           JSON,                     -- what the current round is doing (was now.json); NULL when idle
  release       TEXT);                    -- tools release (commit) that ran it

CREATE TABLE round (                      -- one line of decisions.jsonl
  run_id     TEXT NOT NULL REFERENCES run ON DELETE CASCADE,
  round      INTEGER NOT NULL,
  action     TEXT NOT NULL,               -- the AI's action
  outcome    TEXT,                        -- ACCEPT | ROLLBACK | INVALID | NULL (left)
  chosen     INTEGER,                     -- candidate kept, if any
  rationale  TEXT,
  reply      JSON NOT NULL,               -- the AI's reply as received
  rule_check JSON NOT NULL,               -- reasons the rule check gave
  ai_tokens  INTEGER, ai_seconds REAL, ai_cost_usd REAL, gpu_seconds REAL,
  created    TEXT NOT NULL,
  PRIMARY KEY (run_id, round));

CREATE TABLE candidate (                  -- one idea the AI proposed in a round, and what it measured
  run_id     TEXT NOT NULL, round INTEGER NOT NULL, idx INTEGER NOT NULL,
  rationale  TEXT,
  passed_rules INTEGER NOT NULL,          -- 0/1
  val_ppl    REAL,                        -- NULL when not measured
  weight_bytes INTEGER,
  plan       JSON,
  PRIMARY KEY (run_id, round, idx),
  FOREIGN KEY (run_id, round) REFERENCES round ON DELETE CASCADE);

CREATE TABLE cut (                        -- one single step inside a candidate
  run_id TEXT NOT NULL, round INTEGER NOT NULL, idx INTEGER NOT NULL, seq INTEGER NOT NULL,
  layer    INTEGER NOT NULL,              -- 0-based
  strategy TEXT NOT NULL CHECK (strategy IN ('narrow_mlp', 'remove_attention_group', 'drop_layer', 'wanda')),
  PRIMARY KEY (run_id, round, idx, seq),
  FOREIGN KEY (run_id, round, idx) REFERENCES candidate ON DELETE CASCADE);

CREATE TABLE kept_plan (                  -- the accepted table today, plus plans/*.json
  run_id TEXT NOT NULL REFERENCES run ON DELETE CASCADE,
  idx INTEGER NOT NULL,                   -- 0 = the original model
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

CREATE TABLE ai_call (                    -- every AI call (was agent_usage.jsonl)
  call_id INTEGER PRIMARY KEY,
  run_id  TEXT REFERENCES run,            -- NULL for calls outside a run
  tag TEXT, key TEXT, backend TEXT NOT NULL, model TEXT, reasoning_effort TEXT,
  instructions_sha TEXT, cached INTEGER, ok INTEGER, attempt INTEGER,
  seconds REAL, input_tokens INTEGER, cached_input_tokens INTEGER, output_tokens INTEGER,
  reasoning_tokens INTEGER,
  created TEXT NOT NULL);
```

### Evaluated models and results

Every check measures some **variant**: the original, the agent's model, or FLAP at the same memory limit. Results point at a variant, not at a file name.

```sql
CREATE TABLE variant (
  variant_id   INTEGER PRIMARY KEY,
  run_id       TEXT REFERENCES run,       -- NULL for a model outside a run (a FLAP-curve point)
  method       TEXT NOT NULL CHECK (method IN ('original', 'agent', 'flap')),
  model_id     TEXT NOT NULL REFERENCES model,
  target_bytes INTEGER,                   -- FLAP: the memory limit it was cut to
  weight_bytes INTEGER NOT NULL,
  plan         JSON,                      -- NULL for the original
  UNIQUE (run_id, method, target_bytes));

CREATE TABLE evaluation (                 -- one sitting of one check: heldout | accuracy | mmlu | speed | tuning
  eval_id    INTEGER PRIMARY KEY,
  kind       TEXT NOT NULL,
  variant_id INTEGER NOT NULL REFERENCES variant,
  device_id  INTEGER REFERENCES device,
  torch_device TEXT NOT NULL, dtype TEXT NOT NULL,
  settings   JSON NOT NULL,               -- windows, prompt length, repeats, lm-eval version...
  release    TEXT,                        -- code commit that measured it
  seconds    REAL,
  created    TEXT NOT NULL);

CREATE TABLE score (                      -- one number from an evaluation
  eval_id  INTEGER NOT NULL REFERENCES evaluation ON DELETE CASCADE,
  metric   TEXT NOT NULL,                 -- ppl | acc | acc_norm | decode_tok_s | prefill_tok_s | peak_memory_bytes
  subset   TEXT NOT NULL,                 -- wikitext2_test | c4_unseen | boolq | mmlu_stem | mmlu_abstract_algebra | all
  value    REAL NOT NULL,
  stderr   REAL,
  n        INTEGER,                       -- questions or windows behind the number
  rep      INTEGER NOT NULL DEFAULT 0,    -- speed: one row per timed repeat; 0 otherwise
  PRIMARY KEY (eval_id, metric, subset, rep));
```

Question-weighted accuracy is not stored; it is computed from the per-set rows (`SUM(value * n) / SUM(n)`), so there is one rule for it everywhere. The same goes for speed medians and for the counts of proposed and kept cuts.

### Jobs (moved from `workflows.sqlite`, unchanged)

```sql
CREATE TABLE workflow (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, params JSON NOT NULL,
  state TEXT NOT NULL, reason TEXT, run_id TEXT REFERENCES run, release TEXT, step INTEGER NOT NULL DEFAULT 0,
  want TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE workflow_step (workflow_id INTEGER NOT NULL REFERENCES workflow, idx INTEGER NOT NULL,
  name TEXT NOT NULL, state TEXT NOT NULL, pid INTEGER, started TEXT, ended TEXT, exit_code INTEGER,
  log_blob INTEGER REFERENCES blob, attempts INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (workflow_id, idx));
```

### The final experiment

```sql
CREATE TABLE experiment (
  name TEXT PRIMARY KEY,                  -- "final"
  title TEXT NOT NULL, model_id TEXT NOT NULL REFERENCES model, created TEXT NOT NULL);
CREATE TABLE experiment_run (
  name TEXT NOT NULL REFERENCES experiment, run_id TEXT NOT NULL REFERENCES run,
  scored INTEGER NOT NULL DEFAULT 0,      -- 1 = the cut the criteria are scored on (10%)
  PRIMARY KEY (name, run_id));
CREATE TABLE criterion (
  name TEXT NOT NULL REFERENCES experiment, id TEXT NOT NULL,   -- "S1"
  text TEXT NOT NULL, verdict TEXT NOT NULL, detail TEXT NOT NULL,
  PRIMARY KEY (name, id));
```

## Out of scope

- **Large binary files** stay files (weights, model zips, score tensors, the data cache, process logs); the `blob` table points at them.
- **Phase 1–3 research results** in `results/` (Wanda and FLAP reference checks, the subset and effort studies, the earlier speed checks) stay as files, frozen as they are. The app and the runs do not read them; they back findings already written up. The FLAP curve is the exception: the app reads it, so it is imported as `variant` + `evaluation` rows.

## Sharing and safety

- `pruneagent export <run>` writes one folder (JSON per table plus the model zip) and `pruneagent import` reads it, so a run can still be handed to someone or archived with the report.
- A copy of the database is made with SQLite's online backup before every migration and once a day by the tools service (`runs/backups/`, last 7 kept).
- One writer per row: the run writes its own rows, each check writes its own evaluation in one transaction, so a check that dies leaves no half result.

## Moving over

Each phase ends with the app's API giving the same answers as before (a test compares every `/api/*` response for every existing run, before and after).

1. **Schema and import.** Create the database; an import command reads every existing run folder and results file into it. It can run again without making duplicates. Files are not changed.
2. **Readers.** `service/views.py`, the report and resume read from the database.
3. **Writers.** The run, the check scripts, `final_speed.py`, `device-test`, the agent client and the tools service write to the database; files are no longer written (exports only).
4. **Clean-up.** Old per-run `run.sqlite`, `decisions.jsonl`, the results JSON files and `workflows.sqlite` move to `runs/archive-pre-010/`.

## Decisions made on the way

1. **Timing against the 10% run.** The 10% run (`20261201-1619-qwen3-1.7b-codex`) and its checks finished on the release before this change and were imported like every earlier run.
2. **Research results.** Phase 1–3 files under `results/` stay frozen as files (see Out of scope).

## As built (where it differs from the schema above)

- **Code:** `db.py` (schema, migrations, backup), `runstore.py` (runs), `evals.py` (checks, speed, FLAP curve), `inputs.py` (quick tests, damage tables, device profiles), `importer.py` (import, export, archive); the job store, the AI-call ledger and the user's model list use the same database. CLI: `pruneagent db import | export | backup | archive`.
- **`round.record`** keeps each decision-log record exactly as logged (JSON), next to the columns, so the app shows it unchanged. `candidate` and `cut` are filled from it for questions across runs.
- **`evaluation.weight_bytes`**: each check keeps the size it measured (the speed test counts 512 bytes more than the run for the same model); `variant.weight_bytes` is the first one seen. A sitting's key includes the machine (`kind, variant, torch_device, tag`): the Mac and the T4 both have a sitting "a".
- **MMLU subject groups are stored** as score rows, since lm-eval decides the grouping; the seven-set question-weighted accuracy and speed medians are computed, not stored.
- **Input tables are found by name** (`qwen3-1.7b-base__mps__float16`, `...__c4` for damage); a run's setup still records them as paths, of which only the name is used.
- **`workflow_step.log`** stays a path (process logs are files); no `blob` row per log. `blob` has the saved model zips.
- **Committed files under `results/` stay** as exports people read (`final_speed/`, `flap_curve/`, `probes/`, `damage_table/`, `speed/devices/`, `final/experiment.json`). `db import` adds what the database lacks from them and never replaces newer rows. `final_speed.py` still writes its export file; on Colab, where there is no database, that file is how a sitting comes in. `results/final/experiment.json` is edited by hand and brought in with `db import`.
- **Old releases:** a job started on a release from before this change still writes files; when one of its steps ends, the tools service imports that run's files (`importer.catch_up`).
- **Checked:** every `/api/*` response for every run (66) is identical before the move, after the import, and after the old files were archived; every record read back from the database equals its file.
