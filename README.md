# PruneAgent

An LLM agent that prunes Qwen3 to fit a memory limit you set for your device (and, optionally, a speed target) while keeping as much quality as possible. The comparison is Baseline: FLAP, an existing pruning method cut to the same memory limit: the question is whether the agent keeps more quality (perplexity and accuracy) than FLAP does. The pruned model is actually smaller and faster. Design: [`ARCHITECTURE.md`](ARCHITECTURE.md); plan: [`WORKPLAN.md`](WORKPLAN.md); decisions: [`adr/`](adr/).

## Results

The two scored runs, both on Qwen3-1.7B-Base. Quality is measured mainly by perplexity: how well the model predicts
real text it has not seen, where lower is better. FLAP is the standard method, cut to the same size.

**20% smaller** (run `20261122-1608`):

| | Original | PruneAgent | FLAP, same size |
|---|---|---|---|
| Size | 3,441 MB | 2,751 MB | 2,753 MB |
| Wikipedia test text (perplexity, lower is better) | 9.39 | **14.95** | 28.31 |
| Web text neither method was tuned on (perplexity) | 13.38 | **19.92** | 22.14 |
| 7 question sets (18,904 questions) | 57.9% | 45.2% | 45.5% |
| Writing speed, Mac (M4), tokens per second | 25.0 | **30.3** | 29.2 |
| Writing speed, Colab T4, tokens per second | 23.2 | **25.5** | 22.3 |

PruneAgent's model has about half FLAP's perplexity on Wikipedia text, is ahead on web text, and level on the
questions (the 0.3-point gap is within measurement noise). It writes text faster than the original on both machines.

**10% smaller** (run `20261201-2329`, agent instructions v3):

| | Original | PruneAgent | FLAP, same size |
|---|---|---|---|
| Size | 3,441 MB | 3,092 MB | 3,096 MB |
| Wikipedia test text (perplexity, lower is better) | 9.39 | **10.65** | 10.88 |
| Web text neither method was tuned on (perplexity) | 13.38 | **14.95** | 15.27 |
| 7 question sets (18,904 questions) | 57.9% | **53.9%** | 51.9% |
| General-knowledge test, MMLU (14,042 questions) | 60.6% | **33.8%** | 28.1% |

Instructions v3 were written after an earlier 10%-smaller run (`20261201-1619`, instructions v1), where FLAP was
slightly ahead on Wikipedia text (10.88 against 11.28).

General knowledge drops for any model cut without retraining. At 20% smaller both models fall to guessing level on
MMLU (22.9% and 23.1%, where guessing scores 25%). Fine-tuning after the cut is what brings this back.

Every number is on the app's **Results** page and in [`results/final/success_criteria.md`](results/final/success_criteria.md),
which scores the project against its four success criteria. Speed and memory figures: [`results/final_speed/`](results/final_speed/).

## Architecture

```mermaid
flowchart TB
    U(["Person in a browser"])

    subgraph WEB["Web app layer (Docker container)"]
        UI["Web interface<br/>React + TypeScript"]
        FR["App server<br/>FastAPI, port 8125"]
    end

    subgraph API["API layer (native)"]
        TA["Tools API<br/>FastAPI, port 8124<br/>runs, checks, jobs, downloads"]
        SSE["Live updates<br/>server-sent events"]
    end

    subgraph SVC["Service layer (native)"]
        WF["Workflow runner<br/>one GPU job at a time;<br/>each step its own process"]
        LOOP["Agent loop<br/>propose, check rules,<br/>keep or undo"]
        AC["Agent client<br/>prompt + JSON schema"]
    end

    subgraph ML["ML compute layer (Apple GPU)"]
        PR["Pruner<br/>PyTorch"]
        EV["Evaluator<br/>perplexity, lm-eval tasks, MMLU"]
        FL["FLAP baseline"]
    end

    subgraph DATA["Data layer"]
        DB[("SQLite database<br/>runs, rounds, checks, jobs")]
        FS[("runs/ folder<br/>saved models")]
        EX[("results/runs/<br/>export kept in git")]
    end

    subgraph OBS["Observability"]
        O1["Run events, live"]
        O2["GPU and memory, live"]
        O3["Job logs"]
        O4["AI calls: tokens, cost,<br/>usage-limit meter"]
        O5["Daily database backups"]
    end

    GPT["GPT via the Codex CLI<br/>(outside service)"]
    HF["Hugging Face Hub<br/>(outside service)"]

    U --> UI --> FR -- "HTTP / JSON" --> TA
    TA --> SSE
    TA --> WF --> LOOP
    LOOP --> AC <--> GPT
    LOOP --> PR & EV
    WF --> FL --> EV
    HF --> PR & EV
    LOOP & EV & WF --> DB
    PR --> FS
    DB -. "db export" .-> EX
    TA -. "reads" .-> DB
    SVC -.-> OBS
```

- **Web app layer:** the interface and a small server that only calls the API; it runs in a container.
- **API layer:** every action and view the app uses, plus live updates while a run is going.
- **Service layer:** queues GPU jobs and runs the agent loop. The AI only proposes; code checks the rules, cuts the
  model, measures each cut on held-out text and keeps the best one or undoes it.
- **ML compute layer:** pruning and evaluation in PyTorch on the Mac's GPU, and FLAP at the same size for comparison.
  Everything below the web app runs natively because a container can't use a Mac's GPU.
- **Data layer:** one database holds every result ([ADR-010](adr/ADR-010-data-store.md)); `results/runs/` is its
  export in the repo, and `pruneagent db seed` rebuilds the database from it.
- **Observability:** live run events and machine load in the app, per-step job logs (`runs/workflow_logs/`), every AI
  call with its tokens and cost, the usage-limit meter that pauses a run before a limit, and daily database backups
  (`runs/backups/`).

Full design, with C4 diagrams and sequences: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Setup

Requires [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv installs Python 3.12 and the pinned dependencies from `uv.lock`.

```bash
uv sync              # create .venv from the lock file
uv run pytest        # tests
uv run ruff check .  # lint
uv run pruneagent version
```

## Project board

```bash
python3 board/server.py   # http://127.0.0.1:8765
```

See [`board/README.md`](board/README.md).

## Web app

Watch the AI cut a model down, round by round, and compare it with the standard method (FLAP). PruneAgent is two
pieces of software (docs/APP_DESIGN.md §4.1):

- **the tools**: the `pruneagent` commands and the tools service, which runs model setup, pruning and evaluation on
  this machine's GPU and answers the tools API on `127.0.0.1:8124`. They run natively: a container can't use a
  Mac's GPU.
- **the app**: the interface and a small server that only calls the tools API. It runs in a container.

```bash
scripts/start.sh          # both: the tools natively, the app in a container; opens http://127.0.0.1:8125
scripts/start.sh --stop   # stop both
```

Running `scripts/start.sh` again applies an update: a new tools release (a fixed copy of the code in `releases/`;
work already running finishes on its own release) and a rebuilt app container. Without Docker, the app runs without
a container. By hand: `uv run pruneagent tools-service` and `uv run --extra web pruneagent web`. Open a round with
`#/run/<run-id>/<round>`. For interface work, `cd web && npm run dev` serves it on :5173 with the API forwarded.

### Your own model

Any Qwen3, Qwen2, Llama or Mistral model from Hugging Face can be used. In the app, open **Select your model**, type the
model's name (e.g. `HuggingFaceTB/SmolLM2-360M`), and press **Check**: it says whether the model fits this computer
and how long preparing it takes. **Prepare this model** then measures it once on this computer (its text, how much
each part is used, and the quality cost of each cut); this can be paused and continued. From the command line:

```bash
uv run pruneagent check-model HuggingFaceTB/SmolLM2-360M
uv run pruneagent prepare HuggingFaceTB/SmolLM2-360M      # ~1.5-3 h on an M4 Mac for a 0.4-2B model
```

Models that need a license on Hugging Face (e.g. Llama) need `hf auth login` first. Models built from expert parts
(mixture of experts), and other families such as Gemma and Phi, are refused with a reason.

## Agent backend

The agent's decisions come from `pruneagent.agent_client`. By default it calls Codex on your ChatGPT plan; an API backend is also built in, but it has not yet made a real call.

```python
from pruneagent.agent_client import AgentClient, AgentRequest

reply = AgentClient(run_id="my-run").propose(AgentRequest(prompt, schema))
reply.data  # the agent's JSON answer
```

**One-time setup:** install Codex (`codex --version` should print 0.155.1 or later) and run `codex login` with your ChatGPT account. The client uses that login and nothing else from your Codex settings.

**What each call does:**

- Runs Codex in a new, empty folder, read-only, with no tools.
- Saves each call's Codex conversation in `~/.codex-pruneagent/`, not with your own Codex conversations, because only a saved conversation records how much of your plan's usage limits is left. That folder uses your normal Codex login (its `auth.json` is a link to the one in `~/.codex`). Set `PRUNEAGENT_CODEX_HOME` to use another folder.
- Uses the model `gpt-5.6-terra` at `high` reasoning effort (chosen 2026-11-17, see results/effort_check/summary.md), set in `agent_client.py` (`CODEX_MODEL`, `CODEX_REASONING_EFFORT`).
- Skips Codex's built-in instructions, your personal Codex settings, plugins, skills and add-ons. It sends one line of instructions instead ([`codex_instructions.md`](src/pruneagent/codex_instructions.md)).
- Saves every answer in `runs/agent_cache/`. Asking the identical question again returns the saved answer without a call.
- Records every call in the project database (`runs/pruneagent.sqlite`, table `ai_call`): time, run, backend, model, tokens, seconds and outcome.
- Waits up to 3 minutes for each call and tries once more after a dropped connection or timeout. It does not retry after a usage limit, a login problem or an answer that is not the requested JSON.
- Stops a run after 60 calls. On the API backend, it also stops at $5.

**Size of a call:** a one-word reply used 19,426 input tokens with Codex's normal setup (measured 2026-11-17) and 3,135 with this setup. Nearly all of those 3,135 tokens are Codex's own fixed part, which no supported setting we found removes; a real question adds its own length on top.

**API backend:** `ApiBackend` reads `OPENAI_API_KEY` from the environment or from `.env`, which git ignores. Pass prices per million tokens to have the cost recorded and the $5 cap enforced.

## Starting a run

A run on the Mac must hold the shared GPU lock (`scripts/mac_gpu.sh`) and keep the Mac awake (`caffeinate -i`). For a memory limit 10% below the unpruned Qwen3-0.6B-Base, with Codex as the agent:

```bash
scripts/mac_gpu.sh caffeinate -i uv run pruneagent run --model Qwen/Qwen3-0.6B-Base --memory-cut 0.10 --device mps --backend codex
```

- `--memory-cut 0.10` sets the limit to 10% less weight memory than the unpruned model; `--memory-limit-mb 1000` sets it in MB instead. Give one of the two.
- `--max-rounds N` stops after N agent replies (default 40).
- `--dry-run` loads everything and prints the agent's first prompt, then stops. It calls no agent, uses no GPU and saves nothing, so it needs no GPU lock: `uv run pruneagent run --memory-cut 0.10 --device mps --dry-run`. The two perplexities in that prompt are placeholders, because nothing is measured.

What the run loads:

- the model in 16-bit on the GPU;
- its pruning scores from `checkpoints/scores/`, computed from the C4 calibration text and saved there first if they are missing;
- the quick tests from `results/probes/`, and the measured per-layer damage from `results/damage_table/` if that file exists (without it the run starts anyway and says so);
- Baseline: FLAP cut to the same memory limit, measured on the same validation text as every candidate.

The run is saved in the project database together with where its parts came from (its setup), so `pruneagent resume` rebuilds it as it was. On the Mac, resume through the lock too: `scripts/mac_gpu.sh caffeinate -i uv run pruneagent resume`.

## Runs, checkpoints and resume

Every run, check result and speed test is kept in one database, `runs/pruneagent.sqlite` (ADR-010). A run, named like `20261116-1432-qwen3-0.6b-codex`, has:

- its status and settings, and its progress at the end of every round (for resume);
- each accepted plan (how much of each layer is kept). Plan 0 is the unpruned model. No weights are stored: a plan rebuilds its model in seconds;
- the decision log, one record per round: what the agent chose and why, every candidate's perplexity, and whether it was accepted.

Its folder `runs/<run-id>/` holds only large files: the saved model (`model.zip`). `pruneagent db export <run-id>` writes the run as readable files (decision log, plans, check results) to hand on; `pruneagent db import --folder` reads such a folder back. `pruneagent db import` also brings in files from before the database, and speed tests measured on Colab.

When the agent rolls back to an earlier accepted plan, the plans accepted after it are deleted.

### Results in the repo, and a database from a fresh clone

The database lives in `runs/`, which is not in git. The repo keeps a readable copy of every finished run in `results/runs/<run-id>/` (decision log, kept plans, every check result, speed tests; no saved models, which are gigabytes, and no resume points). With the other committed files in `results/` (FLAP across cuts, quick tests, damage tables, device profiles, the final experiment), that is everything the app shows.

```
uv run pruneagent db seed            # a fresh clone: build runs/pruneagent.sqlite from the repo, then start the app
uv run pruneagent db export --all    # after new runs: refresh results/runs/ before committing
```

`db seed` keeps runs already in the database and can be run again. A seeded run has no saved model to download until `pruneagent save <run-id>` rebuilds it (a few minutes on the Mac).

```
pruneagent runs              # every run: status, last round, accepted plans
pruneagent resume            # continue the only paused run
pruneagent resume <run-id>   # continue a given run
pruneagent resume --backend api   # continue on the API backend instead of Codex
```

A run that stopped part-way (a usage limit, Ctrl-C, or a Colab runtime that disconnected) continues from the end of its last finished round. The unfinished round is repeated, but its agent answer comes from `runs/agent_cache/`, so no agent call is made twice. If several runs are paused, `pruneagent resume` without an id lists them and asks for one.

## Usage limits

Your ChatGPT plan allows a certain amount of Codex use every 5 hours and every week. A run makes up to 60 agent calls; at today's sizes that is roughly 15–30% of a 5-hour allowance.

```
pruneagent limits            # how much is used now, and whether a 60-call run fits (makes no call)
```

- **Before a run** (and before a resume), it says how many calls fit before either allowance reaches 90%, and warns if that is fewer than the run may need. A warning does not stop the run.
- **After every call**, it records how much of each allowance is used, with the call, in the project database.
- **At 90% of either allowance**, the run finishes the round it is in, saves it and stops, with status `paused: ... resets at <time>` in `pruneagent runs`. If Codex refuses a call because the allowance is used up, the run stops the same way and redoes that round later. Stopping at 90% also keeps a run from drawing on paid credits.
- **`pruneagent resume`** continues after the reset time. Run before it, it stops again straight away without making a call.

Until enough calls have been recorded (about 20–30), the estimate assumes each call uses 0.4% of the 5-hour allowance and 0.2% of the weekly one (measured 2026-11-16); after that it uses what the recorded calls actually used.

## Credits: outside code, models, data and tools

**Pruning methods.** PruneAgent's own pruning code and the FLAP comparison are adapted from published methods:

- **FLAP**: An, Y., Zhao, X., Yu, T., Tang, M., Wang, J. "Fluctuation-Based Adaptive Structured Pruning for Large
  Language Models." AAAI 2024. [arXiv:2312.11983](https://arxiv.org/abs/2312.11983). `src/pruneagent/flap*.py` and
  `src/pruneagent/wanda_sp.py` follow the authors' code ([CASIA-IVA-Lab/FLAP](https://github.com/CASIA-IVA-Lab/FLAP),
  commit 3bb57db, Apache-2.0), changed to fit Qwen3's layout.
- **Wanda**: Sun, M., Liu, Z., Bair, A., Kolter, J. Z. "A Simple and Effective Pruning Approach for Large Language
  Models." ICLR 2024. [arXiv:2306.11695](https://arxiv.org/abs/2306.11695). `src/pruneagent/wanda.py` follows the
  authors' code ([locuslab/wanda](https://github.com/locuslab/wanda)), starting from my own earlier course lab.

Related work that shaped the design is listed in [`ARCHITECTURE.md` §14](ARCHITECTURE.md).

**Models.** [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and
[Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) from the Qwen team (Apache-2.0), downloaded from the
Hugging Face Hub.

**Data.**

- [C4](https://huggingface.co/datasets/allenai/c4) (English): the example text every method uses to decide what to cut,
  and the unseen web text in the results.
- [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-2-raw-v1`): the Wikipedia text used to
  check each cut and to score the final models.
- Seven question sets, BoolQ, RTE, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge and OpenBookQA, run through
  [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (EleutherAI).
- [MMLU](https://huggingface.co/datasets/cais/mmlu): the general-knowledge test.

**Libraries.** PyTorch, Hugging Face Transformers, Datasets, Accelerate and safetensors (models and data); LangGraph
(the agent loop); lm-evaluation-harness (question sets); Pydantic and Typer (data types and the command line); FastAPI
and Uvicorn (the tools API and app server); React, Three.js (with react-three-fiber), TypeScript and Vite (the web
interface); matplotlib (charts); pytest and Ruff (tests and lint); uv (packaging). Exact versions are pinned in
`uv.lock` and `web/package-lock.json`.

**AI services and tools.** The agent's decisions come from OpenAI's GPT (`gpt-5.6-terra`) through the Codex CLI on a
ChatGPT plan. GPU runs used Google Colab (T4 and A100) as well as an M4 Mac. An AI coding assistant (Claude Code)
helped write the code, tests and documentation; I designed the system, wrote the agent's instructions, and reviewed
and directed the work.
