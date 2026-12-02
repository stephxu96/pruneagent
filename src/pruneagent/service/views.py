"""Read-only views of runs for the web application (ADR-008).

Everything here reads what the tools already saved in the project database (ADR-010: the run store, the checks,
speed tests, the FLAP curve, the final experiment) and reshapes it as JSON for the browser. No pruning, evaluation
or decision logic: if a number is not in a tool's output, it is not shown.
"""

from __future__ import annotations

import functools
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

from pruneagent import db, evals, importer, mc
from pruneagent import estimate as E
from pruneagent import plan as P
from pruneagent import runstore as R
from pruneagent.search import get as search_strategy

MB = 1e6
log = logging.getLogger(__name__)


def _layers(plan: dict) -> list[dict]:
    plan = {k: (v.model_dump() if hasattr(v, "model_dump") else v) for k, v in plan.items()}
    return [
        {"mlp": int(v["mlp_keep"]), "groups": int(v["groups_keep"]), "dropped": bool(v["dropped"])}
        for _, v in sorted(plan.items(), key=lambda kv: int(kv[0]))
    ]


def _summary(store: R.RunStore) -> dict:
    info = store.info()
    checks = evals.checks_of(store.root, store.run_id)
    cfg = store.run_config()
    kept = store.accepted()
    dense, last = (kept[0], kept[-1]) if kept else (None, None)
    limit = cfg.device.memory_limit_gb * 1e9
    return {
        "id": info.run_id,
        "model": cfg.model_id,
        "search": cfg.search,
        "search_label": search_strategy(cfg.search).label,
        "state": info.state,
        "reason": info.reason,
        "round": info.round,
        "kept_steps": max(len(kept) - 1, 0),
        "created": info.created,
        "updated": info.updated,
        "limit_mb": limit / MB,
        "original_mb": dense.weight_bytes / MB if dense else None,
        "cut": 1 - limit / dense.weight_bytes if dense else None,
        "now_mb": last.weight_bytes / MB if last else None,
        "original_error": dense.val_ppl if dense else None,
        "now_error": last.val_ppl if last else None,
        "has_heldout": "heldout" in checks,
        "settings": {
            "device": cfg.device.name,
            "agent": " ".join(x for x in (cfg.agent_backend.capitalize(), cfg.agent_model, cfg.agent_reasoning_effort) if x),
            "ideas_per_round": cfg.rules.max_candidates,
            "max_drop_per_step": cfg.rules.step_limit,
            # a sweep (search.py) has exactly one round per layer
            "max_rounds": (len(kept[0].plan) if kept and search_strategy(cfg.search).order == "sweep"
                           else cfg.rules.max_rounds),
            # a sweep that ends above the limit continues with several layers per step, up to this many rounds
            "max_rounds_after": cfg.rules.max_rounds,
            "max_ai_calls": cfg.max_agent_calls,
            "max_layers_removed": cfg.rules.max_drops_per_run,
            "min_layer_width": cfg.rules.min_mlp_fraction,
            "sample_text": f"{cfg.calibration.dataset.upper()}, {cfg.calibration.n_samples} passages",
            "test_passages": cfg.gate_windows,
        },
        "has_accuracy": "accuracy" in checks,
        "has_model": (store.dir / "model.zip").exists(),
        "model_mb": (store.dir / "model.zip").stat().st_size / MB if (store.dir / "model.zip").exists() else None,
    }


def list_runs(root: Path) -> list[dict]:
    out = []
    for info in R.list_runs(root):
        try:
            out.append(_summary(R.RunStore.open(info.run_id, root)))
        except (OSError, ValueError, sqlite3.Error) as e:  # a run being created, or a broken folder
            log.warning("skipping run %s: %s", info.run_id, e)
    return out


def _candidate(c: dict, check: dict | None) -> dict:
    ok = next((x for x in (check or {}).get("candidates", []) if x.get("index") == c.get("candidate_id")), None)
    return {
        "id": c.get("candidate_id"),
        "changes": c.get("choices", []),
        "why": c.get("rationale", ""),
        "error": c.get("val_ppl"),
        "rise": c.get("step_rise"),
        "freed_mb": (c.get("freed_bytes") or 0) / MB,
        "size_mb": (c.get("estimate") or {}).get("weight_bytes", 0) / MB or None,
        "refused": None if ok is None or ok.get("ok", True) else ok.get("reasons", []),
    }


def _round(r: dict) -> dict:
    check = r.get("check") or {}
    chosen = (r.get("gate") or {}).get("chosen_candidate")
    return {
        "round": r["round"],
        "outcome": r.get("outcome"),
        "why": r.get("rationale", ""),
        "chosen": chosen if r.get("outcome") == "ACCEPT" else None,
        "candidates": [_candidate(c, check) for c in r.get("candidates", [])],
        "refused_reasons": check.get("reasons", []) if not check.get("ok", True) else [],
        "agent_seconds": r.get("llm_seconds", 0.0),
        "check_seconds": r.get("gpu_seconds", 0.0),
    }


@functools.cache
def _config(model_id: str, revision: str | None):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_id, revision=revision)


def _mac_mb(cfg, plan) -> float | None:
    """Memory access cost (MAC) per generated token: bytes read from memory for one word, i.e. every kept weight
    plus the key/value cache, at the estimator's default context (`estimate.DEFAULT_CONTEXT`)."""
    try:
        return E.decode_bytes_per_token(cfg, plan, strict=False) / MB
    except (ValueError, KeyError) as e:
        log.warning("no MAC figure: %s", e)
        return None


def run_detail(root: Path, run_id: str) -> dict:
    store = R.RunStore.open(run_id, root)
    run_cfg = store.run_config()
    setup = store.setup() or {}
    try:
        cfg = _config(run_cfg.model_id, setup.get("revision"))
    except OSError:  # offline and not cached: no MAC figures
        cfg = None
    kept = store.accepted()
    first = _layers(kept[0].plan) if kept else []
    state = store.load_checkpoint() or {}
    base = state.get("baseline")
    rounds = [_round(r) for r in store.log_records()]
    return {
        **_summary(store),
        "mac_context": E.DEFAULT_CONTEXT,
        # the device's memory speed: best-case speed = this / MAC (the estimator's bandwidth bound)
        "bandwidth_mb_s": run_cfg.device.bandwidth_gb_s * 1000 if run_cfg.device.bandwidth_gb_s else None,
        "shape": {
            "layers": len(first),
            "mlp_full": max((x["mlp"] for x in first), default=0),
            "groups_full": max((x["groups"] for x in first), default=0),
            # neurons one narrow_mlp step removes (the pruner's own rule), for "remove 640 of 6,144 neurons"
            "mlp_step": P.mlp_step(max((x["mlp"] for x in first), default=0)),
        },
        "flap": None if base is None else {
            "size_mb": base.weight_bytes / MB,
            "error": base.val_ppl_subset,
            "mac_mb": _mac_mb(cfg, base.plan) if cfg else None,
            "layers": _layers(base.plan),
        },
        "steps": [
            {"round": a.round, "error": a.val_ppl, "size_mb": a.weight_bytes / MB,
             "mac_mb": _mac_mb(cfg, a.plan) if cfg else None, "layers": _layers(a.plan)}
            for a in kept
        ],
        "rounds": rounds,
        "time_left": R.time_left(store, R.past_rates(root, run_cfg.model_id)) if store.info().state == "running" else None,
        "now": store.now() if store.info().state == "running" else None,
    }


def run_results(root: Path, run_id: str) -> dict:
    """Checks made after the run on text it never saw (heldout), on question sets (accuracy) and on general
    knowledge (mmlu, started on its own)."""
    with closing(db.connect(root)) as con:
        held, acc, mm = (evals.read_check(con, run_id, k) for k in ("heldout", "accuracy", "mmlu"))
        model_id = con.execute("SELECT model_id FROM run WHERE run_id = ?", (run_id,)).fetchone()[0]
        # how long one model took in earlier checks of the same model (median), for a running check's finish time
        past: dict = {}
        for kind in ("heldout", "accuracy", "mmlu"):
            for method, secs in con.execute(
                    "SELECT v.method, GROUP_CONCAT(e.seconds) FROM evaluation e JOIN variant v USING (variant_id) "
                    "WHERE e.kind = ? AND v.model_id = ? AND v.run_id != ? AND e.seconds IS NOT NULL "
                    "GROUP BY v.method", (kind, model_id, run_id)):
                past.setdefault(kind, {})[METHOD_PAGE[method]] = _median([float(x) for x in secs.split(",")])
    out: dict = {"heldout": None, "accuracy": None, "knowledge": None, "seconds_per_model": past}
    if mm:
        out["knowledge"] = {name: {"overall": r["overall"], "groups": r.get("groups", {})}
                            for name, r in mm["results"].items()}
    if held:
        out["heldout"] = {name: {"size_mb": r["weight_bytes"] / MB, "test_error": r["test_ppl"],
                                 "unseen_error": r["val_unseen_ppl"]}
                          for name, r in held["results"].items()}
    if acc:
        out["accuracy"] = {}
        for name, r in acc["results"].items():
            tasks = {t: {"acc": v["acc"], "acc_stderr": v.get("acc_stderr")} for t, v in r["tasks"].items()}
            out["accuracy"][name] = {"all_questions": mc.weighted_accuracy(tasks), "sets": tasks}
    return out


def compare(root: Path, curve_model: str) -> dict:
    """Every finished run with a held-out check, next to FLAP's measured curve over memory cuts (of `curve_model`)."""
    runs = []
    for s in list_runs(root):
        if not s["has_heldout"]:
            continue
        res = run_results(root, s["id"])
        held, acc = res["heldout"], res["accuracy"] or {}
        quiz = {k: acc[name]["all_questions"]["acc"] for k, name in
                (("agent", "agent"), ("flap", "Baseline: FLAP"), ("original", "unpruned")) if name in acc}
        runs.append({"id": s["id"], "model": s["model"], "cut": s["cut"], "search": s["search"],
                     "search_label": s["search_label"],
                     "agent": held.get("agent"), "flap": held.get("Baseline: FLAP"),
                     "original": held.get("unpruned"), "quiz": quiz or None})
    with closing(db.connect(root)) as con:
        curve = evals.read_flap_curve(con, curve_model)
    flap_curve = [] if not curve else sorted(
        ({"cut": v["memory_cut"], "test_error": v["test_ppl"]} for v in curve["results"].values()),
        key=lambda p: p["cut"])
    # the curve is measured on one model; the chart puts only that model's runs next to it
    return {"runs": sorted(runs, key=lambda r: (r["model"], r["cut"] or 0)), "flap_curve": flap_curve,
            "curve_model": curve.get("model") if curve else None}


METHODS = (("original", "unpruned"), ("agent", "agent"), ("flap", "Baseline: FLAP"))  # page name, name in files
METHOD_PAGE = {"original": "unpruned", "agent": "agent", "flap": "Baseline: FLAP"}  # database method -> result name
SPEED_METHODS = {"original": "unpruned", "agent": "agent", "flap": "flap"}  # page name, name in final_speed files
DEVICES = {"mps": "Mac (M4)", "cuda": "Colab T4"}


def _median(xs: list[float]) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def _speed(root: Path, run_id: str) -> dict:
    """Speed and memory per device and method, for one run's models (scripts/final_speed.py).

    Each sitting is 5 timed runs; sittings of the same model are pooled and the median taken.
    Peak memory: the highest of the sittings."""
    files = evals.load_speed(root, run_id)
    out: dict = {}
    for dev, label in DEVICES.items():
        per = {}
        for name, method in SPEED_METHODS.items():
            fs = [f for f in files if f.get("device") == dev and f.get("method") == method]
            if not fs:
                continue
            per[name] = {
                "write_tok_s": _median([x for f in fs for x in f["decode_tok_s"]["runs"]]),
                "read_tok_s": _median([x for f in fs for x in f["prefill_tok_s"]["runs"]]),
                "peak_memory_mb": max(f["peak_memory_bytes"] for f in fs) / MB,
                "timed_runs": sum(len(f["decode_tok_s"]["runs"]) for f in fs),
            }
        if per:
            name = next((f.get("device_name") for f in files if f.get("device") == dev), None)
            out[dev] = {"label": label, "device_name": name, "methods": per}
    return out


def _choices(store: R.RunStore) -> dict:
    """How often the agent proposed each kind of cut, and how often a kept step used it (single steps)."""
    proposed: dict[str, int] = {}
    kept: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    tokens = 0
    ai_seconds = 0.0
    for r in store.log_records():
        outcomes[r.get("outcome") or "LEFT"] = outcomes.get(r.get("outcome") or "LEFT", 0) + 1
        tokens += int(r.get("llm_tokens") or 0)
        ai_seconds += float(r.get("llm_seconds") or 0)
        for k, n in (r.get("strategies_used") or {}).items():
            proposed[k] = proposed.get(k, 0) + n
        gate = r.get("gate") or {}
        if r.get("outcome") == "ACCEPT" and gate.get("chosen_candidate") is not None:
            for ch in r["candidates"][gate["chosen_candidate"]]["choices"]:
                kept[ch["strategy"]] = kept.get(ch["strategy"], 0) + 1
    return {"proposed": proposed, "kept": kept, "outcomes": outcomes, "ai_tokens": tokens,
            "ai_minutes": ai_seconds / 60}


def _shape(store: R.RunStore) -> dict | None:
    """A layer's full size in the original model, and what one narrow_mlp step removes."""
    kept = store.accepted()
    if not kept:
        return None
    first = _layers(kept[0].plan)
    mlp = max((x["mlp"] for x in first), default=0)
    return {"mlp_full": mlp, "groups_full": max((x["groups"] for x in first), default=0), "mlp_step": P.mlp_step(mlp)}


def _models(root: Path, run_id: str) -> dict:
    """Every check's result for the run's three models (original, agent, FLAP at the same size); None where a check
    was not run."""
    with closing(db.connect(root)) as con:
        held, acc, mm = (evals.read_check(con, run_id, k) or {} for k in ("heldout", "accuracy", "mmlu"))
    models = {}
    for name, key in METHODS:
        h = (held.get("results") or {}).get(key)
        a = (acc.get("results") or {}).get(key)
        m = (mm.get("results") or {}).get(key)
        size = next((x["weight_bytes"] for x in (h, a, m) if x), None)
        sets = {t: {"acc": v["acc"], "acc_stderr": v.get("acc_stderr")} for t, v in a["tasks"].items()} if a else None
        models[name] = {
            "size_mb": size / MB if size else None,
            "wiki_error": h["test_ppl"] if h else None,
            "web_error": h.get("c4_unseen_ppl") if h else None,
            "questions": mc.weighted_accuracy(sets) if sets else None,
            "sets": sets,
            "knowledge": m["overall"] if m else None,
        }
    return models


def _instructions(setup: dict) -> str:
    """The agent instructions version a run used: "pruneagent.instructions:build_prompt_v3" -> "v3"; the plain
    builder is v1."""
    builder = (setup or {}).get("prompt_builder") or ""
    return builder.rsplit("_", 1)[-1] if builder.split(":")[-1].startswith("build_prompt_v") else "v1"


def all_runs(root: Path) -> list[dict]:
    """Every run with what sets it apart (model, cut, the text its keep-or-undo check judged on, search, instructions
    version) and every check's result for its three models; tuning runs give their tuning score."""
    out = []
    for info in R.list_runs(root):
        store = R.RunStore.open(info.run_id, root)
        s, cfg = _summary(store), store.run_config()
        tuning = evals.load_check(root, info.run_id, "tuning")
        out.append({
            "id": info.run_id, "model": s["model"], "cut": s["cut"], "state": s["state"], "started": s["created"],
            "search_label": s["search_label"], "judged_on": "C4 web text" if cfg.gate_text == "c4" else "Wikipedia text",
            "instructions": _instructions(store.setup() or {}), "rounds": s["round"],
            "tuning_score": tuning["val_unseen_ppl"] if tuning else None,
            "models": _models(root, info.run_id),
        })
    return out


def final_results(root: Path, experiment: str = "final") -> dict | None:
    """The final experiment (`experiment` tables; edited in results/final/experiment.json and brought in with
    `pruneagent db import`): for each listed run, quality on every test, speed and memory on each machine, and how
    the agent cut; plus the success criteria. None when there is none."""
    with closing(db.connect(root)) as con:
        exp = importer.read_experiment(con, experiment)
    if not exp:
        return None
    runs = []
    known = {info.run_id for info in R.list_runs(root)}
    for run_id in exp.get("runs", []):
        if run_id not in known:
            log.warning("final results: run %s is not in %s", run_id, root)
            continue
        store = R.RunStore.open(run_id, root)
        s = _summary(store)
        models = _models(root, run_id)
        runs.append({
            "id": run_id, "model": s["model"], "cut": s["cut"], "limit_mb": s["limit_mb"],
            "search_label": s["search_label"], "state": s["state"],
            "started": s["created"], "ended": s["updated"], "rounds": s["round"],
            "models": models,
            "speed": _speed(root, run_id),
            "choices": _choices(store),
            "shape": _shape(store),
        })
    # the original model is the same in every run of one model: a check a run skipped for it is taken from another
    # listed run, and the page says which
    for r in runs:
        o = r["models"]["original"]
        for field in ("questions", "knowledge"):
            if o[field] is None:
                donor = next((x for x in runs if x is not r and x["model"] == r["model"]
                              and x["models"]["original"][field] is not None), None)
                if donor:
                    o[field] = donor["models"]["original"][field]
                    if field == "questions":
                        o["sets"] = donor["models"]["original"]["sets"]
                    o.setdefault("reused", {})[field] = donor["cut"]  # the cut of the run it came from
    return {"model": exp.get("model"), "runs": sorted(runs, key=lambda r: r["cut"] or 0),
            "criteria": exp.get("criteria", []), "criteria_run": exp.get("criteria_run"), "all_runs": all_runs(root)}


def removal_order(root: Path, run_id: str) -> dict | None:
    """Which neurons and attention units each step removed, exactly (docs/APP_DESIGN.md §2.2 replay).

    The pruner keeps, in every layer, the `mlp_keep` neurons and `groups_keep` attention units with the highest
    usage score (ties: lower index first), from scores measured once on the original model. So each part has a
    fixed place in its layer's removal order: rank r is removed once the layer keeps fewer than r + 1. With the
    plans the run already returns, that gives every step's removed parts at their real positions.
    Also returns weights per neuron and per attention unit, to show how much of a layer a step removed.
    None when the run's scores aren't on this computer."""
    store = R.RunStore.open(run_id, root)
    setup = store.setup() or {}
    path = Path(setup.get("scores") or "")
    if not path.is_file():
        return None
    out = _ranks(str(path), path.stat().st_mtime)
    try:
        d = E._dims(_config(store.run_config().model_id, setup.get("revision")))
        per_group = 2 * d.hidden * d.heads_per_group * d.head_dim + 2 * d.hidden * d.head_dim  # q, o; k, v
        out = {**out, "weights": {"per_neuron": 3 * d.hidden, "per_group": per_group}}
    except (OSError, KeyError, ValueError):
        out = {**out, "weights": None}
    return out


@functools.lru_cache(maxsize=8)
def _ranks(path: str, _mtime: float) -> dict:
    import torch
    from safetensors import safe_open

    def rank(score: torch.Tensor) -> list[list[int]]:
        order = torch.sort(score.float(), dim=1, descending=True, stable=True).indices  # same rule as pruner.top_mask
        r = torch.empty_like(order)
        r.scatter_(1, order, torch.arange(order.shape[1]).expand_as(order))
        return r.tolist()

    with safe_open(path, "pt") as f:
        return {"mlp_rank": rank(f.get_tensor("mlp")), "attn_rank": rank(f.get_tensor("attn"))}
