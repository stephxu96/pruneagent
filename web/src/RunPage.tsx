import { Component, useEffect, useMemo, useState, type ReactNode } from "react";
import { MapLegend, ModelMap } from "./ModelMap";
import { Neurons3D } from "./Neurons3D";
import { PathChart } from "./PathChart";
import { NeuronMap, StepGrid, type Removal } from "./StepsView";
import {
  api, changedLayers, changesText, duration, lossText, mb, modelName, outcomeText, pct, qualityLoss, passEnd, stateText, sweepLayer, timeLeftText,
  type Results, type RunDetail,
} from "./lib";
import { StepBar, type Job } from "./parts";

// a 1.7B run's start (load, measure the original model and FLAP, then the first round) took 6 to 7 min in the last
// two runs (20261120-1922, 20261121-1226)
const START_MINUTES = 7;

/** The start of a run, before its first round is saved: a bar against the usual start time, the stage, and the
 * minutes so far. Redrawn every few seconds. */
function StartingBar({ created, now }: { created: string; now: RunDetail["now"] }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => tick((n) => n + 1), 5000);
    return () => clearInterval(t);
  }, []);
  const minutes = Math.max(0, (Date.now() - Date.parse(created)) / 60000);
  const stage = now
    ? `Round 1: ${now.phase === "measuring" ? "measuring the AI's ideas" : "the AI is proposing cuts"}`
    : "Measuring the original model and FLAP";
  const share = Math.min(0.95, minutes / START_MINUTES);
  return (
    <div className="starting">
      <div className="starting-stage">{stage}</div>
      <div className="bar"><div className="fill" style={{ width: `${share * 100}%` }} /></div>
      <div className="g-note">
        {Math.floor(minutes)} min so far{minutes < START_MINUTES ? `, usually about ${START_MINUTES} min` : ", taking longer than usual"}
      </div>
    </div>
  );
}

export function RunPage({ id, start = 0 }: { id: string; start?: number }) {
  const [run, setRun] = useState<RunDetail | null>(null);
  const [results, setResults] = useState<Results | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [at, setAt] = useState(start); // round being shown; 0 = the original model
  const [playing, setPlaying] = useState(false);
  const [showFlap, setShowFlap] = useState(false);
  const [follow, setFollow] = useState(true);
  // the view can be named in the address (…/run/<id>/<round>?view=exact), to link to it
  const asked = new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("view");
  const [view3, setView] = useState<"3d" | "flat" | "exact">(
    asked === "exact" || asked === "flat" ? asked : CAN_3D ? "3d" : "flat");
  const [removal, setRemoval] = useState<Removal | null>(null);

  const [pending, setPending] = useState<Job | null>(null); // requested, but the run hasn't started yet
  const load = () =>
    api<RunDetail>(`/api/runs/${id}`).then((r) => {
      setRun(r);
      setPending(null);
      if (follow && r.state === "running") setAt(r.rounds.length);
    }).catch((e) => {
      api<Job[]>("/api/jobs").then((js) => {
        const j = js.find((x) => x.run_id === id && (x.kind === "start" || x.kind === "resume"));
        if (j) setPending(j);
        else setErr(String(e));
      }).catch(() => setErr(String(e)));
    });

  // until the run exists, look again every few seconds
  useEffect(() => {
    if (!pending) return;
    const t = setTimeout(load, 3000);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pending]);

  useEffect(() => {
    load();
    api<Results>(`/api/runs/${id}/results`).then(setResults).catch(() => undefined);
    api<Removal>(`/api/runs/${id}/removal`).then(setRemoval).catch(() => setRemoval(null));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  // live updates while the run is going
  useEffect(() => {
    if (run?.state !== "running") return;
    const es = new EventSource(`/api/runs/${id}/events`);
    es.onmessage = () => load();
    return () => es.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, run?.state]);

  const last = run?.rounds.length ?? 0;
  // arrow keys step through the rounds (not while typing or using the slider)
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && ["INPUT", "TEXTAREA", "SELECT"].includes(t.tagName)) return;
      if (e.key === "ArrowRight") { setPlaying(false); setAt((a) => Math.min(last, a + 1)); }
      if (e.key === "ArrowLeft") { setPlaying(false); setAt((a) => Math.max(0, a - 1)); }
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [last]);
  useEffect(() => {
    if (!playing) return;
    if (at >= last) {
      setPlaying(false);
      return;
    }
    const t = setTimeout(() => setAt((a) => a + 1), 2500); // time to read the round's ideas below the map
    return () => clearTimeout(t);
  }, [playing, at, last]);

  const view = useMemo(() => {
    if (!run || run.steps.length === 0) return null;
    const steps = run.steps.filter((s) => s.round <= at);
    const step = steps[steps.length - 1];
    const prev = steps[steps.length - 2];
    const round = at > 0 ? run.rounds[at - 1] : null;
    const changed = round?.outcome === "ACCEPT" ? changedLayers(prev?.layers, step.layers) : new Set<number>();
    return { step, prev: round?.outcome === "ACCEPT" ? prev : undefined, round, changed };
  }, [run, at]);

  if (err) return <p className="error">Could not load this run: {err}</p>;
  if (pending && !run) {
    return (
      <div className="run">
        <a href="#/" className="back">← Past runs</a>
        <h1>{modelName(pending.params.model ?? "")}{pending.params.cut != null ? `, ${pct(pending.params.cut)} smaller` : ""}</h1>
        <p className="status">
          <span className={`badge ${pending.status === "failed" ? "failed" : ""}`}>
            {pending.status === "queued" ? "Queued" : pending.status === "failed" ? "Failed to start" : "Starting"}
          </span>
          {pending.status === "failed" && pending.reason}
        </p>
        <p className="muted">It starts as soon as the Mac is free. This page will update on its own.</p>
      </div>
    );
  }
  if (run && run.steps.length === 0) {
    // the run has started but the original model is not measured yet: nothing to draw
    return (
      <div className="run">
        <a href="#/" className="back">← Past runs</a>
        <h1>{modelName(run.model)}{run.cut != null ? `, ${pct(run.cut)} smaller` : ""}</h1>
        <p className="status"><span className="badge running">Starting</span></p>
        <StartingBar created={run.created} now={run.now} />
      </div>
    );
  }
  if (!run || !view) return <p className="muted">Loading…</p>;

  const base = run.original_error ?? 1;
  const orig = run.original_mb ?? 0;
  const { step, prev, round, changed } = view;
  const needed = orig - run.limit_mb;
  const savedNow = orig - step.size_mb;
  const progress = Math.min(1, savedNow / needed);
  
  return (
    <div className="run">
      <header className="run-head">
        <a href="#/" className="back">← Past runs</a>
        <h1>
          {modelName(run.model)}{run.cut != null ? `, ${pct(run.cut)} smaller` : ""}
        </h1>
        <p className="run-id muted">Run {run.id}</p>
        <Settings run={run} orig={orig} />
        <p className="status">
          <span className={`badge ${run.state}`}>{stateText[run.state] ?? run.state}</span>
          {run.rounds.length} rounds, {run.kept_steps} steps kept
          {run.state === "running" && run.time_left && <>, {timeLeftText(run.time_left)}</>}
          {run.state === "running" && (
            <label className="follow">
              <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow live
            </label>
          )}
        </p>
      </header>

      <RunProgress run={run} onChange={load} />

      <section className="player">
        <button className="primary" onClick={() => { if (at >= last) setAt(0); setPlaying(!playing); }}>
          {playing ? "Pause" : at >= last ? "Replay" : "Play"}
        </button>
        <button className="secondary step-btn" aria-label="Previous round" disabled={at <= 0}
          onClick={() => { setPlaying(false); setAt((a) => Math.max(0, a - 1)); }}>◀</button>
        <button className="secondary step-btn" aria-label="Next round" disabled={at >= last}
          onClick={() => { setPlaying(false); setAt((a) => Math.min(last, a + 1)); }}>▶</button>
        <input type="range" min={0} max={last} value={at} aria-label="Round"
          onChange={(e) => { setPlaying(false); setAt(Number(e.target.value)); }} />
        <span className="where">{at === 0 ? "Original model" : `Round ${at} of ${last}`}</span>
      </section>

      <div className="timeline" aria-label="Rounds">
        {run.rounds.map((r) => (
          <button key={r.round} title={`Round ${r.round}: ${outcomeText[r.outcome ?? ""] ?? "no change"}`}
            className={`tick-btn ${r.outcome?.toLowerCase() ?? ""} ${r.round === at ? "on" : ""}`}
            onClick={() => { setPlaying(false); setAt(r.round); }} />
        ))}
      </div>

      <section className="stage">
        <div className="gauges">
          <div className="gauge">
            <div className="g-label">Size</div>
            <div className="g-value">{mb(step.size_mb)}</div>
            <div className="bar"><div className="fill" style={{ width: `${progress * 100}%` }} /></div>
            <div className="g-note">{progress >= 1 ? "Goal met ✓" : run.state === "finished" && at === last
              ? <span className="warn">{mb(step.size_mb - run.limit_mb)} over the limit</span>
              : `${mb(Math.max(0, step.size_mb - run.limit_mb))} still to cut`}</div>
          </div>
          <div className="gauge">
            <div className="g-label">Quality loss</div>
            <div className="g-value">{lossText(qualityLoss(step.error, base))}</div>
            <div className="g-note">vs. the original</div>
          </div>
          {step.mac_mb != null && (
            <div className="gauge">
              <div className="g-label">Memory requirement</div>
              <div className="g-value">{mb(step.mac_mb)}</div>
              <div className="g-note" title={`The model plus its notes on a ${run.mac_context}-token conversation. It is also the memory access cost (MAC): all of it is read once for every token written.`}>
                model + working memory
              </div>
            </div>
          )}
          {run.flap?.error && (
            <div className="gauge flap-g">
              <div className="g-label">FLAP at the same size</div>
              <div className="g-value">{lossText(qualityLoss(run.flap.error, base))}</div>
              <div className="g-note">
                <label><input type="checkbox" checked={showFlap} onChange={(e) => setShowFlap(e.target.checked)} /> FLAP's cut</label>
              </div>
            </div>
          )}
        </div>

        <div className="view-toggle" role="group" aria-label="View">
          {CAN_3D && <button className={view3 === "3d" ? "on" : ""} onClick={() => setView("3d")}>3D neurons</button>}
          <button className={view3 === "flat" ? "on" : ""} onClick={() => setView("flat")}>Flat</button>
          {removal && <button className={view3 === "exact" ? "on" : ""} onClick={() => setView("exact")}>Exact neurons</button>}
        </div>
        {view3 === "exact" && removal ? (
          <NeuronMap removal={removal} full={{ mlp: run.shape.mlp_full, groups: run.shape.groups_full }}
            prev={showFlap && run.flap ? run.steps[0].layers : (prev ?? step).layers}
            cur={showFlap && run.flap ? run.flap.layers : step.layers}
            caption={showFlap ? "FLAP, same size" : at === 0 ? "Original model" : prev ? `Round ${at}` : `Round ${at}: nothing kept`} />
        ) : view3 === "3d" ? (
          <Fallback onError={() => setView("flat")}><Neurons3D
            layers={showFlap && run.flap ? run.flap.layers : step.layers}
            prev={showFlap ? undefined : prev?.layers}
            full={{ mlp: run.shape.mlp_full, groups: run.shape.groups_full }}
            caption={showFlap ? "FLAP, same size" : undefined}
          /></Fallback>
        ) : (
          <>
            <ModelMap
              layers={showFlap && run.flap ? run.flap.layers : step.layers}
              full={{ mlp: run.shape.mlp_full, groups: run.shape.groups_full }}
              changed={showFlap ? undefined : changed}
              caption={showFlap ? "FLAP, same size" : at === 0 ? "Original model" : `After round ${at}`}
            />
            <MapLegend />
          </>
        )}
      </section>

      <section className="story">
        {round ? (
          <>
            <h2>
              Round {round.round}{sweepLayer(run, round.round) != null && <> (layer {sweepLayer(run, round.round)})</>}: <span className={`outcome ${round.outcome?.toLowerCase()}`}>{outcomeText[round.outcome ?? ""] ?? "no change"}</span>
            </h2>
            {round.candidates.length > 0 ? (
              <ol className="ideas">
                {round.candidates.map((c) => (
                  <li key={c.id} className={round.chosen === c.id ? "chosen" : ""}>
                    <div className="idea-what">
                      {round.chosen === c.id && <span className="badge kept">kept</span>}
                      Idea {c.id + 1}: {changesText(c.changes, run.shape)}
                    </div>
                    <div className="idea-numbers">
                      {c.error != null ? <>saves {mb(c.freed_mb)}, quality {c.rise != null ? (c.rise <= 0 ? "no worse" : `${pct(c.rise, 1)} worse this step`) : ""}</> : "not tested"}
                      {c.rise != null && c.rise > 0.15 && <span className="warn"> (too much: over the 15% limit)</span>}
                    </div>
                    <details>
                      <summary>AI reasoning</summary>
                      <p>{c.why}</p>
                    </details>
                  </li>
                ))}
              </ol>
            ) : round.outcome === "LEFT" ? (
              round.why ? (
                <details>
                  <summary>AI reasoning</summary>
                  <p>{round.why}</p>
                </details>
              ) : <p className="muted">No reason recorded</p>
            ) : (
              <p className="muted">{round.refused_reasons.join(" ") || "No ideas"}</p>
            )}
          </>
        ) : null}
      </section>

      <section>
        <h2>Steps by layer</h2>
        <StepGrid run={run} removal={removal} at={at} onPick={(r) => { setPlaying(false); setAt(r); }} />
      </section>

      <section>
        <h2>All tested ideas</h2>
        <PathChart run={run} upTo={at} />
      </section>

      {run.state === "finished" && <Evaluation runId={id} results={results} onResults={setResults} />}
      {run.state === "finished" && <YourModel run={run} onChange={load} />}
    </div>
  );
}

function Settings({ run, orig }: { run: RunDetail; orig: number }) {
  const s = run.settings;
  const rows: [string, string][] = [
    ["Model", modelName(run.model)],
    ["Strategy", run.search_label],
    ["Original size", mb(orig)],
    ["Target size", `under ${mb(run.limit_mb)}${run.cut != null ? ` (${pct(run.cut)} smaller)` : ""}`],
    ["Device", s.device.toUpperCase()],
    ["AI", s.agent],
    ["Ideas per round", String(s.ideas_per_round)],
    ["Max quality drop per step", pct(s.max_drop_per_step)],
    ["Max rounds", String(s.max_rounds)],
    ["Max AI calls", String(s.max_ai_calls)],
    ["Max layers removed", String(s.max_layers_removed)],
    ["Min layer width kept", pct(s.min_layer_width)],
    ["Sample text", s.sample_text],
  ];
  return (
    <dl className="settings">
      {rows.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function ResultBars({ held }: { held: NonNullable<Results["heldout"]> }) {
  const base = held.unpruned.test_error;
  const rows = [
    { name: "PruneAgent", cls: "agent", loss: qualityLoss(held.agent.test_error, base), size: held.agent.size_mb },
    { name: "Standard method (FLAP)", cls: "flap", loss: qualityLoss(held["Baseline: FLAP"].test_error, base), size: held["Baseline: FLAP"].size_mb },
  ];
  const max = Math.max(...rows.map((r) => r.loss));
  return (
    <div className="bars">
      {rows.map((r) => (
        <div key={r.name} className="bar-row">
          <span className="bar-name">{r.name}</span>
          <span className="bar-track"><span className={`bar-fill ${r.cls}`} style={{ width: `${Math.max(1.5, (r.loss / max) * 100)}%` }} /></span>
          <span className="bar-val">{lossText(r.loss)}</span>
        </div>
      ))}
      <p className="note">Quality lost vs. the original (shorter is better)</p>
    </div>
  );
}

// The 3D view needs WebGL; without it (some browsers, remote desktops) the page shows the flat map instead.
const CAN_3D = (() => {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") ?? c.getContext("webgl"));
  } catch {
    return false;
  }
})();

class Fallback extends Component<{ onError: () => void; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  componentDidCatch() {
    this.props.onError();
  }
  render() {
    return this.state.failed ? null : this.props.children;
  }
}

const STAGES = [
  { key: "run", label: "Pruning" },
  { key: "heldout", label: "Perplexity check" },
  { key: "accuracy", label: "Accuracy check" },
  { key: "done", label: "Done" },
];

/** Progress at a glance for a run that is going, paused or being evaluated (docs/APP_DESIGN.md §2.2 step 5):
 * the stage, size against the target, quality so far, rounds, time left, and pause or continue. */
function RunProgress({ run, onChange }: { run: RunDetail; onChange: () => void }) {
  const [job, setJob] = useState<Job | null>(null);
  const [check, setCheck] = useState<Job | null>(null); // a test started on its own for this run
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const read = () => api<Job[]>("/api/jobs").then((js) => {
      setJob(js.find((j) => j.run_id === run.id && (j.kind === "start" || j.kind === "resume")) ?? null);
      setCheck(js.find((j) => j.run_id === run.id && (j.kind === "heldout" || j.kind === "accuracy")
        && ["queued", "running"].includes(j.status)) ?? null);
    }).catch(() => undefined);
    read();
    const t = setInterval(read, 5000);
    return () => clearInterval(t);
  }, [run.id]);

  const active = (job && ["queued", "running", "stopped", "failed"].includes(job.status)) || !!check;
  if (run.state === "finished" && !active) return null;
  const orig = run.original_mb ?? 0;
  const now = run.now_mb ?? orig;
  const toCut = Math.max(1, orig - run.limit_mb);
  const share = Math.min(1, Math.max(0, (orig - now) / toCut));
  const stepName = run.state !== "finished" ? "run" : check ? check.kind
    : job && job.status !== "done" ? job.steps?.[job.step ?? 0]?.name ?? "done" : "done";
  const at = Math.max(0, STAGES.findIndex((x) => x.key === stepName));
  const paused = run.state === "paused" || run.state === "interrupted" || job?.status === "stopped" || job?.status === "failed";
  const status = job?.status === "queued" ? "Queued"
    : job?.status === "failed" ? `Stopped: ${job.reason ?? "an error"}`
    : paused ? `Paused${run.reason || job?.reason ? `: ${job?.reason ?? run.reason}` : ""}`
    : run.state === "running" ? (run.time_left ? timeLeftText(run.time_left) : "Running")
    : check?.status === "queued" ? `${STAGES[at].label}: queued`
    : `${STAGES[at].label}: running${testLeft(check?.output ?? job?.output ?? "")}`;
  const act = (what: "pause" | "resume") => {
    setBusy(true);
    api(`/api/runs/${run.id}/${what}`, { method: "POST" }).then(onChange).catch(() => undefined).finally(() => setBusy(false));
  };
  const loss = run.now_error && run.original_error ? qualityLoss(run.now_error, run.original_error) : null;
  const pend = passEnd(run);
  // a finished run whose pass ended above the limit and went no further keeps showing the layers decided
  const passEndRound = pend != null && (run.state !== "finished" || pend < run.round) ? pend : null;
  const decided = run.rounds.filter((r) => ["ACCEPT", "ROLLBACK", "LEFT"].includes(r.outcome ?? "")).length;
  return (
    <section className="progress-view">
      <StepBar steps={STAGES.map((x) => x.label)} at={at + 1} />
      <div className={`pv-grid ${run.state === "running" && run.now ? "with-now" : ""}`}>
        <div className="pv-size">
          <div className="g-label">Size</div>
          <div className="pv-big">{mb(now)} <span className="muted">→ under {mb(run.limit_mb)}</span></div>
          <div className="bar"><div className="fill" style={{ width: `${share * 100}%` }} /></div>
          <div className="g-note">{share >= 1 ? "Target met ✓" : `${mb(now - run.limit_mb)} still to cut, ${Math.round(share * 100)}% of the way`}</div>
        </div>
        <div>
          <div className="g-label">Quality so far</div>
          <div className="pv-big">{loss == null ? "—" : lossText(loss)}</div>
          <div className="g-note">vs. the original</div>
        </div>
        <div>
          {run.search === "layer_by_layer" && passEndRound == null ? (
            <>
              <div className="g-label">Layers decided</div>
              <div className="pv-big">{decided} <span className="muted">of {run.settings.max_rounds}</span></div>
            </>
          ) : passEndRound != null ? (
            <>
              <div className="g-label">Rounds after the pass</div>
              <div className="pv-big">{run.round - passEndRound} <span className="muted">of up to {run.settings.max_rounds_after}</span></div>
            </>
          ) : (
            <>
              <div className="g-label">Rounds</div>
              <div className="pv-big">{run.round} <span className="muted">of up to {run.settings.max_rounds}</span></div>
            </>
          )}
          <div className="g-note">{run.kept_steps} steps kept</div>
        </div>
        {run.state === "running" && run.now && (
          <div>
            <div className="g-label">Now</div>
            <div className="pv-big">{run.now.layer != null ? `Layer ${run.now.layer}` : `Round ${run.now.round}`}</div>
            <div className="g-note">
              {run.now.phase === "measuring" ? `Measuring ${run.now.plans ?? ""} plan${run.now.plans === 1 ? "" : "s"}` : "AI proposing"}
            </div>
          </div>
        )}
      </div>
      <div className="pv-foot">
        <span className={paused ? "warn" : "muted"}>{status}</span>
        {check ? null : job?.status === "running" || run.state === "running"
          ? <button className="secondary" disabled={busy} onClick={() => act("pause")}>Pause</button>
          : paused ? <button className="primary" disabled={busy} onClick={() => act("resume")}>Resume</button> : null}
      </div>
    </section>
  );
}

/** " (this model: about 2 h 40 min left)", from the test's own progress line (it tests the models one at a time). */
function testLeft(output: string): string {
  const m = [...output.matchAll(/(\d+)\/(\d+) \[[\d:]+<(\d+):(\d+)(?::(\d+))?/g)].pop();
  if (!m) return "";
  const [h, mm] = m[5] !== undefined ? [Number(m[3]), Number(m[4])] : [0, Number(m[3])];
  return ` (this model: about ${duration(h * 60 + mm)} left)`;
}

/** Your model (docs/APP_DESIGN.md §2.2 step 7): the smaller model to download, built by pruning's last step. */
function YourModel({ run, onChange }: { run: RunDetail; onChange: () => void }) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const building = jobs.some((j) => j.run_id === run.id && ["queued", "running"].includes(j.status)
    && (j.kind === "save" || j.steps?.[j.step ?? 0]?.name === "save"));
  const failed = !run.has_model && jobs.find((j) => j.run_id === run.id && j.kind === "save")?.status === "failed";
  useEffect(() => {
    const read = () => api<Job[]>("/api/jobs").then(setJobs).catch(() => undefined);
    read();
    if (run.has_model) return;
    const t = setInterval(() => { read(); onChange(); }, 5000);
    return () => clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.id, run.has_model]);
  const build = () => api(`/api/runs/${run.id}/save`, { method: "POST" })
    .then(() => api<Job[]>("/api/jobs").then(setJobs)).catch(() => undefined);
  const name = modelName(run.model);
  return (
    <section className="your-model">
      <h2>Your model</h2>
      <div className="ym-card">
        <div>
          <div className="eval-title">{name}, {run.cut != null ? pct(run.cut) : ""} smaller</div>
          <div className="muted">{mb(run.now_mb ?? 0)} instead of {mb(run.original_mb ?? 0)}{run.now_mb != null && run.now_mb <= run.limit_mb ? " (fits the target ✓)" : ""}</div>
        </div>
        {run.has_model ? (
          <a className="primary" href={`/api/runs/${run.id}/download/model`} download>
            Download{run.model_mb ? ` (${mb(run.model_mb)})` : ""}
          </a>
        ) : building ? (
          <span className="badge running">Building the download…</span>
        ) : (
          <button className="secondary" onClick={build}>{failed ? "Build the download again" : "Build the download"}</button>
        )}
      </div>
      {run.has_model && (
        <details className="sets">
          <summary>Instructions</summary>
          <pre className="code">{`from pruneagent import loader
from transformers import AutoTokenizer

model = loader.load("${run.id}-model", device="mps")   # the unzipped folder; "cuda" or "cpu" elsewhere
tokenizer = AutoTokenizer.from_pretrained("${run.model}")`}</pre>
          <p className="muted">The folder also has the plan (which parts of each layer were kept) and a note on how it was made. <a href={`/api/runs/${run.id}/download/plan`}>Plan only (.json)</a></p>
        </details>
      )}
    </section>
  );
}

export const SET_NAMES: Record<string, [string, string]> = {
  hellaswag: ["HellaSwag", "the most sensible ending for an everyday situation"],
  boolq: ["BoolQ", "yes/no questions about a passage"],
  arc_easy: ["ARC-Easy", "grade-school science"],
  winogrande: ["WinoGrande", "who “he” or “it” refers to"],
  arc_challenge: ["ARC-Challenge", "harder grade-school science"],
  openbookqa: ["OpenBookQA", "science facts plus common sense"],
  rte: ["RTE", "does one sentence imply another"],
};

type EvalState = "done" | "running" | "waiting" | "paused" | "failed" | "none";

/** Evaluation, the step after the run (docs/APP_DESIGN.md §2.2): the unseen-text test (perplexity) and the quiz
 * questions (accuracy), each against the original model and the standard method at the same size. */
function Evaluation({ runId, results, onResults }: {
  runId: string;
  results: Results | null;
  onResults: (r: Results) => void;
}) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const refresh = () => {
    api<Job[]>("/api/jobs").then(setJobs).catch(() => undefined);
    api<Results>(`/api/runs/${runId}/results`).then(onResults).catch(() => undefined);
  };
  useEffect(() => {
    api<Job[]>("/api/jobs").then(setJobs).catch(() => undefined);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);
  // a check of its own, or the matching step of this run's pruning workflow
  const jobOf = (kind: string) => jobs.find((x) => x.run_id === runId && (x.kind === kind
    || ((x.kind === "start" || x.kind === "resume") && x.steps?.some((st) => st.name === kind && st.state !== "done"))));
  const stateOf = (kind: "heldout" | "accuracy" | "mmlu", done: boolean): EvalState => {
    const j = jobOf(kind);
    // a check saves after each model: results alone don't mean it is complete while its job is still going
    if (j?.status === "running" && (j.kind === kind || j.steps?.[j.step ?? 0]?.name === kind)) return "running";
    if (j && (j.status === "queued" || j.status === "running")) return "waiting";
    if (j?.status === "stopped") return "paused";
    if (done) return "done";
    if (j?.status === "failed") return "failed";
    return "none";
  };
  const text = stateOf("heldout", !!results?.heldout);
  const quiz = stateOf("accuracy", !!results?.accuracy);
  const know = stateOf("mmlu", !!results?.knowledge);
  // the models each check measures, in order (scripts/*_check.py)
  const ORDER: Record<string, string[]> = { heldout: ["unpruned", "agent", "Baseline: FLAP"],
    accuracy: ["agent", "Baseline: FLAP"], mmlu: ["unpruned", "agent", "Baseline: FLAP"] };
  const progress = (kind: string, done: number) => {
    const past = results?.seconds_per_model?.[kind] ?? {};
    return checkProgress(jobOf(kind)?.output ?? "", ORDER[kind].map((m) => past[m] ?? null), done);
  };
  const busy = [text, quiz, know].some((x) => x === "running" || x === "waiting");
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [busy, runId]);
  const start = (kind: string) => api(`/api/runs/${runId}/checks/${kind}`, { method: "POST" }).then(refresh).catch(() => undefined);
  // a running check pauses (it picks up where it stopped); a queued one is cancelled (the same as on the Jobs page)
  const stop = (kind: string) => {
    const j = jobOf(kind);
    if (j) api(`/api/jobs/${j.id}/stop`, { method: "POST" }).then(refresh).catch(() => undefined);
  };
  const resume = (kind: string) => {
    const j = jobOf(kind);
    if (j) api(`/api/jobs/${j.id}/continue`, { method: "POST" }).then(refresh).catch(() => undefined);
  };
  return (
    <section className="evaluation">
      <h2>Evaluation</h2>
      <div className="eval-grid">
        <EvalCard title="Perplexity check" what="Unseen text" state={text} onRun={() => start("heldout")} onStop={() => stop("heldout")} onResume={() => resume("heldout")}
                  progress={progress("heldout", Object.keys(results?.heldout ?? {}).length)}>
          {results?.heldout && <ResultBars held={results.heldout} />}
        </EvalCard>
        <EvalCard title="Accuracy check" what="18,904 questions" state={quiz} onRun={() => start("accuracy")} onStop={() => stop("accuracy")} onResume={() => resume("accuracy")}
                  progress={progress("accuracy", Object.keys(results?.accuracy ?? {}).length)}>
          {results?.accuracy && <QuizResult acc={results.accuracy} />}
        </EvalCard>
        <EvalCard title="Knowledge check" what="14,042 general-knowledge questions (MMLU), about 3 hours" state={know}
                  onRun={() => start("mmlu")} onStop={() => stop("mmlu")} onResume={() => resume("mmlu")} progress={progress("mmlu", Object.keys(results?.knowledge ?? {}).length)}>
          {results?.knowledge && <KnowledgeResult k={results.knowledge} />}
        </EvalCard>
      </div>
    </section>
  );
}

/** Where a running check is: model k of n, and when it should finish. Each model takes as long as it did in earlier
 * checks of the same model (`past`, one entry per model in order) when known; else the current model's progress
 * line gives it (that estimate starts high: the longest questions go first). Updates as the check runs. */
function checkProgress(output: string, past: (number | null)[], done: number): string {
  const models = past.length;
  const model = `Model ${Math.min(done + 1, models)} of ${models}`;
  const m = [...output.matchAll(/\[(?:(\d+):)?(\d+):(\d+)<(?:(\d+):)?(\d+):(\d+)/g)].pop();
  if (!m) return model;
  const secs = (h?: string, mm?: string, ss?: string) => Number(h ?? 0) * 3600 + Number(mm) * 60 + Number(ss);
  const elapsed = secs(m[1], m[2], m[3]);
  const live = elapsed + secs(m[4], m[5], m[6]);  // the current model's whole time, by its progress line
  const left = Math.max(0, (past[done] ?? live) - elapsed);
  const rest = past.slice(done + 1).reduce<number>((sum, p) => sum + (p ?? live), 0);
  const at = new Date(Date.now() + (left + rest) * 1000);
  return `${model}. Expected to finish around ${at.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })}`;
}

function EvalCard({ title, what, state, onRun, onStop, onResume, progress, children }: {
  title: string;
  what: string;
  state: EvalState;
  onRun: () => void;
  onStop: () => void;
  onResume: () => void;
  progress?: string;
  children: React.ReactNode;
}) {
  const badge = { done: ["done", "Completed"], running: ["running", "In progress"], waiting: ["", "Queued"], paused: ["paused", "Paused"],
                  failed: ["failed", "Failed"], none: ["", "Not started"] }[state];
  return (
    <div className="eval-card">
      <div className="eval-head">
        <div>
          <div className="eval-title">{title}</div>
          <div className="muted">{what}</div>
        </div>
        <span className={`badge ${badge[0]}`}>{badge[1]}</span>
      </div>
      {state === "done" ? children
        : state === "running" ? <div className="eval-act"><p className="muted">{progress}</p>
            <button className="secondary" onClick={onStop}>Pause</button></div>
        : state === "waiting" ? <div className="eval-act"><p className="muted">Starts when the Mac is free</p>
            <button className="secondary" onClick={onStop}>Cancel</button></div>
        : state === "paused" ? <div className="eval-act"><p className="muted">Picks up where it stopped</p>
            <button className="secondary" onClick={onResume}>Resume</button></div>
        : <button className="secondary" onClick={onRun}>
            {state === "failed" ? "Re-run" : "Run"}
          </button>}
    </div>
  );
}

const GROUP_NAMES: Record<string, string> = {
  mmlu_humanities: "Humanities", mmlu_social_sciences: "Social sciences", mmlu_stem: "Science and maths",
  mmlu_other: "Other",
};

function KnowledgeResult({ k }: { k: NonNullable<Results["knowledge"]> }) {
  const rows = [
    { name: "Original", cls: "orig", r: k.unpruned },
    { name: "PruneAgent", cls: "agent", r: k.agent },
    { name: "Standard method (FLAP)", cls: "flap", r: k["Baseline: FLAP"] },
  ].filter((x) => x.r?.overall);
  const groups = Object.keys(k.agent?.groups ?? {});
  return (
    <div className="bars">
      {rows.map((x) => (
        <div key={x.name} className="bar-row">
          <span className="bar-name">{x.name}</span>
          <span className="bar-track"><span className={`bar-fill ${x.cls}`} style={{ width: `${x.r!.overall.acc * 100}%` }} /></span>
          <span className="bar-val">{pct(x.r!.overall.acc, 1)} right</span>
        </div>
      ))}
      <p className="note">Guessing gets 25% (longer is better)</p>
      <details className="sets">
        <summary>Each subject area</summary>
        <table>
          <thead><tr><th>Area</th>{rows.map((x) => <th key={x.name}>{x.name}</th>)}</tr></thead>
          <tbody>
            {groups.map((g) => (
              <tr key={g}>
                <td><b>{GROUP_NAMES[g] ?? g}</b></td>
                {rows.map((x) => <td key={x.name}>{x.r!.groups[g] ? pct(x.r!.groups[g].acc, 1) : "—"}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}

function QuizResult({ acc }: { acc: NonNullable<Results["accuracy"]> }) {
  const rows = [
    { name: "Original", cls: "orig", r: acc.unpruned },
    { name: "PruneAgent", cls: "agent", r: acc.agent },
    { name: "Standard method (FLAP)", cls: "flap", r: acc["Baseline: FLAP"] },
  ].filter((x) => x.r?.all_questions);
  const sets = Object.keys(acc.agent?.sets ?? {});
  return (
    <div className="bars">
      {rows.map((x) => (
        <div key={x.name} className="bar-row">
          <span className="bar-name">{x.name}</span>
          <span className="bar-track"><span className={`bar-fill ${x.cls}`} style={{ width: `${x.r!.all_questions.acc * 100}%` }} /></span>
          <span className="bar-val">{pct(x.r!.all_questions.acc, 1)} right</span>
        </div>
      ))}
      <p className="note">Weighted by questions per set (longer is better)</p>
      <details className="sets">
        <summary>Each question set</summary>
        <table>
          <thead><tr><th>Set</th>{rows.map((x) => <th key={x.name}>{x.name}</th>)}</tr></thead>
          <tbody>
            {sets.map((k) => (
              <tr key={k}>
                <td><b>{SET_NAMES[k]?.[0] ?? k}</b> <span className="muted">{SET_NAMES[k]?.[1] ?? ""}</span></td>
                {rows.map((x) => <td key={x.name}>{x.r!.sets[k] ? pct(x.r!.sets[k].acc, 1) : "—"}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  );
}
