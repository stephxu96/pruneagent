import { Fragment, useEffect, useState } from "react";
import { api, mb, modelName, pct, stateText, type Final, type FinalModel, type FinalRun } from "./lib";
import { SET_NAMES } from "./RunPage";

// The final experiment (results/final/experiment.json): PruneAgent against the standard method (FLAP) at the same
// size, with the original model as the reference. Every number comes from the run's own result files.

type Method = "original" | "agent" | "flap";
const COLS: { key: Method; name: string }[] = [
  { key: "original", name: "Original" },
  { key: "agent", name: "PruneAgent" },
  { key: "flap", name: "Standard method (FLAP)" },
];

const CUT_KINDS = ["narrow_mlp", "remove_attention_group", "drop_layer"];
function cutName(kind: string, shape: FinalRun["shape"]): string {
  if (kind === "narrow_mlp")
    return shape ? `Remove ${shape.mlp_step!.toLocaleString()} of a layer's ${shape.mlp_full.toLocaleString()} neurons` : "Remove neurons from a layer";
  if (kind === "remove_attention_group") return shape ? `Remove 1 of a layer's ${shape.groups_full} attention units` : "Remove an attention unit";
  if (kind === "drop_layer") return "Remove a whole layer";
  return kind;
}

// lower or higher is better; which of PruneAgent and FLAP wins, or a tie when the gap is within measurement noise
type Better = "agent" | "flap" | "tie";
function errorWinner(a: number | null, f: number | null): Better | null {
  if (a == null || f == null) return null;
  return Math.abs(a - f) / Math.min(a, f) < 0.01 ? "tie" : a < f ? "agent" : "flap";
}
function accWinner(a: FinalModel["questions"], f: FinalModel["questions"]): Better | null {
  if (!a || !f) return null;
  const noise = 2 * Math.hypot(a.stderr, f.stderr); // about 95% sure a gap larger than this is real
  return Math.abs(a.acc - f.acc) < noise ? "tie" : a.acc > f.acc ? "agent" : "flap";
}
const callText = (b: Better | null) =>
  b === "agent" ? "PruneAgent better" : b === "flap" ? "FLAP better" : b === "tie" ? "Even" : "";

export function ResultsPage() {
  const [data, setData] = useState<Final | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [pick, setPick] = useState<string | null>(null);
  useEffect(() => {
    api<Final>("/api/final").then(setData).catch((e) => setErr(String(e)));
  }, []);
  if (err) return <p className="error">{err}</p>;
  if (!data) return <p className="muted">Loading…</p>;
  if (data.runs.length === 0) return <p className="muted">No runs yet.</p>;
  const measured = data.runs.filter((r) => r.models.agent.wiki_error != null && r.models.flap.wiki_error != null);
  const run = data.runs.find((r) => r.id === pick) ?? data.runs.find((r) => r.id === data.criteria_run)
    ?? measured[measured.length - 1] ?? data.runs[0];
  const scoredOn = data.runs.filter((r) => r.scored);
  return (
    <div className="final">
      <h1>Results</h1>
      <p className="lede">
        Every run: PruneAgent against the standard method (FLAP) cut to the same size, with the original model as the
        reference. Neither method retrains the model after the cut.
      </p>
      <Summary runs={measured} />
      <AllRuns runs={data.runs} selected={run.id} onPick={setPick} />
      <section className="detail">
        <h2>Run detail: {modelName(run.model)}, {pct(run.cut)} smaller</h2>
        <p className="muted">
          {run.id}. Instructions {run.instructions}, cuts judged on {run.judged_on}, {run.search_label.toLowerCase()}.{" "}
          <a href={`#/run/${run.id}`}>Replay it round by round →</a>
        </p>
        {run.models.agent.wiki_error != null ? <Quality run={run} />
          : <p className="muted">No checks against FLAP for this run{run.tuning_score != null
            ? ` (a tuning run: tuning score ${run.tuning_score.toFixed(2)})` : ""}.</p>}
        <Speed run={run} />
        <HowItCut run={run} />
      </section>
      {data.criteria.length > 0 && (
        <section>
          <h2>Success criteria</h2>
          {scoredOn.length > 0 && (
            <p className="muted">
              Scored on {scoredOn.map((r) => `${modelName(r.model)} ${pct(r.cut)} smaller (${r.id})`).join(" and ")}.
            </p>
          )}
          <table className="table criteria">
            <tbody>
              {data.criteria.map((c) => (
                <tr key={c.id}>
                  <td><b>{c.id}</b></td>
                  <td>{c.criterion}<div className="muted">{c.detail}</div></td>
                  <td><span className={`badge verdict ${c.verdict.toLowerCase().replace(/\s+/g, "-")}`}>{c.verdict}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}

// Across all runs: for each model and cut, how often PruneAgent or FLAP was better at the same size on Wikipedia
// test text (the one check every run has), and the median of each.
function Summary({ runs }: { runs: FinalRun[] }) {
  if (runs.length === 0) return null;
  const median = (xs: number[]) => {
    const v = [...xs].sort((a, b) => a - b), m = Math.floor(v.length / 2);
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  };
  const groups = new Map<string, FinalRun[]>();
  for (const r of [...runs].sort((a, b) => b.model.localeCompare(a.model) || a.cut - b.cut)) {
    const k = `${modelName(r.model)}|${pct(r.cut)}`;
    groups.set(k, [...(groups.get(k) ?? []), r]);
  }
  const calls = runs.map((r) => errorWinner(r.models.agent.wiki_error, r.models.flap.wiki_error));
  const agentWins = calls.filter((c) => c === "agent").length;
  const flapRuns = runs.filter((_, i) => calls[i] === "flap");
  return (
    <section>
      <h2>Across all runs</h2>
      <p className="headline">
        PruneAgent beat FLAP at the same size in {agentWins} of {runs.length} runs on Wikipedia text
        {flapRuns.length > 0
          ? `; FLAP was better in ${flapRuns.length} (${flapRuns.map((r) => `${modelName(r.model)} ${pct(r.cut)} smaller`).join(", ")}).`
          : "."}
      </p>
      <table className="table summary">
        <thead>
          <tr>
            <th>Model</th><th>Cut</th><th>Runs</th><th>PruneAgent better</th><th>FLAP better</th><th>Even</th>
            <th>Median, PruneAgent vs FLAP<div className="muted">Wikipedia text, lower is better</div></th>
          </tr>
        </thead>
        <tbody>
          {[...groups.entries()].map(([k, rs]) => {
            const [name, cut] = k.split("|");
            const c = rs.map((r) => errorWinner(r.models.agent.wiki_error, r.models.flap.wiki_error));
            const a = median(rs.map((r) => r.models.agent.wiki_error!));
            const f = median(rs.map((r) => r.models.flap.wiki_error!));
            return (
              <tr key={k}>
                <td>{name}</td><td>{cut} smaller</td><td>{rs.length}</td>
                <td>{c.filter((x) => x === "agent").length}</td>
                <td>{c.filter((x) => x === "flap").length}</td>
                <td>{c.filter((x) => x === "tie").length}</td>
                <td>{(() => {
                  const w = errorWinner(a, f);
                  return <><span className={w === "agent" ? "win" : ""}>{a.toFixed(2)}</span> vs{" "}
                    <span className={w === "flap" ? "win" : ""}>{f.toFixed(2)}</span></>;
                })()}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="muted">
        Runs before 21 November chose their cuts on Wikipedia passages, which favours PruneAgent on Wikipedia text;
        later runs chose on C4 web text. Tuning runs have no FLAP check and are not counted.
      </p>
    </section>
  );
}

// Every run we made, grouped so that only comparable runs sit together. Clicking a row shows its detail.
function groupOf(r: FinalRun): string {
  const name = modelName(r.model);
  if (r.tuning_score != null && r.models.agent.wiki_error == null) return `${name}: tuning runs`;
  return `${name}: cuts judged on ${r.judged_on}${r.judged_on.startsWith("C4") ? " (current design)" : ""}`;
}

// PruneAgent vs FLAP; bold only when the gap is beyond measurement noise (the same call as the detail table)
function pair(a: number | null | undefined, f: number | null | undefined, fmt: (x: number) => string,
              call: Better | null) {
  if (a == null || f == null) return <td className="muted">Not measured</td>;
  return (
    <td>
      <span className={call === "agent" ? "win" : ""}>{fmt(a)}</span> vs{" "}
      <span className={call === "flap" ? "win" : ""}>{fmt(f)}</span>
    </td>
  );
}

function AllRuns({ runs, selected, onPick }: { runs: FinalRun[]; selected: string; onPick: (id: string) => void }) {
  const groups = new Map<string, FinalRun[]>();
  const order = [...runs].sort((x, y) => (y.model.localeCompare(x.model)) || (x.cut ?? 0) - (y.cut ?? 0)
    || x.started.localeCompare(y.started));
  for (const r of order) groups.set(groupOf(r), [...(groups.get(groupOf(r)) ?? []), r]);
  const keys = [...groups.keys()].sort((a, b) => Number(b.includes("current design")) - Number(a.includes("current design")));
  const ppl = (x: number) => x.toFixed(2);
  const acc = (x: number) => pct(x, 1);
  return (
    <section>
      <h2>All runs</h2>
      <p className="muted">
        PruneAgent against FLAP at the same size; bold is better, beyond measurement noise. Instructions v2 and v3 were each written from what
        the runs before them showed. Select a run to see its detail below.
      </p>
      <table className="table all-runs">
        <thead>
          <tr>
            <th>Run</th><th>Setup</th>
            <th>Wikipedia text<div className="muted">lower is better</div></th>
            <th>Web text no method saw<div className="muted">lower is better</div></th>
            <th>7 question sets<div className="muted">higher is better</div></th>
            <th>General knowledge<div className="muted">higher is better</div></th>
          </tr>
        </thead>
        <tbody>
          {keys.map((k) => (
            <Fragment key={k}>
              <tr className="group"><td colSpan={6}><b>{k}</b></td></tr>
              {groups.get(k)!.map((r) => {
                const m = r.models;
                return (
                  <tr key={r.id} className={`run-row${r.id === selected ? " on" : ""}`} onClick={() => onPick(r.id)}>
                    <td>
                      <b>{pct(r.cut)} smaller</b>{r.scored && <span className="badge done scored">Scored</span>}
                      <div className="muted">{r.id}</div>
                    </td>
                    <td>
                      Instructions {r.instructions}, {r.search_label.toLowerCase()}
                      {r.state !== "finished" && <div className="muted">{stateText[r.state] ?? r.state}</div>}
                      {r.tuning_score != null && <div className="muted">Tuning score {r.tuning_score.toFixed(2)}</div>}
                    </td>
                    {pair(m.agent.wiki_error, m.flap.wiki_error, ppl, errorWinner(m.agent.wiki_error, m.flap.wiki_error))}
                    {pair(m.agent.web_error, m.flap.web_error, ppl, errorWinner(m.agent.web_error, m.flap.web_error))}
                    {pair(m.agent.questions?.acc, m.flap.questions?.acc, acc, accWinner(m.agent.questions, m.flap.questions))}
                    {pair(m.agent.knowledge?.acc, m.flap.knowledge?.acc, acc, accWinner(m.agent.knowledge, m.flap.knowledge))}
                  </tr>
                );
              })}
            </Fragment>
          ))}
        </tbody>
      </table>
    </section>
  );
}

// The general-knowledge note (CLAUDE.md: say the drop is expected without retraining, and lead with perplexity).
// Its wording follows the measured numbers, so it is right for every cut.
function KnowledgeNote({ m }: { m: FinalRun["models"] }) {
  const a = m.agent.knowledge, f = m.flap.knowledge, o = m.original.knowledge;
  if (!a || !f || !o) return null;
  const guessing = Math.max(a.acc, f.acc) < 0.28; // within 3 points of the 25% that guessing scores
  const textBetter = errorWinner(m.agent.wiki_error, m.flap.wiki_error) === "agent"
    && errorWinner(m.agent.web_error, m.flap.web_error) === "agent";
  return (
    <div className="callout">
      <b>
        {guessing
          ? "General knowledge drops to guessing level for both cut models, and that is expected."
          : `General knowledge drops for both cut models (${pct(a.acc, 1)} and ${pct(f.acc, 1)}, against ${pct(o.acc, 1)} for the original), and that is expected.`}
      </b>{" "}
      A model cut without retraining loses this kind of knowledge; getting it back needs fine-tuning after the cut. That
      is why text-prediction error is the main quality measure here.
      {textBetter && " On it, PruneAgent's model is clearly better than FLAP's at the same size."}
    </div>
  );
}

function Quality({ run }: { run: FinalRun }) {
  const m = run.models;
  const rows: { name: string; hint: string; cell: (x: FinalModel) => string; call: Better | null }[] = [
    {
      name: "Wikipedia text", hint: "text-prediction error (perplexity), lower is better",
      cell: (x) => x.wiki_error?.toFixed(2) ?? "—", call: errorWinner(m.agent.wiki_error, m.flap.wiki_error),
    },
    {
      name: "Web text no method saw", hint: "text-prediction error (perplexity), lower is better",
      cell: (x) => x.web_error?.toFixed(2) ?? "—", call: errorWinner(m.agent.web_error, m.flap.web_error),
    },
    {
      name: "7 question sets", hint: `share answered right, ${m.agent.questions?.questions.toLocaleString() ?? ""} questions`,
      cell: (x) => (x.questions ? pct(x.questions.acc, 1) : "—"), call: accWinner(m.agent.questions, m.flap.questions),
    },
    {
      name: "General knowledge (MMLU)", hint: `share answered right, ${m.agent.knowledge?.questions.toLocaleString() ?? ""} questions; guessing scores 25%`,
      cell: (x) => (x.knowledge ? pct(x.knowledge.acc, 1) : "—"), call: accWinner(m.agent.knowledge, m.flap.knowledge),
    },
    { name: "Size", hint: "weights in memory", cell: (x) => (x.size_mb ? mb(x.size_mb) : "—"), call: null },
  ];
  const sets = Object.keys(m.agent.sets ?? {});
  return (
    <section>
      <h2>Quality: {pct(run.cut)} smaller, same size for both methods</h2>
      <table className="table">
        <thead>
          <tr><th />{COLS.map((c) => <th key={c.key} className={c.key}>{c.name}</th>)}<th /></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}>
              <td><b>{r.name}</b><div className="muted">{r.hint}</div></td>
              {COLS.map((c) => (
                <td key={c.key} className={r.call === c.key ? "win" : ""}>{r.cell(m[c.key])}</td>
              ))}
              <td className="call">{callText(r.call)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {m.original.reused && (
        <p className="note">
          The original's {[m.original.reused.questions && "question-set", m.original.reused.knowledge && "general-knowledge"].filter(Boolean).join(" and ")} scores
          come from the same original model, checked once with the {pct(Object.values(m.original.reused)[0]!)} cut.
        </p>
      )}
      <KnowledgeNote m={m} />
      {sets.length > 0 && (
        <details className="sets">
          <summary>Each question set</summary>
          <table>
            <thead><tr><th>Set</th>{COLS.map((c) => <th key={c.key}>{c.name}</th>)}</tr></thead>
            <tbody>
              {sets.map((k) => (
                <tr key={k}>
                  <td><b>{SET_NAMES[k]?.[0] ?? k}</b> <span className="muted">{SET_NAMES[k]?.[1] ?? ""}</span></td>
                  {COLS.map((c) => <td key={c.key}>{m[c.key].sets?.[k] ? pct(m[c.key].sets![k].acc, 1) : "—"}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">The 7-set score counts every question once, so bigger sets weigh more.</p>
        </details>
      )}
    </section>
  );
}

function Speed({ run }: { run: FinalRun }) {
  const devices = Object.values(run.speed);
  if (devices.length === 0) return null;
  const faster = (x?: number, base?: number) =>
    x != null && base ? ` (${x >= base ? "+" : ""}${Math.round((x / base - 1) * 100)}%)` : "";
  return (
    <section>
      <h2>Speed and memory</h2>
      <p className="muted">One request at a time: a 512-token prompt, then 128 new tokens. Median of 10 timed runs.</p>
      <table className="table">
        <thead>
          <tr><th />{COLS.map((c) => <th key={c.key} className={c.key}>{c.name}</th>)}</tr>
        </thead>
        <tbody>
          {devices.map((d) => {
            const o = d.methods.original;
            return [
              <tr key={`${d.label}-h`} className="group"><td colSpan={4}><b>{d.label}</b></td></tr>,
              <tr key={`${d.label}-w`}>
                <td>Writing new text<div className="muted">tokens per second, higher is better</div></td>
                {COLS.map((c) => {
                  const s = d.methods[c.key];
                  return <td key={c.key}>{s ? s.write_tok_s.toFixed(1) : "—"}<span className="muted">{c.key !== "original" ? faster(s?.write_tok_s, o?.write_tok_s) : ""}</span></td>;
                })}
              </tr>,
              <tr key={`${d.label}-r`}>
                <td>Reading the prompt<div className="muted">tokens per second, higher is better</div></td>
                {COLS.map((c) => {
                  const s = d.methods[c.key];
                  return <td key={c.key}>{s ? Math.round(s.read_tok_s).toLocaleString() : "—"}<span className="muted">{c.key !== "original" ? faster(s?.read_tok_s, o?.read_tok_s) : ""}</span></td>;
                })}
              </tr>,
              <tr key={`${d.label}-m`}>
                <td>Peak memory<div className="muted">while writing</div></td>
                {COLS.map((c) => <td key={c.key}>{d.methods[c.key] ? mb(d.methods[c.key]!.peak_memory_mb) : "—"}</td>)}
              </tr>,
            ];
          })}
        </tbody>
      </table>
      <p className="note">Percentages compare with the original on the same machine.</p>
    </section>
  );
}

function HowItCut({ run }: { run: FinalRun }) {
  const c = run.choices;
  const kinds = CUT_KINDS.filter((k) => c.proposed[k] || c.kept[k]);
  const minutes = (Date.parse(run.ended) - Date.parse(run.started)) / 60000;
  const o = c.outcomes;
  return (
    <section>
      <h2>How PruneAgent cut</h2>
      <dl className="facts">
        <dt>Time</dt><dd>{Math.floor(minutes / 60)} h {Math.round(minutes % 60)} min, start to finish on the Mac</dd>
        <dt>Rounds</dt>
        <dd>
          {run.rounds}: {o.ACCEPT ?? 0} kept, {o.ROLLBACK ?? 0} undone
          {o.INVALID ? `, ${o.INVALID} reply turned down by the rule check` : ""}
        </dd>
        <dt>AI use</dt><dd>{c.ai_tokens.toLocaleString()} tokens, about {Math.round(c.ai_minutes)} minutes of AI time</dd>
      </dl>
      <table className="table">
        <thead><tr><th>Kind of cut</th><th>Proposed</th><th>Kept</th></tr></thead>
        <tbody>
          {kinds.map((k) => (
            <tr key={k}><td>{cutName(k, run.shape)}</td><td>{c.proposed[k] ?? 0}</td><td>{c.kept[k] ?? 0}</td></tr>
          ))}
        </tbody>
      </table>
      <p className="note">Counted in single steps; one round can try several steps.</p>
    </section>
  );
}
