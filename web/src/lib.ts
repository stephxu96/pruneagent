// Types for the API (src/pruneagent/web/views.py) and the plain-language wording used on every screen.

export type Layer = { mlp: number; groups: number; dropped: boolean };
export type Change = { layer: number; strategy: "narrow_mlp" | "remove_attention_group" | "drop_layer" | string };

export type RunSummary = {
  id: string;
  model: string;
  search: string; // search strategy: multi_layer | layer_by_layer
  search_label: string;
  state: string;
  reason: string | null;
  round: number;
  kept_steps: number;
  created: string;
  updated: string;
  limit_mb: number;
  original_mb: number | null;
  cut: number | null;
  now_mb: number | null;
  original_error: number | null;
  now_error: number | null;
  has_heldout: boolean;
  has_accuracy: boolean;
  has_model?: boolean;
  model_mb?: number | null;
  settings: {
    device: string;
    agent: string;
    ideas_per_round: number;
    max_drop_per_step: number;
    max_rounds: number;
    max_rounds_after?: number;
    max_ai_calls: number;
    max_layers_removed: number;
    min_layer_width: number;
    sample_text: string;
    test_passages: number;
  };
};

export type Candidate = {
  id: number;
  changes: Change[];
  why: string;
  error: number | null;
  rise: number | null;
  freed_mb: number;
  size_mb: number | null;
  refused: string[] | null;
};

export type Round = {
  round: number;
  outcome: "ACCEPT" | "ROLLBACK" | "INVALID" | "LEFT" | null;
  why: string;
  chosen: number | null;
  candidates: Candidate[];
  refused_reasons: string[];
  agent_seconds: number;
  check_seconds: number;
};

export type Step = { round: number; error: number; size_mb: number; mac_mb: number | null; layers: Layer[] };

export type RunDetail = RunSummary & {
  shape: { layers: number; mlp_full: number; groups_full: number; mlp_step?: number };
  flap: { size_mb: number; error: number | null; mac_mb: number | null; layers: Layer[] } | null;
  mac_context: number;
  bandwidth_mb_s: number | null;
  steps: Step[];
  rounds: Round[];
  time_left: { minutes: [number, number] | null; worst_minutes: number; rounds_left: number; mb_left: number } | null;
  // what the current round is doing (running runs only)
  now: { round: number; layer: number | null; phase: "proposing" | "measuring"; plans?: number; since: string } | null;
};

export type Score = { size_mb: number; test_error: number; unseen_error: number };
export type Accuracy = { all_questions: { acc: number; stderr: number; questions: number }; sets: Record<string, { acc: number; acc_stderr: number | null }> };
export type Knowledge = {
  overall: { acc: number; stderr: number; questions: number };
  groups: Record<string, { acc: number; stderr: number; questions: number }>;
};
export type Results = {
  heldout: Record<string, Score> | null;
  accuracy: Record<string, Accuracy> | null;
  knowledge?: Record<string, Knowledge> | null;
  // median seconds one model took in earlier checks of the same model: check -> model ("unpruned", "agent",
  // "Baseline: FLAP") -> seconds
  seconds_per_model?: Record<string, Record<string, number>>;
};
export type Compare = {
  runs: {
    id: string; model: string; cut: number; agent: Score; flap: Score; original: Score; search: string; search_label: string;
    quiz: { agent?: number; flap?: number; original?: number } | null;
  }[];
  flap_curve: { cut: number; test_error: number }[];
  curve_model: string | null;
};

// ---------------------------------------------------------------- wording

export const modelName = (id: string) => (id.split("/").pop() ?? id).replace(/-Base$/, "");
export const pct = (x: number, digits = 0) => `${(x * 100).toFixed(digits)}%`;
export const mb = (x: number) => `${Math.round(x).toLocaleString()} MB`;

/** How much worse than the original model, in plain words: "+22% worse". */
export const qualityLoss = (error: number, original: number) => error / original - 1;
export const lossText = (loss: number) => (loss < 0.005 ? "no loss" : loss >= 2 ? `${(loss + 1).toFixed(0)}× worse` : `${pct(loss)} worse`);

// How big a layer is, to say exactly what a cut removes ("remove 640 of 6,144 neurons from layer 2").
export type Shape = { mlp_full: number; groups_full: number; mlp_step?: number };

const list = (xs: number[]) => (xs.length === 1 ? `layer ${xs[0]}` : `layers ${xs.join(", ")}`);
const n0 = (x: number) => x.toLocaleString();

/** What `times` steps of one kind remove from the given layers (layers are numbered from 0). */
function cutText(kind: string, layers: number[], times: number, shape?: Shape): string {
  const each = layers.length > 1 ? " each" : "";
  switch (kind) {
    case "narrow_mlp":
      return shape?.mlp_step
        ? `remove ${n0(shape.mlp_step * times)} of ${n0(shape.mlp_full)} neurons${each} from ${list(layers)}`
        : `remove neurons from ${list(layers)}`;
    case "remove_attention_group":
      return shape?.groups_full
        ? `remove ${times} of ${shape.groups_full} attention units${each} from ${list(layers)}`
        : `remove ${times === 1 ? "an attention unit" : `${times} attention units`}${each} from ${list(layers)}`;
    case "drop_layer":
      return `remove ${list(layers)} entirely`;
    default:
      return `${kind} on ${list(layers)}`;
  }
}

export function changeText(c: Change, shape?: Shape): string {
  return cutText(c.strategy, [c.layer], 1, shape);
}

/** Group cuts by kind and by how many steps each layer gets:
 * "remove 640 of 6,144 neurons each from layers 3, 4; remove 1 of 8 attention units from layer 5". */
export function changesText(changes: Change[], shape?: Shape): string {
  const count = new Map<string, Map<number, number>>(); // kind -> layer -> steps
  for (const c of changes) {
    const m = count.get(c.strategy) ?? new Map<number, number>();
    m.set(c.layer, (m.get(c.layer) ?? 0) + 1);
    count.set(c.strategy, m);
  }
  const parts: string[] = [];
  for (const [kind, layers] of count) {
    const byTimes = new Map<number, number[]>();
    for (const [layer, times] of [...layers].sort((a, b) => a[0] - b[0])) byTimes.set(times, [...(byTimes.get(times) ?? []), layer]);
    for (const [times, ls] of byTimes) parts.push(cutText(kind, ls, kind === "drop_layer" ? 1 : times, shape));
  }
  return parts.join("; ");
}

/** Minutes in plain words, rounded to 5 minutes: "40 minutes", "1 h 20 min". */
export function duration(min: number): string {
  const r = Math.max(5, Math.round(min / 5) * 5);
  if (r < 60) return `${r} minutes`;
  const h = Math.floor(r / 60), m = r % 60;
  return m ? `${h} h ${m} min` : `${h} h`;
}

/** "40 minutes–1 h 10 min" or "20–30 minutes", or one value when both ends round the same. */
export function durationRange(lo: number, hi: number): string {
  const [a, b] = [duration(lo), duration(hi)];
  if (a === b) return a;
  if (a.endsWith(" minutes") && b.endsWith(" minutes")) return `${a.replace(" minutes", "")}–${b}`;
  return `${a}–${b}`;
}

/** The checks after a run (unseen text and 18,904 quiz questions, for the smaller model and FLAP's) grow with the
 * model's size. Measured on the M4: 0.6B (1.2 GB) about 1.5 h, 1.7B (3.4 GB) about 3.3 h, so 55-75 min per GB. */
export const checksMinutes = (originalMb?: number | null): [number, number] => {
  const gb = (originalMb ?? 1200) / 1000;
  return [gb * 55, gb * 75];
};

/** Time left for a running run, in words; says so when the round limit comes before the goal. */
export function timeLeftText(t: { minutes: [number, number] | null; worst_minutes: number; rounds_left: number; mb_left: number }): string {
  if (t.mb_left <= 0) return "Goal met; final check next";
  if (!t.minutes || t.minutes[0] >= t.worst_minutes)
    return `Likely to stop at the round limit before the goal (${t.rounds_left} rounds, about ${duration(t.worst_minutes)} left)`;
  return `About ${durationRange(t.minutes[0], t.minutes[1])} left, at most ${duration(t.worst_minutes)} (${t.rounds_left} rounds left)`;
}

export const outcomeText: Record<string, string> = {
  ACCEPT: "Kept",
  ROLLBACK: "Nothing kept (too much quality loss)",
  INVALID: "Refused (broke a rule; the AI was asked again)",
  LEFT: "Left as it is",
};

type SweepRun = { search: string; settings: { max_rounds: number }; rounds: { round: number; outcome: string | null }[] };
const DECIDED = ["ACCEPT", "ROLLBACK", "LEFT"];

/** One-layer-per-step runs go through the layers in order: the layer a round decided (rounds the AI had to redo
 * don't count), or null for other runs and for rounds after the pass. */
export function sweepLayer(run: SweepRun, round: number) {
  if (run.search !== "layer_by_layer") return null;
  const r = run.rounds.find((x) => x.round === round);
  if (!r || r.outcome === "INVALID") return null;
  const layer = run.rounds.filter((x) => x.round < round && DECIDED.includes(x.outcome ?? "")).length;
  return layer < run.settings.max_rounds ? layer : null;
}

/** For a one-layer-per-step run whose pass decided every layer above the target size: the round that decided the
 * last layer (the run then continues with several layers per step). Null otherwise. */
export function passEnd(run: SweepRun) {
  if (run.search !== "layer_by_layer") return null;
  let decided = 0;
  for (const r of [...run.rounds].sort((a, b) => a.round - b.round)) {
    if (DECIDED.includes(r.outcome ?? "")) decided += 1;
    if (decided >= run.settings.max_rounds) return r.round;
  }
  return null;
}

/** Which layers changed between two kept steps (for highlighting). */
export function changedLayers(before: Layer[] | undefined, after: Layer[]): Set<number> {
  const out = new Set<number>();
  if (!before) return out;
  after.forEach((l, i) => {
    const b = before[i];
    if (b && (b.mlp !== l.mlp || b.groups !== l.groups || b.dropped !== l.dropped)) out.add(i);
  });
  return out;
}

export const runLabel = (r: { model: string; cut: number | null }) =>
  `${modelName(r.model)}, ${r.cut == null ? "?" : pct(r.cut)} smaller`;

export const stateText: Record<string, string> = {
  running: "Running",
  paused: "Paused",
  interrupted: "Interrupted",
  finished: "Completed",
};

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = `${r.status}`;
    try {
      msg = (await r.json()).detail ?? msg;
    } catch {
      /* keep the status */
    }
    throw new Error(msg);
  }
  return r.json();
}

/** Strategies (search strategies, src/pruneagent/search.py). The checks after a run are the same for both. */
export const SEARCHES = [
  { id: "multi_layer", label: "Several layers per step", text: "Each step may cut any number of layers at once." },
  { id: "layer_by_layer", label: "One layer per step", text: "One pass, first layer to last: for each layer the AI proposes up to 3 cut plans from a fixed bank, and the best is kept. If the pass ends above the target size, the run continues with several layers per step until it fits." },
] as const;

/** The cheaper strategy in AI calls (the usage limits), from the feasibility check: one layer per step always takes
 * one call per layer; several layers per step takes a number that grows with the cut. When its usual count reaches
 * the layer count, one layer per step costs no more and is fixed. Null without a check. */
export function recommendedSearch(rounds: [number, number] | undefined, layers: number | undefined): string | null {
  if (!rounds || !layers) return null;
  return Math.ceil(rounds[1]) < layers ? "multi_layer" : "layer_by_layer";
}

// The final experiment (src/pruneagent/service/views.py final_results).
export type FinalModel = {
  size_mb: number | null;
  wiki_error: number | null;
  web_error: number | null;
  questions: { acc: number; stderr: number; questions: number } | null;
  sets: Record<string, { acc: number; acc_stderr: number | null }> | null;
  knowledge: { acc: number; stderr: number; questions: number } | null;
  reused?: Partial<Record<"questions" | "knowledge", number>>; // original only: the cut of the run it was checked in
};
export type FinalSpeed = { write_tok_s: number; read_tok_s: number; peak_memory_mb: number; timed_runs: number };
export type FinalRun = {
  id: string; model: string; cut: number; limit_mb: number; search_label: string; state: string;
  started: string; ended: string; rounds: number;
  models: Record<"original" | "agent" | "flap", FinalModel>;
  speed: Record<string, { label: string; device_name: string | null; methods: Partial<Record<"original" | "agent" | "flap", FinalSpeed>> }>;
  shape: Shape | null;
  choices: { proposed: Record<string, number>; kept: Record<string, number>; outcomes: Record<string, number>; ai_tokens: number; ai_minutes: number };
};
export type Final = {
  model: string;
  runs: FinalRun[];
  criteria: { id: string; criterion: string; verdict: string; detail: string }[];
  criteria_run: string | null; // the run the verdicts are scored on
  all_runs: AnyRun[];
};
// every run, with what sets it apart, and every check's result for its three models
export type AnyRun = {
  id: string; model: string; cut: number | null; state: string; started: string; search_label: string;
  judged_on: string; instructions: string; rounds: number; tuning_score: number | null;
  models: Record<"original" | "agent" | "flap", FinalModel>;
};
