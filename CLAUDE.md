# PruneAgent: notes for every agent working here

## Reporting results (report, README, presentation, demo, app text)

**The point of the tool: it automates pruning at the same or better quality than the standard method (FLAP) at the same size.** Every results statement serves that comparison.

**Perplexity is the main quality measure.** Call it perplexity, by name (it is the standard metric; never "text error"). Lower is better.

**Every number is tied to a model and a cut.** Never state a result as general ("both cut models", "the agent is better") without saying which model and how much smaller. Numbers come from the database (the app's Results page, `/api/final`) or `results/runs/`; when they change, the rules here change with them.

Where things stand (Qwen3-1.7B unless named; perplexity on Wikipedia test text, lower is better):

| Cut | PruneAgent | FLAP, same size | Original | Note |
|---|---|---|---|---|
| 20% smaller (scored run 20261122-1608) | **14.95** | 28.31 | 9.39 | PruneAgent far ahead; unseen web text 19.92 vs 22.14 |
| 10% smaller, instructions v1 (20261201-1619) | 11.28 | **10.88** | 9.39 | FLAP slightly ahead; the only run of 10 where FLAP wins |
| 10% smaller, instructions v3 (20261201-2329) | **10.65** | 10.88 | 9.39 | PruneAgent ahead; unseen web text 11.06 vs 11.38; questions 53.9% vs 51.9%. v3 was written from the v1 10% run's observations: say so |

Across all 10 runs checked against FLAP (Qwen3-0.6B and 1.7B, 10% to 30% smaller), PruneAgent matched or beat FLAP's perplexity in 9. Runs before 21 November chose their cuts on Wikipedia passages, which favours PruneAgent on Wikipedia text: say so when quoting the count.

**General knowledge (MMLU) was measured only at 20% smaller.** There, the original scores 60.6% and both cut models fall to guessing level (PruneAgent 22.9%, FLAP 23.1%; guessing is 25%). Always say "at 20% smaller". It is expected: a model cut this much without retraining loses this kind of knowledge, and fine-tuning after the cut is what brings it back. Never present it as a failure of the agent; both methods land at the same level. Do not claim anything about general knowledge at 10% until it is measured (the v3 run's check is running).

Never mention a non-LLM or greedy-search baseline in any deliverable.

Scorecard: `results/final/success_criteria.md` (being rescored on the 10% cut, with 20% alongside). Speed and memory: the Results page, and `results/final_speed/` as exports.
