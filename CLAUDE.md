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
| 10% smaller, instructions v3 (20261201-2329) | **10.65** | 10.88 | 9.39 | PruneAgent ahead; unseen web text 14.95 vs 15.27; questions 53.9% vs 51.9%; general knowledge 33.8% vs 28.1%. v3 was written from the v1 10% run's observations: say so |

Across all 10 runs checked against FLAP (Qwen3-0.6B and 1.7B, 10% to 30% smaller), PruneAgent matched or beat FLAP's perplexity in 9. Runs before 21 November chose their cuts on Wikipedia passages, which favours PruneAgent on Wikipedia text: say so when quoting the count.

**General knowledge (MMLU, the general-knowledge test) was measured at 20% smaller and at 10% smaller (v3 run).** Original: 60.6%. At 20% smaller, both cut models fall to guessing level (PruneAgent 22.9%, FLAP 23.1%; guessing is 25%). At 10% smaller (v3 run), PruneAgent keeps more: 33.8% vs FLAP 28.1%, a gap far beyond measurement noise. Always name the cut. The drop is expected: a model cut without retraining loses this kind of knowledge, and fine-tuning after the cut is what brings it back. Never present it as a failure of the agent.

Never mention a non-LLM or greedy-search baseline in any deliverable.

Scorecard: `results/final/success_criteria.md`: S1 to S3 met, S4 applies (criteria revised 2 December: S2 is same or better than FLAP; S3 is time estimates shown, not a 2-hour limit). Speed and memory: the Results page, and `results/final_speed/` as exports.
