# PruneAgent: notes for every agent working here

## Reporting the final results (report, README, presentation, demo)

Say this clearly wherever final results appear:

- **General knowledge collapses for both cut models, and that is expected.** On MMLU (the general-knowledge test), the original Qwen3-1.7B scores 60.6%. Cut 20% smaller without retraining, the agent's model scores 22.9% and FLAP's 23.1%, which is guessing level (25%). A model cut this much without retraining loses this kind of knowledge; getting it back needs fine-tuning after the cut.
- **That is why text-prediction error (perplexity) is the main quality measure.** On it, the agent's model is clearly better than FLAP at the same size: Wikipedia test text 14.95 vs 28.31, unseen web text 19.92 vs 22.14 (lower is better; original 9.39 and 13.38).
- **Do not present the MMLU collapse as a failure of the agent.** Both methods land at the same level, and no method keeps general knowledge at this cut without retraining.

Source numbers and the full scorecard: `results/final/success_criteria.md`. Speed and memory: `results/final_speed/`.
