# Success criteria: final run

Final run: Qwen3-1.7B made 20% smaller (memory limit 2,752.9 MB), run `20261122-1608-qwen3-1.7b-codex`, 22 November 2026. Criteria S1–S4 are from ARCHITECTURE.md §1.3 (revised 2026-12-01 to match the current evaluation).

| | Criterion | Result |
|---|---|---|
| S1 | Report quality against FLAP at the same size, on Wikipedia test text, unseen web text, 7 question sets (weighted by questions) and MMLU, with the original model as the reference | **Met** |
| S2 | Better than FLAP at the same size on both kinds of text and on questions; faster than the original on the Mac and the T4 | **Partly met**: better on both kinds of text, even on questions; faster on both machines |
| S3 | At most 2 hours per run; within the ChatGPT plan's usage limits; picks up again after being stopped | **Mostly met**: 2 hours 3 minutes (3 minutes over); limits and pick-up met |
| S4 | A well-supported negative result counts as a valid outcome | **Applies**: the tie on questions is reported, on 18,904 + 14,042 questions |

## S1: quality reported against FLAP

| | Original | Agent | FLAP, same size |
|---|---|---|---|
| Size | 3,441.1 MB | 2,750.7 MB | 2,752.5 MB |
| Wikipedia test text (perplexity, lower is better) | 9.39 | **14.95** | 28.31 |
| Web text no method trained on (perplexity) | 13.38 | **19.92** | 22.14 |
| 7 question sets (accuracy, weighted by questions, 18,904 questions) | 57.9% | 45.2% | **45.5%** |
| General-knowledge test, MMLU (14,042 questions; guessing scores 25%) | 60.6% | 22.9% | 23.1% |

**General knowledge collapses for both cut models, as expected.** On MMLU both score at guessing level (22.9% and 23.1%, against 60.6% for the original). Cutting a model this much without retraining loses this kind of knowledge, and getting it back needs fine-tuning after the cut. That is why text-prediction error (perplexity) is the main quality measure here.

All three models were scored on the same Mac. The original's score matches its earlier Colab T4 score (57.9% overall; every set within 0.4 points).

## S2: better than FLAP, faster than the original

- **Text prediction: better.** On the Wikipedia test text the agent's model is about half as far off as FLAP (14.95 vs 28.31). On web text, which neither method was tuned on, it is still ahead (19.92 vs 22.14).
- **Questions: not better.** 45.2% vs 45.5% on the 7 sets is within measurement noise (about ±0.5 points). The agent leads on arc_easy and arc_challenge, FLAP on winogrande (54.2% vs 58.7%) and boolq. On MMLU both cut models score at guessing level, as expected without retraining (see S1).
- **Speed: faster than the original on both machines.** Writing new text, one request at a time:

| | Original | Agent | FLAP, same size |
|---|---|---|---|
| Mac (M4), tokens per second | 25.0 | **30.3** (+21%) | 29.2 |
| Colab T4, tokens per second | 23.2 | **25.5** (+10%) | 22.3 |

Each figure is the median of 10 timed runs (two sittings of 5). On the T4, timings vary by about 15% within a run, but all 10 of the agent's timed runs are faster than the matching original runs when both are sorted. Full speed and memory figures: `results/final_speed/`, and the app's Results page.

## S3: time, usage and pick-up

- **Time: 2 hours 3 minutes**, start to finish on the Mac (21:09–23:12 UTC). That includes 13 minutes of setup before the first round; the automatic checks afterwards are not included.
- **Usage:** 18 AI calls, 151,891 tokens, about 12 minutes of AI time. The run never paused for usage limits.
- **Pick-up after being stopped:** shown by the kill-and-resume test (task 3.3).

## S4: negative result

The agent does not keep more question-answering ability than FLAP. The result rests on 18,904 questions in 7 sets plus 14,042 MMLU questions, with every decision logged in `runs/20261122-1608-qwen3-1.7b-codex/decisions.jsonl`.

## Which cuts the agent chose

Counted in single steps, final run:

| Kind of cut | Proposed | Kept |
|---|---|---|
| Narrow an MLP | 181 | 49 |
| Remove an attention group | 28 | 1 |
| Drop a whole layer | 18 | 3 |

17 rounds: 14 kept, 2 undone, and 1 reply the rule check rejected.
