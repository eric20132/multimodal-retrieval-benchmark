# Batched top-50 visual reranking pilot

This exploratory experiment keeps the existing EVIE index, Qwen3-VL-Reranker-8B
revision, BF16 precision, 144-DPI rendering and image/token limits. It changes
candidate depth (20 or 50) and inference batch size (1, 2 or 4).

Each batch contains independent question–page pairs, each with one image. This
is a batched forward pass, not a prompt asking the model to compare all images
at once. Left padding keeps each sequence's final non-padding token at the last
position used by the scoring head. Images are not silently dropped and tokens
are not truncated. CUDA OOM is recorded explicitly without a silent fallback.

## Run

Prerequisites: the existing complete EVIE page index, saved Dev rankings, source
PDFs, and the Modal model/index Volumes used by the resident latency experiment.
This is an inference experiment and consumes Modal credits.

```bash
uv run modal run scripts/modal_batch_rerank.py --trials 3
```

One L40S worker retains both models and the host-RAM index for the entire pilot.
It uses the same deterministic three Dev questions as the earlier reranker
pilot, selected without qrels. Each of six configurations has an excluded warmup
on the first question, then three measured calls per question. Configuration
order rotates across trials. Every measured call recomputes question encoding,
exact search over all 5,244 pages, candidate rendering and reranking. Setup and
warmups are saved separately from measured calls.

Qrels remain local and are consulted after predictions arrive. Output goes to
`data/results/rerank-batching/<UTC timestamp>/`, including the source manifest,
individual trials, `summary.json`, and `report.md`. Original benchmark outputs
are not overwritten. The run's App ends when the command completes; persistent
Volumes remain available for reuse.

To regenerate a saved report locally without GPU or network calls:

```bash
uv run python -m scripts.rerank_batch_benchmark data/results/rerank-batching/<UTC-timestamp>
```

## Measured pilot results

Run timestamp: `20261229T004055622024Z`. Fixed Dev query IDs: 0, 5, 1585.
All 54 measured calls completed on one L40S with both models resident; six
warmups were excluded. There were no CUDA OOM events. Times below are the mean
of the three per-question medians, each based on three calls.

| Candidates | Batch size | Rerank seconds | Retrieval backend seconds | Peak PyTorch allocation GiB | Recall@10 | nDCG@10 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 3.900 | 6.847 | 23.97 | 0.2778 | 0.1515 |
| 20 | 2 | 3.997 | 6.910 | 24.25 | 0.3111 | 0.1701 |
| 20 | 4 | 4.368 | 7.209 | 24.85 | 0.2778 | 0.1515 |
| 50 | 1 | 10.099 | 13.370 | 23.97 | 0.3444 | 0.2150 |
| 50 | 2 | 10.349 | 13.725 | 24.25 | 0.3444 | 0.2133 |
| 50 | 4 | 11.099 | 14.474 | 24.85 | 0.3444 | 0.2103 |

For these questions, batching did not improve latency: top-50 batch 4 was about
10% slower in reranking than top-50 batch 1. Increasing candidate depth improved
this small sample's quality but approximately doubled total backend time versus
serial top-20. These three-question metrics must not be compared directly with
the 283-question official benchmark or interpreted as established full-Dev gains.

All fresh EVIE top-50 rankings matched the saved EVIE rankings. Serial top-20
also reproduced the previous 8B benchmark rankings for all three questions.
Within each configuration, top-10 rankings were stable across its three trials.
Across batch sizes, per-page token counts matched, but logits differed by up to
0.1875 and some rankings changed. The experiment does not establish bit-identical
serial/batched inference. For query 0's 50 candidates, padding increased token
slots by about 8.0% at batch 2 and 9.6% at batch 4; this is an observed overhead,
not a complete profiling explanation of the slowdown.

The earlier default remains top-20, batch 1. This pilot does not justify replacing
it with batched top-50 based on latency. Further batching optimization would need
separate profiling and equivalence checks.

Sanitized numeric results, settings and consistency checks are in
[`reports/latency/batched_reranking_pilot.json`](../reports/latency/batched_reranking_pilot.json).
The Modal App was confirmed stopped with zero tasks after the run; persistent
model/index Volumes were retained.

## Interpretation

- Compare top-50 batch 1 versus batch 2/4 to isolate batching speedups.
- Compare top-20 versus top-50 at the same batch size to isolate candidate depth.
- Compare top-20 batch 1 versus top-50 batch 4 for the practical tradeoff with the
  earlier implementation.
- GPU allocated memory includes both resident models. Report measured backend
  time separately from startup and client streaming intervals.
- BF16 kernels may produce slightly different logits when batching. Per-page
  token counts must match, and logit/ranking differences are reported explicitly.
- Quality is averaged once per question, not once per repeated timing trial.
  Three questions cannot establish full-Dev gains or production P50/P95 latency.
- Reranking 50 pages preserves EVIE's top-50 candidate set and Recall@50. It
  cannot recover a relevant page outside that set.
