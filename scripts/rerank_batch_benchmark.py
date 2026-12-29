"""Summarize a small Dev-only top-20/top-50 batching experiment."""

import json
from pathlib import Path
from statistics import mean, median

from scripts.evaluate_retrieval import score_ranking

CASES = [(depth, size) for depth in (20, 50) for size in (1, 2, 4)]


def summarize(records, grades):
    successful = sorted((r for r in records if r.get("status") == "ok"),
                        key=lambda r: (r["query_id"], r.get("trial", 0)))
    groups = {}
    for depth, size in CASES:
        rows = [r for r in successful if (r["rerank_top_n"], r["rerank_batch_size"]) == (depth, size)]
        if not rows:
            continue
        by_query = {qid: [r for r in rows if r["query_id"] == qid] for qid in sorted({r["query_id"] for r in rows})}
        comparisons, quality, baselines = [], [], []
        for qid, trials in by_query.items():
            run = trials[0]
            ordered = [p["corpus_id"] for p in run["final_top50"]]
            if any({p["corpus_id"] for p in r["final_top50"]} != set(ordered) for r in trials):
                raise ValueError("Candidate coverage changed between trials")
            quality.append(score_ranking(ordered, grades[qid], 10))
            baselines.append(score_ranking([p["corpus_id"] for p in run["initial_top50"]], grades[qid], 10))
            reference = next((r for r in successful if r["query_id"] == qid
                              and r["rerank_top_n"] == depth and r["rerank_batch_size"] == 1), None)
            if reference is not None:
                old = {p["corpus_id"]: p["reranker_logit"] for p in reference["final_top50"][:depth]}
                new = {p["corpus_id"]: p["reranker_logit"] for p in run["final_top50"][:depth]}
                if old.keys() != new.keys():
                    raise ValueError("Serial/batched candidate coverage differs")
                old_lengths = dict(zip([p["corpus_id"] for p in reference["initial_top50"][:depth]],
                                       reference["reranker_input_tokens"], strict=True))
                new_lengths = dict(zip([p["corpus_id"] for p in run["initial_top50"][:depth]],
                                       run["reranker_input_tokens"], strict=True))
                if old_lengths != new_lengths:
                    raise ValueError("Batching changed per-page token counts")
                comparisons.append({"query_id": qid,
                    "max_absolute_logit_delta": max(abs(old[cid] - new[cid]) for cid in old),
                    "top10_matches_serial": ordered[:10] == [p["corpus_id"] for p in reference["final_top50"][:10]],
                    "all50_match_serial": ordered == [p["corpus_id"] for p in reference["final_top50"]]})
        groups[f"top{depth}_batch{size}"] = {
            "query_count": len(by_query), "measured_calls": len(rows),
            "mean_query_median_rerank_seconds": mean(median(r["rerank_seconds"] for r in runs) for runs in by_query.values()),
            "mean_query_median_backend_seconds": mean(median(r["total_seconds"] for r in runs) for runs in by_query.values()),
            "median_client_stream_gap_seconds": median(r["client_stream_gap_seconds"] for r in rows),
            "peak_allocated_gib": max(r["peak_cuda_allocated_gib"] for r in rows),
            "metrics_at_10": {k: mean(r[k] for r in quality) for k in ("recall", "ndcg", "reciprocal_rank")},
            "evie_metrics_at_10": {k: mean(r[k] for r in baselines) for k in ("recall", "ndcg", "reciprocal_rank")},
            "batch_numerical_comparison": comparisons,
            "per_query": {str(qid): {"rerank_seconds_median": median(r["rerank_seconds"] for r in runs),
                          "backend_seconds_median": median(r["total_seconds"] for r in runs),
                          "top10_stable_across_trials": all(
                              [p["corpus_id"] for p in r["final_top50"][:10]] ==
                              [p["corpus_id"] for p in runs[0]["final_top50"][:10]] for r in runs)}
                          for qid, runs in by_query.items()}}
    return {"scope": "Three fixed Dev questions; warmed single L40S; exploratory, not full-Dev or production P95",
            "groups": groups, "failures": [r for r in records if r.get("status") != "ok"],
            "notes": ["No document embeddings regenerated; no generation API used.",
                      "Both EVIE and the 8B reranker remain loaded on the GPU.",
                      "Each call recomputes query encoding, full-corpus MaxSim, rendering and reranking.",
                      "Client stream gaps are event interarrival intervals, not independently timed per-query RPC latency.",
                      "BF16 batched kernels can change logits and order; differences are reported, not assumed zero.",
                      "Query subset and cases are fixed without reading relevance labels."]}


def save_summary(output, records, grades):
    report = summarize(records, grades)
    Path(output, "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    lines = ["# Batched visual reranking pilot", "", report["scope"], "",
             "| Candidates | Batch | Rerank s | Backend s | Peak GiB | Recall@10 | nDCG@10 |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for depth, size in CASES:
        g = report["groups"].get(f"top{depth}_batch{size}")
        if g:
            lines.append(f"| {depth} | {size} | {g['mean_query_median_rerank_seconds']:.3f} | "
                         f"{g['mean_query_median_backend_seconds']:.3f} | {g['peak_allocated_gib']:.2f} | "
                         f"{g['metrics_at_10']['recall']:.4f} | {g['metrics_at_10']['ndcg']:.4f} |")
    lines += ["", "Timing columns average per-query medians. Startup and warmups are excluded.",
              "Quality uses one measured ranking per question, not repeated trials as extra questions.",
              "Full numerical/ranking differences and failures are in `summary.json`."]
    Path(output, "report.md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    import argparse
    from scripts.benchmark_evie import dev_inputs

    parser = argparse.ArgumentParser(description="Recompute a saved batching pilot report locally; no GPU/API calls")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, judgments, _ = dev_inputs()
    records = [json.loads(path.read_text()) for path in args.output.glob('q*.json')]
    records = [r for r in records if not r['warmup'] or r['status'] != 'ok']
    grades = {int(qid): dict(zip(group.corpus_id, group.score)) for qid, group in judgments.groupby('query_id')}
    save_summary(args.output, records, grades)
    print((args.output / 'report.md').read_text())
