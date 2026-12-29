"""Bounded single-L40S comparison of serial and truly batched visual reranking."""

import json
from pathlib import Path
from time import perf_counter

import modal

from scripts.modal_retrieval_latency import image, index_volume, evie_cache, reranker_cache, upload_index

app = modal.App("multimodal-rag-batched-reranker-pilot")


@app.cls(image=image, gpu="L40S", cpu=4, memory=65536,
         volumes={"/index": index_volume, "/evie": evie_cache, "/reranker": reranker_cache},
         timeout=900, startup_timeout=1800, min_containers=0, max_containers=1,
         scaledown_window=30, serialized=True, include_source=False)
class BatchTrial:
    fingerprint: str = modal.parameter()

    @modal.enter()
    def load(self):
        from resident_retrieval import ResidentRetriever
        self.engine = ResidentRetriever("/index/" + self.fingerprint)

    @modal.method(is_generator=True)
    def profile(self, question, trials: int, warmup: bool):
        import gc
        import torch

        cases = [(n, b) for n in (20, 50) for b in (1, 2, 4)]
        failed = set()
        for trial in range(-1 if warmup else 0, trials):
            # Rotate execution order to reduce a fixed warm/cold ordering advantage.
            order = cases[trial % len(cases):] + cases[:trial % len(cases)]
            for depth, batch in order:
                if (depth, batch) in failed:
                    continue
                try:
                    report = self.engine.query(question, rerank_top_n=depth, rerank_batch_size=batch)
                    report.update(status="ok", trial=trial, warmup=trial == -1)
                    yield report
                except torch.cuda.OutOfMemoryError:
                    failed.add((depth, batch))
                    gc.collect()
                    torch.cuda.empty_cache()
                    yield {"status": "oom", "rerank_top_n": depth, "rerank_batch_size": batch,
                           "trial": trial, "warmup": trial == -1,
                           "note": "No silent batch-size fallback; this case is skipped for the rest of this query."}


@app.local_entrypoint()
def main(trials: int = 3):
    from datetime import datetime, timezone
    from scripts.benchmark_evie import ROOT, dev_inputs, RESULTS
    from scripts.rerank_evie import select_query_ids, model_config, sha
    from scripts.rerank_batch_benchmark import save_summary, CASES

    if not 1 <= trials <= 3:
        raise ValueError("This bounded pilot permits 1–3 trials on three fixed Dev questions")
    queries, judgments, split_hash = dev_inputs()
    ids = select_query_ids(list(queries.query_id))
    texts = dict(zip(queries.query_id, queries['query']))
    saved = {r['query_id']: r for r in map(json.loads, (RESULTS / 'rankings.jsonl').read_text().splitlines())}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / f'data/results/rerank-batching/{stamp}'
    output.mkdir(parents=True)
    manifest = {"query_ids": ids, "selection": "Existing deterministic 3-query Dev pilot; includes inspected query 0; no qrels-based selection",
                "trials_per_query_case": trials, "cases": CASES, "split_sha256": split_hash,
                "source_rankings_sha256": sha((RESULTS / 'rankings.jsonl').read_bytes()),
                "model": model_config('8b'), "render_dpi": 144, "max_pixels": 1310720,
                "max_length": 8192, "precision": "EVIE FP16, MaxSim FP32 without TF32, reranker BF16",
                "source_sha256": {p: sha((Path(__file__).parent / p).read_bytes()) for p in
                    ['resident_retrieval.py', 'rerank_batching.py', 'modal_batch_rerank.py']}}
    (output / 'inputs.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Pilot Dev IDs: {ids}; cases: {CASES}; trials: {trials}. Output: {output}', flush=True)
    fingerprint = upload_index()
    worker = BatchTrial(fingerprint=fingerprint)
    records = []
    # Labels stay local and are consulted only after predictions are received.
    grades = {int(qid): dict(zip(group.corpus_id, group.score)) for qid, group in judgments.groupby('query_id')}
    for i, qid in enumerate(ids):
        expected = [p['corpus_id'] for p in saved[qid]['results']]
        started = perf_counter()
        for report in worker.profile.remote_gen(texts[qid], trials, i == 0):
            report['query_id'] = qid
            # Streaming time between events includes RPC, output serialization and local receiver overhead.
            report['client_stream_gap_seconds'] = perf_counter() - started
            started = perf_counter()
            if report['status'] == 'ok':
                report['initial_top50_matches_saved'] = [p['corpus_id'] for p in report['initial_top50']] == expected
            label = 'warmup' if report['warmup'] else f"trial{report['trial'] + 1}"
            name = f"q{qid}_top{report['rerank_top_n']}_batch{report['rerank_batch_size']}_{label}.json"
            (output / name).write_text(json.dumps(report, indent=2) + '\n')
            if not report['warmup'] or report['status'] != 'ok':
                records.append(report)
            print(f"q{qid} top{report['rerank_top_n']} batch{report['rerank_batch_size']} {label}: "
                  f"{report['status']} rerank={report.get('rerank_seconds', 0):.3f}s "
                  f"backend={report.get('total_seconds', 0):.3f}s "
                  f"peak={report.get('peak_cuda_allocated_gib', 0):.2f}GiB", flush=True)
            save_summary(output, records, grades)
    print((output / 'report.md').read_text(), flush=True)
    print('Saved:', output, flush=True)
