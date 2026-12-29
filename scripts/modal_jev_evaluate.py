"""Recompute saved JEV pilot metrics on a separate Modal CPU worker."""

import json
from pathlib import Path

import modal

app = modal.App('multimodal-rag-jev-cpu-evaluation')
source = Path(__file__).parent
image = (modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('pandas==3.1.2')
    .add_local_file(source / 'evaluate_retrieval.py', '/root/evaluate_retrieval.py'))


def qwen_matched_head(original, scored, depth=16):
    """Use existing Qwen logits to compare the same first-16 candidate pool."""
    import math
    scores = {p['corpus_id']: p['reranker_logit'] for p in scored if p.get('reranker_logit') is not None}
    if any(p['corpus_id'] not in scores or not math.isfinite(scores[p['corpus_id']]) for p in original[:depth]):
        raise ValueError('Missing cached Qwen head logits')
    head = sorted(original[:depth], key=lambda p: (-scores[p['corpus_id']], p['rank']))
    return [p['corpus_id'] for p in head + original[depth:]]


@app.function(image=image, cpu=1, memory=2048, timeout=120, max_containers=1,
              single_use_containers=True, serialized=True, include_source=False)
def evaluate(payload):
    from statistics import mean
    from evaluate_retrieval import score_ranking

    rows = []
    for query in payload['queries']:
        qid = query['query_id']
        grades = {int(cid): int(grade) for cid, grade in query['qrels'].items()}
        expected = set(query['rankings']['evie'])
        for method, ids in query['rankings'].items():
            if len(ids) != 50 or set(ids) != expected:
                raise ValueError('Candidate pool differs from EVIE top50')
            for k in [5, 10, 20, 50]:
                rows.append({'query_id': qid, 'method': method, **score_ranking(ids, grades, k)})
    methods = list(payload['queries'][0]['rankings'])
    metrics = {method: {str(k): {key: mean(r[key] for r in rows if r['method'] == method and r['k'] == k)
                                for key in ['recall', 'ndcg', 'reciprocal_rank', 'precision']}
                        for k in [5, 10, 20, 50]} for method in methods}
    return {'scope': 'Three fixed Dev questions; saved predictions evaluated on a separate Modal CPU worker',
            'query_ids': [q['query_id'] for q in payload['queries']],
            'metrics_at_k': metrics, 'per_query_metrics': rows,
            'conventions': 'Linear relevance gain, log2 discount, positive grade >0, unjudged=0; reciprocal_rank is cut at K',
            'note': 'Labels are provided only to this CPU evaluation worker, never to the GPU decision model.'}


@app.local_entrypoint()
def main(output: str):
    import math
    from scripts.benchmark_evie import ROOT, RESULTS, dev_inputs

    folder = Path(output).resolve()
    summary = json.loads((folder / 'summary.json').read_text())
    predictions = {r['query_id']: r for r in json.loads((folder / 'rankings.json').read_text())}
    evie = {r['query_id']: r for r in map(json.loads, (RESULTS / 'rankings.jsonl').read_text().splitlines())}
    qwen = {r['query_id']: r for r in map(json.loads, (ROOT / 'data/results/evie-qwen3-vl-reranker-8b/dev/rankings.jsonl').read_text().splitlines())}
    _, judgments, _ = dev_inputs()
    grades = {int(qid): {int(cid): int(g) for cid, g in zip(group.corpus_id, group.score)}
              for qid, group in judgments.groupby('query_id')}
    queries = []
    for qid in summary['query_ids']:
        original = evie[qid]['results']
        queries.append({'query_id': qid, 'qrels': grades[qid], 'rankings': {
            'evie': [p['corpus_id'] for p in original],
            'qwen8b_top20': [p['corpus_id'] for p in qwen[qid]['results']],
            'qwen8b_top16_matched_candidates': qwen_matched_head(original, qwen[qid]['results']),
            'jev_q4_top16': [p['corpus_id'] for p in predictions[qid]['results']]}})
    report = evaluate.remote({'queries': queries})
    for method, metrics in summary['metrics_at_10'].items():
        for name, value in metrics.items():
            if not math.isclose(report['metrics_at_k'][method]['10'][name], value, abs_tol=1e-12, rel_tol=0):
                raise ValueError('Independent Modal CPU evaluation differs from local cross-check')
    (folder / 'modal_cpu_evaluation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({method: values['10'] for method, values in report['metrics_at_k'].items()}, indent=2))
    print('Independent Modal CPU evaluation matched the local cross-check; saved:', folder)
