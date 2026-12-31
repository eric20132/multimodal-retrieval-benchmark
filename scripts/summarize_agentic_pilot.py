"""Summarize saved agentic predictions and official metrics without model calls."""

import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(folder):
    protocol = json.loads((folder / 'protocol.json').read_text())
    official = json.loads((folder / 'official_results.json').read_text())
    ids = protocol['query_ids']
    rows, all_queries = [], []
    for qid in ids:
        directory = folder / f'query_{qid}'
        prediction = json.loads((directory / 'prediction.json').read_text())
        tools = json.loads((directory / 'tools.json').read_text())
        codex = json.loads((directory / 'codex.json').read_text())
        evie = official['methods']['evie']['per_query'][str(qid)]
        agent = official['methods']['agentic_evie']['per_query'][str(qid)]
        union = {r['corpus_id'] for search in tools['searches'] for r in search['results']}
        original = set(prediction['baseline_ranking'])
        rows.append({'query_id': qid, 'evie_ndcg10': evie['ndcg_cut_10'],
                     'agent_ndcg10': agent['ndcg_cut_10'],
                     'delta_ndcg10': agent['ndcg_cut_10'] - evie['ndcg_cut_10'],
                     'evie_recall10': evie['recall_10'], 'agent_recall10': agent['recall_10'],
                     'searches': prediction['search_count'], 'opened_pages': prediction['opened_page_count'],
                     'candidate_union_size': len(union),
                     'final_pages_outside_original_topk': sum(cid not in original for cid in prediction['ranking']),
                     'episode_wall_seconds': prediction['seconds'], 'usage': prediction['usage'],
                     'agent_selected_count': len(prediction['selected_ids']),
                     'rrf_fill_count': len(prediction['ranking']) - len(prediction['selected_ids']),
                     'provider': codex.get('provider'),
                     'native_model_request_count': len(codex.get('model_requests', [])),
                     'native_model_request_statuses': [m.get('status') for m in codex.get('model_requests', [])],
                     'tool_errors': sum('error' in event for event in tools['events']),
                     'evie_compute_seconds': sum(s['seconds'] for s in tools['searches']),
                     'codex_version': codex['codex_version']})
        all_queries.append(tools)
    root = Path(__file__).resolve().parents[1]
    published = {str(r['query_id']): list(map(int, r['corpus_ids'])) for r in map(json.loads,
        (root / 'reports/official/rankings/evie-4.5b.jsonl').read_text().splitlines())}
    matches = {str(qid): json.loads((folder / f'query_{qid}/prediction.json').read_text())['baseline_ranking']
               == published[str(qid)][:protocol['search_top_k']] for qid in ids}
    metrics = {name: {key: values['aggregate']['overall'][key]
        for key in ['ndcg_cut_10', 'recall_10', 'P_10', 'recip_rank']}
        for name, values in official['methods'].items()}
    payload = json.loads((folder / 'official_payload.json').read_text())
    for row, tools in zip(rows, all_queries, strict=True):
        relevant = {int(cid) for cid, grade in payload['qrels'][str(row['query_id'])].items() if grade > 0}
        original = {p['corpus_id'] for p in tools['searches'][0]['results']}
        union = {p['corpus_id'] for s in tools['searches'] for p in s['results']}
        row['original_topk_candidate_recall'] = len(original & relevant) / len(relevant)
        row['search_union_candidate_recall'] = len(union & relevant) / len(relevant)
    result = {'scope': protocol.get('scope', f'Fixed {len(ids)}-question exploratory pilot; not the full-283 benchmark'),
        'query_count': len(ids), 'protocol': protocol, 'search_top_k': protocol['search_top_k'],
        'runtime': {'gpu': protocol.get('gpu', 'L40S'), 'cpu_cores': 4, 'host_memory_mib': 65536,
                    'evie_model': 'tencent/EVIE-4.5B',
                    'evie_revision': '498388f8f4c92af8d99fffeececd56c0a4c428d0',
                    'evie_source_commit': '70b8a2be14de7285970a05ac0f670f768abad966',
                    'precision': 'EVIE FP16; exact FP32 MaxSim, TF32 disabled',
                    'corpus_pages': 5244, 'index_placement': 'host RAM'},
        'official_evaluator_commit': official['official_evaluator_commit'],
        'official_source_sha256': official['official_source_sha256'],
        'metrics_at_10': metrics, 'per_query': rows, 'original_topk_matches_published': matches,
        'queries_with_hits_at10': {method: sum(values['recall_10'] > 0
            for values in report['per_query'].values()) for method, report in official['methods'].items()},
        'ndcg10_wins_ties_losses': {
            'wins': sum(r['delta_ndcg10'] > 1e-12 for r in rows),
            'ties': sum(abs(r['delta_ndcg10']) <= 1e-12 for r in rows),
            'losses': sum(r['delta_ndcg10'] < -1e-12 for r in rows)},
        'mean_episode_wall_seconds': mean(r['episode_wall_seconds'] for r in rows),
        'mean_searches': mean(r['searches'] for r in rows),
        'mean_opened_pages': mean(r['opened_pages'] for r in rows),
        'mean_original_topk_candidate_recall': mean(r['original_topk_candidate_recall'] for r in rows),
        'mean_search_union_candidate_recall': mean(r['search_union_candidate_recall'] for r in rows),
        'notes': ['No Qwen or JEV reranker loaded or called.',
            'Agent model differs from VisAgentRet GLM; this is an inspired implementation, not an exact reproduction.',
            'Official scoring uses supplied top10 runs, so recip_rank here is MRR@10, not the published top50 MRR.',
            'No raw reasoning is persisted; local logs contain tools, usage, selected IDs and predictions only.',
            ('Episode wall time includes CLI startup, model calls and tool RPCs; worker initialization is excluded, but no inference warmup is excluded.'
             if protocol.get('worker_initialization_excluded') else
             'Episode wall time includes CLI startup, model calls, tool RPCs and any first-worker initialization.'),
            'GPU remains allocated while the hosted agent decides; runtime is not equivalent to GPU compute time.',
            ('Questions were selected using published reference-based EVIE scores. This diagnostic sample has selection bias and cannot estimate overall benchmark improvement.'
             if protocol.get('selection_mode') == 'worst-evie-ndcg10' else
             'Dev questions have been used for development. No heldout generalization claim.')]}
    (folder / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Agentic EVIE pilot', '', f"Questions: {len(ids)}. No reranker.", '',
             '| Method | nDCG@10 | Recall@10 | MRR@10 |', '|---|---:|---:|---:|']
    for name, values in metrics.items():
        lines.append(f"| {name} | {values['ndcg_cut_10']:.4f} | {values['recall_10']:.4f} | {values['recip_rank']:.4f} |")
    lines.extend(['', '| Query ID | EVIE nDCG@10 | Agent nDCG@10 | Delta | Searches | Pages opened |',
                  '|---:|---:|---:|---:|---:|---:|'])
    for r in rows:
        lines.append(f"| {r['query_id']} | {r['evie_ndcg10']:.4f} | {r['agent_ndcg10']:.4f} | {r['delta_ndcg10']:+.4f} | {r['searches']} | {r['opened_pages']} |")
    lines.extend(['', *['- ' + note for note in result['notes']]])
    (folder / 'report.md').write_text('\n'.join(lines) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = summarize(args.output)
    print(json.dumps(result['metrics_at_10'], indent=2))
