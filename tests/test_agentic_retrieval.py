"""Test candidate provenance, tool budgets, transport and label-free selection."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.agentic_retrieval import Episode, finalize, rrf_order, select_queries, select_worst_queries
from scripts.glimmer_agent_runtime import bounded_request
from scripts.glimmer_responses import flatten_request, restore_namespace
from scripts.evie_mcp import configured_tools


class AgenticTests(unittest.TestCase):
    def test_top10_is_enforced_for_every_search_and_exposed_to_model(self):
        calls = []

        def search(query, k):
            calls.append((query, k))
            return {'reranker_loaded': False, 'results': [{'corpus_id': i} for i in range(k)]}

        with tempfile.TemporaryDirectory() as temp:
            episode = Episode('original', search, None, Path(temp), search_top_k=10)
            episode.call('search', {'query': 'original'})
            for k in [50, 5, True]:
                with self.assertRaises(ValueError):
                    episode.call('search', {'query': 'rewrite', 'k': k})
            episode.call('search', {'query': 'rewrite', 'k': 10})
            self.assertEqual(calls, [('original', 10), ('rewrite', 10)])
        self.assertEqual(configured_tools(10)[0]['inputSchema']['properties']['k']['enum'], [10])
        self.assertEqual(configured_tools(50)[0]['inputSchema']['properties']['k']['enum'], [50])

    def test_worst_selection_uses_metric_then_numeric_id(self):
        scores = {'20': {'ndcg_cut_10': 0}, '5': {'ndcg_cut_10': 0},
                  '2': {'ndcg_cut_10': 0.1}, '8': {'ndcg_cut_10': 0.05}}
        self.assertEqual(select_worst_queries(scores, 3), [5, 20, 8])
        self.assertEqual(select_worst_queries(dict(reversed(list(scores.items()))), 3), [5, 20, 8])
        with self.assertRaises(ValueError):
            select_worst_queries({'1': {'ndcg_cut_10': float('nan')}}, 1)

    def test_glimmer_namespace_adapter_preserves_function_identity_and_images(self):
        body = {'tools': [{'type': 'namespace', 'name': 'mcp__evie', 'tools': [
            {'type': 'function', 'name': name} for name in ['search', 'get_page']]},
            {'type': 'function', 'name': 'read_mcp_resource'}],
            'input': [{'type': 'function_call', 'namespace': 'mcp__evie', 'name': 'get_page',
                       'call_id': 'call1', 'arguments': '{"corpus_id": 4}'},
                      {'type': 'function_call_output', 'call_id': 'call1',
                       'output': [{'type': 'input_image', 'image_url': 'data:image/png;base64,AAA'}]}]}
        converted = flatten_request(body)
        self.assertEqual([t['name'] for t in converted['tools']], ['search', 'get_page'])
        self.assertEqual(restore_namespace(converted['input'][0]), body['input'][0])
        self.assertEqual(converted['input'][1], body['input'][1])
        self.assertEqual(body['input'][0]['namespace'], 'mcp__evie')

    def test_glimmer_preserves_tool_history_and_images_without_provider_fallback(self):
        original = {'model': 'other', 'input': [{'type': 'function_call_output',
            'call_id': 'tool1', 'output': [{'type': 'input_image', 'image_url': 'data:image/png;base64,AAA'}]}],
            'tools': [{'type': 'function', 'name': 'search'}]}
        result = bounded_request(original)
        self.assertEqual(result['model'], 'glimmer-pilot')
        self.assertEqual(result['input'], original['input'])
        self.assertEqual(result['tools'], original['tools'])
        self.assertEqual(original['model'], 'other')
        self.assertEqual(result['max_output_tokens'], 2048)
        with self.assertRaises(ValueError):
            bounded_request({'previous_response_id': 'hidden-server-history'})

    def test_selection_is_order_independent_and_dev_only(self):
        ids = list(range(226))
        selected = select_queries(ids)
        self.assertEqual(selected, select_queries(list(reversed(ids))))
        self.assertEqual(len(set(selected)), 10)
        self.assertTrue(set(selected) <= set(ids))

    def test_fusion_keeps_agent_order_and_only_fills_retrieved_ids(self):
        searches = [{'results': [{'corpus_id': cid} for cid in ids]}
                    for ids in [[1, 2, 3], [2, 4, 1]]]
        self.assertEqual(rrf_order(searches), [2, 1, 4, 3])
        self.assertEqual(finalize([3], searches), [3, 2, 1, 4])
        for invalid in [[99], [1, 1], [True], ['1']]:
            with self.assertRaises(ValueError):
                finalize(invalid, searches)

    def test_tools_enforce_first_search_candidate_access_and_budgets(self):
        calls = []

        def search(query, k):
            calls.append(query)
            return {'reranker_loaded': False, 'results': [{'corpus_id': i} for i in range(k)]}

        def page(cid):
            return {'data': base64.b64encode(b'image').decode(), 'file_name': 'x.pdf', 'page_number_in_doc': cid}

        with tempfile.TemporaryDirectory() as temp:
            episode = Episode('original', search, page, Path(temp))
            with self.assertRaises(ValueError):
                episode.call('search', {'query': 'rewrite'})
            episode.call('search', {'query': 'original'})
            with self.assertRaises(ValueError):
                episode.call('get_page', {'corpus_id': 999})
            for cid in range(20):
                episode.call('get_page', {'corpus_id': cid})
            episode.call('get_page', {'corpus_id': 0})
            with self.assertRaises(ValueError):
                episode.call('get_page', {'corpus_id': 20})
            for query in ['rewrite one', 'rewrite two', 'rewrite three']:
                episode.call('search', {'query': query})
            with self.assertRaises(ValueError):
                episode.call('search', {'query': 'too many'})
            self.assertEqual(len(calls), 4)
            self.assertNotIn('qrels', json.loads(Path(temp, 'tools.json').read_text()))

    def test_mcp_stdio_initialize_and_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            connection = Path(temp, 'connection.json')
            connection.write_text(json.dumps({'endpoint': 'http://127.0.0.1:1/', 'token': 'test'}))
            messages = [{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2024-11-05'}},
                        {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
                        {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}]
            result = subprocess.run([sys.executable, 'scripts/evie_mcp.py', '--connection', str(connection)],
                input='\n'.join(map(json.dumps, messages)) + '\n', text=True, capture_output=True, check=True)
            rows = list(map(json.loads, result.stdout.splitlines()))
            self.assertEqual(len(rows), 2)
            self.assertEqual([t['name'] for t in rows[1]['result']['tools']], ['search', 'get_page'])


if __name__ == '__main__':
    unittest.main()
