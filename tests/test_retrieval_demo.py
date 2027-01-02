"""Verify saved provenance, page mapping and the opt-in live GPU boundary."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from scripts.retrieval_demo import DemoService, INDEX, ModalSearch, RANKINGS


class RetrievalDemoTests(unittest.TestCase):
    def fixture(self, root):
        service = DemoService(root)
        service.queries = {7: 'Which component isolates fuel?'}
        service.pages = {166: {'corpus_id': 166, 'file_name': 'manual.pdf',
            'doc_id': 'manual', 'page_number_in_doc': 0}}
        ranks = root / 'reports' / RANKINGS['evie']
        ranks.parent.mkdir(parents=True)
        raw = (json.dumps({'query_id': '7', 'corpus_ids': ['166']}) + '\n').encode()
        ranks.write_bytes(raw)
        (root / 'reports/manifest.json').write_text(json.dumps({'files': {
            RANKINGS['evie']: hashlib.sha256(raw).hexdigest()}}))
        return service

    def test_saved_results_match_question_and_do_not_invent_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = self.fixture(root)
            result = service.run(service.queries[7], 'evie', 1, '7')
            self.assertFalse(result['live'])
            self.assertEqual(result['rows'][0]['corpus_id'], 166)
            self.assertEqual(result['rows'][0]['page_number_in_doc'], 0)
            self.assertNotIn('score', result['rows'][0])
            self.assertEqual(result['missing_images'], 1)
            with self.assertRaisesRegex(ValueError, 'edited questions'):
                service.run('A different question', 'evie', 1, '7')
            with self.assertRaisesRegex(ValueError, 'Live search is disabled'):
                service.run('A new question', 'live', 1)

    def test_tampered_ranking_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = self.fixture(root)
            (root / 'reports' / RANKINGS['evie']).write_text('{}\n')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                service.run(service.queries[7], 'evie', 1, 7)

    def test_pdf_page_rendering_and_path_boundary(self):
        import pymupdf
        with tempfile.TemporaryDirectory() as temp:
            service = self.fixture(Path(temp))
            pdfs = service.data / 'pdfs'
            pdfs.mkdir(parents=True)
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((72, 72), 'Fuel isolation valve')
                pdf.save(pdfs / 'manual.pdf')
            result = service.run(service.queries[7], 'evie', 1, 7)
            png = Path(result['rows'][0]['image_path'])
            self.assertTrue(png.read_bytes().startswith(b'\x89PNG'))
            self.assertTrue(png.is_relative_to(service.cache))
            self.assertIsNone(service.render_page({'file_name': '../secret.pdf', 'page_number_in_doc': 0}))

    def test_live_boundary_accepts_new_queries_but_rejects_reranker_results(self):
        calls = []

        def live(question, k):
            calls.append((question, k))
            return {'results': [{'rank': 1, 'corpus_id': 166}], 'reranker_loaded': False,
                'encoding_seconds': .1, 'search_seconds': .2, 'seconds': .3}

        with tempfile.TemporaryDirectory() as temp:
            service = DemoService(Path(temp), live_search=live)
            result = service.run('A completely new question', 'live', 1)
            self.assertTrue(result['live'])
            self.assertEqual(calls, [('A completely new question', 1)])
            service.live_search = lambda *args: {'reranker_loaded': True}
            with self.assertRaisesRegex(ValueError, 'without a reranker'):
                service.run('Another question', 'live', 1)

    def test_modal_adapter_is_lazy_reuses_one_worker_and_closes(self):
        events = []

        class Context:
            def __enter__(self):
                events.append('enter')

            def __exit__(self, *args):
                events.append('exit')

        class Worker:
            def __init__(self, **kwargs):
                events.append(kwargs)
                self.search = SimpleNamespace(remote=lambda question, k: {'question': question, 'k': k})

        def options(**kwargs):
            events.append(kwargs)
            return Worker

        fake = SimpleNamespace(app=SimpleNamespace(run=Context),
            EvieTools=SimpleNamespace(with_options=options))
        with tempfile.TemporaryDirectory() as temp, patch.dict('sys.modules', {'scripts.modal_agentic_pilot': fake}):
            root = Path(temp)
            inputs = root / INDEX / 'inputs.json'
            inputs.parent.mkdir(parents=True)
            inputs.write_text('{}')
            adapter = ModalSearch(root)
            self.assertEqual(events, [])
            self.assertEqual(adapter('first', 10), {'question': 'first', 'k': 10})
            adapter('second', 5)
            self.assertEqual(events.count('enter'), 1)
            self.assertIn({'max_containers': 1, 'scaledown_window': 30}, events)
            adapter.close()
            adapter.close()
            self.assertEqual(events.count('exit'), 1)


@unittest.skipUnless(importlib.util.find_spec('gradio'), 'Install the optional demo extra for UI callback tests')
class ConversationTests(unittest.TestCase):
    def setUp(self):
        from scripts.gradio_demo import build_demo
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        service = DemoService(Path(directory.name))
        service.queries = {7: 'Which valve isolates fuel?', 8: 'Where are the revision markings?'}
        service.rankings = lambda method: {7: [166], 8: [208]}
        self.functions = {f.fn.__name__: f.fn for f in build_demo(service).fns.values() if f.fn is not None}

    def turn(self, question, qid, history, turns):
        return list(self.functions['search'](question, 'evie', 1, qid, history, turns))[-1]

    def test_two_turns_preserve_history_and_separate_evidence(self):
        welcome = self.functions['reset']()[7]
        first = self.turn('Which valve isolates fuel?', '7', welcome, [])
        second = self.turn('Where are the revision markings?', '8', first[7], first[8])
        self.assertEqual(len(first[7]), 3)
        self.assertEqual(len(second[7]), 5)
        self.assertEqual(len(first[8]), 1)
        self.assertEqual(len(second[8]), 2)
        self.assertEqual(second[8][0]['result']['rows'][0]['corpus_id'], 166)
        self.assertEqual(second[8][1]['result']['rows'][0]['corpus_id'], 208)
        self.assertIn('not a generated answer', second[7][-1]['content'])
        self.assertEqual(second[-1], '')

    def test_invalid_turn_clears_active_evidence_and_reset_clears_conversation(self):
        first = self.turn('Which valve isolates fuel?', '7', self.functions['reset']()[7], [])
        invalid = self.turn('An edited question', '7', first[7], first[8])
        self.assertIn('edited questions', invalid[7][-1]['content'])
        self.assertEqual(invalid[6], [])
        self.assertEqual(len(invalid[8]), 1)
        reset = self.functions['reset']()
        self.assertEqual(len(reset[7]), 1)
        self.assertEqual(reset[8], [])
        self.assertEqual(reset[6], [])


if __name__ == '__main__':
    unittest.main()
