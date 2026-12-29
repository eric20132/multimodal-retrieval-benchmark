"""JEV option alignment, normalized probabilities and head-only ranking safety."""

import unittest

from scripts.jev_int4 import LABELS, decision_payload, probabilities, reorder


class JevInt4Tests(unittest.TestCase):
    def test_one_question_has_16_native_options_with_stable_labels(self):
        state = ['question', *({'image': f'fixture-{i}'} for i in range(16))]
        options = [f'Page {label}' for label in LABELS]
        payload = decision_payload(state, 'Which page?', options)
        self.assertEqual(payload['state'], state)
        self.assertEqual(list(payload['questions']), ['decision'])
        self.assertEqual(list(payload['questions']['decision']['criteria']), list(LABELS))
        self.assertEqual(list(payload['questions']['decision']['criteria'].values()), options)
        with self.assertRaises(ValueError):
            decision_payload(state, 'Which page?', [str(i) for i in range(17)])

    def test_probability_order_uses_labels_not_json_field_order(self):
        response = {'answers': {'decision': {'choice': 'A', 'probabilities': {'B': 0.1, 'A': 0.9}}}}
        self.assertEqual(probabilities(response, 2), [0.9, 0.1])

    def test_invalid_distributions_or_choices_are_rejected(self):
        for values, choice in [({'A': 0.8, 'B': 0.8}, 'A'),
                               ({'A': float('nan'), 'B': 0.5}, 'B'),
                               ({'A': 0.8, 'B': 0.2}, 'B'),
                               ({'A': True, 'B': 0}, 'A'),
                               ({'A': 1.0, 'C': 0.0}, 'A')]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                probabilities({'answers': {'decision': {'probabilities': values, 'choice': choice}}}, 2)

    def test_ranking_preserves_candidate_set_tail_and_stable_ties(self):
        original = [{'rank': i + 1, 'corpus_id': i, 'score': 50 - i} for i in range(50)]
        values = [0.01] * 15 + [0.85]
        ranked = reorder(original, values)
        self.assertEqual([p['corpus_id'] for p in ranked[:3]], [15, 0, 1])
        self.assertEqual([p['corpus_id'] for p in ranked[16:]], list(range(16, 50)))
        self.assertEqual({p['corpus_id'] for p in ranked}, set(range(50)))
        self.assertEqual(ranked[0]['evie_rank'], 16)

    def test_matched_qwen_baseline_does_not_promote_outside_first16(self):
        from scripts.modal_jev_evaluate import qwen_matched_head

        original = [{'rank': i + 1, 'corpus_id': i} for i in range(50)]
        scored = [{'corpus_id': i, 'reranker_logit': float(i)} for i in range(20)]
        result = qwen_matched_head(original, scored)
        self.assertEqual(result[:3], [15, 14, 13])
        self.assertEqual(result[16:], list(range(16, 50)))


if __name__ == '__main__':
    unittest.main()
