"""Verify independent-pair batching, padding safety and fair pilot aggregation."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts import rerank_batching as batching
from scripts.rerank_batch_benchmark import summarize


class Inputs(dict):
    def to(self, device):
        return self


class BatchRerankerTests(unittest.TestCase):
    def test_tokenizer_preserves_lengths_and_rejects_right_padding(self):
        ranker = Mock()
        ranker.processor.tokenizer.padding_side = "left"
        ranker.processor.return_value = Inputs(input_ids=torch.tensor([[0, 1, 2], [1, 2, 3]]),
                                              attention_mask=torch.tensor([[0, 1, 1], [1, 1, 1]]))
        vision = Mock(return_value=([object(), object()], None, {}))
        with patch.dict('sys.modules', {'qwen_vl_utils': SimpleNamespace(process_vision_info=vision)}):
            _, lengths = batching.tokenize_batch(ranker, ['one', 'two'])
            self.assertEqual(lengths, [2, 3])
            self.assertFalse(ranker.processor.call_args.kwargs['truncation'])
            ranker.processor.return_value['attention_mask'] = torch.tensor([[1, 1, 0], [1, 1, 1]])
            with self.assertRaisesRegex(ValueError, 'lengths/masks'):
                batching.tokenize_batch(ranker, ['one', 'two'])
            ranker.processor.tokenizer.padding_side = 'right'
            with self.assertRaisesRegex(ValueError, 'Left padding'):
                batching.tokenize_batch(ranker, ['one', 'two'])

    def test_forward_is_truly_batched_and_tail_order_is_preserved(self):
        ranker = Mock()
        ranker.format_mm_instruction.side_effect = lambda q, a, b, c, image, d, **kwargs: image

        def tokenize(_, pairs):
            return Inputs(input_ids=torch.tensor([[p, p + 1] for p in pairs])), [2] * len(pairs)

        ranker.model.side_effect = lambda input_ids, **kwargs: SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))
        ranker.score_linear.side_effect = lambda hidden: hidden
        with patch.object(batching, 'tokenize_batch', side_effect=tokenize):
            values, lengths = batching.score_images(ranker, 'question', list(range(5)), 2, 'cpu')
        self.assertEqual(values, [1, 2, 3, 4, 5])
        self.assertEqual(lengths, [2] * 5)
        self.assertEqual(ranker.model.call_count, 3)
        self.assertEqual([c.kwargs['input_ids'].shape[0] for c in ranker.model.call_args_list], [2, 2, 1])

    def test_oversized_inputs_and_image_loss_fail_instead_of_truncating(self):
        ranker = Mock()
        ranker.processor.tokenizer.padding_side = 'left'
        ranker.processor.return_value = Inputs(attention_mask=torch.ones((2, batching.MAX_LENGTH + 1), dtype=torch.long))
        vision = Mock(return_value=([object(), object()], None, {}))
        with patch.dict('sys.modules', {'qwen_vl_utils': SimpleNamespace(process_vision_info=vision)}):
            with self.assertRaisesRegex(ValueError, 'truncation is disabled'):
                batching.tokenize_batch(ranker, ['one', 'two'])
            vision.return_value = ([object()], None, {})
            with self.assertRaisesRegex(ValueError, 'one decoded image'):
                batching.tokenize_batch(ranker, ['one', 'two'])

    def test_repeated_trials_are_not_counted_as_extra_quality_queries(self):
        pages = [{'corpus_id': i, 'reranker_logit': float(50 - i)} for i in range(50)]
        row = {'status': 'ok', 'rerank_top_n': 50, 'rerank_batch_size': 1, 'query_id': 0,
               'final_top50': pages, 'initial_top50': pages, 'reranker_input_tokens': [10] * 50,
               'rerank_seconds': 4, 'total_seconds': 7, 'client_stream_gap_seconds': 7,
               'peak_cuda_allocated_gib': 30}
        report = summarize([row, {**row, 'rerank_seconds': 6}], {0: {0: 2}})
        group = report['groups']['top50_batch1']
        self.assertEqual(group['query_count'], 1)
        self.assertEqual(group['measured_calls'], 2)
        self.assertEqual(group['mean_query_median_rerank_seconds'], 5)
        self.assertEqual(group['metrics_at_10']['recall'], 1)


if __name__ == '__main__':
    unittest.main()
