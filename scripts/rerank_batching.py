"""Bounded independent query-image batching; no truncation or listwise prompting."""

import torch

try:
    from .rerank_evie import INSTRUCTION, MAX_LENGTH, strict_tokenize
except ImportError:
    from rerank_evie import INSTRUCTION, MAX_LENGTH, strict_tokenize


def tokenize_batch(ranker, pairs):
    from qwen_vl_utils import process_vision_info

    if not pairs or len(pairs) > 8:
        raise ValueError("Expected 1–8 independent query-image pairs")
    if ranker.processor.tokenizer.padding_side != "left":
        raise ValueError("Left padding is required for last-token scoring")
    text = ranker.processor.apply_chat_template(pairs, tokenize=False, add_generation_prompt=True)
    images, videos, kwargs = process_vision_info(
        pairs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    if images is None or len(images) != len(pairs) or videos is not None:
        raise ValueError("Expected exactly one decoded image per pair and no videos")
    inputs = ranker.processor(text=text, images=images, videos=None, video_metadata=None,
                              truncation=False, padding=True, do_resize=False,
                              return_tensors="pt", **kwargs)
    mask = inputs["attention_mask"]
    lengths = mask.sum(dim=1).tolist()
    if (len(lengths) != len(pairs) or any(not 0 < n <= MAX_LENGTH for n in lengths)
            or not bool(mask[:, -1].all())
            or bool((mask[:, 1:] < mask[:, :-1]).any())):
        raise ValueError("Invalid left-padded input lengths/masks; truncation is disabled")
    return inputs, lengths


def score_images(ranker, question, images, batch_size=1, device="cuda"):
    """Return logits in image order, with at most batch_size images per forward."""
    if isinstance(batch_size, bool) or batch_size not in (1, 2, 4, 8):
        raise ValueError("batch_size must be 1, 2, 4 or 8")
    logits, lengths = [], []
    for start in range(0, len(images), batch_size):
        pairs = [ranker.format_mm_instruction(question, None, None, None, image, None,
                                             instruction=INSTRUCTION)
                 for image in images[start:start + batch_size]]
        # Keep the established single-pair path as the numerical reference.
        if batch_size == 1:
            inputs, length = strict_tokenize(ranker, pairs)
            token_lengths = [length]
        else:
            inputs, token_lengths = tokenize_batch(ranker, pairs)
        inputs = inputs.to(device)
        ranker.model.rope_deltas = None
        with torch.inference_mode():
            hidden = ranker.model(**inputs, use_cache=False).last_hidden_state[:, -1]
            margins = ranker.score_linear(hidden).float().reshape(-1)
            if margins.numel() != len(pairs) or not torch.isfinite(margins).all():
                raise ValueError("Invalid batched relevance logits")
            logits.extend(margins.cpu().tolist())
        lengths.extend(token_lengths)
    return logits, lengths
