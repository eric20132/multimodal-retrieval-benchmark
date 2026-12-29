# JEV Q4 visual reranking pilot on Modal

This experiment uses `Atlas3D/JEV-27B-VL-GGUF` Q4_K_M with the BF16 vision
projector. It reuses this project's EVIE rankings and reranks their first 16
pages jointly in one native JEV choice decision. Original ranks 17–50 remain
unchanged. It does not regenerate embeddings or generate prose answers.

## Model and runtime

- Model repository: [Atlas3D/JEV-27B-VL-GGUF](https://huggingface.co/Atlas3D/JEV-27B-VL-GGUF).
- Pinned revision: `7e54358bff6e3d3a71a2b69d56b842bdcd87acf3`.
- Weights: `JEV-27B-VL-Q4_K_M.gguf`; projector: `mmproj-BF16.gguf`.
- Runtime: llama.cpp commit `bed0a856606ee4a24a164066f73d2379447033f5`, with the
  repository's SHA-256-verified `llama.cpp-jev.patch`.
- Endpoint: localhost `/v1/systemone`, with the native decision head,
  bias and temperature readout. No free-text ranking generation is used.
- Additional engine change: raise `DECISION_MAX_IMAGES` from 8 to 16 to accept
  the native 16-option page comparison. The scoring formula is unchanged.
- Build without embedded web UI or prebuilt UI assets, to avoid downloading
  incompatible current UI bundles into the pinned older server.
- One L40S, four CPU cores and 32 GiB host RAM; 32,768-token server context.
  Only JEV is loaded on the GPU; existing EVIE results are replayed.

Both GGUF files are downloaded on a CPU worker into a persistent Modal Volume
and checked against pinned SHA-256 hashes. A pair of synthetic red/blue image
probes must return the corresponding different choices before document ranking
is allowed. This tests image-dependent decisions, not BF16 parity or document
reading accuracy.

## Run

The pilot requires the existing complete EVIE rankings, dataset metadata and
cloud PDF/index Volume from this project's earlier experiments. Configure Modal
credentials first; this command uses billable compute resources.

```bash
uv run modal run scripts/modal_jev_int4.py --trials 3
```

It uses the same deterministic three Dev IDs as the earlier reranker pilot,
chosen without relevance labels. The worker renders the existing EVIE top-16
PDF pages on Modal, thumbnails them to a maximum side of 896 pixels and encodes
them as JPEG quality 85. One choice request contains the original question,
labelled page images/document names and 16 page options. Native labels A–P also
serve as response keys, keeping option alignment independent of JSON key order.

Relevance labels are withheld from the GPU model. An initial document
request is warmup; three subsequent calls per question measure decision,
rendering, backend and client RPC times. Quality uses the first measured run
per question, without treating repeated trials as additional questions.

Outputs are saved under `data/results/jev-int4/pilot_3_top16/<UTC timestamp>/`:
input provenance, file checksums, image probes, warmup, each trial, predictions
and metric summaries. The App ends after the local entrypoint completes and
terminates its server. The model Volume persists for reuse.

After the GPU pilot finishes, independently recompute the metrics on a Modal
CPU worker, including a matched top-16 Qwen baseline from its existing logits:

```bash
uv run modal run scripts/modal_jev_evaluate.py --output data/results/jev-int4/pilot_3_top16/<UTC-timestamp>
```

This separate CPU worker receives labels only after all model predictions have
been saved. Its metrics are cross-checked against the local scoring result.

## Measured pilot results

Run timestamp: `20261229T031457814805Z`. Dev IDs: 0, 5, 1585. Both color probes
passed, and all nine measured document requests returned 16 normalized
probabilities. Each request reported zero output tokens and no truncation.

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| EVIE | 0.0319 | 0.0667 | 0.0370 |
| Qwen3-VL-Reranker-8B, top 20 | 0.1515 | 0.2778 | 0.1444 |
| Qwen3-VL-Reranker-8B, matched top 16 | 0.1967 | 0.3889 | 0.1444 |
| JEV Q4, top 16 | 0.2418 | 0.4556 | 0.1513 |

The matched Qwen top-16 ranking uses existing logits for exactly the same first
16 EVIE candidates; it does not require new inference. JEV improves this small
sample, but these scores must not be compared with the full-283-query results
or used to claim a full-Dev improvement.

The mean of three query-level median decision times was **7.023 seconds**;
including rendering, the backend mean was **7.660 seconds**. These exclude
EVIE query encoding/search, startup, weight download, warmup and generation.
The native server emitted non-consecutive-position warnings during multi-image
processing; logs are retained in local trials. This run verifies image-dependent
decisions and valid rankings, not multimodal BF16 equivalence.

Independent Modal CPU scoring matched the local cross-check. The GPU App was
confirmed stopped with zero tasks. Sanitized metrics, source fingerprints,
usage and runtime caveats are included in
[`reports/dev/jev_int4_pilot.json`](../reports/dev/jev_int4_pilot.json).

## Interpretation

This is a third-party 4-bit conversion with a patched llama.cpp runtime, not
the published BF16 vLLM experiment. The quantizer's reference tests are mainly
text decisions and do not establish image-ranking equivalence. Report the exact
model revision, engine and quantization with results.

The existing Qwen baseline reranks 20 pages while this experiment reranks 16;
that comparison describes complete pipeline settings rather than isolating
model choice. Reported JEV backend timing excludes EVIE query encoding/search
and cannot be treated as a full online retrieval latency measurement. A
three-question pilot does not establish full-Dev gains or production P95.

The model/converted weights retain their upstream Apache-2.0 terms; the
downloaded llama.cpp patch retains its upstream notices. They are not bundled
in this repository. See [third-party references](../THIRD_PARTY.md).
