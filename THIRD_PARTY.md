# Third-party references and license boundaries

This repository depends on third-party datasets, models and software. Their
licenses and access conditions apply independently; consult the pinned upstream
revisions before reuse or deployment. No weights or PDF/page content are bundled.

The [MIT License](LICENSE) covers this project's original code and documentation;
it does not replace upstream licenses. Dataset attribution, applicable license
links and processing changes are documented in
[DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md). Scholarly references are in
[CITATIONS.bib](CITATIONS.bib).

ViDoRe-generated annotations, queries, qrels and related metadata use CC BY 4.0.
Original source documents and parsed Markdown instead retain their publishers'
terms; consult each document's `documents_metadata["license"]` entry. Other
dependencies and model assets must be used under their own upstream terms;
their inclusion in this reference table does not grant additional permissions.

| Resource | Upstream |
|---|---|
| ViDoRe v3 Industrial dataset | https://huggingface.co/datasets/vidore/vidore_v3_industrial |
| ViDoRe evaluator | https://github.com/illuin-tech/vidore-benchmark |
| EVIE implementation and models | https://github.com/Tencent/EVIE |
| BGE-M3 | https://huggingface.co/BAAI/bge-m3 |
| ColPali / ColQwen tooling | https://github.com/illuin-tech/colpali |
| Qwen3-VL-Reranker-8B | https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B |
| Qwen3-VL-Reranker-2B | https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B |
| JEV / AutoTrust decision model | https://huggingface.co/autotrust/AutoTrust-Decider-Pro-Vision-27B |
| Atlas3D JEV Q4 GGUF conversion and runtime patch | https://huggingface.co/Atlas3D/JEV-27B-VL-GGUF |
| llama.cpp runtime | https://github.com/ggml-org/llama.cpp |
| VisAgentRet (agentic retrieval design reference) | https://github.com/Ryenhails/visagentret |
| Codex CLI harness | https://github.com/openai/codex |
| Muse Glimmer Q4 model and vision projector | https://huggingface.co/meta-models/Muse-Glimmer-30B-GGUF |
| Modal | https://modal.com/ |
| Gradio (optional demo UI; Apache-2.0) | https://github.com/gradio-app/gradio |

Model revisions and runtime settings for the selected pipeline are recorded in
`reports/official/frozen_protocol.json`. The evaluator adapter downloads pinned
upstream source at runtime, verifies its checksum and executes it without edits.
That download is not included in the repository.
