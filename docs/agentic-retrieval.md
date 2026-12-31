# Codex CLI agentic EVIE retrieval pilot

This experiment follows the tool-loop structure of
[VisAgentRet](https://github.com/Ryenhails/visagentret): search page images,
inspect selected pages, reformulate the query when useful, and return page IDs.
It is an inspired implementation, not a reproduction of its GLM-5.3-Flash run.
The decision model is explicitly selected through the installed Codex CLI.

No Qwen or JEV reranker is loaded. The existing pinned EVIE-4.5B page index is
unchanged. Only original or reformulated question embeddings are computed.

## Components

- `scripts/modal_agentic_pilot.py`: keeps EVIE and the complete host-RAM index
  resident on one Modal L40S. It exposes fresh full-corpus search and PDF page
  rendering methods. Only the EVIE/index Volumes are mounted.
- `scripts/resident_retrieval.py`: `load_reranker=False` skips all reranker
  imports and weights; `search()` performs EVIE encoding and exact FP32 MaxSim.
  Existing callers retain the default EVIE plus Qwen behavior.
- `scripts/evie_mcp.py`: standard-library MCP stdio server exposing only
  `search(query, k)` and `get_page(corpus_id)` through a token-protected loopback
  bridge. It does not expose a public HTTP endpoint.
- `scripts/agentic_retrieval.py`: enforces per-episode candidate provenance,
  tool budgets and deterministic RRF fallback, without accepting labels.
- `scripts/run_agentic_pilot.py`: launches a fresh isolated Codex CLI session
  per question, validates predicted IDs and runs the pinned official evaluator
  after all predictions have been saved.
- `scripts/summarize_agentic_pilot.py`: regenerates metrics and a readable
  report from saved outputs, with no GPU or model requests.

## Frozen pilot protocol

Select ten IDs from the existing 226 English Dev queries by sorting SHA-256
of `agentic-evie-pilot-v1:<query_id>`. Selection does not inspect query content,
qrels, answers or prior metrics. Fixed order:
`42, 253, 261, 158, 234, 3, 62, 10, 1588, 95`.

For each question:

1. The first search must use the exact original question. The default search
   size is `k=50`; `--search-top-k 10` fixes every search to ten results instead.
   The prompt, MCP schema and Python validation agree on the configured size.
   The fresh original-query result supplies the matched single-search baseline.
2. The agent may make at most four total searches and open at most twenty
   distinct retrieved pages. Images have a maximum side of 1,600 pixels.
3. The agent returns up to ten distinct page IDs drawn from its own searches.
   Missing slots are filled by RRF (constant 60) over those searches, preserving
   agent-selected order. Invalid IDs fail validation; they are not silently fixed.
4. Also evaluate pure RRF over the same search lists, to distinguish candidate
   expansion/fusion from image-informed page selection. These queries were
   chosen adaptively by the agent, so this is not an independent fixed-rewrite
   baseline.
5. Only after all predictions are saved, load qrels and score the three methods
   with the project's unchanged pinned official evaluator. All supplied runs
   are cut at ten; `recip_rank` therefore means MRR@10 in this experiment.

No reference answers or relevance labels are passed to the Codex process or
Modal model worker. The CLI working directory is empty and outside the repo;
its temporary configuration disables shell, web, browser, app/plugin, memory
and additional-agent tools. In the ChatGPT-backed variant, existing login
credentials are reused through an auth-file symlink in the temporary Codex home. They are not sent to the GPU,
written to public reports or included in model prompts. MCP credentials are
ephemeral and the bridge binds only to loopback.

Each episode is bounded to 600 seconds and retains a separate tool budget.
Outputs include public tool metadata and token usage, not raw model reasoning.
Page images, question text and tool traces remain in ignored local `data/`.

## Run

Prerequisites: the existing full EVIE index and saved model/index Modal Volumes,
local Industrial metadata, an authenticated `codex` executable on `PATH`, and
the isolated official evaluator environment described in
[official benchmark instructions](official-benchmark.md).

```bash
uv run modal run scripts/modal_agentic_pilot.py --agent-model gpt-6.1-sol --count 10
```

The model argument must name a vision/tool-capable model available to the
current Codex login/provider. The example uses the model available during this
experiment; it is not a guarantee of model availability for another account.
The command consumes hosted Codex usage and Modal compute credits. The GPU
stays allocated while the agent decides or reads images, not only while EVIE
computes. The ephemeral Modal App ends after the command finishes or fails;
existing persistent Volumes remain.

### Self-hosted Glimmer decision model

To use the existing Glimmer Q4 cache instead of ChatGPT model inference:

```bash
uv run modal run scripts/modal_glimmer_agent.py --smoke-only --count 1
uv run modal run scripts/modal_glimmer_agent.py --count 10
```

This variant loads EVIE and Glimmer on one A100 80GB, without a dedicated
reranker. `glimmer_agent_runtime.py` pins the GGUF weights, projector, checksums
and llama.cpp commit. The server's native `/v1/responses` route handles tools
and images. A loopback SSE tunnel connects Codex CLI to the Modal method.
`glimmer_responses.py` flattens Codex's `mcp__evie` tool namespace for the native
server and restores it on function-call events. It also exposes only the two
EVIE functions to Glimmer. Function arguments, images, tool results and call IDs
are preserved. The adapter does not substitute decisions or generate calls.
The pinned native server cannot combine tool calling with a forced output JSON
schema. Glimmer therefore receives explicit final-JSON instructions and the
same local ranking validation; it does not use Codex's `--output-schema` flag.

The temporary Codex home contains no OpenAI authentication in this mode.
`model_provider=glimmer` routes inference to Modal only. It consumes Modal
credits rather than ChatGPT model allowance. Configure Modal and install the
Codex CLI, but ChatGPT login is not required for this variant.

Glimmer uses the low reasoning template, a 512-token reasoning budget and a
2,048-token maximum model output per request. Context is 65,536 tokens with
context shifting disabled. Prefix KV caching is enabled. These are bounded
pilot settings, not the model card's recommended sampling recipe. Worker
initialization is measured separately and excluded from episode wall time.
The synthetic tool-and-image probe is not part of the ten-question evaluation.

Outputs are saved to `data/results/agentic-evie/<UTC timestamp>/`. Original
benchmark files are not overwritten. To regenerate the report after a run:

```bash
uv run python -m scripts.summarize_agentic_pilot data/results/agentic-evie/<UTC-timestamp>
```

## Interpretation

### Targeted worst-baseline diagnostic

To examine known retrieval failures instead of the fixed hash-selected Dev
sample, use the existing all-English published EVIE scores:

```bash
uv run modal run scripts/modal_agentic_pilot.py --agent-model gpt-6.1-sol --count 10 --selection worst-evie-ndcg10
```

To rerun these same diagnostic IDs with ten results per search, retaining the
four-search/twenty-image budgets:

```bash
uv run modal run scripts/modal_agentic_pilot.py --agent-model gpt-6.1-sol --count 10 --selection worst-evie-ndcg10 --search-top-k 10
```

This changes the number of returned candidates, not the search corpus: EVIE
still scores all 5,244 pages. Candidate-recall diagnostics and published-order
checks use the configured initial top-K prefix. Agent tool choices and query
rewrites may differ between runs, so a single comparison is exploratory.

Selection sorts all 283 English IDs by published EVIE nDCG@10, then by ascending
numeric query ID to break ties. The selection report is checked against the
published artifact checksum. There are 31 zero-score questions; this rule
chooses IDs `5, 6, 17, 19, 20, 27, 29, 32, 34, 49`, all with published nDCG@10
of zero. The sample can include former Eval questions, which have already been
evaluated in this project; it is not an untouched holdout.

This is deliberately qrels-informed diagnostic selection. Scores and labels
are not supplied to the model. The prompt, four-search/twenty-page budgets,
single L40S, EVIE index and absence of a dedicated reranker remain unchanged.
Fresh EVIE results on the same questions provide the paired baseline. Each
run has a separate timestamped output directory and source snapshot.

Report the number of questions recovered, nDCG@10 and Recall@10, and whether
adaptive searches added relevant pages outside original top-50 candidate pools.
Improvements from a zero-score sample cannot estimate whole-benchmark gains;
the baseline floor itself makes positive changes more likely. This diagnostic
must not replace or be averaged into the earlier hash-selected pilot.

Run `20261231T053241464553Z` completed all ten diagnostic questions with
`gpt-6.1-sol` and one L40S. All fresh EVIE top-50 orders matched the published
reference. No question was dropped; no tool errors were recorded.

| Method | nDCG@10 | Recall@10 | Questions with a top-10 hit |
|---|---:|---:|---:|
| EVIE original search | 0.0000 | 0.0000 | 0/10 |
| Multi-search RRF | 0.0729 | 0.1500 | 2/10 |
| GPT agent-selected pages plus RRF fill | 0.0627 | 0.1500 | 2/10 |

Only queries 5 and 6 were recovered. Their relevant pages were already in the
original top-50 candidates. Reformulated searches added positive-qrel pages
outside original top-50 pools for queries 19, 29 and 34, but none reached the
agent's final top ten; the agent did not open those newly relevant pages.
Candidate-union recall increased from 0.4000 to 0.5100;
final page selection remained a bottleneck. Pure RRF slightly outperformed
agent selection on this sample.

The ten episode timers summed to 748.40 seconds (12 min 28 s), averaging
74.84 seconds per question. The first episode includes worker initialization.
All 90 independently recomputed nDCG/Recall/MRR values matched official
scoring to absolute tolerance 1e-12. The App was confirmed stopped with zero
tasks. See [numeric results and per-question diagnostics](../reports/diagnostics/agentic_worst10_gpt.json).

### Ten-result search diagnostic

Run `20261231T064733077576Z` repeated the same ten failure-selected IDs with
every search fixed to `k=10`. All ten completed without tool errors. Their fresh
original-query top-ten orders matched the published EVIE prefixes. The model,
index, L40S, four-search cap and twenty-image cap were unchanged; only returned
search depth and its prompt/schema/validation settings changed. Agent choices
and rewrites were generated afresh, so this is not a deterministic causal test.

| Final ranking | Search depth | nDCG@10 | Recall@10 | Questions with a hit |
|---|---:|---:|---:|---:|
| Agent-selected pages plus RRF fill | 50 | 0.0627 | 0.1500 | 2/10 |
| Agent-selected pages plus RRF fill | 10 | 0.0616 | 0.1500 | 2/10 |
| Multi-search RRF | 50 | 0.0729 | 0.1500 | 2/10 |
| Multi-search RRF | 10 | 0.0000 | 0.0000 | 0/10 |

Again, only queries 5 and 6 gained final positive hits. Their positive pages
were opened and selected, but were already in the published original top-50
pools. No search retrieved a positive page outside those published top-50 pools.
The new search unions had mean candidate recall 0.2000 versus 0.5100 previously;
the differently sized initial pools themselves had recall 0.0000 versus 0.4000.
Query 27 retrieved positive page 433 but did not open it, despite using only
15 of the 20 possible views. Smaller search lists did not eliminate missed
candidate inspection. Every agent-selected page happened to have been viewed
in this run; this remains an observation, not an enforced controller rule.

Mean episode wall time was 63.90 seconds versus 74.84 seconds previously, with
4.0 searches and 17.3 opened images per question. The ten episode timers summed
to 638.97 seconds. Both runs include first-worker initialization and different
agent decisions, so this does not establish an intrinsic latency improvement.
EVIE still scores the entire corpus before returning its top K.

All 90 independently recomputed nDCG/Recall/MRR values matched the pinned
official evaluator within 1e-12. The App was verified stopped with zero tasks.
See [the saved top-ten-search diagnostic](../reports/diagnostics/agentic_worst10_gpt_top10.json).

### Initial ChatGPT-backed comparison

The first completed ten-question run used the already available Codex CLI
model `gpt-6.1-sol` through ChatGPT login. It used account allowance/credits,
not an OpenAI API key, and separate Modal L40S resources for EVIE. It is not a
free inference service. The later Glimmer variant is stored separately.

| Method on the same ten questions | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| EVIE single original search | 0.6688 | 0.7777 | 0.8367 |
| Multi-search RRF | 0.6386 | 0.7612 | 0.8083 |
| Codex agent-selected pages plus RRF fill | 0.7464 | 0.7689 | 0.9500 |

nDCG@10 improved on five questions, tied on four and decreased on one. All ten
fresh EVIE top-50 rankings matched the published rankings. Candidate recall
increased from 0.8857 in original top-50 lists to 0.9143 over adaptive search
unions, but final Recall@10 decreased slightly. A better early graded ranking
does not establish better evidence completeness.

Mean episode wall time was 54.97 seconds, with 3.3 searches and 15.1 opened pages
per question. The first episode includes worker initialization, so this timing
is not directly comparable with the preinitialized Glimmer variant. Numeric
results are in [the sanitized report](../reports/dev/agentic_codex_gpt_pilot.json).

### Self-hosted Glimmer comparison

Run `20261229T064127855184Z` completed all ten questions using Glimmer 30B
Q4_K_M and its Q4_K_M projector on one A100-SXM4-80GB. Codex CLI used the
custom Modal provider without OpenAI login or an API key. All 82 native model
requests completed with no incomplete responses. One attempt to open a page
outside that episode's search results was rejected; the agent recovered and
completed the question. No failed question was dropped from evaluation.
Ninety independently recomputed per-query metric values matched official
scoring to absolute tolerance 1e-12.

| Method on the same ten questions, A100 run | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| EVIE single original search | 0.6622 | 0.7700 | 0.8367 |
| Multi-search RRF | 0.5889 | 0.7277 | 0.7367 |
| Glimmer agent-selected pages plus RRF fill | 0.5942 | 0.7057 | 0.7583 |

This Glimmer configuration did not improve the sample. nDCG@10 improved on
three questions, tied on four and decreased on three. Additional searches did
not add positive-qrel pages beyond the original top-50 pools. Mean episode
wall time was 63.47 seconds, with 2.7 searches and 9.3 distinct opened pages.
Worker initialization is excluded; no inference warmup was excluded.

The fresh A100 EVIE baseline differs slightly from the earlier L40S baseline
(0.6622 versus 0.6688 nDCG@10), despite identical index fingerprints, resident
source code and original question text. Seven top-ten orders were identical;
two top-ten sets changed and another top-ten order changed. All full top-50
orders differed. We observed score differences across GPU/runtime stacks but
did not isolate their exact numerical cause. Keep each agent paired with its
own fresh baseline; do not attribute the GPT/Glimmer difference solely to the
decision model.

The model/engine pins, numeric diagnostics and stopped-resource status are in
[the Glimmer report](../reports/dev/agentic_glimmer_pilot.json). All experiment
Apps were confirmed stopped with zero tasks; existing Volumes remain.

### Scope of conclusions

Compare all methods on these same ten questions. Do not compare this average
directly with the full-283-query nDCG@10 of 0.6346. The sample is exploratory,
uses development questions and cannot establish full-Dev gains or production
latency. Model-provider nondeterminism means repeated runs may differ.

Episode wall time includes CLI startup, hosted inference, tool RPCs and any
first-worker cold start. It is not a warm GPU-only retrieval latency benchmark.
Candidate-union recall is a posthoc diagnostic, not a ranking metric at a fixed
candidate count. A larger union can improve recall while final top-ten ranking
still loses useful evidence.
