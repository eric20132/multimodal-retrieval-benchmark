# Local Gradio evidence workspace

The optional UI combines a conversation on the left with ranked evidence pages
and a page inspector on the right. Chat messages acknowledge retrieved
candidates; they are programmatic status messages, not generated answers.
Each message is an independent search, without conversational query rewriting.
All UI text is English, matching the project's English-query benchmark scope.

## Start without model or GPU calls

From the repository root:

```bash
uv sync --frozen --extra demo
uv run --extra demo python -m scripts.gradio_demo
```

Open `http://127.0.0.1:7860`. Stop the server with Ctrl-C. If the port is already
in use, append `--port 7861`. The UI binds only to localhost; public sharing is
disabled. Gradio is free, Apache-2.0 software. Running this local saved-results
mode does not call a paid service; it uses local CPU, disk and memory.

Choose a quick example (Emergency shutdown, Revision markings or Refueling
distance), then select **Send**. The collapsed **Examples & retrieval settings**
panel contains all 283 English benchmark questions and the saved EVIE / EVIE +
Qwen 8B modes. **Use selected example** fills the message box again when needed.
Both saved modes read existing top-50 ranking artifacts and display the first
1–10 pages. Neither mode executes EVIE or Qwen. The published artifact hash is
verified before use. Edited questions are rejected in saved mode rather than
silently returning an unrelated cached ranking.

Click a thumbnail to update the page inspector. The ranking-details tab shows
corpus IDs and PDF viewer page numbers (dataset index + 1). Saved similarity
scores were not published, so they are shown as unavailable; no fake scores or
fresh-search latency are substituted. The saved-mode timer measures local
loading and rendering only.

Conversation history remains visible across searches. Select **Evidence from
conversation**, or click a past user/assistant message, to restore that search's
pages. **New chat** and the chat component's clear button reset both history
and evidence. A failed search clears the active evidence and adds a readable
error message, preserving earlier successful searches for revisiting.

The local dataset metadata supplies question text and page/document mappings.
On this development machine these files and PDFs already exist. A fresh clone
can fetch them using:

```bash
uv run python scripts/download_dataset.py
```

This is the full dataset download, including PDFs and corpus data; it can be
large. `--metadata-only` downloads question/document metadata but is not enough
to display all page images and mappings. If PDFs are absent, ranked IDs remain
visible and the UI explicitly reports missing previews. No automatic download
or model installation occurs when opening the UI.

## Optional live search: Modal charges apply

```bash
uv run --extra demo python -m scripts.gradio_demo --enable-live
```

This adds an **EVIE · live GPU search** choice. Merely opening the UI or using
saved results still makes no Modal calls. The first search in live mode lazily
starts the existing Modal EVIE worker and computes a fresh query embedding
plus exact full-corpus MaxSim. It loads no reranker or agent model.

Live mode requires Modal authentication, the existing full-index local
`inputs.json`, and the already prepared Modal model/index Volumes. They are
not created or uploaded by this UI. One L40S worker is reused, with
`min_containers=0`, `max_containers=1`, and a 30-second scale-down window. The
first request can include model/index initialization. Allocated GPU time,
including the warm idle window, consumes credits or incurs charges according
to Modal's pricing. Persistent Volume costs are independent of the UI.

The live timers distinguish model-side query encoding, MaxSim, and the local
request/rendering wall time. PDF previews are rendered locally, avoiding extra
GPU RPCs. Stop the server with Ctrl-C to exit the temporary Modal App; idle
workers can also scale to zero while the UI remains open.

Do not treat this localhost development server as a production deployment. A
public service needs its own authentication/rate limits and compute budget.
No provider credentials are included in browser code. The only allowed file
directory is the generated preview cache, not the repository or model weights.

## Files

- `scripts/gradio_demo.py`: layout, UI callbacks, launch options.
- `assets/gradio_demo.css`: responsive visual styling.
- `scripts/retrieval_demo.py`: saved-ranking validation, local PDF rendering,
  and the opt-in Modal search adapter.
- `data/demo_cache/pages/`: generated PNG previews, ignored by Git.
- `tests/test_retrieval_demo.py`: provenance, edited-question rejection,
  rendering and lazy live-worker lifecycle checks with a fake Modal transport.
  Optional Gradio callback tests check conversation history and evidence isolation.

See [recording and GitHub presentation](demo-recording.md) for the local demo
clip and instructions for recording another take.

The local preview and saved modes are tested without paid inference. The
live adapter is wired to the existing EVIE worker; its lifecycle is tested
with a fake transport rather than triggering a billed GPU request.
