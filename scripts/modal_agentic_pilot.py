"""EVIE-only Modal GPU tools for a bounded local Codex CLI retrieval pilot."""

import base64
import io
import json
from pathlib import Path

import modal

app = modal.App('multimodal-rag-agentic-evie-pilot')
source = Path(__file__).parent
index = modal.Volume.from_name('multimodal-rag-evie-search-index', version=2)
cache = modal.Volume.from_name('multimodal-rag-evie-model-cache', version=2)
image = (modal.Image.debian_slim(python_version='3.12').apt_install('git')
    .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', index_url='https://download.pytorch.org/whl/cu128')
    .uv_pip_install('transformers==5.13.1', 'peft==0.19.0', 'accelerate==1.12.0',
                    'numpy==2.2.6', 'pillow==12.1.0', 'scipy==1.15.3', 'einops==0.8.1',
                    'qwen-vl-utils==0.0.14', 'pymupdf==1.26.7')
    .run_commands('git init /opt/evie', 'git -C /opt/evie remote add origin https://github.com/Tencent/EVIE.git',
                  'git -C /opt/evie fetch --depth 1 origin 70b8a2be14de7285970a05ac0f670f768abad966',
                  'git -C /opt/evie checkout --detach FETCH_HEAD')
    .env({'PYTHONPATH': '/opt/evie/colpali:/root', 'TOKENIZERS_PARALLELISM': 'false'})
    .add_local_file(source / 'evie_pilot.py', '/root/evie_pilot.py')
    .add_local_file(source / 'packed_index.py', '/root/packed_index.py')
    .add_local_file(source / 'resident_retrieval.py', '/root/resident_retrieval.py'))


@app.cls(image=image, gpu='L40S', cpu=4, memory=65536,
         volumes={'/index': index, '/evie': cache}, timeout=600, startup_timeout=1800,
         min_containers=0, max_containers=1, scaledown_window=300,
         serialized=True, include_source=False)
class EvieTools:
    fingerprint: str = modal.parameter()

    @modal.enter()
    def load(self):
        from resident_retrieval import ResidentRetriever
        self.engine = ResidentRetriever('/index/' + self.fingerprint, load_reranker=False)
        self.pages = {r['page']['corpus_id']: r['page'] for r in self.engine.records}

    @modal.method()
    def search(self, query, k=50):
        return self.engine.search(query, k)

    @modal.method()
    def get_page(self, corpus_id):
        import pymupdf
        from PIL import Image

        page = self.pages[corpus_id]
        with pymupdf.open(self.engine.root / 'pdfs' / page['file_name']) as pdf:
            pix = pdf[page['page_number_in_doc']].get_pixmap(dpi=144, colorspace=pymupdf.csRGB, alpha=False)
            image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        return {'data': base64.b64encode(stream.getvalue()).decode(),
                'file_name': page['file_name'], 'page_number_in_doc': page['page_number_in_doc']}


@app.local_entrypoint()
def main(agent_model: str, count: int = 10, selection: str = 'fixed-dev', search_top_k: int = 50):
    from scripts.agentic_retrieval import Episode
    from scripts.run_agentic_pilot import prepare_run, run_codex, evaluate_run

    output, queries, fingerprint = prepare_run(count, agent_model, selection=selection, search_top_k=search_top_k)
    print('Frozen query IDs:', [q['query_id'] for q in queries], flush=True)
    print('Output:', output, flush=True)
    worker = EvieTools(fingerprint=fingerprint)
    predictions = {}
    try:
        for query in queries:
            folder = output / f"query_{query['query_id']}"
            folder.mkdir()
            episode = Episode(query['query'], worker.search.remote, worker.get_page.remote, folder,
                              search_top_k=search_top_k)
            print(f"Running Codex episode {len(predictions) + 1}/{count}, q{query['query_id']}", flush=True)
            predictions[query['query_id']] = run_codex(episode, agent_model)
            print(f"q{query['query_id']}: {len(episode.searches)} searches, {len(episode.opened)} pages opened", flush=True)
    except Exception as exc:
        (output / 'failure.json').write_text(json.dumps({'error': str(exc), 'completed_ids': list(predictions)}, indent=2) + '\n')
        raise
    finally:
        # modal run ends the ephemeral App even when a bounded episode fails.
        (output / 'predictions.json').write_text(json.dumps(predictions, indent=2) + '\n')
    report = evaluate_run(output, queries, predictions)
    for method, value in report['methods'].items():
        print(method, value['aggregate']['overall'], flush=True)
    from scripts.summarize_agentic_pilot import summarize
    summarize(output)
    print('Saved:', output, flush=True)
