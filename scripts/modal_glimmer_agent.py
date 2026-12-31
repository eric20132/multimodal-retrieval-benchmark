"""Codex CLI + self-hosted Glimmer Q4 + EVIE, with no dedicated reranker."""

import json
from pathlib import Path

import modal

from scripts.glimmer_agent_runtime import MODEL, REVISION, FILES, LLAMA_COMMIT

app = modal.App('multimodal-rag-glimmer-agent-pilot')
source = Path(__file__).parent
index = modal.Volume.from_name('multimodal-rag-evie-search-index', version=2)
evie_cache = modal.Volume.from_name('multimodal-rag-evie-model-cache', version=2)
glimmer_cache = modal.Volume.from_name('multimodal-rag-glimmer-gguf-cache', version=2)

image = (modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu24.04', add_python='3.12')
    .apt_install('git', 'build-essential', 'cmake', 'libssl-dev', 'libcurl4-openssl-dev')
    .uv_pip_install('torch==2.10.0', 'torchvision==0.25.0', index_url='https://download.pytorch.org/whl/cu128')
    .uv_pip_install('transformers==5.13.1', 'peft==0.19.0', 'accelerate==1.12.0',
                    'numpy==2.2.6', 'pillow==12.1.0', 'scipy==1.15.3', 'einops==0.8.1',
                    'qwen-vl-utils==0.0.14', 'pymupdf==1.26.7')
    .run_commands('git init /opt/llama', 'git -C /opt/llama remote add origin https://github.com/ggml-org/llama.cpp.git',
        f'git -C /opt/llama fetch --depth 1 origin {LLAMA_COMMIT}',
        'git -C /opt/llama checkout --detach FETCH_HEAD',
        'cmake -S /opt/llama -B /opt/llama/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF',
        'cmake --build /opt/llama/build -j 4 --target llama-server',
        'git init /opt/evie', 'git -C /opt/evie remote add origin https://github.com/Tencent/EVIE.git',
        'git -C /opt/evie fetch --depth 1 origin 70b8a2be14de7285970a05ac0f670f768abad966',
        'git -C /opt/evie checkout --detach FETCH_HEAD')
    .env({'PYTHONPATH': '/opt/evie/colpali:/root', 'TOKENIZERS_PARALLELISM': 'false'})
    .add_local_file(source / 'evie_pilot.py', '/root/evie_pilot.py')
    .add_local_file(source / 'packed_index.py', '/root/packed_index.py')
    .add_local_file(source / 'resident_retrieval.py', '/root/resident_retrieval.py')
    .add_local_file(source / 'glimmer_agent_runtime.py', '/root/glimmer_agent_runtime.py'))


@app.cls(image=image, gpu='A100-80GB', cpu=4, memory=65536,
    volumes={'/index': index, '/evie': evie_cache, '/glimmer': glimmer_cache},
    timeout=600, startup_timeout=1800, min_containers=0, max_containers=1,
    scaledown_window=300, serialized=True, include_source=False)
class GlimmerTools:
    fingerprint: str = modal.parameter()

    @modal.enter()
    def load(self):
        from huggingface_hub import snapshot_download
        from glimmer_agent_runtime import MODEL, REVISION, FILES, digest_file, GlimmerAgentServer
        from resident_retrieval import ResidentRetriever

        snapshot = Path(snapshot_download(MODEL, revision=REVISION, cache_dir='/glimmer/hf/hub',
                                         allow_patterns=list(FILES), local_files_only=True))
        for name, digest in FILES.items():
            if digest_file(snapshot / name) != digest:
                raise ValueError('Cached Glimmer checksum differs')
        self.engine = ResidentRetriever('/index/' + self.fingerprint,
                                        expected_gpu='A100', load_reranker=False)
        self.pages = {r['page']['corpus_id']: r['page'] for r in self.engine.records}
        self.server = GlimmerAgentServer(snapshot)

    @modal.exit()
    def cleanup(self):
        if getattr(self, 'server', None):
            self.server.close()

    @modal.method()
    def ready(self):
        import torch
        return {'gpu': torch.cuda.get_device_name(0), 'reranker_loaded': self.engine.ranker is not None,
                'index_load_seconds': self.engine.index_load_seconds,
                'evie_load_seconds': self.engine.model_load_seconds,
                'glimmer_load_seconds': self.server.load_seconds,
                'model': MODEL, 'revision': REVISION, 'files': FILES,
                'engine_commit': LLAMA_COMMIT, 'server_command': self.server.command}

    @modal.method()
    def search(self, query, k=50):
        return self.engine.search(query, k)

    @modal.method()
    def get_page(self, corpus_id):
        import base64
        import io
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

    @modal.method(is_generator=True)
    def responses(self, body):
        yield from self.server.responses(body)


@app.local_entrypoint()
def main(count: int = 10, smoke_only: bool = False):
    import hashlib
    import shutil
    from scripts.agentic_retrieval import Episode
    from scripts.run_agentic_pilot import prepare_run, run_codex, evaluate_run
    from scripts.summarize_agentic_pilot import summarize

    output, queries, fingerprint = prepare_run(count, 'glimmer-pilot')
    protocol = json.loads((output / 'protocol.json').read_text())
    protocol.update({'agent_model': MODEL, 'agent_revision': REVISION,
        'agent_quantization': 'Q4_K_M + Q4_K_M projector', 'provider': 'Modal llama.cpp native Responses API',
        'reasoning_effort': 'Glimmer low template + 512-token reasoning budget',
        'engine_commit': LLAMA_COMMIT, 'gpu': 'A100-80GB',
        'worker_initialization_excluded': True, 'warmup_excluded': False})
    for name in ['glimmer_agent_runtime.py', 'glimmer_responses.py', 'modal_glimmer_agent.py']:
        protocol['source_sha256'][name] = hashlib.sha256((source / name).read_bytes()).hexdigest()
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (output / 'source').mkdir(exist_ok=True)
    for name in protocol['source_sha256']:
        shutil.copyfile(source / name, output / 'source' / name)
    print('Output:', output, flush=True)
    worker = GlimmerTools(fingerprint=fingerprint)
    (output / 'worker_ready.json').write_text(json.dumps(worker.ready.remote(), indent=2) + '\n')
    if smoke_only:
        import base64
        import io
        from PIL import Image
        import scripts.run_agentic_pilot as runner

        folder = output / 'synthetic_probe'
        folder.mkdir()
        image = Image.new('RGB', (128, 128), 'red')
        stream = io.BytesIO()
        image.save(stream, format='PNG')
        def search(query, k):
            return {'reranker_loaded': False, 'results': [{'corpus_id': i, 'rank': i + 1,
                'score': 1.0, 'doc_id': 'synthetic', 'file_name': 'probe.pdf', 'page_number_in_doc': i}
                for i in range(k)]}
        def page(cid):
            return {'data': base64.b64encode(stream.getvalue()).decode(),
                    'file_name': 'probe.pdf', 'page_number_in_doc': cid}
        runner.PROMPT = ('Tool integration check: search with exact query and k=50, then get_page(0). '
            'Return ranking [0] if the page is red, [1] if blue. Use only evie tools. Query: {question}')
        episode = Episode('What is the dominant color of the page?', search, page, folder)
        result = run_codex(episode, 'glimmer-pilot', timeout=300, remote_responses=worker.responses.remote_gen)
        if result['selected_ids'] != [0] or not episode.opened:
            raise ValueError('Native Glimmer tool/image probe failed')
        print('Glimmer Codex tool-and-image probe passed.', flush=True)
        return
    predictions = {}
    try:
        for query in queries:
            folder = output / f"query_{query['query_id']}"
            folder.mkdir()
            episode = Episode(query['query'], worker.search.remote, worker.get_page.remote, folder)
            print(f"Glimmer episode {len(predictions) + 1}/{count}: q{query['query_id']}", flush=True)
            predictions[query['query_id']] = run_codex(episode, 'glimmer-pilot',
                remote_responses=worker.responses.remote_gen)
            print('Completed:', query['query_id'], flush=True)
    except Exception as exc:
        (output / 'failure.json').write_text(json.dumps({'error': str(exc), 'completed_ids': list(predictions)}, indent=2) + '\n')
        raise
    finally:
        (output / 'predictions.json').write_text(json.dumps(predictions, indent=2) + '\n')
    evaluate_run(output, queries, predictions)
    report = summarize(output)
    print(json.dumps(report['metrics_at_10'], indent=2), flush=True)
    print('Saved:', output, flush=True)
