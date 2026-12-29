"""Bounded Modal L40S Q4 JEV top-16 pilot using the existing EVIE rankings."""

import json
from pathlib import Path
from time import perf_counter

import modal

from scripts.jev_int4 import MODEL, REVISION, WEIGHT, PROJECTOR, FILES, LLAMA_COMMIT, PATCH_SHA256

app = modal.App('multimodal-rag-jev-int4-pilot')
source = Path(__file__).parent
cache = modal.Volume.from_name('multimodal-rag-jev-int4-gguf-cache', create_if_missing=True, version=2)
index = modal.Volume.from_name('multimodal-rag-evie-search-index', version=2)
prep_image = (modal.Image.debian_slim(python_version='3.12')
              .uv_pip_install('huggingface-hub==1.33.0')
              .add_local_file(source / 'jev_int4.py', '/root/jev_int4.py'))
patch_url = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/llama.cpp-jev.patch'
image = (modal.Image.from_registry('nvidia/cuda:12.8.1-devel-ubuntu24.04', add_python='3.12')
    .apt_install('git', 'build-essential', 'cmake', 'libssl-dev', 'libcurl4-openssl-dev')
    .uv_pip_install('huggingface-hub==1.33.0', 'pillow==12.1.0', 'pymupdf==1.26.7')
    .run_commands('git init /opt/llama',
        'git -C /opt/llama remote add origin https://github.com/ggml-org/llama.cpp.git',
        f'git -C /opt/llama fetch --depth 1 origin {LLAMA_COMMIT}',
        'git -C /opt/llama checkout --detach FETCH_HEAD',
        f"python -c \"import urllib.request,hashlib; b=urllib.request.urlopen('{patch_url}',timeout=60).read(); assert hashlib.sha256(b).hexdigest()=='{PATCH_SHA256}'; open('/opt/jev.patch','wb').write(b)\"",
        'git -C /opt/llama apply --check /opt/jev.patch',
        'git -C /opt/llama apply /opt/jev.patch',
        "python -c \"from pathlib import Path; p=Path('/opt/llama/tools/server/server-decision.cpp'); s=p.read_text(); old='DECISION_MAX_IMAGES = 8;'; assert s.count(old)==1; p.write_text(s.replace(old,'DECISION_MAX_IMAGES = 16;'))\"",
        'cmake -S /opt/llama -B /opt/llama/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF',
        'cmake --build /opt/llama/build -j 4 --target llama-server')
    .add_local_file(source / 'jev_int4.py', '/root/jev_int4.py'))


@app.function(image=prep_image, cpu=2, memory=4096, volumes={'/cache': cache},
              timeout=1800, max_containers=1, single_use_containers=True, serialized=True, include_source=False)
def prepare_cache():
    from pathlib import Path
    from huggingface_hub import snapshot_download
    from jev_int4 import MODEL, REVISION, FILES, digest_file

    snapshot = Path(snapshot_download(MODEL, revision=REVISION, cache_dir='/cache/hf/hub',
                                    allow_patterns=[*FILES, 'LICENSE']))
    checked = {}
    for name, expected in FILES.items():
        if digest_file(snapshot / name) != expected:
            raise ValueError('Pinned JEV file checksum mismatch: ' + name)
        checked[name] = {'bytes': (snapshot / name).stat().st_size, 'sha256': expected}
    cache.commit()
    return {'model_id': MODEL, 'revision': REVISION, 'files': checked, 'gpu_used_for_download': False}


@app.cls(image=image, gpu='L40S', cpu=4, memory=32768, volumes={'/cache': cache, '/index': index},
         timeout=600, startup_timeout=900, min_containers=0, max_containers=1,
         scaledown_window=30, serialized=True, include_source=False)
class JevPilot:
    fingerprint: str = modal.parameter()

    @modal.enter()
    def load(self):
        import hashlib
        import subprocess
        from huggingface_hub import snapshot_download
        from jev_int4 import MODEL, REVISION, FILES, JevServer

        self.gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()
        if 'L40S' not in self.gpu or '\n' in self.gpu:
            raise RuntimeError('Expected one L40S')
        cache.reload()
        self.root = Path('/index') / self.fingerprint
        raw = (self.root / 'inputs.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.fingerprint:
            raise ValueError('Cloud PDF mapping fingerprint differs')
        state = json.loads((self.root / 'manifest.json').read_text())
        if state['status'] != 'complete' or state['input_sha256'] != self.fingerprint:
            raise ValueError('Cloud source index incomplete')
        self.pages = {p['corpus_id']: p for p in json.loads(raw)['pages']}
        self.validated_pdfs = set()
        snapshot = snapshot_download(MODEL, revision=REVISION, cache_dir='/cache/hf/hub',
                                     local_files_only=True, allow_patterns=[*FILES, 'LICENSE'])
        self.server = JevServer(snapshot)
        print(f'JEV Q4 ready once on {self.gpu}; load={self.server.load_seconds:.1f}s', flush=True)

    @modal.exit()
    def cleanup(self):
        if getattr(self, 'server', None):
            self.server.close()

    @modal.method()
    def probe(self):
        from PIL import Image
        from jev_int4 import image_part

        results = []
        for color in ['red', 'blue']:
            image = Image.new('RGB', (384, 384), color)
            result = self.server.decide([image_part(image)],
                                       'What is the dominant color of the image?', ['red', 'blue'])
            correct = result['probabilities'].index(max(result['probabilities'])) == ['red', 'blue'].index(color)
            results.append({'expected': color, 'passed': correct, **result})
        if not all(r['passed'] for r in results):
            raise ValueError('Image contrast probe failed; refuse to report retrieval quality: ' + json.dumps(results))
        return {'status': 'passed', 'probes': results, 'gpu': self.gpu,
                'server_command': self.server.command, 'startup_seconds': self.server.load_seconds,
                'note': 'Color probes verify image-dependent decisions, not document-reading accuracy or BF16 parity.'}

    @modal.method()
    def rerank(self, question, corpus_ids):
        import hashlib
        import io
        import pymupdf
        from PIL import Image
        from jev_int4 import LABELS, image_part

        if len(corpus_ids) != 16 or len(set(corpus_ids)) != 16 or not set(corpus_ids) <= self.pages.keys():
            raise ValueError('Expected 16 unique indexed page IDs')
        for cid in corpus_ids:
            page = self.pages[cid]
            if page['file_name'] not in self.validated_pdfs:
                raw = (self.root / 'pdfs' / page['file_name']).read_bytes()
                if hashlib.sha256(raw).hexdigest() != page['pdf_sha256']:
                    raise ValueError('Source PDF differs from EVIE index')
                self.validated_pdfs.add(page['file_name'])
        started = perf_counter()
        state = [f'Query: {question}\nCandidate pages:']
        image_hashes = []
        for label, cid in zip(LABELS, corpus_ids, strict=True):
            page = self.pages[cid]
            with pymupdf.open(self.root / 'pdfs' / page['file_name']) as pdf:
                pix = pdf[page['page_number_in_doc']].get_pixmap(dpi=144, colorspace=pymupdf.csRGB, alpha=False)
                image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
            image.thumbnail((896, 896), Image.Resampling.LANCZOS)
            part = image_part(image)
            image_hashes.append(hashlib.sha256(part['image'].encode()).hexdigest())
            state.extend([f"\nPage {label} (document: {page['doc_id']}):", part])
        render_seconds = perf_counter() - started
        result = self.server.decide(state,
            f'Which page contains the information that best helps answer the query? Query: {question}',
            [f'Page {label}' for label in LABELS])
        return {**result, 'render_seconds': render_seconds, 'backend_seconds': perf_counter() - started,
                'candidate_ids': corpus_ids, 'image_sha256': image_hashes, 'gpu': self.gpu,
                'server_log_tail': self.server.tail()[-5000:]}


@app.local_entrypoint()
def main(trials: int = 3):
    from datetime import datetime, timezone
    import hashlib
    from statistics import mean, median
    from scripts.benchmark_evie import ROOT, INDEX, RESULTS, dev_inputs
    from scripts.rerank_evie import select_query_ids
    from scripts.evaluate_retrieval import score_ranking
    from scripts.jev_int4 import reorder

    if not 1 <= trials <= 3:
        raise ValueError('Use 1–3 trials for this fixed three-question pilot')
    queries, judgments, split_hash = dev_inputs()
    ids = select_query_ids(list(queries.query_id))
    saved = {r['query_id']: r for r in map(json.loads, (RESULTS / 'rankings.jsonl').read_text().splitlines())}
    qwen = {r['query_id']: r for r in map(json.loads, (ROOT / 'data/results/evie-qwen3-vl-reranker-8b/dev/rankings.jsonl').read_text().splitlines())}
    fingerprint = hashlib.sha256((INDEX / 'inputs.json').read_bytes()).hexdigest()
    output = ROOT / f"data/results/jev-int4/pilot_3_top16/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    output.mkdir(parents=True)
    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2) + '\n')
    save('inputs.json', {'model_id': MODEL, 'revision': REVISION, 'quantization': 'Q4_K_M',
         'projector': PROJECTOR, 'files': FILES, 'engine_commit': LLAMA_COMMIT, 'patch_sha256': PATCH_SHA256,
         'query_ids': ids, 'selection': 'Existing deterministic Dev pilot; no qrels-based selection',
         'split_sha256': split_hash, 'index_fingerprint': fingerprint, 'candidate_depth': 16,
         'candidate_order': 'EVIE top16', 'tail_policy': 'Keep EVIE ranks 17–50',
         'page_max_side': 896, 'jpeg_quality': 85, 'trials': trials,
         'additional_engine_change': 'Raise DECISION_MAX_IMAGES from 8 to 16; decision readout unchanged',
         'source_sha256': {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                           for name in ['jev_int4.py', 'modal_jev_int4.py']}})
    print(f'JEV Q4 pilot IDs={ids}, top16, trials={trials}; output={output}', flush=True)
    save('model_cache.json', prepare_cache.remote())
    worker = JevPilot(fingerprint=fingerprint)
    save('image_probe.json', worker.probe.remote())
    print('Image contrast probes passed; proceeding to document ranking.', flush=True)
    first = saved[ids[0]]
    save('warmup_excluded.json', worker.rerank.remote(first['query'], [p['corpus_id'] for p in first['results'][:16]]))
    grades = {int(qid): dict(zip(group.corpus_id, group.score)) for qid, group in judgments.groupby('query_id')}
    rows, timings, predictions = [], [], []
    for qid in ids:
        run = saved[qid]
        selected = queries.loc[queries.query_id.eq(qid)].iloc[0]['query']
        if run['query'] != selected:
            raise ValueError('Saved question differs from dataset')
        trial_results = []
        for trial in range(trials):
            started = perf_counter()
            report = worker.rerank.remote(run['query'], [p['corpus_id'] for p in run['results'][:16]])
            report['client_wall_seconds'] = perf_counter() - started
            report['query_id'], report['trial'] = qid, trial
            save(f'query_{qid}_trial_{trial + 1}.json', report)
            trial_results.append(report)
            print(f"q{qid} trial{trial + 1}: decision={report['decision_seconds']:.3f}s backend={report['backend_seconds']:.3f}s", flush=True)
        ranked = reorder(run['results'], trial_results[0]['probabilities'])
        predictions.append({'query_id': qid, 'results': ranked})
        for method, order in [('evie', run['results']), ('qwen8b_top20', qwen[qid]['results']), ('jev_q4_top16', ranked)]:
            rows.append({'query_id': qid, 'method': method,
                         **score_ranking([p['corpus_id'] for p in order], grades[qid], 10)})
        timings.append({'query_id': qid,
            'median_decision_seconds': median(r['decision_seconds'] for r in trial_results),
            'median_render_seconds': median(r['render_seconds'] for r in trial_results),
            'median_backend_seconds': median(r['backend_seconds'] for r in trial_results),
            'median_client_seconds': median(r['client_wall_seconds'] for r in trial_results),
            'top16_order_stable': all(reorder(run['results'], r['probabilities']) == ranked for r in trial_results)})
        save('progress.json', {'metrics': rows, 'timings': timings})
    metrics = {method: {key: mean(r[key] for r in rows if r['method'] == method)
                       for key in ['recall', 'ndcg', 'reciprocal_rank']}
               for method in ['evie', 'qwen8b_top20', 'jev_q4_top16']}
    save('rankings.json', predictions)
    summary = {'status': 'complete', 'scope': 'Three fixed Dev questions, not a full-Dev benchmark; stored EVIE candidate replay',
               'query_ids': ids, 'query_count': len(ids), 'metrics_at_10': metrics, 'per_query_metrics': rows,
               'timings': timings, 'mean_query_median_decision_seconds': mean(r['median_decision_seconds'] for r in timings),
               'mean_query_median_backend_seconds': mean(r['median_backend_seconds'] for r in timings),
               'notes': ['No document embeddings regenerated; only JEV is loaded on the GPU.',
                         'Existing EVIE rankings reused; reported timing excludes EVIE query encoding and search.',
                         'Q4 GGUF + BF16 projector + patched llama.cpp is not the published BF16 vLLM setup.',
                         'Qwen baseline reranks 20 pages; JEV reranks 16. Treat as pipeline comparison, not an isolated model ablation.',
                         'Reference labels are withheld from the GPU model and consulted only for evaluation.']}
    save('summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    print('Saved:', output, flush=True)
