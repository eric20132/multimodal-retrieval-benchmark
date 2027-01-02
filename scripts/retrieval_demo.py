"""Local evidence rendering and saved/live adapters for the optional Gradio UI."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
RANKINGS = {
    'evie': 'official/rankings/evie-4.5b.jsonl',
    'evie-qwen': 'official/rankings/evie-qwen3-vl-reranker-8b.jsonl',
}
INDEX = Path('data/embeddings/evie-4.5b/modal_l40s_fp16/full_pages')


class DemoService:
    """No model imports, GPU access or network calls in saved-results mode."""

    def __init__(self, root=ROOT, live_search=None):
        self.root = Path(root)
        self.live_search = live_search
        self.data = self.root / 'data/vidore_v3_industrial'
        self.cache = self.root / 'data/demo_cache/pages'
        self.queries = {}
        self.pages = {}
        if (self.data / 'queries').exists():
            import pandas as pd
            queries = pd.read_parquet(self.data / 'queries', columns=['query_id', 'query', 'language'])
            self.queries = {int(r.query_id): r.query for r in queries.itertuples()
                            if r.language.lower() == 'english'}
        index_pages = self.root / INDEX / 'pages.jsonl'
        if index_pages.exists():
            self.pages = {r['page']['corpus_id']: r['page'] for r in
                          map(json.loads, index_pages.read_text().splitlines())}
        elif (self.data / 'corpus').exists() and (self.data / 'documents_metadata').exists():
            import pandas as pd
            corpus = pd.read_parquet(self.data / 'corpus',
                columns=['corpus_id', 'doc_id', 'page_number_in_doc'])
            documents = pd.read_parquet(self.data / 'documents_metadata', columns=['doc_id', 'file_name'])
            mapped = corpus.merge(documents, on='doc_id', how='left', validate='many_to_one')
            self.pages = {int(r.corpus_id): {'corpus_id': int(r.corpus_id), 'doc_id': r.doc_id,
                'file_name': r.file_name, 'page_number_in_doc': int(r.page_number_in_doc)}
                for r in mapped.itertuples() if isinstance(r.file_name, str)}
        self._rankings = {}

    def rankings(self, method):
        if method not in RANKINGS:
            raise ValueError('Unknown saved retrieval method')
        if method not in self._rankings:
            relative = RANKINGS[method]
            raw = (self.root / 'reports' / relative).read_bytes()
            manifest = json.loads((self.root / 'reports/manifest.json').read_text())
            if hashlib.sha256(raw).hexdigest() != manifest['files'][relative]:
                raise ValueError('Saved ranking checksum differs from the published artifact')
            self._rankings[method] = {int(r['query_id']): list(map(int, r['corpus_ids']))
                for r in map(json.loads, raw.decode().splitlines())}
        return self._rankings[method]

    def render_page(self, page):
        """Render a local PDF into an ignored cache; never expose arbitrary files."""
        name = page.get('file_name')
        number = page.get('page_number_in_doc')
        if not isinstance(name, str) or Path(name).name != name or type(number) is not int or number < 0:
            return None
        pdf_path = self.data / 'pdfs' / name
        if not pdf_path.is_file():
            return None
        stat = pdf_path.stat()
        key = hashlib.sha256(f'{name}:{stat.st_size}:{stat.st_mtime_ns}:{number}:1600:v1'.encode()).hexdigest()
        target = self.cache / f'{key}.png'
        if not target.exists():
            import pymupdf
            self.cache.mkdir(parents=True, exist_ok=True)
            with pymupdf.open(pdf_path) as pdf:
                if number >= pdf.page_count:
                    raise ValueError('Saved page number exceeds the PDF page count')
                source = pdf[number]
                scale = 1600 / max(source.rect.width, source.rect.height)
                pix = source.get_pixmap(matrix=pymupdf.Matrix(scale, scale),
                    colorspace=pymupdf.csRGB, alpha=False)
                pix.save(target)
        return str(target)

    def run(self, question, method, top_k, query_id=None):
        started = perf_counter()
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ValueError('Enter a question of 1–2,000 characters.')
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError('Choose between 1 and 10 evidence pages.')
        question = question.strip()
        if method == 'live':
            if self.live_search is None:
                raise ValueError('Live search is disabled. Restart with --enable-live to allow billed Modal GPU requests.')
            result = self.live_search(question, top_k)
            if result.get('reranker_loaded') is not False:
                raise ValueError('Live demo must use EVIE without a reranker.')
            rows = result['results']
            if len(rows) != top_k or len({p['corpus_id'] for p in rows}) != top_k:
                raise ValueError('Live search returned an incomplete or duplicate ranking.')
            timings = {key: result[key] for key in ['encoding_seconds', 'search_seconds', 'seconds']}
            source = 'Live EVIE · Modal GPU'
        else:
            try:
                qid = int(query_id)
            except (TypeError, ValueError):
                raise ValueError('Choose a saved benchmark question first.') from None
            if self.queries.get(qid) != question:
                raise ValueError('Saved mode cannot search edited questions. Choose an example, or enable live search.')
            ids = self.rankings(method).get(qid)
            if ids is None:
                raise ValueError('No saved ranking exists for this question.')
            rows = [{'rank': i, 'corpus_id': cid, **self.pages.get(cid, {})}
                    for i, cid in enumerate(ids[:top_k], 1)]
            timings = {}
            source = 'Saved EVIE + Qwen 8B' if method == 'evie-qwen' else 'Saved EVIE'
        rendered = []
        for row in rows:
            row = dict(row)
            row['image_path'] = self.render_page(row)
            rendered.append(row)
        return {'rows': rendered, 'source': source, 'timings': timings,
            'live': method == 'live', 'wall_seconds': perf_counter() - started,
            'missing_images': sum(r['image_path'] is None for r in rendered)}


class ModalSearch:
    """Opt-in, one-worker adapter. Opening a preview does not instantiate it."""

    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.context = None
        self.worker = None

    def __call__(self, question, top_k):
        if self.worker is None:
            from scripts.modal_agentic_pilot import app, EvieTools
            inputs = self.root / INDEX / 'inputs.json'
            if not inputs.exists():
                raise ValueError('Live search needs the existing full EVIE index inputs.json and Modal model/index Volumes.')
            fingerprint = hashlib.sha256(inputs.read_bytes()).hexdigest()
            context = app.run()
            context.__enter__()
            try:
                self.worker = EvieTools.with_options(
                    max_containers=1, scaledown_window=30)(fingerprint=fingerprint)
            except BaseException:
                context.__exit__(*__import__('sys').exc_info())
                raise
            self.context = context
        return self.worker.search.remote(question, top_k)

    def close(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
            self.context, self.worker = None, None
