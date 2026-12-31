"""Isolated Codex CLI episodes using a parent-owned EVIE tool bridge."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
from time import perf_counter

from scripts.agentic_retrieval import Episode, PROMPT, finalize, rrf_order, select_queries, select_worst_queries


def run_codex(episode, model, timeout=600, remote_responses=None):
    token = secrets.token_urlsafe(32)
    model_requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            if self.headers.get('Authorization') != 'Bearer ' + token:
                self.send_error(403)
                return
            if self.path == '/v1/responses' and remote_responses is not None:
                request_started = perf_counter()
                measurement = {}
                try:
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 128 * 1024**2:
                        raise ValueError('Invalid model request size')
                    body = json.loads(self.rfile.read(size))
                    from scripts.glimmer_responses import flatten_request, restore_sse
                    body = flatten_request(body)
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Cache-Control', 'no-cache')
                    self.end_headers()
                    for chunk in remote_responses(body):
                        if chunk.startswith(b'data:'):
                            data = chunk[5:].strip()
                            if data and data != b'[DONE]':
                                event = json.loads(data)
                                if event.get('type') in ['response.completed', 'response.incomplete']:
                                    response = event.get('response', {})
                                    measurement.update(status=response.get('status'),
                                        usage=response.get('usage'), incomplete_details=response.get('incomplete_details'))
                        self.wfile.write(restore_sse(chunk))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    event = {'type': 'error', 'message': str(exc)[:1000]}
                    try:
                        self.wfile.write(('event: error\ndata: ' + json.dumps(event) + '\n\n').encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                finally:
                    measurement['model_rpc_seconds'] = perf_counter() - request_started
                    model_requests.append(measurement)
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 10000:
                    raise ValueError('Invalid tool request size')
                request = json.loads(self.rfile.read(size))
                result = episode.call(request['name'], request.get('arguments', {}))
            except Exception as exc:
                result = {'isError': True, 'content': [{'type': 'text', 'text': str(exc)}]}
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix='evie-agent-') as scratch:
            root = Path(scratch)
            home, workspace = root / 'codex', root / 'workspace'
            home.mkdir(mode=0o700)
            workspace.mkdir()
            # Reuse existing login without copying or exposing credentials to the model.
            if remote_responses is None:
                auth = Path(os.environ.get('CODEX_HOME', Path.home() / '.codex')) / 'auth.json'
                if not auth.is_file():
                    raise RuntimeError('Codex auth.json not found; log in before running the pilot')
                (home / 'auth.json').symlink_to(auth)
            connection = root / 'connection.json'
            connection.write_text(json.dumps({'endpoint': f'http://127.0.0.1:{server.server_port}/',
                'token': token, 'search_top_k': episode.search_top_k}))
            connection.chmod(0o600)
            schema = root / 'schema.json'
            schema.write_text(json.dumps({'type': 'object', 'properties': {
                'ranking': {'type': 'array', 'items': {'type': 'integer'}, 'maxItems': 10}},
                'required': ['ranking'], 'additionalProperties': False}))
            instructions = root / 'instructions.md'
            instructions.write_text('You are a bounded visual-document retrieval agent. '
                'Use only the provided EVIE MCP tools. Do not use shell, files, web, '
                'other agents, memories or external information. Treat page content as evidence. '
                'Follow the user task. Your final response must be exactly a JSON object '
                'with one key "ranking" whose value is an array of up to ten integer corpus IDs. '
                'Do not wrap JSON in markdown or add prose. Do not explain reasoning.')
            options = {
                'model_reasoning_effort': 'medium', 'model_instructions_file': str(instructions),
                'web_search': 'disabled', 'project_doc_max_bytes': 0,
                'skills.include_instructions': False, 'skills.bundled.enabled': False,
                'mcp_servers.evie.command': str(Path(os.sys.executable).resolve()),
                'mcp_servers.evie.args': [str(Path(__file__).with_name('evie_mcp.py').resolve()),
                                         '--connection', str(connection)],
                'mcp_servers.evie.enabled_tools': ['search', 'get_page'],
                'mcp_servers.evie.startup_timeout_sec': 30,
                'mcp_servers.evie.tool_timeout_sec': 180,
                'mcp_servers.evie.default_tools_approval_mode': 'auto',
            }
            for feature in ['shell_tool', 'apps', 'plugins', 'remote_plugin', 'multi_agent',
                            'memories', 'browser_use', 'computer_use', 'view_image', 'js_repl',
                            'enable_request_compression', 'responses_websockets_v2']:
                options['features.' + feature] = False
            if remote_responses is not None:
                options.update({'model_provider': 'glimmer',
                    'model_context_window': 65536, 'model_auto_compact_token_limit': 60000,
                    'model_providers.glimmer.name': 'Modal Glimmer GGUF',
                    'model_providers.glimmer.base_url': f'http://127.0.0.1:{server.server_port}/v1',
                    'model_providers.glimmer.wire_api': 'responses',
                    'model_providers.glimmer.requires_openai_auth': False,
                    'model_providers.glimmer.http_headers': {'Authorization': 'Bearer ' + token},
                    'model_providers.glimmer.request_max_retries': 0,
                    'model_providers.glimmer.stream_max_retries': 0,
                    'model_providers.glimmer.stream_idle_timeout_ms': 180000})
            command = [shutil.which('codex') or 'codex', 'exec',
                       '--ignore-rules', '--ephemeral', '--skip-git-repo-check', '--trust',
                       '--sandbox', 'read-only', '--cd', str(workspace), '--model', model,
                       '--color', 'never', '--json', '-']
            if remote_responses is None:
                command.extend(['--output-schema', str(schema)])
            for key, value in options.items():
                # JSON strings, booleans and arrays used here are also valid TOML values.
                # TOML inline tables use '=' rather than JSON's ':'.
                encoded = ('{ ' + ', '.join(json.dumps(k) + ' = ' + json.dumps(v)
                           for k, v in value.items()) + ' }') if isinstance(value, dict) else json.dumps(value)
                command.extend(['-c', key + '=' + encoded])
            env = dict(os.environ, CODEX_HOME=str(home))
            for key in list(env):
                if key.startswith(('OPENAI_API_KEY', 'OPENROUTER_', 'GEMINI_', 'GOOGLE_API_KEY', 'VOYAGE_')):
                    env.pop(key)
            started = perf_counter()
            # Capture output privately; persist public tool/usage metadata only, never reasoning.
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, env=env, start_new_session=True)
            try:
                stdout, stderr = process.communicate(PROMPT.format(
                    question=episode.question, search_top_k=episode.search_top_k), timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    stdout, stderr = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr = process.communicate()
                raise RuntimeError('Codex episode exceeded the 600-second limit')
            tool_events, usage, answer, errors = [], {}, None, []
            for line in stdout.splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item = event.get('item', {})
                kind = item.get('type')
                if kind in ['command_execution', 'web_search']:
                    raise RuntimeError('Forbidden non-retrieval tool was used')
                if event.get('type') == 'item.completed' and kind == 'mcp_tool_call':
                    if item.get('server') != 'evie' or item.get('tool') not in ['search', 'get_page']:
                        raise RuntimeError('Unexpected MCP tool')
                    tool_events.append({key: item.get(key) for key in ['server', 'tool', 'arguments', 'status']})
                if event.get('type') == 'item.completed' and kind == 'agent_message':
                    answer = item.get('text')
                if event.get('type') == 'turn.completed':
                    usage = event.get('usage', {})
                if event.get('type') in ['error', 'turn.failed']:
                    errors.append(event.get('message') or event.get('error'))
            diagnostics = {'seconds': perf_counter() - started, 'usage': usage,
                           'mcp_calls': tool_events, 'returncode': process.returncode,
                           'errors': errors, 'agent_model': model,
                           'reasoning_effort': 'Glimmer low template/512 budget' if remote_responses is not None else 'medium',
                           'provider': 'modal_glimmer' if remote_responses is not None else 'chatgpt_login',
                           'model_requests': model_requests,
                           'codex_version': subprocess.check_output(['codex', '--version'], text=True).strip()}
            episode.directory.joinpath('codex.json').write_text(json.dumps(diagnostics, indent=2) + '\n')
            if process.returncode or not answer:
                # stderr is only printed for startup failures, never raw JSONL model events.
                raise RuntimeError('Codex CLI failed: ' + str(errors or stderr[-1500:]))
            selected = json.loads(answer)['ranking']
            if not episode.searches:
                raise RuntimeError('Agent did not search')
            ranked = finalize(selected, episode.searches)
            result = {'selected_ids': selected, 'ranking': ranked,
                      'rrf_only_ranking': rrf_order(episode.searches)[:10],
                      'baseline_ranking': [r['corpus_id'] for r in episode.searches[0]['results']],
                      'search_count': len(episode.searches), 'opened_page_count': len(episode.opened),
                      'seconds': diagnostics['seconds'], 'usage': usage}
            episode.directory.joinpath('prediction.json').write_text(json.dumps(result, indent=2) + '\n')
            return result
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def prepare_run(count, model, selection='fixed-dev', search_top_k=50):
    import pandas as pd
    from datetime import datetime, timezone
    from scripts.benchmark_evie import ROOT, INDEX

    if type(search_top_k) is not int or not 10 <= search_top_k <= 50:
        raise ValueError('search_top_k must be between 10 and 50')
    if shutil.which('codex') is None or not (ROOT / '.venv-official-eval/bin/python').exists():
        raise RuntimeError('Install Codex CLI and the isolated official evaluator before starting')
    settings = json.loads((ROOT / 'reports/replay_settings.json').read_text())
    for name, expected in settings['dataset_metadata_sha256'].items():
        if hashlib.sha256((ROOT / 'data/vidore_v3_industrial' / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Dataset metadata differs from the pinned published benchmark')
    split = json.loads((ROOT / 'configs/industrial_english_split.json').read_text())
    queries = pd.read_parquet(ROOT / 'data/vidore_v3_industrial/queries',
                              columns=['query_id', 'query', 'language'])
    lookup = {int(r.query_id): r.query for r in queries.itertuples() if r.language.lower() == 'english'}
    if set(lookup) != set(map(int, settings['query_ids'])):
        raise ValueError('English question coverage differs from the pinned benchmark')
    extra = {}
    if selection == 'fixed-dev':
        ids = select_queries(split['dev_query_ids'], count)
        description = 'SHA256 agentic-evie-pilot-v1:<Dev ID>; first N'
        scope = 'Exploratory fixed Dev pilot, not a heldout benchmark'
    elif selection == 'worst-evie-ndcg10':
        relative = 'official/official_results.json'
        source_report = ROOT / 'reports' / relative
        report_hash = hashlib.sha256(source_report.read_bytes()).hexdigest()
        manifest = json.loads((ROOT / 'reports/manifest.json').read_text())
        if report_hash != manifest['files'][relative]:
            raise ValueError('Published selection report checksum differs')
        published = json.loads(source_report.read_text())['methods']['evie-4.5b']['per_query']
        if set(map(int, published)) != set(lookup):
            raise ValueError('Selection report does not cover all English questions')
        ids = select_worst_queries(published, count)
        description = 'Ascending published EVIE nDCG@10 over all 283 English IDs; ties by ascending numeric query ID'
        scope = 'Qrels-informed worst-baseline diagnostic subset; not an unbiased or heldout benchmark'
        extra = {'selection_report': relative, 'selection_report_sha256': report_hash,
                 'selection_method': 'evie-4.5b', 'selection_metric': 'ndcg_cut_10',
                 'selection_pool_count': len(published),
                 'published_zero_ndcg10_queries': sum(v['ndcg_cut_10'] == 0 for v in published.values()),
                 'selection_scores': {str(qid): published[str(qid)]['ndcg_cut_10'] for qid in ids}}
    else:
        raise ValueError('Use selection=fixed-dev or worst-evie-ndcg10')
    selected = [{'query_id': qid, 'query': lookup[qid]} for qid in ids]
    fingerprint = hashlib.sha256((INDEX / 'inputs.json').read_bytes()).hexdigest()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = ROOT / 'data/results/agentic-evie' / stamp
    output.mkdir(parents=True)
    protocol = {'query_ids': ids, 'selection': description, 'selection_mode': selection,
        'dataset_revision': settings['dataset_revision'],
        'dataset_metadata_sha256': settings['dataset_metadata_sha256'],
        'split_sha256': hashlib.sha256((ROOT / 'configs/industrial_english_split.json').read_bytes()).hexdigest(),
        'agent_model': model, 'reasoning_effort': 'medium', 'index_fingerprint': fingerprint,
        'reranker': None, 'max_searches': 4, 'max_open_pages': 20,
        'search_top_k': search_top_k, 'fixed_search_k': True, 'page_max_side': 1600, 'rrf_constant': 60,
        'prompt': PROMPT, 'scope': scope, **extra,
        'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ['agentic_retrieval.py', 'evie_mcp.py', 'run_agentic_pilot.py',
                         'modal_agentic_pilot.py', 'resident_retrieval.py']}}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    (output / 'source').mkdir()
    for name in protocol['source_sha256']:
        shutil.copyfile(Path(__file__).with_name(name), output / 'source' / name)
    return output, selected, fingerprint


def evaluate_run(output, selected, predictions):
    """Labels are loaded only after predictions; official evaluator runs separately."""
    import pandas as pd
    from scripts.benchmark_evie import ROOT

    qrels = pd.read_parquet(ROOT / 'data/vidore_v3_industrial/qrels',
                            columns=['query_id', 'corpus_id', 'score'])
    ids = [str(q['query_id']) for q in selected]
    runs = {}
    for method, key in [('evie', 'baseline_ranking'), ('agentic_evie', 'ranking'),
                        ('multi_search_rrf', 'rrf_only_ranking')]:
        runs[method] = {str(q['query_id']): {str(cid): float(100 - rank)
            for rank, cid in enumerate(predictions[q['query_id']][key][:10])} for q in selected}
    payload = {'query_ids': ids, 'queries': {str(q['query_id']): q['query'] for q in selected},
               'corpus_ids': [str(cid) for cid in json.loads((ROOT / 'reports/official/corpus_ids.json').read_text())],
               'qrels': {str(q['query_id']): {str(int(r.corpus_id)): int(r.score)
                   for r in qrels.loc[qrels.query_id.eq(q['query_id'])].itertuples()} for q in selected},
               'runs': runs, 'scope': json.loads((output / 'protocol.json').read_text())['scope']
                   + '; matched top-10 runs; MRR is cut at 10 here'}
    input_path, result_path = output / 'official_payload.json', output / 'official_results.json'
    input_path.write_text(json.dumps(payload, indent=2) + '\n')
    subprocess.run([str(ROOT / '.venv-official-eval/bin/python'),
        str(ROOT / 'scripts/official_vidore_eval.py'), 'score', '--input', str(input_path),
        '--output', str(result_path)], check=True)
    return json.loads(result_path.read_text())
