"""Pinned Glimmer Q4 server exposing native Responses API for Codex CLI."""

import hashlib
import json
from pathlib import Path
import subprocess
from time import perf_counter, sleep
from urllib.request import Request, urlopen

MODEL = 'meta-models/Muse-Glimmer-30B-GGUF'
REVISION = 'b44f1072cf75e918a1b82a3a17b45c4389b076e7'
WEIGHT = 'Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf'
PROJECTOR = 'mmproj-Muse-Glimmer-30B-Q4_K_M.gguf'
LLAMA_COMMIT = 'd0a75b311e636c2aee571ba7ef0b555a60370523'
FILES = {WEIGHT: '4cc57c0f51040a226e5a72cc47b7613f7772950e460a665f7083de89f183f60e',
         PROJECTOR: 'f48b452316f9b213758e8659444029b961a24a07f99a1abb2a9f88b06f7c00c6'}


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def bounded_request(body):
    """Keep full input/tool semantics; bound inference without leaking reasoning."""
    body = dict(body)
    if body.get('previous_response_id'):
        raise ValueError('Stateless full-history requests required')
    body.update(model='glimmer-pilot', stream=True, max_output_tokens=2048,
                temperature=0, seed=42, cache_prompt=True,
                chat_template_kwargs={'reasoning_strength': 'low'})
    # The native model template controls reasoning. No off-provider fallback.
    return body


class GlimmerAgentServer:
    def __init__(self, snapshot):
        snapshot = Path(snapshot)
        self.log_path = Path('/tmp/glimmer-agent-server.log')
        self.log = self.log_path.open('w')
        self.command = ['/opt/llama/build/bin/llama-server', '-m', str(snapshot / WEIGHT),
            '--mmproj', str(snapshot / PROJECTOR), '--alias', 'glimmer-pilot',
            '--n-gpu-layers', '999', '--ctx-size', '65536', '--parallel', '1',
            '--jinja', '--flash-attn', 'on', '--threads', '4', '--threads-batch', '4',
            '--host', '127.0.0.1', '--port', '8088', '--no-webui', '--no-context-shift',
            '--chat-template-kwargs', '{"reasoning_strength":"low"}', '--reasoning-budget', '512']
        self.process = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT)
        started = perf_counter()
        try:
            while perf_counter() - started < 300:
                if self.process.poll() is not None:
                    raise RuntimeError('llama-server failed: ' + self.log_path.read_text()[-2000:])
                try:
                    with urlopen('http://127.0.0.1:8088/health', timeout=2) as response:
                        if response.status == 200:
                            self.load_seconds = perf_counter() - started
                            return
                except OSError:
                    pass
                sleep(1)
            raise RuntimeError('Glimmer server startup timeout')
        except Exception:
            self.close()
            raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.log.close()

    def responses(self, body):
        request = Request('http://127.0.0.1:8088/v1/responses',
            data=json.dumps(bounded_request(body)).encode(), headers={'Content-Type': 'application/json'})
        started = perf_counter()
        try:
            with urlopen(request, timeout=180) as response:
                for line in response:
                    if perf_counter() - started > 240:
                        raise RuntimeError('Glimmer model request exceeded 240 seconds')
                    yield line
        except Exception as exc:
            from urllib.error import HTTPError
            if isinstance(exc, HTTPError):
                raise RuntimeError(f'Native Glimmer Responses HTTP {exc.code}: ' + exc.read(2000).decode(errors='replace')) from exc
            raise
