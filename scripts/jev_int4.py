"""Pinned Q4 JEV decision runtime; original EVIE candidates stay unchanged."""

import base64
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

MODEL = 'Atlas3D/JEV-27B-VL-GGUF'
REVISION = '7e54358bff6e3d3a71a2b69d56b842bdcd87acf3'
WEIGHT = 'JEV-27B-VL-Q4_K_M.gguf'
PROJECTOR = 'mmproj-BF16.gguf'
FILES = {
    WEIGHT: '0f3991bc19b3eb56e3d449de07c7f13bced03bc19033a9b2bf34ec7f91af4e4e',
    PROJECTOR: 'e019e9f6cbac791941d23eb81475077472fedcf28c32d9e8773ae16c89f9ab48',
}
LLAMA_COMMIT = 'bed0a856606ee4a24a164066f73d2379447033f5'
PATCH_SHA256 = 'adb6c8a5bfcf88d9fce7a7f529cfaee0ca140caa41462af83e715324915f0c91'
CONTEXT = 32768
LABELS = 'ABCDEFGHIJKLMNOP'


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def image_part(image):
    stream = io.BytesIO()
    image.save(stream, format='JPEG', quality=85, optimize=True)
    return {'image': 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode()}


def decision_payload(state, question, options):
    if not 2 <= len(options) <= 16 or len(set(options)) != len(options):
        raise ValueError('Use 2–16 unique native choice options')
    return {'state': state, 'questions': {'decision': {
        'type': 'choice', 'instructions': question,
        'criteria': {LABELS[i]: option for i, option in enumerate(options)}}}}


def probabilities(response, count):
    answer = response['answers']['decision']
    values = answer['probabilities']
    if set(values) != set(LABELS[:count]):
        raise ValueError('Decision head returned different options')
    result = [values[label] for label in LABELS[:count]]
    if any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1 for p in result):
        raise ValueError('Invalid choice probabilities')
    if not math.isclose(sum(result), 1, abs_tol=1e-5):
        raise ValueError('Choice probabilities do not sum to one')
    if answer.get('choice') not in values or values[answer['choice']] != max(result):
        raise ValueError('Decision choice does not select a maximum probability')
    return result


def reorder(original, values):
    if len(original) != 50 or len({p['corpus_id'] for p in original}) != 50 or len(values) != 16:
        raise ValueError('Expected EVIE top 50 and exactly 16 probabilities')
    head = sorted(enumerate(original[:16]), key=lambda pair: (-values[pair[0]], pair[0]))
    ordered = [p for _, p in head] + original[16:]
    by_id = {p['corpus_id']: v for p, v in zip(original[:16], values, strict=True)}
    return [{**page, 'rank': rank, 'evie_rank': page['rank'],
             'jev_probability': by_id.get(page['corpus_id'])}
            for rank, page in enumerate(ordered, 1)]


class JevServer:
    def __init__(self, snapshot, log='/tmp/jev-int4-server.log'):
        self.log_path = Path(log)
        self.log = self.log_path.open('w')
        cmd = ['/opt/llama/build/bin/llama-server', '--model', str(Path(snapshot) / WEIGHT),
               '--mmproj', str(Path(snapshot) / PROJECTOR), '--n-gpu-layers', '999',
               '--ctx-size', str(CONTEXT), '--parallel', '1', '--batch-size', '512',
               '--ubatch-size', '128', '--threads', '4', '--threads-batch', '4',
               '--flash-attn', 'on', '--fit', 'off', '--jinja', '--no-webui',
               '--no-cache-prompt', '--no-context-shift', '--host', '127.0.0.1', '--port', '8088',
               '--alias', 'jev-int4-pilot']
        self.process = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        self.command = cmd
        started = time.perf_counter()
        try:
            while time.perf_counter() - started < 240:
                if self.process.poll() is not None:
                    raise RuntimeError('JEV server exited: ' + self.tail())
                try:
                    with urlopen('http://127.0.0.1:8088/health', timeout=3) as response:
                        if response.status == 200:
                            self.load_seconds = time.perf_counter() - started
                            return
                except OSError:
                    pass
                time.sleep(1)
            raise TimeoutError('JEV startup exceeded 240 seconds: ' + self.tail())
        except BaseException:
            self.close()
            raise

    def tail(self):
        self.log.flush()
        return self.log_path.read_text(errors='replace')[-16000:]

    def decide(self, state, question, options):
        request = Request('http://127.0.0.1:8088/v1/systemone',
                          data=json.dumps(decision_payload(state, question, options)).encode(),
                          headers={'Content-Type': 'application/json'})
        started = time.perf_counter()
        try:
            with urlopen(request, timeout=240) as response:
                raw = json.load(response)
        except OSError as error:
            raise RuntimeError('JEV decision request failed: ' + str(error) + '\n' + self.tail()) from error
        return {'probabilities': probabilities(raw, len(options)), 'raw': raw,
                'decision_seconds': time.perf_counter() - started}

    def close(self):
        if getattr(self, 'process', None) and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if getattr(self, 'log', None) and not self.log.closed:
            self.log.close()
