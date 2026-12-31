"""Translate Codex tool namespaces to llama.cpp's flat function declarations.

Only serialization changes. The model chooses every call and every page ID.
No query text, images, tool output, function arguments or call IDs are invented.
"""

import copy
import json

NAMESPACE = 'mcp__evie'
NAMES = {'search', 'get_page'}


def flatten_request(body):
    body = copy.deepcopy(body)
    tools = []
    for tool in body.get('tools', []):
        if tool.get('type') == 'namespace' and tool.get('name') == NAMESPACE:
            tools.extend(tool['tools'])
        elif tool.get('type') == 'function' and tool.get('name') in NAMES:
            tools.append(tool)
    if {tool.get('name') for tool in tools} != NAMES:
        raise ValueError('Both EVIE tool schemas must be present')
    body['tools'] = tools
    for item in body.get('input', []):
        if item.get('type') == 'function_call':
            if item.get('name') not in NAMES or item.get('namespace') not in [None, NAMESPACE]:
                raise ValueError('Unexpected function in conversation history')
            item.pop('namespace', None)
    return body


def restore_namespace(value):
    if isinstance(value, list):
        return [restore_namespace(item) for item in value]
    if isinstance(value, dict):
        value = {key: restore_namespace(item) for key, item in value.items()}
        if value.get('type') == 'function_call':
            if value.get('name') not in NAMES:
                raise ValueError('Glimmer emitted an unknown tool')
            value['namespace'] = NAMESPACE
    return value


def restore_sse(line):
    if line.startswith(b'data:'):
        raw = line[5:].strip()
        if raw and raw != b'[DONE]':
            return b'data: ' + json.dumps(restore_namespace(json.loads(raw))).encode() + b'\n'
    return line
