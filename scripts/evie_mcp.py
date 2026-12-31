"""Minimal MCP stdio transport for two read-only EVIE retrieval tools.

Only newline-delimited JSON-RPC goes to stdout. GPU execution belongs to the
parent's authenticated loopback bridge, not this process or the language model.
"""

import argparse
import json
import sys
from urllib.request import Request, urlopen

TOOLS = [
    {'name': 'search', 'description': 'Search all 5244 PDF pages with EVIE. First use the exact original question and k=50. At most four searches per episode.',
     'inputSchema': {'type': 'object', 'properties': {
         'query': {'type': 'string', 'minLength': 1, 'maxLength': 2000},
         'k': {'type': 'integer', 'minimum': 1, 'maximum': 50, 'default': 50}},
         'required': ['query'], 'additionalProperties': False},
     'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False}},
    {'name': 'get_page', 'description': 'Open a retrieved PDF page as a PNG image, maximum side 1600 pixels. At most 20 distinct pages per episode.',
     'inputSchema': {'type': 'object', 'properties': {'corpus_id': {'type': 'integer'}},
                     'required': ['corpus_id'], 'additionalProperties': False},
     'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False}},
]


def configured_tools(search_top_k):
    tools = json.loads(json.dumps(TOOLS))
    tools[0]['description'] = (f'Search all 5244 PDF pages with EVIE. Every search uses k={search_top_k}. '
        'First use the exact original question. At most four searches per episode.')
    tools[0]['inputSchema']['properties']['k'] = {
        'type': 'integer', 'enum': [search_top_k], 'default': search_top_k}
    return tools


def serve(endpoint, token, search_top_k=50):
    tools = configured_tools(search_top_k)
    for raw in sys.stdin:
        message = {}
        try:
            message = json.loads(raw)
            if 'id' not in message:
                continue
            method = message['method']
            if method == 'initialize':
                result = {'protocolVersion': message.get('params', {}).get('protocolVersion', '2024-11-05'),
                          'capabilities': {'tools': {}},
                          'serverInfo': {'name': 'evie-retrieval', 'version': '0.1.0'}}
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': tools}
            elif method == 'tools/call':
                params = message['params']
                body = json.dumps({'name': params['name'], 'arguments': params.get('arguments', {})}).encode()
                request = Request(endpoint, data=body, headers={
                    'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token})
                with urlopen(request, timeout=180) as response:
                    result = json.load(response)
            else:
                print(json.dumps({'jsonrpc': '2.0', 'id': message['id'],
                                  'error': {'code': -32601, 'message': 'Method not found'}}), flush=True)
                continue
            response = {'jsonrpc': '2.0', 'id': message['id'], 'result': result}
        except Exception as exc:
            response = {'jsonrpc': '2.0', 'id': message.get('id'),
                        'result': {'isError': True, 'content': [{'type': 'text', 'text': str(exc)}]}}
        print(json.dumps(response), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connection', required=True)
    args = parser.parse_args()
    with open(args.connection) as source:
        config = json.load(source)
    serve(config['endpoint'], config['token'], config.get('search_top_k', 50))
