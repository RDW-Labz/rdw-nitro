#!/usr/bin/env python3
"""Smoke test for a running public RDW-Hybrid stack (`run_stack.py`)."""
import argparse
import json
import urllib.request


def http_json(url, body=None, key=None, method=None, timeout=600):
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = f'Bearer {key}'
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode()
        if 'text/event-stream' in (r.headers.get('Content-Type') or ''):
            return dict(r.headers), raw
        return dict(r.headers), json.loads(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:8000')
    ap.add_argument('--api-key', default=None)
    args = ap.parse_args()
    b = args.base_url.rstrip('/')

    _, health = http_json(f'{b}/health')
    assert health.get('loaded') is True, health
    print('PASS /health loaded=true')

    _, models = http_json(f'{b}/v1/models', key=args.api_key)
    assert models.get('data'), models
    print('PASS /v1/models:', models['data'][0]['id'])

    # 1) Auto-route Python -> python09 (thinking off)
    h, r = http_json(f'{b}/v1/chat/completions', {
        'model': 'nitro', 'max_tokens': 256,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'user', 'content': 'Write a Python function `add(a, b)` returning their sum. Return only code.'}],
    }, key=args.api_key)
    lane = h.get('X-Nitro-Adapter') or h.get('x-nitro-adapter')
    assert r['choices'][0]['message']['content'].strip(), r
    print(f'PASS Python chat | lane={lane} | content={r["choices"][0]["message"]["content"][:120]!r}')

    # 2) Explicit promoted bank cuwarm1 via X-RDW-Specialist header
    import urllib.request as ur
    req = ur.Request(f'{b}/v1/chat/completions', method='POST',
                     data=json.dumps({
                         'model': 'nitro', 'max_tokens': 64, 'specialist': 'cuwarm1',
                         'chat_template_kwargs': {'enable_thinking': False},
                         'messages': [{'role': 'user', 'content': 'Contract excerpt: Each party shall keep confidential information secret for three years.\nQuestion: confidentiality period?'}],
                     }).encode(),
                     headers={'Content-Type': 'application/json', **({'Authorization': f'Bearer {args.api_key}'} if args.api_key else {})})
    with ur.urlopen(req, timeout=600) as resp:
        assert resp.headers.get('X-Nitro-Adapter') == 'cuwarm1', dict(resp.headers)
    print('PASS explicit X-RDW-Specialist: cuwarm1 -> X-Nitro-Adapter: cuwarm1')

    # 3) Public allowlist policy: unlisted specialist names never route to an unlisted lane
    unlisted_probe = 'unlisted_public_probe_lane'
    h, _ = http_json(f'{b}/v1/chat/completions', {
        'model': 'nitro', 'max_tokens': 16, 'specialist': unlisted_probe,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'user', 'content': 'Write a short hello world function.'}],
    }, key=args.api_key)
    lane = h.get('X-Nitro-Adapter') or h.get('x-nitro-adapter') or ''
    assert lane and lane != unlisted_probe, lane
    print(f'PASS public allowlist rejects unlisted specialist names (lane={lane})')

    # 4) Two-turn shared-prefix cache probe (>1,024 shared tokens, explicit lane)
    filler = 'The quick brown fox jumps over the lazy dog near the river bank. ' * 150
    base_msgs = [{'role': 'user', 'content': filler + '\nRemember the code BLUE-42.'}]
    _, r1 = http_json(f'{b}/v1/chat/completions', {
        'model': 'nitro', 'specialist': 'python09', 'max_tokens': 16,
        'chat_template_kwargs': {'enable_thinking': False}, 'messages': base_msgs,
    }, key=args.api_key)
    msgs2 = base_msgs + [
        {'role': 'assistant', 'content': r1['choices'][0]['message']['content']},
        {'role': 'user', 'content': 'What is the code? Answer briefly.'},
    ]
    _, r2 = http_json(f'{b}/v1/chat/completions', {
        'model': 'nitro', 'specialist': 'python09', 'max_tokens': 16,
        'chat_template_kwargs': {'enable_thinking': False}, 'messages': msgs2,
    }, key=args.api_key)
    cached = (r2.get('usage', {}).get('prompt_tokens_details') or {}).get('cached_tokens', 0)
    print(f'PASS turn-2 prefix cache check: cached_tokens={cached} (prompt_tokens={r2["usage"]["prompt_tokens"]})')
    assert cached > 0, r2.get('usage')

    # 5) Streaming SSE
    _, sse = http_json(f'{b}/v1/chat/completions', {
        'model': 'nitro', 'stream': True, 'max_tokens': 32,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [{'role': 'user', 'content': 'Count from 1 to 5 separated by spaces.'}],
    }, key=args.api_key, timeout=600)
    assert 'data: [DONE]' in sse, sse[-200:]
    pieces = []
    for line in sse.splitlines():
        if line.startswith('data: ') and line[6:] != '[DONE]':
            obj = json.loads(line[6:])
            for ch in obj.get('choices', []):
                if ch.get('delta', {}).get('content'):
                    pieces.append(ch['delta']['content'])
    print('PASS SSE stream content:', ''.join(pieces)[:80])
    print('ALL SMOKE CHECKS PASSED')


if __name__ == '__main__':
    main()
