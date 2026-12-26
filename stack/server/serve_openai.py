#!/usr/bin/env python3
"""Standalone OpenAI-compatible HTTP server for the public RDW-Hybrid engine.

Talks directly to `rdw-sampled` over its Unix socket protocol using only public Python
packages (`jinja2`, `tokenizers`) and files from the three public Nitro HF repos.
No `/srv/strata` installation required.

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (non-stream JSON and stream=true SSE)
"""
import argparse
import hmac
import json
import os
import queue
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jinja2 import TemplateError
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

import routing_public

HERE = Path(__file__).resolve().parent
MODEL_ID = 'RDW-Nitro-35B-A3B-Hybrid-R11'

_EFFORT = {
    'none': None, 'off': None, 'minimal': None, 'disabled': None, 'false': None,
    'low': 'low', 'medium': 'high', 'high': 'high', 'xhigh': 'xhigh', 'max': 'xhigh', 'maximum': 'xhigh',
}


def template_kwargs(q):
    """Qwen4 reasoning-effort normalization (matches production template kwargs)."""
    out = dict(q.get('chat_template_kwargs') or {})
    eff = out.get('reasoning_effort', q.get('reasoning_effort'))
    if eff is None and isinstance(q.get('reasoning'), dict):
        eff = q['reasoning'].get('effort')
    if eff is not None:
        level = _EFFORT.get(str(eff).strip().lower(), 'high')
        if level is None:
            out.pop('reasoning_effort', None)
            out['enable_thinking'] = False
        else:
            out['reasoning_effort'] = level
    if out.get('enable_thinking') is False:
        out.pop('reasoning_effort', None)
    elif out.get('enable_thinking') is True and out.get('reasoning_effort') == 'off':
        out.pop('reasoning_effort', None)
    return out


def build_jinja_env():
    def raise_exception(message):
        raise ValueError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                          separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.loopcontrols']
    )
    env.filters['tojson'] = tojson
    env.globals['raise_exception'] = raise_exception
    return env


class WorkerClient:
    """Serializes access to the single-sequence rdw-sampled worker over its Unix socket."""

    def __init__(self, sock_path, tokenizer_dir, template_path=None, default_thinking_budget=8192):
        self.sock_path = str(sock_path)
        self.tok = Tokenizer.from_file(str(Path(tokenizer_dir) / 'tokenizer.json'))
        env = build_jinja_env()
        tpl_path = Path(template_path) if template_path else (HERE / 'chat_template.jinja')
        self.template = env.from_string(tpl_path.read_text(encoding='utf-8'))
        self.default_thinking_budget = default_thinking_budget
        self.lock = threading.Lock()
        self.reused = 0

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def render_ids(self, messages, tools, q):
        msgs = [
            m for i, m in enumerate(messages)
            if i == len(messages) - 1 or not (
                isinstance(m, dict) and m.get('role') == 'assistant'
                and not (m.get('content') or '').strip() and not m.get('tool_calls')
            )
        ]
        kw = template_kwargs(q)
        try:
            prompt = self.template.render(
                messages=msgs, tools=tools, add_generation_prompt=True, **kw
            )
        except (TemplateError, ValueError, TypeError) as e:
            raise ValueError(f'chat template error: {e}') from e
        return self.encode(prompt)

    def alive(self):
        return Path(self.sock_path).is_socket()

    def _generate_once(self, ids, lane, max_tokens, params, on_ids=None):
        """Runs one complete generation. Always drains to the terminal JSON line."""
        req = {
            'ids': ids, 'specialist': lane, 'mode': 'hybrid', 'stream': True,
            'max_tokens': int(max_tokens), **params,
        }
        out_ids = []
        final = None
        cache_hit = 0
        wall_s = 0.0
        with socket.socket(socket.AF_UNIX) as c:
            c.settimeout(1800)
            c.connect(self.sock_path)
            c.sendall((json.dumps(req) + '\n').encode('utf-8'))
            f = c.makefile('rb')
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line.decode('utf-8'))
                if 'error' in msg:
                    raise RuntimeError(str(msg['error']))
                if 'chunk' in msg:
                    out_ids.extend(int(t) for t in str(msg['chunk']).split(',') if t != '')
                    if on_ids:
                        on_ids(out_ids)
                if 'ids' in msg and 'text' in msg:
                    final = msg
                    cache_hit = int(msg.get('cache_hit_tokens') or msg.get('cached_tokens') or 0)
                    wall_s = float(msg.get('wall_s') or 0.0)
                    break
        if final is None:
            raise RuntimeError('rdw-sampled disconnected before DONE')
        self.reused = cache_hit
        final_ids = final['ids']
        # Decode from token IDs with our tokenizer so streaming and non-stream paths share one text source.
        clean_text = self.decode(final_ids, skip_special_tokens=True)
        return final_ids, clean_text, cache_hit, wall_s

    @staticmethod
    def split_thinking(text, thinking_enabled):
        """Prefix-monotonic split so streamed deltas concatenate to the exact non-stream fields."""
        if not thinking_enabled:
            return '', text.lstrip('\n')
        s = text.removeprefix('<think>').lstrip('\n')
        if '</think>' in s:
            r, c = s.split('</think>', 1)
            return r, c.lstrip('\n')
        return s, ''

    def complete(self, q, lane, on_delta=None):
        """Generate and return OpenAI-ready result dict.

        on_delta(kind, text) is called with 'reasoning_content' / 'content' increments
        when streaming; token boundaries never split multi-byte UTF-8 because deltas
        are computed on cumulative decoded strings.
        """
        messages = q.get('messages') or []
        if not isinstance(messages, list) or not messages:
            raise ValueError('messages must be a non-empty list')
        prompt_ids = self.render_ids(messages, q.get('tools'), q)
        max_context = 262144
        if len(prompt_ids) + 8 >= max_context:
            raise ValueError('prompt exceeds 262,144-token context window')
        max_new = min(
            int(q.get('max_tokens') or q.get('max_completion_tokens') or 2048),
            max_context - len(prompt_ids) - 1,
        )
        if max_new < 1:
            raise ValueError('max_tokens too small for prompt')

        params = {k: q[k] for k in ('temperature', 'top_p', 'top_k', 'seed') if q.get(k) is not None}
        params.setdefault('temperature', 0.0)
        params.setdefault('top_p', 1.0)
        params.setdefault('top_k', 64)

        tk = template_kwargs(q)
        thinking_enabled = (
            tk.get('enable_thinking') is not False
            and str(tk.get('reasoning_effort', '')).lower() not in ('off', 'none')
        )
        bt = q.get('reasoning_budget_tokens', q.get('thinking_budget', self.default_thinking_budget))
        budget = int(bt) if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 else 0

        def emit(kind, full, state):
            if not on_delta:
                return
            sent = state[kind]
            if len(full) > sent:
                on_delta(kind, full[sent:])
                state[kind] = len(full)

        state = {'reasoning_content': 0, 'content': 0}

        with self.lock:
            if thinking_enabled and budget and max_new > budget + 32:
                phase = {'c_ids': []}

                def first_cb(ids):
                    txt = self.decode(ids, skip_special_tokens=True)
                    r, c = self.split_thinking(txt, True)
                    emit('reasoning_content', r, state)
                    emit('content', c, state)

                first_ids, first_text, cache_hit, wall = self._generate_once(
                    prompt_ids, lane, min(max_new, budget + 16), params, on_ids=first_cb
                )
                if '</think>' in first_text:
                    all_comp_ids = first_ids
                    text = first_text
                    wrapped = False
                else:
                    closure = self.encode('\n</think>\n\n')
                    rest_prompt = prompt_ids + first_ids + closure
                    rem = max(1, max_new - len(first_ids))

                    def second_cb(cids):
                        phase['c_ids'] = list(cids)
                        emit('content', self.decode(cids, skip_special_tokens=True), state)

                    cont_ids, cont_text, cache_hit2, wall2 = self._generate_once(
                        rest_prompt, lane, rem, params, on_ids=second_cb
                    )
                    text = self.decode(first_ids + closure + cont_ids, skip_special_tokens=True)
                    all_comp_ids = first_ids + closure + cont_ids
                    cache_hit = max(cache_hit, cache_hit2)
                    wall += wall2
                    wrapped = True
            else:
                def simple_cb(ids):
                    txt = self.decode(ids, skip_special_tokens=True)
                    r, c = self.split_thinking(txt, thinking_enabled)
                    emit('reasoning_content', r, state)
                    emit('content', c, state)

                all_comp_ids, text, cache_hit, wall = self._generate_once(
                    prompt_ids, lane, max_new, params, on_ids=simple_cb
                )
                wrapped = False

        reasoning, content = self.split_thinking(text, thinking_enabled)
        # Emit any unsent tail; split_thinking is prefix-monotonic so concatenation matches non-stream.
        if on_delta:
            emit('reasoning_content', reasoning, state)
            emit('content', content, state)

        completion_tokens = len(all_comp_ids)
        reasoning_tokens = len(self.encode(reasoning)) if reasoning else 0
        usage = {
            'prompt_tokens': len(prompt_ids),
            'completion_tokens': completion_tokens,
            'total_tokens': len(prompt_ids) + completion_tokens,
            'prompt_tokens_details': {'cached_tokens': cache_hit},
        }
        if thinking_enabled:
            usage['completion_tokens_details'] = {'reasoning_tokens': reasoning_tokens}
        finish_reason = 'length' if completion_tokens >= max_new else 'stop'
        return {
            'reasoning': reasoning, 'content': content,
            'usage': usage, 'finish_reason': finish_reason,
            'cache_hit': cache_hit, 'lane': lane, 'wall_s': wall,
            'thinking_enabled': thinking_enabled,
        }


class Handler(BaseHTTPRequestHandler):
    server_version = 'RDW-Hybrid-Public/1.0'
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        if os.environ.get('NITRO_HTTP_QUIET') == '1':
            return
        super().log_message(fmt, *args)

    def _json(self, code, obj, extra_headers=None):
        body = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        key = self.server.api_key
        if not key:
            return True
        got = self.headers.get('Authorization', '').removeprefix('Bearer ')
        if not got:
            got = self.headers.get('x-api-key', '')
        return hmac.compare_digest(got, key)

    def _lane_for(self, q):
        lane = q.pop('lane', None) or self.headers.get('X-Nitro-Lane')
        explicit = q.pop('specialist', None) or self.headers.get('X-RDW-Specialist')
        if lane == 'auto':
            lane = None
        if explicit == 'auto':
            explicit = None
        sel = routing_public.select(q, lane, explicit, self.server.routes)
        if sel == 'auto' or (not lane and not explicit):
            return routing_public.choose(q, 0, False)
        return sel if sel in routing_public.PUBLIC_BANKS else routing_public.FALLBACK_BANK

    def do_GET(self):
        p = self.path.split('?')[0]
        if p in ('/health', '/ready'):
            ok = self.server.worker.alive()
            self._json(200 if ok else 503, {
                'status': 'ok' if ok else 'worker offline',
                'loaded': ok,
                'model': MODEL_ID,
                'max_context': 262144,
                'service': 'rdw-hybrid-public',
            })
            return
        if not self._authorized():
            self._json(401, {'error': {'message': 'unauthorized', 'type': 'authentication_error'}})
            return
        if p == '/v1/models':
            self._json(200, {
                'object': 'list',
                'data': [{'id': MODEL_ID, 'object': 'model', 'created': 0, 'owned_by': 'rdw-labz'}],
            })
            return
        self._json(404, {'error': {'message': 'not found'}})

    def do_POST(self):
        if self.path.split('?')[0] != '/v1/chat/completions':
            self._json(404, {'error': {'message': 'not found'}})
            return
        if not self._authorized():
            self._json(401, {'error': {'message': 'unauthorized', 'type': 'authentication_error'}})
            return
        if not self.server.worker.alive():
            self._json(503, {'error': {'message': 'worker offline'}})
            return

        try:
            n = int(self.headers.get('content-length', '0'))
            if not (0 < n <= 25_000_000):
                raise ValueError('bad content-length')
            q = json.loads(self.rfile.read(n))
            if not isinstance(q, dict):
                raise ValueError('body must be a JSON object')
            lane = self._lane_for(q)
        except Exception as e:
            self._json(400, {'error': {'message': f'invalid request: {e}'}})
            return

        if not self.server.admit.acquire(blocking=False):
            self._json(429, {'error': {
                'message': 'the inference admission limit is full; retry later',
                'type': 'rate_limit_exceeded', 'code': 'rate_limit_exceeded',
            }}, {'Retry-After': '5'})
            return
        try:
            if q.get('stream'):
                self._do_stream(q, lane)
            else:
                res = self.server.worker.complete(q, lane)
                msg = {'role': 'assistant', 'content': res['content']}
                if res['thinking_enabled']:
                    msg['reasoning_content'] = res['reasoning']
                body = {
                    'id': 'chatcmpl-' + secrets.token_hex(12),
                    'object': 'chat.completion',
                    'created': int(time.time()),
                    'model': q.get('model') or MODEL_ID,
                    'choices': [{'index': 0, 'message': msg, 'finish_reason': res['finish_reason']}],
                    'usage': res['usage'],
                    'nitro_specialist': lane,
                }
                self._json(200, body, {
                    'X-Nitro-Engine': 'RDW-Hybrid',
                    'X-Nitro-Adapter': lane,
                    'X-Nitro-Cache-Hit': res['cache_hit'],
                })
        except Exception as e:
            try:
                self._json(500, {'error': {'message': str(e)[:500], 'type': 'server_error'}})
            except Exception:
                pass
        finally:
            self.server.admit.release()

    def _sse(self, obj):
        self.wfile.write(('data: ' + json.dumps(obj) + '\n\n').encode('utf-8'))
        self.wfile.flush()

    def _do_stream(self, q, lane):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'close')
        self.close_connection = True
        self.send_header('X-Nitro-Engine', 'RDW-Hybrid')
        self.send_header('X-Nitro-Adapter', lane)
        self.end_headers()
        cid = 'chatcmpl-' + secrets.token_hex(12)
        base = {
            'id': cid, 'object': 'chat.completion.chunk',
            'created': int(time.time()), 'model': q.get('model') or MODEL_ID,
        }
        self._sse(base | {'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})

        events = queue.Queue()

        def on_delta(kind, text):
            events.put(('delta', {kind: text}))

        box = {}

        def run():
            try:
                box['res'] = self.server.worker.complete(q, lane, on_delta=on_delta)
            except Exception as e:
                events.put(('error', {'message': str(e)[:400]}))
            finally:
                events.put(('done', None))

        th = threading.Thread(target=run, daemon=True)
        th.start()
        while True:
            kind, payload = events.get()
            if kind == 'done':
                break
            if kind == 'error':
                self._sse({'error': {'type': 'server_error', 'message': payload['message']}})
                continue
            self._sse(base | {'choices': [{'index': 0, 'delta': payload, 'finish_reason': None}]})
        th.join(timeout=5)
        res = box.get('res') or {}
        self._sse(base | {'choices': [{'index': 0, 'delta': {}, 'finish_reason': res.get('finish_reason', 'stop')}]})
        if (q.get('stream_options') or {}).get('include_usage'):
            u = dict(res.get('usage') or {})
            u.setdefault('prompt_tokens', 0)
            u.setdefault('completion_tokens', 0)
            u.setdefault('total_tokens', u['prompt_tokens'] + u['completion_tokens'])
            self._sse(base | {'choices': [], 'usage': u})
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()


class NitroHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, addr, worker, api_key=None, max_queue=32):
        super().__init__(addr, Handler)
        self.worker = worker
        self.api_key = api_key
        self.admit = threading.BoundedSemaphore(max(1, int(max_queue)))
        self.routes = routing_public.load_routes()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sock', required=True, help='rdw-sampled Unix socket path')
    ap.add_argument('--tokenizer-dir', required=True, help='directory containing tokenizer.json')
    ap.add_argument('--template', default=str(HERE / 'chat_template.jinja'))
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--api-key', default=os.environ.get('NITRO_API_KEY'))
    ap.add_argument('--thinking-budget', type=int, default=int(os.environ.get('NITRO_THINKING_BUDGET', '8192')))
    args = ap.parse_args()

    worker = WorkerClient(args.sock, args.tokenizer_dir, args.template, args.thinking_budget)
    httpd = NitroHTTPServer((args.host, args.port), worker, args.api_key)
    print(f'RDW-Hybrid public server listening on http://{args.host}:{args.port}/v1 (sock={args.sock})', flush=True)
    httpd.serve_forever()


if __name__ == '__main__':
    main()
