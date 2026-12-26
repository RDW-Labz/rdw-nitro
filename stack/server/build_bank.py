#!/usr/bin/env python3
"""Convert a Nitro R11 PEFT LoRA adapter to an RDW-Hybrid native bank file.

Usage:
  python3 build_bank.py <adapter_dir_or_adapter_model.safetensors> <out_bank_file> [layout.json]

Engine contract (verified byte-for-byte against production native banks):
  - 130 LoRA projection tensors in the fixed `layout.json` order.
  - `lora_alpha == 2 * r`, no rsLoRA / DoRA / rank_pattern (the engine merges with a 2.0 scale).
  - Each record is `<u32 rank>` followed by A (r x n, head-permuted for the qkv/out slots)
    and B (m x r) float32 arrays in the engine's exact order.
"""
import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

ORDER = ['in_proj_qkv', 'in_proj_z', 'out_proj', 'q_proj', 'k_proj', 'v_proj', 'o_proj']
HERE = Path(__file__).resolve().parent


def hdr(path):
    with open(path, 'rb') as f:
        n = int.from_bytes(f.read(8), 'little')
        return json.loads(f.read(n)), 8 + n


def tensor(path, key):
    h, off = hdr(path)
    e = h[key]
    dt = e['dtype']
    a = np.memmap(path, mode='r', offset=off + e['data_offsets'][0],
                  dtype={'BF16': '<u2', 'F32': '<f4', 'F16': '<f2'}[dt],
                  shape=tuple(e['shape']))
    return (a.astype('<u4') << 16).view('<f4') if dt == 'BF16' else a.astype('<f4')


def perm(x):
    return x.reshape(16, 2, 128, -1).transpose(1, 0, 2, 3).reshape(x.shape)


def reorder(x, i):
    if i == 0:
        x[4096:] = perm(x[4096:])
    if i == 1:
        x[:] = perm(x)
    if i == 2:
        x[:] = perm(x.T).T
    return x


def loc(key):
    parts = key.split('.')
    return int(parts[parts.index('layers') + 1]), ORDER.index(parts[-3])


def build(adapter_path, out_file, layout_path=None):
    adapter_path = Path(adapter_path)
    st_path = adapter_path / 'adapter_model.safetensors' if adapter_path.is_dir() else adapter_path
    cfg_path = st_path.parent / 'adapter_config.json'
    layout = json.loads(Path(layout_path or (HERE / 'layout.json')).read_text())

    h, _ = hdr(st_path)
    keys = [k for k in h if '.lora_A.' in k]
    if len(keys) != 130:
        raise ValueError(f'expected 130 lora_A tensors, found {len(keys)} in {st_path}')
    keys.sort(key=loc)
    got = [(loc(k)[0], loc(k)[1], h[k.replace('lora_A', 'lora_B')]['shape'][0], h[k]['shape'][1]) for k in keys]
    if got != [tuple(x) for x in layout]:
        raise ValueError('adapter tensor shapes do not match Nitro R11 banks/layout.json')

    cfg = json.loads(cfg_path.read_text())
    if cfg['lora_alpha'] != 2 * cfg['r']:
        raise ValueError(f"engine bank format requires lora_alpha == 2*r (got {cfg['lora_alpha']} vs r={cfg['r']})")
    if cfg.get('use_dora') or cfg.get('use_rslora') or cfg.get('rank_pattern') or cfg.get('alpha_pattern'):
        raise ValueError('DoRA, rsLoRA, and rank/alpha patterns are not supported by the native bank format')

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, 'wb') as f:
        for k, (_, _, m, n) in zip(keys, layout):
            a = tensor(st_path, k)
            b = tensor(st_path, k.replace('lora_A', 'lora_B'))
            r = len(a)
            if a.shape != (r, n) or b.shape != (m, r):
                raise ValueError(f'shape mismatch on {k}')
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f'non-finite weights on {k}')
            f.write(struct.pack('<I', r))
            i = loc(k)[1]
            (reorder(a, i) if i == 2 else a).tofile(f)
            (reorder(b, i) if i < 2 else b).tofile(f)
    digest = hashlib.sha256(out_file.read_bytes()).hexdigest()
    return out_file.stat().st_size, digest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('adapter', nargs='?', help='adapter directory or adapter_model.safetensors')
    ap.add_argument('out', nargs='?', help='output native bank file')
    ap.add_argument('layout', nargs='?', default=str(HERE / 'layout.json'))
    ap.add_argument('--self-test-python09', metavar='ADAPTER_DIR', help='build python09 and assert known SHA-256')
    args = ap.parse_args()

    if args.self_test_python09:
        size, sha = build(args.self_test_python09, '/tmp/nitro_python09_selftest.bin', args.layout)
        expected = 'e1068d3e415994199cc0c6d5b4a7fb9a63914a89bd3e3bffd150c8595fcc250f'
        print(f'python09 bank: {size} bytes sha256={sha} match={sha == expected}')
        if sha != expected:
            raise SystemExit(1)
        return
    if not args.adapter or not args.out:
        ap.error('provide ADAPTER and OUT (or --self-test-python09)')
    size, sha = build(args.adapter, args.out, args.layout)
    print(f'{args.out}: {size} bytes sha256={sha}')


if __name__ == '__main__':
    main()
