#!/usr/bin/env python3
"""One-command bootstrap for running ALL THREE public Nitro Hugging Face repos together.

Downloads:
  1. RDWLabz/RDW-Hybrid          (engine binaries + server scripts)
  2. RDWLabz/Nitro-Specialists-R11 (native runtime bank pack `native_banks/` incl. `base` and promoted `cuwarm1`)
  3. RDWLabz/Nitro-35B-A3B-R11   (Nitro tokenizer + config; BF16 105 GB weights optional via --include-bf16)
  + the public base `.q4iq` IQ pack + PLE table + DFlash2 pack from `chenwainuo/Qwen4-35B-A3B-qwen4_fast`
    (byte-verified by SHA-256 — identical files used to train/benchmark R11 on RDW-Hybrid).

Then assembles `<dir>/runtime/` (models/, banks/, tokenizer/, bin/) so running:
  python3 RDW-Hybrid/run_stack.py
from `<dir>` starts the RDW-Hybrid native server with the public specialist router.

Requirements:
  - Linux x86_64, NVIDIA RTX 5090 (sm_120) or RTX 4090 (sm_89), >= 48 GB system RAM (PLE table lives in host RAM),
    CUDA 13 runtime libraries (cuBLAS 13: libcublas.so.13 + libcublasLt.so.13).
  - Python >= 3.10 with: pip install -U "huggingface_hub>=0.30" jinja2 "tokenizers>=0.20,<1.0" numpy
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HYBRID_REPO = 'RDWLabz/RDW-Hybrid'
SPEC_REPO = 'RDWLabz/Nitro-Specialists-R11'
NITRO_REPO = 'RDWLabz/Nitro-35B-A3B-R11'
PACK_REPO = 'chenwainuo/Qwen4-35B-A3B-qwen4_fast'

PACK_PINS = {
    'iq3_xxs/qwen4_iq.q4iq': '6e264dfdf96fd8486e46be767340aece189225e4cbec0c2c1e214ecc32d44215',
    'iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf': '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4',
    'iq3_xxs/dflash2_q4.q4iq': '315ed661c82d1be9ca05885bb631689ac075f2e732137939a26d355168d4d208',
    'tokenizer-compat/tokenizer.json': 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(16 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(str(Path(src).resolve()), str(dst))


def detect_arch():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True, timeout=15
        ).strip().splitlines()[0].strip()
        major = float(out)
        if major >= 10:
            return 'sm120'
        if major >= 8.9:
            return 'sm89'
        raise RuntimeError(f'GPU compute capability {out} is below the shipped sm_89 build (RTX 4090 sm_89 / RTX 5090 sm_120 supported)')
    except Exception as e:
        raise RuntimeError(f'could not auto-detect GPU arch ({e}); pass --arch sm120 or --arch sm89') from e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dir', default='./nitro-full-stack', help='install root directory')
    ap.add_argument('--arch', choices=['auto', 'sm120', 'sm89'], default='auto')
    ap.add_argument('--include-bf16', action='store_true', help='also download the 105 GB BF16 checkpoint into Nitro-35B-A3B-R11/')
    ap.add_argument('--skip-hash', action='store_true', help='skip re-hashing verified files (not recommended on first run)')
    args = ap.parse_args()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit('Install dependencies first: pip install -U "huggingface_hub>=0.30" jinja2 "tokenizers>=0.20,<1.0" numpy')

    root = Path(args.dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    arch = detect_arch() if args.arch == 'auto' else args.arch
    print(f'Install root: {root} | engine arch: {arch}', flush=True)

    hybrid_dir = Path(snapshot_download(
        HYBRID_REPO, local_dir=str(root / 'RDW-Hybrid'),
        allow_patterns=['bin/*', 'server/*', 'setup_stack.py', 'run_stack.py', 'smoke_test.py',
                        'README.md', 'LICENSE', 'LICENSE-APACHE-2.0', 'NOTICE'],
    ))
    spec_dir = Path(snapshot_download(
        SPEC_REPO, local_dir=str(root / 'Nitro-Specialists-R11'),
        allow_patterns=['native_banks/*', 'README.md', 'LICENSE', 'LICENSE-APACHE-2.0', 'NOTICE'],
    ))
    main_patterns = ['tiktoken.model', 'tokenizer_config.json', 'config.json', 'generation_config.json',
                     'README.md', 'LICENSE', 'LICENSE-APACHE-2.0', 'NOTICE']
    if args.include_bf16:
        main_patterns.append('*.safetensors')
        main_patterns.append('model.safetensors.index.json')
    nitro_dir = Path(snapshot_download(NITRO_REPO, local_dir=str(root / 'Nitro-35B-A3B-R11'), allow_patterns=main_patterns))
    pack_dir = Path(snapshot_download(PACK_REPO, local_dir=str(root / '_qwen4_fast_pack'), allow_patterns=list(PACK_PINS)))

    for rel, expected in PACK_PINS.items():
        p = pack_dir / rel
        stamp = p.with_suffix(p.suffix + '.verified-sha256')
        if args.skip_hash or (stamp.exists() and stamp.read_text().strip() == expected):
            print(f'OK (verified earlier): {rel}', flush=True)
            continue
        print(f'Hashing {rel} ({p.stat().st_size / 1e9:.2f} GB)...', flush=True)
        got = sha256_file(p)
        if got != expected:
            sys.exit(f'SHA-256 mismatch on {rel}: got {got}, expected {expected}')
        stamp.write_text(expected + '\n')
        print(f'OK sha256 {rel}', flush=True)

    runtime = root / 'runtime'
    for sub in ('models', 'banks', 'tokenizer', 'bin'):
        p = runtime / sub
        if p.is_symlink() or p.is_file():
            p.unlink()
        p.mkdir(parents=True, exist_ok=True)

    # 1) models/ from public IQ pack (3 exact files verified above)
    for name in ('qwen4_iq.q4iq', 'Qwen4-35B-A3B-ngram-IQ4_NL.gguf', 'dflash2_q4.q4iq'):
        link_or_copy(pack_dir / 'iq3_xxs' / name, runtime / 'models' / name)

    # 2) banks/ from repo 2 native_banks/
    nb_dir = spec_dir / 'native_banks'
    bank_files = sorted(p for p in nb_dir.iterdir() if p.is_file() and p.name != 'layout.json')
    for bf in bank_files:
        link_or_copy(bf, runtime / 'banks' / bf.name)
    if not (runtime / 'banks' / 'base').is_file() and not (runtime / 'banks' / 'base').exists():
        sys.exit('native_banks/base missing — download RDWLabz/Nitro-Specialists-R11 native_banks/ first')

    # 3) tokenizer/ from repo 3 + public pack tokenizer.json (verified exact token-ID parity with serving)
    link_or_copy(nitro_dir / 'tiktoken.model', runtime / 'tokenizer' / 'tiktoken.model')
    link_or_copy(nitro_dir / 'tokenizer_config.json', runtime / 'tokenizer' / 'tokenizer_config.json')
    link_or_copy(pack_dir / 'tokenizer-compat' / 'tokenizer.json', runtime / 'tokenizer' / 'tokenizer.json')

    # 4) bin/ binaries
    cuda_src = hybrid_dir / 'bin' / f'rdw-cuda-{arch}'
    shutil.copy2(cuda_src, runtime / 'bin' / 'rdw-cuda')
    shutil.copy2(hybrid_dir / 'bin' / 'rdw-sampled', runtime / 'bin' / 'rdw-sampled')
    os.chmod(runtime / 'bin' / 'rdw-cuda', 0o755)
    os.chmod(runtime / 'bin' / 'rdw-sampled', 0o755)

    # Convenience symlink so `python3 RDW-Hybrid/run_stack.py` finds runtime with zero arguments.
    default_rt = root / 'RDW-Hybrid' / 'runtime'
    if default_rt.is_symlink():
        default_rt.unlink()
        os.symlink(str(runtime), str(default_rt))

    manifest = {
        'arch': arch,
        'repos': [HYBRID_REPO, SPEC_REPO, NITRO_REPO],
        'base_pack_repo': PACK_REPO,
        'bank_count_excluding_base': len([p for p in bank_files if p.name != 'base']),
        'banks_dir': str(runtime / 'banks'),
    }
    (runtime / 'stack_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    print('\nSETUP COMPLETE — all 3 Nitro repos linked into', runtime, flush=True)
    print(f'Run:\n  python3 {hybrid_dir / "run_stack.py"} --port 8000', flush=True)
    print(f'Smoke test (in another shell):\n  python3 {hybrid_dir / "smoke_test.py"} --base-url http://127.0.0.1:8000', flush=True)


if __name__ == '__main__':
    main()
