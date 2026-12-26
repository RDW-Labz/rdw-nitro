#!/usr/bin/env python3
"""Launch the RDW-Hybrid native worker (`rdw-sampled`) and the public OpenAI server together.

Default expects the `runtime/` directory produced by `setup_stack.py` inside this repo folder
(or pass `--runtime /path/to/runtime`).
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_cuda_libdir():
    candidates = [
        os.environ.get('CUDA_LIB_DIR'),
        '/opt/cuda/lib64',
        '/usr/local/cuda-13.5/lib64',
        '/usr/local/cuda-13/lib64',
        '/usr/local/cuda/lib64',
    ]
    for d in candidates:
        if d and (Path(d) / 'libcublas.so.13').exists():
            return d
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    default_rt = HERE / 'runtime'
    ap.add_argument('--runtime', default=str(default_rt if default_rt.exists() else HERE.parent / 'runtime'))
    ap.add_argument('--host', default=os.environ.get('NITRO_HOST', '127.0.0.1'))
    ap.add_argument('--port', type=int, default=int(os.environ.get('NITRO_PORT', '8000')))
    ap.add_argument('--api-key', default=os.environ.get('NITRO_API_KEY'))
    ap.add_argument('--vram-reserve-mb', default=os.environ.get('NITRO_VRAM_RESERVE_MB', '6500'))
    ap.add_argument('--thinking-budget', type=int, default=int(os.environ.get('NITRO_THINKING_BUDGET', '8192')))
    args = ap.parse_args()

    runtime = Path(args.runtime).resolve()
    for rel in ('bin/rdw-sampled', 'bin/rdw-cuda', 'models/qwen4_iq.q4iq', 'banks/base'):
        p = runtime / rel
        if not p.exists():
            sys.exit(f'Missing {p} — run `python3 setup_stack.py --dir <install_dir>` first.')
    os.chmod(runtime / 'bin' / 'rdw-cuda', 0o755)
    os.chmod(runtime / 'bin' / 'rdw-sampled', 0o755)

    sock = f'/tmp/nitro-hybrid-{os.getpid()}.sock'
    Path(sock).unlink(missing_ok=True)

    env = dict(os.environ)
    env['NITRO_TOKENIZER_DIR'] = str(runtime / 'tokenizer')
    env['NITRO_MODELS_DIR'] = str(runtime / 'models')
    env['RDW_CUDA_BIN'] = str(runtime / 'bin' / 'rdw-cuda')
    env['NITRO_VRAM_RESERVE_MB'] = str(args.vram_reserve_mb)
    libdir = find_cuda_libdir()
    if libdir:
        env['LD_LIBRARY_PATH'] = libdir + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')

    print(f'Starting rdw-sampled (cwd={runtime})...', flush=True)
    worker = subprocess.Popen(
        [str(runtime / 'bin' / 'rdw-sampled'), sock],
        cwd=str(runtime), env=env, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )

    ready = threading.Event()

    def pump_worker_log():
        assert worker.stdout is not None
        for line in worker.stdout:
            line = line.rstrip('\n')
            print(f'[rdw-sampled] {line}', flush=True)
            if 'RDW_READY' in line:
                ready.set()

    lt = threading.Thread(target=pump_worker_log, daemon=True)
    lt.start()

    api = None

    def cleanup(*_):
        print('Shutting down RDW-Hybrid...', flush=True)
        for proc in (api, worker):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
        time.sleep(3)
        for proc in (api, worker):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        Path(sock).unlink(missing_ok=True)
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    t0 = time.time()
    while not ready.is_set():
        if worker.poll() is not None:
            sys.exit(f'rdw-sampled exited with code {worker.returncode} — see log above.')
        if Path(sock).is_socket():
            ready.set()
            break
        if time.time() - t0 > 900:
            cleanup()
        time.sleep(0.5)

    api_cmd = [
        sys.executable, '-B', str(HERE / 'server' / 'serve_openai.py'),
        '--sock', sock, '--tokenizer-dir', str(runtime / 'tokenizer'),
        '--host', args.host, '--port', str(args.port),
        '--thinking-budget', str(args.thinking_budget),
    ]
    if args.api_key:
        api_cmd += ['--api-key', args.api_key]
    print(f'Starting OpenAI HTTP server on {args.host}:{args.port}...', flush=True)
    api = subprocess.Popen(api_cmd, cwd=str(HERE))

    try:
        while True:
            if worker.poll() is not None:
                print(f'rdw-sampled exited rc={worker.returncode}', flush=True)
                cleanup()
            if api.poll() is not None:
                print(f'HTTP server exited rc={api.returncode}', flush=True)
                cleanup()
            time.sleep(2)
    except KeyboardInterrupt:
        cleanup()


if __name__ == '__main__':
    main()
