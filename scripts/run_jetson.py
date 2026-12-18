#!/usr/bin/env python3
"""Foreground supervisor for an EventCamera session, including systemd --user."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/vlm'
LLAMA = Path.home() / 'llama.cpp/build/bin/llama-server'


def require_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('', port))


def stop(children):
    for child in reversed(children):
        if child.poll() is None:
            child.terminate()
    for child in reversed(children):
        try:
            child.wait(5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', choices=['tcp', 'c922', 'ov9782', 'synth'])
    parser.add_argument('--device', default='/dev/video0')
    parser.add_argument('--width', type=int, default=0)
    parser.add_argument('--height', type=int, default=0)
    parser.add_argument('--fps', type=int, default=0)
    parser.add_argument('--targets', default='')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--model-port', type=int, default=8081)
    parser.add_argument('--tcp-port', type=int, default=9000)
    parser.add_argument('--fast-only', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--no-vlm', dest='fast_only', action='store_true',
                        help='Run event processing, visual detection and tracking without VLM inference')
    parser.add_argument('--no-tune', action='store_true')
    parser.add_argument('--exposure', type=int, default=None)
    parser.add_argument('--focus', type=int, default=None)
    args = parser.parse_args()
    is_camera = args.source in ('c922', 'ov9782')
    if is_camera and not Path(args.device).is_char_device():
        parser.error(f'Camera unavailable: {args.device}')
    os.chdir(ROOT)
    weights = MODEL/'Qwen3.5-2B-Q4_K_M.gguf'
    projector = MODEL/'mmproj-Qwen3.5-2B-F16.gguf'
    files = [ROOT/'build/event_sim', ROOT/'models/yolov8n_fp16.engine']
    if not args.fast_only:
        files.extend([LLAMA, weights, projector])
    for path in files:
        if not path.is_file():
            parser.error(f'Missing: {path}')
    ports = [args.port]
    if args.source == 'tcp':
        ports.append(args.tcp_port)
    if not args.fast_only:
        ports.append(args.model_port)
    if len(set(ports)) != len(ports) or any(p < 1 or p > 65535 for p in ports):
        parser.error('Ports must be distinct integers from 1 to 65535')
    for port in ports:
        try:
            require_port(port)
        except OSError as exc:
            parser.error(f'Port {port} unavailable: {exc}')

    def shutdown(*_):
        raise SystemExit(0)

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, shutdown)
    children = []
    log_dir = Path(os.environ.get('EVENT_LOGS', ROOT/'logs')).resolve()
    if args.source == 'synth':
        log_dir = log_dir/'synth'
    url = f'http://127.0.0.1:{args.model_port}'
    with tempfile.TemporaryDirectory(prefix='event-live-') as runtime:
        os.environ.update(EVENT_RUNTIME=runtime, EVENT_LOGS=str(log_dir))
        try:
            if not args.fast_only:
                model = subprocess.Popen([
                    LLAMA, '-m', weights, '--mmproj', projector, '-ngl', '99',
                    '-c', '1024', '--parallel', '1', '--cache-ram', '0',
                    '--reasoning-budget', '0', '--port', str(args.model_port),
                    '--host', '127.0.0.1'])
                children.append(model)
                for _ in range(60):
                    if model.poll() is not None:
                        raise RuntimeError('llama-server exited on startup')
                    try:
                        with urllib.request.urlopen(url+'/health', timeout=1) as resp:
                            if json.load(resp)['status'] == 'ok':
                                break
                    except OSError:
                        pass
                    time.sleep(1)
                else:
                    raise RuntimeError('Model startup timeout')
            if args.source == 'c922' and not args.no_tune:
                tune = ['bash', str(ROOT / 'scripts/tune_c922.sh'), args.device]
                if args.exposure is not None:
                    tune.extend(['--exposure', str(args.exposure)])
                if args.focus is not None:
                    tune.extend(['--focus', str(args.focus)])
                res = subprocess.run(tune, check=False)
                if res.returncode != 0:
                    print('[WARN] tune_c922.sh exited non-zero; continuing with current camera controls',
                          file=sys.stderr, flush=True)
            fast = ['build/event_sim', '--source', args.device if is_camera else args.source,
                    '--port', str(args.port), '--tcp-port', str(args.tcp_port), '--cuda',
                    '--engine', 'models/yolov8n_fp16.engine']
            if args.source == 'c922':
                fast.extend([
                    '--width', str(args.width or 1280),
                    '--height', str(args.height or 720),
                    '--fps', str(args.fps or 60),
                ])
            elif args.source == 'ov9782':
                if args.width:
                    fast.extend(['--width', str(args.width)])
                if args.height:
                    fast.extend(['--height', str(args.height)])
                if args.fps:
                    fast.extend(['--fps', str(args.fps)])
            elif args.source == 'synth':
                fast.extend(['--trigger-pct', '0.4', '--fps', str(args.fps or 60)])
                if args.width:
                    fast.extend(['--width', str(args.width)])
                if args.height:
                    fast.extend(['--height', str(args.height)])
            if args.fast_only:
                fast.append('--no-export')
            if args.targets:
                fast.extend(['--targets', args.targets])
            children.append(subprocess.Popen(fast))
            for _ in range(100):
                if children[-1].poll() is not None:
                    raise RuntimeError('Vision pipeline exited during startup')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/api/stats', timeout=1) as r:
                        json.load(r)
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Preview startup timeout')
            if not args.fast_only:
                children.append(subprocess.Popen([
                    sys.executable, 'src/vlm_worker.py', '--runtime-dir', runtime,
                    '--log-dir', log_dir, '--stream-port', str(args.port), '--vlm-url', url]))
            while True:
                for child in children:
                    if child.poll() is not None:
                        raise RuntimeError(f'{child.args[0]} exited ({child.returncode})')
                time.sleep(.5)
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            stop(children)


if __name__ == '__main__':
    main()
