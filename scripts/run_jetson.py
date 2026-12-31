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
sys.path.insert(0, str(ROOT / 'scripts'))
from runtime_config import (
    DEFAULT_CANDIDATE_ENGINE,
    DEFAULT_SCHEDULE,
    DEFAULT_VLM_CTX,
    DEFAULT_VLM_MAX_TOKENS,
    DEFAULT_VLM_POLL_MS,
    resolve_engine_path,
    sha256_file,
    write_runtime_manifest,
)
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


VALID_SCHEDULES = ('always', 'event', 'adaptive')
VALID_TRACKERS = ('kalman', 'legacy')


def normalize_schedule(schedule: str) -> str:
    """Align --schedule with src/event_sim.cpp (always|event|adaptive); map deprecated 'legacy' -> 'event'."""
    s = schedule.strip().lower()
    if s == 'legacy':
        print("[WARN] --schedule legacy is deprecated; mapping explicitly to 'event'", file=sys.stderr, flush=True)
        return 'event'
    if s not in VALID_SCHEDULES:
        raise ValueError(f"Invalid --schedule '{schedule}'; expected one of {VALID_SCHEDULES} (or alias 'legacy')")
    return s


def object_ipc_name(args) -> str:
    """Deterministic abstract Unix socket name shared by event_sim and worker."""
    return f"eventcam-object-{args.port}"


def resolve_object_tracking(args) -> tuple[bool, str]:
    """Return (enabled, reason) for the experimental held-object pipeline.

    Object tracking requires the VLM worker; combining it with --no-vlm is
    explicitly disabled (never silently left half-enabled). Without
    --object-tracking the producer does no extra encoding and writes nothing.
    """
    if not getattr(args, 'object_tracking', False):
        return False, "disabled"
    if getattr(args, 'no_vlm', False):
        print("[WARN] --object-tracking disabled because the VLM worker is off (--no-vlm)",
              file=sys.stderr, flush=True)
        return False, "vlm_disabled_by_no_vlm"
    return True, "enabled"


def build_event_sim_cmd(args, engine_path: Path) -> tuple[list[str], float, str]:
    is_camera = args.source in ('c922', 'ov9782')
    eff_schedule = normalize_schedule(args.schedule)
    # Distinguish playback (0.5%) vs deploy default (2.0% live, 0.4% synth)
    eff_trigger_pct = args.trigger_pct if args.trigger_pct is not None else (0.4 if args.source == 'synth' else 2.0)
    cmd = [
        'build/event_sim',
        '--source', args.device if is_camera else args.source,
        '--port', str(args.port),
        '--tcp-port', str(args.tcp_port),
        '--cuda',
        '--engine', str(engine_path),
        '--schedule', eff_schedule,
        '--tracker-mode', args.tracker_mode,
        '--trigger-pct', str(eff_trigger_pct),
    ]
    enabled, _reason = resolve_object_tracking(args)
    if not args.no_vlm:
        cmd.extend(['--camera-id', args.device if is_camera else args.source])
    if enabled:
        # Memory-only IPC: no image-bearing JSONL is written to disk.
        cmd.extend(['--object-export', '--object-ipc', object_ipc_name(args)])
    else:
        # Explicitly disable the producer so no crop encoding happens at all.
        cmd.append('--no-object-export')
    if args.source == 'c922':
        cmd.extend([
            '--width', str(args.width or 1280),
            '--height', str(args.height or 720),
            '--fps', str(args.fps or 60),
        ])
    elif args.source == 'ov9782':
        if args.width:
            cmd.extend(['--width', str(args.width)])
        if args.height:
            cmd.extend(['--height', str(args.height)])
        if args.fps:
            cmd.extend(['--fps', str(args.fps)])
    elif args.source == 'synth':
        cmd.extend(['--fps', str(args.fps or 60)])
        if args.width:
            cmd.extend(['--width', str(args.width)])
        if args.height:
            cmd.extend(['--height', str(args.height)])
    if args.no_vlm:
        cmd.append('--no-export')
    if args.targets:
        cmd.extend(['--targets', args.targets])
    if getattr(args, 'pose_engine', ''):
        cmd.extend(['--pose-engine', str(args.pose_engine),
                    '--pose-every', str(getattr(args, 'pose_every', 2))])
    return cmd, eff_trigger_pct, eff_schedule


def build_worker_cmd(args, runtime, log_dir, url: str = "", object_ipc: str = "") -> list[str]:
    """Worker argv. Object tracking flags reach the worker only when enabled."""
    enabled, _reason = resolve_object_tracking(args)
    cmd = [
        sys.executable, 'src/vlm_worker.py', '--runtime-dir', str(runtime),
        '--log-dir', str(log_dir), '--stream-port', str(args.port),
        '--vlm-url', url or f'http://127.0.0.1:{args.model_port}',
        '--max-tokens', str(args.vlm_max_tokens), '--poll-ms', str(args.vlm_poll_ms),
        '--prompt-variant', args.prompt_variant,
        '--dedup-window-s', str(args.dedup_window_s),
    ]
    if args.audio_events:
        cmd.append('--audio-events')
    if args.no_evidence:
        cmd.append('--no-evidence')
    if args.fall_temporal:
        cmd.append('--fall-temporal')
    if getattr(args, 'scene_profile', ''):
        cmd += ['--scene-profile', str(args.scene_profile)]
    if enabled:
        cmd += ['--object-tracking', '--object-ipc', object_ipc or object_ipc_name(args)]
        if getattr(args, 'object_config', ''):
            cmd += ['--object-config', str(args.object_config)]
    return cmd


def build_manifest_extra(args, fast_cmd, worker_cmd, enabled: bool, reason: str,
                         engine_path: Path) -> dict:
    """Effective switches, model/version and exact subprocess commands per launch."""
    weights = MODEL / 'Qwen3.5-2B-Q4_K_M.gguf'
    projector = MODEL / 'mmproj-Qwen3.5-2B-F16.gguf'
    cfg_path = getattr(args, 'object_config', '') or ''
    model_info = None
    if not args.no_vlm:
        model_info = {
            'name': 'Qwen3.5-2B-Q4_K_M',
            'path': str(weights),
            'sha256': sha256_file(weights) if weights.is_file() else None,
            'projector': str(projector),
            'projector_sha256': sha256_file(projector) if projector.is_file() else None,
            'llama_server': str(LLAMA),
        }
    return {
        'width': args.width, 'height': args.height, 'fps': args.fps,
        'port': args.port, 'audio_events': args.audio_events,
        'object_tracking': bool(enabled),
        'object_tracking_requested': bool(getattr(args, 'object_tracking', False)),
        'object_tracking_disabled_reason': '' if enabled else reason,
        'object_config': cfg_path or None,
        'scene_profile': getattr(args, 'scene_profile', '') or None,
        'object_config_sha256': (sha256_file(Path(cfg_path)) if cfg_path and Path(cfg_path).is_file()
                                 else None),
        'object_ipc': (object_ipc_name(args) if enabled else None),
        'object_export': bool(enabled),
        'vlm_model': model_info,
        'python_version': sys.version.split()[0],
        'commands': {
            'event_sim': list(fast_cmd),
            'vlm_worker': list(worker_cmd) if worker_cmd else None,
        },
    }


def build_parser() -> argparse.ArgumentParser:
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
    parser.add_argument('--no-vlm', '--fast-only', dest='no_vlm', action='store_true',
                        help='Disable multimodal semantic analysis module (VLM)')
    parser.add_argument('--no-tune', action='store_true')
    parser.add_argument('--exposure', type=int, default=None)
    parser.add_argument('--focus', type=int, default=None)
    parser.add_argument('--engine', default=DEFAULT_CANDIDATE_ENGINE,
                        help='TensorRT engine path (default: YOLO11n-640 FP16; missing engine fails loudly)')
    parser.add_argument('--pose-engine', default='',
                        help='Optional YOLO11n-pose FP16 TensorRT engine for stick-figure limb/body tracking')
    parser.add_argument('--pose-every', type=int, default=2,
                        help='Run pose engine every N-th detection frame when a person is visible (default: 2)')
    parser.add_argument('--schedule', default=DEFAULT_SCHEDULE, choices=['always', 'event', 'adaptive', 'legacy'],
                        help="Detection scheduler aligned with event_sim.cpp ('legacy' maps explicitly to 'event')")
    parser.add_argument('--tracker-mode', default='kalman', choices=['kalman', 'legacy'],
                        help='Tracker mode (kept independent from --schedule)')
    parser.add_argument('--trigger-pct', type=float, default=None,
                        help='Deploy trigger threshold %% (default: 2.0 live, 0.4 synth; playback soak uses 0.5)')
    parser.add_argument('--vlm-max-tokens', type=int, default=DEFAULT_VLM_MAX_TOKENS)
    parser.add_argument('--vlm-poll-ms', type=float, default=DEFAULT_VLM_POLL_MS)
    parser.add_argument('--vlm-ctx', type=int, default=DEFAULT_VLM_CTX,
                        help='Isolated llama-server context size (formal default 1024; '
                             '4096 is required for large 3x480 review packets, see R3 report)')
    parser.add_argument('--manifest-out', default='')
    parser.add_argument('--audio-events', action='store_true',
                        help='C922 only: attach local YAMNet candidate labels to visual alerts')
    parser.add_argument('--no-evidence', action='store_true',
                        help='Isolated test mode: no NVMe snapshots/clips (alerts.jsonl still written)')
    parser.add_argument('--fall-temporal', action='store_true',
                        help='Experimental: per-person temporal fall state machine (off by default)')
    parser.add_argument('--dedup-window-s', type=float, default=10.0,
                        help='Same target/action ordinary alerts are not repeated within this window')
    parser.add_argument('--prompt-variant', choices=['current', 'original', 'hand-crop'],
                        default='current', help='Small-object VLM prompt variant for A/B/C comparison')
    parser.add_argument('--object-tracking', action='store_true',
                        help='Experimental Phase 5.1-A4: continuous held-object tracking + '
                             'memory-only IPC + async VLM re-review (off by default)')
    parser.add_argument('--object-config', default='',
                        help='Optional JSON overriding object tracking/review parameters')
    parser.add_argument('--scene-profile', default='',
                        help='Optional scene profile name (room/road/kitchen/corridor/general) '
                             'or JSON path to constrain VLM prompts and filter out-of-scene hallucinations')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.audio_events and (args.source != 'c922' or args.no_vlm):
        parser.error('--audio-events requires c922 with the alert worker enabled')
    if args.vlm_ctx < 512:
        parser.error('--vlm-ctx must be >= 512')
    object_tracking, object_tracking_reason = resolve_object_tracking(args)
    if args.object_config and not object_tracking:
        print(f"[WARN] --object-config ignored: object tracking disabled ({object_tracking_reason})",
              file=sys.stderr, flush=True)
    if object_tracking and args.object_config:
        try:
            cfg_data = json.loads(Path(args.object_config).read_text(encoding='utf-8'))
            if not isinstance(cfg_data, dict):
                parser.error('--object-config must contain a JSON object')
        except (OSError, ValueError) as exc:
            parser.error(f'--object-config unreadable: {exc}')
    is_camera = args.source in ('c922', 'ov9782')
    if is_camera and not Path(args.device).is_char_device():
        parser.error(f'Camera unavailable: {args.device}')
    os.chdir(ROOT)
    try:
        engine_path = resolve_engine_path(args.engine, ROOT)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    weights = MODEL/'Qwen3.5-2B-Q4_K_M.gguf'
    projector = MODEL/'mmproj-Qwen3.5-2B-F16.gguf'
    files = [ROOT/'build/event_sim', engine_path]
    if not args.no_vlm:
        files.extend([LLAMA, weights, projector])
    for path in files:
        if not path.is_file():
            parser.error(f'Missing: {path}')
    ports = [args.port]
    if args.source == 'tcp':
        ports.append(args.tcp_port)
    if not args.no_vlm:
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
            if not args.no_vlm:
                model = subprocess.Popen([
                    LLAMA, '-m', weights, '--mmproj', projector, '-ngl', '99',
                    '-c', str(args.vlm_ctx), '--parallel', '1', '--cache-ram', '0',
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
            fast, eff_trigger_pct, eff_schedule = build_event_sim_cmd(args, engine_path)
            worker_cmd = (build_worker_cmd(args, runtime, log_dir, url,
                                           object_ipc_name(args) if object_tracking else '')
                          if not args.no_vlm else None)
            manifest_path = Path(args.manifest_out) if args.manifest_out else (log_dir / 'runtime_manifest.json')
            manifest = write_runtime_manifest(
                manifest_path,
                root=ROOT,
                entrypoint='scripts/run_jetson.py',
                source=args.device if is_camera else args.source,
                engine_path=engine_path,
                schedule=eff_schedule,
                tracker=args.tracker_mode,
                trigger_pct=eff_trigger_pct,
                vlm_enabled=not args.no_vlm,
                vlm_ctx=args.vlm_ctx,
                vlm_max_tokens=args.vlm_max_tokens,
                vlm_poll_ms=args.vlm_poll_ms,
                extra=build_manifest_extra(args, fast, worker_cmd, object_tracking,
                                           object_tracking_reason, engine_path),
            )
            print(f"[RUN] object_tracking={manifest['object_tracking']} "
                  f"reason={manifest['object_tracking_disabled_reason']} "
                  f"object_ipc={manifest['object_ipc']} "
                  f"vlm={args.vlm_model_name if hasattr(args, 'vlm_model_name') else 'Qwen3.5-2B-Q4_K_M'} "
                  f"manifest={manifest_path}", flush=True)
            children.append(subprocess.Popen(fast))
            for _ in range(100):
                if children[-1].poll() is not None:
                    raise RuntimeError('Visual module exited during startup')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{args.port}/api/stats', timeout=1) as r:
                        json.load(r)
                    break
                except OSError:
                    time.sleep(.1)
            else:
                raise RuntimeError('Preview startup timeout')
            audio_child = None
            if args.audio_events:
                assets = Path.home() / '.local/share/eventcamera/audio-v1'
                audio_child = subprocess.Popen([
                    sys.executable, 'src/audio_events.py', '--assets', assets,
                    '--runtime-dir', runtime], env=dict(os.environ, PYTHONPATH=str(assets/'rt')))
                children.append(audio_child)
            if not args.no_vlm:
                children.append(subprocess.Popen(worker_cmd))
            while True:
                for child in children:
                    if child.poll() is not None:
                        if child is audio_child:
                            print('[WARN] audio unavailable; continuing visual monitoring', flush=True)
                            children.remove(child)
                            break
                        raise RuntimeError(f'{child.args[0]} exited ({child.returncode})')
                time.sleep(.5)
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                signal.signal(sig, signal.SIG_IGN)
            stop(children)


if __name__ == '__main__':
    main()
