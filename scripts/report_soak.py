#!/usr/bin/env python3
"""Summarize a scripts/soak.py output directory. No third-party packages."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean, median


def describe(values):
    values = sorted(values)
    if not values:
        return {}
    return {key: round(val, 3) for key, val in [
        ('min', values[0]), ('mean', mean(values)), ('median', median(values)),
        ('p95', values[math.ceil(.95*len(values))-1]), ('max', values[-1])]}


def load_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(folder):
    samples = load_rows(folder/'samples.jsonl')
    alerts = load_rows(folder/'logs/alerts.jsonl')
    ok = [a for a in alerts if a['level'] != 'error']
    stats = (folder/'stats').read_text()
    fast = (folder/'fast').read_text()

    def values(pattern):
        return [float(x) for x in re.findall(pattern, stats)]

    ram = values(r'RAM (\d+)')
    fps = [s['fps'] for s in samples]
    latency = [a['end_to_end_s'] for a in ok if a.get('end_to_end_s') is not None]
    finished = re.search(r'Frames=(\d+) \| Elapsed=([\d.]+)s \| AvgFPS=([\d.]+)', fast)
    result = {
        'last_sample_s': round(samples[-1]['elapsed'],2) if samples else 0,
        'samples': len(fps),
        'fps': describe(fps),
        'samples_below_30': sum(f < 30 for f in fps),
        'detection_ms': describe([s['det_ms'] for s in samples if 'ACTIVE' in s['det_mode']]),
        'triggers': fast.count('[TRIGGER #'),
        'completed': len(alerts),
        'levels': dict(Counter(a['level'] for a in alerts)),
        'with_two_prior_frames': sum(a.get('past_frames') == 2 for a in alerts),
        'vlm_s': describe([a['latency_s'] for a in ok]),
        'end_to_end_s': describe(latency),
        'within_3s': sum(t <= 3 for t in latency),
        'ram_mib': describe(ram),
        'swap_mib': describe(values(r'SWAP (\d+)')),
        'gpu_pct': describe(values(r'GR3D_FREQ (\d+)%')),
        'junction_c': describe(values(r'tj@([\d.]+)C')),
        'power_w': describe([mw/1000 for mw in values(r'VDD_IN (\d+)mW')]),
    }
    if len(ram) > 180:
        result['ram_2nd_minute_median_mib'] = median(ram[60:120])
        result['ram_last_minute_median_mib'] = median(ram[-60:])
    if finished:
        result.update(frames=int(finished[1]), elapsed_s=float(finished[2]), mean_fps=float(finished[3]))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.folder), indent=2))
