"""Optional C922 acoustic context. PCM lives in memory, never written to logs."""
import argparse
import csv
import json
import signal
import subprocess
import time
from collections import deque
from pathlib import Path

WINDOW = 15600
HOP = 7680


class Classifier:
    def __init__(self, assets):
        import numpy as np
        from tflite_runtime.interpreter import Interpreter
        self.np = np
        with (assets / 'classes.csv').open(encoding='utf-8') as f:
            self.labels = [row['display_name'] for row in csv.DictReader(f)]
        self.model = Interpreter(model_path=str(assets / 'yamnet.tflite'), num_threads=1)
        self.model.allocate_tensors()
        self.inp, = self.model.get_input_details()
        self.out, = self.model.get_output_details()
        if (tuple(self.inp['shape']) != (WINDOW,) or len(self.labels) != 521
                or tuple(self.out['shape']) != (1, 521)):
            raise ValueError('Unexpected YAMNet assets')

    def classify(self, mono):
        self.model.set_tensor(self.inp['index'], mono.astype(self.np.float32))
        self.model.invoke()
        scores = self.model.get_tensor(self.out['index'])[0]
        return [{'index': int(i), 'label': self.labels[i], 'score': round(float(scores[i]), 4)}
                for i in scores.argsort()[::-1][:5] if scores[i] >= 0.1]


def capture(assets, runtime, seconds):
    if 'C922 Pro Stream Webcam' not in Path('/proc/asound/Webcam/stream0').read_text():
        raise RuntimeError('No matching C922 audio interface')
    model = Classifier(assets)
    np = model.np
    history = deque(maxlen=24)
    dst = runtime / 'audio_events.json'
    tmp = dst.with_suffix('.tmp')
    cmd = ['arecord', '-q', '-D', 'hw:Webcam,0', '-f', 'S16_LE', '-r', '16000',
           '-c', '2', '-t', 'raw']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        start = time.monotonic()
        buf = b''
        while not seconds or time.monotonic() - start < seconds:
            data = proc.stdout.read(WINDOW * 4 - len(buf))
            end = time.monotonic()
            buf += data
            if len(buf) != WINDOW * 4:
                raise RuntimeError('C922 audio capture interrupted')
            mono = np.frombuffer(buf, dtype='<i2').reshape(-1, 2).mean(axis=1) / 32768.
            events = model.classify(mono)
            history.append(dict(end_ms=round(end * 1000), candidates=events))
            tmp.write_text(json.dumps(list(history)), encoding='utf-8')
            tmp.replace(dst)
            buf = buf[HOP * 4:]
    finally:
        proc.terminate()
        try:
            proc.wait(2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--runtime-dir', type=Path, required=True)
    parser.add_argument('--seconds', type=int, default=0)
    args = parser.parse_args()
    def stop(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    capture(args.assets, args.runtime_dir, args.seconds)
