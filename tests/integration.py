"""Isolated end-to-end test: CPU + TCP + real worker, deterministic VLM response."""
import csv
import io
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        rf = body['response_format']
        # Phase 4.8 C changed the default structured-output mode from the OpenAI wrapper
        # ({"type": "json_schema", "json_schema": {...}}) to the llama.cpp native form
        # ({"type": "json_object", "schema": {...}}) with per-field maxLength.
        # Accept either shape, and require the bounded schema when maxLength is present.
        if rf['type'] == 'json_schema':
            schema = rf['json_schema']['schema']
        elif rf['type'] == 'json_object':
            schema = rf['schema']
        else:
            raise AssertionError(f"unexpected response_format type: {rf['type']}")
        assert set(schema['required']) == {'target', 'action', 'description', 'level'}
        assert schema['properties']['level']['enum'] == ['normal', 'warn', 'alert']
        assert schema['additionalProperties'] is False
        result = {'target': '测试球', 'action': '移动', 'description': '模拟告警，仅供测试', 'level': 'alert'}
        data = json.dumps({'choices': [{'message': {'content': json.dumps(result)},
                                       'finish_reason': 'stop'}],
                           'usage': {'completion_tokens': 20}}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def get(port, path):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/{path}', timeout=5) as resp:
        return resp.read()


def unused_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def run(out):
    runtime = out/'run'
    logs = out/'logs'
    env = dict(os.environ, EVENT_RUNTIME=str(runtime), EVENT_LOGS=str(logs))
    api, tcp = unused_port(), unused_port()
    stub = HTTPServer(('127.0.0.1', 0), Stub)
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    fast = subprocess.Popen(['build/event_sim', '--source', 'tcp', '--port', str(api),
                             '--tcp-port', str(tcp), '--cpu', '--no-trt'], env=env)
    worker = subprocess.Popen(['python3', 'src/vlm_worker.py', '--vlm-url',
                               f'http://127.0.0.1:{stub.server_port}', '--runtime-dir', runtime,
                               '--log-dir', logs, '--stream-port', str(api)], env=env)
    try:
        for _ in range(80):
            try:
                sender = socket.create_connection(('127.0.0.1',tcp), timeout=2)
                break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError('TCP not ready')
        with sender:
            start = time.monotonic()
            fired = False
            n = 0
            while time.monotonic()-start < 13:
                image = np.zeros((120, 160, 3), np.uint8)
                cv2.circle(image, (n%120+16,60), 13, (70,210,250), -1)
                data = cv2.imencode('.jpg', image)[1].tobytes()
                sender.sendall(struct.pack('!I',len(data))+data)
                if not fired and time.monotonic()-start >= 6.5:
                    # Inject one trigger without depending on a real detection.
                    assert json.loads(get(api,'api/stats'))['trigger_count'] == 0
                    assert json.loads(get(api,'api/config?zone_x=0.2&zone_y=0.3'))['quiet_seconds'] > 0
                    assert json.loads(get(api,'api/config?reset_zone=1'))['quiet_seconds'] == 0
                    path = runtime/'triggers/trig_123_1.jpg'
                    path.write_bytes(data)
                    packet = dict(trigger_id=1, center=[.2,.3], trigger_ms=int(time.monotonic()*1000), image_path=str(path))
                    tmp = runtime/'test.tmp'
                    tmp.write_text(json.dumps(packet))
                    tmp.replace(runtime/'pending_trigger.json')
                    fired = True
                n += 1
                time.sleep(.04)
        alert = json.loads(get(api,'api/alerts'))[0]
        assert alert['level']=='alert' and alert['clip']=='trig_123_1'
        assert get(api,'snapshots/'+alert['image']) == (logs/'snapshots'/alert['image']).read_bytes()
        rows = list(csv.DictReader(io.StringIO(get(api,'clips/trig_123_1.csv').decode())))
        video = get(api,'clips/trig_123_1.mjpg')
        events = (logs/'clips/trig_123_1.events').read_bytes()
        assert int(rows[0]['relative_ms']) < -4600 and int(rows[-1]['relative_ms']) > 4600
        for row in rows:
            p = int(row['offset'])
            jpg = video[p:p+int(row['size'])]
            assert jpg[:2] == b'\xff\xd8' and jpg[-2:] == b'\xff\xd9'
            start = int(row['event_offset'])
            plane = zlib.decompress(events[start:start+int(row['event_size'])])
            assert len(plane) == int(row['width'])*int(row['height'])
            assert plane.count(1)==int(row['on']) and plane.count(255)==int(row['off'])
        print('Verified simulated alert, snapshot and',len(rows),'video + polarity frames')
    finally:
        for p in (worker,fast):
            p.terminate()
            try:
                p.wait(4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        stub.shutdown()
        stub.server_close()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as path:
        run(Path(path))
