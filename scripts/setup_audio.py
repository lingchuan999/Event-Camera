"""Install pinned audio assets in an isolated Jetson Python 3.10 directory."""
import hashlib
import json
import platform
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path


def fetch(url, sha, dst):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f'Checksum mismatch for {dst.name}')
    dst.write_bytes(data)


def main():
    if platform.machine() != 'aarch64' or sys.version_info[:2] != (3, 10):
        raise SystemExit('Requires Jetson aarch64 Python 3.10')
    target = Path.home() / '.local/share/eventcamera/audio-v1'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise SystemExit(f'Already exists: {target}')
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        root = Path(tmp) / 'assets'
        root.mkdir(mode=0o700)
        fetch('https://storage.googleapis.com/audioset/yamnet.tflite',
              'e193da5676a2fdb7a3702c10fba62aa27d76f64e4534467443811c1a2ff1667d',
              root / 'yamnet.tflite')
        fetch('https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv',
              'cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2',
              root / 'classes.csv')
        for name, version, sha in [
                ('numpy', '1.26.4', 'd209d8969599b27ad20994c8e41936ee0964e6da07478d6c35016bc386b66ad4'),
                ('tflite-runtime', '2.14.0', 'd38c6885f5e9673c11a61ccec5cad7c032ab97340718d26b17794137f398b780')]:
            with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json', timeout=30) as r:
                url = next(x['url'] for x in json.load(r)['urls'] if x['digests']['sha256'] == sha)
            wheel = Path(tmp) / 'wheel.zip'
            fetch(url, sha, wheel)
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(root / 'rt')
        root.rename(target)


if __name__ == '__main__':
    main()
