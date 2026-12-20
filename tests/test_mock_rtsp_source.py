"""Tests for the isolated RTSP test source (tools/mock_rtsp_source.py).

Covers Annex-B parsing, access-unit grouping, RTP packetisation, credential redaction
and the fault-injection switches required by INTERFACE.md section 5.4. No camera and no
network listener are involved: the streaming path is exercised over a loopback socket.
"""
import base64
import importlib.util
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mock_rtsp_source",
                                              ROOT / "tools" / "mock_rtsp_source.py")
mock = importlib.util.module_from_spec(spec)
sys.modules["mock_rtsp_source"] = mock
spec.loader.exec_module(mock)


def make_annexb(units):
    """Build an Annex-B stream from a list of NAL payloads (without start codes)."""
    out = b""
    for nal in units:
        out += b"\x00\x00\x00\x01" + nal
    return out


class ParseTests(unittest.TestCase):
    def test_split_nals_handles_4_byte_start_codes(self):
        data = make_annexb([b"\x67\x01", b"\x68\x02", b"\x65\x03"])
        nals = mock.split_nals(data)
        self.assertEqual(len(nals), 3)
        self.assertEqual(nals[0], b"\x67\x01")
        self.assertEqual(nals[2], b"\x65\x03")

    def test_split_nals_handles_3_byte_start_codes(self):
        data = b"\x00\x00\x01" + b"\x67\x01" + b"\x00\x00\x01" + b"\x65\x02"
        nals = mock.split_nals(data)
        self.assertEqual([n[0] & 0x1F for n in nals], [7, 5])

    def test_group_access_units_by_aud(self):
        # AUD(9) + SPS(7) + PPS(8) + IDR(5), then AUD(9) + slice(1)
        data = make_annexb([b"\x09\x00", b"\x67\x01", b"\x68\x02", b"\x65\x03",
                            b"\x09\x00", b"\x41\x04"])
        units = mock.group_access_units(mock.split_nals(data))
        self.assertEqual(len(units), 2)
        self.assertEqual(len(units[0]), 4)
        self.assertEqual(len(units[1]), 2)

    def test_group_access_units_without_aud(self):
        data = make_annexb([b"\x65\x01", b"\x41\x02", b"\x41\x03"])
        units = mock.group_access_units(mock.split_nals(data))
        self.assertEqual(len(units), 3)

    def test_fixture_requires_sps_and_pps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.h264"
            path.write_bytes(make_annexb([b"\x65\x01"]))
            with self.assertRaises(SystemExit):
                mock.Fixture(str(path))

    def test_fixture_builds_sdp_with_sprop(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ok.h264"
            sps = b"\x67\xf4\x00\x1e\x90"
            pps = b"\x68\xce\x31"
            path.write_bytes(make_annexb([b"\x09\x00", sps, pps, b"\x65\x01"]))
            fx = mock.Fixture(str(path))
            sdp = fx.sdp("127.0.0.1")
            self.assertIn("H264/90000", sdp)
            self.assertIn("packetization-mode=1", sdp)
            self.assertIn(base64.b64encode(sps).decode(), sdp)
            self.assertIn(base64.b64encode(pps).decode(), sdp)
            self.assertIn("profile-level-id=f4001e", sdp)


class PacketizeTests(unittest.TestCase):
    def test_small_nal_is_single_packet(self):
        nal = b"\x65" + b"a" * 10
        packets = mock.packetize(nal, mtu=1400)
        self.assertEqual(packets, [nal])

    def test_large_nal_is_fragmented_as_fu_a(self):
        nal = b"\x65" + b"a" * 5000
        packets = mock.packetize(nal, mtu=100)
        self.assertGreater(len(packets), 1)
        # Every fragment carries the FU-A indicator (type 28) and the original type.
        for pkt in packets:
            self.assertEqual(pkt[0] & 0x1F, 28)
            self.assertEqual(pkt[1] & 0x1F, 5)
        self.assertTrue(packets[0][1] & 0x80, "first fragment must set S bit")
        self.assertTrue(packets[-1][1] & 0x40, "last fragment must set E bit")
        for pkt in packets[1:-1]:
            self.assertEqual(pkt[1] & 0xC0, 0)
        # Reassembled body must equal the original NAL minus its header byte.
        rebuilt = b"".join(p[2:] for p in packets)
        self.assertEqual(rebuilt, nal[1:])

    def test_fragmentation_preserves_nri(self):
        nal = b"\x65" + b"b" * 3000  # nal_ref_idc = 3
        packets = mock.packetize(nal, mtu=100)
        self.assertEqual(packets[0][0] & 0x60, nal[0] & 0x60)

    def test_rtp_header_fields(self):
        pkt = mock.rtp_packet(b"payload", seq=7, timestamp=90000, ssrc=0xDEADBEEF,
                              marker=True)
        b0, b1, seq, ts, ssrc = struct.unpack("!BBHII", pkt[:12])
        self.assertEqual(b0, 0x80)
        self.assertTrue(b1 & 0x80, "marker bit must be set")
        self.assertEqual(b1 & 0x7F, mock.RTP_PT)
        self.assertEqual(seq, 7)
        self.assertEqual(ts, 90000)
        self.assertEqual(ssrc, 0xDEADBEEF)
        self.assertEqual(pkt[12:], b"payload")

    def test_sequence_and_timestamp_wrap(self):
        pkt = mock.rtp_packet(b"x", seq=0xFFFF + 1, timestamp=0xFFFFFFFF + 1,
                              ssrc=1, marker=False)
        _b0, _b1, seq, ts, _ssrc = struct.unpack("!BBHII", pkt[:12])
        self.assertEqual(seq, 0)
        self.assertEqual(ts, 0)


class RedactionTests(unittest.TestCase):
    def test_url_userinfo_is_redacted(self):
        self.assertEqual(mock.redact_url("rtsp://cam:s3cret@10.0.0.5:554/s1"),
                         "rtsp://***@10.0.0.5:554/s1")

    def test_url_without_userinfo_is_unchanged(self):
        self.assertEqual(mock.redact_url("rtsp://10.0.0.5:554/s1"),
                         "rtsp://10.0.0.5:554/s1")

    def test_log_never_contains_password(self):
        import json as _json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            log = mock.Log(str(path), echo=False)
            try:
                log.emit("setup", uri=mock.redact_url("rtsp://cam:s3cret@h/s"))
            finally:
                log.close()
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("s3cret", text)
            record = _json.loads(text.strip())
            self.assertEqual(record["event"], "setup")


class AuthTests(unittest.TestCase):
    def test_challenge_then_accept(self):
        auth = mock.Auth("cam", "s3cret")
        challenge, nonce = auth.challenge()
        self.assertIn('Digest realm="EventCameraMock"', challenge)
        import hashlib
        ha1 = hashlib.md5(b"cam:EventCameraMock:s3cret").hexdigest()
        ha2 = hashlib.md5(b"DESCRIBE:rtsp://h/s").hexdigest()
        response = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
        headers = {"authorization": f'Digest username="cam", realm="EventCameraMock", '
                                   f'nonce="{nonce}", uri="rtsp://h/s", response="{response}"'}
        self.assertTrue(auth.check("DESCRIBE", "rtsp://h/s", headers, nonce))

    def test_wrong_password_rejected(self):
        auth = mock.Auth("cam", "s3cret")
        _challenge, nonce = auth.challenge()
        import hashlib
        ha1 = hashlib.md5(b"cam:EventCameraMock:wrong").hexdigest()
        ha2 = hashlib.md5(b"DESCRIBE:rtsp://h/s").hexdigest()
        response = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
        headers = {"authorization": f'Digest username="cam", nonce="{nonce}", '
                                   f'uri="rtsp://h/s", response="{response}"'}
        self.assertFalse(auth.check("DESCRIBE", "rtsp://h/s", headers, nonce))

    def test_basic_auth(self):
        auth = mock.Auth("cam", "s3cret")
        token = base64.b64encode(b"cam:s3cret").decode()
        self.assertTrue(auth.check("DESCRIBE", "rtsp://h/s",
                                   {"authorization": f"Basic {token}"}, None))
        bad = base64.b64encode(b"cam:nope").decode()
        self.assertFalse(auth.check("DESCRIBE", "rtsp://h/s",
                                    {"authorization": f"Basic {bad}"}, None))

    def test_missing_header_rejected(self):
        auth = mock.Auth("cam", "s3cret")
        self.assertFalse(auth.check("DESCRIBE", "rtsp://h/s", {}, None))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StreamTests(unittest.TestCase):
    """End-to-end exercise of the streaming path over loopback."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fixture = Path(self.tmp.name) / "fx.h264"
        sps = b"\x67\xf4\x00\x1e\x90"
        pps = b"\x68\xce\x31"
        units = []
        for i in range(20):
            units.append(b"\x09\x00")
            if i % 5 == 0:
                units.extend([sps, pps])
                units.append(b"\x65" + bytes([i]) * 200)
            else:
                units.append(b"\x41" + bytes([i]) * 200)
        self.fixture.write_bytes(make_annexb(units))

    def tearDown(self):
        self.tmp.cleanup()

    def _serve(self, **kwargs):
        port = free_port()
        opts = mock.argparse.Namespace(
            fixture=str(self.fixture), host="127.0.0.1", port=port, path="test",
            fps=25, max_seconds=kwargs.get("max_seconds", 3.0), once=True,
            user=kwargs.get("user", ""), password=kwargs.get("password", ""),
            log="", quiet=True, stall_after=kwargs.get("stall_after", 0.0),
            drop_after=kwargs.get("drop_after", 0.0),
            freeze_after=kwargs.get("freeze_after", 0.0),
            ts_backward_after=kwargs.get("ts_backward_after", 0.0),
            refuse_after=kwargs.get("refuse_after", 0.0))
        fx = mock.Fixture(opts.fixture)
        log = mock.Log("", echo=False)
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((opts.host, opts.port))
        srv.listen(1)
        box = {}

        def run():
            sock, addr = srv.accept()
            box["session"] = mock.Session(sock, addr, opts, fx, log, time.monotonic())
            box["session"].run()
            srv.close()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return port, t, box

    @staticmethod
    def _rtsp(sock, text):
        sock.sendall(text.encode("latin-1"))

    @staticmethod
    def _read_response(sock, buf=b""):
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        return head.decode("latin-1"), rest

    def test_describe_returns_sdp(self):
        port, t, _box = self._serve()
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self._rtsp(sock, "DESCRIBE rtsp://127.0.0.1/test RTSP/1.0\r\nCSeq: 1\r\n\r\n")
        head, _ = self._read_response(sock)
        self.assertIn("200 OK", head)
        self.assertIn("application/sdp", head)
        sock.close()
        t.join(timeout=5)

    def test_unauthenticated_request_gets_401(self):
        port, t, _box = self._serve(user="cam", password="s3cret")
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self._rtsp(sock, "OPTIONS rtsp://127.0.0.1/test RTSP/1.0\r\nCSeq: 1\r\n\r\n")
        head, _ = self._read_response(sock)
        self.assertIn("401", head)
        self.assertIn("WWW-Authenticate", head)
        sock.close()
        t.join(timeout=5)

    def test_play_streams_interleaved_rtp(self):
        port, t, _box = self._serve(max_seconds=2.0)
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self._rtsp(sock, "SETUP rtsp://127.0.0.1/test RTSP/1.0\r\nCSeq: 1\r\n"
                         "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n")
        head, rest = self._read_response(sock)
        self.assertIn("200 OK", head)
        self._rtsp(sock, "PLAY rtsp://127.0.0.1/test RTSP/1.0\r\nCSeq: 2\r\n\r\n")
        deadline = time.time() + 6
        data = rest
        frames = 0
        while time.time() < deadline and frames < 5:
            while len(data) < 4:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                data += chunk
            if data[:1] != b"$":
                head, data = self._read_response(sock, data)
                if not head:
                    break
                continue
            length = struct.unpack("!H", data[2:4])[0]
            while len(data) < 4 + length:
                chunk = sock.recv(8192)
                if not chunk:
                    break
                data += chunk
            if len(data) < 4 + length:
                break
            data = data[4 + length:]
            frames += 1
        self.assertGreaterEqual(frames, 1, "no interleaved RTP frames received")
        sock.close()
        t.join(timeout=5)

    def test_drop_after_ends_stream(self):
        port, t, box = self._serve(max_seconds=10.0, drop_after=0.5)
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
        self._rtsp(sock, "SETUP rtsp://127.0.0.1/test RTSP/1.0\r\nCSeq: 1\r\n"
                         "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n")
        self._read_response(sock)
        self._rtsp(sock, "PLAY rtsp://127.0.0.1/test RTSP/1.0\r\nCSeq: 2\r\n\r\n")
        try:
            t.join(timeout=8)
            self.assertFalse(t.is_alive(), "session did not end after --drop-after")
        finally:
            sock.close()


if __name__ == "__main__":
    unittest.main()
