#!/usr/bin/env python3
"""Isolated RTSP test source for EventCamera Phase 5.0 (standard library only).

Serves a looping Annex-B H.264 elementary stream over RTSP (RFC 2326) with the
RTP/H.264 payload (RFC 6184), using either UDP unicast or TCP interleaved
transport.  No camera, no network hardware and no system packages are needed,
so the ingest path can be validated before an outdoor camera is purchased.

Fault injection (for disconnect / offline / timestamp tests):
  --stall-after SEC         stop sending RTP but keep the RTSP session open
  --drop-after SEC          close the transport (simulates link loss)
  --freeze-after SEC        resend the same access unit (duplicate old frames)
  --ts-backward-after SEC   step the RTP timestamp backwards once
  --refuse-after SEC        answer new connections with 503 Service Unavailable

Credentials are never written to logs: userinfo in a URL and any Authorization
header are redacted before logging.

Fixture generation (on a host with GStreamer x264enc):
  gst-launch-1.0 -q videotestsrc num-buffers=150 ! \\
      video/x-raw,width=640,height=360,framerate=25/1 ! \\
      x264enc key-int-max=25 speed-preset=ultrafast ! h264parse config-interval=-1 ! \\
      video/x-h264,stream-format=byte-stream,alignment=au ! filesink location=fixture.h264
"""
import argparse
import base64
import binascii
import hashlib
import json
import os
import re
import socket
import struct
import sys
import threading
import time

RTP_PT = 96
CLOCK_RATE = 90000
MAX_PAYLOAD = 1400
START_CODE = re.compile(rb"\x00\x00\x01")


# --------------------------------------------------------------------------
# Annex-B parsing
# --------------------------------------------------------------------------
def split_nals(data):
    """Split an Annex-B byte stream into raw NAL units (start codes removed)."""
    marks = []
    for m in START_CODE.finditer(data):
        s = m.start()
        if s > 0 and data[s - 1] == 0:
            s -= 1  # 4-byte start code
        marks.append((s, m.end()))
    nals = []
    for i, (_, payload_start) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else len(data)
        nal = data[payload_start:end]
        if nal:
            nals.append(nal)
    return nals


def group_access_units(nals):
    """Group NAL units into access units, using AUD (type 9) when present."""
    has_aud = any((n[0] & 0x1F) == 9 for n in nals)
    units, cur = [], []
    for nal in nals:
        t = nal[0] & 0x1F
        if has_aud:
            if t == 9 and cur:
                units.append(cur)
                cur = []
        elif t in (1, 5) and any((x[0] & 0x1F) in (1, 5) for x in cur):
            units.append(cur)
            cur = []
        cur.append(nal)
    if cur:
        units.append(cur)
    return units


class Fixture:
    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        nals = split_nals(data)
        if not nals:
            raise SystemExit(f"no NAL units found in {path}")
        self.units = group_access_units(nals)
        if not self.units:
            raise SystemExit(f"no access units found in {path}")
        self.sps = next((n for n in nals if (n[0] & 0x1F) == 7), None)
        self.pps = next((n for n in nals if (n[0] & 0x1F) == 8), None)
        if self.sps is None or self.pps is None:
            raise SystemExit(f"{path} has no SPS/PPS; cannot build an SDP")
        self.profile_level_id = self.sps[1:4].hex()

    def sdp(self, host):
        sprop = "%s,%s" % (
            base64.b64encode(self.sps).decode(),
            base64.b64encode(self.pps).decode(),
        )
        return (
            "v=0\r\n"
            f"o=- 0 0 IN IP4 {host}\r\n"
            "s=EventCamera Mock RTSP\r\n"
            f"c=IN IP4 {host}\r\n"
            "t=0 0\r\n"
            f"m=video 0 RTP/AVP {RTP_PT}\r\n"
            f"a=rtpmap:{RTP_PT} H264/{CLOCK_RATE}\r\n"
            f"a=fmtp:{RTP_PT} packetization-mode=1;"
            f"profile-level-id={self.profile_level_id};sprop-parameter-sets={sprop}\r\n"
            "a=control:streamid=0\r\n"
        )


# --------------------------------------------------------------------------
# RTP
# --------------------------------------------------------------------------
def packetize(nal, mtu=MAX_PAYLOAD):
    """RFC 6184: single NAL unit packet, or FU-A fragments for large NALs."""
    if len(nal) <= mtu:
        return [nal]
    header = nal[0]
    nri = header & 0x60
    nal_type = header & 0x1F
    body = nal[1:]
    fu_indicator = nri | 28
    out, off = [], 0
    while off < len(body):
        chunk = body[off:off + mtu - 2]
        first = off == 0
        last = off + len(chunk) >= len(body)
        fu_header = (0x80 if first else 0) | (0x40 if last else 0) | nal_type
        out.append(bytes([fu_indicator, fu_header]) + chunk)
        off += len(chunk)
    return out


def rtp_packet(payload, seq, timestamp, ssrc, marker):
    b0 = 0x80  # V=2, P=0, X=0, CC=0
    b1 = (0x80 if marker else 0) | RTP_PT
    return struct.pack("!BBHII", b0, b1, seq & 0xFFFF, timestamp & 0xFFFFFFFF, ssrc) + payload


def rtcp_sender_report(ssrc, timestamp, packets, octets):
    ntp = time.time() + 2208988800
    ntp_msw = int(ntp)
    ntp_lsw = int((ntp - ntp_msw) * (1 << 32))
    body = struct.pack("!IIIIII", ssrc, ntp_msw, ntp_lsw, timestamp & 0xFFFFFFFF,
                       packets & 0xFFFFFFFF, octets & 0xFFFFFFFF)
    return struct.pack("!BBH", 0x80, 200, len(body) // 4) + body


# --------------------------------------------------------------------------
# Logging (credential-safe)
# --------------------------------------------------------------------------
class Log:
    def __init__(self, path, echo):
        self.echo = echo
        self.lock = threading.Lock()
        self.fh = open(path, "a", encoding="utf-8") if path else None

    def close(self):
        with self.lock:
            if self.fh is not None:
                try:
                    self.fh.close()
                finally:
                    self.fh = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def emit(self, event, **fields):
        record = {"ts_unix": round(time.time(), 6), "event": event}
        record.update(fields)
        line = json.dumps(record, ensure_ascii=False)
        with self.lock:
            if self.fh:
                self.fh.write(line + "\n")
                self.fh.flush()
            if self.echo:
                print(line, flush=True)


def redact_url(url):
    """Strip userinfo from an RTSP URL so credentials never reach a log."""
    if "@" in url:
        head, _, tail = url.partition("@")
        scheme, _, _ = head.partition("://")
        return f"{scheme}://***@{tail}" if scheme else f"***@{tail}"
    return url


# --------------------------------------------------------------------------
# Digest / Basic authentication
# --------------------------------------------------------------------------
class Auth:
    def __init__(self, user, password, realm="EventCameraMock"):
        self.user = user
        self.password = password
        self.realm = realm

    def challenge(self):
        nonce = binascii.hexlify(os.urandom(16)).decode()
        return (f'Digest realm="{self.realm}", nonce="{nonce}", qop="auth", algorithm=MD5'), nonce

    def check(self, method, uri, headers, nonce):
        value = headers.get("authorization", "")
        if not value:
            return False
        scheme, _, rest = value.partition(" ")
        if scheme.lower() == "basic":
            try:
                raw = base64.b64decode(rest.strip()).decode("utf-8", "replace")
            except Exception:
                return False
            user, _, password = raw.partition(":")
            return user == self.user and password == self.password
        if scheme.lower() != "digest":
            return False
        params = dict(re.findall(r'(\w+)="?([^",]+)"?', rest))
        if params.get("username") != self.user:
            return False
        ha1 = hashlib.md5(f"{self.user}:{self.realm}:{self.password}".encode()).hexdigest()
        ha2 = hashlib.md5(f"{method}:{params.get('uri', uri)}".encode()).hexdigest()
        if params.get("qop"):
            expect = hashlib.md5(
                f"{ha1}:{params.get('nonce')}:{params.get('nc')}:"
                f"{params.get('cnonce')}:{params.get('qop')}:{ha2}".encode()
            ).hexdigest()
        else:
            expect = hashlib.md5(f"{ha1}:{params.get('nonce')}:{ha2}".encode()).hexdigest()
        return expect == params.get("response")


# --------------------------------------------------------------------------
# Session
# --------------------------------------------------------------------------
class Session:
    def __init__(self, sock, addr, opts, fixture, log, started):
        self.sock = sock
        self.addr = addr
        self.opts = opts
        self.fixture = fixture
        self.log = log
        self.started = started
        self.session_id = binascii.hexlify(os.urandom(8)).decode()
        self.transport = None
        self.interleaved = (0, 1)
        self.client_ports = None
        self.server_ports = None
        self.udp = None
        self.sender = None
        self.stop = threading.Event()
        self.seq = 0
        self.ssrc = struct.unpack("!I", os.urandom(4))[0]
        self.ts = 0
        self.packets = 0
        self.octets = 0
        self.dropped = False
        self.auth = Auth(opts.user, opts.password) if opts.user else None
        self.nonce = None
        self.authed = False

    # -- request I/O -------------------------------------------------------
    def read_request(self):
        """Read one RTSP request, transparently skipping interleaved RTP/RTCP.

        In TCP interleaved mode the client also sends RTCP receiver reports on
        the same socket, framed as '$' + channel + 16-bit length.  Treating
        those frames as RTSP requests would desynchronise the parser and tear
        the session down mid-stream.
        """
        buf = b""
        while True:
            while b"\r\n\r\n" not in buf:
                chunk = self.sock.recv(4096)
                if not chunk:
                    return None
                buf += chunk
                if len(buf) > 65536:
                    return None
            if buf[:1] == b"$":
                if len(buf) < 4:
                    chunk = self.sock.recv(4096)
                    if not chunk:
                        return None
                    buf += chunk
                    continue
                length = struct.unpack("!H", buf[2:4])[0]
                need = 4 + length
                while len(buf) < need:
                    chunk = self.sock.recv(4096)
                    if not chunk:
                        return None
                    buf += chunk
                buf = buf[need:]
                continue
            break
        head, _, rest = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        body = rest
        need = int(headers.get("content-length", "0") or 0)
        while len(body) < need:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            body += chunk
        return lines[0], headers, body

    def respond(self, code, reason, cseq, headers=None, body=b""):
        out = [f"RTSP/1.0 {code} {reason}", f"CSeq: {cseq}"]
        for k, v in (headers or {}).items():
            out.append(f"{k}: {v}")
        if body:
            out.append(f"Content-Length: {len(body)}")
        out.append("")
        out.append("")
        try:
            self.sock.sendall("\r\n".join(out).encode("latin-1") + body)
        except OSError:
            pass

    # -- transport ---------------------------------------------------------
    def allocate_udp(self):
        for _ in range(40):
            port = 30000 + (int.from_bytes(os.urandom(2), "big") % 20000)
            port -= port % 2
            try:
                rtp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                rtp.bind(("0.0.0.0", port))
                rtcp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                rtcp.bind(("0.0.0.0", port + 1))
                self.udp = (rtp, rtcp)
                self.server_ports = (port, port + 1)
                return True
            except OSError:
                continue
        return False

    def setup_transport(self, header):
        low = header.lower()
        if "rtp/avp/tcp" in low or "interleaved=" in low:
            m = re.search(r"interleaved=(\d+)-(\d+)", low)
            if m:
                self.interleaved = (int(m.group(1)), int(m.group(2)))
            self.transport = "tcp"
            return f"RTP/AVP/TCP;unicast;interleaved={self.interleaved[0]}-{self.interleaved[1]}"
        m = re.search(r"client_port=(\d+)-(\d+)", low)
        if not m:
            return None
        self.client_ports = (int(m.group(1)), int(m.group(2)))
        if not self.allocate_udp():
            return None
        self.transport = "udp"
        return (f"RTP/AVP;unicast;client_port={self.client_ports[0]}-{self.client_ports[1]};"
                f"server_port={self.server_ports[0]}-{self.server_ports[1]};ssrc={self.ssrc:08X}")

    def send_rtp(self, packet):
        if self.transport == "tcp":
            frame = b"$" + bytes([self.interleaved[0]]) + struct.pack("!H", len(packet)) + packet
            try:
                self.sock.sendall(frame)
                return True
            except OSError:
                return False
        try:
            self.udp[0].sendto(packet, (self.addr[0], self.client_ports[0]))
            return True
        except OSError:
            return False

    def send_rtcp(self, packet):
        if self.transport == "tcp":
            frame = b"$" + bytes([self.interleaved[1]]) + struct.pack("!H", len(packet)) + packet
            try:
                self.sock.sendall(frame)
            except OSError:
                pass
            return
        try:
            self.udp[1].sendto(packet, (self.addr[0], self.client_ports[1]))
        except OSError:
            pass

    def drain(self):
        """Consume client RTCP on the UDP socket so its buffer never fills up.

        In TCP interleaved mode the request loop already skips interleaved
        frames, so no competing reader is started on the shared socket.
        """
        if self.transport != "udp" or not self.udp:
            return
        try:
            self.udp[1].setblocking(False)
        except Exception:
            return
        while not self.stop.is_set():
            try:
                self.udp[1].recv(2048)
            except (BlockingIOError, OSError):
                time.sleep(0.2)
            except Exception:
                return

    # -- streaming ---------------------------------------------------------
    def stream(self):
        opts = self.opts
        fps = opts.fps
        step = CLOCK_RATE // fps
        units = self.fixture.units
        idx = 0
        deadline = time.monotonic()
        start = time.monotonic()
        frozen = None
        backward_done = False
        last_rtcp = time.monotonic()
        stalled = False
        self.log.emit("stream_start", session=self.session_id, transport=self.transport,
                      fps=fps, units=len(units), client=self.addr[0])
        try:
            while not self.stop.is_set():
                elapsed = time.monotonic() - start
                if opts.max_seconds and elapsed >= opts.max_seconds:
                    self.log.emit("stream_end", session=self.session_id, reason="max_seconds")
                    break
                if opts.drop_after and elapsed >= opts.drop_after:
                    self.log.emit("fault_drop", session=self.session_id, elapsed=round(elapsed, 3))
                    # Simulate a real link loss: the client must see a broken transport,
                    # not merely a stream that stopped sending. Tear the session down so
                    # the reader is forced onto its reconnect path.
                    self.dropped = True
                    self.stop.set()
                    try:
                        self.sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    break
                if opts.stall_after and elapsed >= opts.stall_after:
                    if not stalled:
                        stalled = True
                        self.log.emit("fault_stall", session=self.session_id, elapsed=round(elapsed, 3))
                    time.sleep(0.2)
                    continue
                if opts.freeze_after and elapsed >= opts.freeze_after:
                    if frozen is None:
                        frozen = units[idx % len(units)]
                        self.log.emit("fault_freeze", session=self.session_id, elapsed=round(elapsed, 3))
                    unit = frozen
                else:
                    unit = units[idx % len(units)]
                    idx += 1
                if opts.ts_backward_after and elapsed >= opts.ts_backward_after and not backward_done:
                    backward_done = True
                    self.ts -= step * 5
                    self.log.emit("fault_ts_backward", session=self.session_id,
                                  new_ts=self.ts & 0xFFFFFFFF)
                nals = [n for n in unit if (n[0] & 0x1F) != 9]  # AUD is not needed on the wire
                packets = []
                for nal in nals:
                    packets.extend(packetize(nal))
                if not packets:
                    deadline += 1.0 / fps
                    continue
                for i, payload in enumerate(packets):
                    marker = i == len(packets) - 1
                    pkt = rtp_packet(payload, self.seq, self.ts, self.ssrc, marker)
                    if not self.send_rtp(pkt):
                        self.log.emit("transport_closed", session=self.session_id)
                        return
                    self.seq += 1
                    self.packets += 1
                    self.octets += len(payload)
                self.ts += step
                now = time.monotonic()
                if now - last_rtcp >= 2.0:
                    last_rtcp = now
                    self.send_rtcp(rtcp_sender_report(self.ssrc, self.ts, self.packets, self.octets))
                deadline += 1.0 / fps
                sleep = deadline - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    deadline = time.monotonic()
        except Exception as exc:  # keep the session log honest about failures
            self.log.emit("stream_error", session=self.session_id,
                          error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.log.emit("stream_stop", session=self.session_id, packets=self.packets,
                          octets=self.octets, elapsed=round(time.monotonic() - start, 3))

    def close_transport(self):
        if self.udp:
            for s in self.udp:
                try:
                    s.close()
                except OSError:
                    pass
            self.udp = None

    # -- request loop ------------------------------------------------------
    def run(self):
        try:
            while True:
                req = self.read_request()
                if req is None:
                    break
                line, headers, _ = req
                parts = line.split()
                if len(parts) < 3:
                    break
                method, uri = parts[0].upper(), parts[1]
                cseq = headers.get("cseq", "0")
                if self.opts.refuse_after and time.monotonic() - self.started >= self.opts.refuse_after:
                    self.respond(503, "Service Unavailable", cseq)
                    self.log.emit("refused", method=method, uri=redact_url(uri))
                    break
                if self.auth and not self.authed:
                    if not headers.get("authorization"):
                        challenge, self.nonce = self.auth.challenge()
                        self.respond(401, "Unauthorized", cseq,
                                     {"WWW-Authenticate": challenge})
                        self.log.emit("auth_challenge", method=method)
                        continue
                    if not self.auth.check(method, uri, headers, self.nonce):
                        self.respond(401, "Unauthorized", cseq,
                                     {"WWW-Authenticate": self.auth.challenge()[0]})
                        self.log.emit("auth_failed", method=method, uri=redact_url(uri))
                        continue
                    self.authed = True
                    self.log.emit("auth_ok", method=method)

                if method == "OPTIONS":
                    self.respond(200, "OK", cseq,
                                 {"Public": "OPTIONS, DESCRIBE, SETUP, PLAY, PAUSE, TEARDOWN, GET_PARAMETER"})
                elif method == "DESCRIBE":
                    body = self.fixture.sdp(self.addr[0]).encode()
                    self.respond(200, "OK", cseq,
                                 {"Content-Type": "application/sdp",
                                  "Content-Base": f"{uri.rstrip('/')}/"}, body)
                elif method == "SETUP":
                    reply = self.setup_transport(headers.get("transport", ""))
                    if reply is None:
                        self.respond(461, "Unsupported Transport", cseq)
                        continue
                    self.respond(200, "OK", cseq,
                                 {"Transport": reply,
                                  "Session": f"{self.session_id};timeout=60"})
                    self.log.emit("setup", session=self.session_id, transport=self.transport)
                elif method == "PLAY":
                    self.respond(200, "OK", cseq,
                                 {"Session": self.session_id,
                                  "RTP-Info": f"url={uri};seq={self.seq};rtptime={self.ts}"})
                    if self.sender is None:
                        self.sender = threading.Thread(target=self.stream, daemon=True)
                        self.sender.start()
                        threading.Thread(target=self.drain, daemon=True).start()
                elif method == "PAUSE":
                    self.respond(200, "OK", cseq, {"Session": self.session_id})
                elif method == "GET_PARAMETER":
                    self.respond(200, "OK", cseq, {"Session": self.session_id})
                elif method == "TEARDOWN":
                    self.respond(200, "OK", cseq, {"Session": self.session_id})
                    break
                else:
                    self.respond(501, "Not Implemented", cseq)
        except OSError:
            pass
        finally:
            self.stop.set()
            if self.sender is not None:
                self.sender.join(timeout=2.0)
            self.close_transport()
            try:
                self.sock.close()
            except OSError:
                pass
            self.log.emit("session_closed", session=self.session_id)


def main():
    p = argparse.ArgumentParser(description="Isolated RTSP test source (H.264)")
    p.add_argument("--fixture", required=True, help="Annex-B .h264 file to loop")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8554)
    p.add_argument("--path", default="test")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--once", action="store_true", help="serve a single session then exit")
    p.add_argument("--user", default="", help="require authentication with this user")
    p.add_argument("--password", default="")
    p.add_argument("--log", default="", help="JSONL event log path")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--stall-after", type=float, default=0.0)
    p.add_argument("--drop-after", type=float, default=0.0)
    p.add_argument("--freeze-after", type=float, default=0.0)
    p.add_argument("--ts-backward-after", type=float, default=0.0)
    p.add_argument("--refuse-after", type=float, default=0.0)
    opts = p.parse_args()
    if opts.fps < 1 or opts.fps > 120:
        raise SystemExit("--fps must be between 1 and 120")

    fixture = Fixture(opts.fixture)
    log = Log(opts.log or "", not opts.quiet)
    log.emit("server_start", host=opts.host, port=opts.port, path=opts.path,
             units=len(fixture.units), profile_level_id=fixture.profile_level_id,
             fps=opts.fps, auth=bool(opts.user))
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((opts.host, opts.port))
    srv.listen(8)
    started = time.monotonic()
    try:
        while True:
            sock, addr = srv.accept()
            log.emit("connection", client=addr[0], port=addr[1])
            session = Session(sock, addr, opts, fixture, log, started)
            if opts.once:
                session.run()
                break
            threading.Thread(target=session.run, daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        log.emit("server_stop")


if __name__ == "__main__":
    main()
