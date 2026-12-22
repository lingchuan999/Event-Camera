"""Phase 5.0-R1 client evidence: terminal registry, session binding and report intake.

Implements INTERFACE-R1.md sections 2, 3 and 8. Standard library only.

Why this module exists
----------------------
The v1 gateway proved only that *the gateway* received a frame. It could not show that a
browser actually displayed a picture, could not count physical devices (device_id was
random per login) and accepted a self-declared network label as proof. This module adds:

* a frozen terminal registry with an independently verified terminal_id, so a browser
  switch or a re-login still maps to the same physical device;
* a connection_id issued by the server per stream connection, so reports cannot be
  attributed to someone else's stream;
* strict intake validation (monotonic client_seq, terminal binding, connection ownership,
  size and rate limits) with every rejection logged.
"""
from __future__ import annotations

import json
import math
import re
import secrets
import threading
import time
from pathlib import Path

from netcam.auth import JsonlLog, hash_password, mono_now, unix_now, verify_password

SCHEMA_REVISION = "p50r2"
TERMINAL_ID_RE = re.compile(r"^T[0-9]{2}$")
CONNECTION_ID_RE = re.compile(r"^con_[0-9a-f]{16}$")
RUN_ID_RE = re.compile(r"^run_[0-9a-f]{16}$")
CLOCK_ID_RE = re.compile(r"^gwc_[0-9a-f]{16}$")

VALID_KINDS = ("desktop", "mobile")
VALID_NETWORKS = ("lan", "wifi", "cellular", "unknown")
VALID_VERIFICATION = ("operator_photo_and_serial", "operator_attested", "none")
VALID_END_REASONS = ("client_closed", "page_unload", "logout", "revoked", "error")
VALID_CLIENT_EVENTS = ("manual_refresh", "stream_disconnect", "stream_reconnect",
                       "network_change", "visibility_change", "decode_error", "clock_resync")
VALID_E2E_BASIS = ("calibrated_clock", "same_screen_import", None)

#: Fields serialised (in this logical dict, then sort_keys=True) for the import digest.
IMPORT_DIGEST_FIELDS = ("source_frame_seq", "e2e_latency_ms", "e2e_error_ms",
                        "frame_ref", "method")


def canonical_import_samples(samples: list) -> list:
    """Project validated samples onto the frozen digest fields, preserving JSON types."""
    return [{k: s[k] for k in IMPORT_DIGEST_FIELDS} for s in samples]


def import_batch_digest(samples: list) -> str:
    """SHA-256 of the canonical import sample array (INTERFACE-R2 section 5)."""
    import hashlib
    canonical = json.dumps(canonical_import_samples(samples), sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

# INTERFACE-R1.md section 3.5
MAX_RECORDS_PER_BATCH = 200
MAX_BODY_BYTES = 256 * 1024
MAX_REPORTS_PER_SECOND = 20
MAX_FIELDS_PER_RECORD = 64
MAX_STRING_LENGTH = 256

# INTERFACE-R1.md section 4.3: heartbeat gap that still counts as continuous evidence.
HEARTBEAT_MAX_GAP_MS = 3000.0


class Rejected(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def new_connection_id() -> str:
    return "con_" + secrets.token_hex(8)


def new_clock_id() -> str:
    return "gwc_" + secrets.token_hex(8)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


class TerminalRegistry:
    """Frozen list of physical test devices (INTERFACE-R1.md section 2)."""

    def __init__(self, path: Path, log: JsonlLog, run_id: str, candidate_sha: str,
                 scenario: str, gateway_clock_id: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.run_id = run_id
        self.candidate_sha = candidate_sha
        self.scenario = scenario
        self.gateway_clock_id = gateway_clock_id
        self._lock = threading.Lock()
        self._terminals: dict[str, dict] = {}
        self._active_connection: dict[str, str] = {}  # terminal_id -> connection_id
        self._load()

    def _load(self):
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for entry in data.get("terminals", []):
            tid = entry.get("terminal_id")
            if tid and TERMINAL_ID_RE.match(tid):
                self._terminals[tid] = entry

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"terminals": list(self._terminals.values())},
                                  indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def register(self, terminal_id: str, expected_kind: str, expected_network: str,
                 verification_method: str, verification_ref, verified_unix,
                 registered_by: str) -> dict:
        if not TERMINAL_ID_RE.match(terminal_id or ""):
            raise Rejected(400, "bad_request", "terminal_id must match T01..T99")
        if expected_kind not in VALID_KINDS:
            raise Rejected(400, "bad_request", f"expected_kind must be one of {VALID_KINDS}")
        if expected_network not in VALID_NETWORKS:
            raise Rejected(400, "bad_request", f"expected_network must be one of {VALID_NETWORKS}")
        if verification_method not in VALID_VERIFICATION:
            raise Rejected(400, "bad_request",
                           f"verification_method must be one of {VALID_VERIFICATION}")
        if verification_method == "none" and verification_ref not in (None, ""):
            raise Rejected(400, "bad_request",
                           "verification_ref must be null when verification_method is none")
        with self._lock:
            if terminal_id in self._terminals:
                raise Rejected(409, "conflict", "terminal already registered; registry is frozen")
            code = secrets.token_urlsafe(18)
            entry = {
                "terminal_id": terminal_id,
                "expected_kind": expected_kind,
                "expected_network": expected_network,
                "verification_method": verification_method,
                "verification_ref": verification_ref or None,
                "verified_unix": verified_unix,
                "registered_by": registered_by,
                "registered_unix": unix_now(),
                "code_hash": hash_password(code),
                # A terminal that was never independently verified must not be counted
                # as a physical device (INTERFACE-R1.md section 2.2).
                "counts_as_device": verification_method != "none",
            }
            self._terminals[terminal_id] = entry
            self._save()
        self.log.emit("terminal_registered", schema_revision=SCHEMA_REVISION,
                      run_id=self.run_id, candidate_sha=self.candidate_sha,
                      scenario=self.scenario, gateway_clock_id=self.gateway_clock_id,
                      terminal_id=terminal_id, expected_kind=expected_kind,
                      expected_network=expected_network,
                      verification_method=verification_method,
                      verification_ref=verification_ref or None,
                      verified_unix=verified_unix, registered_by=registered_by)
        # The plaintext code is returned exactly once and never logged.
        return {"terminal_id": terminal_id, "terminal_code": code,
                "counts_as_device": entry["counts_as_device"]}

    def list_public(self) -> list[dict]:
        with self._lock:
            out = []
            for entry in self._terminals.values():
                out.append({k: v for k, v in entry.items() if k != "code_hash"})
            return out

    def verify_code(self, terminal_id: str, code: str) -> bool:
        with self._lock:
            entry = self._terminals.get(terminal_id)
        if not entry or not code:
            return False
        return verify_password(code, entry["code_hash"])

    def get(self, terminal_id: str) -> dict | None:
        with self._lock:
            entry = self._terminals.get(terminal_id)
            return dict(entry) if entry else None


class EvidenceIntake:
    """Validates and records client evidence (INTERFACE-R1.md sections 3 and 4)."""

    def __init__(self, registry: TerminalRegistry, log: JsonlLog, reject_log: JsonlLog,
                 run_id: str, candidate_sha: str, scenario: str, gateway_clock_id: str):
        self.registry = registry
        self.log = log
        self.reject_log = reject_log
        self.run_id = run_id
        self.candidate_sha = candidate_sha
        self.scenario = scenario
        self.gateway_clock_id = gateway_clock_id
        self._lock = threading.Lock()
        # connection_id -> state
        self._connections: dict[str, dict] = {}
        self._rate: dict[str, list[float]] = {}

    # -- connections -------------------------------------------------------
    def open_connection(self, session_id: str, terminal_id: str) -> str:
        with self._lock:
            if terminal_id:
                active = self._active_for_terminal(terminal_id)
                if active:
                    # One active connection per terminal: three tabs on one device must
                    # not be able to pose as three devices.
                    raise Rejected(409, "conflict",
                                   f"terminal {terminal_id} already has an active connection")
            cid = new_connection_id()
            self._connections[cid] = {
                "session_id": session_id,
                "terminal_id": terminal_id,
                "opened_mono": mono_now(),
                "last_client_seq": 0,
                "closed": False,
                "saw_end": False,
                # Source frames this connection actually displayed in a latency_sample.
                # An offline import may only attach values to these frames (R2 section 4).
                "displayed_latency_frames": set(),
                # batch_id -> content digest, so an identical retry is de-duplicated and a
                # conflicting retry is refused (R2 M1.3).
                "import_batches": {},
            }
            if terminal_id:
                self.registry._active_connection[terminal_id] = cid
        return cid

    def _active_for_terminal(self, terminal_id: str) -> str | None:
        cid = self.registry._active_connection.get(terminal_id)
        if not cid:
            return None
        state = self._connections.get(cid)
        if not state or state["closed"]:
            self.registry._active_connection.pop(terminal_id, None)
            return None
        return cid

    def close_connection(self, connection_id: str):
        with self._lock:
            state = self._connections.get(connection_id)
            if not state:
                return
            state["closed"] = True
            if state["terminal_id"]:
                self.registry._active_connection.pop(state["terminal_id"], None)

    def connection_state(self, connection_id: str) -> dict | None:
        with self._lock:
            state = self._connections.get(connection_id)
            return dict(state) if state else None

    # -- intake ------------------------------------------------------------
    def _check_rate(self, session_id: str):
        now = mono_now()
        with self._lock:
            bucket = self._rate.setdefault(session_id, [])
            bucket[:] = [t for t in bucket if now - t < 1.0]
            if len(bucket) >= MAX_REPORTS_PER_SECOND:
                raise Rejected(429, "rate_limited", "too many reports per second")
            bucket.append(now)

    def _reject(self, connection_id, reason: str, detail: str = ""):
        self.reject_log.emit("report_rejected", schema_revision=SCHEMA_REVISION,
                             run_id=self.run_id, connection_id=connection_id,
                             reason=reason, detail=detail[:160])

    def report(self, session_id: str, session_terminal_id: str, connection_id: str,
               terminal_id: str, records: list) -> int:
        """Validate a batch and append accepted records. Returns the accepted count."""
        if not isinstance(records, list) or not records:
            raise Rejected(400, "bad_request", "records must be a non-empty list")
        if len(records) > MAX_RECORDS_PER_BATCH:
            self._reject(connection_id, "batch_too_large", str(len(records)))
            raise Rejected(413, "payload_too_large", "too many records in one batch")

        # Terminal binding: a session may only speak for the terminal it enrolled as.
        # This is what blocks cross-device impersonation.
        if terminal_id != session_terminal_id:
            self._reject(connection_id, "terminal_mismatch",
                         f"{terminal_id}!={session_terminal_id}")
            raise Rejected(409, "conflict", "terminal_id does not match the enrolled terminal")

        with self._lock:
            state = self._connections.get(connection_id)
        if state is None:
            self._reject(connection_id, "unknown_connection")
            raise Rejected(409, "conflict", "unknown connection_id")
        if state["session_id"] != session_id:
            self._reject(connection_id, "connection_not_owned")
            raise Rejected(409, "conflict", "connection_id belongs to another session")
        if state["closed"]:
            self._reject(connection_id, "connection_closed")
            raise Rejected(410, "gone", "connection already ended")
        if state["terminal_id"] != terminal_id:
            self._reject(connection_id, "connection_terminal_mismatch")
            raise Rejected(409, "conflict", "connection_id was issued for another terminal")

        self._check_rate(session_id)

        accepted = []
        last_seq = state["last_client_seq"]
        for raw in records:
            rec = self._validate_record(raw, last_seq, connection_id, terminal_id)
            if rec.get("client_seq") is not None:
                last_seq = rec["client_seq"]
            accepted.append(rec)

        with self._lock:
            state["last_client_seq"] = last_seq
        for rec in accepted:
            self.log.emit(rec.pop("_event"), **rec)
        return len(accepted)

    def _validate_record(self, raw, last_seq: int, connection_id: str,
                         terminal_id: str) -> dict:
        if not isinstance(raw, dict):
            raise Rejected(400, "bad_request", "each record must be an object")
        if len(raw) > MAX_FIELDS_PER_RECORD:
            raise Rejected(400, "bad_request", "too many fields in a record")
        for key, value in raw.items():
            if isinstance(value, str) and len(value) > MAX_STRING_LENGTH:
                raise Rejected(400, "bad_request", f"field {key} is too long")

        event = raw.get("event")
        if event not in ("client_first_display", "playback_heartbeat",
                         "latency_sample", "client_event"):
            raise Rejected(400, "bad_request", f"unexpected event {event!r}")

        # R2 section 3: client_seq is MANDATORY on every client record. R1 only checked it
        # when present, so a client could omit the sequence entirely and still produce
        # records that looked continuous. It must be a positive integer (never a bool,
        # float or string) and must be strictly increasing with no gaps, because a gap
        # would let a dropped batch masquerade as continuous evidence.
        seq = raw.get("client_seq")
        if seq is None:
            self._reject(connection_id, "client_seq_missing", event)
            raise Rejected(400, "bad_request",
                           "client_seq is required on every client record")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            self._reject(connection_id, "bad_client_seq", repr(seq))
            raise Rejected(400, "bad_request",
                           "client_seq must be a positive integer")
        expected = last_seq + 1
        if seq != expected:
            reason = ("client_seq_not_increasing" if seq <= last_seq
                      else "client_seq_gap")
            self._reject(connection_id, reason, f"{seq}!={expected}")
            raise Rejected(400, "bad_request",
                           f"client_seq must be {expected} (got {seq})")

        # R2 section 1: a verifier must be able to attribute every record to a displayed
        # source frame, so source_frame_seq is mandatory on all client record types.
        source_seq = raw.get("source_frame_seq")
        if source_seq is None:
            self._reject(connection_id, "source_frame_seq_missing", event)
            raise Rejected(400, "bad_request",
                           "source_frame_seq is required on every client record")
        if isinstance(source_seq, bool) or not isinstance(source_seq, int) \
                or source_seq < 0:
            self._reject(connection_id, "bad_source_frame_seq", repr(source_seq))
            raise Rejected(400, "bad_request", "source_frame_seq must be a non-negative int")

        # Durations and counters must be non-negative. clock_offset_ms is deliberately
        # excluded: a clock offset is signed by nature (the client may run ahead of or
        # behind the gateway), and rejecting a negative offset would discard valid
        # calibration data.
        for field in ("client_mono_ms", "client_display_mono_ms",
                      "client_request_start_mono_ms", "client_first_display_mono_ms",
                      "first_display_latency_ms", "proxy_latency_ms",
                      "clock_error_ms", "e2e_error_ms",
                      "displayed_frames", "stall_count", "stall_ms",
                      "duration_client_mono_ms", "sample_index"):
            value = raw.get(field)
            if value is None:
                continue
            if not _is_finite_number(value) or float(value) < 0:
                self._reject(connection_id, f"bad_{field}", repr(value))
                raise Rejected(400, "bad_request", f"{field} must be a non-negative finite number")

        offset = raw.get("clock_offset_ms")
        if offset is not None and not _is_finite_number(offset):
            self._reject(connection_id, "bad_clock_offset_ms", repr(offset))
            raise Rejected(400, "bad_request", "clock_offset_ms must be a finite number")

        e2e = raw.get("e2e_latency_ms")
        if e2e is not None:
            if not _is_finite_number(e2e) or float(e2e) < 0:
                self._reject(connection_id, "bad_e2e_latency_ms", repr(e2e))
                raise Rejected(400, "bad_request",
                               "e2e_latency_ms must be a non-negative finite number")
            basis = raw.get("e2e_basis")
            if basis not in ("calibrated_clock", "same_screen_import"):
                # A latency with no stated basis cannot be attributed to a real measurement.
                self._reject(connection_id, "e2e_without_basis", str(basis))
                raise Rejected(400, "bad_request",
                               "e2e_latency_ms requires e2e_basis")
            if raw.get("e2e_error_ms") is None:
                self._reject(connection_id, "e2e_without_error")
                raise Rejected(400, "bad_request",
                               "e2e_latency_ms requires e2e_error_ms")

        network = raw.get("network_kind")
        if network is not None and network not in VALID_NETWORKS:
            raise Rejected(400, "bad_request", f"network_kind must be one of {VALID_NETWORKS}")

        if event == "client_event":
            kind = raw.get("kind")
            if kind not in VALID_CLIENT_EVENTS:
                raise Rejected(400, "bad_request", f"client_event kind invalid: {kind!r}")

        # Per-event required fields. A heartbeat without visibility, freshness or a
        # displayed-frame count cannot prove that anything was actually shown, so it is
        # refused rather than recorded as if it could.
        required_by_event = {
            "client_first_display": ("client_request_start_mono_ms",
                                     "client_first_display_mono_ms",
                                     "first_display_latency_ms", "visible", "frame_fresh"),
            "playback_heartbeat": ("client_mono_ms", "visible", "frame_fresh",
                                   "displayed_frames", "stall_count", "stall_ms"),
            "latency_sample": ("sample_index", "client_display_mono_ms",
                               "visible", "frame_fresh"),
            "client_event": ("client_mono_ms", "kind"),
        }
        for required in required_by_event.get(event, ()):
            if raw.get(required) is None:
                self._reject(connection_id, f"{event}_missing_{required}")
                raise Rejected(400, "bad_request", f"{event} requires {required}")

        if event == "playback_heartbeat":
            for flag in ("visible", "frame_fresh"):
                if not isinstance(raw.get(flag), bool):
                    self._reject(connection_id, f"bad_{flag}", repr(raw.get(flag)))
                    raise Rejected(400, "bad_request", f"{flag} must be a boolean")

        rec = {k: v for k, v in raw.items() if k != "event"}
        # Server-owned fields always win over anything the client sent.
        rec.update({
            "schema_revision": SCHEMA_REVISION,
            "run_id": self.run_id,
            "candidate_sha": self.candidate_sha,
            "scenario": self.scenario,
            "gateway_clock_id": self.gateway_clock_id,
            "terminal_id": terminal_id,
            "connection_id": connection_id,
            "_event": event,
        })
        if event == "latency_sample":
            # Remember which source frames really produced a latency sample on this
            # connection, so an offline import can be attached to a displayed frame
            # instead of an arbitrary frame number.
            with self._lock:
                state = self._connections.get(connection_id)
                if state is not None:
                    state["displayed_latency_frames"].add(source_seq)
        return rec

    def session_end(self, session_id: str, session_terminal_id: str, connection_id: str,
                    terminal_id: str, reason: str, displayed_frames, stall_count,
                    stall_ms, duration_client_mono_ms) -> None:
        if terminal_id != session_terminal_id:
            self._reject(connection_id, "terminal_mismatch")
            raise Rejected(409, "conflict", "terminal_id does not match the enrolled terminal")
        if reason not in VALID_END_REASONS:
            raise Rejected(400, "bad_request", f"reason must be one of {VALID_END_REASONS}")
        with self._lock:
            state = self._connections.get(connection_id)
        if state is None or state["session_id"] != session_id:
            self._reject(connection_id, "connection_not_owned")
            raise Rejected(409, "conflict", "connection_id not owned by this session")
        if state["terminal_id"] != terminal_id:
            self._reject(connection_id, "connection_terminal_mismatch")
            raise Rejected(409, "conflict", "connection_id was issued for another terminal")
        for name, value in (("displayed_frames", displayed_frames),
                            ("stall_count", stall_count), ("stall_ms", stall_ms),
                            ("duration_client_mono_ms", duration_client_mono_ms)):
            if value is not None and (not _is_finite_number(value) or float(value) < 0):
                raise Rejected(400, "bad_request", f"{name} must be a non-negative number")
        with self._lock:
            state["saw_end"] = True
            state["closed"] = True
            if state["terminal_id"]:
                self.registry._active_connection.pop(state["terminal_id"], None)
        self.log.emit("session_end", schema_revision=SCHEMA_REVISION, run_id=self.run_id,
                      candidate_sha=self.candidate_sha, scenario=self.scenario,
                      gateway_clock_id=self.gateway_clock_id, terminal_id=terminal_id,
                      connection_id=connection_id, reason=reason,
                      displayed_frames=displayed_frames, stall_count=stall_count,
                      stall_ms=stall_ms,
                      duration_client_mono_ms=duration_client_mono_ms)


class E2eImportStore:
    """Offline end-to-end latency import with per-frame persistence (R2 section 4).

    The R1 defect this replaces: the gateway logged only `samples=len(samples)`, so every
    per-frame value, error bound, source frame sequence and evidence reference was thrown
    away and a "20 samples" claim could not be checked against anything.

    Rules enforced here:

    * The whole batch is validated before anything is written, so a failed write can
      never leave a half batch that would be miscounted.
    * Each sample must attach to a source frame that this connection really displayed in
      a `latency_sample`; an unknown frame is refused.
    * A retry with the same batch id and identical content is de-duplicated; the same
      batch id with different content is refused.
    * Every sample row keeps its own value, error bound, source frame, measurement
      method, evidence reference and locating frame, plus the full correlation keys.
    """

    MAX_SAMPLES_PER_BATCH = 500
    BATCH_ID_RE = re.compile(r"^imp_[0-9a-f]{16}$")

    def __init__(self, log: JsonlLog, reject_log: JsonlLog, run_id: str,
                 candidate_sha: str, scenario: str, gateway_clock_id: str):
        self.log = log
        self.reject_log = reject_log
        self.run_id = run_id
        self.candidate_sha = candidate_sha
        self.scenario = scenario
        self.gateway_clock_id = gateway_clock_id
        self._lock = threading.Lock()

    def _reject(self, batch_id, reason: str, detail: str = ""):
        self.reject_log.emit("e2e_import_rejected", schema_revision=SCHEMA_REVISION,
                             run_id=self.run_id, batch_id=batch_id,
                             reason=reason, detail=str(detail)[:160])

    @staticmethod
    def _digest(samples: list) -> str:
        return import_batch_digest(samples)

    def _validate_sample(self, sample, index: int, batch_id: str) -> dict:
        if not isinstance(sample, dict):
            self._reject(batch_id, "sample_not_object", index)
            raise Rejected(400, "bad_request", f"sample {index} must be an object")
        seq = sample.get("source_frame_seq")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            self._reject(batch_id, "bad_source_frame_seq", repr(seq))
            raise Rejected(400, "bad_request",
                           f"sample {index}: source_frame_seq must be a non-negative int")
        for field in ("e2e_latency_ms", "e2e_error_ms"):
            value = sample.get(field)
            if not _is_finite_number(value) or float(value) < 0:
                self._reject(batch_id, f"bad_{field}", repr(value))
                raise Rejected(400, "bad_request",
                               f"sample {index}: {field} must be a non-negative finite number")
        frame_ref = sample.get("frame_ref")
        if not isinstance(frame_ref, str) or not frame_ref.strip():
            self._reject(batch_id, "missing_frame_ref", index)
            raise Rejected(400, "bad_request",
                           f"sample {index}: frame_ref is required to locate the measured frame")
        method = sample.get("method")
        if method is not None and method not in ("same_screen_video", "calibrated_clock"):
            self._reject(batch_id, "bad_method", repr(method))
            raise Rejected(400, "bad_request", f"sample {index}: invalid method")
        return {
            "source_frame_seq": seq,
            "e2e_latency_ms": float(sample["e2e_latency_ms"]),
            "e2e_error_ms": float(sample["e2e_error_ms"]),
            "frame_ref": frame_ref.strip()[:MAX_STRING_LENGTH],
            "method": method or "same_screen_video",
        }

    def import_batch(self, intake: "EvidenceIntake", connection_id: str, terminal_id: str,
                     batch_id: str, method: str, evidence_ref, samples: list,
                     operator: str, verified_unix) -> dict:
        """Validate and persist a whole batch. Returns an accepted/duplicate summary."""
        if not self.BATCH_ID_RE.match(batch_id or ""):
            self._reject(batch_id, "bad_batch_id", repr(batch_id))
            raise Rejected(400, "bad_request", "batch_id must match imp_<16hex>")
        if not isinstance(samples, list) or not samples:
            self._reject(batch_id, "empty_batch")
            raise Rejected(400, "bad_request", "samples must be a non-empty list")
        if len(samples) > self.MAX_SAMPLES_PER_BATCH:
            self._reject(batch_id, "batch_too_large", len(samples))
            raise Rejected(413, "payload_too_large", "too many samples in one batch")
        if method not in ("same_screen_video", "calibrated_clock"):
            self._reject(batch_id, "bad_method", repr(method))
            raise Rejected(400, "bad_request", "method must be same_screen_video or calibrated_clock")
        if not isinstance(evidence_ref, str) or not evidence_ref.strip():
            self._reject(batch_id, "missing_evidence_ref")
            raise Rejected(400, "bad_request", "evidence_ref is required")

        state = intake.connection_state(connection_id)
        if state is None:
            self._reject(batch_id, "unknown_connection", connection_id)
            raise Rejected(409, "conflict", "unknown connection_id")
        if state["terminal_id"] != terminal_id:
            self._reject(batch_id, "connection_terminal_mismatch",
                         f"{state['terminal_id']}!={terminal_id}")
            raise Rejected(409, "conflict", "connection_id was issued for another terminal")

        validated = [self._validate_sample(s, i, batch_id) for i, s in enumerate(samples)]

        # Every sample must attach to a frame this connection actually displayed.
        displayed = state["displayed_latency_frames"]
        unknown = [v["source_frame_seq"] for v in validated
                   if v["source_frame_seq"] not in displayed]
        if unknown:
            self._reject(batch_id, "unknown_source_frame", unknown[:8])
            raise Rejected(409, "conflict",
                           "sample references a source frame this connection never displayed")

        seen = set()
        for v in validated:
            if v["source_frame_seq"] in seen:
                self._reject(batch_id, "duplicate_source_frame", v["source_frame_seq"])
                raise Rejected(400, "bad_request",
                               "a source frame may only be imported once per batch")
            seen.add(v["source_frame_seq"])

        digest = self._digest(validated)
        with self._lock:
            previous = state["import_batches"].get(batch_id)
            if previous is not None:
                if previous == digest:
                    # Identical retry: accepted before, must not be counted twice.
                    return {"status": "duplicate", "batch_id": batch_id,
                            "samples": len(validated), "digest": digest}
                self._reject(batch_id, "batch_content_conflict")
                raise Rejected(409, "conflict",
                               "batch_id already used with different content")

            # Write the batch atomically: build every row first, then emit them all.
            # A failure part-way through would otherwise leave a countable half batch.
            rows = []
            for v in validated:
                rows.append({
                    "schema_revision": SCHEMA_REVISION,
                    "run_id": self.run_id,
                    "candidate_sha": self.candidate_sha,
                    "scenario": self.scenario,
                    "gateway_clock_id": self.gateway_clock_id,
                    "terminal_id": terminal_id,
                    "connection_id": connection_id,
                    "event": "e2e_import_sample",
                    "batch_id": batch_id,
                    "method": v["method"],
                    "batch_method": method,
                    "evidence_ref": evidence_ref,
                    "source_frame_seq": v["source_frame_seq"],
                    "e2e_latency_ms": v["e2e_latency_ms"],
                    "e2e_error_ms": v["e2e_error_ms"],
                    "e2e_basis": "same_screen_import" if method == "same_screen_video"
                                 else "calibrated_clock",
                    "frame_ref": v["frame_ref"],
                    "operator": operator,
                    "verified_unix": verified_unix,
                    "batch_digest": digest,
                    "batch_size": len(validated),
                })
            summary = {
                "schema_revision": SCHEMA_REVISION,
                "run_id": self.run_id,
                "candidate_sha": self.candidate_sha,
                "scenario": self.scenario,
                "gateway_clock_id": self.gateway_clock_id,
                "terminal_id": terminal_id, "connection_id": connection_id,
                "batch_id": batch_id, "method": method,
                "evidence_ref": evidence_ref, "samples": len(rows),
                "batch_digest": digest, "operator": operator,
                "verified_unix": verified_unix,
            }
            entries = []
            for row in rows:
                fields = {k: v for k, v in row.items() if k != "event"}
                entries.append(("e2e_import_sample", fields))
            entries.append(("e2e_import_batch", summary))
            try:
                # One append for the complete batch: a failed write must not be
                # reported as accepted, and a partial residue has no summary so a
                # verifier rejects it as incomplete instead of counting it.
                self.log.emit_many(entries)
            except Exception as exc:
                self._reject(batch_id, "write_failed", f"{type(exc).__name__}: {exc}")
                raise Rejected(500, "internal", "import could not be persisted") from exc
            state["import_batches"][batch_id] = digest
        return {"status": "accepted", "batch_id": batch_id,
                "samples": len(validated), "digest": digest}
