/*
 * Phase 5.0-R1 verifiable MJPEG playback (INTERFACE-R1.md section 4).
 *
 * Why this exists: an <img src="/stream"> plus onload cannot prove that any particular
 * picture was actually shown. `img.onload` fires for the multipart stream, not per
 * frame, and a frozen picture looks identical to a live one. The acceptance gate needs
 * per-frame evidence, so this player:
 *
 *   - reads the multipart stream itself and parses each part's headers;
 *   - decodes each JPEG with createImageBitmap and commits it to a canvas, so a frame
 *     only counts once it has actually been painted;
 *   - pairs every displayed picture with the source frame sequence from its own header;
 *   - tracks visibility, freshness, displayed-frame count and stalls;
 *   - reports heartbeats and latency samples to the gateway.
 *
 * The automatic end-to-end latency field is left empty on purpose: the browser's
 * performance.now() and the backend's steady_clock have different epochs, so
 * subtracting them would produce a meaningless number. Only a calibrated clock or an
 * offline same-screen measurement may fill e2e_latency_ms.
 */
(function (global) {
  'use strict';

  const HEARTBEAT_INTERVAL_MS = 1000;
  const STALL_THRESHOLD_MS = 1000;
  const REPORT_BATCH = 20;
  const SAMPLE_EVERY_N_FRAMES = 25;

  function nowMonoMs() {
    return performance.now();
  }

  class VerifiablePlayer {
    constructor(opts) {
      this.canvas = opts.canvas;
      this.url = opts.url;
      this.onState = opts.onState || (() => {});
      this.onFirstDisplay = opts.onFirstDisplay || (() => {});
      this.onFrame = opts.onFrame || (() => {});
      this.clockProvider = opts.clockProvider || null;
      this.token = 0;
      this.reset();
    }

    reset() {
      this.connectionId = '';
      this.terminalId = '';
      this.gatewayClockId = '';
      this.runId = '';
      this.requestStartMonoMs = 0;
      this.firstDisplayMonoMs = null;
      this.clientSeq = 0;
      this.displayedFrames = 0;
      this.stallCount = 0;
      this.stallMs = 0;
      this.lastDisplayMonoMs = null;
      this.lastSourceSeq = null;
      this.frameFresh = false;
      this.lastBodyHash = null;
      this.lastBodyLen = -1;
      this.lastVisualHash = null;
      this.smallCanvas = null;
      this.seenSourceSeqs = new Set();
      this.visible = document.visibilityState === 'visible';
      this.samples = 0;
      this.pending = [];
      this.stopped = false;
    }

    async start() {
      const token = ++this.token;
      this.reset();
      this.requestStartMonoMs = nowMonoMs();
      const controller = new AbortController();
      this.controller = controller;
      try {
        const resp = await fetch(this.url, {
          credentials: 'same-origin',
          cache: 'no-store',
          signal: controller.signal,
        });
        if (token !== this.token) return;
        if (resp.status === 401) { this.onState({ kind: 'unauthorized' }); return; }
        if (!resp.ok || !resp.body) { this.onState({ kind: 'error', status: resp.status }); return; }
        this.connectionId = resp.headers.get('X-Connection-Id') || '';
        this.terminalId = resp.headers.get('X-Terminal-Id') || '';
        this.gatewayClockId = resp.headers.get('X-Gateway-Clock-Id') || '';
        this.runId = resp.headers.get('X-Run-Id') || '';
        this.onState({ kind: 'open', connectionId: this.connectionId,
                       terminalId: this.terminalId });
        await this._pump(resp.body.getReader(), token);
      } catch (err) {
        if (token !== this.token) return;
        if (err && err.name === 'AbortError') { this.onState({ kind: 'closed' }); return; }
        // Close the HTTP body so the gateway releases this terminal connection before
        // the page attempts to reconnect (otherwise a new stream gets 409 conflict).
        try { if (this.controller) this.controller.abort(); } catch (_) {}
        this.onState({ kind: 'error', error: String(err) });
      }
    }

    stop() {
      this.stopped = true;
      this.token++;
      if (this.controller) { try { this.controller.abort(); } catch (_) {} }
    }

    async _pump(reader, token) {
      let buf = new Uint8Array(0);
      for (;;) {
        const { value, done } = await reader.read();
        if (token !== this.token) return;
        if (done) { this.onState({ kind: 'eof' }); return; }
        const merged = new Uint8Array(buf.length + value.length);
        merged.set(buf, 0);
        merged.set(value, buf.length);
        buf = merged;
        for (;;) {
          const frame = this._takeFrame(buf);
          if (!frame) break;
          buf = frame.rest;
          await this._display(frame, token);
          if (token !== this.token) return;
        }
      }
    }

    _takeFrame(buf) {
      // Locate the boundary, then the header block, then read Content-Length bytes.
      const marker = this._indexOf(buf, [45, 45, 102, 114, 97, 109, 101]); // "--frame"
      if (marker < 0) return null;
      const headerStart = marker + 7;
      const headerEnd = this._indexOf(buf, [13, 10, 13, 10], headerStart);
      if (headerEnd < 0) return null;
      const headerText = new TextDecoder('iso-8859-1').decode(buf.subarray(headerStart, headerEnd));
      const headers = {};
      for (const line of headerText.split('\r\n')) {
        const idx = line.indexOf(':');
        if (idx > 0) headers[line.slice(0, idx).trim().toLowerCase()] = line.slice(idx + 1).trim();
      }
      const length = parseInt(headers['content-length'] || '0', 10);
      if (!(length > 0)) return { rest: buf.subarray(headerEnd + 4), headers, body: null };
      const bodyStart = headerEnd + 4;
      if (buf.length < bodyStart + length) return null; // wait for more bytes
      const body = buf.subarray(bodyStart, bodyStart + length);
      const rest = buf.subarray(bodyStart + length);
      return { rest, headers, body };
    }

    static _indexOf(buf, needle, from) {
      const start = from || 0;
      const limit = buf.length - needle.length;
      for (let i = start; i <= limit; i++) {
        let ok = true;
        for (let j = 0; j < needle.length; j++) {
          if (buf[i + j] !== needle[j]) { ok = false; break; }
        }
        if (ok) return i;
      }
      return -1;
    }

    _indexOf(buf, needle, from) {
      return VerifiablePlayer._indexOf(buf, needle, from);
    }

    static _hashBytes(bytes) {
      // FNV-1a over the encoded JPEG: detecting a byte-identical repeated picture
      // stops frozen-but-still-streaming bytes from counting as new frames.
      let h = 2166136261 >>> 0;
      for (let i = 0; i < bytes.length; i++) {
        h ^= bytes[i];
        h = Math.imul(h, 16777619) >>> 0;
      }
      return h >>> 0;
    }

    _visualHash() {
      // Downsample ONLY the colour half (left side) of the backend preview into a
      // 32x18 grid and hash it. Repeated frozen source pictures hash identically
      // even when the event-visualisation half or JPEG bytes keep changing.
      if (!this.smallCanvas) {
        this.smallCanvas = document.createElement('canvas');
        this.smallCanvas.width = 32;
        this.smallCanvas.height = 18;
      }
      const sc = this.smallCanvas.getContext('2d', { willReadFrequently: true });
      const halfW = Math.max(1, Math.floor(this.canvas.width / 2));
      sc.drawImage(this.canvas, 0, 0, halfW, this.canvas.height, 0, 0, 32, 18);
      const data = sc.getImageData(0, 0, 32, 18).data;
      let h = 2166136261 >>> 0;
      for (let i = 0; i < data.length; i += 4) {
        h ^= data[i]; h = Math.imul(h, 16777619) >>> 0;
        h ^= data[i + 1]; h = Math.imul(h, 16777619) >>> 0;
        h ^= data[i + 2]; h = Math.imul(h, 16777619) >>> 0;
      }
      return h >>> 0;
    }

    async _display(frame, token) {
      if (!frame.body) return;
      const sourceSeq = parseInt(frame.headers['x-frame-seq'] || '-1', 10);
      const headerFresh = frame.headers['x-frame-fresh'] === '1';
      const publishUnix = parseFloat(frame.headers['x-frame-unix'] || '0');
      const bodyHash = VerifiablePlayer._hashBytes(frame.body);
      const duplicateBody = (bodyHash === this.lastBodyHash &&
                             frame.body.length === this.lastBodyLen);
      this.lastBodyHash = bodyHash;
      this.lastBodyLen = frame.body.length;
      const blob = new Blob([frame.body], { type: 'image/jpeg' });
      let bitmap;
      try {
        bitmap = await createImageBitmap(blob);
      } catch (err) {
        // R2 section 4: every client record must carry source_frame_seq, including a
        // decode failure, otherwise the record cannot be tied to a displayed frame.
        this.frameFresh = false;
        this.pending.push({ event: 'client_event', client_seq: ++this.clientSeq,
                            client_mono_ms: nowMonoMs(),
                            source_frame_seq: sourceSeq < 0 ? 0 : sourceSeq,
                            kind: 'decode_error',
                            detail: String(err).slice(0, 120), visible: this.visible });
        return;
      }
      if (token !== this.token) { bitmap.close(); return; }
      const ctx = this.canvas.getContext('2d');
      if (this.canvas.width !== bitmap.width || this.canvas.height !== bitmap.height) {
        this.canvas.width = bitmap.width;
        this.canvas.height = bitmap.height;
      }
      // Commit to the canvas: only now has the picture actually been shown.
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();

      const displayMono = nowMonoMs();
      const displayUnix = Date.now() / 1000;
      const duplicateSeq = this.seenSourceSeqs.has(sourceSeq);
      const visualHash = this._visualHash();
      const duplicateVisual = (visualHash === this.lastVisualHash);
      this.lastVisualHash = visualHash;
      const effectiveFresh = headerFresh && !duplicateBody && !duplicateVisual &&
                             !duplicateSeq && sourceSeq >= 0;
      if (sourceSeq >= 0) this.lastSourceSeq = sourceSeq;
      this.frameFresh = effectiveFresh;
      if (!effectiveFresh) {
        // Frozen / repeated / stale picture: bytes may still arrive, but this is not
        // a new valid displayed frame, so displayedFrames and valid-sample counts stay.
        this.onFrame({ source_frame_seq: sourceSeq, frame_fresh: false,
                       displayed_frames: this.displayedFrames, stale: true });
        return;
      }
      this._accountStall(displayMono);
      this.displayedFrames++;
      this.seenSourceSeqs.add(sourceSeq);
      this.lastDisplayMonoMs = displayMono;
      this.lastValidSourceSeq = sourceSeq;
      this.lastValidDisplayUnix = displayUnix;
      this.lastValidPublishUnix = publishUnix;

      if (this.firstDisplayMonoMs === null) {
        this.firstDisplayMonoMs = displayMono;
        this.onFirstDisplay({
          client_request_start_mono_ms: this.requestStartMonoMs,
          client_first_display_mono_ms: displayMono,
          first_display_latency_ms: displayMono - this.requestStartMonoMs,
          source_frame_seq: sourceSeq, frame_fresh: true, visible: this.visible,
        });
      }
      this.onFrame({ source_frame_seq: sourceSeq, frame_fresh: true,
                     displayed_frames: this.displayedFrames });

      if (this.displayedFrames % SAMPLE_EVERY_N_FRAMES === 0) {
        this.samples++;
        const rec = {
          event: 'latency_sample', client_seq: ++this.clientSeq, sample_index: this.samples,
          source_frame_seq: sourceSeq, source_publish_unix: publishUnix,
          client_display_mono_ms: displayMono,
          client_display_unix: displayUnix,
          visible: this.visible, frame_fresh: true,
        };
        // Only a real clock calibration supplies e2e fields; without one they stay
        // absent (never fabricated) because browser and server clocks have no shared epoch.
        this._attachCalibratedE2e(rec);
        this.pending.push(rec);
      }
    }

    _accountStall(nowMono) {
      if (this.lastDisplayMonoMs === null) return;
      const gap = nowMono - this.lastDisplayMonoMs;
      if (gap >= STALL_THRESHOLD_MS) {
        this.stallCount++;
        this.stallMs += gap;
      }
    }

    _attachCalibratedE2e(rec) {
      if (!this.clockProvider || !Number.isFinite(rec.source_publish_unix) ||
          rec.source_publish_unix <= 0) return rec;
      let cal = null;
      try { cal = this.clockProvider(); } catch (_) { cal = null; }
      if (cal && Number.isFinite(cal.offset_ms) && Number.isFinite(cal.error_ms) &&
          cal.error_ms >= 0) {
        const e2e = (rec.client_display_unix + cal.offset_ms / 1000 -
                     rec.source_publish_unix) * 1000;
        rec.e2e_latency_ms = Math.max(0, e2e);
        rec.e2e_basis = 'calibrated_clock';
        rec.e2e_error_ms = cal.error_ms;
        rec.clock_offset_ms = cal.offset_ms;
        rec.clock_error_ms = cal.error_ms;
      }
      return rec;
    }

    sampleNow() {
      // Explicit sample for an offline pixel-verified capture of the current frame
      // (same JS task as the screenshot, so both refer to the same drawn picture).
      if (this.lastValidSourceSeq === null || this.lastValidSourceSeq === undefined) {
        return null;
      }
      const rec = {
        event: 'latency_sample', client_seq: ++this.clientSeq,
        sample_index: ++this.samples,
        source_frame_seq: this.lastValidSourceSeq,
        source_publish_unix: this.lastValidPublishUnix,
        client_display_mono_ms: this.lastDisplayMonoMs,
        client_display_unix: this.lastValidDisplayUnix,
        visible: this.visible, frame_fresh: true,
      };
      this._attachCalibratedE2e(rec);
      this.pending.push(rec);
      return rec;
    }

    heartbeat(networkKind) {
      const now = nowMonoMs();
      // "frame_fresh" means a new valid frame was actually committed/painted within
      // the 1 s stall threshold. Basing it on the last valid paint time (rather than
      // an instantaneous per-packet flag) keeps a single duplicated transport frame
      // from cutting an otherwise continuous interval, while a real freeze or stale
      // resend stops updating lastDisplayMonoMs and still reports false after 1 s.
      const recent = this.lastDisplayMonoMs !== null &&
                     (now - this.lastDisplayMonoMs) < STALL_THRESHOLD_MS;
      this.pending.push({
        event: 'playback_heartbeat', client_seq: ++this.clientSeq,
        client_mono_ms: now,
        source_frame_seq: this.lastSourceSeq === null ? 0 : this.lastSourceSeq,
        visible: this.visible, frame_fresh: recent,
        displayed_frames: this.displayedFrames,
        stall_count: this.stallCount, stall_ms: Math.round(this.stallMs),
        network_kind: networkKind || 'unknown',
      });
    }

    noteEvent(kind, detail, networkKind) {
      this.pending.push({
        event: 'client_event', client_seq: ++this.clientSeq,
        client_mono_ms: nowMonoMs(),
        source_frame_seq: this.lastSourceSeq === null ? 0 : this.lastSourceSeq,
        kind: kind,
        detail: (detail || '').slice(0, 120),
        network_kind: networkKind || 'unknown', visible: this.visible,
      });
    }

    setVisible(visible) {
      this.visible = visible;
    }

    /* A manual refresh must be reported, never absorbed: the acceptance rule cuts the
     * continuous interval at a refresh, so hiding it would fabricate continuity. */
    noteManualRefresh(networkKind) {
      this.noteEvent('manual_refresh', 'user_reloaded_stream', networkKind);
    }

    drain() {
      if (!this.pending.length) return [];
      const out = this.pending.slice(0, REPORT_BATCH);
      this.pending = this.pending.slice(REPORT_BATCH);
      return out;
    }

    endPayload(reason) {
      return {
        connection_id: this.connectionId,
        terminal_id: this.terminalId,
        reason: reason,
        displayed_frames: this.displayedFrames,
        stall_count: this.stallCount,
        stall_ms: Math.round(this.stallMs),
        duration_client_mono_ms: nowMonoMs() - this.requestStartMonoMs,
      };
    }
  }

  global.VerifiablePlayer = VerifiablePlayer;
  global.NETCAM_HEARTBEAT_INTERVAL_MS = HEARTBEAT_INTERVAL_MS;
})(window);
