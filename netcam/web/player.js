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
      const decoder = new TextDecoder('latin-1');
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
      const headerText = new TextDecoder('latin-1').decode(buf.subarray(headerStart, headerEnd));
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

    async _display(frame, token) {
      if (!frame.body) return;
      const sourceSeq = parseInt(frame.headers['x-frame-seq'] || '-1', 10);
      const fresh = frame.headers['x-frame-fresh'] === '1';
      const publishUnix = parseFloat(frame.headers['x-frame-unix'] || '0');
      const blob = new Blob([frame.body], { type: 'image/jpeg' });
      let bitmap;
      try {
        bitmap = await createImageBitmap(blob);
      } catch (err) {
        // R2 section 4: every client record must carry source_frame_seq, including a
        // decode failure, otherwise the record cannot be tied to a displayed frame.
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
      this._accountStall(displayMono);
      this.displayedFrames++;
      this.lastDisplayMonoMs = displayMono;
      this.lastSourceSeq = sourceSeq;
      this.frameFresh = fresh;

      if (this.firstDisplayMonoMs === null && fresh) {
        this.firstDisplayMonoMs = displayMono;
        this.onFirstDisplay({
          client_request_start_mono_ms: this.requestStartMonoMs,
          client_first_display_mono_ms: displayMono,
          first_display_latency_ms: displayMono - this.requestStartMonoMs,
          source_frame_seq: sourceSeq, frame_fresh: true, visible: this.visible,
        });
      }
      this.onFrame({ source_frame_seq: sourceSeq, frame_fresh: fresh,
                     displayed_frames: this.displayedFrames });

      if (fresh && this.displayedFrames % SAMPLE_EVERY_N_FRAMES === 0) {
        this.samples++;
        this.pending.push({
          event: 'latency_sample', client_seq: ++this.clientSeq, sample_index: this.samples,
          source_frame_seq: sourceSeq, source_publish_unix: publishUnix,
          client_display_mono_ms: displayMono,
          client_display_unix: Date.now() / 1000,
          visible: this.visible, frame_fresh: true,
          // e2e_latency_ms is intentionally omitted: no comparable source clock.
        });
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

    heartbeat(networkKind) {
      this.pending.push({
        event: 'playback_heartbeat', client_seq: ++this.clientSeq,
        client_mono_ms: nowMonoMs(),
        source_frame_seq: this.lastSourceSeq === null ? 0 : this.lastSourceSeq,
        visible: this.visible, frame_fresh: this.frameFresh,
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
