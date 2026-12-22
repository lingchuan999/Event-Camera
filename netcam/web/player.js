/*
 * EventCamera verifiable MJPEG playback (INTERFACE-R1/R2, Phase 5.0-R4).
 *
 * One reusable player powers both the formal monitoring page (watch.html) and the
 * acceptance page (accept.html):
 *
 *   - reads the multipart MJPEG stream itself (fetch + streaming reader);
 *   - decodes each JPEG with createImageBitmap and commits it with canvas drawImage,
 *     so a frame only counts once it has actually been painted;
 *   - pairs every displayed picture with the source frame sequence and publish time
 *     from the SAME multipart part headers;
 *   - verifies the real decoded bitmap size against X-Frame-Width / X-Frame-Height
 *     (and the expected tier geometry), recording a failure instead of displaying;
 *   - tracks received / decoded / drawn frames, rAF render callbacks, visibility,
 *     freshness and stalls; repeated identical pictures or repeated sequence ids are
 *     treated as stale and never advance the drawn-frame counters;
 *   - reports stage timestamps so calibrated latency can be measured at receive,
 *     decode completion, canvas commit and the following animation frame.
 *
 * e2e_latency_ms is only filled from a live clockProvider calibration (never a
 * constant). Stage samples use the same calibrated offset and carry an error bound.
 */
(function (global) {
  'use strict';

  const HEARTBEAT_INTERVAL_MS = 1000;
  const STALL_THRESHOLD_MS = 1000;
  const REPORT_BATCH = 200;
  const SAMPLE_EVERY_N_FRAMES = 25;
  const MAX_SEEN_SEQS = 512;

  function nowMonoMs() {
    return performance.now();
  }

  class VerifiablePlayer {
    constructor(opts) {
      this.canvas = opts.canvas;
      this.url = opts.url;
      this.expectedTier = opts.tier || null;
      this.expectedDims = opts.expectedDims || null;
      this.strictHeaders = !!opts.strictHeaders;
      this.onState = opts.onState || (() => {});
      this.onFirstDisplay = opts.onFirstDisplay || (() => {});
      this.onFrame = opts.onFrame || (() => {});
      this.clockProvider = opts.clockProvider || null;
      this.onTelemetry = opts.onTelemetry || null;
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
      this.receivedFrames = 0;
      this.receivedBytes = 0;
      this.decodedFrames = 0;
      this.renderCallbacks = 0;
      this.decodeErrors = 0;
      this.dimensionMismatches = 0;
      this.headerMismatches = 0;
      this.stallCount = 0;
      this.stallMs = 0;
      this.lastDisplayMonoMs = null;
      this.lastSourceSeq = null;
      this.frameFresh = false;
      this.lastBodyHash = null;
      this.lastBodyLen = -1;
      this.lastVisualHash = null;
      this.smallCanvas = null;
      this.seenOrder = [];
      this.seenSourceSeqs = new Set();
      this.visible = document.visibilityState === 'visible';
      this.samples = 0;
      this.pending = [];
      this.stopped = false;
      this.streamTier = '';
      this.headerWidth = 0;
      this.headerHeight = 0;
      this.layout = '';
      this.rotationDeg = 0;
      this.decodedWidth = 0;
      this.decodedHeight = 0;
      this.lastError = '';
    }

    async start() {
      const token = ++this.token;
      this.reset();
      this.requestStartMonoMs = nowMonoMs();
      const controller = new AbortController();
      this.controller = controller;
      try {
        const resp = await fetch(this.url, {
          // Preserve the multipart envelope for our own frame parser on WebKit.
          headers: { Accept: 'application/octet-stream' },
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
          if (frame.body) await this._display(frame, token);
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
      return { rest, headers, body,
               recvMono: nowMonoMs(), recvUnix: Date.now() / 1000 };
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
      // FNV-1a over the encoded JPEG: a repeated identical picture has identical bytes.
      let h = 2166136261 >>> 0;
      for (let i = 0; i < bytes.length; i++) {
        h ^= bytes[i];
        h = Math.imul(h, 16777619) >>> 0;
      }
      return h >>> 0;
    }

    _isLiveLayout() {
      const tier = this.streamTier || this.expectedTier || 'live';
      return tier === 'live';
    }

    _visualHash() {
      // Left-half (colour) fingerprint for the side-by-side live layout only: a frozen
      // colour picture must be detected even while the event half keeps changing.
      // Full-frame HD/SD rely on the exact JPEG byte hash so a legitimately static
      // camera scene (new encoding, tiny sensor noise) is not misclassified as frozen.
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

    _rememberSeq(seq) {
      this.seenSourceSeqs.add(seq);
      this.seenOrder.push(seq);
      while (this.seenOrder.length > MAX_SEEN_SEQS) {
        const old = this.seenOrder.shift();
        if (!this.seenOrder.includes(old)) this.seenSourceSeqs.delete(old);
      }
    }

    _emitTelemetry(kind, payload) {
      if (!this.onTelemetry) return;
      try { this.onTelemetry(kind, payload); } catch (_) { /* telemetry never breaks playback */ }
    }

    _recordClientEvent(kind, detail, sourceSeq) {
      this.pending.push({ event: 'client_event', client_seq: ++this.clientSeq,
                          client_mono_ms: nowMonoMs(),
                          source_frame_seq: sourceSeq < 0 ? 0 : sourceSeq,
                          kind: kind, detail: String(detail || '').slice(0, 120),
                          visible: this.visible });
      this._emitTelemetry('event', { kind: kind, detail: String(detail || '').slice(0, 160),
                                     source_frame_seq: sourceSeq, client_mono_ms: nowMonoMs() });
    }

    async _display(frame, token) {
      if (!frame.body) return;
      this.receivedFrames++;
      this.receivedBytes += frame.body.length;
      this._emitTelemetry('recv', { bytes: frame.body.length,
                                    recv_mono_ms: frame.recvMono,
                                    recv_unix: frame.recvUnix });
      const sourceSeq = parseInt(frame.headers['x-frame-seq'] || '-1', 10);
      const headerFresh = frame.headers['x-frame-fresh'] === '1';
      const publishUnix = parseFloat(frame.headers['x-frame-unix'] || '0');
      const headerTier = frame.headers['x-stream-tier'] || '';
      const headerWidth = parseInt(frame.headers['x-frame-width'] || '0', 10);
      const headerHeight = parseInt(frame.headers['x-frame-height'] || '0', 10);
      const layout = frame.headers['x-layout'] || '';
      const headerRotation = parseInt(frame.headers['x-rotation'] || '0', 10);
      if (Number.isFinite(headerRotation)) this.rotationDeg = headerRotation;
      if (headerTier) this.streamTier = headerTier;
      if (headerWidth > 0) this.headerWidth = headerWidth;
      if (headerHeight > 0) this.headerHeight = headerHeight;
      if (layout) this.layout = layout;
      if (this.expectedTier && headerTier && headerTier !== this.expectedTier) {
        this.headerMismatches++;
        this.frameFresh = false;
        this._recordClientEvent('header_tier_mismatch',
          headerTier + '!=' + this.expectedTier, sourceSeq);
        return;
      }
      if (this.strictHeaders && (!headerTier || !(headerWidth > 0) || !(headerHeight > 0))) {
        this.headerMismatches++;
        this.frameFresh = false;
        this._recordClientEvent('header_missing', 'tier/size headers required', sourceSeq);
        return;
      }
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
        this.decodeErrors++;
        this.frameFresh = false;
        this._recordClientEvent('decode_error', String(err).slice(0, 120), sourceSeq);
        return;
      }
      if (token !== this.token) { bitmap.close(); return; }
      // ImageBitmap dimensions become 0 after close(); capture them first.
      const bitmapW = bitmap.width;
      const bitmapH = bitmap.height;
      this.decodedFrames++;
      this.decodedWidth = bitmapW;
      this.decodedHeight = bitmapH;
      this._emitTelemetry('decoded', { decode_done_mono_ms: nowMonoMs(),
                                       decode_done_unix: Date.now() / 1000,
                                       width: bitmapW, height: bitmapH });
      const sizeBad = (headerWidth > 0 && (bitmapW !== headerWidth ||
                                           bitmapH !== headerHeight)) ||
        (this.expectedDims && (bitmapW !== this.expectedDims.width ||
                               bitmapH !== this.expectedDims.height));
      if (sizeBad) {
        // Client-side verification of real decoded pixel size against the declared
        // output geometry; a mislabelled or upscaled stream is rejected, not shown.
        const detail = bitmapW + 'x' + bitmapH + '!=header ' +
                       headerWidth + 'x' + headerHeight;
        bitmap.close();
        this.dimensionMismatches++;
        this.frameFresh = false;
        this._recordClientEvent('dimension_mismatch', detail, sourceSeq);
        return;
      }
      const decodeDoneMono = nowMonoMs();
      const decodeDoneUnix = Date.now() / 1000;
      const ctx = this.canvas.getContext('2d');
      if (this.canvas.width !== bitmapW || this.canvas.height !== bitmapH) {
        this.canvas.width = bitmapW;
        this.canvas.height = bitmapH;
      }
      // Commit to the canvas: only now has the picture actually been shown.
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
      const drawMono = nowMonoMs();
      const drawUnix = Date.now() / 1000;

      const duplicateSeq = this.seenSourceSeqs.has(sourceSeq);
      let duplicateVisual = false;
      if (this._isLiveLayout()) {
        const visualHash = this._visualHash();
        duplicateVisual = (visualHash === this.lastVisualHash);
        this.lastVisualHash = visualHash;
      }
      const effectiveFresh = headerFresh && !duplicateBody && !duplicateVisual &&
                             !duplicateSeq && sourceSeq >= 0;
      if (sourceSeq >= 0) this.lastSourceSeq = sourceSeq;
      this.frameFresh = effectiveFresh;
      if (!effectiveFresh) {
        // Frozen / repeated / stale picture: bytes may still arrive, but this is not
        // a new valid displayed frame, so displayedFrames and valid-sample counts stay.
        this._emitTelemetry('stale', { source_frame_seq: sourceSeq, header_fresh: headerFresh,
                                       duplicate_body: duplicateBody,
                                       duplicate_visual: duplicateVisual,
                                       duplicate_seq: duplicateSeq, draw_mono_ms: drawMono });
        this.onFrame({ source_frame_seq: sourceSeq, frame_fresh: false,
                       displayed_frames: this.displayedFrames, stale: true });
        return;
      }
      this._accountStall(drawMono);
      this.displayedFrames++;
      this._rememberSeq(sourceSeq);
      this.lastDisplayMonoMs = drawMono;
      this.lastValidSourceSeq = sourceSeq;
      this.lastValidDisplayUnix = drawUnix;
      this.lastValidPublishUnix = publishUnix;

      const stage = {
        source_frame_seq: sourceSeq,
        source_publish_unix: publishUnix,
        recv_mono_ms: frame.recvMono, recv_unix: frame.recvUnix,
        decode_done_mono_ms: decodeDoneMono, decode_done_unix: decodeDoneUnix,
        draw_mono_ms: drawMono, draw_unix: drawUnix,
        decoded_width: bitmapW, decoded_height: bitmapH,
        header_width: headerWidth, header_height: headerHeight,
        canvas_width: this.canvas.width, canvas_height: this.canvas.height,
        stream_tier: this.streamTier || this.expectedTier || '',
        layout: layout,
        connection_id: this.connectionId,
        visible: this.visible, frame_fresh: true,
      };

      if (this.firstDisplayMonoMs === null) {
        this.firstDisplayMonoMs = drawMono;
        this.onFirstDisplay({
          client_request_start_mono_ms: this.requestStartMonoMs,
          client_first_display_mono_ms: drawMono,
          first_display_latency_ms: drawMono - this.requestStartMonoMs,
          source_frame_seq: sourceSeq, frame_fresh: true, visible: this.visible,
          decoded_width: bitmapW, decoded_height: bitmapH,
          stream_tier: stage.stream_tier,
        });
      }
      this.onFrame({ source_frame_seq: sourceSeq, frame_fresh: true,
                     displayed_frames: this.displayedFrames,
                     decoded_width: bitmapW, decoded_height: bitmapH,
                     stream_tier: stage.stream_tier });

      // Sampling: every SAMPLE_EVERY_N_FRAMES-th valid drawn frame, plus sampleNow().
      let sampleRec = null;
      if (this.displayedFrames % SAMPLE_EVERY_N_FRAMES === 0) {
        this.samples++;
        sampleRec = {
          event: 'latency_sample', client_seq: ++this.clientSeq, sample_index: this.samples,
          source_frame_seq: sourceSeq, source_publish_unix: publishUnix,
          client_display_mono_ms: drawMono,
          client_display_unix: drawUnix,
          visible: this.visible, frame_fresh: true,
        };
        // Only a real clock calibration supplies e2e fields; without one they stay
        // absent (never fabricated) because browser and server clocks have no shared epoch.
        this._attachCalibratedE2e(sampleRec);
      }

      // Following animation frame: a render callback, never a physical-screen proof.
      const pendingStage = stage;
      const pendingSample = sampleRec;
      const pendingPlayer = this;
      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => {
          const rafMono = nowMonoMs();
          const rafUnix = Date.now() / 1000;
          pendingPlayer.renderCallbacks++;
          const withRaf = Object.assign({}, pendingStage, {
            raf_mono_ms: rafMono, raf_unix: rafUnix,
            draw_to_raf_ms: Math.max(0, rafMono - drawMono),
          });
          pendingPlayer._emitTelemetry('draw', withRaf);
          if (pendingSample) {
            pendingSample.client_raf_mono_ms = rafMono;
            pendingSample.client_raf_unix = rafUnix;
            pendingSample.draw_to_raf_ms = Math.max(0, rafMono - drawMono);
            pendingPlayer._attachStageLatency(pendingSample, withRaf);
            pendingPlayer.pending.push(pendingSample);
            pendingPlayer._emitTelemetry('sample', pendingSample);
          }
        });
      } else {
        withRafFallback(this, stage);
      }
    }

    _attachStageLatency(rec, stage) {
      const cal = this._currentCal();
      if (!cal) return rec;
      const offset_s = cal.offset_ms / 1000;
      const gw = (unix) => unix + offset_s;
      const pub = stage.source_publish_unix;
      if (Number.isFinite(pub) && pub > 0) {
        // Raw (signed) stage deltas: a negative publish->draw value means the
        // calibrated cross-machine reference is broken (the canvas commit would
        // have to precede the frame publication). Such a record is not a
        // measurement, so it is flagged unusable instead of being clamped to 0:
        // a clamped 0 would contradict the raw timestamps it is derived from.
        const raw_recv = (gw(stage.recv_unix) - pub) * 1000;
        const raw_decode = (gw(stage.decode_done_unix) - pub) * 1000;
        const raw_draw = (gw(stage.draw_unix) - pub) * 1000;
        const raw_raf = (gw(stage.raf_unix) - pub) * 1000;
        if (raw_recv < 0 || raw_decode < 0 || raw_draw < 0 || raw_raf < 0) {
          rec.latency_usable = false;
          rec.latency_unusable_reason = 'clock_reference_negative_delta';
          this.unusableSamples = (this.unusableSamples || 0) + 1;
          return rec;
        }
        rec.publish_to_recv_ms = raw_recv;
        rec.publish_to_decode_ms = raw_decode;
        rec.publish_to_draw_ms = raw_draw;
        rec.publish_to_raf_ms = raw_raf;
        rec.e2e_latency_ms = rec.publish_to_draw_ms;
        rec.e2e_basis = 'calibrated_clock';
        rec.e2e_error_ms = cal.error_ms;
        rec.clock_offset_ms = cal.offset_ms;
        rec.clock_error_ms = cal.error_ms;
      }
      rec.draw_to_raf_ms = stage.draw_to_raf_ms;
      rec.recv_mono_ms = stage.recv_mono_ms;
      rec.decode_done_mono_ms = stage.decode_done_mono_ms;
      rec.draw_mono_ms = stage.draw_mono_ms;
      rec.raf_mono_ms = stage.raf_mono_ms;
      rec.recv_unix = stage.recv_unix;
      rec.decode_done_unix = stage.decode_done_unix;
      rec.draw_unix = stage.draw_unix;
      rec.raf_unix = stage.raf_unix;
      rec.source_gateway_draw_unix = stage.draw_unix + offset_s;
      rec.source_gateway_recv_unix = stage.recv_unix + offset_s;
      rec.source_gateway_raf_unix = stage.raf_unix + offset_s;
      rec.decoded_width = stage.decoded_width;
      rec.decoded_height = stage.decoded_height;
      rec.header_width = stage.header_width;
      rec.header_height = stage.header_height;
      rec.canvas_width = stage.canvas_width;
      rec.canvas_height = stage.canvas_height;
      rec.stream_tier = stage.stream_tier;
      rec.layout = stage.layout;
      rec.connection_id = stage.connection_id;
      rec.visible = stage.visible;
      rec.frame_fresh = true;
      return rec;
    }

    _currentCal() {
      if (!this.clockProvider) return null;
      let cal = null;
      try { cal = this.clockProvider(); } catch (_) { cal = null; }
      if (cal && Number.isFinite(cal.offset_ms) && Number.isFinite(cal.error_ms) &&
          cal.error_ms >= 0) return cal;
      return null;
    }

    _accountStall(nowMono) {
      if (this.lastDisplayMonoMs === null) return;
      const gap = nowMono - this.lastDisplayMonoMs;
      if (gap >= STALL_THRESHOLD_MS) {
        this.stallCount++;
        this.stallMs += gap;
        this._emitTelemetry('stall', { gap_ms: gap, at_mono_ms: nowMono });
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
        if (e2e < 0) {
          // Broken cross-machine reference: not a measurement, never clamped to 0.
          rec.latency_usable = false;
          rec.latency_unusable_reason = 'clock_reference_negative_delta';
          this.unusableSamples = (this.unusableSamples || 0) + 1;
          return rec;
        }
        rec.e2e_latency_ms = e2e;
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

  function withRafFallback(player, stage) {
    const withRaf = Object.assign({}, stage, {
      raf_mono_ms: null, raf_unix: null, draw_to_raf_ms: null,
    });
    player._emitTelemetry('draw', withRaf);
  }

  global.VerifiablePlayer = VerifiablePlayer;
  global.NETCAM_HEARTBEAT_INTERVAL_MS = HEARTBEAT_INTERVAL_MS;
})(window);
