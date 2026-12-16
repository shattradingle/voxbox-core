(() => {
  "use strict";

  const BINARY_MAGIC_0 = 0x56; // 'V'
  const BINARY_MAGIC_1 = 0x50; // 'P'

  function createAudioController(state, els, hooks) {
    const queued = new Set();
    let output = null;
    let cursor = 0;
    let finishedTurn = null;
    let micRequest = 0;

    function interrupt() {
      finishedTurn = null;
      for (const source of queued) {
        source.onended = null;
        source.stop();
      }
      queued.clear();
      cursor = 0;
    }

    function mute() {
      interrupt();
      if (output) output.close();
      output = null;
      els.soundBtn.textContent = "Sound off";
      els.soundBtn.setAttribute("aria-pressed", "false");
    }

    async function toggleSound() {
      if (output) return mute();
      try {
        output = new AudioContext();
        await output.resume();
        if (!output) return;
        els.soundBtn.textContent = "Sound on";
        els.soundBtn.setAttribute("aria-pressed", "true");
      } catch {
        mute();
        els.soundBtn.textContent = "Retry sound";
      }
    }

    function finish(turnId) {
      finishedTurn = turnId;
      if (queued.size || !finishedTurn) return;
      hooks.sendJson({ type: "playback_done", turn_id: finishedTurn });
      finishedTurn = null;
      hooks.setVoiceState("listening");
    }

    function pushWaveLevel(rms) {
      const clamped = Math.max(0.02, Math.min(1.0, rms));
      state.waveSamples[state.waveIdx % state.waveSamples.length] = clamped;
      state.waveIdx += 1;
    }

    function handleBinaryPcm(arrayBuf) {
      const bytes = new Uint8Array(arrayBuf);
      let offset = 0;
      if (bytes.length >= 4 && bytes[0] === BINARY_MAGIC_0 && bytes[1] === BINARY_MAGIC_1) {
        if (bytes[2] !== 2) return;
        offset = 4;
      }
      const view = new DataView(arrayBuf, offset);
      const samples = Math.floor(view.byteLength / 2);
      if (samples <= 0) return;
      const rate = offset ? [16000, 24000, 22050, 48000][bytes[3]] : 16000;
      if (!rate) return;
      const buffer = output?.state === "running" ? output.createBuffer(1, samples, rate) : null;
      const channel = buffer?.getChannelData(0);
      let sumSq = 0;
      for (let i = 0; i < samples; i += 1) {
        const s = view.getInt16(i * 2, true) / 32768.0;
        if (channel) channel[i] = s;
        sumSq += s * s;
      }
      if (buffer) {
        const source = output.createBufferSource();
        source.buffer = buffer;
        source.connect(output.destination);
        queued.add(source);
        source.onended = () => {
          queued.delete(source);
          if (finishedTurn) finish(finishedTurn);
        };
        cursor = Math.max(cursor, output.currentTime);
        source.start(cursor);
        cursor += buffer.duration;
      }
      const rms = Math.sqrt(sumSq / samples);
      pushWaveLevel(Math.max(0.18, rms * 3.2));
    }

    function stopMic() {
      micRequest += 1;
      state.micActive = false;
      if (state.audioProcessor) {
        state.audioProcessor.disconnect();
        state.audioProcessor = null;
      }
      if (state.audioCtx) {
        state.audioCtx.close();
        state.audioCtx = null;
      }
      if (state.mediaStream) {
        state.mediaStream.getTracks().forEach((t) => t.stop());
        state.mediaStream = null;
      }
      hooks.setVoiceState("idle");
    }

    async function toggleMic() {
      if (state.voiceState === "speaking") {
        hooks.triggerBargeIn("orb_tap");
        return;
      }
      if (state.micActive) {
        stopMic();
        return;
      }
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        hooks.setVoiceState("listening");
        return;
      }
      const request = ++micRequest;
      const socket = state.ws;
      if (!socket || socket.readyState !== WebSocket.OPEN) return;
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            sampleRate: 16000,
            echoCancellation: true,
            noiseSuppression: true,
          },
        });
        if (request !== micRequest || socket !== state.ws || socket.readyState !== WebSocket.OPEN) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        state.mediaStream = stream;
        const ctx = new AudioContext({ sampleRate: 16000 });
        state.audioCtx = ctx;
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(512, 1, 1);
        proc.onaudioprocess = (ev) => {
          if (request !== micRequest || socket !== state.ws) return;
          const input = ev.inputBuffer.getChannelData(0);
          const out = new ArrayBuffer(4 + input.length * 2);
          const u8 = new Uint8Array(out);
          u8[0] = BINARY_MAGIC_0;
          u8[1] = BINARY_MAGIC_1;
          u8[2] = 1; // CLIENT_PCM
          u8[3] = 0; // 16000 Hz
          const view = new DataView(out, 4);
          let sumSq = 0;
          for (let i = 0; i < input.length; i += 1) {
            const s = Math.max(-1, Math.min(1, input[i]));
            sumSq += s * s;
            view.setInt16(i * 2, s < 0 ? s * 32768 : s * 32767, true);
          }
          pushWaveLevel(Math.sqrt(sumSq / input.length) * 3.5);
          if (state.ws && state.ws.readyState === WebSocket.OPEN) {
            state.ws.send(out);
          }
        };
        src.connect(proc);
        proc.connect(ctx.destination);
        state.audioProcessor = proc;
        state.micActive = true;
        hooks.setVoiceState("listening");
      } catch (_) {
        if (request === micRequest) stopMic();
      }
    }

    function drawWaveform() {
      const canvas = els.waveform;
      const ctx = canvas.getContext("2d");
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      ctx.strokeStyle = "rgba(139, 155, 180, 0.2)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();

      const n = state.waveSamples.length;
      const barW = w / n;
      const now = performance.now() / 420;
      for (let i = 0; i < n; i += 1) {
        const idx = (state.waveIdx + i) % n;
        const sample = state.waveSamples[idx];
        const idleWave = 0.06 + 0.04 * Math.sin(now + i * 0.28);
        const amp = Math.max(idleWave, sample);
        const barH = Math.max(4, amp * (h - 14));
        const x = i * barW + barW * 0.2;
        const y = (h - barH) / 2;
        ctx.fillStyle = state.voiceState === "speaking" ? "#818cf8" : "#38bdf8";
        ctx.fillRect(x, y, Math.max(2, barW * 0.56), barH);
        state.waveSamples[idx] *= 0.96;
      }
      window.requestAnimationFrame(drawWaveform);
    }

    return {
      interrupt, mute, toggleSound, finish,
      pushWaveLevel,
      handleBinaryPcm,
      toggleMic,
      stopMic,
      drawWaveform,
    };
  }

  window.VoxboxAudio = { createAudioController };
})();
