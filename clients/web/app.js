(() => {
  "use strict";

  const els = {
    connDot: document.getElementById("conn-dot"),
    connPill: document.getElementById("conn-pill"),
    fpPill: document.getElementById("fp-pill"),
    orb: document.getElementById("voice-orb"),
    stateLabel: document.getElementById("state-label"),
    stateHint: document.getElementById("state-hint"),
    waveform: document.getElementById("waveform"),
    approvalStack: document.getElementById("approval-stack"),
    transcriptFeed: document.getElementById("transcript-feed"),
    outboxStatus: document.getElementById("outbox-status"),
    composerForm: document.getElementById("composer-form"),
    composerInput: document.getElementById("composer-input"),
    soundBtn: document.getElementById("sound-btn"),
    locationBtn: document.getElementById("location-btn"),
    bargeBtn: document.getElementById("barge-btn"),
    drawer: document.getElementById("card-drawer"),
    drawerToggle: document.getElementById("drawer-toggle"),
    drawerClose: document.getElementById("drawer-close"),
    cardList: document.getElementById("card-list"),
    cardEmpty: document.getElementById("card-empty"),
    cardCount: document.getElementById("card-count"),
    settingsBtn: document.getElementById("settings-btn"),
    connectModal: document.getElementById("connect-modal"),
    cfgUrl: document.getElementById("cfg-url"),
    cfgToken: document.getElementById("cfg-token"),
    cfgPair: document.getElementById("cfg-pair"),
    cfgCancel: document.getElementById("cfg-cancel"),
    cfgSave: document.getElementById("cfg-save"),
    mVad: document.getElementById("m-vad"),
    mStt: document.getElementById("m-stt"),
    mLlm: document.getElementById("m-llm"),
    mTts: document.getElementById("m-tts"),
    mTotal: document.getElementById("m-total"),
    mRss: document.getElementById("m-rss"),
  };

  function defaultWsUrl() {
    const params = new URLSearchParams(window.location.search);
    if (params.get("ws")) return params.get("ws");
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws`;
  }

  function readInitialToken() {
    const params = new URLSearchParams(window.location.search);
    return params.get("token") || window.localStorage.getItem("voxbox_token") || "";
  }

  const state = {
    ws: null,
    wsUrl: defaultWsUrl(),
    token: readInitialToken(),
    voiceState: "idle",
    micActive: false,
    mediaStream: null,
    audioCtx: null,
    audioProcessor: null,
    cards: [],
    pendingOutbox: new Set(),
    activeReplyBubble: null,
    waveSamples: new Float32Array(96),
    waveIdx: 0,
    reconnectTimer: null,
    reconnectAttempt: 0,
    msgSeq: 0,
  };

  function nextMsgId() {
    state.msgSeq += 1;
    return `web-${Date.now()}-${state.msgSeq}`;
  }

  function setConnState(status) {
    els.connDot.dataset.state = status;
    els.connPill.textContent = status;
  }

  function setVoiceState(next) {
    state.voiceState = next || "idle";
    els.orb.dataset.state = state.voiceState;
    els.stateLabel.textContent = state.voiceState;
    if (state.voiceState === "speaking") {
      els.stateHint.textContent = "tap orb or Barge-In to interrupt";
    } else if (state.voiceState === "listening") {
      els.stateHint.textContent = "listening for voice or text";
    } else {
      els.stateHint.textContent = "tap orb to listen or barge in";
    }
  }

  function updateOutboxIndicator() {
    const n = state.pendingOutbox.size;
    els.outboxStatus.textContent = n === 0 ? "outbox synced" : `${n} pending ack`;
  }

  function sendJson(obj) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  function sendJsonWithAck(obj) {
    const clientMsgId = nextMsgId();
    state.pendingOutbox.add(clientMsgId);
    updateOutboxIndicator();
    return sendJson({ ...obj, client_msg_id: clientMsgId });
  }

  function sendCommandText(text) {
    const clean = String(text || "").trim();
    if (!clean) return;
    sendJsonWithAck({ type: "text", text: clean });
  }

  function sendApprovalResponse(approvalId, approved) {
    sendJsonWithAck({
      type: "approval_response",
      approval_id: approvalId,
      approved,
    });
  }

  function triggerBargeIn(reason = "hud_button") {
    audio.interrupt();
    setVoiceState("barge-in");
    sendJson({ type: "barge_in", reason });
  }

  const audio = window.VoxboxAudio.createAudioController(state, els, {
    setVoiceState,
    triggerBargeIn,
    sendJson,
  });
  const cards = window.VoxboxCards.createCardsController(state, els, {
    sendCommandText,
    sendApprovalResponse,
  });

  const results = new Set();
  let locationEnabled = false;
  function setLocation(enabled) {
    locationEnabled = enabled;
    els.locationBtn.textContent = enabled ? "Location on" : "Location off";
    els.locationBtn.setAttribute("aria-pressed", String(enabled));
    sendJson({ type: "location_mode", enabled });
  }

  function locate() {
    if (!locationEnabled) return;
    const ws = state.ws;
    navigator.geolocation.getCurrentPosition(({ coords, timestamp }) => {
      if (ws !== state.ws || !locationEnabled) return;
      sendJson({ type: "loc", lat: coords.latitude, lon: coords.longitude,
        accuracy_m: coords.accuracy, ts_ms: timestamp });
    }, () => {
      if (ws === state.ws && locationEnabled) {
        setLocation(false);
        els.locationBtn.textContent = "Retry location";
      }
    }, { enableHighAccuracy: true, timeout: 5000, maximumAge: 15000 });
  }

  function handleControlFrame(msg) {
    switch (msg.type) {
      case "hello":
        setConnState("connected");
        if (locationEnabled) setLocation(true);
        setVoiceState("listening");
        if (msg.fingerprint_sha256) {
          els.fpPill.textContent = `TOFU ${String(msg.fingerprint_sha256).slice(0, 17)}`;
          els.fpPill.classList.remove("hidden");
        }
        break;
      case "location_request":
        locate();
        break;
      case "job_result":
        if (!msg.event_id) break;
        if (!results.has(msg.event_id)) {
          cards.appendBubble("assistant", [msg.title, msg.text].filter(Boolean).join(" · "));
          results.add(msg.event_id);
          if (results.size > 256) results.delete(results.values().next().value);
        }
        sendJson({ type: "result_ack", event_id: msg.event_id });
        break;
      case "state":
        setVoiceState(msg.state);
        break;
      case "ping":
        sendJson({ type: "pong", ts: msg.ts });
        break;
      case "asr": {
        const interim = els.transcriptFeed.querySelector('[data-interim="1"]');
        if (interim) interim.remove();
        cards.appendBubble("user", msg.text || "", !msg.is_final);
        audio.pushWaveLevel(0.55);
        break;
      }
      case "reply_open":
        state.activeReplyBubble = cards.appendBubble("assistant", "");
        break;
      case "reply_delta":
        if (!state.activeReplyBubble) {
          state.activeReplyBubble = cards.appendBubble("assistant", "");
        }
        state.activeReplyBubble.querySelector(".bubble-body").textContent += msg.text || "";
        els.transcriptFeed.scrollTop = els.transcriptFeed.scrollHeight;
        break;
      case "say":
        if (!state.activeReplyBubble) {
          cards.appendBubble("assistant", msg.text || "");
        }
        state.activeReplyBubble = null;
        break;
      case "card":
        cards.renderCard(msg);
        break;
      case "approval_request":
        cards.renderApprovalRequest(msg);
        break;
      case "approval_response":
        if (msg.approval_id) cards.markApprovalResolved(msg.approval_id, Boolean(msg.approved));
        break;
      case "barge_in":
        audio.interrupt();
        setVoiceState("listening");
        state.activeReplyBubble = null;
        break;
      case "playback_done":
        audio.finish(msg.turn_id);
        break;
      case "metrics":
        cards.updateMetrics(msg);
        break;
      case "outbox_ack":
        if (msg.client_msg_id) {
          state.pendingOutbox.delete(msg.client_msg_id);
          updateOutboxIndicator();
        }
        break;
      case "error":
        setConnState("error");
        setVoiceState("error");
        cards.appendBubble("assistant", `Error (${msg.code || "ws"}): ${msg.message || "unknown"}`);
        break;
      default:
        break;
    }
  }

  function connect() {
    if (state.reconnectTimer) {
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
    if (state.ws) {
      audio.mute();
      audio.stopMic();
      setLocation(false);
      try { state.ws.close(); } catch (_) { /* ignore */ }
    }
    setConnState("connecting");
    setVoiceState("connecting");

    const ws = new WebSocket(state.wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.addEventListener("open", () => {
      if (state.ws !== ws) return;
      state.reconnectAttempt = 0;
      const hello = {
        type: "hello",
        client: "voxbox-web-hud",
        version: "0.1.0",
        results: true,
        route: "speaker",
      };
      if (state.token) hello.token = state.token;
      ws.send(JSON.stringify(hello));
    });

    ws.addEventListener("message", (ev) => {
      if (state.ws !== ws) return;
      if (typeof ev.data === "string") {
        try {
          handleControlFrame(JSON.parse(ev.data));
        } catch (_) {
          // ignore malformed frames
        }
      } else if (ev.data instanceof ArrayBuffer) {
        audio.handleBinaryPcm(ev.data);
      }
    });

    ws.addEventListener("close", () => {
      if (state.ws !== ws) return;
      audio.mute();
      audio.stopMic();
      setLocation(false);
      setConnState("reconnecting");
      setVoiceState("reconnecting");
      const delay = Math.min(15000, 1000 * Math.pow(2, state.reconnectAttempt));
      state.reconnectAttempt += 1;
      state.reconnectTimer = setTimeout(connect, delay);
    });
  }

  function parsePairingUri(raw) {
    const clean = raw.trim();
    if (!clean.startsWith("voxbox://")) return null;
    const url = new URL(clean.replace("voxbox://", "https://"));
    const host = url.searchParams.get("host") || "127.0.0.1";
    const port = url.searchParams.get("port") || "8798";
    const token = url.searchParams.get("token") || "";
    const tls = url.searchParams.get("tls") !== "0";
    return { wsUrl: `${tls ? "wss" : "ws"}://${host}:${port}/ws`, token };
  }

  els.soundBtn.addEventListener("click", audio.toggleSound);
  els.locationBtn.disabled = !navigator.geolocation;
  els.locationBtn.addEventListener("click", () => setLocation(!locationEnabled));
  els.orb.addEventListener("click", audio.toggleMic);
  els.bargeBtn.addEventListener("click", () => triggerBargeIn("hud_button"));
  els.drawerToggle.addEventListener("click", () => {
    cards.setDrawerOpen(els.drawer.dataset.open !== "true");
  });
  els.drawerClose.addEventListener("click", () => cards.setDrawerOpen(false));

  els.composerForm.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const val = els.composerInput.value.trim();
    if (!val) return;
    els.composerInput.value = "";
    sendCommandText(val);
  });

  els.settingsBtn.addEventListener("click", () => {
    els.cfgUrl.value = state.wsUrl;
    els.cfgToken.value = state.token;
    els.cfgPair.value = "";
    els.connectModal.classList.remove("hidden");
  });
  els.cfgCancel.addEventListener("click", () => els.connectModal.classList.add("hidden"));
  els.cfgPair.addEventListener("input", () => {
    try {
      const parsed = parsePairingUri(els.cfgPair.value);
      if (parsed) {
        els.cfgUrl.value = parsed.wsUrl;
        els.cfgToken.value = parsed.token;
      }
    } catch (_) {
      // ignore partial input
    }
  });
  els.cfgSave.addEventListener("click", () => {
    state.wsUrl = els.cfgUrl.value.trim() || defaultWsUrl();
    state.token = els.cfgToken.value.trim();
    if (state.token) window.localStorage.setItem("voxbox_token", state.token);
    els.connectModal.classList.add("hidden");
    connect();
  });

  audio.drawWaveform();
  connect();
})();
