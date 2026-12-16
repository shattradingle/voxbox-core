# Android & Web Pairing (TOFU WSS)

`voxbox` connects phone and browser clients to your daemon over WebSockets (`wss://` or `ws://`) with Trust-On-First-Use (TOFU) SHA-256 certificate pinning and an idempotent offline command outbox.

## 1. Generate a Pairing Payload

Run `voxbox pair` on the host running the daemon (for example using your MagicDNS / Tailscale hostname or LAN IP):

```bash
uv run python -m voxbox.cli pair --host my-host.example.ts.net --port 8798
```

For machine-readable output (QR generators, scripts, tests):

```bash
uv run python -m voxbox.cli pair --host my-host.example.ts.net --port 8798 --json
```

This creates and reuses:
- A 24-byte URL-safe pairing token stored at `$XDG_DATA_HOME/voxbox/pair_token` (`chmod 600`).
- A P-256 TLS certificate and SHA-256 fingerprint under `$XDG_DATA_HOME/voxbox/certs/`.

The emitted JSON includes `host`, `port`, `scheme`, `ws_url`, `token`, `tofu_sha256` (also exposed as `fingerprint` and `sha256`), and `payload_uri` (`voxbox://pair?...`).

## 2. Pair the Android Client

1. Build or install the unified Android APK from `clients/android/`.
2. Open **Pair**, scan the `voxbox://pair?...` QR code (or paste the JSON/URI).
3. The app pins `tofu_sha256` in its OkHttp trust manager and authenticates over `/ws` using the pairing token.

### IRL Earbud & Offline Behaviour

- **Earbud tap (`MediaButtonTrigger`):** Single AVRCP button press opens a turn from your pocket with 600 ms debounce so accidental double-taps do not clip speech.
- **Instant barge-in:** Speaking during playback sends `barge_in`, flushes Android `AudioTrack` immediately, and cancels server TTS/LLM via `AbortSignal`.
- **Offline outbox:** Commands issued in dead zones (subway/elevator) queue in Room (up to 50 commands / 48 h) with idempotent `client_msg_id` values acknowledged by `outbox_ack` on reconnect.
- **1-tap approvals:** Destructive or external MCP calls push an `approval_request` card to the phone showing the exact parameters and SHA-256 digest before executing.

## 3. Web HUD

When the daemon is running on `127.0.0.1:8798`, open the minimalist Web HUD in your browser for live voice orb feedback, waveform, transcript, rich card drawer, per-turn latency HUD, and tool approvals.
