"""Tests for clients/web static HUD serving and live WS HUD frame contract."""

from __future__ import annotations

from pathlib import Path

from starlette.testclient import TestClient

from voxbox.daemon import BrainReply, DaemonComponents, DaemonConfig, VoxboxDaemon

WEB_DIR = Path(__file__).resolve().parents[1] / "clients" / "web"


class _CardBrain:
    async def respond(self, transcript: str, context: dict) -> BrainReply:
        _ = context
        return BrainReply(
            text=f"Quick reply for {transcript}.",
            cards=[
                {
                    "id": "card-1",
                    "kind": "route",
                    "title": "Station Route",
                    "summary": "14 min walk, 9 min bus",
                    "payload": {"walk": "14m", "bus": "9m"},
                    "actions": [{"id": "go", "label": "Start"}],
                }
            ],
        )


def test_web_hud_static_files_served_and_clean() -> None:
    assert (WEB_DIR / "index.html").is_file()
    assert (WEB_DIR / "styles.css").is_file()
    assert (WEB_DIR / "app.js").is_file()

    daemon = VoxboxDaemon(
        config=DaemonConfig(auth_token=None, web_dir=WEB_DIR),
        components=DaemonComponents(brain=_CardBrain()),
    )
    client = TestClient(daemon.create_app())

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    html = index_resp.text
    for expected_id in (
        'id="voice-orb"',
        'id="waveform"',
        'id="transcript-feed"',
        'id="card-drawer"',
        'id="latency-hud"',
        'id="approval-stack"',
    ):
        assert expected_id in html

    # No external CDN script/font dependencies
    assert "cdn.jsdelivr.net" not in html
    assert "unpkg.com" not in html
    assert "fonts.googleapis.com" not in html

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--bg:" in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "approval_response" in js_resp.text
    assert "barge_in" in js_resp.text
    assert "outbox_ack" in js_resp.text
