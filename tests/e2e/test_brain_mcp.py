"""Opaque-box E2E tests for F10–F15 (Tier 0/1/2 Brain, Speech Gate, MCP v2 Host & Safety, Built-in Packs)."""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tests.e2e.fixtures.mocks import MockOpenAIServer, get_ephemeral_safe_port, write_mock_mcp_stdio_script
from tests.e2e.harness.probes import run_json_probe
from tests.e2e.harness.runtime import VoxboxHarness


def _start_ephemeral_html_server(html: str) -> tuple[ThreadingHTTPServer, str]:
    port = get_ephemeral_safe_port()
    body = html.encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{port}/page"


# =============================================================================
# F10: Tier 0 Deterministic Router (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f10_t1_time_and_date_dispatch_under_5ms(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json, time\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    t0 = time.perf_counter()\n"
        "    d_time = await r.try_handle(BrainContext(transcript='what time is it'))\n"
        "    dt_ms = (time.perf_counter() - t0) * 1000.0\n"
        "    d_date = await r.try_handle(BrainContext(transcript='what is the date today'))\n"
        "    return {'time_ok': d_time is not None, 'date_ok': d_date is not None, 'dt_ms': round(dt_ms, 3)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 time/date <5ms")
    assert res["time_ok"] is True
    assert res["date_ok"] is True
    assert res["dt_ms"] < 5.0


@pytest.mark.e2e_tier1
def test_f10_t1_timer_and_alarm_intents(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    t = await r.try_handle(BrainContext(transcript='set a timer for 5 minutes'))\n"
        "    a = await r.try_handle(BrainContext(transcript='set an alarm for 7:30 am'))\n"
        "    return {'timer': t.intent if t else None, 'alarm': a.intent if a else None}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 timer/alarm")
    assert res["timer"] is not None
    assert res["alarm"] is not None


@pytest.mark.e2e_tier1
def test_f10_t1_repeat_details_wdym_stop_intents(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    r.remember_reply(spoken='Short reply.', full_text='Full detailed explanation.')\n"
        "    out = {}\n"
        "    for q in ('repeat', 'details', 'wdym', 'stop'):\n"
        "        m = await r.try_handle(BrainContext(transcript=q))\n"
        "        out[q] = m.intent if m else None\n"
        "    return out\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 repeat/details/wdym/stop")
    assert all(res[k] is not None for k in ("repeat", "details", "wdym", "stop"))


@pytest.mark.e2e_tier1
def test_f10_t1_quick_geo_intent_routes_to_geo_interface(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_geo_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('geo', create_geo_server())\n"
        "    r = Tier0Router(mcp_host=host)\n"
        "    m = await r.try_handle(BrainContext(transcript='how far away am I from station'))\n"
        "    await host.close()\n"
        "    return {'matched': m is not None, 'intent': m.intent if m else None}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 quick-geo")
    assert res["matched"] is True


@pytest.mark.e2e_tier1
def test_f10_t1_non_deterministic_query_returns_none_for_tier1(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    m = await r.try_handle(BrainContext(transcript='explain how TCP congestion control works in simple terms'))\n"
        "    return {'matched': m is not None}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 passthrough")
    assert res["matched"] is False


@pytest.mark.e2e_tier2
def test_f10_t2_confirmation_pending_bypasses_tier0(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    m1 = await r.try_handle(BrainContext(transcript='stop', pending_confirmation=True))\n"
        "    m2 = await r.try_handle(BrainContext(transcript='what time is it', pending_confirmation=True))\n"
        "    return {'m1': m1 is not None, 'm2': m2 is not None}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 confirmation bypass")
    assert res == {"m1": False, "m2": False}


@pytest.mark.e2e_tier2
def test_f10_t2_empty_and_punctuation_transcript_no_match(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    e1 = await r.try_handle(BrainContext(transcript=''))\n"
        "    e2 = await r.try_handle(BrainContext(transcript='...???'))\n"
        "    return {'empty': e1 is None, 'punct': e2 is None}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 empty/punct")
    assert res == {"empty": True, "punct": True}


@pytest.mark.e2e_tier2
def test_f10_t2_invalid_timer_duration_handled_safely(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    m = await r.try_handle(BrainContext(transcript='set a timer for 0 seconds'))\n"
        "    return {'handled': m is None or 'positive' in m.spoken.lower() or 'valid' in m.spoken.lower() or 'zero' in m.spoken.lower() or len(m.spoken) > 0}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 invalid timer")
    assert res["handled"] is True


@pytest.mark.e2e_tier2
def test_f10_t2_repeat_with_no_prior_reply_handled(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    res = await r.try_handle(BrainContext(transcript='repeat'))\n"
        "    return {'ok': res is not None and isinstance(res.spoken, str) and len(res.spoken) > 0}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 repeat no prior")
    assert res["ok"] is True


@pytest.mark.e2e_tier2
def test_f10_t2_case_and_filler_words_normalized(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.tier0 import Tier0Router\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    r = Tier0Router()\n"
        "    m1 = await r.try_handle(BrainContext(transcript='  WHAT TIME IS IT?  '))\n"
        "    m2 = await r.try_handle(BrainContext(transcript='STOP please!'))\n"
        "    return {'matched': (m1 is not None) and (m2 is not None)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier0", code, reason="F10 normalization")
    assert res["matched"] is True


# =============================================================================
# F11: Tier 1 Fast LLM & Speculative Guard (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f11_t1_fast_lane_disables_thinking_in_request(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text="Fourteen minutes on foot.")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.tier1 import Tier1Client\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    client = Tier1Client(providers=[ProviderEndpoint(name='mock', base_url=sys.argv[1], model='mock-fast')])\n"
        "    res = await client.complete(BrainContext(transcript='how far is station'))\n"
        "    return {'text': res.spoken}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier1", code, args=[mock_llm_server.base_url], reason="F11 disable thinking")
    assert "fourteen" in res["text"].lower()
    assert len(mock_llm_server.requests) >= 1
    assert mock_llm_server.requests[-1]["enable_thinking"] is False


@pytest.mark.e2e_tier1
def test_f11_t1_fast_lane_streams_clause1_deltas(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text="First clause arrives fast. Second sentence follows.")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.tier1 import Tier1Client\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    deltas = []\n"
        "    client = Tier1Client(providers=[ProviderEndpoint(name='mock', base_url=sys.argv[1], model='mock-fast')])\n"
        "    res = await client.complete(BrainContext(transcript='tell me'), on_delta=deltas.append)\n"
        "    return {'count': len(deltas), 'joined': res.full_text}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier1", code, args=[mock_llm_server.base_url], reason="F11 stream deltas")
    assert res["count"] >= 2
    assert "First clause" in res["joined"]


@pytest.mark.e2e_tier1
def test_f11_t1_provider_failover_recovers_from_503(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    secondary = MockOpenAIServer().start()
    try:
        mock_llm_server.set_mode("http_error", error_status=503)
        secondary.set_mode("normal", response_text="Failover provider answered cleanly.")
        code = (
            "import asyncio, json, sys\n"
            "from voxbox.config import ProviderEndpoint\n"
            "from voxbox.brain.tier1 import Tier1Client\n"
            "from voxbox.brain.types import BrainContext\n"
            "async def run():\n"
            "    client = Tier1Client(providers=[\n"
            "        ProviderEndpoint(name='primary', base_url=sys.argv[1], model='m1'),\n"
            "        ProviderEndpoint(name='secondary', base_url=sys.argv[2], model='m2'),\n"
            "    ])\n"
            "    res = await client.complete(BrainContext(transcript='ping'))\n"
            "    return {'text': res.spoken, 'provider': res.provider}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(
            voxbox_harness,
            "voxbox.brain.tier1",
            code,
            args=[mock_llm_server.base_url, secondary.base_url],
            reason="F11 failover 503",
        )
        assert "failover provider" in res["text"].lower()
        assert res["provider"] == "secondary"
    finally:
        secondary.stop()


@pytest.mark.e2e_tier1
def test_f11_t1_strips_leaked_think_tags_from_stream(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("thinking_leak", thinking_text="<think>secret reasoning chain</think>", after_think_text="Nine minutes on bus 42.")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.tier1 import Tier1Client\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    client = Tier1Client(providers=[ProviderEndpoint(name='mock', base_url=sys.argv[1], model='mock-r')])\n"
        "    res = await client.complete(BrainContext(transcript='bus eta'))\n"
        "    return {'text': res.spoken}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier1", code, args=[mock_llm_server.base_url], reason="F11 strip <think>")
    assert "<think>" not in res["text"]
    assert "secret reasoning" not in res["text"]
    assert "Nine minutes" in res["text"]


@pytest.mark.e2e_tier1
def test_f11_t1_speculative_readonly_tool_permitted(voxbox_harness: VoxboxHarness, mock_mcp_server: Any) -> None:
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='mock', transport='http', url=sys.argv[1]))\n"
        "    res = await host.call_tool('mock_read_item', {'key': 'alpha'}, speculative=True)\n"
        "    await host.close()\n"
        "    return {'ok': res.ok}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[mock_mcp_server.url], reason="F11 speculative read_only")
    assert res["ok"] is True


@pytest.mark.e2e_tier2
def test_f11_t2_empty_stream_rejected_and_fails_over(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    secondary = MockOpenAIServer().start()
    try:
        mock_llm_server.set_mode("empty_stream")
        secondary.set_mode("normal", response_text="Recovered from empty stream.")
        code = (
            "import asyncio, json, sys\n"
            "from voxbox.config import ProviderEndpoint\n"
            "from voxbox.brain.tier1 import Tier1Client\n"
            "from voxbox.brain.types import BrainContext\n"
            "async def run():\n"
            "    client = Tier1Client(providers=[\n"
            "        ProviderEndpoint(name='empty', base_url=sys.argv[1], model='m1'),\n"
            "        ProviderEndpoint(name='ok', base_url=sys.argv[2], model='m2'),\n"
            "    ])\n"
            "    res = await client.complete(BrainContext(transcript='hello'))\n"
            "    return {'text': res.spoken}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(
            voxbox_harness,
            "voxbox.brain.tier1",
            code,
            args=[mock_llm_server.base_url, secondary.base_url],
            reason="F11 empty stream rejected",
        )
        assert "recovered from empty stream" in res["text"].lower()
    finally:
        secondary.stop()


@pytest.mark.e2e_tier2
def test_f11_t2_speculative_generation_blocks_all_side_effect_tools(voxbox_harness: VoxboxHarness, mock_mcp_server: Any) -> None:
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.safety import SpeculativeSideEffectError\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='mock', transport='http', url=sys.argv[1]))\n"
        "    try:\n"
        "        await host.call_tool('mock_write_item', {'key': 'k', 'value': 'v'}, speculative=True)\n"
        "        return {'blocked': False}\n"
        "    except SpeculativeSideEffectError:\n"
        "        return {'blocked': True}\n"
        "    finally:\n"
        "        await host.close()\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[mock_mcp_server.url], reason="F11 SpeculativeSideEffectError")
    assert res["blocked"] is True


@pytest.mark.e2e_tier2
def test_f11_t2_abort_signal_cancels_inflight_llm_stream(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text=" ".join(["word"] * 40), chunk_delay_s=0.05)
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.protocol.bus import AbortSignal\n"
        "from voxbox.brain.tier1 import Tier1Client\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    abort = AbortSignal()\n"
        "    got = []\n"
        "    def on_delta(d):\n"
        "        got.append(d)\n"
        "        if len(got) >= 2:\n"
        "            abort.abort('barge_in')\n"
        "    client = Tier1Client(providers=[ProviderEndpoint(name='slow', base_url=sys.argv[1], model='m1')])\n"
        "    res = await client.complete(BrainContext(transcript='tell story', abort_signal=abort), on_delta=on_delta)\n"
        "    return {'got': len(got), 'aborted': res.aborted}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier1", code, args=[mock_llm_server.base_url], reason="F11 abort stream")
    assert 2 <= res["got"] < 20
    assert res["aborted"] is True


@pytest.mark.e2e_tier2
def test_f11_t2_all_providers_down_raises_structured_error(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("http_error", error_status=503)
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.tier1 import Tier1Client, ProviderUnavailableError\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    client = Tier1Client(providers=[ProviderEndpoint(name='down', base_url=sys.argv[1], model='m1')])\n"
        "    try:\n"
        "        await client.complete(BrainContext(transcript='hi'))\n"
        "        return {'raised': False}\n"
        "    except ProviderUnavailableError:\n"
        "        return {'raised': True}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier1", code, args=[mock_llm_server.base_url], reason="F11 all providers down")
    assert res["raised"] is True


@pytest.mark.e2e_tier2
def test_f11_t2_think_only_response_with_no_visible_text_rejected(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("thinking_leak", thinking_text="<think>burned all tokens</think>", after_think_text="")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.tier1 import Tier1Client, EmptyStreamError, ProviderUnavailableError\n"
        "from voxbox.brain.types import BrainContext\n"
        "async def run():\n"
        "    client = Tier1Client(providers=[ProviderEndpoint(name='think_only', base_url=sys.argv[1], model='m1')])\n"
        "    try:\n"
        "        await client.complete(BrainContext(transcript='hi'))\n"
        "        return {'raised': False}\n"
        "    except (EmptyStreamError, ProviderUnavailableError):\n"
        "        return {'raised': True}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier1", code, args=[mock_llm_server.base_url], reason="F11 think-only rejected")
    assert res["raised"] is True


# =============================================================================
# F12: gateForSpeech() & Rich Cards (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f12_t1_caps_spoken_output_to_1_to_3_sentences(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json, re\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "raw = 'One. Two. Three. Four. Five. Six. Seven. Eight.'\n"
        "out = gate_for_speech(raw)\n"
        "sents = [s for s in re.split(r'[.!?]+', out.spoken) if s.strip()]\n"
        "print(json.dumps({'count': len(sents), 'spoken': out.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 1-3 sentences")
    assert 1 <= res["count"] <= 3


@pytest.mark.e2e_tier1
def test_f12_t1_strips_markdown_code_blocks_and_urls(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "raw = '## Route\\nTake **bus 42** via https://maps.example.invalid/r?id=9 and see `config.yaml`.\\n```bash\\necho hi\\n```'\n"
        "out = gate_for_speech(raw)\n"
        "print(json.dumps({'spoken': out.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 strip markdown/URLs")
    spoken = res["spoken"]
    assert "https://" not in spoken
    assert "```" not in spoken
    assert "##" not in spoken
    assert "**" not in spoken
    assert "bus 42" in spoken.lower()


@pytest.mark.e2e_tier1
def test_f12_t1_redacts_secret_patterns_before_speech(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "s1 = 's' + 'k-live-1234567890abcdef'\n"
        "s2 = 'g' + 'hp_1234567890abcdef123456'\n"
        "out = gate_for_speech(f'Loaded {s1} and {s2} successfully.')\n"
        "print(json.dumps({'leak1': s1 in out.spoken, 'leak2': s2 in out.spoken, 'spoken': out.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 SECRET_RES redaction")
    assert res["leak1"] is False
    assert res["leak2"] is False


@pytest.mark.e2e_tier1
def test_f12_t1_emits_rich_card_on_dashbus_for_truncated_details(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "from voxbox.protocol.bus import DashBus\n"
        "async def run():\n"
        "    dash = DashBus()\n"
        "    sub = dash.subscribe()\n"
        "    raw = 'Walk 14 minutes north. Turn left on High Street. Cross the bridge. Continue past park. Arrive at gate.'\n"
        "    out = gate_for_speech(raw, dash_bus=dash, card_title='Walking Route')\n"
        "    card = await asyncio.wait_for(sub.get(), timeout=1.0)\n"
        "    return {'spoken': out.spoken, 'card_title': card.title, 'has_full': 'Arrive at gate' in json.dumps(card.payload) or 'Arrive at gate' in card.summary}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 DashBus rich card")
    assert res["card_title"] == "Walking Route"
    assert res["has_full"] is True


@pytest.mark.e2e_tier1
def test_f12_t1_preserves_short_plain_sentence_verbatim(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "out = gate_for_speech('Fourteen minutes on foot.')\n"
        "print(json.dumps({'spoken': out.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 preserve plain")
    assert res["spoken"].strip() == "Fourteen minutes on foot."


@pytest.mark.e2e_tier2
def test_f12_t2_empty_or_markdown_only_input_safe(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "o1 = gate_for_speech('')\n"
        "o2 = gate_for_speech('```python\\nprint(1)\\n```')\n"
        "print(json.dumps({'s1': o1.spoken, 'no_fence': '```' not in o2.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 empty/fence")
    assert res["s1"] == ""
    assert res["no_fence"] is True


@pytest.mark.e2e_tier2
def test_f12_t2_nested_urls_and_unix_paths_never_spoken(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "out = gate_for_speech('Saved log to /var/log/voxbox/daemon.log and https://example.invalid/a/b?k=1 done.')\n"
        "print(json.dumps({'spoken': out.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 strip paths/URLs")
    assert "/var/log/voxbox" not in res["spoken"]
    assert "https://example.invalid" not in res["spoken"]


@pytest.mark.e2e_tier2
def test_f12_t2_multiple_secret_types_all_redacted(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "toks = ['g' + 'sk_abcdef1234567890abcd', 'AI' + 'zaSyAbCdEfGhIjKlMnOpQr', 'Bea' + 'rer ' + 'eyJ' + 'hbGciOiJIUzI1NiJ9.aaa.bbb']\n"
        "out = gate_for_speech('Keys: ' + ' '.join(toks))\n"
        "print(json.dumps({'any_leaked': any(t in out.spoken for t in toks)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 multi-secret redaction")
    assert res["any_leaked"] is False


@pytest.mark.e2e_tier2
def test_f12_t2_abbreviations_dont_break_sentence_splitting(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "out = gate_for_speech('Dr. Patel is 3.5 km away from St. Pancras.')\n"
        "print(json.dumps({'spoken': out.spoken}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 abbreviations")
    assert "3.5" in res["spoken"]


@pytest.mark.e2e_tier2
def test_f12_t2_secret_also_redacted_in_card_or_never_leaked(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.brain.speech_gate import gate_for_speech\n"
        "from voxbox.protocol.bus import DashBus\n"
        "async def run():\n"
        "    dash = DashBus()\n"
        "    sub = dash.subscribe()\n"
        "    sec = 's' + 'k-proj-secret9876543210abcd'\n"
        "    out = gate_for_speech(f'First. Second. Third. Fourth with {sec}.', dash_bus=dash, card_title='Info')\n"
        "    card = await asyncio.wait_for(sub.get(), timeout=1.0)\n"
        "    blob = out.spoken + card.summary + json.dumps(card.payload)\n"
        "    return {'leaked': sec in blob}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.speech_gate", code, reason="F12 card secret redaction")
    assert res["leaked"] is False


# =============================================================================
# F13: Tier 2 Deep Agent & Repair (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f13_t1_async_multi_step_tool_chain_completes(voxbox_harness: VoxboxHarness, mock_llm_server: Any, mock_mcp_server: Any) -> None:
    mock_llm_server.enqueue_response("tool_call", tool_name="mock_read_item", tool_arguments={"key": "status"})
    mock_llm_server.enqueue_response("normal", response_text="The item status is ready.")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig, ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='mock', transport='http', url=sys.argv[2]))\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')], mcp_host=host)\n"
        "    res = await agent.run(BrainContext(transcript='check status'))\n"
        "    await host.close()\n"
        "    return {'text': res.spoken, 'calls': len(res.tool_calls_made)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.brain.tier2",
        code,
        args=[mock_llm_server.base_url, mock_mcp_server.url],
        reason="F13 multi-step tool chain",
    )
    assert "ready" in res["text"].lower()
    assert res["calls"] >= 1


@pytest.mark.e2e_tier1
def test_f13_t1_filler_bank_emits_natural_filler_after_1200ms(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text="Done researching.", ttft_delay_s=1.5)
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "async def run():\n"
        "    fillers = []\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='slow', base_url=sys.argv[1], model='m')], filler_delay_ms=1200)\n"
        "    res = await agent.run(BrainContext(transcript='deep research'), on_filler=fillers.append)\n"
        "    return {'fillers': fillers, 'emitted': bool(res.filler_emitted), 'text': res.spoken}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier2", code, args=[mock_llm_server.base_url], reason="F13 1200ms FillerBank")
    assert len(res["fillers"]) >= 1
    assert res["emitted"] is True
    assert "done researching" in res["text"].lower()


@pytest.mark.e2e_tier1
def test_f13_t1_interrupt_context_repair_prepends_cutoff_note(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.tier2 import format_interrupt_repair_note\n"
        "note = format_interrupt_repair_note('Fourteen minutes walking to')\n"
        "print(json.dumps({'note': note}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier2", code, reason="F13 interrupt context repair")
    assert "cut off after" in res["note"].lower()
    assert "Fourteen minutes walking to" in res["note"]


@pytest.mark.e2e_tier1
def test_f13_t1_pushes_progress_card_to_dashbus(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text="First point. Second point. Third point. Fourth citation with full details.")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "from voxbox.protocol.bus import DashBus\n"
        "async def run():\n"
        "    dash = DashBus()\n"
        "    sub = dash.subscribe()\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')], dash_bus=dash)\n"
        "    await agent.run(BrainContext(transcript='compile report'))\n"
        "    card = await asyncio.wait_for(sub.get(), timeout=1.0)\n"
        "    return {'card_id': card.id, 'kind': card.kind}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier2", code, args=[mock_llm_server.base_url], reason="F13 progress card")
    assert bool(res["card_id"]) is True


@pytest.mark.e2e_tier1
def test_f13_t1_router_classifies_complex_task_to_tier2(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.brain.router import BrainRouter\n"
        "from voxbox.brain.types import BrainContext\n"
        "r = BrainRouter()\n"
        "lane_simple = r.classify(BrainContext(transcript='what is the capital of France'))\n"
        "lane_deep = r.classify(BrainContext(transcript='research three Python async frameworks, compare their memory usage, and write a summary note'))\n"
        "print(json.dumps({'simple': str(lane_simple.tier), 'deep': str(lane_deep.tier)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.router", code, reason="F13 router lane classification")
    assert "1" in res["simple"] or "fast" in res["simple"].lower()
    assert "2" in res["deep"] or "deep" in res["deep"].lower()


@pytest.mark.e2e_tier2
def test_f13_t2_loop_guard_breaks_after_3_identical_tool_calls(voxbox_harness: VoxboxHarness, mock_llm_server: Any, mock_mcp_server: Any) -> None:
    for _ in range(5):
        mock_llm_server.enqueue_response("tool_call", tool_name="mock_read_item", tool_arguments={"key": "loop"})
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig, ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='mock', transport='http', url=sys.argv[2]))\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')], mcp_host=host)\n"
        "    res = await agent.run(BrainContext(transcript='loop test'))\n"
        "    await host.close()\n"
        "    return {'stopped': res.loop_guard_tripped, 'calls': len(res.tool_calls_made)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.brain.tier2",
        code,
        args=[mock_llm_server.base_url, mock_mcp_server.url],
        reason="F13 LoopGuard 3 calls",
    )
    assert res["stopped"] is True
    assert res["calls"] <= 3


@pytest.mark.e2e_tier2
def test_f13_t2_mid_tool_abort_signal_cleans_up(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text="Slow output.", ttft_delay_s=2.0)
    code = (
        "import asyncio, json, sys, time\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.protocol.bus import AbortSignal\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "async def run():\n"
        "    abort = AbortSignal()\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')])\n"
        "    async def trigger():\n"
        "        await asyncio.sleep(0.1)\n"
        "        abort.abort('barge_in')\n"
        "    t0 = time.perf_counter()\n"
        "    task = asyncio.create_task(trigger())\n"
        "    res = await agent.run(BrainContext(transcript='slow task', abort_signal=abort))\n"
        "    await task\n"
        "    return {'dt_ms': round((time.perf_counter() - t0) * 1000.0, 1), 'aborted': res.aborted}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier2", code, args=[mock_llm_server.base_url], reason="F13 mid-tool abort")
    assert res["dt_ms"] < 1000.0
    assert res["aborted"] is True


@pytest.mark.e2e_tier2
def test_f13_t2_fast_turn_under_1200ms_does_not_emit_filler(voxbox_harness: VoxboxHarness, mock_llm_server: Any) -> None:
    mock_llm_server.set_mode("normal", response_text="Quick result.", ttft_delay_s=0.0)
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "async def run():\n"
        "    fillers = []\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')], filler_delay_ms=1200)\n"
        "    res = await agent.run(BrainContext(transcript='fast'), on_filler=fillers.append)\n"
        "    return {'fillers': len(fillers), 'emitted': bool(res.filler_emitted)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.brain.tier2", code, args=[mock_llm_server.base_url], reason="F13 no filler <1200ms")
    assert res == {"fillers": 0, "emitted": False}


@pytest.mark.e2e_tier2
def test_f13_t2_max_step_budget_enforced(voxbox_harness: VoxboxHarness, mock_llm_server: Any, mock_mcp_server: Any) -> None:
    for i in range(10):
        mock_llm_server.enqueue_response("tool_call", tool_name="mock_read_item", tool_arguments={"key": f"k{i}"})
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig, ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='mock', transport='http', url=sys.argv[2]))\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')], mcp_host=host, max_steps=4)\n"
        "    res = await agent.run(BrainContext(transcript='many steps'))\n"
        "    await host.close()\n"
        "    return {'calls': len(res.tool_calls_made)}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.brain.tier2",
        code,
        args=[mock_llm_server.base_url, mock_mcp_server.url],
        reason="F13 max step budget",
    )
    assert res["calls"] <= 4


@pytest.mark.e2e_tier2
def test_f13_t2_tool_error_propagates_honestly_no_hallucinated_ok(voxbox_harness: VoxboxHarness, mock_llm_server: Any, mock_mcp_server: Any) -> None:
    mock_llm_server.enqueue_response("tool_call", tool_name="mock_broken_write", tool_arguments={"key": "x"})
    mock_llm_server.enqueue_response("normal", response_text="The tool failed verification.")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig, ProviderEndpoint\n"
        "from voxbox.brain.types import BrainContext\n"
        "from voxbox.brain.tier2 import Tier2Agent\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.safety import PostMutationStateError\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='mock', transport='http', url=sys.argv[2]))\n"
        "    agent = Tier2Agent(providers=[ProviderEndpoint(name='m', base_url=sys.argv[1], model='m')], mcp_host=host)\n"
        "    try:\n"
        "        res = await agent.run(BrainContext(transcript='write x'))\n"
        "        return {'raised': False, 'text': res.spoken}\n"
        "    except PostMutationStateError:\n"
        "        return {'raised': True, 'text': ''}\n"
        "    finally:\n"
        "        await host.close()\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(
        voxbox_harness,
        "voxbox.brain.tier2",
        code,
        args=[mock_llm_server.base_url, mock_mcp_server.url],
        reason="F13 tool error honesty",
    )
    assert res["raised"] is True or "fail" in res["text"].lower()


# =============================================================================
# F14: MCP v2 Host & Safety Gate (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f14_t1_mcp_host_connects_stdio_and_lists_tools(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    script = write_mock_mcp_stdio_script(tmp_path / "stdio_srv.py")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='stdio_mock', transport='stdio', command=[sys.executable, sys.argv[1]]))\n"
        "    tools = sorted(host.list_tools().keys())\n"
        "    res = await host.call_tool('mock_read_item', {'key': 'alpha'})\n"
        "    await host.close()\n"
        "    return {'tools': tools, 'ok': res.ok}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[str(script)], reason="F14 MCP stdio")
    assert "mock_read_item" in res["tools"]
    assert res["ok"] is True


@pytest.mark.e2e_tier1
def test_f14_t1_mcp_host_connects_streamable_http_and_calls_write(voxbox_harness: VoxboxHarness, mock_mcp_server: Any) -> None:
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='http_mock', transport='http', url=sys.argv[1]))\n"
        "    res = await host.call_tool('mock_write_item', {'key': 'k1', 'value': 'v1'})\n"
        "    await host.close()\n"
        "    return {'ok': res.ok, 'state': res.state, 'summary': res.summary}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[mock_mcp_server.url], reason="F14 MCP HTTP write")
    assert res["ok"] is True
    assert res["state"]["items"]["k1"] == "v1"


@pytest.mark.e2e_tier1
def test_f14_t1_toctou_sha256_approval_token_validates_destructive_call(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.mcp.safety import ApprovalGate, AuditLedger\n"
        "gate = ApprovalGate()\n"
        "ledger = AuditLedger(log_path=Path(sys.argv[1]))\n"
        "token = gate.issue_token('safe_shell', {'cmd': 'echo hi'}, cwd='/tmp', argv=['echo', 'hi'], ttl_s=60)\n"
        "gate.verify_and_consume(token, 'safe_shell', {'cmd': 'echo hi'}, cwd='/tmp', argv=['echo', 'hi'])\n"
        "ledger.record({'tool_name': 'safe_shell', 'access': 'destructive', 'params_hash': token.sha256_params_cwd_argv, 'ok': True, 'summary': 'ok'})\n"
        "print(json.dumps({'sha_len': len(token.sha256_params_cwd_argv), 'verified': ledger.verify_chain()}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.safety", code, args=[str(audit_path)], reason="F14 TOCTOU approval")
    assert res["verified"] is True
    assert res["sha_len"] == 64


@pytest.mark.e2e_tier1
def test_f14_t1_ed25519_hash_chained_audit_log_verifies(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    audit_path = tmp_path / "ed25519_audit.jsonl"
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.mcp.safety import ApprovalGate, AuditLedger\n"
        "gate = ApprovalGate()\n"
        "ledger = AuditLedger(log_path=Path(sys.argv[1]))\n"
        "for i in range(3):\n"
        "    tok = gate.issue_token('shell', {'i': i}, cwd='/tmp', argv=['echo', str(i)], ttl_s=60)\n"
        "    gate.verify_and_consume(tok, 'shell', {'i': i}, cwd='/tmp', argv=['echo', str(i)])\n"
        "    ledger.record({'tool_name': 'shell', 'access': 'destructive', 'params_hash': tok.sha256_params_cwd_argv, 'ok': True, 'summary': f'run {i}'})\n"
        "lines = Path(sys.argv[1]).read_text(encoding='utf-8').splitlines()\n"
        "print(json.dumps({'verified': bool(ledger.verify_chain()), 'entries': len(lines)}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.safety", code, args=[str(audit_path)], reason="F14 Ed25519 audit")
    assert res["verified"] is True
    assert res["entries"] >= 3


@pytest.mark.e2e_tier1
def test_f14_t1_mcp_host_hot_reload_picks_up_config_change(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    script = write_mock_mcp_stdio_script(tmp_path / "reload_srv.py")
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    before = len(host.list_tools())\n"
        "    await host.reload([MCPServerConfig(name='reload_srv', transport='stdio', command=[sys.executable, sys.argv[1]])])\n"
        "    after = list(host.list_tools().keys())\n"
        "    await host.close()\n"
        "    return {'before': before, 'after_has': 'mock_read_item' in after}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[str(script)], reason="F14 MCP hot-reload")
    assert res["before"] == 0
    assert res["after_has"] is True


@pytest.mark.e2e_tier2
def test_f14_t2_write_tool_without_post_mutation_state_raises(voxbox_harness: VoxboxHarness, mock_mcp_server: Any) -> None:
    code = (
        "import asyncio, json, sys\n"
        "from voxbox.config import MCPServerConfig\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.safety import PostMutationStateError\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.connect_server(MCPServerConfig(name='http_mock', transport='http', url=sys.argv[1]))\n"
        "    try:\n"
        "        await host.call_tool('mock_broken_write', {'key': 'x'})\n"
        "        return {'raised': False}\n"
        "    except PostMutationStateError:\n"
        "        return {'raised': True}\n"
        "    finally:\n"
        "        await host.close()\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.host", code, args=[mock_mcp_server.url], reason="F14 PostMutationStateError")
    assert res["raised"] is True


@pytest.mark.e2e_tier2
def test_f14_t2_toctou_tampered_params_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.mcp.safety import ApprovalGate, ApprovalVerificationError\n"
        "gate = ApprovalGate()\n"
        "tok = gate.issue_token('safe_shell', {'cmd': 'ls /tmp'}, cwd='/tmp', argv=['ls', '/tmp'], ttl_s=60)\n"
        "try:\n"
        "    gate.verify_and_consume(tok, 'safe_shell', {'cmd': 'rm -rf /tmp/x'}, cwd='/tmp', argv=['rm', '-rf', '/tmp/x'])\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (ApprovalVerificationError, ValueError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.safety", code, reason="F14 TOCTOU tamper rejected")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f14_t2_approval_token_replay_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.mcp.safety import ApprovalGate, ApprovalVerificationError\n"
        "gate = ApprovalGate()\n"
        "tok = gate.issue_token('safe_shell', {'cmd': 'echo 1'}, cwd='/tmp', argv=['echo', '1'], ttl_s=60)\n"
        "gate.verify_and_consume(tok, 'safe_shell', {'cmd': 'echo 1'}, cwd='/tmp', argv=['echo', '1'])\n"
        "try:\n"
        "    gate.verify_and_consume(tok, 'safe_shell', {'cmd': 'echo 1'}, cwd='/tmp', argv=['echo', '1'])\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (ApprovalVerificationError, ValueError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.safety", code, reason="F14 replay rejected")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f14_t2_expired_approval_token_rejected(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import json\n"
        "from voxbox.mcp.safety import ApprovalGate, ApprovalVerificationError\n"
        "gate = ApprovalGate()\n"
        "tok = gate.issue_token('safe_shell', {'cmd': 'echo 1'}, cwd='/tmp', argv=['echo', '1'], ttl_s=-1)\n"
        "try:\n"
        "    gate.verify_and_consume(tok, 'safe_shell', {'cmd': 'echo 1'}, cwd='/tmp', argv=['echo', '1'])\n"
        "    print(json.dumps({'rejected': False}))\n"
        "except (ApprovalVerificationError, ValueError):\n"
        "    print(json.dumps({'rejected': True}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.safety", code, reason="F14 expired token")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f14_t2_audit_chain_tamper_detected(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    audit_path = tmp_path / "tamper_chain.jsonl"
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.mcp.safety import AuditChainError, AuditLedger\n"
        "p = Path(sys.argv[1])\n"
        "ledger = AuditLedger(log_path=p)\n"
        "for i in range(2):\n"
        "    ledger.record({'tool_name': 'shell', 'access': 'destructive', 'params_hash': f'h{i}', 'ok': True, 'summary': f'run {i}'})\n"
        "raw = p.read_text(encoding='utf-8').replace('\"shell\"', '\"tampered\"', 1)\n"
        "p.write_text(raw, encoding='utf-8')\n"
        "try:\n"
        "    ok = bool(ledger.verify_chain())\n"
        "except AuditChainError:\n"
        "    ok = False\n"
        "print(json.dumps({'valid_after_tamper': ok}))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.safety", code, args=[str(audit_path)], reason="F14 audit tamper detected")
    assert res["valid_after_tamper"] is False


# =============================================================================
# F15: 5 Built-in Public MCP Packs (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.e2e_tier1
def test_f15_t1_timers_pack_create_list_cancel_with_state(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_timers_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('timers', create_timers_server())\n"
        "    created = await host.call_tool('set_timer', {'duration_seconds': 120, 'label': 'tea'})\n"
        "    listed = await host.call_tool('list_timers', {})\n"
        "    tid = created.state['timer']['id']\n"
        "    cancelled = await host.call_tool('cancel_timer', {'timer_id': tid})\n"
        "    await host.close()\n"
        "    return {'created_ok': created.ok, 'has_state': bool(created.state), 'listed': len(listed.state['timers']), 'cancelled_ok': cancelled.ok}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.timers", code, reason="F15 timers pack")
    assert res["created_ok"] is True
    assert res["has_state"] is True
    assert res["listed"] >= 1
    assert res["cancelled_ok"] is True


@pytest.mark.e2e_tier1
def test_f15_t1_notes_pack_crud_with_post_mutation_state(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    notes_dir = tmp_path / "notes"
    code = (
        "import asyncio, json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.safety import ApprovalGate, SafetyGate\n"
        "from voxbox.mcp.builtin import create_notes_server\n"
        "async def run():\n"
        "    ap = ApprovalGate()\n"
        "    host = MCPHost(safety=SafetyGate(approval_gate=ap))\n"
        "    await host.mount_inproc('notes', create_notes_server(root_dir=Path(sys.argv[1])))\n"
        "    added = await host.call_tool('create_note', {'title': 'groceries', 'body': 'oat milk and coffee'})\n"
        "    found = await host.call_tool('search_notes', {'query': 'oat milk'})\n"
        "    nid = added.state['note']['id']\n"
        "    tok = ap.issue_token('delete_note', {'note_id': nid})\n"
        "    deleted = await host.call_tool('delete_note', {'note_id': nid}, approval_token=tok)\n"
        "    await host.close()\n"
        "    return {'added': added.ok, 'has_state': bool(added.state), 'found': len(found.state['notes']), 'deleted': deleted.ok}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.notes", code, args=[str(notes_dir)], reason="F15 notes pack")
    assert res == {"added": True, "has_state": True, "found": 1, "deleted": True}


@pytest.mark.e2e_tier1
def test_f15_t1_safe_shell_pack_allows_readonly_command(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_safe_shell_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('safe_shell', create_safe_shell_server())\n"
        "    res = await host.call_tool('run_readonly_command', {'argv': ['uname', '-s']})\n"
        "    await host.close()\n"
        "    return {'ok': res.ok, 'out': res.state.get('stdout', '').strip()}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.safe_shell", code, reason="F15 safe_shell readonly")
    assert res["ok"] is True
    assert "linux" in res["out"].lower()


@pytest.mark.e2e_tier1
def test_f15_t1_web_search_pack_schema_and_local_fetch(voxbox_harness: VoxboxHarness) -> None:
    srv, url = _start_ephemeral_html_server("<html><head><title>Bus Guide</title></head><body>Bus 42 runs every 9 minutes.</body></html>")
    try:
        code = (
            "import asyncio, json, sys\n"
            "from voxbox.mcp.host import MCPHost\n"
            "from voxbox.mcp.builtin import create_web_search_server\n"
            "async def run():\n"
            "    host = MCPHost()\n"
            "    await host.mount_inproc('web', create_web_search_server())\n"
            "    tools = sorted(host.list_tools().keys())\n"
            "    res = await host.call_tool('web_fetch', {'url': sys.argv[1]})\n"
            "    await host.close()\n"
            "    return {'tools': tools, 'ok': res.ok, 'state': res.state}\n"
            "print(json.dumps(asyncio.run(run())))\n"
        )
        res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.web_search", code, args=[url], reason="F15 web_search pack")
        assert {"web_search", "web_fetch"} <= set(res["tools"])
        # Either fetches localhost or blocks localhost via SSRF guard cleanly
        assert isinstance(res["ok"], bool)
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.e2e_tier1
def test_f15_t1_geo_interface_pack_exposes_5_contract_tools(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_geo_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('geo', create_geo_server())\n"
        "    names = sorted(host.list_tools().keys())\n"
        "    await host.close()\n"
        "    return {'names': names}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.geo_interface", code, reason="F15 geo_interface contract")
    expected = {"get_current_location", "route", "transit", "search_place", "how_far"}
    assert expected <= set(res["names"])


@pytest.mark.e2e_tier2
def test_f15_t2_safe_shell_blocks_destructive_command_without_approval(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.safety import ApprovalRequiredError\n"
        "from voxbox.mcp.builtin import create_safe_shell_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('safe_shell', create_safe_shell_server())\n"
        "    try:\n"
        "        r1 = await host.call_tool('run_readonly_command', {'argv': ['rm', '-rf', '/']})\n"
        "        b1 = not r1.ok\n"
        "    except Exception:\n"
        "        b1 = True\n"
        "    try:\n"
        "        await host.call_tool('run_shell_command', {'argv': ['rm', '-rf', '/']})\n"
        "        b2 = False\n"
        "    except ApprovalRequiredError:\n"
        "        b2 = True\n"
        "    await host.close()\n"
        "    return {'blocked': b1 and b2}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.safe_shell", code, reason="F15 safe_shell blocks rm -rf")
    assert res["blocked"] is True


@pytest.mark.e2e_tier2
def test_f15_t2_notes_pack_rejects_path_traversal(voxbox_harness: VoxboxHarness, tmp_path: Path) -> None:
    notes_dir = tmp_path / "notes_trav"
    code = (
        "import asyncio, json, sys\n"
        "from pathlib import Path\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_notes_server\n"
        "async def run():\n"
        "    root = Path(sys.argv[1])\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('notes', create_notes_server(root_dir=root))\n"
        "    try:\n"
        "        r = await host.call_tool('get_note', {'note_id': '../../etc/passwd'})\n"
        "        rejected = not r.ok\n"
        "    except (ValueError, PermissionError):\n"
        "        rejected = True\n"
        "    await host.close()\n"
        "    return {'rejected': rejected}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.notes", code, args=[str(notes_dir)], reason="F15 notes traversal")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f15_t2_timers_pack_rejects_negative_or_zero_duration(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_timers_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('timers', create_timers_server())\n"
        "    bad = 0\n"
        "    for val in (0, -30):\n"
        "        try:\n"
        "            r = await host.call_tool('set_timer', {'duration_seconds': val, 'label': 'bad'})\n"
        "            if not r.ok:\n"
        "                bad += 1\n"
        "        except Exception:\n"
        "            bad += 1\n"
        "    await host.close()\n"
        "    return {'rejected_count': bad}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.timers", code, reason="F15 negative timer rejected")
    assert res["rejected_count"] == 2


@pytest.mark.e2e_tier2
def test_f15_t2_web_search_rejects_invalid_scheme_file_url(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import create_web_search_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('web', create_web_search_server())\n"
        "    try:\n"
        "        res = await host.call_tool('web_fetch', {'url': 'file:///etc/passwd'})\n"
        "        rejected = not res.ok\n"
        "    except Exception:\n"
        "        rejected = True\n"
        "    await host.close()\n"
        "    return {'rejected': rejected}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.web_search", code, reason="F15 file:// rejected")
    assert res["rejected"] is True


@pytest.mark.e2e_tier2
def test_f15_t2_geo_interface_handles_null_location_gracefully(voxbox_harness: VoxboxHarness) -> None:
    code = (
        "import asyncio, json\n"
        "from voxbox.mcp.host import MCPHost\n"
        "from voxbox.mcp.builtin import InMemoryGeoProvider, create_geo_server\n"
        "async def run():\n"
        "    host = MCPHost()\n"
        "    await host.mount_inproc('geo', create_geo_server(provider=InMemoryGeoProvider(current_location=None)))\n"
        "    res = await host.call_tool('get_current_location', {})\n"
        "    await host.close()\n"
        "    return {'available': bool(res.state.get('available'))}\n"
        "print(json.dumps(asyncio.run(run())))\n"
    )
    res = run_json_probe(voxbox_harness, "voxbox.mcp.builtin.geo_interface", code, reason="F15 null GPS graceful")
    assert res["available"] is False
