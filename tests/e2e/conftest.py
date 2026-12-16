"""Shared pytest configuration and E2E fixture definitions."""
from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e.fixtures import audio as audio_mod  # noqa: E402
from tests.e2e.fixtures.mocks import (  # noqa: E402
    MockMCPHttpServer,
    MockOpenAIServer,
    build_mock_overlay_dir,
)
from tests.e2e.harness.runtime import E2EWorkspace, VoxboxHarness  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register all E2E tier markers without requiring pyproject.toml changes."""
    markers = (
        "e2e_tier1: Isolated feature coverage happy-path E2E tests",
        "e2e_tier2: Boundary, corner, and error-rejection E2E tests",
        "e2e_tier3: Cross-feature pairwise combination E2E tests",
        "e2e_tier4: Real-world IRL application scenario E2E tests",
        "e2e_self_test: Harness and fixture self-tests executable without live voxbox runtime",
    )
    for line in markers:
        config.addinivalue_line("markers", line)


@dataclass(frozen=True)
class AudioFixtureSuite:
    """Convenience handle exposing deterministic WAV/PCM generators and temp directory."""

    root: Path
    module: Any = audio_mod

    def write_wav(self, filename: str, data: bytes) -> Path:
        return audio_mod.write_wav(self.root / filename, data)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.module, name)


@pytest.fixture
def e2e_tmp_workspace(tmp_path: Path) -> E2EWorkspace:
    """Provide an isolated temporary home/XDG/data/overlay workspace."""
    home = tmp_path / "home"
    xdg_data = tmp_path / "xdg_data"
    xdg_config = tmp_path / "xdg_config"
    xdg_cache = tmp_path / "xdg_cache"
    overlay = tmp_path / "overlay"
    data_dir = tmp_path / "data"
    memory_dir = tmp_path / "memory"
    for directory in (home, xdg_data, xdg_config, xdg_cache, overlay, data_dir, memory_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return E2EWorkspace(
        root=tmp_path,
        home=home,
        xdg_data_home=xdg_data,
        xdg_config_home=xdg_config,
        xdg_cache_home=xdg_cache,
        overlay_dir=overlay,
        data_dir=data_dir,
        memory_dir=memory_dir,
        repo_root=_REPO_ROOT,
    )


@pytest.fixture
def mock_overlay_dir(e2e_tmp_workspace: E2EWorkspace) -> Path:
    """Build a synthetic, zero-PII VOXBOX_OVERLAY_DIR and return its root Path."""
    overlay = build_mock_overlay_dir(e2e_tmp_workspace.overlay_dir)
    return overlay.root if hasattr(overlay, "root") else Path(overlay)


@pytest.fixture
def voxbox_harness(
    e2e_tmp_workspace: E2EWorkspace,
    mock_overlay_dir: Path,
) -> Iterator[VoxboxHarness]:
    """Yield an isolated VoxboxHarness and guarantee daemon/socket cleanup."""
    harness = VoxboxHarness(workspace=e2e_tmp_workspace, overlay_dir=mock_overlay_dir)
    try:
        yield harness
    finally:
        harness.cleanup()


@pytest.fixture
def mock_llm_server() -> Iterator[MockOpenAIServer]:
    """Yield an ephemeral localhost OpenAI-compatible SSE mock server."""
    server = MockOpenAIServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def mock_mcp_server() -> Iterator[MockMCPHttpServer]:
    """Yield an ephemeral localhost Streamable HTTP MCP JSON-RPC 2.0 mock server."""
    server = MockMCPHttpServer().start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def audio_fixtures(tmp_path: Path) -> AudioFixtureSuite:
    """Provide deterministic pure-stdlib 16 kHz mono int16 WAV/PCM generators."""
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    return AudioFixtureSuite(root=audio_dir)
