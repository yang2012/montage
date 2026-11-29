from __future__ import annotations

import errno
import subprocess
from pathlib import Path

import requests

from tools._comfyui.client import ComfyUIClient
from tools._spark_ssh import clear_spark_reachability_cache
from tools.audio.voxcpm2_local_tts import VoxCPM2LocalTTS
from tools.tool_registry import ToolRegistry
from tools.video.comfyui_video import ComfyUIVideo
from tools.video.minimax_h3_local_video import MinimaxH3LocalVideo


def _fresh_registry(*tools) -> ToolRegistry:
    registry = ToolRegistry()
    registry._discovered_packages.add("tools")
    for tool in tools:
        registry.register(tool)
    return registry


def test_comfyui_client_bypasses_all_proxy_for_lan_urls(monkeypatch) -> None:
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:7897")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:7897")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:7897")

    client = ComfyUIClient(server_url="http://10.10.10.2:8188")
    proxies = client._proxies_for_url("http://10.10.10.2:8188/system_stats")
    assert proxies == {"http": None, "https": None, "all": None}
    assert client._proxies_for_url("https://example.com/api") is None

    merged = requests.Session().merge_environment_settings(
        "http://10.10.10.2:8188/system_stats", proxies, None, None, None
    )
    assert "all" not in merged["proxies"]
    assert "http" not in merged["proxies"]
    assert "https" not in merged["proxies"]

    captured: list[dict] = []

    class FakeResp:
        status_code = 200

    def fake_api_request(method, url, **kwargs):
        captured.append({"method": method, "url": url, "proxies": kwargs.get("proxies")})
        return FakeResp()

    monkeypatch.setattr("requests.api.request", fake_api_request)
    assert client.is_available() is True
    assert captured == [
        {
            "method": "get",
            "url": "http://10.10.10.2:8188/system_stats",
            "proxies": {"http": None, "https": None, "all": None},
        }
    ]


def test_comfyui_eperm_surfaces_sandbox_network_blocked_warning(monkeypatch) -> None:
    monkeypatch.setenv("COMFYUI_VIDEO_SERVER_URL", "http://10.10.10.2:8188")
    monkeypatch.setenv("COMFYUI_SUPERVISOR_URL", "http://10.10.10.2:8300")
    tool = MinimaxH3LocalVideo()

    def raise_eperm(*args, **kwargs):
        raise requests.ConnectionError(PermissionError(errno.EPERM, "Operation not permitted"))

    monkeypatch.setattr("tools._comfyui.client.requests.get", raise_eperm)
    registry = _fresh_registry(tool)
    summary = registry.provider_menu_summary()

    assert set(summary.keys()) == {
        "composition_runtimes",
        "capabilities",
        "setup_offers",
        "runtime_warnings",
    }
    warnings = summary["runtime_warnings"]
    assert any("sandbox_network_blocked" in w and "10.10.10.2:8188" in w for w in warnings)
    assert any("sandbox_network_blocked" in w and "10.10.10.2:8300" in w for w in warnings)


def test_comfyui_configured_unreachable_non_eperm_emits_comfyui_warning(monkeypatch) -> None:
    monkeypatch.setenv("COMFYUI_VIDEO_SERVER_URL", "http://10.10.10.2:8188")
    monkeypatch.delenv("COMFYUI_SUPERVISOR_URL", raising=False)
    tool = MinimaxH3LocalVideo()

    def raise_conn_refused(*args, **kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr("tools._comfyui.client.requests.get", raise_conn_refused)
    registry = _fresh_registry(tool)
    summary = registry.provider_menu_summary()

    warnings = summary["runtime_warnings"]
    assert any(
        "comfyui: configured endpoint http://10.10.10.2:8188 is unreachable" in w
        for w in warnings
    )
    assert not any("sandbox_network_blocked" in w for w in warnings)


def test_comfyui_sleeping_endpoint_with_alive_supervisor_does_not_warn(monkeypatch) -> None:
    monkeypatch.setenv("COMFYUI_VIDEO_SERVER_URL", "http://10.10.10.2:8188")
    monkeypatch.setenv("COMFYUI_SUPERVISOR_URL", "http://10.10.10.2:8300")
    tool = ComfyUIVideo()

    class OkResp:
        status_code = 200

    def fake_get(url, *args, **kwargs):
        if "8300" in url:
            return OkResp()
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr("tools._comfyui.client.requests.get", fake_get)
    registry = _fresh_registry(tool)
    summary = registry.provider_menu_summary()

    warnings = summary["runtime_warnings"]
    assert not any("sandbox_network_blocked" in w for w in warnings)
    assert not any("is unreachable" in w for w in warnings)


def test_spark_ssh_eperm_surfaces_sandbox_network_blocked_warning(monkeypatch) -> None:
    clear_spark_reachability_cache()
    monkeypatch.setenv("SPARK_SSH_HOST", "spark-justin")
    monkeypatch.delenv("SPARK_LOCAL_DISABLED", raising=False)
    monkeypatch.setattr("tools._spark_ssh.shutil.which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(
        "tools.audio.voxcpm2_local_tts.shutil.which", lambda name: f"/usr/bin/{name}"
    )

    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=255,
            stdout="",
            stderr="ssh: connect to host spark-justin port 22: Operation not permitted\n",
        )

    monkeypatch.setattr("tools._spark_ssh.subprocess.run", fake_run)
    try:
        tool = VoxCPM2LocalTTS()
        registry = _fresh_registry(tool)
        summary = registry.provider_menu_summary()
        warnings = summary["runtime_warnings"]
        assert any(
            "sandbox_network_blocked" in w and "spark-justin" in w for w in warnings
        )
    finally:
        clear_spark_reachability_cache()


def test_agent_guide_requires_sandbox_preflight_retry() -> None:
    root = Path(__file__).resolve().parent.parent
    guide = (root / "AGENT_GUIDE.md").read_text(encoding="utf-8")
    assert "sandbox_network_blocked" in guide
    assert "BypassSandbox" in guide
