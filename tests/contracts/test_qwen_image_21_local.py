"""Unit and contract tests for QwenImage21Local."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.base_tool import ToolStatus
from tools.graphics.qwen_image_21_local import (
    QwenImage21Local,
    format_qwen21_rgba_prompt,
)
from tools.tool_registry import registry


class _FakeComfyClient:
    def __init__(
        self,
        *,
        available: bool = True,
        missing_nodes: list[str] | None = None,
        missing_models: list[str] | None = None,
    ) -> None:
        self.base_url = "http://10.10.10.2:8197"
        self._available = available
        self._missing_nodes = list(missing_nodes or [])
        self._missing_models = list(missing_models or [])
        self.uploaded: list[tuple[Path, str]] = []
        self.last_workflow: dict[str, Any] | None = None

    def is_available(self) -> bool:
        return self._available

    def supervisor_reachable(self) -> bool:
        return False

    def ensure_running(self) -> bool:
        return self._available

    def check_nodes(self, required: Any) -> tuple[list[str], list[str]]:
        req = list(required)
        present = [n for n in req if n not in self._missing_nodes]
        return present, list(self._missing_nodes)

    def check_models(self, required: list[str]) -> tuple[list[str], list[str]]:
        present = [m for m in required if m not in self._missing_models]
        return present, list(self._missing_models)

    def upload_image(self, local_path: Path, name: str) -> str:
        self.uploaded.append((local_path, name))
        return name

    def generate(self, workflow: dict[str, Any], *, output_node: str, dest: Path, **_: Any) -> list[Path]:
        self.last_workflow = workflow
        dest.write_bytes(b"\x89PNG\r\n\x1a\nfake")
        return [dest]


def test_qwen_image_21_local_discovered_by_registry():
    registry.discover()
    tool = registry.get("qwen_image_21_local")
    assert tool is not None
    assert tool.capability == "image_generation"
    assert tool.supports["transparent_background"] is True
    assert tool.supports["multiple_reference_images"] is True


def test_format_qwen21_rgba_prompt_is_idempotent():
    wrapped = format_qwen21_rgba_prompt("A glowing cyan drone.")
    assert wrapped.startswith("This is an RGBA format image with transparency.")
    assert wrapped.endswith("The image has an alpha channel and a transparent background.")
    assert format_qwen21_rgba_prompt(wrapped) == wrapped


def test_qwen_image_21_local_rgba_and_edit_execution(tmp_path):
    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(b"\x89PNG\r\n\x1a\nref")
    out_img = tmp_path / "out.png"

    client = _FakeComfyClient()
    tool = QwenImage21Local(client=client)  # type: ignore[arg-type]
    assert tool.get_status() == ToolStatus.AVAILABLE

    res = tool.execute(
        {
            "prompt": "A minimalist cyber drone",
            "transparent_background": True,
            "image_path": str(ref_img),
            "width": 1030,
            "height": 770,
            "seed": 108,
            "output_path": str(out_img),
        }
    )
    assert res.success is True, res.error
    assert out_img.is_file()
    assert res.data["width"] == 1024
    assert res.data["height"] == 768
    assert res.data["mode"] == "edit"
    assert res.data["transparent_background"] is True
    assert res.data["reference_count"] == 1
    assert client.last_workflow is not None
    assert client.last_workflow["5"]["inputs"]["images.image_1"] == ["ref_img_1", 0]
    assert "RGBA format image with transparency" in client.last_workflow["5"]["inputs"]["prompt"]


def test_qwen_image_21_local_reports_missing_models(tmp_path):
    client = _FakeComfyClient(missing_models=["qwen_image_2.1_turbo_int8_convrot.safetensors"])
    tool = QwenImage21Local(client=client)  # type: ignore[arg-type]
    assert tool.get_status() == ToolStatus.DEGRADED

    res = tool.execute({"prompt": "Test", "output_path": str(tmp_path / "x.png")})
    assert res.success is False
    assert "qwen_image_2.1_turbo_int8_convrot.safetensors" in (res.error or "")
    assert "missing_models" in res.data
