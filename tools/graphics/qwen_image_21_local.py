"""Qwen-Image-2.1 Turbo local text-to-image, native RGBA transparency, and editing.

Runs the 8-step distilled ``qwen_image_2.1_turbo_int8_convrot`` stack on a local
or LAN ComfyUI (>= 0.46.0) instance (e.g. DGX Spark). Supports:
- Crisp Chinese & English on-image typography (posters, title cards, UI plates)
- Native RGBA transparent-background PNGs via the official RGBA prompt contract
- Up to 16 reference images for multi-reference editing via ``TextEncodeQwenImage21``
- Native resolutions up to 2K (2048x2048, multiples of 32)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tools._comfyui.client import ComfyUIClient, ComfyUIError
from tools._comfyui.metadata import (
    BUNDLED_MODEL_STACKS,
    COMFYUI_SETUP_OFFER,
    missing_models_payload,
    model_stack,
    workflow_hash,
)
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    RetryPolicy,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

_WORKFLOWS = Path(__file__).resolve().parent.parent / "_comfyui" / "workflows"
_BUNDLED = _WORKFLOWS / "qwen-image-2.1-turbo-t2i.json"
_STACK_KEY = "qwen-image-2.1-turbo-local"

_NODE_TEXT_ENCODE = "5"
_NODE_LATENT = "7"
_NODE_NOISE = "10"
_NODE_GUIDER = "11"
_OUTPUT_NODE = "14"  # SaveImage
_MAX_REFERENCES = 16

_REQUIRED_MODELS = [item["name"] for item in BUNDLED_MODEL_STACKS[_STACK_KEY]]
_REQUIRED_NODES = ("TextEncodeQwenImage21", "QwenImage21Cache")

_ASPECT_RATIO_GEOMETRIES: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
    "4:3": (1152, 864),
    "3:4": (864, 1152),
    "21:9": (1536, 640),
    "2k_square": (2048, 2048),
    "2k_landscape": (2048, 1152),
    "2k_portrait": (1152, 2048),
}


def format_qwen21_rgba_prompt(prompt: str) -> str:
    """Wrap *prompt* with the official Qwen-Image-2.1 native RGBA transparency contract."""
    cleaned = prompt.strip()
    lower = cleaned.lower()
    if "rgba format image with transparency" in lower and "transparent background" in lower:
        return cleaned
    return (
        f"This is an RGBA format image with transparency. {cleaned} "
        "The image has an alpha channel and a transparent background."
    )


def _round_multiple_of_32(value: int) -> int:
    clamped = max(256, min(2048, int(value)))
    return max(256, (clamped // 32) * 32)


class QwenImage21Local(BaseTool):
    name = "qwen_image_21_local"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "comfyui"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    dependencies = []
    setup_offer = COMFYUI_SETUP_OFFER
    install_instructions = (
        "Point COMFYUI_SERVER_URL (or COMFYUI_IMAGE_SERVER_URL) at a ComfyUI >= 0.46.0 "
        "instance with the Qwen-Image-2.1 Turbo INT8 ConvRot weights "
        "(Comfy-Org/Qwen-Image-2.1). Missing files report their destination hint and URL."
    )
    agent_skills = ["comfyui"]

    capabilities = [
        "text_to_image",
        "image_to_image",
        "multi_reference_edit",
        "transparent_background",
        "local_generation",
        "seeded_image",
    ]
    supports = {
        "image_edit": True,
        "reference_image": True,
        "multiple_reference_images": True,
        "transparent_background": True,
        "text_in_image": True,
        "native_audio": False,
        "seed": True,
        "custom_size": True,
        "aspect_ratio": True,
        "offline": True,
        "local_gpu": True,
    }
    fallback = "minimax_h3_local_image"
    fallback_tools = ["minimax_h3_local_image", "comfyui_image", "google_imagen", "openai_image"]
    best_for = [
        "Fast 8-step local image generation (~9s on DGX Spark GB10) with zero API cost",
        "Crisp Chinese and English on-image typography (posters, title cards, UI slides)",
        "Native RGBA transparent-background assets/props for Remotion & HyperFrames overlays",
        "Multi-reference local image editing (up to 16 reference images)",
    ]
    not_good_for = [
        "ComfyUI instances older than 0.46.0 (requires TextEncodeQwenImage21 & QwenImage21Cache)",
        "Masked ControlNet/inpainting workflows",
    ]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Detailed visual description (quote exact Chinese or English on-image text). "
                    "When transparent_background=true, the official RGBA contract is applied automatically."
                ),
            },
            "negative_prompt": {
                "type": "string",
                "default": "",
                "description": "Optional negative prompt (only active when cfg > 1.0).",
            },
            "transparent_background": {
                "type": "boolean",
                "default": False,
                "description": "Generate a native RGBA PNG with an alpha transparent background.",
            },
            "image_path": {
                "type": "string",
                "description": "Optional single local reference image path for editing.",
            },
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": _MAX_REFERENCES,
                "description": "Optional up to 16 local reference image paths for multi-reference editing.",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": list(_ASPECT_RATIO_GEOMETRIES.keys()),
                "default": "1:1",
                "description": "Preset aspect ratio / 2K geometry (ignored if width & height are both given).",
            },
            "width": {
                "type": "integer",
                "minimum": 256,
                "maximum": 2048,
                "description": "Output width in pixels (rounded to multiple of 32, max 2048).",
            },
            "height": {
                "type": "integer",
                "minimum": 256,
                "maximum": 2048,
                "description": "Output height in pixels (rounded to multiple of 32, max 2048).",
            },
            "cfg": {
                "type": "number",
                "default": 1.0,
                "minimum": 1.0,
                "maximum": 8.0,
                "description": "Guidance scale (keep 1.0 for official 8-step Turbo path).",
            },
            "seed": {
                "type": "integer",
                "description": "Random seed for deterministic regeneration.",
            },
            "output_path": {
                "type": "string",
                "description": "Explicit local destination PNG path.",
            },
            "timeout_seconds": {
                "type": "integer",
                "default": 300,
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=2048, vram_mb=16384, disk_mb=50, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=1, retryable_errors=["timeout", "connection"])
    idempotency_key_fields = [
        "prompt",
        "negative_prompt",
        "transparent_background",
        "image_path",
        "image_paths",
        "aspect_ratio",
        "width",
        "height",
        "cfg",
        "seed",
    ]
    side_effects = [
        "executes local Qwen-Image-2.1 Turbo 8-step graph on ComfyUI",
        "writes PNG (RGB or native RGBA) to output_path",
    ]

    def __init__(self, client: ComfyUIClient | None = None) -> None:
        self._client = client or ComfyUIClient(capability="image")

    def get_status(self) -> ToolStatus:
        if not self._client.is_available():
            if self._client.supervisor_reachable():
                return ToolStatus.AVAILABLE
            return ToolStatus.UNAVAILABLE
        _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
        if missing_nodes:
            return ToolStatus.UNAVAILABLE
        _, missing_models = self._client.check_models(_REQUIRED_MODELS)
        if missing_models:
            return ToolStatus.DEGRADED
        return ToolStatus.AVAILABLE

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["bundled_model_stack"] = BUNDLED_MODEL_STACKS[_STACK_KEY]
        info["aspect_ratio_geometries"] = _ASPECT_RATIO_GEOMETRIES
        return info

    def missing_models(self) -> dict[str, Any]:
        """Structured setup payload for absent Qwen-Image-2.1 Turbo weights."""
        _, missing = self._client.check_models(_REQUIRED_MODELS)
        return missing_models_payload(
            missing,
            workflow_key=_STACK_KEY,
            workflow_name=_BUNDLED.name,
            operation="text_to_image",
        )

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    @staticmethod
    def _resolve_geometry(inputs: dict[str, Any]) -> tuple[int, int]:
        raw_w = inputs.get("width")
        raw_h = inputs.get("height")
        if raw_w is not None and raw_h is not None:
            return _round_multiple_of_32(int(raw_w)), _round_multiple_of_32(int(raw_h))
        ratio = str(inputs.get("aspect_ratio") or "1:1").strip()
        if ratio not in _ASPECT_RATIO_GEOMETRIES:
            raise ValueError(
                f"Unsupported aspect_ratio {ratio!r}; expected one of {list(_ASPECT_RATIO_GEOMETRIES)}"
            )
        return _ASPECT_RATIO_GEOMETRIES[ratio]

    @staticmethod
    def _collect_reference_paths(inputs: dict[str, Any]) -> list[Path]:
        raw_list: list[str] = []
        if inputs.get("image_path"):
            raw_list.append(str(inputs["image_path"]))
        for item in inputs.get("image_paths") or []:
            if item:
                raw_list.append(str(item))
        if len(raw_list) > _MAX_REFERENCES:
            raise ValueError(
                f"Qwen-Image-2.1 accepts at most {_MAX_REFERENCES} reference images; got {len(raw_list)}"
            )
        paths: list[Path] = []
        for raw in raw_list:
            p = Path(raw).expanduser().resolve()
            if not p.is_file():
                raise ValueError(f"Reference image does not exist: {p}")
            paths.append(p)
        return paths

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        prompt = str(inputs.get("prompt") or "").strip()
        if not prompt:
            return ToolResult(success=False, error="prompt is required.")

        transparent = bool(inputs.get("transparent_background", False))
        effective_prompt = format_qwen21_rgba_prompt(prompt) if transparent else prompt
        negative_prompt = str(inputs.get("negative_prompt") or "")
        cfg = float(inputs.get("cfg", 1.0))
        seed = int(inputs["seed"]) if inputs.get("seed") is not None else int(time.time() * 1000) % (2**31)

        try:
            width, height = self._resolve_geometry(inputs)
            ref_paths = self._collect_reference_paths(inputs)
        except ValueError as exc:
            return ToolResult(success=False, error=str(exc))

        if not self._client.is_available() and not self._client.ensure_running():
            return ToolResult(
                success=False,
                error=f"ComfyUI server is not reachable at {self._client.base_url}.",
            )

        _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
        if missing_nodes:
            return ToolResult(
                success=False,
                error=(
                    f"ComfyUI at {self._client.base_url} is missing required Qwen-Image-2.1 nodes: "
                    f"{', '.join(missing_nodes)}. Upgrade ComfyUI to >= 0.46.0."
                ),
            )

        _, missing = self._client.check_models(_REQUIRED_MODELS)
        if missing:
            return ToolResult(
                success=False,
                data=self.missing_models(),
                error=(
                    f"ComfyUI is running but Qwen-Image-2.1 weights are missing: "
                    f"{', '.join(missing)}. See data.missing_models for download URLs."
                ),
            )

        template = ComfyUIClient.load_workflow(_BUNDLED)
        text_patch: dict[str, Any] = {
            "prompt": effective_prompt,
            "negative_prompt": negative_prompt,
            "resolution": max(width, height),
        }
        extra_nodes: dict[str, dict[str, Any]] = {}
        for idx, ref_path in enumerate(ref_paths, start=1):
            uploaded = self._client.upload_image(
                ref_path, f"om_qwen21_ref{idx}_{ref_path.name}"
            )
            load_node_id = f"ref_img_{idx}"
            extra_nodes[load_node_id] = {
                "class_type": "LoadImage",
                "inputs": {"image": uploaded},
                "_meta": {"title": f"Reference Image {idx}"},
            }
            text_patch[f"images.image_{idx}"] = [load_node_id, 0]

        workflow = ComfyUIClient.patch_workflow(
            template,
            {
                _NODE_TEXT_ENCODE: text_patch,
                _NODE_LATENT: {"width": width, "height": height},
                _NODE_NOISE: {"noise_seed": seed},
                _NODE_GUIDER: {"cfg": cfg},
            },
        )
        workflow.update(extra_nodes)

        output_path = Path(
            str(inputs.get("output_path") or f"qwen21_{seed}.png")
        ).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        timeout_s = int(inputs.get("timeout_seconds", 300))
        try:
            paths = self._client.generate(
                workflow,
                output_node=_OUTPUT_NODE,
                dest=output_path,
                timeout=timeout_s,
                interval=1,
            )
        except ComfyUIError as exc:
            return ToolResult(
                success=False,
                error=f"Qwen-Image-2.1 local generation failed: {exc}",
                data={"prompt_id": exc.prompt_id} if exc.prompt_id else {},
                duration_seconds=round(time.monotonic() - t0, 3),
            )

        if not paths:
            return ToolResult(
                success=False,
                error="Qwen-Image-2.1 workflow finished but produced no output images.",
            )

        duration = round(time.monotonic() - t0, 3)
        mode_used = "edit" if ref_paths else "generate"
        return ToolResult(
            success=True,
            data={
                "output": str(paths[0]),
                "image_path": str(paths[0]),
                "width": width,
                "height": height,
                "seed": seed,
                "cfg": cfg,
                "mode": mode_used,
                "transparent_background": transparent,
                "reference_count": len(ref_paths),
                "prompt_used": effective_prompt,
                "workflow_hash": workflow_hash(workflow),
                "model_stack": model_stack(_STACK_KEY, inputs),
                "server_url": self._client.base_url,
            },
            artifacts=[str(p) for p in paths],
            cost_usd=0.0,
            duration_seconds=duration,
            seed=seed,
            model="Qwen-Image-2.1 Turbo (local open weights, INT8 ConvRot, 8-step)",
        )
