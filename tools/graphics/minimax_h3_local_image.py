"""MiniMax H3-Image text-to-image, on local open weights.

The image half of the local H3 line: a complete English prompt in, a PNG out.
It exists so a reference still for ``minimax_h3_local_video`` can be produced
locally in the same weight family and prompt style, with no API cost — and so
key art / look development does not have to leave the machine.

The bundled graph is the official H3-Image t2i stack with the prompt-enhancer
stage removed, which is why the prompt must be written in full here: there is
no model in the graph to expand a short idea. 6 steps, CFG 1, euler/simple.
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
_BUNDLED = _WORKFLOWS / "minimax-h3-image-t2i.json"
_STACK_KEY = "minimax-h3-image-local"

_NODE_CONDITION = "5"
_NODE_SAMPLER = "7"
_OUTPUT_NODE = "9"  # SaveImage

_REQUIRED_MODELS = [item["name"] for item in BUNDLED_MODEL_STACKS[_STACK_KEY]]


class MinimaxH3LocalImage(BaseTool):
    name = "minimax_h3_local_image"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "image_generation"
    provider = "comfyui"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    install_instructions = (
        "Point COMFYUI_SERVER_URL (or COMFYUI_IMAGE_SERVER_URL) at a ComfyUI "
        "instance with the MiniMax H3-Image open weights, then confirm the model "
        "stack listed by this tool. Missing files report their destination hint "
        f"and download URL. Setup details: {COMFYUI_SETUP_OFFER['env_var']}."
    )
    agent_skills = ["comfyui", "minimax-h3"]

    capabilities = ["text_to_image", "local_generation", "seeded_image"]
    supports = {
        "reference_image": False,
        "native_audio": False,
        "offline": True,
        "local_gpu": True,
        "flexible_geometry": True,
    }
    best_for = [
        "Reference stills for minimax_h3_local_video (same weight family, same prompt style)",
        "Local key art or look development with zero API cost",
        "Seeded iteration where the exact seed must be reported back",
    ]
    not_good_for = [
        "Identity-consistent character series — there is no character reference in this graph",
        "Typography — no text-rendering guarantees",
    ]

    input_schema = {
        "type": "object",
        "required": ["prompt", "output_path"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Complete English visual description. No prompt enhancer runs in this "
                    "graph: give subject, framing, lens, light, palette, texture and explicit "
                    "negatives."
                ),
            },
            "output_path": {"type": "string", "description": "Destination PNG path"},
            "width": {"type": "integer", "default": 1024},
            "height": {"type": "integer", "default": 576},
            "seed": {
                "type": "integer",
                "description": "Omitted → a random seed is drawn and returned with the result.",
            },
            "steps": {"type": "integer", "default": 6},
            "cfg": {"type": "number", "default": 1.0},
            "sampler": {"type": "string", "default": "euler"},
            "scheduler": {"type": "string", "default": "simple"},
            "timeout_seconds": {"type": "integer", "default": 600},
            "resume_prompt_id": {"type": "string"},
            "workflow_path": {"type": "string"},
            "output_node": {"type": "string"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=16384, vram_mb=16000, disk_mb=512, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt", "width", "height", "seed", "steps", "cfg", "sampler", "scheduler", "workflow_path",
    ]
    side_effects = ["writes a PNG to output_path", "runs GPU work on the ComfyUI host"]
    user_visible_verification = [
        "Open the still and confirm it matches the prompt before using it as a reference",
    ]

    def __init__(self) -> None:
        self._client = ComfyUIClient(capability="image")

    def get_status(self) -> ToolStatus:
        if not self._client.is_available():
            return ToolStatus.UNAVAILABLE
        _, missing = self._client.check_models(_REQUIRED_MODELS)
        if missing:
            return ToolStatus.DEGRADED
        return ToolStatus.AVAILABLE

    def check_dependencies(self) -> None:
        if not self._client.is_available():
            raise RuntimeError(self._client.unavailable_reason())

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # Measured 2-9s for a 1024x576 / 6-step still on a warm GB10 box.
        return 15.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        prompt = str(inputs.get("prompt") or "").strip()
        if not prompt:
            return ToolResult(success=False, error="prompt is required")
        output_path = inputs.get("output_path")
        if not output_path:
            return ToolResult(success=False, error="output_path is required")

        width = int(inputs.get("width", 1024))
        height = int(inputs.get("height", 576))
        if width % 32 or height % 32:
            return ToolResult(
                success=False,
                error=f"width/height must be multiples of 32; got {width}x{height}",
            )
        if not (256 <= width <= 2048 and 256 <= height <= 2048):
            return ToolResult(
                success=False,
                error=f"width/height must be in [256, 2048]; got {width}x{height}",
            )

        if not self._client.is_available():
            return ToolResult(
                success=False,
                error=self._client.unavailable_reason(),
                data={"setup_offer": COMFYUI_SETUP_OFFER},
            )

        _, missing = self._client.check_models(_REQUIRED_MODELS)
        if missing:
            return ToolResult(
                success=False,
                data=missing_models_payload(
                    missing,
                    workflow_key=_STACK_KEY,
                    workflow_name=_BUNDLED.name,
                    operation="text_to_image",
                ),
                error=(
                    "ComfyUI is running but the H3-Image weights are missing: "
                    f"{', '.join(missing)}. See data.missing_models for destinations."
                ),
            )

        seed = inputs.get("seed")
        if seed is None:
            seed = ComfyUIClient.random_seed()
        seed = int(seed)
        steps = int(inputs.get("steps", 6))
        cfg = float(inputs.get("cfg", 1.0))
        sampler = str(inputs.get("sampler", "euler"))
        scheduler = str(inputs.get("scheduler", "simple"))

        dest = Path(str(output_path))
        dest.parent.mkdir(parents=True, exist_ok=True)

        workflow_file = Path(str(inputs["workflow_path"])) if inputs.get("workflow_path") else _BUNDLED
        output_node = str(inputs.get("output_node") or _OUTPUT_NODE)
        try:
            template = ComfyUIClient.load_workflow(workflow_file)
        except OSError as exc:
            return ToolResult(success=False, error=f"could not read workflow {workflow_file}: {exc}")

        try:
            workflow = ComfyUIClient.patch_workflow(
                template,
                {
                    _NODE_CONDITION: {"prompt": prompt, "width": width, "height": height},
                    _NODE_SAMPLER: {
                        "seed": seed,
                        "steps": steps,
                        "cfg": cfg,
                        "sampler_name": sampler,
                        "scheduler": scheduler,
                    },
                },
            )
            paths = self._client.generate(
                workflow,
                output_node=output_node,
                dest=dest,
                timeout=int(inputs.get("timeout_seconds", 600)),
                interval=2,
                resume_prompt_id=inputs.get("resume_prompt_id"),
            )
        except ComfyUIError as exc:
            hint = (
                f"\n\nRecover with resume_prompt_id={exc.prompt_id!r} instead of resubmitting."
                if exc.prompt_id
                else ""
            )
            return ToolResult(
                success=False,
                error=f"{exc}{hint}",
                data={"prompt_id": exc.prompt_id} if exc.prompt_id else {},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, error=f"H3-Image generation failed: {exc}")

        if not paths:
            return ToolResult(success=False, error="ComfyUI returned no artifact")

        size = self._verify(paths[0])
        if size is None:
            return ToolResult(
                success=False,
                error=f"{paths[0]} could not be read back as an image",
                artifacts=[str(p) for p in paths],
            )
        if tuple(size) != (width, height):
            return ToolResult(
                success=False,
                error=f"generated image is {size[0]}x{size[1]}, expected {width}x{height}",
                artifacts=[str(p) for p in paths],
            )

        data: dict[str, Any] = {
            "provider": "comfyui",
            "model": "MiniMax H3-Image (local open weights, INT8)",
            "prompt": prompt,
            "output": str(paths[0]),
            "format": "png",
            "width": size[0],
            "height": size[1],
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "sampler": sampler,
            "scheduler": scheduler,
            "workflow_provenance": {
                "workflow": workflow_file.name,
                "workflow_hash": workflow_hash(workflow),
                "output_node": output_node,
                "model_stack": model_stack(_STACK_KEY, inputs),
                "seed": seed,
            },
            "timing": dict(getattr(self._client, "last_timing", None) or {}),
        }
        return ToolResult(
            success=True,
            data=data,
            artifacts=[str(p) for p in paths],
            cost_usd=0.0,
            duration_seconds=round(time.time() - started, 2),
            seed=seed,
            model=data["model"],
        )

    @staticmethod
    def _verify(path: Path) -> tuple[int, int] | None:
        if not path.is_file():
            return None
        try:
            from PIL import Image
        except ImportError:
            return None
        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                return img.size
        except Exception:  # noqa: BLE001
            return None
