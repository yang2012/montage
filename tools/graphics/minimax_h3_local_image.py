"""MiniMax H3-Image text-to-image and multi-reference editing on local open weights.

Supports both text-to-image generation and 1-16 reference-image editing
(``<Picture 1>`` ... ``<Picture 16>``) using the single H3-Image INT8 checkpoint
and ``MiniMaxH3ImageConditioning`` ComfyUI V3 autogrow ``images.image_N`` slots.
"""

from __future__ import annotations

import re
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
_MAX_REFERENCES = 16

_REQUIRED_MODELS = [item["name"] for item in BUNDLED_MODEL_STACKS[_STACK_KEY]]
_REQUIRED_NODES = ("MiniMaxH3ImageConditioning",)
_PICTURE_TAG_RE = re.compile(r"<Picture\s+(\d+)>")
_ASPECT_RATIO_GEOMETRIES: dict[str, tuple[int, int]] = {
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "1:1": (1024, 1024),
    "4:3": (1024, 768),
    "3:4": (768, 1024),
    "21:9": (1344, 576),
}


class MinimaxH3LocalImage(BaseTool):
    name = "minimax_h3_local_image"
    version = "0.2.0"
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
        "Point COMFYUI_SERVER_URL (or COMFYUI_IMAGE_SERVER_URL, e.g. "
        "http://10.10.10.2:8197) at a ComfyUI >= 0.45.0 instance with the "
        "MiniMax H3-Image open weights. Missing files report their destination "
        f"hint and download URL. Setup details: {COMFYUI_SETUP_OFFER['env_var']}."
    )
    agent_skills = ["comfyui", "minimax-h3"]

    capabilities = [
        "text_to_image",
        "image_to_image",
        "multi_reference_edit",
        "local_generation",
        "seeded_image",
    ]
    supports = {
        "image_edit": True,
        "reference_image": True,
        "multiple_reference_images": True,
        "native_audio": False,
        "seed": True,
        "custom_size": True,
        "aspect_ratio": True,
        "offline": True,
        "local_gpu": True,
        "flexible_geometry": True,
    }
    fallback = "flux_image"
    fallback_tools = ["flux_image", "comfyui_image", "google_imagen", "openai_image"]
    best_for = [
        "Reference stills for minimax_h3_local_video (same weight family, same prompt style)",
        "Character/scene multi-reference editing (1-16 images via <Picture N>) with zero API cost",
        "Local key art or look development with seeded reproducibility",
    ]
    not_good_for = [
        "Masked inpainting, ControlNet, or outpainting (no verified path in H3-Image)",
        "Unquoted Chinese text — always spell out exact characters to render",
    ]

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Complete English visual description (quote exact on-image Chinese text). "
                    "In edit mode, cite reference images as <Picture 1> .. <Picture N>."
                ),
            },
            "generation_mode": {
                "type": "string",
                "enum": ["generate", "edit"],
                "default": "generate",
                "description": "Auto-switches to 'edit' when local reference images are supplied.",
            },
            "image_path": {
                "type": "string",
                "description": "Single local reference image path (<Picture 1>) for editing.",
            },
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": _MAX_REFERENCES,
                "description": "Up to 16 local reference image paths (<Picture 1> .. <Picture 16>).",
            },
            "images": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": _MAX_REFERENCES,
                "description": "Alias normalized by image_selector for reference image paths.",
            },
            "ensure_picture_token": {
                "type": "boolean",
                "default": True,
                "description": "Prepend <Picture 1> in edit mode when prompt mentions no <Picture N>.",
            },
            "output_path": {
                "type": "string",
                "description": "Destination PNG path (defaults to h3_local_image_<seed>.png)",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": list(_ASPECT_RATIO_GEOMETRIES.keys()),
                "description": "Aspect ratio preset (multiples of 32) used when width/height are omitted",
            },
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

    output_schema = {
        "type": "object",
        "properties": {
            "output": {"type": "string"},
            "operation": {"type": "string"},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "seed": {"type": "integer"},
            "reference_count": {"type": "integer"},
            "model": {"type": "string"},
            "workflow_provenance": {"type": "object"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=2, ram_mb=16384, vram_mb=16000, disk_mb=512, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt",
        "generation_mode",
        "image_path",
        "image_paths",
        "images",
        "aspect_ratio",
        "width",
        "height",
        "seed",
        "steps",
        "cfg",
        "sampler",
        "scheduler",
        "workflow_path",
    ]
    side_effects = ["writes a PNG to output_path", "runs GPU work on the ComfyUI host"]
    user_visible_verification = [
        "Open the still and confirm it matches the prompt and preserves referenced identities",
    ]

    def __init__(self) -> None:
        self._client = ComfyUIClient(capability="image")

    def accepts_image_input(self, inputs: dict[str, Any]) -> bool:
        """Duck-typed ImageSelector hook: local paths up to 16 refs are supported;
        remote URLs, masks, and precise_edit are not."""
        if inputs.get("mask_path") or inputs.get("mask_url"):
            return False
        if inputs.get("image_url") or inputs.get("image_urls"):
            return False
        if inputs.get("generation_mode") == "precise_edit":
            return False
        refs = self._collect_reference_paths(inputs)
        return len(refs) <= _MAX_REFERENCES

    def get_status(self) -> ToolStatus:
        if not self._client.is_available():
            if self._client.supervisor_reachable():
                return ToolStatus.AVAILABLE
            return ToolStatus.UNAVAILABLE
        _, missing = self._client.check_models(_REQUIRED_MODELS)
        if missing:
            return ToolStatus.DEGRADED
        _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
        if missing_nodes:
            return ToolStatus.DEGRADED
        return ToolStatus.AVAILABLE

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["setup_offer"] = self.setup_offer
        info["bundled_model_stack"] = BUNDLED_MODEL_STACKS[_STACK_KEY]
        return info

    def missing_models(self) -> dict[str, Any]:
        """Structured setup payload for absent H3-Image weights."""
        _, missing = self._client.check_models(_REQUIRED_MODELS)
        return missing_models_payload(
            missing,
            workflow_key=_STACK_KEY,
            workflow_name=_BUNDLED.name,
            operation="text_to_image",
        )

    def check_dependencies(self) -> None:
        try:
            import PIL.Image  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Pillow is required to verify generated images") from exc
        if not self._client.is_available() and not self._client.supervisor_reachable():
            raise RuntimeError(self._client.unavailable_reason())

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 15.0

    @staticmethod
    def _collect_reference_paths(inputs: dict[str, Any]) -> list[str]:
        list_items = inputs.get("image_paths") or inputs.get("images")
        if isinstance(list_items, list) and list_items:
            ordered = [str(item).strip() for item in list_items if str(item or "").strip()]
            single_val = str(inputs.get("image_path") or "").strip()
            if single_val and single_val not in ordered:
                ordered.insert(0, single_val)
            return ordered
        single_val = str(inputs.get("image_path") or "").strip()
        return [single_val] if single_val else []

    @staticmethod
    def _find_node_by_class(workflow: dict[str, Any], preferred_id: str, class_type: str) -> str | None:
        if preferred_id in workflow and workflow[preferred_id].get("class_type") == class_type:
            return preferred_id
        if preferred_id in workflow and not workflow[preferred_id].get("class_type"):
            return preferred_id
        matches = [
            node_id
            for node_id, node in workflow.items()
            if isinstance(node, dict) and node.get("class_type") == class_type
        ]
        return matches[0] if len(matches) == 1 else None

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        prompt = str(inputs.get("prompt") or "").strip()
        resume_id = inputs.get("resume_prompt_id")
        if not prompt and not resume_id:
            return ToolResult(success=False, error="prompt is required")

        ref_strings = self._collect_reference_paths(inputs)
        if len(ref_strings) > _MAX_REFERENCES:
            return ToolResult(
                success=False,
                error=f"MiniMax H3-Image accepts at most {_MAX_REFERENCES} reference images; got {len(ref_strings)}",
            )

        requested_mode = str(inputs.get("generation_mode") or ("edit" if ref_strings else "generate"))
        if requested_mode == "edit" and not ref_strings and not resume_id:
            return ToolResult(
                success=False,
                error="generation_mode='edit' requires at least one reference image (image_path or image_paths)",
            )
        ref_paths: list[Path] = []
        if not resume_id:
            for raw_ref in ref_strings:
                p = Path(raw_ref)
                if not p.is_file():
                    return ToolResult(success=False, error=f"reference image not found: {p}")
                ref_paths.append(p)
        else:
            ref_paths = [Path(r) for r in ref_strings]

        aspect_ratio = inputs.get("aspect_ratio")
        default_w, default_h = 1024, 576
        if aspect_ratio is not None:
            ratio_key = str(aspect_ratio)
            if ratio_key not in _ASPECT_RATIO_GEOMETRIES:
                return ToolResult(
                    success=False,
                    error=(
                        f"unsupported aspect_ratio={aspect_ratio!r}; expected one of "
                        f"{list(_ASPECT_RATIO_GEOMETRIES.keys())}"
                    ),
                )
            default_w, default_h = _ASPECT_RATIO_GEOMETRIES[ratio_key]

        width = int(inputs.get("width", default_w))
        height = int(inputs.get("height", default_h))
        if width % 32 or height % 32:
            return ToolResult(
                success=False,
                error=(
                    f"width/height must be multiples of 32; got {width}x{height} "
                    "(for 16:9 use 1024x576 or 1920x1088)"
                ),
            )
        if not (256 <= width <= 2048 and 256 <= height <= 2048):
            return ToolResult(
                success=False,
                error=f"width/height must be in [256, 2048]; got {width}x{height}",
            )

        final_prompt = prompt
        augmented = False
        if ref_paths and final_prompt:
            cited = [int(m) for m in _PICTURE_TAG_RE.findall(final_prompt)]
            bad_tags = [idx for idx in cited if idx < 1 or idx > len(ref_paths)]
            if bad_tags:
                return ToolResult(
                    success=False,
                    error=(
                        f"prompt cites out-of-range <Picture N> tag(s) {bad_tags} "
                        f"for {len(ref_paths)} bound reference image(s)"
                    ),
                )
            if not cited and inputs.get("ensure_picture_token", True):
                tags = " ".join(f"<Picture {i + 1}>" for i in range(len(ref_paths)))
                final_prompt = f"{tags} {final_prompt}"
                augmented = True

        try:
            ready = self._client.ensure_running()
        except ComfyUIError as exc:
            return ToolResult(success=False, error=str(exc), data={"setup_offer": COMFYUI_SETUP_OFFER})
        if not ready:
            return ToolResult(
                success=False,
                error=self._client.unavailable_reason(),
                data={"setup_offer": COMFYUI_SETUP_OFFER},
            )

        if not resume_id:
            _, missing = self._client.check_models(_REQUIRED_MODELS)
            if missing:
                return ToolResult(
                    success=False,
                    data=self.missing_models(),
                    error=(
                        "ComfyUI is running but the H3-Image weights are missing: "
                        f"{', '.join(missing)}. See data.missing_models for destinations."
                    ),
                )
            _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
            if missing_nodes:
                return ToolResult(
                    success=False,
                    data={"missing_nodes": missing_nodes, "setup_offer": COMFYUI_SETUP_OFFER},
                    error=(
                        "ComfyUI is running but missing required MiniMax H3-Image nodes: "
                        f"{', '.join(missing_nodes)}. Update ComfyUI (>= 0.45.0) for MiniMax H3-Image support."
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

        output_path = inputs.get("output_path") or f"h3_local_image_{seed}.png"
        dest = Path(str(output_path))
        dest.parent.mkdir(parents=True, exist_ok=True)

        workflow_file = Path(str(inputs["workflow_path"])) if inputs.get("workflow_path") else _BUNDLED
        try:
            template = ComfyUIClient.load_workflow(workflow_file)
        except OSError as exc:
            return ToolResult(success=False, error=f"could not read workflow {workflow_file}: {exc}")

        output_node = str(
            inputs.get("output_node")
            or self._find_node_by_class(template, _OUTPUT_NODE, "SaveImage")
            or _OUTPUT_NODE
        )

        try:
            if resume_id:
                workflow = template
            else:
                node_cond = self._find_node_by_class(template, _NODE_CONDITION, "MiniMaxH3ImageConditioning")
                node_sampler = self._find_node_by_class(template, _NODE_SAMPLER, "KSampler")
                missing_slots = [
                    label
                    for label, nid in (
                        ("MiniMaxH3ImageConditioning", node_cond),
                        ("KSampler", node_sampler),
                    )
                    if not nid
                ]
                if missing_slots:
                    return ToolResult(
                        success=False,
                        error=(
                            f"workflow {workflow_file.name} does not expose a unique "
                            f"{', '.join(missing_slots)} node to inject prompt/sampler settings."
                        ),
                    )
                assert node_cond and node_sampler
                cond_patch: dict[str, Any] = {
                    "prompt": final_prompt,
                    "width": width,
                    "height": height,
                }
                extra_nodes: dict[str, dict[str, Any]] = {}
                for idx, ref_p in enumerate(ref_paths, start=1):
                    uploaded_name = self._client.upload_image(ref_p, f"om_h3img_ref{idx}_{ref_p.name}")
                    load_id = f"reference{idx}"
                    extra_nodes[load_id] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": uploaded_name},
                    }
                    # ComfyUI V3 autogrow slot path: must be images.image_N (bare image_N fails on >=0.45.0).
                    cond_patch[f"images.image_{idx}"] = [load_id, 0]

                workflow = ComfyUIClient.patch_workflow(
                    template,
                    {
                        node_cond: cond_patch,
                        node_sampler: {
                            "seed": seed,
                            "steps": steps,
                            "cfg": cfg,
                            "sampler_name": sampler,
                            "scheduler": scheduler,
                        },
                    },
                )
                workflow.update(extra_nodes)

            paths = self._client.generate(
                workflow,
                output_node=output_node,
                dest=dest,
                timeout=int(inputs.get("timeout_seconds", 600)),
                interval=2,
                resume_prompt_id=resume_id,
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

        operation_label = "image_to_image" if ref_paths else "text_to_image"
        data: dict[str, Any] = {
            "provider": "comfyui",
            "model": "MiniMax H3-Image (local open weights, INT8)",
            "operation": operation_label,
            "prompt": final_prompt,
            "prompt_augmented": augmented,
            "reference_images": [str(p) for p in ref_paths],
            "reference_count": len(ref_paths),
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
                "reference_count": len(ref_paths),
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
