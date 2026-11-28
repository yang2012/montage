"""MiniMax H3 reference-to-video with native audio on local open weights.

Supports the full DGX Spark production recipe family:
- ``ref2va-209`` (landscape 1024x576, 209 frames / 8.708s, 1 image, singlepass)
- ``sol-attn-portrait-124`` (portrait 576x1024, 124 frames / 5.167s, 1 image, Sol-Attn)
- ``multi-ref-turbo`` (1024x576 or 576x1024, 22..362 step-17 frames, 1..9 images + 0..3 motion videos)
- ``omniref-vsa-124`` (landscape 1024x576, 124 frames / 5.167s, >=2 visible actors, FastH3 OmniRef + VSA)

Enforces H3's ``5 + 17k`` frame grid, ``<Picture K>`` / ``<Video K>`` slot bounds,
read-only CJK structure-field diagnostics, Spark ``:8300`` on-demand wake-up, and
optional ``[4.1s -> end]`` tail audio fade/mute on 209-frame singlepass clips.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from tools._comfyui.client import ComfyUIClient, ComfyUIError
from tools._comfyui.h3_prompt_lint import (
    FPS,
    VALID_H3_FRAMES,
    check_h3_reference_labels,
    h3_frame_tier,
    inject_h3_prompt_enhancements,
    lint_h3_prompt_cjk,
    snap_duration_to_h3_frames,
)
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
from tools.video._shared import probe_output

_WORKFLOWS = Path(__file__).resolve().parent.parent / "_comfyui" / "workflows"
_WORKFLOW_MAP = {
    "ref2va-209": _WORKFLOWS / "minimax-h3-ref2va-209.json",
    "sol-attn-portrait-124": _WORKFLOWS / "minimax-h3-sol-attn-portrait-124.json",
    "multi-ref-turbo": _WORKFLOWS / "minimax-h3-multi-ref-turbo.json",
    "omniref-vsa-124": _WORKFLOWS / "minimax-h3-omniref-vsa-124.json",
    "i2va-firstframe": _WORKFLOWS / "minimax-h3-i2va-firstframe.json",
}
_STACK_KEY = "minimax-h3-ref2va-local"
_OMNIREF_STACK_KEY = "minimax-h3-omniref-local"

GEOMETRIES: dict[str, tuple[int, int]] = {
    "16:9": (1024, 576),
    "9:16": (576, 1024),
}
GEOMETRY = (1024, 576)
FRAMES = 209
DURATION_SEC = FRAMES / FPS  # 8.708333...

_NODE_PROMPT = "r2_8"
_NODE_SEED = "r2_12"
_NODE_IMAGE = "r2_18"
_OUTPUT_NODE = "r2_17"  # SaveVideo

_REQUIRED_MODELS = [item["name"] for item in BUNDLED_MODEL_STACKS[_STACK_KEY]]
_REQUIRED_MODELS_OMNIREF = [
    item["name"] for item in BUNDLED_MODEL_STACKS[_OMNIREF_STACK_KEY]
]
_REQUIRED_NODES_BASE = (
    "MiniMaxH3ReferenceToVideo",
    "MiniMaxH3SigmaShift",
    "ModelAttentionBackend",
    "VAEDecodeAudio",
    "CreateVideo",
    "SaveVideo",
)
_SUPPORTED_OPERATIONS = frozenset({"image_to_video", "reference_to_video"})


class MinimaxH3LocalVideo(BaseTool):
    name = "minimax_h3_local_video"
    version = "0.2.0"
    tier = ToolTier.GENERATE
    capability = "video_generation"
    provider = "comfyui"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    runtime = ToolRuntime.LOCAL_GPU

    dependencies = []
    setup_offer = COMFYUI_SETUP_OFFER
    install_instructions = (
        "Point COMFYUI_SERVER_URL (or COMFYUI_VIDEO_SERVER_URL, e.g. "
        "http://10.10.10.2:8188; optional COMFYUI_SUPERVISOR_URL=http://10.10.10.2:8300 "
        "for on-demand wake-up) at a ComfyUI instance with the MiniMax H3 ref2va "
        f"open weights. Setup details: {COMFYUI_SETUP_OFFER['env_var']}."
    )
    agent_skills = ["comfyui", "minimax-h3"]

    capabilities = [
        "image_to_video",
        "reference_to_video",
        "multi_reference_video",
        "native_audio",
        "local_generation",
    ]
    supports = {
        "image_to_video": True,
        "reference_to_video": True,
        "reference_image": True,
        "multiple_reference_images": True,
        "reference_video": True,
        "aspect_ratio": True,
        "native_audio": True,
        "seed": True,
        "offline": True,
        "local_gpu": True,
        "text_to_video": False,
        "fps": FPS,
        "frame_grid": "22..362 step 17 (5 + 17k)",
        "custom_output_node": False,
    }
    fallback = "minimax_video"
    fallback_tools = ["minimax_video", "minimax_fal_video", "comfyui_video", "gemini_omni_video"]
    best_for = [
        "Cinematic landscape (1024x576) or portrait (576x1024) shots with native diegetic audio",
        "Multi-reference character/scene/motion shots (1-9 images + 0-3 videos) on local GPU",
        "Zero-cost seeded iteration across H3's 22..362 step-17 frame grid",
    ]
    not_good_for = [
        "Text-to-video without a reference still (generate a still first)",
        "Square (1:1) or arbitrary resolutions outside 1024x576 and 576x1024",
        "Single shots longer than 362 frames / 15.083s (split and chain instead)",
    ]
    provider_matrix = {
        "ref2va-209": {
            "tool": "minimax_h3_local_video",
            "workflow": _WORKFLOW_MAP["ref2va-209"].name,
            "geometry": "1024x576",
            "frames": 209,
            "fps": FPS,
            "native_audio": True,
            "mode": "local_gpu",
            "model_stack": _STACK_KEY,
        },
        "sol-attn-portrait-124": {
            "tool": "minimax_h3_local_video",
            "workflow": _WORKFLOW_MAP["sol-attn-portrait-124"].name,
            "geometry": "576x1024",
            "frames": 124,
            "fps": FPS,
            "native_audio": True,
            "mode": "local_gpu",
            "model_stack": _STACK_KEY,
        },
        "multi-ref-turbo": {
            "tool": "minimax_h3_local_video",
            "workflow": _WORKFLOW_MAP["multi-ref-turbo"].name,
            "geometry": "1024x576 | 576x1024",
            "frames": "22..362 (step 17)",
            "fps": FPS,
            "native_audio": True,
            "mode": "local_gpu",
            "model_stack": _STACK_KEY,
        },
        "omniref-vsa-124": {
            "tool": "minimax_h3_local_video",
            "workflow": _WORKFLOW_MAP["omniref-vsa-124"].name,
            "geometry": "1024x576",
            "frames": 124,
            "fps": FPS,
            "native_audio": True,
            "mode": "local_gpu",
            "model_stack": _OMNIREF_STACK_KEY,
        },
        "i2va-firstframe": {
            "tool": "minimax_h3_local_video",
            "workflow": _WORKFLOW_MAP["i2va-firstframe"].name,
            "geometry": "1024x576 | 576x1024",
            "frames": "22..362 (step 17)",
            "fps": FPS,
            "native_audio": True,
            "mode": "local_gpu",
            "model_stack": _STACK_KEY,
        },
    }

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "English motion and audio prompt (keep Chinese dialogue inside <d>[Chinese] ...</d>). "
                    "Cite references as <Picture 1>..<Picture 9> and <Video 1>..<Video 3>."
                ),
            },
            "recipe": {
                "type": "string",
                "enum": [
                    "auto",
                    "ref2va-209",
                    "sol-attn-portrait-124",
                    "multi-ref-turbo",
                    "omniref-vsa-124",
                    "i2va-firstframe",
                ],
                "default": "auto",
                "description": (
                    "Execution recipe. Use 'i2va-firstframe' (or lock_framing=True / last_frame_path) "
                    "when exact close-up/keyframe framing must be pinned rather than soft Ref2VA appearance."
                ),
            },
            "lock_framing": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Hard-pin framing across the full shot by wiring reference_image_path to BOTH "
                    "first_frame and last_frame on MiniMaxH3ImageToVideo (validated W1.2 arm B4)."
                ),
            },
            "last_frame_path": {
                "type": "string",
                "description": (
                    "Optional same-scene endpoint frame for controlled push-in/pull-out on i2va-firstframe "
                    "(W1.2 arm C3). Do NOT pass an unrelated composition (causes clothing morph)."
                ),
            },
            "spatial_layout": {
                "type": "string",
                "description": (
                    "Optional scene-level spatial map (landmarks, screen-left/right, camera side, 180-deg axis) "
                    "injected before Camera: in detailed_description."
                ),
            },
            "actor_count_lock": {
                "type": "integer",
                "minimum": 1,
                "maximum": 9,
                "description": "Optional visible character count lock ('EXACT N CHARACTERS — NO DUPLICATES.').",
            },
            "location_picture_indices": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": 9},
                "description": "1-based <Picture K> indices that represent location plates (adds anti-framing/grade bleed guard).",
            },
            "operation": {
                "type": "string",
                "enum": ["image_to_video", "reference_to_video"],
                "default": "reference_to_video",
            },
            "reference_image_path": {
                "type": "string",
                "description": "Primary local reference image (<Picture 1>).",
            },
            "reference_image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 9,
                "description": "1-9 local reference image paths (<Picture 1>..<Picture 9>).",
            },
            "reference_video_path": {
                "type": "string",
                "description": "Optional single local motion-reference video (<Video 1>).",
            },
            "reference_video_paths": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 3,
                "description": "0-3 local motion-reference videos (24fps, 2-15s; video-only conditioning).",
            },
            "visible_actors": {
                "type": "integer",
                "minimum": 0,
                "description": "Hint for multi-actor scenes (>=2 routes 16:9 124f to omniref-vsa-124 when installed).",
            },
            "aspect_ratio": {
                "type": "string",
                "enum": ["16:9", "9:16"],
                "default": "16:9",
            },
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "length": {
                "type": "integer",
                "description": "Exact frame count on H3's 5 + 17k grid (22..362). Defaults to 209 (16:9) or 124 (9:16).",
            },
            "duration": {
                "type": ["number", "string"],
                "description": "Target seconds (<=15.083s); snaps up to the covering 5 + 17k grid point when length is omitted.",
            },
            "mute_209_tail": {
                "type": "boolean",
                "default": False,
                "description": (
                    "When True on 209-frame singlepass clips, fades and silences native audio "
                    "from mute_209_tail_sec (default 4.1s) to clip end per Spark empirical policy."
                ),
            },
            "mute_209_tail_sec": {
                "type": "number",
                "default": 4.1,
                "description": "Start timestamp (seconds) for 209-frame native audio tail mute.",
            },
            "output_path": {"type": "string", "description": "Destination MP4 path"},
            "seed": {
                "type": "integer",
                "description": "Noise seed. Omitted → a random seed is drawn and returned.",
            },
            "ensure_picture_token": {"type": "boolean", "default": True},
            "timeout_seconds": {"type": "integer", "default": 3600},
            "resume_prompt_id": {
                "type": "string",
                "description": "Resume waiting on an already-submitted job instead of resubmitting",
            },
            "workflow_path": {
                "type": "string",
                "description": "Optional alternative H3 ref2va API-format workflow (advanced)",
            },
            "output_node": {
                "type": "string",
                "description": "Output node id when workflow_path is supplied (default r2_17)",
            },
        },
    }

    output_schema = {
        "type": "object",
        "properties": {
            "output": {"type": "string"},
            "recipe": {"type": "string"},
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "num_frames": {"type": "integer"},
            "frame_tier": {"type": "string"},
            "fps": {"type": "number"},
            "duration_seconds": {"type": "number"},
            "native_audio": {"type": "boolean"},
            "seed": {"type": "integer"},
            "model": {"type": "string"},
            "prompt_cjk_lint": {"type": "object"},
            "workflow_provenance": {"type": "object"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=4, ram_mb=32768, vram_mb=24000, disk_mb=4096, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt",
        "recipe",
        "reference_image_path",
        "reference_image_paths",
        "reference_video_path",
        "reference_video_paths",
        "seed",
        "aspect_ratio",
        "width",
        "height",
        "length",
        "duration",
        "mute_209_tail",
        "ensure_picture_token",
        "workflow_path",
    ]
    side_effects = ["writes an MP4 to output_path", "runs GPU work on the ComfyUI host"]
    user_visible_verification = [
        "Play the clip: confirm motion follows the prompt and native audio has no tail artifacts",
    ]

    def __init__(self) -> None:
        self._client = ComfyUIClient(capability="video")
        self._last_progress_log = 0.0

    def _log_progress(self, data: dict[str, Any]) -> None:
        now = time.monotonic()
        if now - self._last_progress_log < 10:
            return
        self._last_progress_log = now
        value, max_value = data.get("value"), data.get("max")
        if value is not None and max_value:
            print(f"[minimax_h3_local_video] step {value}/{max_value}")

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    def get_status(self) -> ToolStatus:
        if not self._client.is_available():
            if self._client.supervisor_reachable():
                return ToolStatus.AVAILABLE
            return ToolStatus.UNAVAILABLE
        _, missing_models = self._client.check_models(_REQUIRED_MODELS)
        if missing_models:
            return ToolStatus.DEGRADED
        _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES_BASE)
        if missing_nodes:
            return ToolStatus.DEGRADED
        return ToolStatus.AVAILABLE

    def operation_statuses(self) -> dict[str, str]:
        status = self.get_status().value
        return {
            "text_to_video": "unavailable",
            "image_to_video": status,
            "reference_to_video": status,
        }

    def is_operation_available(self, operation: str) -> bool:
        if operation not in _SUPPORTED_OPERATIONS:
            return False
        return self.get_status() == ToolStatus.AVAILABLE

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["setup_offer"] = self.setup_offer
        info["bundled_model_stack"] = BUNDLED_MODEL_STACKS[_STACK_KEY]
        info["operation_statuses"] = self.operation_statuses()
        info["valid_frame_counts"] = list(VALID_H3_FRAMES)
        return info

    def check_dependencies(self) -> None:
        if not shutil.which("ffprobe"):
            raise RuntimeError("ffprobe is required to verify generated video")
        if not self._client.is_available() and not self._client.supervisor_reachable():
            raise RuntimeError(self._client.unavailable_reason())

    def missing_models(self, stack_key: str = _STACK_KEY) -> dict[str, Any]:
        """Structured setup payload for absent H3 weights."""
        req = _REQUIRED_MODELS_OMNIREF if stack_key == _OMNIREF_STACK_KEY else _REQUIRED_MODELS
        _, missing = self._client.check_models(req)
        return missing_models_payload(
            missing,
            workflow_key=stack_key,
            workflow_name=_WORKFLOW_MAP["ref2va-209"].name,
            operation="reference_to_video",
        )

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        length = int(inputs.get("length") or 124)
        return round(max(45.0, length * 1.15), 1)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_paths(single_key: str, list_key: str, inputs: dict[str, Any]) -> list[str]:
        list_val = inputs.get(list_key)
        if isinstance(list_val, list) and list_val:
            out = [str(item).strip() for item in list_val if str(item or "").strip()]
            single_val = str(inputs.get(single_key) or "").strip()
            if single_val and single_val not in out:
                out.insert(0, single_val)
            return out
        single_val = str(inputs.get(single_key) or "").strip()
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

    def _resolve_geometry_and_frames(
        self, inputs: dict[str, Any], recipe_req: str, num_images: int, num_videos: int
    ) -> tuple[int, int, int, str | None]:
        """Return ``(width, height, length, error_msg)``."""
        raw_ratio = inputs.get("aspect_ratio")
        if raw_ratio is not None and str(raw_ratio) not in GEOMETRIES:
            return (
                0,
                0,
                0,
                f"unsupported aspect_ratio={raw_ratio!r}; local H3 supports '16:9' (1024x576) or '9:16' (576x1024).",
            )

        if "width" in inputs or "height" in inputs:
            default_pair = GEOMETRIES.get(str(raw_ratio or "16:9"), GEOMETRY)
            w = int(inputs.get("width", default_pair[0]))
            h = int(inputs.get("height", default_pair[1]))
        elif recipe_req == "sol-attn-portrait-124":
            w, h = GEOMETRIES["9:16"]
        elif recipe_req in {"ref2va-209", "omniref-vsa-124"}:
            w, h = GEOMETRIES["16:9"]
        else:
            w, h = GEOMETRIES[str(raw_ratio or "16:9")]

        if (w, h) not in set(GEOMETRIES.values()):
            return (
                0,
                0,
                0,
                f"local H3 geometry must be 1024x576 (16:9) or 576x1024 (9:16); got {w}x{h}.",
            )
        if raw_ratio is not None and GEOMETRIES[str(raw_ratio)] != (w, h):
            return (
                0,
                0,
                0,
                f"aspect_ratio={raw_ratio!r} conflicts with width/height {w}x{h}.",
            )

        # Resolve frame length
        raw_dur = inputs.get("duration")
        if "length" in inputs and inputs["length"] is not None:
            length = int(inputs["length"])
            if h3_frame_tier(length) is None:
                try:
                    hint = snap_duration_to_h3_frames(length / FPS)["recommended_frames"]
                    suggestion = f" Nearest covering grid point: {hint} frames ({hint / FPS:.3f}s)."
                except ValueError:
                    suggestion = " Exceeds 362-frame single-shot ceiling."
                return (
                    0,
                    0,
                    0,
                    f"length={length} is off H3's 5 + 17k frame grid (22..362 step 17).{suggestion}",
                )
            if raw_dur is not None and str(raw_dur).strip() != "":
                dur_f = float(raw_dur)
                if abs(dur_f - (length / FPS)) > 0.6:
                    return (
                        0,
                        0,
                        0,
                        f"duration={raw_dur!r}s conflicts with explicit length={length} ({length / FPS:.3f}s).",
                    )
        elif raw_dur is not None and str(raw_dur).strip() != "":
            try:
                dur_f = float(raw_dur)
                snapped = snap_duration_to_h3_frames(dur_f)
            except (TypeError, ValueError) as exc:
                return 0, 0, 0, str(exc)
            if recipe_req == "ref2va-209" and abs(dur_f - DURATION_SEC) > 0.5:
                return (
                    0,
                    0,
                    0,
                    f"recipe 'ref2va-209' is fixed at 209 frames ({DURATION_SEC:.3f}s); "
                    f"got duration={raw_dur!r}. Use recipe='auto' or 'multi-ref-turbo' for {snapped['recommended_frames']} frames.",
                )
            if recipe_req in {"sol-attn-portrait-124", "omniref-vsa-124"} and abs(dur_f - (124 / FPS)) > 0.5:
                return (
                    0,
                    0,
                    0,
                    f"recipe {recipe_req!r} is fixed at 124 frames ({124 / FPS:.3f}s); got duration={raw_dur!r}.",
                )
            length = int(snapped["recommended_frames"])
        else:
            if recipe_req in {"sol-attn-portrait-124", "omniref-vsa-124", "i2va-firstframe"}:
                length = 124
            elif bool(inputs.get("lock_framing")) or bool(inputs.get("last_frame_path")):
                length = 124
            elif recipe_req == "ref2va-209":
                length = 209
            elif (w, h) == GEOMETRIES["9:16"] or num_images > 1 or num_videos > 0 or int(inputs.get("visible_actors") or 0) >= 2:
                length = 124
            else:
                length = 209

        # Enforce recipe-specific invariants when explicitly requested
        if recipe_req == "ref2va-209":
            if (w, h) != GEOMETRIES["16:9"] or length != 209 or num_images > 1 or num_videos > 0:
                return (
                    0,
                    0,
                    0,
                    f"recipe 'ref2va-209' requires 1024x576, 209 frames, 1 image, 0 videos; "
                    f"got {w}x{h}, {length} frames, {num_images} image(s), {num_videos} video(s).",
                )
        elif recipe_req == "sol-attn-portrait-124":
            if (w, h) != GEOMETRIES["9:16"] or length != 124 or num_images > 1 or num_videos > 0:
                return (
                    0,
                    0,
                    0,
                    f"recipe 'sol-attn-portrait-124' requires 576x1024, 124 frames, 1 image, 0 videos; "
                    f"got {w}x{h}, {length} frames, {num_images} image(s), {num_videos} video(s).",
                )
        elif recipe_req == "omniref-vsa-124":
            if (w, h) != GEOMETRIES["16:9"] or length != 124 or num_images > 1 or num_videos > 0:
                return (
                    0,
                    0,
                    0,
                    f"recipe 'omniref-vsa-124' requires 1024x576, 124 frames, 1 image, 0 videos; "
                    f"got {w}x{h}, {length} frames, {num_images} image(s), {num_videos} video(s).",
                )
        elif recipe_req == "i2va-firstframe":
            if num_images > 1 or num_videos > 0:
                return (
                    0,
                    0,
                    0,
                    f"recipe 'i2va-firstframe' conditions on 1 first_frame image (plus optional last_frame_path) "
                    f"and 0 motion videos; got {num_images} image(s), {num_videos} video(s).",
                )

        return w, h, length, None

    def _select_recipe(
        self,
        recipe_req: str,
        width: int,
        height: int,
        length: int,
        num_images: int,
        num_videos: int,
        visible_actors: int,
        *,
        lock_framing: bool = False,
        has_last_frame: bool = False,
    ) -> str:
        if recipe_req != "auto":
            return recipe_req
        if lock_framing or has_last_frame:
            return "i2va-firstframe"
        if num_images == 1 and num_videos == 0:
            if (width, height) == GEOMETRIES["9:16"] and length == 124:
                _, missing_sparse = self._client.check_nodes(("BlockSparseAttention",))
                if not missing_sparse:
                    return "sol-attn-portrait-124"
            if (width, height) == GEOMETRIES["16:9"] and length == 124 and visible_actors >= 2:
                _, missing_omni = self._client.check_models(_REQUIRED_MODELS_OMNIREF)
                _, missing_sparse = self._client.check_nodes(("BlockSparseAttention",))
                if not missing_omni and not missing_sparse:
                    return "omniref-vsa-124"
            if (width, height) == GEOMETRIES["16:9"] and length == 209:
                return "ref2va-209"
        return "multi-ref-turbo"

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        prompt = str(inputs.get("prompt") or "").strip()
        resume_id = inputs.get("resume_prompt_id")
        if not prompt and not resume_id:
            return ToolResult(success=False, error="prompt is required")

        requested_op = inputs.get("operation")
        if requested_op and requested_op not in _SUPPORTED_OPERATIONS:
            return ToolResult(
                success=False,
                error=(
                    f"minimax_h3_local_video does not support operation={requested_op!r}; "
                    "it is a reference-conditioned (image_to_video / reference_to_video) recipe. "
                    "Generate a reference still first with image_selector or minimax_h3_local_image."
                ),
            )

        image_refs = self._collect_paths("reference_image_path", "reference_image_paths", inputs)
        video_refs = self._collect_paths("reference_video_path", "reference_video_paths", inputs)
        if len(image_refs) > 9:
            return ToolResult(
                success=False,
                error=f"local H3 accepts at most 9 reference images; got {len(image_refs)}.",
            )
        if len(video_refs) > 3:
            return ToolResult(
                success=False,
                error=f"local H3 accepts at most 3 motion reference videos; got {len(video_refs)}.",
            )

        recipe_req = str(inputs.get("recipe") or "auto")
        width, height, length, geom_err = self._resolve_geometry_and_frames(
            inputs, recipe_req, len(image_refs), len(video_refs)
        )
        if geom_err:
            return ToolResult(success=False, error=geom_err)

        ref_image_paths: list[Path] = []
        ref_video_paths: list[Path] = []
        if not resume_id:
            if not image_refs:
                return ToolResult(
                    success=False,
                    error=(
                        "reference_image_path (or reference_image_paths) is required — "
                        "H3 ref2va conditions on at least one still. Generate one with "
                        "minimax_h3_local_image (or image_selector) first."
                    ),
                )
            for raw_p in image_refs:
                p = Path(raw_p)
                if not p.is_file():
                    return ToolResult(success=False, error=f"reference image not found: {p}")
                ref_image_paths.append(p)
            for raw_v in video_refs:
                vp = Path(raw_v)
                if not vp.is_file():
                    return ToolResult(success=False, error=f"reference video not found: {vp}")
                ref_video_paths.append(vp)
        else:
            ref_image_paths = [Path(p) for p in image_refs]
            ref_video_paths = [Path(v) for v in video_refs]

        lock_framing = bool(inputs.get("lock_framing", False))
        last_frame_raw = str(inputs.get("last_frame_path") or "").strip()
        if lock_framing and last_frame_raw:
            return ToolResult(
                success=False,
                error="Specify either lock_framing=True (same first/last frame) or last_frame_path, not both.",
            )
        last_frame_file: Path | None = None
        if last_frame_raw and not resume_id:
            last_frame_file = Path(last_frame_raw)
            if not last_frame_file.is_file():
                return ToolResult(
                    success=False, error=f"last_frame_path not found: {last_frame_file}"
                )

        final_prompt = prompt
        if final_prompt:
            final_prompt = inject_h3_prompt_enhancements(
                final_prompt,
                actor_count=inputs.get("actor_count_lock"),
                spatial_layout=inputs.get("spatial_layout"),
                location_picture_indices=inputs.get("location_picture_indices"),
            )
        augmented = False
        total_bound_images = len(ref_image_paths) + (1 if last_frame_file is not None else 0)
        if final_prompt and ref_image_paths:
            if inputs.get("ensure_picture_token", True) and "<Picture" not in final_prompt:
                pic_tags = " ".join(f"<Picture {i + 1}>" for i in range(total_bound_images))
                final_prompt = f"{pic_tags} {final_prompt}"
                augmented = True
            label_check = check_h3_reference_labels(
                final_prompt,
                num_images=total_bound_images,
                num_videos=len(ref_video_paths),
            )
            if not label_check["valid"]:
                return ToolResult(
                    success=False,
                    error="reference tag mismatch: " + "; ".join(label_check["errors"]),
                    data={"reference_labels": label_check},
                )
        else:
            label_check = {"valid": True, "errors": [], "warnings": []}

        cjk_report = lint_h3_prompt_cjk(final_prompt) if final_prompt else {}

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

        selected_recipe = self._select_recipe(
            recipe_req,
            width,
            height,
            length,
            len(ref_image_paths),
            len(ref_video_paths),
            int(inputs.get("visible_actors") or 0),
            lock_framing=lock_framing,
            has_last_frame=bool(last_frame_raw),
        )
        if selected_recipe == "i2va-firstframe" and (len(ref_image_paths) > 1 or ref_video_paths):
            return ToolResult(
                success=False,
                error=(
                    "i2va-firstframe (lock_framing / last_frame_path) accepts exactly 1 first_frame image "
                    "and 0 motion reference videos."
                ),
            )
        if selected_recipe == "i2va-firstframe" and "not a hard first frame" in final_prompt.lower():
            label_check.setdefault("warnings", []).append(
                "Prompt contains 'not a hard first frame' while running i2va-firstframe; "
                "rewrite <Picture 1> as 'is the first frame at 0.00 seconds' for consistent conditioning."
            )
        if last_frame_raw:
            label_check.setdefault("warnings", []).append(
                "last_frame_path supplied (FL2VA): ensure first_frame and last_frame are same-scene endpoints "
                "(unrelated compositions cause mid-clip clothing/appearance morphing)."
            )
        active_stack_key = (
            _OMNIREF_STACK_KEY if selected_recipe == "omniref-vsa-124" else _STACK_KEY
        )
        required_models = (
            _REQUIRED_MODELS_OMNIREF if active_stack_key == _OMNIREF_STACK_KEY else _REQUIRED_MODELS
        )
        if selected_recipe == "i2va-firstframe":
            required_nodes = [
                "MiniMaxH3ImageToVideo" if n == "MiniMaxH3ReferenceToVideo" else n
                for n in _REQUIRED_NODES_BASE
            ]
        else:
            required_nodes = list(_REQUIRED_NODES_BASE)
        if selected_recipe in {"sol-attn-portrait-124", "omniref-vsa-124"}:
            required_nodes.append("BlockSparseAttention")
        if ref_video_paths:
            required_nodes.extend(["LoadVideo", "GetVideoComponents"])

        if not resume_id:
            _, missing = self._client.check_models(required_models)
            if missing:
                payload = self.missing_models(active_stack_key)
                return ToolResult(
                    success=False,
                    data=payload,
                    error=(
                        f"ComfyUI is running but weights for {selected_recipe} are missing: "
                        f"{', '.join(missing)}. See data.missing_models for destinations."
                    ),
                )
            _, missing_nodes = self._client.check_nodes(required_nodes)
            if missing_nodes:
                return ToolResult(
                    success=False,
                    data={"missing_nodes": missing_nodes, "setup_offer": COMFYUI_SETUP_OFFER},
                    error=(
                        f"ComfyUI is running but missing required nodes for {selected_recipe}: "
                        f"{', '.join(missing_nodes)}."
                    ),
                )

        seed = inputs.get("seed")
        if seed is None:
            seed = ComfyUIClient.random_seed()
        seed = int(seed)

        output_path = Path(inputs.get("output_path") or f"h3_local_video_{seed}.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        workflow_path = inputs.get("workflow_path")
        workflow_file = (
            Path(str(workflow_path))
            if workflow_path
            else _WORKFLOW_MAP[selected_recipe]
        )
        try:
            template = ComfyUIClient.load_workflow(workflow_file)
        except OSError as exc:
            return ToolResult(success=False, error=f"could not read workflow {workflow_file}: {exc}")

        output_node = str(
            inputs.get("output_node")
            or self._find_node_by_class(template, _OUTPUT_NODE, "SaveVideo")
            or _OUTPUT_NODE
        )

        try:
            if resume_id:
                workflow = template
            elif selected_recipe == "i2va-firstframe":
                node_prompt = self._find_node_by_class(template, _NODE_PROMPT, "MiniMaxH3ImageToVideo")
                node_seed = self._find_node_by_class(template, _NODE_SEED, "RandomNoise")
                if not node_prompt or not node_seed:
                    return ToolResult(
                        success=False,
                        error=(
                            f"workflow {workflow_file.name} must expose MiniMaxH3ImageToVideo "
                            "and RandomNoise nodes."
                        ),
                    )
                workflow = ComfyUIClient.patch_workflow(
                    template,
                    {
                        node_prompt: {
                            "prompt": final_prompt,
                            "width": width,
                            "height": height,
                            "length": length,
                        },
                        node_seed: {"noise_seed": seed},
                    },
                )
                first_img = ref_image_paths[0]
                up_first = self._client.upload_image(first_img, f"om_h3i2v_first_{first_img.name}")
                workflow["r2_keyframe"] = {"class_type": "LoadImage", "inputs": {"image": up_first}}
                cond_inputs = workflow[node_prompt]["inputs"]
                cond_inputs["first_frame"] = ["r2_keyframe", 0]
                cond_inputs.pop("last_frame", None)
                if lock_framing:
                    cond_inputs["last_frame"] = ["r2_keyframe", 0]
                elif last_frame_file is not None:
                    up_last = self._client.upload_image(
                        last_frame_file, f"om_h3i2v_last_{last_frame_file.name}"
                    )
                    workflow["r2_last_keyframe"] = {
                        "class_type": "LoadImage",
                        "inputs": {"image": up_last},
                    }
                    cond_inputs["last_frame"] = ["r2_last_keyframe", 0]
            else:
                node_prompt = self._find_node_by_class(template, _NODE_PROMPT, "MiniMaxH3ReferenceToVideo")
                node_seed = self._find_node_by_class(template, _NODE_SEED, "RandomNoise")
                if not node_prompt or not node_seed:
                    return ToolResult(
                        success=False,
                        error=(
                            f"workflow {workflow_file.name} must expose MiniMaxH3ReferenceToVideo "
                            "and RandomNoise nodes."
                        ),
                    )
                workflow = ComfyUIClient.patch_workflow(
                    template,
                    {
                        node_prompt: {
                            "prompt": final_prompt,
                            "width": width,
                            "height": height,
                            "length": length,
                        },
                        node_seed: {"noise_seed": seed},
                    },
                )
                # Remove default placeholder LoadImage/LoadVideo slots before wiring actual refs
                cond_inputs = workflow[node_prompt]["inputs"]
                for k in list(cond_inputs.keys()):
                    if k.startswith("ref_images.") or k.startswith("ref_videos."):
                        cond_inputs.pop(k, None)
                for stale_id in ("r2_18", "h3_ref_image_0", "h3_ref_video_0", "h3_ref_video_0_components"):
                    workflow.pop(stale_id, None)

                for i, img_p in enumerate(ref_image_paths):
                    up_img = self._client.upload_image(img_p, f"om_h3vid_img{i}_{img_p.name}")
                    nid = "r2_18" if i == 0 else f"h3_ref_image_{i}"
                    workflow[nid] = {"class_type": "LoadImage", "inputs": {"image": up_img}}
                    cond_inputs[f"ref_images.ref_image_{i}"] = [nid, 0]

                for j, vid_p in enumerate(ref_video_paths):
                    up_vid = self._client.upload_video(vid_p, f"om_h3vid_vid{j}_{vid_p.name}")
                    vid_nid = f"h3_ref_video_{j}"
                    comp_nid = f"h3_ref_video_{j}_components"
                    workflow[vid_nid] = {"class_type": "LoadVideo", "inputs": {"file": up_vid}}
                    workflow[comp_nid] = {
                        "class_type": "GetVideoComponents",
                        "inputs": {"video": [vid_nid, 0]},
                    }
                    cond_inputs[f"ref_videos.ref_video_{j}"] = [comp_nid, 0]

            paths = self._client.generate(
                workflow,
                output_node=output_node,
                dest=output_path,
                timeout=int(inputs.get("timeout_seconds", 3600)),
                interval=5,
                resume_prompt_id=resume_id,
                on_progress=self._log_progress,
            )
        except ComfyUIError as exc:
            hint = (
                f"\n\nThis job was NOT cancelled; recover it with "
                f"resume_prompt_id={exc.prompt_id!r} instead of resubmitting."
                if exc.prompt_id
                else ""
            )
            return ToolResult(
                success=False,
                error=f"{exc}{hint}",
                data={"prompt_id": exc.prompt_id} if exc.prompt_id else {},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, error=f"H3 local generation failed: {exc}")

        if not paths:
            return ToolResult(success=False, error="ComfyUI returned no artifact")

        tail_muted_at: float | None = None
        if bool(inputs.get("mute_209_tail", False)) and length == 209:
            mute_at = float(inputs.get("mute_209_tail_sec", 4.1))
            if self._mute_audio_tail_inplace(paths[0], mute_at):
                tail_muted_at = mute_at

        expected_dur = length / FPS
        facts = probe_output(paths[0])
        problems = self._verify(facts, expected_geom=(width, height), expected_dur=expected_dur)
        if problems:
            return ToolResult(
                success=False,
                error="generated file does not match the recipe: " + "; ".join(problems),
                data=facts,
                artifacts=[str(p) for p in paths],
            )

        tier = h3_frame_tier(length) or "custom"
        advisories: list[str] = list(label_check.get("warnings") or [])
        if tier == "measured-short":
            advisories.append(
                f"measured-short tier ({length}f / {expected_dur:.3f}s < 124f trained floor): "
                "ensure all beat actions close inside this short container."
            )
        if length == 209 and tail_muted_at is None:
            advisories.append(
                "209-frame singlepass note: native audio after ~4.1s often degrades; "
                "pass mute_209_tail=True or replace/bed in edit."
            )
        if cjk_report.get("cjk_chars_outside_dialogue", 0) > 0:
            advisories.append(
                f"prompt contains {cjk_report['cjk_chars_outside_dialogue']} CJK character(s) "
                "outside <d>...</d> dialogue tags; English structure fields yield higher sharpness."
            )

        stack = model_stack(active_stack_key, inputs)
        model_label = (
            "MiniMax FastH3 OmniRef 8-step INT8 + Turbo4 + VSA (local open weights)"
            if selected_recipe == "omniref-vsa-124"
            else "MiniMax H3 ref2va (local open weights, INT8 + 4-step turbo LoRA)"
        )
        result_data: dict[str, Any] = {
            "provider": "comfyui",
            "model": model_label,
            "recipe": selected_recipe,
            "prompt": final_prompt,
            "prompt_augmented": augmented,
            "operation": str(inputs.get("operation") or "reference_to_video"),
            "output": str(paths[0]),
            "format": "mp4",
            "width": facts.get("video_width", width),
            "height": facts.get("video_height", height),
            "num_frames": length,
            "frame_tier": tier,
            "seed": seed,
            "fps": FPS,
            "duration_seconds": round(float(facts.get("duration_seconds", expected_dur)), 4),
            "native_audio": self._has_audio_stream(paths[0]),
            "tail_audio_muted_after_sec": tail_muted_at,
            "reference_image": str(ref_image_paths[0]) if ref_image_paths else None,
            "reference_images": [str(p) for p in ref_image_paths],
            "reference_videos": [str(v) for v in ref_video_paths],
            "reference_labels": label_check,
            "prompt_cjk_lint": cjk_report,
            "advisories": advisories,
            "workflow_provenance": {
                "recipe": selected_recipe,
                "workflow": workflow_file.name,
                "workflow_hash": workflow_hash(workflow),
                "output_node": output_node,
                "model_stack": stack,
                "sampling": {
                    "steps": 4,
                    "lora": "ref2v_turbo_4step_v0.1",
                    "shift_video": 12,
                    "shift_audio": 3,
                },
                "seed": seed,
            },
            "timing": dict(getattr(self._client, "last_timing", None) or {}),
        }
        result_data.update(facts)
        return ToolResult(
            success=True,
            data=result_data,
            artifacts=[str(p) for p in paths],
            cost_usd=0.0,
            duration_seconds=round(time.time() - started, 2),
            seed=seed,
            model=model_label,
        )

    # ------------------------------------------------------------------
    # Verification & Post-hooks
    # ------------------------------------------------------------------

    @staticmethod
    def _verify(
        facts: dict[str, Any],
        *,
        expected_geom: tuple[int, int] = GEOMETRY,
        expected_dur: float = DURATION_SEC,
    ) -> list[str]:
        problems: list[str] = []
        w = facts.get("video_width")
        h = facts.get("video_height")
        if (w, h) and (w, h) != expected_geom:
            problems.append(f"geometry {w}x{h} != {expected_geom[0]}x{expected_geom[1]}")
        duration = facts.get("duration_seconds")
        if duration is not None and abs(float(duration) - expected_dur) > 0.25:
            problems.append(f"duration {duration:.3f}s != expected {expected_dur:.3f}s")
        return problems

    @staticmethod
    def _mute_audio_tail_inplace(path: Path, mute_at_sec: float) -> bool:
        if not shutil.which("ffmpeg") or not path.is_file():
            return False
        fade_start = max(0.0, mute_at_sec - 0.08)
        af = (
            f"afade=t=out:st={fade_start:.3f}:d=0.08,"
            f"volume=enable='gte(t,{mute_at_sec:.3f})':volume=0"
        )
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=str(path.parent), delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(path),
                    "-c:v", "copy", "-af", af, "-c:a", "aac", "-b:a", "192k", str(tmp_path),
                ],
                capture_output=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                tmp_path.replace(path)
                return True
            tmp_path.unlink(missing_ok=True)
            return False
        except Exception:  # noqa: BLE001
            tmp_path.unlink(missing_ok=True)
            return False

    @staticmethod
    def _has_audio_stream(path: Path) -> bool:
        try:
            proc = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(path)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        except Exception:  # noqa: BLE001
            return False
        if proc.returncode != 0:
            return False
        try:
            probe = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return False
        return any(s.get("codec_type") == "audio" for s in probe.get("streams", []))
