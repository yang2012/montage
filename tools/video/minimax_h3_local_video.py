"""MiniMax H3 reference-to-video with native audio, on local open weights.

A dedicated local path for the H3 <b>ref2va</b> graph: one reference still in,
209 frames of 1024x576 / 24fps video with the model's own audio track out.

Why a tool of its own instead of ``comfyui_video`` with ``workflow_json``:
the generic custom-workflow path deliberately does **not** inject prompts,
seeds, or reference images, and it cannot upload a local file for a
``LoadImage`` node. This recipe needs all three, and it has fixed geometry and
frame count that must be enforced rather than guessed.

Recipe facts (properties of the bundled graph, not knobs):

===========================  ============================================
Geometry                     1024x576
Frames                       209 (= 8.708s at 24fps)
Sampling                     4 steps, Ref2VA turbo LoRA, sigma shift
Reference                    exactly one image, referenced as ``<Picture 1>``
Audio                        native, generated with the picture
===========================  ============================================

Unsupported geometry or frame counts raise instead of being coerced: a silent
resample here yields a file that looks plausible and is wrong.
"""

from __future__ import annotations

import json
import shutil
import subprocess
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
from tools.video._shared import probe_output

_WORKFLOWS = Path(__file__).resolve().parent.parent / "_comfyui" / "workflows"
_BUNDLED = _WORKFLOWS / "minimax-h3-ref2va-209.json"
_STACK_KEY = "minimax-h3-ref2va-local"

GEOMETRY = (1024, 576)
FRAMES = 209
FPS = 24
DURATION_SEC = FRAMES / FPS  # 8.708333...

# Node ids in the bundled graph. Custom API-format exports of the same H3
# ref2va graph may use plain numeric ids instead of ``r2_*``, so _resolve_nodes
# falls back to class_type lookup when workflow_path is supplied.
_NODE_PROMPT = "r2_8"
_NODE_SEED = "r2_12"
_NODE_IMAGE = "r2_18"
_OUTPUT_NODE = "r2_17"  # SaveVideo

_REQUIRED_MODELS = [item["name"] for item in BUNDLED_MODEL_STACKS[_STACK_KEY]]
_REQUIRED_NODES = (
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
    version = "0.1.1"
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
        "Point COMFYUI_SERVER_URL (or COMFYUI_VIDEO_SERVER_URL) at a ComfyUI "
        "instance with the MiniMax H3 ref2va open weights, then confirm the "
        "model stack listed by this tool. Missing files report their destination "
        "hint and download URL. "
        f"Setup details: {COMFYUI_SETUP_OFFER['env_var']}."
    )
    agent_skills = ["comfyui", "minimax-h3"]

    capabilities = ["image_to_video", "reference_to_video", "native_audio", "local_generation"]
    supports = {
        "image_to_video": True,
        "reference_to_video": True,
        "reference_image": True,
        "native_audio": True,
        "seed": True,
        "offline": True,
        "local_gpu": True,
        "text_to_video": False,
        "fixed_geometry": f"{GEOMETRY[0]}x{GEOMETRY[1]}",
        "fixed_frames": FRAMES,
        "fps": FPS,
        "custom_output_node": False,
    }
    fallback = "minimax_video"
    fallback_tools = ["minimax_video", "minimax_fal_video", "comfyui_video", "gemini_omni_video"]
    best_for = [
        "Cinematic shots that need real generated motion plus diegetic audio",
        "Filling a motion-required beat when no source footage exists",
        "Zero-cost iteration on a local GPU instead of paying per clip",
    ]
    not_good_for = [
        "Text-to-video without a reference still (generate a still first)",
        "Any duration other than 8.708s per shot (cut the 209 frames instead)",
        "Vertical or square deliverables — this recipe is fixed at 1024x576",
        "On-screen dialogue or lip-sync — this graph has no audio reference input",
    ]
    provider_matrix = {
        "ref2va-209-1024x576": {
            "tool": "minimax_h3_local_video",
            "workflow": _BUNDLED.name,
            "geometry": "1024x576",
            "frames": FRAMES,
            "fps": FPS,
            "native_audio": True,
            "mode": "local_gpu",
            "model_stack": _STACK_KEY,
        }
    }

    input_schema = {
        "type": "object",
        "required": ["prompt"],
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Motion and audio description for the shot. Reference the image as "
                    "<Picture 1>; it is prepended when absent and the augmentation is "
                    "reported in data.prompt_augmented. Describe what changes over the "
                    "8.7s and name the diegetic audio, because H3 generates sound with "
                    "the picture."
                ),
            },
            "operation": {
                "type": "string",
                "enum": ["image_to_video", "reference_to_video"],
                "default": "reference_to_video",
            },
            "reference_image_path": {
                "type": "string",
                "description": "Local still used as the appearance reference (uploaded to ComfyUI)",
            },
            "reference_image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Single-item alias accepted from video_selector reference_to_video calls",
            },
            "aspect_ratio": {
                "type": "string",
                "default": "16:9",
                "description": "Must be '16:9' (the bundled recipe is fixed at 1024x576).",
            },
            "duration": {
                "type": ["number", "string"],
                "description": "Optional duration check; anything outside ~8.7s raises instead of resampling.",
            },
            "output_path": {"type": "string", "description": "Destination MP4 path"},
            "seed": {
                "type": "integer",
                "description": "Noise seed. Omitted → a random seed is drawn and returned.",
            },
            "width": {"type": "integer", "default": 1024},
            "height": {"type": "integer", "default": 576},
            "length": {"type": "integer", "default": FRAMES},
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
            "width": {"type": "integer"},
            "height": {"type": "integer"},
            "num_frames": {"type": "integer"},
            "fps": {"type": "number"},
            "duration_seconds": {"type": "number"},
            "native_audio": {"type": "boolean"},
            "seed": {"type": "integer"},
            "model": {"type": "string"},
            "workflow_provenance": {"type": "object"},
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=4, ram_mb=32768, vram_mb=24000, disk_mb=4096, network_required=False
    )
    retry_policy = RetryPolicy(max_retries=0)
    idempotency_key_fields = [
        "prompt", "reference_image_path", "seed", "width", "height", "length",
        "ensure_picture_token", "workflow_path",
    ]
    side_effects = ["writes an MP4 to output_path", "runs GPU work on the ComfyUI host"]
    user_visible_verification = [
        "Play the clip: confirm the motion follows the prompt and the audio belongs to the scene",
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
            return ToolStatus.UNAVAILABLE
        _, missing_models = self._client.check_models(_REQUIRED_MODELS)
        if missing_models:
            return ToolStatus.DEGRADED
        _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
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
        return info

    def check_dependencies(self) -> None:
        if not shutil.which("ffprobe"):
            raise RuntimeError("ffprobe is required to verify generated video")
        if not self._client.is_available():
            raise RuntimeError(self._client.unavailable_reason())

    def missing_models(self) -> dict[str, Any]:
        """Structured setup payload for absent H3 weights."""
        _, missing = self._client.check_models(_REQUIRED_MODELS)
        return missing_models_payload(
            missing,
            workflow_key=_STACK_KEY,
            workflow_name=_BUNDLED.name,
            operation="reference_to_video",
        )

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        # Measured ~197s for 209 frames on a GB10 box; leave room for a cold load.
        return 240.0

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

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

        # Recipe is fixed; refuse rather than coerce, including selector-level hints.
        aspect_ratio = inputs.get("aspect_ratio")
        if aspect_ratio is not None and str(aspect_ratio) != "16:9":
            return ToolResult(
                success=False,
                error=(
                    f"the bundled H3 ref2va recipe is fixed at 16:9 "
                    f"({GEOMETRY[0]}x{GEOMETRY[1]}); got aspect_ratio={aspect_ratio!r}. "
                    "Crop in edit or explicitly select a cloud provider for non-16:9."
                ),
            )

        raw_duration = inputs.get("duration")
        if raw_duration is not None and str(raw_duration).strip() != "":
            try:
                dur_val = float(raw_duration)
            except (TypeError, ValueError):
                return ToolResult(success=False, error=f"invalid duration: {raw_duration!r}")
            if abs(dur_val - DURATION_SEC) > 0.5:
                return ToolResult(
                    success=False,
                    error=(
                        f"the bundled H3 ref2va recipe is fixed at {FRAMES} frames "
                        f"({DURATION_SEC:.3f}s); got duration={raw_duration!r}. "
                        "Omit duration to shoot 209 frames and trim in the edit stage."
                    ),
                )

        width = int(inputs.get("width", GEOMETRY[0]))
        height = int(inputs.get("height", GEOMETRY[1]))
        length = int(inputs.get("length", FRAMES))
        if (width, height) != GEOMETRY:
            return ToolResult(
                success=False,
                error=(
                    f"the bundled H3 ref2va recipe is fixed at "
                    f"{GEOMETRY[0]}x{GEOMETRY[1]}; got {width}x{height}. "
                    "Crop in edit instead of regenerating at another geometry."
                ),
            )
        if length != FRAMES:
            return ToolResult(
                success=False,
                error=(
                    f"the bundled H3 ref2va recipe is fixed at {FRAMES} frames "
                    f"({DURATION_SEC:.3f}s); got {length}. Trim frames in the edit stage."
                ),
            )

        reference = inputs.get("reference_image_path")
        ref_list = inputs.get("reference_image_paths")
        if not reference and isinstance(ref_list, list):
            if len(ref_list) > 1:
                return ToolResult(
                    success=False,
                    error=(
                        f"the bundled H3 ref2va recipe accepts exactly 1 reference image; "
                        f"got {len(ref_list)} in reference_image_paths."
                    ),
                )
            if len(ref_list) == 1:
                reference = ref_list[0]

        ref_path: Path | None = None
        if not resume_id:
            if not reference:
                return ToolResult(
                    success=False,
                    error=(
                        "reference_image_path is required — the ref2va graph conditions on one "
                        "still. Generate one with minimax_h3_local_image (or image_selector) first."
                    ),
                )
            ref_path = Path(str(reference))
            if not ref_path.is_file():
                return ToolResult(success=False, error=f"reference image not found: {ref_path}")
        elif reference:
            ref_path = Path(str(reference))

        if not self._client.is_available():
            return ToolResult(
                success=False,
                error=self._client.unavailable_reason(),
                data={"setup_offer": COMFYUI_SETUP_OFFER},
            )

        if not resume_id:
            _, missing = self._client.check_models(_REQUIRED_MODELS)
            if missing:
                payload = self.missing_models()
                return ToolResult(
                    success=False,
                    data=payload,
                    error=(
                        "ComfyUI is running but the H3 ref2va weights are missing: "
                        f"{', '.join(missing)}. See data.missing_models for destinations."
                    ),
                )
            _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
            if missing_nodes:
                return ToolResult(
                    success=False,
                    data={"missing_nodes": missing_nodes, "setup_offer": COMFYUI_SETUP_OFFER},
                    error=(
                        "ComfyUI is running but missing required MiniMax H3 nodes: "
                        f"{', '.join(missing_nodes)}. Update ComfyUI to a build with MiniMax H3 support."
                    ),
                )

        seed = inputs.get("seed")
        if seed is None:
            seed = ComfyUIClient.random_seed()
        seed = int(seed)

        output_path = Path(inputs.get("output_path") or f"h3_local_video_{seed}.mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        final_prompt = prompt
        augmented = False
        if final_prompt and inputs.get("ensure_picture_token", True) and "<Picture" not in final_prompt:
            final_prompt = f"<Picture 1> {final_prompt}"
            augmented = True

        workflow_path = inputs.get("workflow_path")
        workflow_file = Path(str(workflow_path)) if workflow_path else _BUNDLED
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
            else:
                node_prompt = self._find_node_by_class(template, _NODE_PROMPT, "MiniMaxH3ReferenceToVideo")
                node_seed = self._find_node_by_class(template, _NODE_SEED, "RandomNoise")
                node_image = self._find_node_by_class(template, _NODE_IMAGE, "LoadImage")
                missing_slots = [
                    label
                    for label, nid in (
                        ("MiniMaxH3ReferenceToVideo", node_prompt),
                        ("RandomNoise", node_seed),
                        ("LoadImage", node_image),
                    )
                    if not nid
                ]
                if missing_slots:
                    return ToolResult(
                        success=False,
                        error=(
                            f"workflow {workflow_file.name} does not expose a unique "
                            f"{', '.join(missing_slots)} node to inject prompt/seed/reference image."
                        ),
                    )
                assert ref_path is not None
                assert node_prompt and node_seed and node_image
                image_name = self._client.upload_image(ref_path, ref_path.name)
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
                        node_image: {"image": image_name},
                    },
                )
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

        facts = probe_output(paths[0])
        problems = self._verify(facts)
        if problems:
            return ToolResult(
                success=False,
                error="generated file does not match the recipe: " + "; ".join(problems),
                data=facts,
                artifacts=[str(p) for p in paths],
            )

        stack = model_stack(_STACK_KEY, inputs)
        result_data: dict[str, Any] = {
            "provider": "comfyui",
            "model": "MiniMax H3 ref2va (local open weights, INT8 + 4-step turbo LoRA)",
            "prompt": final_prompt,
            "prompt_augmented": augmented,
            "operation": "reference_to_video",
            "output": str(paths[0]),
            "format": "mp4",
            "width": facts.get("video_width", width),
            "height": facts.get("video_height", height),
            "num_frames": FRAMES,
            "seed": seed,
            "fps": FPS,
            "duration_seconds": round(float(facts.get("duration_seconds", DURATION_SEC)), 4),
            "native_audio": self._has_audio_stream(paths[0]),
            "reference_image": str(ref_path) if ref_path else None,
            "workflow_provenance": {
                "workflow": workflow_file.name,
                "workflow_hash": workflow_hash(workflow),
                "output_node": output_node,
                "model_stack": stack,
                "sampling": {"steps": 4, "lora": "ref2v_turbo_4step_v0.1", "shift_video": 12, "shift_audio": 3},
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
            model=result_data["model"],
        )

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    @staticmethod
    def _verify(facts: dict[str, Any]) -> list[str]:
        problems: list[str] = []
        w = facts.get("video_width")
        h = facts.get("video_height")
        if (w, h) and (w, h) != GEOMETRY:
            problems.append(f"geometry {w}x{h} != {GEOMETRY[0]}x{GEOMETRY[1]}")
        duration = facts.get("duration_seconds")
        if duration is not None and abs(float(duration) - DURATION_SEC) > 0.2:
            problems.append(f"duration {duration:.3f}s != expected {DURATION_SEC:.3f}s")
        return problems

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
