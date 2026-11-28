"""Local SeedVR2 3B INT8 video super-resolution & refinement via ComfyUI.

Executes the bundled 1-step tiled SeedVR2 3B INT8 workflow
(`seedvr2-3b-int8-refinement.json`) with LAB color correction against a local
or DGX Spark ComfyUI instance:
- Accepts 24fps 16:9 or 9:16 source clips up to 30 seconds
- Targets `1536p` (`1536x864` / `864x1536`) or `2k` (`2048x1152` / `1152x2048`)
- Enforces strict upscale-only geometry (both dimensions > source) and exact
  output frame-count parity
- Losslessly remuxes all original audio streams without re-encoding (`-c:a copy`)
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from tools._comfyui.client import ComfyUIClient, ComfyUIError
from tools._comfyui.metadata import (
    BUNDLED_MODEL_STACKS,
    COMFYUI_SETUP_OFFER,
    workflow_hash,
)
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ResumeSupport,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

_WORKFLOW_PATH = (
    Path(__file__).resolve().parent.parent
    / "_comfyui"
    / "workflows"
    / "seedvr2-3b-int8-refinement.json"
)
_STACK_KEY = "seedvr2-3b-local"
_REQUIRED_NODES = (
    "LoadVideo",
    "GetVideoComponents",
    "ImageScale",
    "SeedVR2Preprocess",
    "UNETLoader",
    "VAELoader",
    "VAEEncodeTiled",
    "SeedVR2TemporalChunk",
    "SeedVR2Conditioning",
    "KSampler",
    "SeedVR2TemporalMerge",
    "VAEDecodeTiled",
    "SeedVR2PostProcessing",
    "CreateVideo",
    "SaveVideo",
)

TARGET_GEOMETRIES: dict[str, dict[str, tuple[int, int]]] = {
    "1536p": {"16:9": (1536, 864), "9:16": (864, 1536)},
    "2k": {"16:9": (2048, 1152), "9:16": (1152, 2048)},
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_video(path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed on {path}: {(proc.stderr or '').strip()}"
        )
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if v_stream is None:
        raise RuntimeError(f"No video stream in {path}")

    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    r_fps = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "24/1")
    num_s, _, den_s = r_fps.partition("/")
    fps = float(num_s) / float(den_s or 1) if float(den_s or 1) else 24.0
    dur = float(
        v_stream.get("duration")
        or (data.get("format") or {}).get("duration")
        or 0.0
    )
    nb_frames_raw = v_stream.get("nb_frames")
    frames = int(nb_frames_raw) if nb_frames_raw and str(nb_frames_raw).isdigit() else round(dur * fps)
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "duration_sec": dur,
        "frames": frames,
        "audio_count": len(a_streams),
    }


def _infer_aspect_bucket(width: int, height: int) -> str | None:
    if width <= 0 or height <= 0:
        return None
    ratio = width / float(height)
    if abs(ratio - (16.0 / 9.0)) <= 0.08:
        return "16:9"
    if abs(ratio - (9.0 / 16.0)) <= 0.06:
        return "9:16"
    return None


class SeedVR2LocalUpscale(BaseTool):
    """Local ComfyUI SeedVR2 3B INT8 video super-resolution (1536p / 2k)."""

    name = "seedvr2_local_upscale"
    version = "0.1.0"
    tier = ToolTier.ENHANCE
    capability = "enhancement"
    provider = "comfyui"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL_GPU
    execution_mode = ExecutionMode.ASYNC
    determinism = Determinism.SEEDED
    resume_support = ResumeSupport.FROM_CHECKPOINT
    cost_per_unit = 0.0
    cost_unit = "clip"

    setup_offer = COMFYUI_SETUP_OFFER
    dependencies = ["cmd:ffmpeg", "cmd:ffprobe"]
    agent_skills = ["comfyui", "ffmpeg"]

    capabilities = [
        "video_upscale",
        "video_refinement",
        "lossless_audio_preserve",
    ]
    best_for = [
        "upscaling 24fps H3 1024x576 or 576x1024 clips to 1536p or 2K (2048x1152 / 1152x2048)",
        "1-step SeedVR2 3B INT8 detail refinement with LAB color preservation and lossless audio remux",
    ]
    fallback = "upscale"
    fallback_tools = ["upscale", "minicut_upscale"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=4096,
        vram_mb=16384,
        disk_mb=1024,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "required": ["video_path"],
        "properties": {
            "video_path": {
                "type": "string",
                "description": "Local 24fps 16:9 or 9:16 source video (<=30s) to refine.",
            },
            "target": {
                "type": "string",
                "enum": ["1536p", "2k"],
                "default": "2k",
                "description": "'1536p' (1536x864 / 864x1536) or '2k' (2048x1152 / 1152x2048).",
            },
            "seed": {
                "type": "integer",
                "default": 17,
                "description": "Deterministic SeedVR2 sampler seed (production default 17).",
            },
            "output_path": {
                "type": "string",
                "description": "Destination MP4 path (never overwrites source video unless explicitly identical).",
            },
            "timeout_seconds": {
                "type": "integer",
                "default": 3600,
                "description": "Maximum ComfyUI execution wait time in seconds.",
            },
            "resume_prompt_id": {
                "type": "string",
                "description": "Resume polling an already-submitted ComfyUI prompt_id without resubmitting.",
            },
        },
    }

    def __init__(self, server_url: str | None = None) -> None:
        super().__init__()
        self._client = ComfyUIClient(server_url=server_url, capability="video")

    def _probe_stack(self) -> dict[str, Any]:
        stack = BUNDLED_MODEL_STACKS[_STACK_KEY]
        required_models = [m["name"] for m in stack]
        if not self._client.is_available():
            return {
                "reachable": False,
                "supervisor_reachable": self._client.supervisor_reachable(),
                "ready": False,
                "missing_models": required_models,
                "missing_nodes": list(_REQUIRED_NODES),
            }
        _, missing_models = self._client.check_models(required_models)
        _, missing_nodes = self._client.check_nodes(_REQUIRED_NODES)
        return {
            "reachable": True,
            "supervisor_reachable": self._client.supervisor_reachable(),
            "ready": not missing_models and not missing_nodes,
            "missing_models": missing_models,
            "missing_nodes": missing_nodes,
        }

    def get_status(self) -> ToolStatus:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            return ToolStatus.UNAVAILABLE
        probe = self._probe_stack()
        if probe.get("ready"):
            return ToolStatus.AVAILABLE
        if probe.get("reachable") or probe.get("supervisor_reachable"):
            return ToolStatus.DEGRADED
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 420.0

    def get_info(self) -> dict[str, Any]:
        info = super().get_info()
        info["server_url"] = self._client.server_url
        info["supervisor_url"] = self._client.supervisor_url
        info["model_stack"] = BUNDLED_MODEL_STACKS[_STACK_KEY]
        wf_dict = json.loads(_WORKFLOW_PATH.read_text(encoding="utf-8"))
        info["workflow_hash"] = workflow_hash(wf_dict)
        return info

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            vid_raw = inputs.get("video_path")
            if not vid_raw:
                return ToolResult(success=False, error="video_path is required.")
            src_path = Path(str(vid_raw)).expanduser().resolve()
            if not src_path.is_file():
                return ToolResult(
                    success=False, error=f"video_path does not exist: {src_path}"
                )

            target = str(inputs.get("target") or "2k").strip().lower()
            if target not in TARGET_GEOMETRIES:
                return ToolResult(
                    success=False,
                    error=f"Invalid target {target!r}; expected '1536p' or '2k'.",
                )

            src_meta = _probe_video(src_path)
            if src_meta["duration_sec"] > 30.5:
                return ToolResult(
                    success=False,
                    error=(
                        f"Source video exceeds SeedVR2 30s single-clip limit "
                        f"({src_meta['duration_sec']:.2f}s). Refine individual shots before stitching."
                    ),
                )
            if abs(src_meta["fps"] - 24.0) > 0.6:
                return ToolResult(
                    success=False,
                    error=f"SeedVR2 requires 24fps source video (got {src_meta['fps']:.3f} fps).",
                )
            aspect = _infer_aspect_bucket(src_meta["width"], src_meta["height"])
            if aspect is None:
                return ToolResult(
                    success=False,
                    error=(
                        f"SeedVR2 requires 16:9 or 9:16 source geometry "
                        f"(got {src_meta['width']}x{src_meta['height']})."
                    ),
                )

            target_w, target_h = TARGET_GEOMETRIES[target][aspect]
            if target_w <= src_meta["width"] or target_h <= src_meta["height"]:
                return ToolResult(
                    success=False,
                    error=(
                        f"Target {target} ({target_w}x{target_h}) must strictly exceed source "
                        f"dimensions ({src_meta['width']}x{src_meta['height']})."
                    ),
                )

            out_raw = inputs.get("output_path")
            out_path = (
                Path(str(out_raw)).expanduser().resolve()
                if out_raw
                else src_path.with_name(f"{src_path.stem}_seedvr2_{target}.mp4")
            )
            if out_path == src_path:
                return ToolResult(
                    success=False,
                    error="output_path must not overwrite source video_path.",
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)

            seed = int(inputs.get("seed", 17))
            timeout_sec = int(inputs.get("timeout_seconds", 3600))
            resume_id = inputs.get("resume_prompt_id")
            src_sha256 = _sha256_file(src_path)

            self._client.ensure_running()
            probe = self._probe_stack()
            if not probe.get("ready"):
                return ToolResult(
                    success=False,
                    error=(
                        f"ComfyUI SeedVR2 stack not ready at {self._client.server_url}: "
                        f"missing_models={probe.get('missing_models')}, "
                        f"missing_nodes={probe.get('missing_nodes')}"
                    ),
                )

            workflow = copy.deepcopy(
                json.loads(_WORKFLOW_PATH.read_text(encoding="utf-8"))
            )

            if not resume_id:
                uploaded_video_name = self._client.upload_video(src_path)
                workflow["load"]["inputs"]["file"] = uploaded_video_name
            workflow["resize"]["inputs"]["width"] = target_w
            workflow["resize"]["inputs"]["height"] = target_h
            workflow["sample"]["inputs"]["seed"] = seed
            workflow["audit"]["inputs"]["value"] = json.dumps(
                {
                    "source_sha256": src_sha256,
                    "target": target,
                    "target_size": f"{target_w}x{target_h}",
                    "seed": seed,
                },
                sort_keys=True,
            )
            wf_hash = workflow_hash(workflow)

            with tempfile.TemporaryDirectory(prefix="seedvr2_out_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                raw_dest = tmp_root / "seedvr2_raw.mp4"
                artifacts = self._client.generate(
                    workflow,
                    output_node="save",
                    dest=raw_dest,
                    timeout=timeout_sec,
                    resume_prompt_id=resume_id,
                )
                if not artifacts:
                    return ToolResult(
                        success=False,
                        error="SeedVR2 ComfyUI workflow completed without returning a video artifact.",
                    )
                raw_upscaled = Path(artifacts[0])
                up_meta = _probe_video(raw_upscaled)
                if (up_meta["width"], up_meta["height"]) != (target_w, target_h):
                    return ToolResult(
                        success=False,
                        error=(
                            f"SeedVR2 output dimensions {up_meta['width']}x{up_meta['height']} "
                            f"do not match requested {target_w}x{target_h}."
                        ),
                    )
                if abs(up_meta["frames"] - src_meta["frames"]) > 1:
                    return ToolResult(
                        success=False,
                        error=(
                            f"SeedVR2 output frame count ({up_meta['frames']}) diverged from "
                            f"source frame count ({src_meta['frames']})."
                        ),
                    )

                if src_meta["audio_count"] > 0:
                    mux_proc = subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            str(raw_upscaled),
                            "-i",
                            str(src_path),
                            "-map",
                            "0:v:0",
                            "-map",
                            "1:a",
                            "-c:v",
                            "copy",
                            "-c:a",
                            "copy",
                            str(out_path),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if mux_proc.returncode != 0 or not out_path.is_file():
                        detail = (mux_proc.stderr or mux_proc.stdout or "").strip()
                        return ToolResult(
                            success=False,
                            error=f"Lossless audio remux failed after SeedVR2 upscale: {detail}",
                        )
                else:
                    shutil.copyfile(raw_upscaled, out_path)

            final_meta = _probe_video(out_path)
            return ToolResult(
                success=True,
                data={
                    "output_path": str(out_path),
                    "output_sha256": _sha256_file(out_path),
                    "source_path": str(src_path),
                    "source_sha256": src_sha256,
                    "target": target,
                    "aspect_ratio": aspect,
                    "width": final_meta["width"],
                    "height": final_meta["height"],
                    "frames": final_meta["frames"],
                    "fps": round(final_meta["fps"], 3),
                    "audio_streams_preserved": final_meta["audio_count"],
                    "workflow_hash": wf_hash,
                    "timing": self._client.last_timing,
                    "review_boundary": (
                        "Resolution refinement and lossless audio remux verified; "
                        "does not substitute for subjective visual quality review."
                    ),
                },
                artifacts=[str(out_path)],
                cost_usd=0.0,
                duration_seconds=round(time.monotonic() - t0, 3),
                seed=seed,
                model="SeedVR2-3B-INT8",
            )
        except ComfyUIError as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                data={"prompt_id": exc.prompt_id} if exc.prompt_id else {},
                duration_seconds=round(time.monotonic() - t0, 3),
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )
