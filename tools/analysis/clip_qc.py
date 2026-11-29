"""Batch shot-level quality control, contact sheets, and 540p rough-cut preview.

Runs before the human assets gate so motion defects (intra-clip hard cuts,
cloned subjects, premature tail black) and H3 native-audio contamination
(invented babble on TTS-overridden shots) are surfaced automatically instead of
slipping past static thumbnail inspection.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from tools.analysis.media_diagnose import MediaDiagnose
from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

_REROLL_CODES = frozenset({"intra_clip_hard_cut", "premature_tail_black"})
_THUMB_W = 320
_THUMB_H = 180
_HEADER_H = 34
_PAD = 8


def _extract_frame(video_path: Path, timestamp: float, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{max(0.0, timestamp):.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and dest.is_file()


def _mean_luma(image_path: Path) -> float | None:
    if not image_path.is_file():
        return None
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    return round(float(arr.mean()), 2) if arr.size else None


def _has_audio_stream(video_path: Path) -> bool:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and bool((proc.stdout or "").strip())


def _escape_drawtext(text: str) -> str:
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
    )


class ClipQC(BaseTool):
    """Batch clip QC: 3-point frame extraction, contact sheets, and 540p rough cut."""

    name = "clip_qc"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "analysis"
    provider = "ffmpeg"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg", "cmd:ffprobe", "python:PIL", "python:numpy"]
    agent_skills = ["ffmpeg"]

    capabilities = [
        "batch_clip_qc",
        "start_mid_end_contact_sheet",
        "rough_cut_preview",
    ]
    best_for = [
        "pre-assets-gate screening of generated video shots (cuts, tail black, H3 speech leaks)",
        "generating start/mid/end contact sheets and a 540p motion rough-cut preview",
    ]
    fallback = "media_diagnose"
    fallback_tools = ["media_diagnose", "frame_sampler"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=1024,
        vram_mb=0,
        disk_mb=256,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "required": ["output_dir"],
        "properties": {
            "clips": {
                "type": "array",
                "description": (
                    "Ordered list of clip paths or objects {path, scene_id?, "
                    "expect_no_dialogue?, prompt?}."
                ),
            },
            "clips_dir": {
                "type": "string",
                "description": "Directory to scan with glob_pattern when clips is omitted.",
            },
            "glob_pattern": {
                "type": "string",
                "default": "*.mp4",
                "description": "Glob pattern used when scanning clips_dir.",
            },
            "output_dir": {
                "type": "string",
                "description": "Destination directory for qc_report.json, frames, sheets, and rough_cut_preview.mp4.",
            },
            "expect_no_dialogue": {
                "type": "boolean",
                "default": False,
                "description": "Default flag to screen clips for unintended native speech.",
            },
            "check_h3_audio_edges": {
                "type": "boolean",
                "default": True,
                "description": "Inspect H3 leading silence and trailing hard-cut edges.",
            },
            "scene_cut_threshold": {
                "type": "number",
                "minimum": 5.0,
                "maximum": 60.0,
                "default": 14.0,
                "description": "FFmpeg scdet threshold for unintended intra-clip hard cuts.",
            },
            "build_contact_sheet": {
                "type": "boolean",
                "default": True,
                "description": "Render paginated start/mid/end PNG contact sheets.",
            },
            "build_rough_cut": {
                "type": "boolean",
                "default": True,
                "description": "Render concatenated 540p rough_cut_preview.mp4 for motion review.",
            },
            "audio_path": {
                "type": "string",
                "description": "Optional external rough audio track to mux under rough_cut_preview.mp4.",
            },
            "burn_scene_labels": {
                "type": "boolean",
                "default": True,
                "description": "Burn subtle scene_id label onto rough_cut_preview.mp4 clips when supported.",
            },
            "clips_per_sheet": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "default": 8,
                "description": "Maximum clip rows per contact sheet PNG.",
            },
        },
    }

    def get_status(self) -> ToolStatus:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    @staticmethod
    def _resolve_clips(inputs: dict[str, Any]) -> list[dict[str, Any]]:
        raw_clips = inputs.get("clips")
        resolved: list[dict[str, Any]] = []
        if isinstance(raw_clips, list) and raw_clips:
            for idx, item in enumerate(raw_clips, start=1):
                if isinstance(item, str):
                    p = Path(item).expanduser().resolve()
                    resolved.append({"path": p, "scene_id": p.stem or f"clip_{idx:02d}"})
                elif isinstance(item, dict) and item.get("path"):
                    p = Path(str(item["path"])).expanduser().resolve()
                    entry = dict(item)
                    entry["path"] = p
                    entry["scene_id"] = str(item.get("scene_id") or p.stem or f"clip_{idx:02d}")
                    resolved.append(entry)
            return resolved

        clips_dir = inputs.get("clips_dir")
        if clips_dir:
            base = Path(str(clips_dir)).expanduser().resolve()
            pattern = str(inputs.get("glob_pattern") or "*.mp4")
            if base.is_dir():
                for p in sorted(base.glob(pattern)):
                    if p.is_file():
                        resolved.append({"path": p, "scene_id": p.stem})
        return resolved

    @staticmethod
    def _build_contact_sheets(
        clip_records: list[dict[str, Any]],
        output_dir: Path,
        clips_per_sheet: int,
    ) -> list[str]:
        if not clip_records:
            return []
        sheet_paths: list[str] = []
        cols = 3
        sheet_w = _PAD + cols * (_THUMB_W + _PAD)
        row_h = _HEADER_H + _THUMB_H + _PAD

        badge_colors = {
            "pass": (34, 139, 78),
            "warn": (196, 132, 22),
            "reroll": (192, 48, 48),
        }

        for page_idx in range(0, len(clip_records), clips_per_sheet):
            chunk = clip_records[page_idx : page_idx + clips_per_sheet]
            sheet_h = _PAD + len(chunk) * row_h
            canvas = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 20))
            draw = ImageDraw.Draw(canvas)

            for r_idx, rec in enumerate(chunk):
                y0 = _PAD + r_idx * row_h
                rec_status = rec.get("recommendation", "pass")
                codes = [f["code"] for f in rec.get("findings", [])]
                codes_text = ", ".join(codes[:3]) if codes else "ok"
                dur = rec.get("duration_sec") or 0.0

                draw.rectangle(
                    [_PAD, y0, sheet_w - _PAD, y0 + _HEADER_H - 4],
                    fill=(26, 30, 38),
                )
                pill_color = badge_colors.get(rec_status, (90, 96, 110))
                draw.rectangle(
                    [_PAD + 6, y0 + 5, _PAD + 78, y0 + _HEADER_H - 9],
                    fill=pill_color,
                )
                draw.text((_PAD + 14, y0 + 8), rec_status.upper(), fill=(255, 255, 255))
                label = f"{rec['scene_id']}  |  {dur:.2f}s  |  {codes_text}"
                draw.text((_PAD + 90, y0 + 8), label[:110], fill=(228, 232, 240))

                frame_map = rec.get("frames") or {}
                for c_idx, pos in enumerate(("start", "mid", "end")):
                    x0 = _PAD + c_idx * (_THUMB_W + _PAD)
                    fy = y0 + _HEADER_H
                    fpath = frame_map.get(pos)
                    if fpath and Path(fpath).is_file():
                        with Image.open(fpath) as thumb_img:
                            thumb = thumb_img.convert("RGB").resize(
                                (_THUMB_W, _THUMB_H), Image.Resampling.BILINEAR
                            )
                            canvas.paste(thumb, (x0, fy))
                    else:
                        draw.rectangle(
                            [x0, fy, x0 + _THUMB_W, fy + _THUMB_H],
                            fill=(32, 34, 40),
                        )
                    draw.rectangle([x0 + 4, fy + 4, x0 + 54, fy + 20], fill=(0, 0, 0))
                    draw.text((x0 + 8, fy + 6), pos.upper(), fill=(220, 224, 230))

            sheet_num = (page_idx // clips_per_sheet) + 1
            out_path = output_dir / f"qc_contact_sheet_{sheet_num}.png"
            canvas.save(out_path, format="PNG")
            sheet_paths.append(str(out_path))

        return sheet_paths

    @staticmethod
    def _build_rough_cut(
        clip_records: list[dict[str, Any]],
        output_dir: Path,
        *,
        burn_scene_labels: bool,
        audio_path: Path | None,
    ) -> str | None:
        valid_clips = [c for c in clip_records if Path(c["path"]).is_file()]
        if not valid_clips:
            return None

        rough_path = output_dir / "rough_cut_preview.mp4"
        with tempfile.TemporaryDirectory(prefix="clip_qc_rough_") as tmp:
            tmp_dir = Path(tmp)
            seg_paths: list[Path] = []

            for idx, rec in enumerate(valid_clips):
                src = Path(rec["path"])
                seg = tmp_dir / f"seg_{idx:03d}.mp4"
                dur = max(0.2, float(rec.get("duration_sec") or 1.0))
                has_audio = _has_audio_stream(src)
                base_vf = (
                    "scale=960:540:force_original_aspect_ratio=decrease,"
                    "pad=960:540:(ow-iw)/2:(oh-ih)/2,fps=24,format=yuv420p"
                )
                label_vf = base_vf
                if burn_scene_labels:
                    escaped = _escape_drawtext(str(rec["scene_id"]))
                    label_vf = (
                        f"{base_vf},drawtext=text='{escaped}':"
                        "x=16:y=16:fontsize=22:fontcolor=white:"
                        "box=1:boxcolor=black@0.55:boxborderw=6"
                    )

                def _encode_seg(vf_str: str) -> subprocess.CompletedProcess:
                    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
                    if not has_audio:
                        cmd.extend(
                            [
                                "-f",
                                "lavfi",
                                "-t",
                                f"{dur:.3f}",
                                "-i",
                                "anullsrc=r=48000:cl=stereo",
                            ]
                        )
                    cmd.extend(["-vf", vf_str])
                    if not has_audio:
                        cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-shortest"])
                    else:
                        cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
                    cmd.extend(
                        [
                            "-c:v",
                            "libx264",
                            "-preset",
                            "ultrafast",
                            "-crf",
                            "28",
                            "-c:a",
                            "aac",
                            "-ar",
                            "48000",
                            "-ac",
                            "2",
                            str(seg),
                        ]
                    )
                    return subprocess.run(cmd, capture_output=True, text=True, check=False)

                proc = _encode_seg(label_vf)
                if proc.returncode != 0 and burn_scene_labels:
                    proc = _encode_seg(base_vf)
                if proc.returncode != 0 or not seg.is_file():
                    raise RuntimeError(
                        f"Failed normalizing rough-cut segment for {src}: {proc.stderr.strip()}"
                    )
                seg_paths.append(seg)

            concat_file = tmp_dir / "concat.txt"
            concat_file.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p in seg_paths),
                encoding="utf-8",
            )
            concat_out = tmp_dir / "concat_video.mp4" if audio_path else rough_path
            c_proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_file),
                    "-c",
                    "copy",
                    str(concat_out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if c_proc.returncode != 0:
                raise RuntimeError(f"Rough-cut concat failed: {c_proc.stderr.strip()}")

            if audio_path is not None and audio_path.is_file():
                m_proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(concat_out),
                        "-i",
                        str(audio_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        "-shortest",
                        str(rough_path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if m_proc.returncode != 0:
                    raise RuntimeError(f"Rough-cut audio mux failed: {m_proc.stderr.strip()}")

        return str(rough_path) if rough_path.is_file() else None

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            raw_out = inputs.get("output_dir")
            if not raw_out:
                return ToolResult(success=False, error="output_dir is required.")
            output_dir = Path(str(raw_out)).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)

            clip_specs = self._resolve_clips(inputs)
            if not clip_specs:
                return ToolResult(
                    success=False,
                    error="No input clips found; pass non-empty clips[] or clips_dir.",
                )

            default_no_dialogue = bool(inputs.get("expect_no_dialogue", False))
            check_h3_edges = bool(inputs.get("check_h3_audio_edges", True))
            scene_cut_threshold = float(inputs.get("scene_cut_threshold", 14.0))
            build_contact_sheet = bool(inputs.get("build_contact_sheet", True))
            build_rough_cut = bool(inputs.get("build_rough_cut", True))
            burn_scene_labels = bool(inputs.get("burn_scene_labels", True))
            clips_per_sheet = max(1, int(inputs.get("clips_per_sheet", 8)))
            raw_audio = inputs.get("audio_path")
            audio_path = Path(str(raw_audio)).expanduser().resolve() if raw_audio else None

            diagnoser = MediaDiagnose()
            frames_dir = output_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)

            clip_records: list[dict[str, Any]] = []
            artifacts: list[str] = []

            for spec in clip_specs:
                clip_path = Path(spec["path"])
                scene_id = str(spec["scene_id"])
                expect_no_dlg = bool(spec.get("expect_no_dialogue", default_no_dialogue))

                if not clip_path.is_file():
                    clip_records.append(
                        {
                            "scene_id": scene_id,
                            "path": str(clip_path),
                            "exists": False,
                            "duration_sec": 0.0,
                            "frames": {},
                            "findings": [
                                {
                                    "code": "missing_clip_file",
                                    "severity": "FAIL",
                                    "message": f"Clip file does not exist: {clip_path}",
                                }
                            ],
                            "recommendation": "reroll",
                            "needs_audio_mute": False,
                        }
                    )
                    continue

                diag_res = diagnoser.execute(
                    {
                        "input_path": str(clip_path),
                        "expect_no_dialogue": expect_no_dlg,
                        "check_h3_audio_edges": check_h3_edges,
                        "scene_cut_threshold": scene_cut_threshold,
                    }
                )
                if not diag_res.success:
                    clip_records.append(
                        {
                            "scene_id": scene_id,
                            "path": str(clip_path),
                            "exists": True,
                            "duration_sec": 0.0,
                            "frames": {},
                            "findings": [
                                {
                                    "code": "diagnose_failed",
                                    "severity": "FAIL",
                                    "message": diag_res.error or "media_diagnose failed",
                                }
                            ],
                            "recommendation": "reroll",
                            "needs_audio_mute": False,
                        }
                    )
                    continue

                diag_data = diag_res.data or {}
                metrics = diag_data.get("metrics") or {}
                findings = list(diag_data.get("findings") or [])
                dur = float(metrics.get("duration_sec") or 0.0)

                timestamps = {
                    "start": min(0.15, dur * 0.05) if dur > 0 else 0.0,
                    "mid": dur * 0.5 if dur > 0 else 0.0,
                    "end": max(0.0, dur - 0.12) if dur > 0.2 else 0.0,
                }
                frame_paths: dict[str, str] = {}
                frame_luma: dict[str, float | None] = {}
                for pos, ts in timestamps.items():
                    fp = frames_dir / f"{scene_id}_{pos}.png"
                    if _extract_frame(clip_path, ts, fp):
                        frame_paths[pos] = str(fp)
                        frame_luma[pos] = _mean_luma(fp)
                        artifacts.append(str(fp))

                mid_luma = frame_luma.get("mid")
                end_luma = frame_luma.get("end")
                has_tail_black = any(f.get("code") == "premature_tail_black" for f in findings)
                if (
                    not has_tail_black
                    and dur >= 1.5
                    and end_luma is not None
                    and mid_luma is not None
                    and end_luma < 12.0
                    and mid_luma >= 25.0
                ):
                    findings.append(
                        {
                            "code": "premature_tail_black",
                            "severity": "WARN",
                            "message": (
                                f"Tail frame luma dropped to {end_luma:.1f} vs mid {mid_luma:.1f}; "
                                "possible premature fade to black."
                            ),
                        }
                    )

                severities = {f.get("severity") for f in findings}
                codes = {f.get("code") for f in findings}
                if "FAIL" in severities or bool(codes & _REROLL_CODES):
                    recommendation = "reroll"
                elif "WARN" in severities:
                    recommendation = "warn"
                else:
                    recommendation = "pass"

                clip_records.append(
                    {
                        "scene_id": scene_id,
                        "path": str(clip_path),
                        "exists": True,
                        "duration_sec": dur,
                        "resolution": f"{metrics.get('width', 0)}x{metrics.get('height', 0)}",
                        "fps": metrics.get("fps"),
                        "frames": frame_paths,
                        "frame_luma": frame_luma,
                        "findings": findings,
                        "recommendation": recommendation,
                        "needs_audio_mute": "possible_invented_speech" in codes,
                    }
                )

            contact_sheets: list[str] = []
            if build_contact_sheet:
                contact_sheets = self._build_contact_sheets(
                    clip_records, output_dir, clips_per_sheet
                )
                artifacts.extend(contact_sheets)

            rough_cut_path: str | None = None
            if build_rough_cut:
                rough_cut_path = self._build_rough_cut(
                    clip_records,
                    output_dir,
                    burn_scene_labels=burn_scene_labels,
                    audio_path=audio_path,
                )
                if rough_cut_path:
                    artifacts.append(rough_cut_path)

            pass_count = sum(1 for c in clip_records if c["recommendation"] == "pass")
            warn_count = sum(1 for c in clip_records if c["recommendation"] == "warn")
            reroll_count = sum(1 for c in clip_records if c["recommendation"] == "reroll")

            report = {
                "output_dir": str(output_dir),
                "summary": {
                    "total_clips": len(clip_records),
                    "pass_count": pass_count,
                    "warn_count": warn_count,
                    "reroll_count": reroll_count,
                    "clips_needing_reroll": [
                        c["scene_id"] for c in clip_records if c["recommendation"] == "reroll"
                    ],
                    "clips_needing_audio_mute": [
                        c["scene_id"] for c in clip_records if c["needs_audio_mute"]
                    ],
                },
                "clips": clip_records,
                "contact_sheets": contact_sheets,
                "rough_cut_path": rough_cut_path,
            }

            report_path = output_dir / "qc_report.json"
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            artifacts.append(str(report_path))
            report["report_path"] = str(report_path)

            return ToolResult(
                success=True,
                data=report,
                artifacts=artifacts,
                cost_usd=0.0,
                duration_seconds=round(time.monotonic() - t0, 3),
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )
