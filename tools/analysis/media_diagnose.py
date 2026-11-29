"""Deterministic local media technical probe and H3 defect diagnosis.

Ports drama's `eval_probe` + `eval_diagnose` + `check_h3_audio_edges` into a
single zero-cost, in-memory FFmpeg/NumPy/Pillow OpenMontage tool:
- Video: stream geometry, black/freeze intervals, luma clipping, 3x3 tile
  sharpness (localized region blur), duplicate-frame freezes, intra-clip hard
  cuts, audio clipping/RMS, H3 head-silence / tail hard-cut edges, and optional
  speech-band energy detection (`expect_no_dialogue=True`) to catch invented
  H3 babble.
- Image: dimensions, luma percentiles/clipping, 3x3 tile sharpness.
- Audio: peak/RMS dBFS, clipping, silence ratio, H3 head/tail edges, speech-band
  ratio.

Technical pass/warn/fail findings surface objective signal defects; they never
replace semantic, character-identity, or human creative review.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

_BLACK_RE = re.compile(
    r"black_start:(?P<start>[0-9.]+)\s+black_end:(?P<end>[0-9.]+)\s+black_duration:(?P<dur>[0-9.]+)"
)
_FREEZE_START_RE = re.compile(r"freeze_start:\s*(?P<start>[0-9.]+)")
_FREEZE_END_RE = re.compile(
    r"freeze_end:\s*(?P<end>[0-9.]+).*?freeze_duration:\s*(?P<dur>[0-9.]+)"
)
_SCDET_RE = re.compile(
    r"lavfi\.scd\.score:\s*(?P<score>[0-9.]+),\s*lavfi\.scd\.time:\s*(?P<time>[0-9.]+)"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _dbfs(val: float) -> float:
    if val <= 1e-9:
        return -120.0
    return round(20.0 * math.log10(val), 2)


def _tile_sharpness_metrics(gray_2d: np.ndarray) -> dict[str, float]:
    """Compute Sobel-like gradient magnitude across a 3x3 grid of tiles."""
    arr = gray_2d.astype(np.float32)
    if arr.shape[0] < 9 or arr.shape[1] < 9:
        gx = np.abs(np.diff(arr, axis=1))
        gy = np.abs(np.diff(arr, axis=0))
        val = float((gx.mean() if gx.size else 0.0) + (gy.mean() if gy.size else 0.0))
        return {
            "sharpness_mean": round(val, 3),
            "sharpness_min_tile": round(val, 3),
            "sharpness_max_tile": round(val, 3),
            "sharpness_min_max_ratio": 1.0,
        }

    h, w = arr.shape
    tile_vals: list[float] = []
    for r in range(3):
        r0, r1 = (r * h) // 3, ((r + 1) * h) // 3
        for c in range(3):
            c0, c1 = (c * w) // 3, ((c + 1) * w) // 3
            tile = arr[r0:r1, c0:c1]
            gx = np.abs(np.diff(tile, axis=1)).mean() if tile.shape[1] > 1 else 0.0
            gy = np.abs(np.diff(tile, axis=0)).mean() if tile.shape[0] > 1 else 0.0
            tile_vals.append(float(gx + gy))

    mean_v = float(np.mean(tile_vals))
    min_v = float(np.min(tile_vals))
    max_v = float(np.max(tile_vals))
    ratio = (min_v / max_v) if max_v > 1e-6 else 1.0
    return {
        "sharpness_mean": round(mean_v, 3),
        "sharpness_min_tile": round(min_v, 3),
        "sharpness_max_tile": round(max_v, 3),
        "sharpness_min_max_ratio": round(ratio, 3),
    }


def _analyze_pcm16_mono(
    samples_i16: np.ndarray,
    sample_rate: int,
    *,
    check_h3_edges: bool,
    expect_no_dialogue: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Analyze mono floatwaveform for clipping, silence, H3 edges, and speech band."""
    findings: list[dict[str, Any]] = []
    if samples_i16.size == 0:
        findings.append(
            {
                "code": "empty_audio_stream",
                "severity": "WARN",
                "message": "Audio stream decoded to 0 samples.",
            }
        )
        return {"sample_count": 0, "duration_sec": 0.0}, findings

    x = samples_i16.astype(np.float32) / 32768.0
    duration_sec = x.size / float(sample_rate)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    clipped_ratio = float(np.mean(np.abs(x) >= 0.998))

    win = max(1, int(sample_rate * 0.02))  # 20ms windows
    n_win = x.size // win
    if n_win > 0:
        framed = x[: n_win * win].reshape(n_win, win)
        win_rms = np.sqrt(np.mean(framed * framed, axis=1))
        win_dbfs = 20.0 * np.log10(np.maximum(win_rms, 1e-9))
        silence_ratio = float(np.mean(win_dbfs < -55.0))
    else:
        win_dbfs = np.array([_dbfs(rms)], dtype=np.float32)
        silence_ratio = 1.0 if _dbfs(rms) < -55.0 else 0.0

    metrics: dict[str, Any] = {
        "sample_rate": sample_rate,
        "duration_sec": round(duration_sec, 3),
        "peak_dbfs": _dbfs(peak),
        "rms_dbfs": _dbfs(rms),
        "clipped_sample_ratio": round(clipped_ratio, 6),
        "silence_ratio": round(silence_ratio, 4),
    }

    if clipped_ratio > 0.001:
        findings.append(
            {
                "code": "audio_clipping",
                "severity": "FAIL" if clipped_ratio > 0.01 else "WARN",
                "message": f"Audio waveform clips on {clipped_ratio * 100:.2f}% of samples (peak {metrics['peak_dbfs']} dBFS).",
            }
        )

    if check_h3_edges and n_win >= 5:
        # Measure contiguous leading windows (< -50 dBFS) up to 400ms
        max_head_wins = min(n_win, 20)
        head_silent_wins = 0
        for idx in range(max_head_wins):
            if float(win_dbfs[idx]) < -50.0:
                head_silent_wins += 1
            else:
                break
        head_silence_ms = head_silent_wins * 20
        tail_50ms = x[max(0, x.size - int(sample_rate * 0.05)) :]
        tail_5ms = x[max(0, x.size - max(1, int(sample_rate * 0.005))) :]
        tail_50_dbfs = _dbfs(float(np.sqrt(np.mean(tail_50ms * tail_50ms))))
        tail_5_dbfs = _dbfs(float(np.sqrt(np.mean(tail_5ms * tail_5ms))))

        metrics["head_silence_ms"] = head_silence_ms
        metrics["tail_50ms_rms_dbfs"] = tail_50_dbfs
        metrics["tail_5ms_rms_dbfs"] = tail_5_dbfs

        if 40 <= head_silence_ms <= 360 and _dbfs(rms) > -48.0:
            findings.append(
                {
                    "code": "h3_head_silence_gap",
                    "severity": "WARN",
                    "message": (
                        f"Leading {head_silence_ms}ms audio silence detected before active ambience; "
                        "use h3_scene_stitch to head-fill before multi-shot cuts."
                    ),
                }
            )
        if tail_50_dbfs > -32.0 and tail_5_dbfs > -34.0:
            findings.append(
                {
                    "code": "h3_tail_hard_cut",
                    "severity": "WARN",
                    "message": (
                        f"Audio ends hot without fade (last 50ms {tail_50_dbfs} dBFS, last 5ms {tail_5_dbfs} dBFS); "
                        "apply h3_scene_stitch cosine de-click across seams."
                    ),
                }
            )

    # Speech-band (300-3400 Hz) energy ratio for invented-dialogue detection
    win_50 = max(1, int(sample_rate * 0.05))
    n_50 = x.size // win_50
    if n_50 >= 4:
        frames_50 = x[: n_50 * win_50].reshape(n_50, win_50)
        window_fn = np.hanning(win_50).astype(np.float32)
        spec = np.abs(np.fft.rfft(frames_50 * window_fn, axis=1)) ** 2
        freqs = np.fft.rfftfreq(win_50, d=1.0 / sample_rate)
        speech_mask = (freqs >= 300.0) & (freqs <= 3400.0)
        total_mask = freqs >= 60.0
        speech_e = np.sum(spec[:, speech_mask], axis=1)
        total_e = np.maximum(np.sum(spec[:, total_mask], axis=1), 1e-12)
        frame_rms_db = 20.0 * np.log10(
            np.maximum(np.sqrt(np.mean(frames_50 * frames_50, axis=1)), 1e-9)
        )
        speech_like = (frame_rms_db > -38.0) & ((speech_e / total_e) > 0.62)
        speech_active_ratio = float(np.mean(speech_like))
        # Voiced/syllabic bursts change state across 50ms frames (unlike steady hum)
        transitions = int(np.sum(np.abs(np.diff(speech_like.astype(np.int32)))))
        metrics["speech_band_active_ratio"] = round(speech_active_ratio, 4)
        metrics["speech_burst_transitions"] = transitions
        if (
            expect_no_dialogue
            and speech_active_ratio >= 0.18
            and transitions >= 3
            and _dbfs(rms) > -40.0
        ):
            findings.append(
                {
                    "code": "possible_invented_speech",
                    "severity": "WARN",
                    "message": (
                        f"expect_no_dialogue=True, but 300-3400Hz speech-band bursts occupy "
                        f"{speech_active_ratio * 100:.1f}% of frames ({transitions} transitions). "
                        "Inspect audio for unintended H3 babble."
                    ),
                }
            )

    return metrics, findings


class MediaDiagnose(BaseTool):
    """Deterministic technical signal diagnosis for video, image, and audio assets."""

    name = "media_diagnose"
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
        "media_technical_probe",
        "h3_defect_diagnosis",
        "audio_edge_inspection",
        "invented_speech_detection",
    ]
    best_for = [
        "zero-cost pre-review defect screening on H3 video, H3-Image stills, and VoxCPM2 audio",
        "catching black frames, freezes, localized blur, audio clipping, H3 seam clicks, and invented speech",
    ]
    fallback = "video_analyzer"
    fallback_tools = ["video_analyzer", "audio_probe"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=512,
        vram_mb=0,
        disk_mb=50,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "required": ["input_path"],
        "properties": {
            "input_path": {
                "type": "string",
                "description": "Path to a local video, image, or audio asset.",
            },
            "expect_no_dialogue": {
                "type": "boolean",
                "default": False,
                "description": "Flag 300-3400Hz speech-like bursts when the shot was prompted as non-dialogue ambience.",
            },
            "check_h3_audio_edges": {
                "type": "boolean",
                "default": True,
                "description": "Inspect leading 30-300ms silence gaps and trailing 50ms hard-cut clicks typical of raw H3 clips.",
            },
            "max_sample_frames": {
                "type": "integer",
                "minimum": 8,
                "maximum": 400,
                "default": 96,
                "description": "Maximum grayscale frames decoded into memory for sharpness/luma/jump analysis.",
            },
            "scene_cut_threshold": {
                "type": "number",
                "minimum": 5.0,
                "maximum": 60.0,
                "default": 14.0,
                "description": "FFmpeg scdet threshold for detecting unintended intra-clip hard cuts.",
            },
            "output_json_path": {
                "type": "string",
                "description": "Optional path to save the structured diagnosis report JSON.",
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
    def _diagnose_image(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        findings: list[dict[str, Any]] = []
        with Image.open(path) as img:
            width, height = img.size
            gray = np.asarray(img.convert("L"), dtype=np.uint8)

        p01, p50, p99 = [float(v) for v in np.percentile(gray, [1, 50, 99])]
        black_clip = float(np.mean(gray <= 3))
        white_clip = float(np.mean(gray >= 252))
        sharp = _tile_sharpness_metrics(gray)

        metrics: dict[str, Any] = {
            "media_kind": "image",
            "width": width,
            "height": height,
            "luma_p01": round(p01, 2),
            "luma_p50": round(p50, 2),
            "luma_p99": round(p99, 2),
            "clipped_black_ratio": round(black_clip, 4),
            "clipped_white_ratio": round(white_clip, 4),
            **sharp,
        }
        if black_clip > 0.85 or p99 < 12.0:
            findings.append(
                {
                    "code": "black_or_underexposed_image",
                    "severity": "FAIL",
                    "message": f"Image is nearly black (clipped_black_ratio={black_clip:.2f}, p99={p99:.1f}).",
                }
            )
        elif white_clip > 0.45:
            findings.append(
                {
                    "code": "overexposed_highlights",
                    "severity": "WARN",
                    "message": f"High highlight clipping detected ({white_clip * 100:.1f}% pixels >= 252).",
                }
            )
        if sharp["sharpness_mean"] < 2.2:
            findings.append(
                {
                    "code": "global_softness",
                    "severity": "WARN",
                    "message": f"Low overall gradient sharpness ({sharp['sharpness_mean']}).",
                }
            )
        elif (
            sharp["sharpness_min_tile"] < 1.2
            and sharp["sharpness_min_max_ratio"] < 0.08
        ):
            findings.append(
                {
                    "code": "localized_region_blur",
                    "severity": "INFO",
                    "message": (
                        f"At least one 3x3 tile is very flat/blurred (min={sharp['sharpness_min_tile']}, "
                        f"ratio={sharp['sharpness_min_max_ratio']}); verify whether shallow DOF was intended."
                    ),
                }
            )
        return metrics, findings

    @staticmethod
    def _decode_audio_pcm16(path: Path, sample_rate: int = 16000) -> np.ndarray:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            return np.zeros(0, dtype=np.int16)
        return np.frombuffer(proc.stdout, dtype=np.int16)

    def _diagnose_video(
        self,
        path: Path,
        *,
        expect_no_dialogue: bool,
        check_h3_edges: bool,
        max_sample_frames: int,
        scene_cut_threshold: float = 14.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        findings: list[dict[str, Any]] = []
        probe_proc = subprocess.run(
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
        if probe_proc.returncode != 0:
            raise RuntimeError(
                f"ffprobe failed on {path}: {(probe_proc.stderr or '').strip()}"
            )
        probe = json.loads(probe_proc.stdout or "{}")
        streams = probe.get("streams") or []
        v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if v_stream is None:
            raise RuntimeError(f"No video stream found in {path}")

        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)
        r_fps = str(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "24/1")
        num_s, _, den_s = r_fps.partition("/")
        fps = float(num_s) / float(den_s or 1) if float(den_s or 1) else 24.0
        duration_sec = float(
            v_stream.get("duration")
            or (probe.get("format") or {}).get("duration")
            or 0.0
        )
        nb_frames = int(v_stream.get("nb_frames") or round(duration_sec * fps))

        # Run blackdetect + freezedetect + scdet pass
        bf_proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-i",
                str(path),
                "-vf",
                f"blackdetect=d=0.08:pic_th=0.98,freezedetect=n=-55dB:d=0.25,scdet=t={scene_cut_threshold}",
                "-an",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        stderr_log = bf_proc.stderr or ""
        black_intervals = [
            {
                "start": float(m.group("start")),
                "end": float(m.group("end")),
                "duration": float(m.group("dur")),
            }
            for m in _BLACK_RE.finditer(stderr_log)
        ]
        freeze_starts = [
            float(m.group("start")) for m in _FREEZE_START_RE.finditer(stderr_log)
        ]
        freeze_ends = [
            (float(m.group("end")), float(m.group("dur")))
            for m in _FREEZE_END_RE.finditer(stderr_log)
        ]
        freeze_intervals = [
            {"start": s, "end": e, "duration": d}
            for s, (e, d) in zip(freeze_starts, freeze_ends)
        ]
        scene_cuts = [
            {"time": float(m.group("time")), "score": float(m.group("score"))}
            for m in _SCDET_RE.finditer(stderr_log)
            if float(m.group("time")) > 0.15
        ]

        if black_intervals:
            total_black = sum(i["duration"] for i in black_intervals)
            findings.append(
                {
                    "code": "black_frames_detected",
                    "severity": "FAIL" if total_black >= 0.25 else "WARN",
                    "message": f"Detected {len(black_intervals)} black interval(s) totaling {total_black:.2f}s.",
                }
            )
            if duration_sec >= 1.5 and any(
                i["end"] >= duration_sec - 0.15 and i["duration"] >= 0.15 and i["start"] > 0.5
                for i in black_intervals
            ):
                findings.append(
                    {
                        "code": "premature_tail_black",
                        "severity": "WARN",
                        "message": "Clip fades or cuts to black before its end; verify against intended ending.",
                    }
                )
        if freeze_intervals:
            total_freeze = sum(i["duration"] for i in freeze_intervals)
            if total_freeze >= max(0.35, duration_sec * 0.25):
                findings.append(
                    {
                        "code": "frozen_motion_interval",
                        "severity": "WARN",
                        "message": f"Detected {len(freeze_intervals)} static/frozen interval(s) totaling {total_freeze:.2f}s.",
                    }
                )
        scdet_cut_flagged = False
        if scene_cuts:
            scdet_cut_flagged = True
            times_str = ", ".join(f"{c['time']:.2f}s(score={c['score']:.1f})" for c in scene_cuts[:5])
            findings.append(
                {
                    "code": "intra_clip_hard_cut",
                    "severity": "WARN",
                    "message": (
                        f"FFmpeg scdet detected {len(scene_cuts)} intra-clip scene cut(s) at {times_str}; "
                        "check for unintended internal cut or jump."
                    ),
                }
            )

        # Decode downscaled grayscale frames in-memory for luma, tile blur, and cut-jump checks
        sample_w = min(320, max(64, width))
        sample_h = max(36, int(round(height * (sample_w / max(1, width)) / 2) * 2))
        stride = max(1, math.ceil(max(1, nb_frames) / float(max_sample_frames)))
        raw_proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-vf",
                f"select='not(mod(n\\,{stride}))',scale={sample_w}:{sample_h}",
                "-vsync",
                "vfr",
                "-frames:v",
                str(max_sample_frames),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        frame_bytes = sample_w * sample_h
        n_decoded = len(raw_proc.stdout) // max(1, frame_bytes)
        video_signal: dict[str, Any] = {"sampled_frames": n_decoded, "sample_stride": stride}
        if n_decoded > 0:
            frames = np.frombuffer(
                raw_proc.stdout[: n_decoded * frame_bytes], dtype=np.uint8
            ).reshape(n_decoded, sample_h, sample_w)
            p01, p50, p99 = [float(v) for v in np.percentile(frames, [1, 50, 99])]
            mid_sharp = _tile_sharpness_metrics(frames[n_decoded // 2])
            video_signal.update(
                {
                    "luma_p01": round(p01, 2),
                    "luma_p50": round(p50, 2),
                    "luma_p99": round(p99, 2),
                    **mid_sharp,
                }
            )
            if n_decoded >= 3:
                diffs = np.mean(
                    np.abs(
                        frames[1:].astype(np.float32) - frames[:-1].astype(np.float32)
                    ),
                    axis=(1, 2),
                )
                dup_ratio = float(np.mean(diffs < 0.35))
                max_jump = float(np.max(diffs))
                med_jump = float(np.median(diffs))
                video_signal["duplicate_step_ratio"] = round(dup_ratio, 4)
                video_signal["median_step_mad"] = round(med_jump, 3)
                video_signal["max_step_mad"] = round(max_jump, 3)
                if (
                    not scdet_cut_flagged
                    and stride == 1
                    and max_jump > 28.0
                    and max_jump > max(4.5 * med_jump, 28.0)
                ):
                    findings.append(
                        {
                            "code": "intra_clip_hard_cut",
                            "severity": "WARN",
                            "message": (
                                f"Sudden frame jump detected inside clip (max MAD {max_jump:.1f} vs median {med_jump:.1f}); "
                                "check for unintended H3 internal cut or flash."
                            ),
                        }
                    )

        audio_metrics: dict[str, Any] | None = None
        if a_stream is not None:
            pcm = self._decode_audio_pcm16(path, sample_rate=16000)
            audio_metrics, audio_findings = _analyze_pcm16_mono(
                pcm,
                16000,
                check_h3_edges=check_h3_edges,
                expect_no_dialogue=expect_no_dialogue,
            )
            findings.extend(audio_findings)

        metrics = {
            "media_kind": "video",
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": nb_frames,
            "duration_sec": round(duration_sec, 3),
            "has_audio": a_stream is not None,
            "black_intervals": black_intervals,
            "freeze_intervals": freeze_intervals,
            "scene_cuts": scene_cuts,
            "video_signal": video_signal,
            "audio": audio_metrics,
        }
        return metrics, findings

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            raw_path = inputs.get("input_path")
            if not raw_path:
                return ToolResult(success=False, error="input_path is required.")
            path = Path(str(raw_path)).expanduser().resolve()
            if not path.is_file():
                return ToolResult(
                    success=False, error=f"input_path does not exist: {path}"
                )

            ext = path.suffix.lower()
            expect_no_dialogue = bool(inputs.get("expect_no_dialogue", False))
            check_h3_edges = bool(inputs.get("check_h3_audio_edges", True))
            max_sample_frames = int(inputs.get("max_sample_frames", 96))
            scene_cut_threshold = float(inputs.get("scene_cut_threshold", 14.0))

            if ext in IMAGE_EXTS:
                metrics, findings = self._diagnose_image(path)
            elif ext in AUDIO_EXTS:
                pcm = self._decode_audio_pcm16(path, sample_rate=16000)
                audio_m, findings = _analyze_pcm16_mono(
                    pcm,
                    16000,
                    check_h3_edges=check_h3_edges,
                    expect_no_dialogue=expect_no_dialogue,
                )
                metrics = {"media_kind": "audio", "audio": audio_m}
            elif ext in VIDEO_EXTS:
                metrics, findings = self._diagnose_video(
                    path,
                    expect_no_dialogue=expect_no_dialogue,
                    check_h3_edges=check_h3_edges,
                    max_sample_frames=max_sample_frames,
                    scene_cut_threshold=scene_cut_threshold,
                )
            else:
                return ToolResult(
                    success=False,
                    error=f"Unsupported file extension {ext!r} for media_diagnose.",
                )

            severities = {f["severity"] for f in findings}
            if "FAIL" in severities:
                verdict = "FAIL"
            elif "WARN" in severities:
                verdict = "WARN"
            else:
                verdict = "PASS"

            report = {
                "input_path": str(path),
                "sha256": _sha256_file(path),
                "verdict": verdict,
                "finding_count": len(findings),
                "findings": findings,
                "metrics": metrics,
                "review_boundary": (
                    "Signal-level technical diagnosis only; does not verify character identity, "
                    "story continuity, or aesthetic acceptance."
                ),
            }

            artifacts: list[str] = []
            if inputs.get("output_json_path"):
                out_json = Path(str(inputs["output_json_path"])).expanduser().resolve()
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                report["report_json_path"] = str(out_json)
                artifacts.append(str(out_json))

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
