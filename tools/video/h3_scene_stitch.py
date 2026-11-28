"""H3 audio-edge inspection and de-clicked multi-shot scene stitching tool.

MiniMax H3 native audio exhibits two deterministic boundary artifacts:
1. A 30-200ms near-silent fade-in at the head of every clip.
2. An abrupt tail cut where ~50ms of active energy drops straight to digital zero.

Concatenating raw H3 clips produces audible clicks and 20-30dB ambience drops.
This tool exposes read-only ``check_edges`` inspection and ``stitch`` assembly
with 30Hz high-pass, steady-state head-fill, 80ms cosine de-click fades,
400ms low-band level matching, optional 24-frame luma/color seam ramps,
optional 209-frame ``[4.1s -> end]`` tail mute, unified ambience bed mixing,
and seam verification telemetry (``PASS`` / ``WARN`` / ``FAIL``).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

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

SR = 48000


def _fft_band(x: np.ndarray, kind: str, fc: float, order: int = 2) -> np.ndarray:
    n = x.shape[0]
    if n == 0:
        return x
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    with np.errstate(divide="ignore"):
        ratio = np.where(freqs <= 0, 1e-9, freqs / fc)
    if kind == "low":
        mag = 1.0 / np.sqrt(1.0 + ratio ** (2 * order))
    else:
        mag = 1.0 / np.sqrt(1.0 + (1.0 / np.where(ratio <= 0, 1e-9, ratio)) ** (2 * order))
    if x.ndim == 1:
        return np.fft.irfft(np.fft.rfft(x) * mag, n=n)
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        out[:, ch] = np.fft.irfft(np.fft.rfft(x[:, ch]) * mag, n=n)
    return out


def _cos_fade(length: int, *, fade_in: bool) -> np.ndarray:
    if length <= 0:
        return np.zeros((0, 1), dtype=np.float32)
    t = np.arange(length) / max(1, length - 1)
    w = 0.5 * (1.0 - np.cos(np.pi * t))
    return (w[:, None] if fade_in else (1.0 - w)[:, None]).astype(np.float32)


def inspect_audio_edges(path: Path) -> dict[str, Any]:
    """Read-only inspection of H3 head silence and tail hard-cut artifacts."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True,
        timeout=60,
        check=False,
    )
    x = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if x.size == 0:
        return {"path": str(path), "has_audio": False, "error": "no audio stream"}

    low = _fft_band(x, "low", 200.0)
    dur = x.size / SR
    head = low[: int(0.1 * SR)]
    head_rms = float(np.sqrt((head ** 2).mean())) if head.size else 0.0

    thr = 10 ** (-50 / 20)
    silent_run = 0
    max_silent_run = 0
    for val in np.abs(x[: int(0.3 * SR)]):
        silent_run = silent_run + 1 if val < thr else 0
        if silent_run > max_silent_run:
            max_silent_run = silent_run

    tail_low = low[-int(0.1 * SR) :]
    tail_rms = float(np.sqrt((tail_low ** 2).mean())) if tail_low.size else 0.0
    peak = float(np.abs(x).max())

    nz = np.nonzero(np.abs(x) > 1e-4)[0]
    if nz.size:
        last = int(nz[-1])
        trailing_s = (x.size - 1 - last) / SR
        pre = x[max(0, last - int(0.05 * SR)) : last + 1]
        pre_rms = float(np.sqrt((pre ** 2).mean())) if pre.size else 0.0
        hard_cut = bool(trailing_s >= 0.005 and pre_rms > 0.02)
    else:
        trailing_s = dur
        pre_rms = 0.0
        hard_cut = False

    head_silent = bool(max_silent_run >= int(0.010 * SR))
    return {
        "path": str(path),
        "has_audio": True,
        "duration_seconds": round(dur, 3),
        "peak": round(peak, 4),
        "head_100ms_lowband_rms": round(head_rms, 4),
        "head_silent_run_ms": round(max_silent_run / SR * 1000, 1),
        "head_silent": head_silent,
        "tail_100ms_lowband_rms": round(tail_rms, 4),
        "tail_hard_cut": hard_cut,
        "tail_silence_padding_s": round(trailing_s, 4),
        "tail_pre_silence_rms_50ms": round(pre_rms, 4),
        "needs_head_fill": bool(head_rms < 0.02 or head_silent),
        "needs_tail_fade": hard_cut,
    }


class H3SceneStitch(BaseTool):
    name = "h3_scene_stitch"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "video_post"
    provider = "ffmpeg"
    stability = ToolStability.BETA
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = ["bin:ffmpeg", "bin:ffprobe"]
    install_instructions = "Install FFmpeg (with ffprobe) on PATH."
    agent_skills = ["ffmpeg", "minimax-h3"]

    capabilities = [
        "check_audio_edges",
        "declick_stitch",
        "seam_tone_ramp",
        "seam_verification",
    ]
    supports = {
        "offline": True,
        "audio_edge_repair": True,
        "tone_ramp": True,
        "bed_mixing": True,
        "loudnorm": True,
    }
    fallback = "video_stitch"
    fallback_tools = ["video_stitch", "video_compose"]
    best_for = [
        "Inspecting H3 clips for head-silence and tail hard-cut audio defects before assembly",
        "Stitching multi-shot H3 clips without seam clicks, ambience drops, or exposure jumps",
    ]

    input_schema = {
        "type": "object",
        "required": ["clips"],
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["check_edges", "stitch"],
                "default": "stitch",
            },
            "clips": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1,
                "description": "Ordered MP4 clip paths to inspect or stitch.",
            },
            "output_path": {
                "type": "string",
                "description": "Output MP4 path (required when operation='stitch').",
            },
            "bed_path": {
                "type": "string",
                "description": "Optional unified ambience/music bed mixed across the full stitched timeline.",
            },
            "native_gain_db": {
                "type": "number",
                "default": -14.0,
                "description": "Gain (dB) applied to native H3 audio when bed_path is supplied.",
            },
            "narration_path": {
                "type": "string",
                "description": "Optional narration track (ducks ambience by -6dB).",
            },
            "mute_209_tail": {
                "type": "boolean",
                "default": False,
                "description": "Silence native audio after mute_209_tail_sec on ~8.71s (209f) clips before stitching.",
            },
            "mute_209_tail_sec": {
                "type": "number",
                "default": 4.1,
            },
            "head_fill_seconds": {
                "type": "number",
                "default": 0.22,
                "description": "Steady-state head fill duration for non-initial clips.",
            },
            "tone_ramp_frames": {
                "type": "integer",
                "default": 0,
                "description": "Cosine luma/RGB offset ramp frames across continuation seams (0 for intentional cuts, 24 for continuations).",
            },
            "target_rms": {"type": "number", "default": 0.03},
            "target_lufs": {"type": "number", "default": -21.0},
            "final_fade_seconds": {"type": "number", "default": 1.0},
        },
    }

    resource_profile = ResourceProfile(cpu_cores=2, ram_mb=2048, vram_mb=0, disk_mb=1024, network_required=False)

    def get_status(self) -> ToolStatus:
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        started = time.time()
        if self.get_status() != ToolStatus.AVAILABLE:
            return ToolResult(success=False, error="ffmpeg and ffprobe are required")

        raw_clips = inputs.get("clips") or []
        if not isinstance(raw_clips, list) or not raw_clips:
            return ToolResult(success=False, error="clips must be a non-empty list of file paths")
        clip_paths = [Path(str(c)) for c in raw_clips]
        for cp in clip_paths:
            if not cp.is_file():
                return ToolResult(success=False, error=f"clip not found: {cp}")

        op = str(inputs.get("operation") or "stitch")
        edge_rows = [inspect_audio_edges(cp) for cp in clip_paths]
        problem_count = sum(
            1
            for r in edge_rows
            if not r.get("has_audio") or r.get("needs_head_fill") or r.get("needs_tail_fade")
        )
        if op == "check_edges":
            return ToolResult(
                success=True,
                data={
                    "operation": "check_edges",
                    "clips": edge_rows,
                    "problem_count": problem_count,
                    "needs_repair": problem_count > 0,
                },
                cost_usd=0.0,
                duration_seconds=round(time.time() - started, 2),
            )

        if len(clip_paths) < 2:
            return ToolResult(success=False, error="stitch requires at least 2 clips")
        out_raw = inputs.get("output_path")
        if not out_raw:
            return ToolResult(success=False, error="output_path is required when operation='stitch'")
        out_path = Path(str(out_raw))
        out_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            report = self._run_stitch(clip_paths, out_path, inputs, edge_rows)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(success=False, error=f"h3_scene_stitch failed: {exc}")

        return ToolResult(
            success=True,
            data=report,
            artifacts=[str(out_path)],
            cost_usd=0.0,
            duration_seconds=round(time.time() - started, 2),
        )

    @staticmethod
    def _probe_clip(path: Path) -> dict[str, Any]:
        proc = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        data = json.loads(proc.stdout)
        v = next(s for s in data["streams"] if s["codec_type"] == "video")
        a = [s for s in data["streams"] if s["codec_type"] == "audio"]
        num, den = (v.get("r_frame_rate") or "24/1").split("/")
        fps = float(num) / float(den or 1)
        return {
            "width": int(v["width"]),
            "height": int(v["height"]),
            "fps": fps,
            "frames": int(v.get("nb_frames") or 0),
            "duration": float(data["format"]["duration"]),
            "has_audio": bool(a),
        }

    @staticmethod
    def _decode_audio_stereo(path: Path) -> np.ndarray:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
            capture_output=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return np.zeros((0, 2), dtype=np.float32)
        return np.frombuffer(proc.stdout, dtype=np.float32).copy().reshape(-1, 2)

    @staticmethod
    def _agc(x: np.ndarray, target_rms: float) -> np.ndarray:
        mono = x.mean(axis=1)
        w = max(1, int(0.02 * SR))
        e = np.sqrt(np.convolve(mono ** 2, np.ones(w) / w, mode="same") + 1e-12)
        s = max(1, int(0.3 * SR))
        env = np.sqrt(np.convolve(e ** 2, np.ones(s) / s, mode="same") + 1e-12)
        g = np.clip(target_rms / (env + 1e-9), 10 ** (-18.0 / 20), 10 ** (18.0 / 20))
        win = max(1, int(0.1 * SR))
        g = np.convolve(g, np.ones(win) / win, mode="same")
        return (x * g[:, None]).astype(np.float32)

    def _run_stitch(
        self,
        clips: list[Path],
        out_path: Path,
        inputs: dict[str, Any],
        edge_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        infos = [self._probe_clip(c) for c in clips]
        w, h, fps = infos[0]["width"], infos[0]["height"], infos[0]["fps"]
        for i, inf in enumerate(infos):
            if (inf["width"], inf["height"]) != (w, h):
                raise ValueError(
                    f"clip {i} geometry {inf['width']}x{inf['height']} != first clip {w}x{h}"
                )

        tone_ramp = int(inputs.get("tone_ramp_frames", 0))
        head_fill_s = float(inputs.get("head_fill_seconds", 0.22))
        target_rms = float(inputs.get("target_rms", 0.03))
        target_lufs = float(inputs.get("target_lufs", -21.0))
        final_fade_s = float(inputs.get("final_fade_seconds", 1.0))
        mute_209 = bool(inputs.get("mute_209_tail", False))
        mute_209_sec = float(inputs.get("mute_209_tail_sec", 4.1))

        with tempfile.TemporaryDirectory(prefix="om-h3-stitch-") as tmpdir:
            tmp_video = Path(tmpdir) / "video.mp4"
            tmp_audio = Path(tmpdir) / "audio.wav"

            # 1. Stitch video (with optional cosine seam luma/color ramp)
            enc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(tmp_video),
                ],
                stdin=subprocess.PIPE,
            )
            assert enc.stdin is not None
            frame_bytes = w * h * 3
            counts: list[int] = []
            seams: list[dict[str, Any]] = []
            prev_last: np.ndarray | None = None

            try:
                for idx, cp in enumerate(clips):
                    dec = subprocess.Popen(
                        ["ffmpeg", "-v", "error", "-i", str(cp), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                        stdout=subprocess.PIPE,
                    )
                    assert dec.stdout is not None
                    k = 0
                    offset = np.zeros(3, dtype=np.float32)
                    last_f: np.ndarray | None = None
                    try:
                        while True:
                            buf = dec.stdout.read(frame_bytes)
                            if len(buf) < frame_bytes:
                                break
                            fr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).astype(np.float32)
                            if k == 0 and idx > 0 and prev_last is not None:
                                offset = prev_last.mean(axis=(0, 1)) - fr.mean(axis=(0, 1))
                                mae = float(np.abs(prev_last - fr).mean())
                                seams.append(
                                    {
                                        "seam_index": idx,
                                        "video_mae": round(mae, 2),
                                        "tone_offset": [round(float(v), 2) for v in offset],
                                    }
                                )
                            if idx > 0 and tone_ramp > 0 and k < tone_ramp:
                                wgt = 0.5 * (1.0 + np.cos(np.pi * k / tone_ramp))
                                fr = np.clip(fr + offset * wgt, 0, 255)
                            enc.stdin.write(fr.astype(np.uint8).tobytes())
                            last_f = fr
                            k += 1
                    finally:
                        dec.stdout.close()
                        dec.wait()
                    prev_last = last_f
                    counts.append(k)
            finally:
                enc.stdin.close()
                enc.wait()
            if enc.returncode != 0:
                raise RuntimeError("video stitch encode failed")

            # 2. Stitch and repair audio
            tracks: list[np.ndarray] = []
            for idx, cp in enumerate(clips):
                want = max(1, int(round(counts[idx] / fps * SR)))
                a = self._decode_audio_stereo(cp)
                if a.shape[0] == 0:
                    a = np.zeros((want, 2), dtype=np.float32)
                else:
                    a = a[:want] if a.shape[0] >= want else np.pad(a, ((0, want - a.shape[0]), (0, 0)))
                    if mute_209 and abs((counts[idx] / fps) - (209 / 24.0)) < 0.3:
                        mute_idx = min(a.shape[0], int(mute_209_sec * SR))
                        fade_len = min(mute_idx, int(0.08 * SR))
                        if fade_len > 0:
                            a[mute_idx - fade_len : mute_idx] *= _cos_fade(fade_len, fade_in=False)
                        a[mute_idx:] = 0.0
                    a = _fft_band(a, "high", 30.0)
                    if idx > 0 and head_fill_s > 0:
                        kf = min(int(head_fill_s * SR), a.shape[0])
                        src_s = min(int(1.5 * SR), max(0, a.shape[0] - kf))
                        if kf > 0 and src_s > 0:
                            ramp = _cos_fade(kf, fade_in=True)
                            a[:kf] = a[:kf] * (1.0 - ramp) + a[src_s : src_s + kf] * ramp
                    if float(np.abs(a).max()) > 1e-5:
                        a = self._agc(a, target_rms)
                tracks.append(a)

            fade_n = int(0.08 * SR)
            comp_n = int(0.40 * SR)
            for idx, a in enumerate(tracks):
                if idx > 0 and a.shape[0] > 0:
                    prev_tail = tracks[idx - 1][-int(0.05 * SR) :]
                    cur_head = a[: int(0.05 * SR)]
                    pre_e = float(np.sqrt((_fft_band(prev_tail, "low", 120.0)[:, 0] ** 2).mean())) if prev_tail.size else 0.0
                    post_e = float(np.sqrt((_fft_band(cur_head, "low", 120.0)[:, 0] ** 2).mean())) if cur_head.size else 0.0
                    if post_e > 1e-6:
                        g = float(np.clip(pre_e / (post_e + 1e-9), 1.0, 3.0))
                        n = min(comp_n, a.shape[0])
                        if n > 0:
                            s = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / max(1, n - 1)))
                            a[:n] *= (g * (1.0 - s) + s)[:, None]
                    nf = min(fade_n, a.shape[0])
                    a[:nf] *= _cos_fade(nf, fade_in=True)
                if idx < len(tracks) - 1 and a.shape[0] > 0:
                    nf = min(fade_n, a.shape[0])
                    a[-nf:] *= _cos_fade(nf, fade_in=False)

            mix = np.concatenate(tracks, axis=0).astype(np.float32)

            bed_raw = inputs.get("bed_path")
            if bed_raw:
                bed_p = Path(str(bed_raw))
                if not bed_p.is_file():
                    raise ValueError(f"bed_path not found: {bed_p}")
                bed = self._decode_audio_stereo(bed_p)
                n = mix.shape[0]
                if bed.shape[0] > 0:
                    bed = bed[:n] if bed.shape[0] >= n else np.pad(bed, ((0, n - bed.shape[0]), (0, 0)))
                    bed = bed / (float(np.sqrt((bed ** 2).mean())) + 1e-9) * 0.055
                    native_gain = 10 ** (float(inputs.get("native_gain_db", -14.0)) / 20.0)
                    mix = bed + mix * native_gain

            nar_raw = inputs.get("narration_path")
            if nar_raw:
                nar_p = Path(str(nar_raw))
                if not nar_p.is_file():
                    raise ValueError(f"narration_path not found: {nar_p}")
                nar = self._decode_audio_stereo(nar_p)
                if nar.shape[0] > 0:
                    n = min(nar.shape[0], mix.shape[0])
                    duck_end = min(mix.shape[0], n + int(0.5 * SR))
                    mix[:duck_end] *= 10 ** (-6.0 / 20.0)
                    mix[:n] += nar[:n] * 1.4

            if final_fade_s > 0 and mix.shape[0] > 0:
                kf = min(int(final_fade_s * SR), mix.shape[0])
                mix[-kf:] *= _cos_fade(kf, fade_in=False)

            peak = float(np.abs(mix).max()) if mix.size else 0.0
            if peak > 1e-6:
                mix = (mix / peak * 0.89).astype(np.float32)

            raw_pcm = Path(tmpdir) / "mix.f32"
            mix.tofile(str(raw_pcm))
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", str(raw_pcm), str(tmp_audio)],
                check=True,
                timeout=60,
            )

            cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_video), "-i", str(tmp_audio), "-map", "0:v", "-map", "1:a"]
            if target_lufs != 0 and peak > 1e-6:
                cmd += ["-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11,alimiter=limit=0.84:level=disabled"]
            cmd += [
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(SR),
                "-movflags", "+faststart", "-shortest", str(out_path),
            ]
            subprocess.run(cmd, check=True, timeout=120)

        # Measure audio seam transients on final output
        final_audio = self._decode_audio_stereo(out_path)
        mono_out = final_audio.mean(axis=1) if final_audio.size else np.zeros(0, dtype=np.float32)
        cut_frames = list(np.cumsum(counts)[:-1])
        verdict = "PASS"
        for i, cut_f in enumerate(cut_frames):
            s_idx = int(round(int(cut_f) / fps * SR))
            hf = 0.0
            if 0 < s_idx < mono_out.size:
                seg = mono_out[max(0, s_idx - 480) : min(mono_out.size, s_idx + 480)]
                hf = float(np.abs(np.diff(seg)).max()) if seg.size > 1 else 0.0
            a_verdict = "FAIL" if hf > 0.05 else ("WARN" if hf > 0.015 else "PASS")
            if i < len(seams):
                seams[i]["cut_frame"] = int(cut_f)
                seams[i]["cut_time_seconds"] = round(int(cut_f) / fps, 3)
                seams[i]["audio_hf_max_step"] = round(hf, 5)
                seams[i]["audio_verdict"] = a_verdict
            if a_verdict == "FAIL":
                verdict = "FAIL"
            elif a_verdict == "WARN" and verdict == "PASS":
                verdict = "WARN"

        out_info = self._probe_clip(out_path)
        return {
            "operation": "stitch",
            "output": str(out_path),
            "width": out_info["width"],
            "height": out_info["height"],
            "fps": out_info["fps"],
            "frames": sum(counts),
            "duration_seconds": round(out_info["duration"], 3),
            "input_edge_inspection": edge_rows,
            "seams": seams,
            "verdict": verdict,
        }
