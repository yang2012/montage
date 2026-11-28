"""Local zero-shot Chinese/multilingual TTS via OpenBMB VoxCPM2 on DGX Spark.

Executes inside Spark's isolated `/home/justinyang/ai/venvs/voxcpm2-v1`
environment over direct LAN SSH while enforcing the empirically validated
VoxCPM2 production rules:
- Reference WAV converted to 16 kHz mono PCM16, trimmed to first 7.0s by default
- Speaking rate adjusted via pitch-preserving `atempo` on the reference WAV
- English style prefixes rejected to prevent Mandarin F0/prosody contamination
- Lines >30 Han characters split across sentence boundaries in one model load
- Zero-shot `reference_wav_path` only (never `prompt_wav_path` continuation)
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

from tools._spark_ssh import (
    resolve_spark_ssh_host,
    scp_from_spark,
    scp_to_spark,
    spark_ssh_reachable,
    ssh_run,
)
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

DEFAULT_VOXCPM2_PYTHON = "/home/justinyang/ai/venvs/voxcpm2-v1/bin/python"
DEFAULT_VOXCPM2_MODEL_DIR = "/home/justinyang/ai/audio/voxcpm2-v1/models/VoxCPM2"
DEFAULT_SPARK_JOB_ROOT = "/home/justinyang/ai/audio-generation/openmontage-jobs"

_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_LEADING_PAREN_RE = re.compile(r"^\s*[\(（]([^\)）]{1,120})[\)）]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])")
_UNSTABLE_PUNCT_RE = re.compile(r"(?:…|\.{3,}|——|--)")


def count_han_chars(text: str) -> int:
    """Count CJK Unified Ideographs in text."""
    return len(_HAN_RE.findall(text))


def validate_voxcpm2_style_and_text(
    text: str, style_prefix: str | None = None
) -> tuple[str, list[str]]:
    """Validate Chinese-only style prefix rule and return `(formatted_prefix, warnings)`."""
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("text must be a non-empty string.")
    if len(clean_text) > 2000:
        raise ValueError(f"text exceeds 2000-character limit ({len(clean_text)} chars).")

    lead_match = _LEADING_PAREN_RE.match(clean_text)
    if lead_match and _ASCII_ALPHA_RE.search(lead_match.group(1)):
        raise ValueError(
            "English parenthetical style prefix detected at start of text "
            f"({lead_match.group(0)!r}). VoxCPM2 English style prefixes contaminate "
            "Mandarin F0 (-15 Hz) and prosody; use Chinese style_prefix such as "
            "'平静、坚定' or omit the prefix."
        )

    formatted_prefix = ""
    if style_prefix is not None and style_prefix.strip():
        raw_style = style_prefix.strip()
        if _ASCII_ALPHA_RE.search(raw_style):
            raise ValueError(
                f"style_prefix ({raw_style!r}) contains English/ASCII letters. "
                "VoxCPM2 requires Chinese-only style prefixes (e.g. '平静、坚定') or none."
            )
        inner = raw_style.strip("()（）").strip()
        if inner:
            formatted_prefix = f"({inner})"

    warnings: list[str] = []
    if _UNSTABLE_PUNCT_RE.search(clean_text):
        warnings.append(
            "Text contains ellipsis ('…'/'...') or em-dash ('——'/'--'), which increases "
            "VoxCPM2 cross-seed duration variance to ~33-34%. Replace with '，' or '。' "
            "when predictable shot timing is required."
        )
    return formatted_prefix, warnings


def split_voxcpm2_clauses(
    text: str, *, max_han_chars: int = 30
) -> tuple[list[str], list[str]]:
    """Split long Chinese lines (>max_han_chars) along sentence boundaries."""
    clean = text.strip()
    warnings: list[str] = []
    if count_han_chars(clean) <= max_han_chars:
        return [clean], warnings

    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p and p.strip()]
    if len(parts) <= 1:
        warnings.append(
            f"Single clause has {count_han_chars(clean)} Han chars (>{max_han_chars}) with no "
            "sentence-ending punctuation ('。！？；'). VoxCPM2 internal punctuation pauses "
            "may collapse; consider adding '。' to split beats."
        )
        return [clean], warnings

    merged: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{part}" if current else part
        if current and count_han_chars(candidate) > max_han_chars:
            merged.append(current)
            current = part
        else:
            current = candidate
    if current:
        merged.append(current)

    for idx, chunk in enumerate(merged, start=1):
        han_len = count_han_chars(chunk)
        if han_len > max_han_chars:
            warnings.append(
                f"Clause {idx} still has {han_len} Han chars (>{max_han_chars}); "
                "consider breaking it with '。' for natural breathing pauses."
            )
    return merged, warnings


def _probe_audio_duration(path: Path) -> float:
    """Measure audio duration in seconds via ffprobe or wave fallback."""
    if shutil.which("ffprobe"):
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                return float(proc.stdout.strip())
            except ValueError:
                pass
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate() or 48000)


class VoxCPM2LocalTTS(BaseTool):
    """Zero-shot local speech synthesis via OpenBMB VoxCPM2 on DGX Spark."""

    name = "voxcpm2_local_tts"
    version = "0.1.0"
    tier = ToolTier.VOICE
    capability = "tts"
    provider = "spark_local"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL_GPU
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    cost_per_unit = 0.0
    cost_unit = "character"

    dependencies = ["binary:ffmpeg", "binary:ssh"]
    agent_skills = ["voxcpm2-tts", "text-to-speech"]

    capabilities = [
        "text_to_speech",
        "zero_shot_voice_clone",
        "chinese_dialogue",
        "local_offline_tts",
    ]
    supports = {
        "voice_cloning": True,
        "multilingual": True,
        "seeded_generation": True,
        "offline_execution": True,
    }
    best_for = [
        "zero-shot Mandarin character dialogue on DGX Spark",
        "local private voice cloning with reference WAV",
        "frame-budgeted short-drama speech synthesis",
    ]
    fallback = "piper_tts"
    fallback_tools = ["piper_tts", "doubao_tts", "fish_audio_tts", "gemini_tts"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=2048,
        vram_mb=8192,
        disk_mb=500,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "required": ["text"],
        "properties": {
            "text": {
                "type": "string",
                "description": "Spoken dialogue or narration text (<=2000 chars).",
            },
            "reference_wav_path": {
                "type": "string",
                "description": "Local reference voice audio file (required when voice_mode='reference').",
            },
            "voice_mode": {
                "type": "string",
                "enum": ["reference", "unconditioned"],
                "default": "reference",
                "description": "'reference' clones reference_wav_path; 'unconditioned' auditions a seeded random voice without reference.",
            },
            "style_prefix": {
                "type": "string",
                "description": "Optional Chinese-only delivery cue, e.g. '平静、坚定'. English prefixes are rejected.",
            },
            "trim_reference_to_7s": {
                "type": "boolean",
                "default": True,
                "description": "Trim reference audio to its first 7.0s (reduces cross-seed timbre dispersion).",
            },
            "reference_speed_atempo": {
                "type": "number",
                "minimum": 0.7,
                "maximum": 1.4,
                "default": 1.0,
                "description": "Pitch-preserving atempo factor applied to reference audio to steer VoxCPM2 speaking rate.",
            },
            "auto_split_long_text": {
                "type": "boolean",
                "default": True,
                "description": "Automatically split text >30 Han chars at sentence boundaries to preserve natural pauses.",
            },
            "silence_gap_ms": {
                "type": "integer",
                "minimum": 0,
                "maximum": 1000,
                "default": 140,
                "description": "Silence gap in milliseconds inserted between auto-split sentence chunks.",
            },
            "seed": {
                "type": "integer",
                "default": 42,
                "description": "Deterministic PyTorch/CUDA generation seed.",
            },
            "cfg_value": {
                "type": "number",
                "minimum": 1.0,
                "maximum": 5.0,
                "default": 2.0,
                "description": "VoxCPM2 classifier-free guidance scale (production default 2.0).",
            },
            "steps": {
                "type": "integer",
                "minimum": 4,
                "maximum": 30,
                "default": 10,
                "description": "VoxCPM2 diffusion inference timesteps (production default 10).",
            },
            "max_len": {
                "type": "integer",
                "minimum": 64,
                "maximum": 1024,
                "default": 256,
                "description": "Maximum latent token length per clause (production default 256).",
            },
            "spark_host": {
                "type": "string",
                "description": "Optional SSH host override (defaults to SPARK_SSH_HOST or 'spark-justin').",
            },
            "voxcpm2_python": {
                "type": "string",
                "default": DEFAULT_VOXCPM2_PYTHON,
                "description": "Remote VoxCPM2 virtualenv Python path on Spark.",
            },
            "voxcpm2_model_dir": {
                "type": "string",
                "default": DEFAULT_VOXCPM2_MODEL_DIR,
                "description": "Remote VoxCPM2 model weights directory on Spark.",
            },
            "output_path": {
                "type": "string",
                "description": "Destination .wav or .mp3 file path.",
            },
        },
    }

    def get_status(self) -> ToolStatus:
        if shutil.which("ffmpeg") is None or shutil.which("ssh") is None:
            return ToolStatus.UNAVAILABLE
        if not spark_ssh_reachable():
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    @staticmethod
    def _prepare_reference_wav(
        source_path: Path,
        dest_wav: Path,
        *,
        trim_to_7s: bool,
        atempo: float,
    ) -> tuple[float, list[str]]:
        """Convert reference audio to 16 kHz mono PCM16 WAV with optional 7s trim and atempo."""
        warnings: list[str] = []
        src_duration = _probe_audio_duration(source_path)
        if src_duration < 1.0:
            raise ValueError(
                f"Reference audio is too short ({src_duration:.2f}s < 1.0s): {source_path}"
            )
        if src_duration > 30.0 and not trim_to_7s:
            raise ValueError(
                f"Reference audio exceeds 30.0s ({src_duration:.2f}s) with trim_reference_to_7s=False."
            )
        if src_duration < 4.5:
            warnings.append(
                f"Reference audio is only {src_duration:.2f}s (<4.5s); ~3.5s clips increase "
                "VoxCPM2 cross-seed timbre dispersion compared to a 7.0s reference."
            )

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source_path)]
        if trim_to_7s and src_duration > 7.0:
            cmd.extend(["-t", "7.0"])
        if abs(atempo - 1.0) > 1e-3:
            cmd.extend(["-af", f"atempo={atempo:.4f}"])
        cmd.extend(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dest_wav)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dest_wav.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"ffmpeg reference preparation failed: {detail}")
        return _probe_audio_duration(dest_wav), warnings

    @staticmethod
    def _concat_wav_chunks(
        chunk_paths: list[Path],
        dest_path: Path,
        *,
        silence_gap_ms: int,
    ) -> None:
        """Concatenate 1+ WAV chunks with optional silence gap and convert to dest_path."""
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        is_mp3 = dest_path.suffix.lower() == ".mp3"

        if len(chunk_paths) == 1 and not is_mp3:
            shutil.copyfile(chunk_paths[0], dest_path)
            return

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for cp in chunk_paths:
            cmd.extend(["-i", str(cp)])

        if len(chunk_paths) == 1:
            cmd.extend(["-c:a", "libmp3lame", "-q:a", "2", str(dest_path)])
        else:
            gap_sec = max(0.0, silence_gap_ms / 1000.0)
            filter_parts: list[str] = []
            concat_inputs: list[str] = []
            for idx in range(len(chunk_paths)):
                filter_parts.append(
                    f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=mono[a{idx}]"
                )
                concat_inputs.append(f"[a{idx}]")
                if idx < len(chunk_paths) - 1 and gap_sec > 0:
                    filter_parts.append(
                        f"aevalsrc=0:d={gap_sec:.4f}:s=48000:c=mono[s{idx}]"
                    )
                    concat_inputs.append(f"[s{idx}]")
            total_Parts = len(concat_inputs)
            filter_parts.append(
                f"{''.join(concat_inputs)}concat=n={total_Parts}:v=0:a=1[outa]"
            )
            cmd.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outa]"])
            if is_mp3:
                cmd.extend(["-c:a", "libmp3lame", "-q:a", "2", str(dest_path)])
            else:
                cmd.extend(["-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", str(dest_path)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dest_path.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"ffmpeg audio assembly failed: {detail}")

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            raw_text = str(inputs.get("text") or "")
            style_prefix = inputs.get("style_prefix")
            formatted_prefix, warnings = validate_voxcpm2_style_and_text(
                raw_text, style_prefix
            )

            voice_mode = str(inputs.get("voice_mode") or "reference").strip()
            if voice_mode not in {"reference", "unconditioned"}:
                return ToolResult(
                    success=False,
                    error=f"Invalid voice_mode {voice_mode!r}; expected 'reference' or 'unconditioned'.",
                )

            ref_input = inputs.get("reference_wav_path")
            if voice_mode == "reference" and not ref_input:
                return ToolResult(
                    success=False,
                    error=(
                        "reference_wav_path is required when voice_mode='reference'. "
                        "Pass an approved reference WAV or explicitly set voice_mode='unconditioned' "
                        "for random voice auditioning."
                    ),
                )
            if voice_mode == "unconditioned" and ref_input:
                return ToolResult(
                    success=False,
                    error="reference_wav_path must not be passed when voice_mode='unconditioned'.",
                )

            atempo = float(inputs.get("reference_speed_atempo", 1.0))
            if not (0.7 <= atempo <= 1.4):
                return ToolResult(
                    success=False,
                    error=f"reference_speed_atempo must be between 0.7 and 1.4 (got {atempo}).",
                )

            auto_split = bool(inputs.get("auto_split_long_text", True))
            if auto_split:
                clauses, split_warnings = split_voxcpm2_clauses(raw_text)
                warnings.extend(split_warnings)
            else:
                clauses = [raw_text.strip()]
                if count_han_chars(raw_text) > 30:
                    warnings.append(
                        f"Text has {count_han_chars(raw_text)} Han chars (>30) with auto_split_long_text=False; "
                        "internal punctuation pauses may collapse."
                    )

            prompts = [f"{formatted_prefix}{clause}" for clause in clauses]
            seed = int(inputs.get("seed", 42))
            cfg_value = float(inputs.get("cfg_value", 2.0))
            steps = int(inputs.get("steps", 10))
            max_len = int(inputs.get("max_len", 256))
            silence_gap_ms = int(inputs.get("silence_gap_ms", 140))
            spark_host = resolve_spark_ssh_host(inputs.get("spark_host"))
            remote_python = str(inputs.get("voxcpm2_python") or DEFAULT_VOXCPM2_PYTHON)
            remote_model_dir = str(
                inputs.get("voxcpm2_model_dir") or DEFAULT_VOXCPM2_MODEL_DIR
            )

            out_raw = inputs.get("output_path")
            output_path = (
                Path(out_raw).expanduser().resolve()
                if out_raw
                else Path(tempfile.gettempdir())
                / f"voxcpm2_{uuid.uuid4().hex[:10]}.wav"
            )

            job_id = f"om-voxcpm2-{int(time.time())}-{uuid.uuid4().hex[:8]}"
            remote_job_dir = f"{DEFAULT_SPARK_JOB_ROOT}/{job_id}"

            with tempfile.TemporaryDirectory(prefix="voxcpm2_local_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                ref_source_sha256: str | None = None
                ref_prepared_sha256: str | None = None
                ref_prepared_duration: float | None = None
                local_ref_prepared: Path | None = None

                if voice_mode == "reference":
                    src_ref = Path(str(ref_input)).expanduser().resolve()
                    if not src_ref.is_file():
                        return ToolResult(
                            success=False,
                            error=f"reference_wav_path does not exist: {src_ref}",
                        )
                    ref_source_sha256 = hashlib.sha256(src_ref.read_bytes()).hexdigest()
                    local_ref_prepared = tmp_root / "reference_16k.wav"
                    ref_prepared_duration, ref_warns = self._prepare_reference_wav(
                        src_ref,
                        local_ref_prepared,
                        trim_to_7s=bool(inputs.get("trim_reference_to_7s", True)),
                        atempo=atempo,
                    )
                    warnings.extend(ref_warns)
                    ref_prepared_sha256 = hashlib.sha256(
                        local_ref_prepared.read_bytes()
                    ).hexdigest()

                request_payload = {
                    "job_id": job_id,
                    "model_dir": remote_model_dir,
                    "prompts": prompts,
                    "voice_mode": voice_mode,
                    "seed": seed,
                    "cfg_value": cfg_value,
                    "steps": steps,
                    "max_len": max_len,
                }
                req_file = tmp_root / "request.json"
                req_file.write_text(
                    json.dumps(request_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

                runner_file = tmp_root / "run_voxcpm2_job.py"
                runner_file.write_text(_REMOTE_VOXCPM2_RUNNER, encoding="utf-8")

                mkdir_proc = ssh_run(
                    f"mkdir -p {shlex.quote(remote_job_dir)}",
                    host=spark_host,
                    timeout=30,
                )
                if mkdir_proc.returncode != 0:
                    detail = (mkdir_proc.stderr or mkdir_proc.stdout or "").strip()
                    return ToolResult(
                        success=False,
                        error=f"Spark SSH unreachable or mkdir failed on {spark_host}: {detail}",
                    )

                scp_to_spark(req_file, f"{remote_job_dir}/request.json", host=spark_host)
                scp_to_spark(
                    runner_file, f"{remote_job_dir}/run_voxcpm2_job.py", host=spark_host
                )
                if local_ref_prepared is not None:
                    scp_to_spark(
                        local_ref_prepared,
                        f"{remote_job_dir}/reference_16k.wav",
                        host=spark_host,
                    )

                exec_cmd = (
                    f"{shlex.quote(remote_python)} "
                    f"{shlex.quote(remote_job_dir + '/run_voxcpm2_job.py')} "
                    f"--job-dir {shlex.quote(remote_job_dir)}"
                )
                run_proc = ssh_run(exec_cmd, host=spark_host, timeout=600)
                if run_proc.returncode != 0:
                    detail = (run_proc.stderr or run_proc.stdout or "").strip()
                    return ToolResult(
                        success=False,
                        error=f"VoxCPM2 synthesis failed on Spark ({spark_host}): {detail}",
                    )

                local_chunks: list[Path] = []
                for idx in range(len(prompts)):
                    chunk_local = tmp_root / f"chunk_{idx:03d}.wav"
                    scp_from_spark(
                        f"{remote_job_dir}/chunk_{idx:03d}.wav",
                        chunk_local,
                        host=spark_host,
                    )
                    local_chunks.append(chunk_local)

                self._concat_wav_chunks(
                    local_chunks,
                    output_path,
                    silence_gap_ms=silence_gap_ms,
                )

            duration_sec = _probe_audio_duration(output_path)
            if voice_mode == "unconditioned":
                warnings.append(
                    "Generated with voice_mode='unconditioned'; speaker identity is unverified "
                    "and requires human listen review before character adoption."
                )

            return ToolResult(
                success=True,
                data={
                    "audio_path": str(output_path),
                    "duration_seconds": round(duration_sec, 3),
                    "sample_rate": 48000,
                    "voice_mode": voice_mode,
                    "clauses": clauses,
                    "chunk_count": len(clauses),
                    "style_prefix_applied": formatted_prefix or None,
                    "reference_source_sha256": ref_source_sha256,
                    "reference_prepared_sha256": ref_prepared_sha256,
                    "reference_prepared_duration_sec": (
                        round(ref_prepared_duration, 3)
                        if ref_prepared_duration is not None
                        else None
                    ),
                    "reference_speed_atempo": atempo,
                    "job_id": job_id,
                    "spark_host": spark_host,
                    "warnings": warnings,
                },
                artifacts=[str(output_path)],
                cost_usd=0.0,
                duration_seconds=round(time.monotonic() - t0, 3),
                seed=seed,
                model="OpenBMB/VoxCPM2",
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )


_REMOTE_VOXCPM2_RUNNER = """#!/usr/bin/env python3
import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from voxcpm import VoxCPM


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    job_dir = args.job_dir.resolve()
    req = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))

    model = VoxCPM.from_pretrained(
        req["model_dir"],
        load_denoiser=False,
        optimize=False,
    )
    ref_wav = (
        str(job_dir / "reference_16k.wav")
        if req.get("voice_mode") == "reference"
        else None
    )
    sample_rate = int(getattr(model.tts_model, "sample_rate", 48000))

    chunk_meta = []
    for idx, prompt in enumerate(req["prompts"]):
        chunk_seed = int(req["seed"]) + idx
        seed_everything(chunk_seed)
        wav = model.generate(
            text=prompt,
            prompt_wav_path=None,
            prompt_text=None,
            reference_wav_path=ref_wav,
            cfg_value=float(req.get("cfg_value", 2.0)),
            inference_timesteps=int(req.get("steps", 10)),
            max_len=int(req.get("max_len", 256)),
            normalize=False,
            denoise=False,
            retry_badcase=False,
        )
        arr = np.asarray(wav, dtype=np.float32).squeeze()
        out_file = job_dir / f"chunk_{idx:03d}.wav"
        sf.write(str(out_file), arr, sample_rate, subtype="FLOAT")
        chunk_meta.append(
            {
                "index": idx,
                "seed": chunk_seed,
                "samples": int(arr.shape[0]),
                "sample_rate": sample_rate,
                "peak": float(np.max(np.abs(arr))) if arr.size else 0.0,
            }
        )

    (job_dir / "receipt.json").write_text(
        json.dumps({"chunks": chunk_meta, "sample_rate": sample_rate}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""
