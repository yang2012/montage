"""Spark local YuE2-3B instrumental & score-conditioned music generation tool.

Supports:
- `operation="compile_score"`: Offline standard-library compilation and structural
  validation of beat-domain `score_events` (`{bpm, key, bars, notes, chords}`) or
  native two-voice `music_score` ABC notation on the local machine.
- `operation="generate"`: Generates full untrimmed 48 kHz stereo music on DGX Spark
  using `m-a-p/YuE2-3B` + `YuE2-Vae` (`yue2-infer 0.1.5`, 32-step midpoint ODE,
  semantic ceiling 9000) over direct LAN SSH.

Note: `m-a-p/YuE2-3B` weights carry CC-BY-NC-4.0 terms; commercial distribution
requires separate rights clearance.
"""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from tools._spark_ssh import (
    resolve_spark_ssh_host,
    scp_from_spark,
    scp_to_spark,
    spark_ssh_reachable,
    ssh_run,
)
from tools.audio._yue2_abc import (
    compile_yue2_events,
    lyric_tags,
    score_lyrics,
    score_report,
    validate_yue2_score,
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

DEFAULT_YUE2_PYTHON = (
    "/home/justinyang/ai/drama-experiments/yue2-bgm-ab-20261020/venv/bin/python"
)
DEFAULT_YUE2_MODEL_DIR = (
    "/home/justinyang/ai/drama-experiments/yue2-bgm-ab-20261020/models/YuE2-3B"
)
DEFAULT_YUE2_VAE_DIR = (
    "/home/justinyang/ai/drama-experiments/yue2-bgm-ab-20261020/models/YuE2-Vae"
)
DEFAULT_YUE2_HELPERS_DIR = (
    "/home/justinyang/ai/drama-experiments/yue2-bgm-ab-20261020/vendor/YuE/skills/yue2-music/instrumental/scripts"
)
DEFAULT_SPARK_MUSIC_JOBS = "/home/justinyang/ai/audio-generation/openmontage-yue2-jobs"


def _normalize_instrumental_style(prompt: str) -> str:
    style = (prompt or "").strip().rstrip(".,")
    if not style:
        style = "Expressive cinematic instrumental score"
    if not re.match(r"^instrumental\b", style, re.IGNORECASE):
        style = "Instrumental, " + style
    for cond in ("no vocals", "no singing", "no choir", "no spoken words"):
        if cond not in style.lower():
            style += ", " + cond
    return style + "."


class YuE2LocalMusic(BaseTool):
    """Score-controlled and planner-backed local music generation via YuE2-3B on Spark."""

    name = "yue2_local_music"
    version = "0.1.0"
    tier = ToolTier.GENERATE
    capability = "music_generation"
    provider = "spark_local"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL_GPU
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.SEEDED
    cost_per_unit = 0.0
    cost_unit = "track"

    dependencies = ["binary:ffmpeg", "binary:ssh"]
    agent_skills = ["music", "acestep"]

    capabilities = [
        "music_generation",
        "abc_score_compilation",
        "instrumental_bgm",
        "seeded_generation",
    ]
    supports = {
        "instrumental": True,
        "abc_score_control": True,
        "bpm_control": True,
        "offline_execution": True,
    }
    best_for = [
        "custom BPM/key/harmony instrumental short-drama BGM via validated ABC scores on DGX Spark",
        "compiling beat-domain note/chord JSON events into verified YuE2 native ABC notation",
    ]
    fallback = "comfyui_music"
    fallback_tools = ["comfyui_music", "music_gen"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=2048,
        vram_mb=24576,
        disk_mb=1024,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["generate", "compile_score"],
                "default": "generate",
                "description": "'compile_score' compiles/validates ABC offline on Mac; 'generate' synthesizes 48kHz stereo audio on Spark.",
            },
            "prompt": {
                "type": "string",
                "description": "Musical style, instrumentation, and mood description.",
            },
            "bpm": {
                "type": "integer",
                "minimum": 40,
                "maximum": 200,
                "default": 84,
                "description": "Quarter-note tempo (40..200 BPM); must match Q:1/4=<BPM> when music_score is provided.",
            },
            "score_events": {
                "type": "object",
                "description": "Structured beat-domain score `{bpm, key, bars, notes, chords?}` compiled into native YuE2 ABC.",
            },
            "music_score": {
                "type": "string",
                "description": "Explicit native two-voice YuE2 ABC score (X:1 .. V: Vocal .. V: Ins).",
            },
            "duration": {
                "type": "number",
                "minimum": 1.0,
                "maximum": 120.0,
                "default": 20.0,
                "description": "Selection intent in seconds (never truncates YuE2's 9000-token native generation).",
            },
            "seed": {
                "type": "integer",
                "default": 20261021,
                "description": "Deterministic generation seed.",
            },
            "output_path": {
                "type": "string",
                "description": "Destination .wav, .mp3, or .abc file path.",
            },
            "spark_host": {
                "type": "string",
                "description": "Optional SSH host override (defaults to SPARK_SSH_HOST or 'spark-justin').",
            },
            "yue2_python": {
                "type": "string",
                "default": DEFAULT_YUE2_PYTHON,
            },
            "yue2_model_dir": {
                "type": "string",
                "default": DEFAULT_YUE2_MODEL_DIR,
            },
            "yue2_vae_dir": {
                "type": "string",
                "default": DEFAULT_YUE2_VAE_DIR,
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

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            op = str(inputs.get("operation") or "generate").strip()
            bpm = int(inputs.get("bpm", 84))
            score_events = inputs.get("score_events")
            raw_abc = inputs.get("music_score")

            abc_text: str | None = None
            abc_check: dict[str, Any] | None = None
            if score_events is not None:
                abc_text, abc_check = compile_yue2_events(score_events)
                bpm = int(abc_check["bpm"])
            elif raw_abc:
                parsed = validate_yue2_score(str(raw_abc))
                abc_text = str(raw_abc)
                abc_check = score_report(parsed)
                if parsed.bpm != bpm and "bpm" in inputs:
                    return ToolResult(
                        success=False,
                        error=f"music_score Q:1/4={parsed.bpm} disagrees with requested bpm={bpm}.",
                    )
                bpm = parsed.bpm

            if op == "compile_score":
                if abc_text is None or abc_check is None:
                    return ToolResult(
                        success=False,
                        error="compile_score requires either 'score_events' or 'music_score'.",
                    )
                artifacts: list[str] = []
                out_raw = inputs.get("output_path")
                if out_raw:
                    out_p = Path(str(out_raw)).expanduser().resolve()
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(abc_text, encoding="utf-8")
                    artifacts.append(str(out_p))
                return ToolResult(
                    success=True,
                    data={
                        "operation": "compile_score",
                        "music_score": abc_text,
                        "score_check": abc_check,
                        "bpm": bpm,
                    },
                    artifacts=artifacts,
                    cost_usd=0.0,
                    duration_seconds=round(time.monotonic() - t0, 3),
                )

            if op != "generate":
                return ToolResult(
                    success=False,
                    error=f"Invalid operation {op!r}; expected 'generate' or 'compile_score'.",
                )

            style = _normalize_instrumental_style(str(inputs.get("prompt") or ""))
            seed = int(inputs.get("seed", 20261021))
            spark_host = resolve_spark_ssh_host(inputs.get("spark_host"))
            out_raw = inputs.get("output_path")
            output_path = (
                Path(str(out_raw)).expanduser().resolve()
                if out_raw
                else Path(tempfile.gettempdir()) / f"yue2_{seed}.wav"
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)

            job_id = f"om-yue2-{int(time.time())}-{uuid.uuid4().hex[:8]}"
            remote_dir = f"{DEFAULT_SPARK_MUSIC_JOBS}/{job_id}"

            req_payload = {
                "id": job_id,
                "style": style,
                "bpm": bpm,
                "seed": seed,
                "music_score": abc_text,
                "lyrics": (
                    (score_lyrics(abc_text) or lyric_tags(abc_text))
                    if abc_text
                    else "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n"
                ),
                "model_dir": str(inputs.get("yue2_model_dir") or DEFAULT_YUE2_MODEL_DIR),
                "vae_dir": str(inputs.get("yue2_vae_dir") or DEFAULT_YUE2_VAE_DIR),
                "helpers_dir": DEFAULT_YUE2_HELPERS_DIR,
            }

            with tempfile.TemporaryDirectory(prefix="yue2_local_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                req_file = tmp_root / "request.json"
                req_file.write_text(
                    json.dumps(req_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                worker_file = tmp_root / "run_yue2.py"
                worker_file.write_text(_REMOTE_YUE2_WORKER, encoding="utf-8")

                mk = ssh_run(
                    f"mkdir -p {shlex.quote(remote_dir)}",
                    host=spark_host,
                    timeout=30,
                )
                if mk.returncode != 0:
                    detail = (mk.stderr or mk.stdout or "").strip()
                    return ToolResult(
                        success=False,
                        error=f"Spark SSH unreachable on {spark_host}: {detail}",
                    )

                scp_to_spark(req_file, f"{remote_dir}/request.json", host=spark_host)
                scp_to_spark(worker_file, f"{remote_dir}/run_yue2.py", host=spark_host)

                yue_py = str(inputs.get("yue2_python") or DEFAULT_YUE2_PYTHON)
                run_proc = ssh_run(
                    f"{shlex.quote(yue_py)} {shlex.quote(remote_dir + '/run_yue2.py')} "
                    f"--job-dir {shlex.quote(remote_dir)}",
                    host=spark_host,
                    timeout=1800,
                )
                if run_proc.returncode != 0:
                    detail = (run_proc.stderr or run_proc.stdout or "").strip()
                    return ToolResult(
                        success=False,
                        error=f"YuE2 synthesis failed on Spark ({spark_host}): {detail}",
                    )

                cand_wav = tmp_root / "candidate.wav"
                meta_json = tmp_root / "receipt.json"
                scp_from_spark(f"{remote_dir}/candidate.wav", cand_wav, host=spark_host)
                scp_from_spark(f"{remote_dir}/receipt.json", meta_json, host=spark_host)
                receipt = json.loads(meta_json.read_text(encoding="utf-8"))

                if output_path.suffix.lower() == ".mp3":
                    conv = subprocess.run(
                        [
                            "ffmpeg",
                            "-y",
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-i",
                            str(cand_wav),
                            "-c:a",
                            "libmp3lame",
                            "-q:a",
                            "2",
                            str(output_path),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if conv.returncode != 0 or not output_path.is_file():
                        raise RuntimeError(f"MP3 encode failed: {conv.stderr}")
                else:
                    shutil.copyfile(cand_wav, output_path)

            return ToolResult(
                success=True,
                data={
                    "audio_path": str(output_path),
                    "bpm": bpm,
                    "style": style,
                    "music_score": receipt.get("abc") or abc_text,
                    "score_check": abc_check,
                    "duration_seconds": receipt.get("duration_seconds"),
                    "sample_rate": receipt.get("sample_rate", 48000),
                    "requested_selection_duration_sec": float(
                        inputs.get("duration", 20.0)
                    ),
                    "license": "CC-BY-NC-4.0 (m-a-p/YuE2-3B); verify separate commercial rights before commercial release.",
                    "job_id": job_id,
                    "spark_host": spark_host,
                },
                artifacts=[str(output_path)],
                cost_usd=0.0,
                duration_seconds=round(time.monotonic() - t0, 3),
                seed=seed,
                model="m-a-p/YuE2-3B",
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )


_REMOTE_YUE2_WORKER = """#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    job_dir = args.job_dir.resolve()
    req = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(8)
    helpers = req.get("helpers_dir")
    if helpers and Path(helpers).is_dir():
        sys.path.insert(0, helpers)

    from yue2 import YuE2Pipeline

    with YuE2Pipeline.from_pretrained(
        req["model_dir"],
        vae=req["vae_dir"],
        device="cuda:0",
        local_files_only=True,
        memory_budget_gib=24,
    ) as pipe:
        abc = req.get("music_score")
        lyrics = req.get("lyrics") or ""
        if not abc:
            plan = pipe.plan(
                id=req["id"],
                style=f"{req['style']} {req['bpm']} BPM.",
                lyrics="[Intro]\\n\\n[Verse]\\n\\n[Chorus]\\n\\n[Outro]\\n",
                cot="full",
                seed=int(req["seed"]),
            )
            if plan.truncated or not plan.abc:
                raise RuntimeError("YuE2 planner truncated or returned empty ABC; supply explicit music_score/score_events.")
            from instrumentalize import convert_score
            from instrumental import lyric_tags

            abc, _ = convert_score(plan.abc, overlap="vocal", keep_chords=True)
            lyrics = lyric_tags(abc)

        cot = "full" if '"' in abc.split("V: Ins")[0] else "melody"
        song = pipe(
            id=req["id"],
            style=req["style"],
            lyrics=lyrics,
            abc=abc,
            cot=cot,
            seed=int(req["seed"]),
        )
        song.save_artifacts(job_dir / "native")
        song.save(job_dir / "candidate.wav")
        if any(song.truncated.values()):
            raise RuntimeError("YuE2 generation hit native 9000-token ceiling (truncated).")

        dur_sec = float(len(song.audio) / song.sample_rate)
        (job_dir / "receipt.json").write_text(
            json.dumps(
                {
                    "abc": abc,
                    "cot": cot,
                    "duration_seconds": round(dur_sec, 3),
                    "sample_rate": int(song.sample_rate),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
"""
