"""Spark local forced timestamp alignment (FunASR MonotonicAligner) and ASR.

Executes on DGX Spark over direct LAN SSH:
- `operation="align"`: Aligns known dialogue/narration `transcript` against
  `audio_path` via FunASR `MonotonicAligner` on Spark CPU (offline, hub-free),
  producing exact character/word timestamps and sentence segments.
- `operation="transcribe"`: Transcribes spoken audio via Spark's offline
  `faster-whisper` (`CTranslate2`) runtime with word-level timestamps.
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

DEFAULT_WHISPER_PYTHON = "/home/justinyang/ai/venvs/corpus-asr-ct2/bin/python"
DEFAULT_WHISPER_ROOT = "/home/justinyang/ai/drama-experiments/corpus-asr-20261115"
DEFAULT_FUNASR_PYTHON = "/home/justinyang/ai/venvs/emotion-review/bin/python"
DEFAULT_FUNASR_MODEL_DIR = (
    "/home/justinyang/ai/models/subtitle/funasr-tp-v2.0.4"
)
DEFAULT_QWEN_SUBTITLE_PYTHON = "/home/justinyang/ai/venvs/qwen-subtitle-0.0.6/bin/python"
DEFAULT_QWEN_ASR_MODEL_DIR = (
    "/home/justinyang/ai/models/qwen-subtitle/Qwen3-ASR-1.7B-a04930dbe5419bfee073f7cade734f572689a3a8"
)
DEFAULT_QWEN_ALIGNER_MODEL_DIR = (
    "/home/justinyang/ai/models/qwen-subtitle/Qwen3-ForcedAligner-0.6B-cf1c50164ea3ac48240d12bef5ead74aee0720cc"
)

_CLAUSE_BREAK_RE = re.compile(r"[。！？!?；;，,\n]+")


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt_from_segments(segments: list[dict[str, Any]]) -> str:
    """Format `[{'start': float, 'end': float, 'text': str}]` into SRT text."""
    blocks: list[str] = []
    idx = 1
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        end = max(start + 0.04, float(seg.get("end", start + 0.5)))
        blocks.append(
            f"{idx}\n{_format_srt_timestamp(start)} --> {_format_srt_timestamp(end)}\n{text}"
        )
        idx += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def group_words_into_clauses(
    transcript: str, words: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Group aligned token timestamps back into punctuation-delimited subtitle clauses."""
    clauses = [c.strip() for c in _CLAUSE_BREAK_RE.split(transcript) if c.strip()]
    if not words:
        return [{"start": 0.0, "end": 0.0, "text": c} for c in clauses]
    if not clauses:
        return [
            {
                "start": float(words[0]["start"]),
                "end": float(words[-1]["end"]),
                "text": "".join(str(w.get("word", "")) for w in words),
            }
        ]

    segments: list[dict[str, Any]] = []
    cursor = 0
    total_words = len(words)
    for idx, clause in enumerate(clauses):
        clean_chars = re.sub(r"\s+", "", clause)
        token_budget = max(1, len(clean_chars))
        if idx == len(clauses) - 1:
            matched = words[cursor:] if cursor < total_words else [words[-1]]
        else:
            consumed = 0
            matched = []
            while cursor < total_words and consumed < token_budget:
                w = words[cursor]
                matched.append(w)
                consumed += max(1, len(str(w.get("word", "")).strip()))
                cursor += 1
            if not matched:
                matched = [words[min(cursor, total_words - 1)]]

        segments.append(
            {
                "start": round(float(matched[0]["start"]), 3),
                "end": round(float(matched[-1]["end"]), 3),
                "text": clause,
            }
        )
    return segments


class SparkFunASRAlign(BaseTool):
    """Forced timestamp alignment and offline ASR on DGX Spark."""

    name = "spark_funasr_align"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "analysis"
    provider = "spark_local"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL_GPU
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["binary:ffmpeg", "binary:ssh"]
    agent_skills = ["speech-to-text"]

    capabilities = [
        "forced_alignment",
        "word_timestamps",
        "transcribe",
        "subtitle_alignment",
    ]
    best_for = [
        "exact character/word forced alignment for known Chinese dialogue via FunASR MonotonicAligner or Qwen3-ForcedAligner-0.6B",
        "offline faster-whisper or Qwen3-ASR-1.7B transcription on DGX Spark without local Mac GPU load",
    ]
    fallback = "transcriber"
    fallback_tools = ["transcriber", "dashscope_asr"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=1024,
        vram_mb=0,
        disk_mb=200,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "required": ["audio_path"],
        "properties": {
            "audio_path": {
                "type": "string",
                "description": "Local audio or video file to align or transcribe.",
            },
            "operation": {
                "type": "string",
                "enum": ["align", "transcribe"],
                "default": "align",
                "description": "'align' performs forced alignment with transcript; 'transcribe' runs offline ASR on Spark.",
            },
            "backend": {
                "type": "string",
                "enum": ["auto", "funasr", "faster_whisper", "qwen3"],
                "default": "auto",
                "description": (
                    "Spark backend: 'auto' uses FunASR for align and faster-whisper for transcribe; "
                    "'qwen3' uses Qwen3-ForcedAligner-0.6B (align) or Qwen3-ASR-1.7B + ForcedAligner (transcribe) on Spark GPU."
                ),
            },
            "transcript": {
                "type": "string",
                "description": "Exact spoken text (required when operation='align').",
            },
            "context": {
                "type": "string",
                "description": "Optional domain/proper-noun hint passed to Qwen3-ASR when backend='qwen3' and operation='transcribe'.",
            },
            "language": {
                "type": "string",
                "default": "zh",
                "description": "ISO language code or full name for ASR/alignment (e.g. 'zh', 'en', 'Chinese', 'English').",
            },
            "model_size": {
                "type": "string",
                "enum": ["tiny", "small"],
                "default": "small",
                "description": "Spark faster-whisper local weight size when operation='transcribe' and backend='faster_whisper'.",
            },
            "output_srt_path": {
                "type": "string",
                "description": "Optional path to write an aligned .srt subtitle file.",
            },
            "output_json_path": {
                "type": "string",
                "description": "Optional path to write full word/segment JSON output.",
            },
            "spark_host": {
                "type": "string",
                "description": "Optional SSH host override (defaults to SPARK_SSH_HOST or 'spark-justin').",
            },
            "funasr_python": {
                "type": "string",
                "default": DEFAULT_FUNASR_PYTHON,
                "description": "Remote FunASR Python binary on Spark.",
            },
            "funasr_model_dir": {
                "type": "string",
                "default": DEFAULT_FUNASR_MODEL_DIR,
                "description": "Remote FunASR MonotonicAligner model directory on Spark.",
            },
            "whisper_python": {
                "type": "string",
                "default": DEFAULT_WHISPER_PYTHON,
                "description": "Remote faster-whisper Python binary on Spark.",
            },
            "whisper_root": {
                "type": "string",
                "default": DEFAULT_WHISPER_ROOT,
                "description": "Remote faster-whisper experiment root containing weights/.",
            },
            "qwen_python": {
                "type": "string",
                "default": DEFAULT_QWEN_SUBTITLE_PYTHON,
                "description": "Remote qwen-asr Python binary on Spark when backend='qwen3'.",
            },
            "qwen_asr_model_dir": {
                "type": "string",
                "default": DEFAULT_QWEN_ASR_MODEL_DIR,
                "description": "Remote Qwen3-ASR-1.7B model directory on Spark.",
            },
            "qwen_aligner_model_dir": {
                "type": "string",
                "default": DEFAULT_QWEN_ALIGNER_MODEL_DIR,
                "description": "Remote Qwen3-ForcedAligner-0.6B model directory on Spark.",
            },
            "qwen_device": {
                "type": "string",
                "default": "cuda:0",
                "description": "Torch device for Qwen3 backend on Spark ('cuda:0' or 'cpu').",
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
            audio_raw = inputs.get("audio_path")
            if not audio_raw:
                return ToolResult(success=False, error="audio_path is required.")
            src_path = Path(str(audio_raw)).expanduser().resolve()
            if not src_path.is_file():
                return ToolResult(
                    success=False, error=f"audio_path does not exist: {src_path}"
                )

            operation = str(inputs.get("operation") or "align").strip()
            if operation not in {"align", "transcribe"}:
                return ToolResult(
                    success=False,
                    error=f"Invalid operation {operation!r}; expected 'align' or 'transcribe'.",
                )

            raw_backend = str(inputs.get("backend") or "auto").strip().lower()
            if raw_backend not in {"auto", "funasr", "faster_whisper", "qwen3"}:
                return ToolResult(
                    success=False,
                    error=(
                        f"Invalid backend {raw_backend!r}; expected 'auto', "
                        "'funasr', 'faster_whisper', or 'qwen3'."
                    ),
                )
            if raw_backend == "auto":
                backend = "funasr" if operation == "align" else "faster_whisper"
            else:
                backend = raw_backend

            if operation == "align" and backend == "faster_whisper":
                return ToolResult(
                    success=False,
                    error="backend='faster_whisper' only supports operation='transcribe'; use 'funasr' or 'qwen3' for 'align'.",
                )
            if operation == "transcribe" and backend == "funasr":
                return ToolResult(
                    success=False,
                    error="backend='funasr' only supports operation='align'; use 'faster_whisper' or 'qwen3' for 'transcribe'.",
                )

            transcript = str(inputs.get("transcript") or "").strip()
            if operation == "align" and not transcript:
                return ToolResult(
                    success=False,
                    error="transcript is required when operation='align'.",
                )

            spark_host = resolve_spark_ssh_host(inputs.get("spark_host"))
            job_id = f"om-asr-{int(time.time())}-{uuid.uuid4().hex[:8]}"
            remote_dir = f"/tmp/{job_id}"

            with tempfile.TemporaryDirectory(prefix="spark_asr_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                wav_16k = tmp_root / "audio_16k.wav"
                ff_proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(src_path),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_s16le",
                        str(wav_16k),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if ff_proc.returncode != 0 or not wav_16k.is_file():
                    detail = (ff_proc.stderr or ff_proc.stdout or "").strip()
                    return ToolResult(
                        success=False,
                        error=f"ffmpeg 16kHz audio extraction failed: {detail}",
                    )

                mk_proc = ssh_run(
                    f"mkdir -p {shlex.quote(remote_dir)}",
                    host=spark_host,
                    timeout=30,
                )
                if mk_proc.returncode != 0:
                    detail = (mk_proc.stderr or mk_proc.stdout or "").strip()
                    return ToolResult(
                        success=False,
                        error=f"Spark SSH unreachable on {spark_host}: {detail}",
                    )

                try:
                    scp_to_spark(wav_16k, f"{remote_dir}/audio_16k.wav", host=spark_host)
                    worker_local = tmp_root / "worker.py"

                    if backend == "qwen3":
                        worker_local.write_text(_REMOTE_QWEN3_WORKER, encoding="utf-8")
                        scp_to_spark(
                            worker_local, f"{remote_dir}/worker.py", host=spark_host
                        )
                        qwen_py = str(
                            inputs.get("qwen_python") or DEFAULT_QWEN_SUBTITLE_PYTHON
                        )
                        qwen_asr_dir = str(
                            inputs.get("qwen_asr_model_dir") or DEFAULT_QWEN_ASR_MODEL_DIR
                        )
                        qwen_aligner_dir = str(
                            inputs.get("qwen_aligner_model_dir")
                            or DEFAULT_QWEN_ALIGNER_MODEL_DIR
                        )
                        qwen_device = str(inputs.get("qwen_device") or "cuda:0")
                        language = str(inputs.get("language") or "zh")
                        context_text = str(inputs.get("context") or "")
                        cmd_parts = [
                            f"PY={shlex.quote(qwen_py)};",
                            "if [ ! -x \"$PY\" ]; then",
                            "  for cand in $HOME/ai/venvs/*/bin/python; do",
                            "    if \"$cand\" -c 'import qwen_asr' >/dev/null 2>&1; then PY=\"$cand\"; break; fi;",
                            "  done;",
                            "fi;",
                            f"\"$PY\" {shlex.quote(remote_dir + '/worker.py')}",
                            f"--operation {shlex.quote(operation)}",
                            f"--audio {shlex.quote(remote_dir + '/audio_16k.wav')}",
                            f"--asr-model {shlex.quote(qwen_asr_dir)}",
                            f"--aligner-model {shlex.quote(qwen_aligner_dir)}",
                            f"--device {shlex.quote(qwen_device)}",
                            f"--language {shlex.quote(language)}",
                            f"--output {shlex.quote(remote_dir + '/output.json')}",
                        ]
                        if operation == "align":
                            text_local = tmp_root / "transcript.txt"
                            text_local.write_text(transcript, encoding="utf-8")
                            scp_to_spark(
                                text_local,
                                f"{remote_dir}/transcript.txt",
                                host=spark_host,
                            )
                            cmd_parts.append(
                                f"--text {shlex.quote(remote_dir + '/transcript.txt')}"
                            )
                        elif context_text:
                            ctx_local = tmp_root / "context.txt"
                            ctx_local.write_text(context_text, encoding="utf-8")
                            scp_to_spark(
                                ctx_local,
                                f"{remote_dir}/context.txt",
                                host=spark_host,
                            )
                            cmd_parts.append(
                                f"--context-file {shlex.quote(remote_dir + '/context.txt')}"
                            )
                        remote_cmd = " ".join(cmd_parts)
                    elif operation == "align":
                        text_local = tmp_root / "transcript.txt"
                        text_local.write_text(transcript, encoding="utf-8")
                        worker_local.write_text(_REMOTE_FUNASR_WORKER, encoding="utf-8")
                        scp_to_spark(
                            text_local, f"{remote_dir}/transcript.txt", host=spark_host
                        )
                        scp_to_spark(
                            worker_local, f"{remote_dir}/worker.py", host=spark_host
                        )
                        funasr_py = str(
                            inputs.get("funasr_python") or DEFAULT_FUNASR_PYTHON
                        )
                        funasr_model = str(
                            inputs.get("funasr_model_dir") or DEFAULT_FUNASR_MODEL_DIR
                        )
                        remote_cmd = (
                            f"PY={shlex.quote(funasr_py)}; "
                            f"if [ ! -x \"$PY\" ]; then "
                            f"  for cand in $HOME/ai/venvs/*/bin/python; do "
                            f"    if \"$cand\" -c 'import funasr' >/dev/null 2>&1; then PY=\"$cand\"; break; fi; "
                            f"  done; "
                            f"fi; "
                            f"\"$PY\" {shlex.quote(remote_dir + '/worker.py')} "
                            f"--model {shlex.quote(funasr_model)} "
                            f"--audio {shlex.quote(remote_dir + '/audio_16k.wav')} "
                            f"--text {shlex.quote(remote_dir + '/transcript.txt')} "
                            f"--output {shlex.quote(remote_dir + '/output.json')}"
                        )
                    else:
                        worker_local.write_text(_REMOTE_WHISPER_WORKER, encoding="utf-8")
                        scp_to_spark(
                            worker_local, f"{remote_dir}/worker.py", host=spark_host
                        )
                        whisper_py = str(
                            inputs.get("whisper_python") or DEFAULT_WHISPER_PYTHON
                        )
                        whisper_root = str(
                            inputs.get("whisper_root") or DEFAULT_WHISPER_ROOT
                        )
                        model_size = str(inputs.get("model_size") or "small")
                        language = str(inputs.get("language") or "zh")
                        remote_cmd = (
                            f"{shlex.quote(whisper_py)} {shlex.quote(remote_dir + '/worker.py')} "
                            f"--model {shlex.quote(whisper_root + '/weights/faster-whisper-' + model_size)} "
                            f"--audio {shlex.quote(remote_dir + '/audio_16k.wav')} "
                            f"--language {shlex.quote(language)} "
                            f"--output {shlex.quote(remote_dir + '/output.json')}"
                        )

                    run_proc = ssh_run(remote_cmd, host=spark_host, timeout=300)
                    if run_proc.returncode != 0:
                        detail = (run_proc.stderr or run_proc.stdout or "").strip()
                        return ToolResult(
                            success=False,
                            error=f"Spark {operation} worker failed: {detail}",
                        )

                    out_local = tmp_root / "output.json"
                    scp_from_spark(
                        f"{remote_dir}/output.json", out_local, host=spark_host
                    )
                    payload = json.loads(out_local.read_text(encoding="utf-8"))
                finally:
                    ssh_run(
                        f"rm -rf {shlex.quote(remote_dir)}",
                        host=spark_host,
                        timeout=20,
                    )

            if operation == "align":
                words = payload.get("words") or []
                segments = group_words_into_clauses(transcript, words)
                final_text = transcript
                model_used = (
                    "Qwen3-ForcedAligner-0.6B"
                    if backend == "qwen3"
                    else "FunASR/MonotonicAligner"
                )
            elif backend == "qwen3":
                words = payload.get("words") or []
                final_text = str(payload.get("text") or "")
                segments = (
                    group_words_into_clauses(final_text, words)
                    if final_text and words
                    else (payload.get("segments") or [])
                )
                model_used = "Qwen3-ASR-1.7B+Qwen3-ForcedAligner-0.6B"
            else:
                words = payload.get("words") or []
                segments = payload.get("segments") or []
                final_text = str(payload.get("text") or "")
                model_used = f"faster-whisper-{inputs.get('model_size', 'small')}"

            artifacts: list[str] = []
            srt_content = build_srt_from_segments(segments)
            srt_path_str: str | None = None
            if inputs.get("output_srt_path"):
                srt_path = Path(str(inputs["output_srt_path"])).expanduser().resolve()
                srt_path.parent.mkdir(parents=True, exist_ok=True)
                srt_path.write_text(srt_content, encoding="utf-8")
                srt_path_str = str(srt_path)
                artifacts.append(srt_path_str)

            json_path_str: str | None = None
            result_data: dict[str, Any] = {
                "operation": operation,
                "backend": backend,
                "text": final_text,
                "segments": segments,
                "words": words,
                "srt": srt_content,
                "srt_path": srt_path_str,
                "spark_host": spark_host,
            }
            if inputs.get("output_json_path"):
                json_path = Path(str(inputs["output_json_path"])).expanduser().resolve()
                json_path.parent.mkdir(parents=True, exist_ok=True)
                json_path.write_text(
                    json.dumps(result_data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                json_path_str = str(json_path)
                result_data["json_path"] = json_path_str
                artifacts.append(json_path_str)

            return ToolResult(
                success=True,
                data=result_data,
                artifacts=artifacts,
                cost_usd=0.0,
                duration_seconds=round(time.monotonic() - t0, 3),
                model=model_used,
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )


_REMOTE_FUNASR_WORKER = """#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

import yaml
from funasr import AutoModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model_dir = args.model.expanduser().resolve()
    if not (model_dir / "config.yaml").is_file():
        for cand in Path.home().glob("ai/**/config.yaml"):
            try:
                cfg = yaml.safe_load(cand.read_text(encoding="utf-8"))
                if isinstance(cfg, dict) and cfg.get("model") == "MonotonicAligner":
                    model_dir = cand.parent
                    break
            except Exception:
                continue

    config = yaml.safe_load((model_dir / "config.yaml").read_text(encoding="utf-8"))
    if config.get("model") != "MonotonicAligner" or "model_conf" not in config:
        raise ValueError(f"MonotonicAligner config not found at {model_dir}")

    config["tokenizer_conf"].update(
        token_list=str(model_dir / "tokens.json"),
        seg_dict_file=str(model_dir / "seg_dict"),
    )
    config["frontend_conf"]["cmvn_file"] = str(model_dir / "am.mvn")
    config.update(
        init_param=str(model_dir / "model.pt"),
        device="cpu",
        ncpu=4,
        ngpu=0,
        disable_update=True,
        disable_pbar=True,
        disable_log=True,
        trust_remote_code=False,
    )
    transcript = args.text.read_text(encoding="utf-8").strip()
    clean_tokens = re.findall(r"[A-Za-z0-9']+|[\\u4e00-\\u9fff]", transcript)
    spaced_input = " ".join(clean_tokens) if clean_tokens else transcript

    model = AutoModel(**config)
    raw = model.generate(
        input=(str(args.audio.resolve()), spaced_input),
        data_type=("sound", "text"),
        batch_size=1,
        disable_pbar=True,
        disable_log=True,
    )
    item = raw[0] if isinstance(raw, list) and raw else (raw if isinstance(raw, dict) else {})
    timestamps = item.get("timestamp") or []
    words = []
    for idx, pair in enumerate(timestamps):
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            tok = clean_tokens[idx] if idx < len(clean_tokens) else ""
            words.append(
                {
                    "word": tok,
                    "start": round(float(pair[0]) / 1000.0, 3),
                    "end": round(float(pair[1]) / 1000.0, 3),
                }
            )
    args.output.write_text(
        json.dumps({"words": words, "raw": raw}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""

_REMOTE_WHISPER_WORKER = """#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from faster_whisper import WhisperModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", type=str, default="zh")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model_path = str(args.model.expanduser().resolve())
    device = "cpu"
    compute_type = "int8"
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
            compute_type = "float16"
    except Exception:
        pass
    try:
        model = WhisperModel(model_path, device=device, compute_type=compute_type)
    except ValueError:
        device = "cpu"
        compute_type = "int8"
        model = WhisperModel(model_path, device=device, compute_type=compute_type)
    lang = None if args.language in ("", "auto") else args.language
    segments_iter, info = model.transcribe(
        str(args.audio.resolve()),
        language=lang,
        beam_size=5,
        vad_filter=False,
        condition_on_previous_text=False,
        word_timestamps=True,
    )
    segments = []
    words = []
    texts = []
    for seg in segments_iter:
        seg_text = seg.text.strip()
        texts.append(seg_text)
        segments.append(
            {
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg_text,
            }
        )
        for w in seg.words or []:
            words.append(
                {
                    "word": w.word,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "probability": round(float(w.probability), 4),
                }
            )
    args.output.write_text(
        json.dumps(
            {
                "language": info.language,
                "duration": round(float(info.duration), 3),
                "text": " ".join(texts).strip(),
                "segments": segments,
                "words": words,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""

_REMOTE_QWEN3_WORKER = """#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

_LANG_MAP = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-tw": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "ar": "Arabic",
    "pt": "Portuguese",
    "it": "Italian",
}


def _resolve_lang(raw: str) -> str | None:
    cleaned = (raw or "").strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    return _LANG_MAP.get(cleaned.lower(), cleaned)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--operation", choices=["align", "transcribe"], required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--aligner-model", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--language", type=str, default="zh")
    parser.add_argument("--text", type=Path)
    parser.add_argument("--context-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    device = args.device
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    lang = _resolve_lang(args.language)
    audio_str = str(args.audio.expanduser().resolve())

    if args.operation == "align":
        transcript = args.text.read_text(encoding="utf-8").strip()
        aligner = Qwen3ForcedAligner.from_pretrained(
            str(args.aligner_model.expanduser().resolve()),
            device_map=device,
            dtype=dtype,
            local_files_only=True,
        )
        align_kwargs = {"audio": audio_str, "text": transcript}
        if lang is not None:
            align_kwargs["language"] = lang
        aligned = aligner.align(**align_kwargs)[0]
        words = [
            {
                "word": str(item.text),
                "start": round(float(item.start_time), 3),
                "end": round(float(item.end_time), 3),
            }
            for item in aligned
        ]
        args.output.write_text(
            json.dumps({"text": transcript, "words": words}, ensure_ascii=False),
            encoding="utf-8",
        )
        return

    context = (
        args.context_file.read_text(encoding="utf-8").strip()
        if args.context_file and args.context_file.is_file()
        else ""
    )
    asr = Qwen3ASRModel.from_pretrained(
        str(args.asr_model.expanduser().resolve()),
        device_map=device,
        dtype=dtype,
        local_files_only=True,
        max_inference_batch_size=1,
        max_new_tokens=4096,
    )
    asr_kwargs = {"audio": audio_str, "context": context}
    if lang is not None:
        asr_kwargs["language"] = lang
    text = str(asr.transcribe(**asr_kwargs)[0].text).strip()
    del asr
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    words = []
    aligner_dir = args.aligner_model.expanduser().resolve()
    if text and aligner_dir.is_dir():
        aligner = Qwen3ForcedAligner.from_pretrained(
            str(aligner_dir),
            device_map=device,
            dtype=dtype,
            local_files_only=True,
        )
        align_kwargs = {"audio": audio_str, "text": text}
        if lang is not None:
            align_kwargs["language"] = lang
        aligned = aligner.align(**align_kwargs)[0]
        words = [
            {
                "word": str(item.text),
                "start": round(float(item.start_time), 3),
                "end": round(float(item.end_time), 3),
            }
            for item in aligned
        ]

    args.output.write_text(
        json.dumps({"text": text, "words": words}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
"""
