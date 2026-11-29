"""User voice reference library — local zero-shot TTS anchor discovery & storage.

Mirrors ``music_library`` for reusable voice anchors (e.g., 7-second clean
reference WAVs approved for VoxCPM2 or ElevenLabs voice cloning) so approved
character/narrator timbres carry across projects without re-auditioning from
scratch.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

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

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac"}
_MANIFEST_FILENAME = "MANIFEST.json"


class VoiceLibrary(BaseTool):
    name = "voice_library"
    version = "0.1.0"
    tier = ToolTier.SOURCE
    capability = "voice_library"
    provider = "local"
    stability = ToolStability.PRODUCTION
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    runtime = ToolRuntime.LOCAL

    dependencies = []
    install_instructions = (
        "Create a 'voice_library/' folder in the project root (or save an "
        "approved reference via VoiceLibrary operation='save') with clean "
        "5-7s reference audio files (.wav, .mp3, .flac, etc.). Override the "
        "location with VOICE_LIBRARY_DIR."
    )

    agent_skills = ["voxcpm2-tts"]
    capabilities = ["list_user_voice_references", "save_voice_reference"]
    supports = {
        "local_offline": True,
        "free": True,
        "duration_when_ffprobe_present": True,
    }
    best_for = [
        "reusing approved narrator and character voice anchors across projects",
        "zero-cost local TTS reference storage with provenance metadata",
    ]
    not_good_for = [
        "synthesizing speech directly (pass the selected path to voxcpm2_local_tts or tts_selector)",
    ]

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["list", "save"],
                "default": "list",
                "description": "'list' enumerates available voice anchors; 'save' registers a new reference file.",
            },
            "library_dir": {
                "type": "string",
                "description": (
                    "Optional override for the voice library folder. Defaults to "
                    "VOICE_LIBRARY_DIR env var, then '<repo root>/voice_library'."
                ),
            },
            "source_path": {
                "type": "string",
                "description": "Path to the approved reference audio file to save (required when operation='save').",
            },
            "voice_name": {
                "type": "string",
                "description": "Optional target filename stem (without extension) when saving.",
            },
            "role": {
                "type": "string",
                "description": "Voice role label (e.g., 'narrator', 'commander', 'engineer').",
            },
            "language": {
                "type": "string",
                "description": "Primary language code or name (e.g., 'zh-CN', 'en-US').",
            },
            "tone": {
                "type": "string",
                "description": "Concise vocal timbre/register description (e.g., 'deep cinematic baritone, 96 Hz median F0').",
            },
            "provider": {
                "type": "string",
                "description": "Origin TTS provider (e.g., 'voxcpm2_local_tts').",
            },
            "seed": {
                "type": "integer",
                "description": "Origin generation seed, if applicable.",
            },
            "source_project": {
                "type": "string",
                "description": "Origin project slug where the voice was approved.",
            },
            "notes": {
                "type": "string",
                "description": "Additional usage notes.",
            },
        },
    }

    resource_profile = ResourceProfile(
        cpu_cores=1, ram_mb=64, vram_mb=0, disk_mb=10, network_required=False
    )
    side_effects = ["writes_voice_library_on_save"]

    def _library_dir(self, inputs: Optional[dict[str, Any]] = None) -> Path:
        if inputs and inputs.get("library_dir"):
            return Path(str(inputs["library_dir"])).expanduser()
        env_dir = os.environ.get("VOICE_LIBRARY_DIR")
        if env_dir:
            return Path(env_dir).expanduser()
        return _PROJECT_ROOT / "voice_library"

    def _list_voice_files(self, library_dir: Path) -> list[Path]:
        if not library_dir.is_dir():
            return []
        files = [
            p
            for p in library_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS
        ]
        return sorted(files, key=lambda p: p.as_posix().lower())

    @staticmethod
    def _load_manifest(library_dir: Path) -> dict[str, Any]:
        mp = library_dir / _MANIFEST_FILENAME
        if not mp.is_file():
            return {"version": "1.0", "voices": {}}
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("voices"), dict):
                return data
        except Exception:
            pass
        return {"version": "1.0", "voices": {}}

    @staticmethod
    def _save_manifest(library_dir: Path, manifest: dict[str, Any]) -> Path:
        mp = library_dir / _MANIFEST_FILENAME
        tmp = mp.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, mp)
        return mp

    @staticmethod
    def _probe_duration(path: Path) -> Optional[float]:
        if shutil.which("ffprobe") is None:
            return None
        try:
            out = subprocess.run(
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
                timeout=15,
                check=True,
            )
            value = out.stdout.strip()
            return round(float(value), 2) if value else None
        except (subprocess.SubprocessError, ValueError):
            return None

    def get_status(self) -> ToolStatus:
        return (
            ToolStatus.AVAILABLE
            if self._list_voice_files(self._library_dir())
            else ToolStatus.UNAVAILABLE
        )

    def estimate_runtime(self, inputs: dict[str, Any]) -> float:
        return 1.0

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        start = time.time()
        op = str(inputs.get("operation") or "list").strip().lower()
        library_dir = self._library_dir(inputs)

        if op == "save":
            raw_src = inputs.get("source_path")
            if not raw_src:
                return ToolResult(
                    success=False,
                    error="source_path is required when operation='save'.",
                )
            src = Path(str(raw_src)).expanduser().resolve()
            if not src.is_file():
                return ToolResult(
                    success=False,
                    error=f"source_path does not exist: {src}",
                )
            if src.suffix.lower() not in _AUDIO_EXTENSIONS:
                return ToolResult(
                    success=False,
                    error=f"Unsupported audio format {src.suffix!r} for voice_library.",
                )

            library_dir.mkdir(parents=True, exist_ok=True)
            stem = str(inputs.get("voice_name") or src.stem).strip()
            safe_stem = "".join(c if (c.isalnum() or c in "-_") else "_" for c in stem).strip("_")
            if not safe_stem:
                safe_stem = src.stem
            dest = (library_dir / f"{safe_stem}{src.suffix.lower()}").resolve()
            if dest != src:
                shutil.copy2(src, dest)

            duration = self._probe_duration(dest)
            manifest = self._load_manifest(library_dir)
            rel_key = dest.name
            entry: dict[str, Any] = {
                "name": dest.name,
                "voice_id": safe_stem,
                "path": str(dest),
                "size_bytes": dest.stat().st_size,
                "duration_seconds": duration,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            for field_name in ("role", "language", "tone", "provider", "seed", "source_project", "notes"):
                val = inputs.get(field_name)
                if val is not None and val != "":
                    entry[field_name] = val
            manifest["voices"][rel_key] = entry
            manifest_path = self._save_manifest(library_dir, manifest)

            return ToolResult(
                success=True,
                data={
                    "operation": "save",
                    "library_dir": str(library_dir),
                    "saved_path": str(dest),
                    "manifest_path": str(manifest_path),
                    "voice": entry,
                },
                artifacts=[str(dest), str(manifest_path)],
                duration_seconds=round(time.time() - start, 2),
            )

        if op != "list":
            return ToolResult(
                success=False,
                error=f"Unsupported voice_library operation {op!r}; expected 'list' or 'save'.",
            )

        voice_paths = self._list_voice_files(library_dir)
        manifest = self._load_manifest(library_dir)
        meta_map = manifest.get("voices") or {}

        voices: list[dict[str, Any]] = []
        for path in voice_paths:
            rel = path.relative_to(library_dir).as_posix()
            meta = meta_map.get(rel) or meta_map.get(path.name) or {}
            duration = meta.get("duration_seconds")
            if duration is None:
                duration = self._probe_duration(path)
            item = {
                "name": path.name,
                "voice_id": meta.get("voice_id") or path.stem,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "duration_seconds": duration,
            }
            for field_name in ("role", "language", "tone", "provider", "seed", "source_project", "notes"):
                if field_name in meta:
                    item[field_name] = meta[field_name]
            voices.append(item)

        return ToolResult(
            success=True,
            data={
                "operation": "list",
                "library_dir": str(library_dir),
                "exists": library_dir.is_dir(),
                "voice_count": len(voices),
                "voices": voices,
            },
            duration_seconds=round(time.time() - start, 2),
        )
