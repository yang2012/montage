"""Local royalty-free SFX catalog search and cue-sheet mixer (`local_sfx_library`).

Operates on the migrated 2,605-item normalized 48 kHz / 24-bit WAV library in
`<repo>/.local/sfx-library` (or `LOCAL_SFX_LIBRARY_DIR`):
- `search`: Filter by free-text terms, `category` (`ambience`, `foley`, `impact`,
  `transition`, `ui`, `animal`, `sci-fi`, `magic`, `music`, `misc`), `tags`, and
  duration bounds, returning resolved local WAV paths and `sync_at` hit points.
- `get`: Resolve one exact `sfx_id` (optionally copying it to `output_path`).
- `cue_mix`: Lay timed/looped SFX cues over a video (`-c:v copy`, 48 kHz stereo
  AAC `0.95` limiter) and emit `<output>.attributions.md`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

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

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SFX_LIBRARY_DIR = _REPO_ROOT / ".local" / "sfx-library"
FFMPEG_SR = 48000


def resolve_sfx_library_dir(override: str | None = None) -> Path:
    if override and override.strip():
        return Path(override.strip()).expanduser().resolve()
    env_val = os.environ.get("LOCAL_SFX_LIBRARY_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return DEFAULT_SFX_LIBRARY_DIR


def _score_sfx_item(item: dict[str, Any], terms: list[str]) -> int:
    haystack = " ".join(
        [
            str(item.get("id", "")),
            str(item.get("category", "")),
            " ".join(str(t) for t in (item.get("tags") or [])),
        ]
    ).lower()
    pts = 0
    tags_lower = {str(t).lower() for t in (item.get("tags") or [])}
    cat_lower = str(item.get("category", "")).lower()
    for raw in terms:
        term = raw.strip().lower()
        if not term:
            continue
        if term == cat_lower:
            pts += 4
        elif term in tags_lower:
            pts += 3
        elif term in haystack:
            pts += 1
        else:
            return -1
    return pts


class LocalSFXLibrary(BaseTool):
    """Offline commercial-safe SFX search and frame-accurate cue-sheet video mixer."""

    name = "local_sfx_library"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "audio_processing"
    provider = "local_catalog"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    cost_per_unit = 0.0

    dependencies = ["cmd:ffmpeg", "cmd:ffprobe"]
    agent_skills = ["sound-effects", "ffmpeg"]

    capabilities = [
        "sfx_search",
        "foley_lookup",
        "ambience_loop_mix",
        "cue_sheet_mix",
    ]
    best_for = [
        "zero-cost offline search across 2,605 CC0/Mixkit normalized 48kHz Foley, ambience, impact, and transition SFX",
        "mixing timed or looped SFX cues onto H3/Remotion/HyperFrames videos with lossless video stream copy",
    ]
    fallback = "audio_mixer"
    fallback_tools = ["audio_mixer", "freesound_music"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=256,
        vram_mb=0,
        disk_mb=100,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["search", "get", "cue_mix"],
                "default": "search",
            },
            "query": {
                "type": "string",
                "description": "Space-separated search keywords (all terms must match id, category, or tags).",
            },
            "category": {
                "type": "string",
                "enum": [
                    "ambience",
                    "foley",
                    "impact",
                    "transition",
                    "ui",
                    "animal",
                    "sci-fi",
                    "magic",
                    "music",
                    "misc",
                ],
                "description": "Optional category filter.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Additional required tag keywords.",
            },
            "min_duration": {
                "type": "number",
                "minimum": 0.0,
                "description": "Minimum clip duration in seconds.",
            },
            "max_duration": {
                "type": "number",
                "minimum": 0.0,
                "description": "Maximum clip duration in seconds.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 10,
            },
            "sfx_id": {
                "type": "string",
                "description": "Exact catalog id for operation='get'.",
            },
            "video_path": {
                "type": "string",
                "description": "Input video file for operation='cue_mix'.",
            },
            "base_audio": {
                "type": "string",
                "enum": ["keep", "mute"],
                "default": "keep",
                "description": "Keep or mute the input video's existing audio stream during cue_mix.",
            },
            "cues": {
                "type": "array",
                "description": "Timed SFX cues for operation='cue_mix'.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "file_path": {"type": "string"},
                        "start": {"type": "number", "minimum": 0.0, "default": 0.0},
                        "duration": {"type": "number", "minimum": 0.02},
                        "loop": {"type": "boolean", "default": False},
                        "gain_db": {"type": "number", "default": -6.0},
                        "fade_in": {"type": "number", "minimum": 0.0, "default": 0.0},
                        "fade_out": {"type": "number", "minimum": 0.0, "default": 0.0},
                    },
                },
            },
            "output_path": {
                "type": "string",
                "description": "Destination file path for operation='get' or 'cue_mix'.",
            },
            "library_dir": {
                "type": "string",
                "description": "Optional override directory containing catalog.json and library/.",
            },
        },
    }

    def get_status(self) -> ToolStatus:
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            return ToolStatus.UNAVAILABLE
        root = resolve_sfx_library_dir()
        if not (root / "catalog.json").is_file():
            return ToolStatus.UNAVAILABLE
        return ToolStatus.AVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    @staticmethod
    def _load_catalog(root: Path) -> list[dict[str, Any]]:
        cat_path = root / "catalog.json"
        if not cat_path.is_file():
            raise FileNotFoundError(
                f"SFX catalog not found at {cat_path}. Set LOCAL_SFX_LIBRARY_DIR or populate .local/sfx-library."
            )
        raw = json.loads(cat_path.read_text(encoding="utf-8"))
        return list(raw.get("items") or [])

    @staticmethod
    def _enrich_item(root: Path, item: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(item)
        rel = item.get("file") or ""
        full_path = (root / rel).resolve() if rel else None
        enriched["file_path"] = str(full_path) if full_path else None
        enriched["exists"] = bool(full_path and full_path.is_file())
        return enriched

    @staticmethod
    def _probe_video(path: Path) -> tuple[float, bool]:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout or "{}")
        dur = float((data.get("format") or {}).get("duration") or 0.0)
        has_audio = any(
            s.get("codec_type") == "audio" for s in (data.get("streams") or [])
        )
        return dur, has_audio

    @staticmethod
    def _probe_audio_dur(path: Path) -> float:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout or "{}")
        return float((data.get("format") or {}).get("duration") or 0.0)

    def _run_cue_mix(
        self, root: Path, items: list[dict[str, Any]], inputs: dict[str, Any]
    ) -> ToolResult:
        vid_raw = inputs.get("video_path")
        out_raw = inputs.get("output_path")
        cues = inputs.get("cues") or []
        if not vid_raw:
            return ToolResult(success=False, error="video_path is required for cue_mix.")
        if not out_raw:
            return ToolResult(success=False, error="output_path is required for cue_mix.")
        if not cues:
            return ToolResult(success=False, error="cues must be a non-empty list for cue_mix.")

        video_path = Path(str(vid_raw)).expanduser().resolve()
        if not video_path.is_file():
            return ToolResult(success=False, error=f"video_path not found: {video_path}")
        out_path = Path(str(out_raw)).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        video_dur, has_audio = self._probe_video(video_path)
        if str(inputs.get("base_audio") or "keep") == "mute":
            has_audio = False
        by_id = {str(it["id"]): it for it in items}

        args = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path)]
        if not has_audio:
            args += ["-f", "lavfi", "-i", f"anullsrc=r={FFMPEG_SR}:cl=stereo"]
            next_input = 2
        else:
            next_input = 1

        filters: list[str] = []
        used_items: list[dict[str, Any]] = []
        mixed_labels: list[str] = ["[base]"]
        base_lbl = "0:a" if has_audio else "1:a"
        filters.append(
            f"[{base_lbl}]apad=whole_dur={video_dur:.3f},"
            f"atrim=0:{video_dur:.3f},asetpts=PTS-STARTPTS[base]"
        )

        for idx, cue in enumerate(cues):
            if cue.get("file_path"):
                c_path = Path(str(cue["file_path"])).expanduser().resolve()
                c_item = None
            elif cue.get("id"):
                c_item = by_id.get(str(cue["id"]))
                if c_item is None:
                    return ToolResult(
                        success=False,
                        error=f"SFX id {cue['id']!r} not found in catalog.",
                    )
                c_path = (root / str(c_item["file"])).resolve()
            else:
                return ToolResult(
                    success=False,
                    error=f"Cue {idx} must specify either 'id' or 'file_path'.",
                )
            if not c_path.is_file():
                return ToolResult(
                    success=False, error=f"SFX audio file missing on disk: {c_path}"
                )

            if cue.get("loop"):
                args += ["-stream_loop", "-1"]
            args += ["-i", str(c_path)]

            start = max(0.0, float(cue.get("start", 0.0)))
            gain_db = float(cue.get("gain_db", -6.0))
            fade_in = max(0.0, float(cue.get("fade_in", 0.0)))
            fade_out = max(0.0, float(cue.get("fade_out", 0.0)))
            dur_val = cue.get("duration")
            if dur_val is None:
                dur = (
                    max(0.05, video_dur - start)
                    if cue.get("loop")
                    else self._probe_audio_dur(c_path)
                )
            else:
                dur = float(dur_val)

            parts = [f"atrim=0:{dur:.3f}", "asetpts=PTS-STARTPTS"]
            if abs(gain_db) > 1e-4:
                parts.append(f"volume={gain_db:.2f}dB")
            if fade_in > 0:
                parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
            if fade_out > 0:
                fo = min(fade_out, dur)
                parts.append(f"afade=t=out:st={max(0.0, dur - fo):.3f}:d={fo:.3f}")
            parts.append(f"adelay={int(round(start * 1000))}:all=1")
            filters.append(f"[{next_input}:a]{','.join(parts)}[c{idx}]")
            mixed_labels.append(f"[c{idx}]")
            if c_item is not None:
                used_items.append(c_item)
            next_input += 1

        filters.append(
            f"{''.join(mixed_labels)}amix=inputs={len(mixed_labels)}:duration=first:"
            "dropout_transition=0:normalize=0[premix]"
        )
        filters.append("[premix]alimiter=limit=0.95[aout]")

        cmd = args + [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(FFMPEG_SR),
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_path.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()
            return ToolResult(success=False, error=f"ffmpeg cue_mix failed: {detail}")

        attr_path = out_path.with_name(f"{out_path.stem}.attributions.md")
        req_attr = [it for it in used_items if it.get("attribution_required")]
        lines = [f"# Attributions for {out_path.name}\n"]
        if not req_attr:
            lines.append("All cues used carry CC0 / attribution-free commercial licenses.\n")
        else:
            for it in req_attr:
                lines.append(
                    f"- {it.get('id')} — {it.get('author')} — {it.get('license')} — {it.get('source_url')}"
                )
        attr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        return ToolResult(
            success=True,
            data={
                "operation": "cue_mix",
                "output_path": str(out_path),
                "attributions_path": str(attr_path),
                "cue_count": len(cues),
                "cues_used": [it.get("id") for it in used_items],
            },
            artifacts=[str(out_path), str(attr_path)],
            cost_usd=0.0,
        )

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            root = resolve_sfx_library_dir(inputs.get("library_dir"))
            items = self._load_catalog(root)
            op = str(inputs.get("operation") or "search").strip()

            if op == "get":
                sfx_id = str(inputs.get("sfx_id") or "").strip()
                if not sfx_id:
                    return ToolResult(
                        success=False, error="sfx_id is required for operation='get'."
                    )
                found = next((it for it in items if it.get("id") == sfx_id), None)
                if found is None:
                    return ToolResult(
                        success=False, error=f"SFX id {sfx_id!r} not found."
                    )
                enriched = self._enrich_item(root, found)
                artifacts: list[str] = []
                if inputs.get("output_path") and enriched["exists"]:
                    dst = Path(str(inputs["output_path"])).expanduser().resolve()
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(enriched["file_path"], dst)
                    enriched["copied_to"] = str(dst)
                    artifacts.append(str(dst))
                return ToolResult(
                    success=True,
                    data={"operation": "get", "item": enriched},
                    artifacts=artifacts,
                    duration_seconds=round(time.monotonic() - t0, 3),
                )

            if op == "search":
                q_terms = str(inputs.get("query") or "").split()
                tag_terms = [str(t) for t in (inputs.get("tags") or [])]
                terms = q_terms + tag_terms
                cat = inputs.get("category")
                min_d = inputs.get("min_duration")
                max_d = inputs.get("max_duration")
                limit = int(inputs.get("limit", 10))

                scored: list[tuple[int, dict[str, Any]]] = []
                for it in items:
                    if cat and it.get("category") != cat:
                        continue
                    dur = float(it.get("duration_sec", 0.0))
                    if min_d is not None and dur < float(min_d):
                        continue
                    if max_d is not None and dur > float(max_d):
                        continue
                    pts = _score_sfx_item(it, terms) if terms else 0
                    if pts < 0:
                        continue
                    scored.append((pts, it))

                scored.sort(
                    key=lambda pair: (
                        -pair[0],
                        float(pair[1].get("duration_sec", 0.0)),
                        str(pair[1].get("id", "")),
                    )
                )
                results = [self._enrich_item(root, it) for _, it in scored[:limit]]
                return ToolResult(
                    success=True,
                    data={
                        "operation": "search",
                        "total_matches": len(scored),
                        "returned": len(results),
                        "items": results,
                    },
                    duration_seconds=round(time.monotonic() - t0, 3),
                )

            if op == "cue_mix":
                res = self._run_cue_mix(root, items, inputs)
                res.duration_seconds = round(time.monotonic() - t0, 3)
                return res

            return ToolResult(
                success=False,
                error=f"Invalid operation {op!r}; expected 'search', 'get', or 'cue_mix'.",
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )
