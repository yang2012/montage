"""Multi-shot narrative continuity lock checker, last-frame extractor, and cut-window previewer.

Ports drama's `sequence.py` continuity workflow into OpenMontage:
- `draft_link`: Proposes continuity `locks` and `allowed_changes` by comparing
  upstream `end_state` with downstream `start_state`.
- `check`: Validates acyclic shot-link DAG topology, verifies locked state keys
  remain invariant across cuts, and flags unapproved state drift.
- `extract_last_frame`: Extracts the exact conditioned out-point frame as a
  lossless PNG to feed downstream `<Picture 1>` / I2V conditioning.
- `preview`: Renders normalized `640x640` 24fps stereo AAC `scene.mp4` and
  `cuts.mp4` (`edge_seconds` around every cut) + `manifest.json` so human or
  agent reviewers can inspect cut-point motion, lighting, and audio continuity.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _probe_video_duration(path: Path) -> float:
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
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"ffprobe failed on {path}: {(proc.stderr or '').strip()}"
        )
    return float(proc.stdout.strip())


def _has_audio_stream(path: Path) -> bool:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and bool(proc.stdout.strip())


def _detect_cycle(shot_ids: list[str], links: list[dict[str, Any]]) -> list[str] | None:
    adj: dict[str, list[str]] = {sid: [] for sid in shot_ids}
    for link in links:
        u = str(link.get("from_shot_id") or "")
        v = str(link.get("to_shot_id") or "")
        adj.setdefault(u, []).append(v)

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def dfs(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for nxt in adj.get(node, []):
            st = state.get(nxt, 0)
            if st == 1:
                idx = stack.index(nxt)
                return stack[idx:] + [nxt]
            if st == 0:
                cyc = dfs(nxt)
                if cyc is not None:
                    return cyc
        stack.pop()
        state[node] = 2
        return None

    for sid in list(adj.keys()):
        if state.get(sid, 0) == 0:
            cyc = dfs(sid)
            if cyc is not None:
                return cyc
    return None


class ShotContinuity(BaseTool):
    """Shot-to-shot continuity lock validator, frame extractor, and cut previewer."""

    name = "shot_continuity"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "video_post"
    provider = "ffmpeg"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC

    dependencies = ["cmd:ffmpeg", "cmd:ffprobe"]
    agent_skills = ["ffmpeg"]

    capabilities = [
        "continuity_lock_check",
        "continuity_link_draft",
        "extract_last_frame",
        "cut_window_preview",
    ]
    best_for = [
        "enforcing wardrobe, prop, lighting, and screen-direction locks across multi-shot narrative cuts",
        "extracting exact out-point frames for downstream reference conditioning",
        "rendering 640x640 cut-window review reels (cuts.mp4 + scene.mp4)",
    ]
    fallback = "video_stitch"
    fallback_tools = ["video_stitch", "video_trimmer"]

    resource_profile = ResourceProfile(
        cpu_cores=2,
        ram_mb=512,
        vram_mb=0,
        disk_mb=200,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "required": ["operation"],
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["check", "draft_link", "extract_last_frame", "preview"],
                "default": "check",
                "description": "Continuity operation to run.",
            },
            "shots": {
                "type": "array",
                "description": "Ordered shot records with shot_id, optional video_path/in_sec/out_sec, start_state, and end_state.",
                "items": {
                    "type": "object",
                    "required": ["shot_id"],
                    "properties": {
                        "shot_id": {"type": "string"},
                        "video_path": {"type": "string"},
                        "in_sec": {"type": "number", "minimum": 0.0},
                        "out_sec": {"type": "number", "minimum": 0.0},
                        "start_state": {"type": "object"},
                        "end_state": {"type": "object"},
                    },
                },
            },
            "links": {
                "type": "array",
                "description": "Directed continuity links with from_shot_id, to_shot_id, locks, and allowed_changes.",
                "items": {
                    "type": "object",
                    "required": ["from_shot_id", "to_shot_id"],
                    "properties": {
                        "from_shot_id": {"type": "string"},
                        "to_shot_id": {"type": "string"},
                        "locks": {"type": "array", "items": {"type": "string"}},
                        "allowed_changes": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                },
            },
            "video_path": {
                "type": "string",
                "description": "Source video clip for operation='extract_last_frame'.",
            },
            "at_sec": {
                "type": "number",
                "minimum": 0.0,
                "description": "Optional timestamp in seconds for operation='extract_last_frame' (defaults to exact clip end).",
            },
            "output_image_path": {
                "type": "string",
                "description": "Destination PNG path for operation='extract_last_frame'.",
            },
            "output_dir": {
                "type": "string",
                "description": "Destination directory for operation='preview' (writes scene.mp4, cuts.mp4, manifest.json).",
            },
            "edge_seconds": {
                "type": "number",
                "minimum": 0.4,
                "maximum": 5.0,
                "default": 2.0,
                "description": "Seconds before and after each cut included in cuts.mp4.",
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
    def _run_draft_link(shots: list[dict[str, Any]]) -> ToolResult:
        if len(shots) < 2:
            return ToolResult(
                success=False,
                error="draft_link requires at least 2 shots in 'shots'.",
            )
        drafted: list[dict[str, Any]] = []
        for up, down in zip(shots[:-1], shots[1:]):
            end_st = up.get("end_state") or {}
            start_st = down.get("start_state") or {}
            all_keys = sorted(set(end_st.keys()) | set(start_st.keys()))
            locks: list[str] = []
            allowed: list[str] = []
            missing: list[str] = []
            for k in all_keys:
                if k in end_st and k in start_st:
                    if end_st[k] == start_st[k]:
                        locks.append(k)
                    else:
                        allowed.append(k)
                else:
                    missing.append(k)
            drafted.append(
                {
                    "from_shot_id": up["shot_id"],
                    "to_shot_id": down["shot_id"],
                    "locks": locks,
                    "allowed_changes": allowed,
                    "incomplete_keys": missing,
                }
            )
        return ToolResult(
            success=True,
            data={"draft_links": drafted, "link_count": len(drafted)},
        )

    @staticmethod
    def _run_check(
        shots: list[dict[str, Any]], links: list[dict[str, Any]]
    ) -> ToolResult:
        if not shots:
            return ToolResult(
                success=False, error="check requires a non-empty 'shots' list."
            )
        shot_map: dict[str, dict[str, Any]] = {}
        for s in shots:
            sid = str(s.get("shot_id") or "").strip()
            if not sid:
                return ToolResult(
                    success=False, error="Every item in 'shots' must have a shot_id."
                )
            if sid in shot_map:
                return ToolResult(
                    success=False, error=f"Duplicate shot_id {sid!r} in 'shots'."
                )
            shot_map[sid] = s

        effective_links = list(links)
        if not effective_links and len(shots) >= 2:
            for up, down in zip(shots[:-1], shots[1:]):
                end_st = up.get("end_state") or {}
                effective_links.append(
                    {
                        "from_shot_id": up["shot_id"],
                        "to_shot_id": down["shot_id"],
                        "locks": sorted(end_st.keys()),
                        "allowed_changes": [],
                    }
                )

        cycle = _detect_cycle(list(shot_map.keys()), effective_links)
        violations: list[dict[str, Any]] = []
        if cycle is not None:
            violations.append(
                {
                    "code": "continuity_graph_cycle",
                    "severity": "FAIL",
                    "cycle": cycle,
                    "message": f"Continuity links contain a cycle: {' -> '.join(cycle)}",
                }
            )

        for link in effective_links:
            u_id = str(link.get("from_shot_id") or "")
            v_id = str(link.get("to_shot_id") or "")
            if u_id not in shot_map or v_id not in shot_map:
                violations.append(
                    {
                        "code": "unknown_shot_reference",
                        "severity": "FAIL",
                        "from_shot_id": u_id,
                        "to_shot_id": v_id,
                        "message": f"Link {u_id!r} -> {v_id!r} references an unknown shot_id.",
                    }
                )
                continue

            up_end = shot_map[u_id].get("end_state") or {}
            down_start = shot_map[v_id].get("start_state") or {}
            locks = set(link.get("locks") or [])
            allowed = set(link.get("allowed_changes") or [])

            overlap = sorted(locks & allowed)
            if overlap:
                violations.append(
                    {
                        "code": "conflicting_lock_and_change",
                        "severity": "FAIL",
                        "from_shot_id": u_id,
                        "to_shot_id": v_id,
                        "keys": overlap,
                        "message": f"Keys {overlap} appear in both locks and allowed_changes on {u_id} -> {v_id}.",
                    }
                )

            for key in sorted(locks):
                if key not in up_end or key not in down_start:
                    violations.append(
                        {
                            "code": "missing_locked_state_key",
                            "severity": "FAIL",
                            "from_shot_id": u_id,
                            "to_shot_id": v_id,
                            "key": key,
                            "message": f"Locked key {key!r} missing on {u_id}.end_state or {v_id}.start_state.",
                        }
                    )
                elif up_end[key] != down_start[key]:
                    violations.append(
                        {
                            "code": "locked_state_drift",
                            "severity": "FAIL",
                            "from_shot_id": u_id,
                            "to_shot_id": v_id,
                            "key": key,
                            "expected": up_end[key],
                            "actual": down_start[key],
                            "message": (
                                f"Locked continuity key {key!r} drifted across {u_id} -> {v_id}: "
                                f"{up_end[key]!r} != {down_start[key]!r}."
                            ),
                        }
                    )

            shared_keys = (set(up_end.keys()) & set(down_start.keys())) - locks - allowed
            for key in sorted(shared_keys):
                if up_end[key] != down_start[key]:
                    violations.append(
                        {
                            "code": "undeclared_state_change",
                            "severity": "WARN",
                            "from_shot_id": u_id,
                            "to_shot_id": v_id,
                            "key": key,
                            "expected": up_end[key],
                            "actual": down_start[key],
                            "message": (
                                f"State key {key!r} changed ({up_end[key]!r} -> {down_start[key]!r}) "
                                f"across {u_id} -> {v_id} without being listed in allowed_changes."
                            ),
                        }
                    )

        has_fail = any(v["severity"] == "FAIL" for v in violations)
        verdict = "FAIL" if has_fail else ("WARN" if violations else "PASS")
        return ToolResult(
            success=True,
            data={
                "verdict": verdict,
                "passed": not has_fail,
                "shot_count": len(shots),
                "link_count": len(effective_links),
                "violation_count": len(violations),
                "violations": violations,
            },
        )

    @staticmethod
    def _run_extract_last_frame(inputs: dict[str, Any]) -> ToolResult:
        vid_raw = inputs.get("video_path")
        if not vid_raw:
            return ToolResult(
                success=False,
                error="video_path is required for operation='extract_last_frame'.",
            )
        vid_path = Path(str(vid_raw)).expanduser().resolve()
        if not vid_path.is_file():
            return ToolResult(
                success=False, error=f"video_path does not exist: {vid_path}"
            )

        dur = _probe_video_duration(vid_path)
        at_sec = inputs.get("at_sec")
        target_sec = (
            min(max(0.0, float(at_sec)), max(0.0, dur - 0.042))
            if at_sec is not None
            else max(0.0, dur - 0.045)
        )

        out_raw = inputs.get("output_image_path")
        out_png = (
            Path(str(out_raw)).expanduser().resolve()
            if out_raw
            else vid_path.with_name(f"{vid_path.stem}_last_frame.png")
        )
        out_png.parent.mkdir(parents=True, exist_ok=True)

        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{target_sec:.4f}",
                "-i",
                str(vid_path),
                "-frames:v",
                "1",
                str(out_png),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_png.is_file():
            # Fallback via -sseof -0.05 for short GOP edge cases
            proc2 = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-sseof",
                    "-0.06",
                    "-i",
                    str(vid_path),
                    "-frames:v",
                    "1",
                    str(out_png),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc2.returncode != 0 or not out_png.is_file():
                detail = (proc2.stderr or proc.stderr or "").strip()
                return ToolResult(
                    success=False,
                    error=f"Failed to extract frame from {vid_path}: {detail}",
                )

        return ToolResult(
            success=True,
            data={
                "image_path": str(out_png),
                "source_video_path": str(vid_path),
                "sampled_at_sec": round(target_sec, 4),
                "sha256": _sha256_file(out_png),
            },
            artifacts=[str(out_png)],
        )

    @staticmethod
    def _normalize_segment_to_640(
        src: Path,
        dest: Path,
        *,
        in_sec: float,
        out_sec: float,
    ) -> None:
        dur = max(0.08, out_sec - in_sec)
        has_audio = _has_audio_stream(src)
        vf = (
            "fps=24,scale=640:640:force_original_aspect_ratio=decrease,"
            "pad=640:640:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
        )
        if has_audio:
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{in_sec:.4f}",
                "-t",
                f"{dur:.4f}",
                "-i",
                str(src),
                "-vf",
                vf,
                "-af",
                "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                str(dest),
            ]
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{in_sec:.4f}",
                "-t",
                f"{dur:.4f}",
                "-i",
                str(src),
                "-f",
                "lavfi",
                "-t",
                f"{dur:.4f}",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "160k",
                "-shortest",
                str(dest),
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dest.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Segment normalization failed for {src}: {detail}")

    @staticmethod
    def _concat_mp4_list(segments: list[Path], dest: Path, tmp_root: Path) -> None:
        list_file = tmp_root / f"concat_{dest.stem}.txt"
        lines = [
            "file '" + str(seg).replace("'", "'\\''") + "'" for seg in segments
        ]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                str(dest),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not dest.is_file():
            detail = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"Concat assembly failed for {dest}: {detail}")

    def _run_preview(self, inputs: dict[str, Any]) -> ToolResult:
        shots = inputs.get("shots") or []
        if len(shots) < 2:
            return ToolResult(
                success=False,
                error="preview requires at least 2 shots with 'video_path'.",
            )
        edge_sec = float(inputs.get("edge_seconds", 2.0))
        out_dir_raw = inputs.get("output_dir")
        out_dir = (
            Path(str(out_dir_raw)).expanduser().resolve()
            if out_dir_raw
            else Path(tempfile.mkdtemp(prefix="shot_continuity_preview_"))
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        resolved_shots: list[dict[str, Any]] = []
        for s in shots:
            vraw = s.get("video_path")
            if not vraw:
                return ToolResult(
                    success=False,
                    error=f"Shot {s.get('shot_id')!r} is missing 'video_path' for preview.",
                )
            vp = Path(str(vraw)).expanduser().resolve()
            if not vp.is_file():
                return ToolResult(
                    success=False, error=f"video_path does not exist: {vp}"
                )
            clip_dur = _probe_video_duration(vp)
            in_s = max(0.0, float(s.get("in_sec", 0.0)))
            out_s = (
                min(clip_dur, float(s["out_sec"]))
                if s.get("out_sec") is not None
                else clip_dur
            )
            if out_s - in_s < 0.12:
                return ToolResult(
                    success=False,
                    error=f"Shot {s.get('shot_id')!r} active window ({in_s}..{out_s}s) is < 0.12s.",
                )
            resolved_shots.append(
                {
                    "shot_id": str(s["shot_id"]),
                    "video_path": vp,
                    "sha256": _sha256_file(vp),
                    "in_sec": round(in_s, 4),
                    "out_sec": round(out_s, 4),
                    "duration_sec": round(out_s - in_s, 4),
                }
            )

        with tempfile.TemporaryDirectory(prefix="shot_prev_seg_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            full_segs: list[Path] = []
            for idx, item in enumerate(resolved_shots):
                seg_path = tmp_root / f"full_{idx:03d}.mp4"
                self._normalize_segment_to_640(
                    item["video_path"],
                    seg_path,
                    in_sec=item["in_sec"],
                    out_sec=item["out_sec"],
                )
                full_segs.append(seg_path)

            scene_mp4 = out_dir / "scene.mp4"
            self._concat_mp4_list(full_segs, scene_mp4, tmp_root)

            cut_segs: list[Path] = []
            cut_windows: list[dict[str, Any]] = []
            for idx, (up, down) in enumerate(
                zip(resolved_shots[:-1], resolved_shots[1:])
            ):
                up_in = max(up["in_sec"], up["out_sec"] - edge_sec)
                down_out = min(down["out_sec"], down["in_sec"] + edge_sec)
                seg_a = tmp_root / f"cut_{idx:03d}_a.mp4"
                seg_b = tmp_root / f"cut_{idx:03d}_b.mp4"
                self._normalize_segment_to_640(
                    up["video_path"], seg_a, in_sec=up_in, out_sec=up["out_sec"]
                )
                self._normalize_segment_to_640(
                    down["video_path"], seg_b, in_sec=down["in_sec"], out_sec=down_out
                )
                cut_segs.extend([seg_a, seg_b])
                cut_windows.append(
                    {
                        "cut_index": idx,
                        "from_shot_id": up["shot_id"],
                        "to_shot_id": down["shot_id"],
                        "upstream_window_sec": [round(up_in, 3), up["out_sec"]],
                        "downstream_window_sec": [down["in_sec"], round(down_out, 3)],
                    }
                )

            cuts_mp4 = out_dir / "cuts.mp4"
            self._concat_mp4_list(cut_segs, cuts_mp4, tmp_root)

        check_res = self._run_check(shots, inputs.get("links") or [])
        manifest = {
            "scene_preview_path": str(scene_mp4),
            "scene_preview_sha256": _sha256_file(scene_mp4),
            "cuts_preview_path": str(cuts_mp4),
            "cuts_preview_sha256": _sha256_file(cuts_mp4),
            "edge_seconds": edge_sec,
            "shots": [
                {
                    "shot_id": item["shot_id"],
                    "video_path": str(item["video_path"]),
                    "sha256": item["sha256"],
                    "in_sec": item["in_sec"],
                    "out_sec": item["out_sec"],
                    "duration_sec": item["duration_sec"],
                }
                for item in resolved_shots
            ],
            "cut_windows": cut_windows,
            "continuity_check": check_res.data,
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return ToolResult(
            success=True,
            data=manifest,
            artifacts=[str(scene_mp4), str(cuts_mp4), str(manifest_path)],
        )

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        t0 = time.monotonic()
        try:
            op = str(inputs.get("operation") or "check").strip()
            shots = inputs.get("shots") or []
            links = inputs.get("links") or []
            if op == "draft_link":
                res = self._run_draft_link(shots)
            elif op == "check":
                res = self._run_check(shots, links)
            elif op == "extract_last_frame":
                res = self._run_extract_last_frame(inputs)
            elif op == "preview":
                res = self._run_preview(inputs)
            else:
                return ToolResult(
                    success=False,
                    error=f"Invalid operation {op!r}; expected check, draft_link, extract_last_frame, or preview.",
                )
            res.duration_seconds = round(time.monotonic() - t0, 3)
            return res
        except Exception as exc:
            return ToolResult(
                success=False,
                error=str(exc),
                duration_seconds=round(time.monotonic() - t0, 3),
            )
