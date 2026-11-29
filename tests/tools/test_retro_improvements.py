"""Tests for retrospective video production improvements."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lib.checkpoint import (
    CheckpointValidationError,
    init_project,
    log_decision,
    write_checkpoint,
)
from tests.contracts.test_phase0_contracts import sample_artifact
from tools.analysis.clip_qc import ClipQC
from tools.analysis.media_diagnose import MediaDiagnose
from tools.analysis.transcriber import Transcriber
from tools.audio.fal_elevenlabs_music import FalElevenLabsMusic
from tools.audio.voice_library import VoiceLibrary
from tools.tool_registry import ToolRegistry
from tools.video.video_compose import VideoCompose


def _run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _make_solid_clip(
    dest: Path,
    *,
    color: str = "navy",
    duration: float = 2.0,
    size: str = "320x180",
    freq: int = 440,
) -> Path:
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={size}:r=24:d={duration}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=48000:duration={duration}",
            "-af",
            "volume=0.35",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(dest),
        ]
    )
    return dest


def _make_wav(dest: Path, duration: float = 1.5, freq: int = 220) -> Path:
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:sample_rate=48000:duration={duration}",
            "-af",
            "volume=0.25",
            "-c:a",
            "pcm_s16le",
            str(dest),
        ]
    )
    return dest


def test_basetool_validation_catches_wrong_key_with_hint() -> None:
    res = Transcriber().execute({"audio_path": "x.wav"})
    assert res.success is False
    assert "input_path" in (res.error or "")
    assert "audio_path" in (res.error or "")
    assert "did you mean" in (res.error or "")


def test_basetool_validation_catches_empty_dict_and_non_dict() -> None:
    empty_res = Transcriber().execute({})
    assert empty_res.success is False
    assert "input_path" in (empty_res.error or "")

    bad_type = Transcriber().execute(["not", "a", "dict"])  # type: ignore[arg-type]
    assert bad_type.success is False
    assert "requires a dict" in (bad_type.error or "")


def test_basetool_preserves_custom_missing_required_error(monkeypatch) -> None:
    monkeypatch.setenv("FAL_KEY", "test-key")
    res = FalElevenLabsMusic().execute({"prompt": "piano"})
    assert res.success is False
    assert res.error == "duration_seconds is required"


def test_media_diagnose_detects_scdet_cut_on_long_clip(tmp_path: Path) -> None:
    # 140+ frames ensures stride > 1 (where the old MAD check skipped).
    part1 = _make_solid_clip(tmp_path / "p1.mp4", color="navy", duration=3.0)
    part2 = _make_solid_clip(tmp_path / "p2.mp4", color="orange", duration=3.0)
    joined = tmp_path / "joined_144f.mp4"
    concat_txt = tmp_path / "concat.txt"
    concat_txt.write_text(f"file '{part1.as_posix()}'\nfile '{part2.as_posix()}'\n")
    _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(joined)])

    res = MediaDiagnose().execute({"input_path": str(joined)})
    assert res.success, res.error
    codes = {f["code"] for f in res.data["findings"]}
    assert "intra_clip_hard_cut" in codes
    assert len(res.data["metrics"]["scene_cuts"]) >= 1


def test_media_diagnose_detects_premature_tail_black(tmp_path: Path) -> None:
    part1 = _make_solid_clip(tmp_path / "bright.mp4", color="teal", duration=2.0)
    part2 = _make_solid_clip(tmp_path / "tail_black.mp4", color="black", duration=0.4)
    joined = tmp_path / "tail_black_clip.mp4"
    concat_txt = tmp_path / "concat_black.txt"
    concat_txt.write_text(f"file '{part1.as_posix()}'\nfile '{part2.as_posix()}'\n")
    _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(joined)])

    res = MediaDiagnose().execute({"input_path": str(joined)})
    assert res.success, res.error
    codes = {f["code"] for f in res.data["findings"]}
    assert "premature_tail_black" in codes


def test_clip_qc_end_to_end_and_registry(tmp_path: Path) -> None:
    clean = _make_solid_clip(tmp_path / "sc_01.mp4", color="steelblue", duration=2.0)
    p_a = _make_solid_clip(tmp_path / "cut_a.mp4", color="navy", duration=2.0)
    p_b = _make_solid_clip(tmp_path / "cut_b.mp4", color="orange", duration=2.0)
    hard_cut = tmp_path / "sc_02.mp4"
    cfile = tmp_path / "c.txt"
    cfile.write_text(f"file '{p_a.as_posix()}'\nfile '{p_b.as_posix()}'\n")
    _run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(cfile), "-c", "copy", str(hard_cut)])

    out_dir = tmp_path / "qc_out"
    res = ClipQC().execute(
        {
            "clips": [
                {"path": str(clean), "scene_id": "sc_01"},
                {"path": str(hard_cut), "scene_id": "sc_02"},
            ],
            "output_dir": str(out_dir),
            "build_contact_sheet": True,
            "build_rough_cut": True,
        }
    )
    assert res.success, res.error
    data = res.data
    assert (out_dir / "qc_report.json").is_file()
    assert data["summary"]["total_clips"] == 2
    assert data["summary"]["clips_needing_reroll"] == ["sc_02"]

    by_id = {c["scene_id"]: c for c in data["clips"]}
    assert by_id["sc_01"]["recommendation"] == "pass"
    assert by_id["sc_02"]["recommendation"] == "reroll"
    assert set(by_id["sc_01"]["frames"]) == {"start", "mid", "end"}
    for fp in by_id["sc_01"]["frames"].values():
        assert Path(fp).is_file() and Path(fp).stat().st_size > 0

    assert len(data["contact_sheets"]) == 1
    sheet = Path(data["contact_sheets"][0])
    assert sheet.is_file() and sheet.stat().st_size > 1000

    rough = Path(data["rough_cut_path"])
    assert rough.is_file()
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=height",
            "-of",
            "csv=p=0",
            str(rough),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(probe.stdout.strip()) <= 540

    reg = ToolRegistry()
    reg.discover()
    assert reg.get("clip_qc") is not None


def test_voice_library_list_save_and_registry(tmp_path: Path, monkeypatch) -> None:
    vdir = tmp_path / "voice_lib"
    monkeypatch.setenv("VOICE_LIBRARY_DIR", str(vdir))
    vl = VoiceLibrary()
    assert vl.get_status().value == "unavailable"

    empty_list = vl.execute({"operation": "list"})
    assert empty_list.success
    assert empty_list.data["voice_count"] == 0

    wav = _make_wav(tmp_path / "narrator_sample.wav", duration=1.5)
    saved = vl.execute(
        {
            "operation": "save",
            "source_path": str(wav),
            "voice_name": "hero_narrator",
            "role": "narrator",
            "language": "zh-CN",
            "seed": 3029,
        }
    )
    assert saved.success, saved.error
    assert (vdir / "hero_narrator.wav").is_file()
    assert (vdir / "MANIFEST.json").is_file()
    assert vl.get_status().value == "available"

    listed = vl.execute({"operation": "list"})
    assert listed.success
    assert listed.data["voice_count"] == 1
    v = listed.data["voices"][0]
    assert v["voice_id"] == "hero_narrator"
    assert v["role"] == "narrator"
    assert v["seed"] == 3029
    assert v["duration_seconds"] is not None and v["duration_seconds"] > 1.0

    reg = ToolRegistry()
    reg.discover()
    assert reg.get("voice_library") is not None


def test_final_review_atelier_subtitles_lufs_and_abrupt_silence(tmp_path: Path) -> None:
    # Build 6s clip with active audio and a 0.75s hard silence hole at 2.5s-3.25s.
    mp4 = tmp_path / "silence_cliff.mp4"
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x240:r=24:d=6",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=6",
            "-af",
            "volume='if(between(t,2.5,3.25),0,0.4)':eval=frame",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(mp4),
        ]
    )
    props_path = tmp_path / "props.json"
    props_path.write_text(
        json.dumps(
            {
                "fps": 24,
                "subtitleCues": [
                    {"startFrame": 12, "endFrame": 48, "text": "第一句旁白测试"},
                    {"startFrame": 60, "endFrame": 100, "text": "第二句旁白测试"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    review = VideoCompose()._run_final_review(
        mp4,
        edit_decisions={
            "version": "1.0",
            "render_runtime": "remotion",
            "composition_mode": "atelier",
            "subtitles": {"enabled": True},
            "bespoke": {"props_path": str(props_path)},
            "cuts": [{"id": "c1", "source": "x", "in_seconds": 0, "out_seconds": 6}],
        },
    )
    sub_chk = review["checks"]["subtitle_check"]
    assert sub_chk["subtitles_present"] is True
    assert sub_chk["source_kind"] == "atelier_props"
    assert sub_chk["cue_count"] == 2
    assert sub_chk["issues"] == []

    aud_chk = review["checks"]["audio_spotcheck"]
    assert isinstance(aud_chk.get("integrated_lufs"), float)
    assert isinstance(aud_chk.get("true_peak_dbtp"), float)
    assert len(aud_chk.get("abrupt_silence_drops") or []) >= 1
    assert any("Abrupt mid-track silence drop" in i for i in aud_chk["issues"])


def test_checkpoint_log_decision_and_review_guards(tmp_path: Path) -> None:
    init_project("demo", title="Demo", pipeline_type="framework-smoke", pipeline_dir=tmp_path)
    art_dir = tmp_path / "demo" / "artifacts"
    (art_dir / "decision_log.json").write_text(
        json.dumps({"version": "1.0", "project_id": "demo", "decisions": []}),
        encoding="utf-8",
    )

    d1 = log_decision(
        tmp_path,
        "demo",
        stage="proposal",
        category="voice_selection",
        subject="Narration TTS voice",
        options_considered=[
            {"option_id": "seed_919", "label": "Seed 919", "score": 0.9, "reason": "Warm baritone"},
            {"option_id": "seed_101", "label": "Seed 101", "score": 0.7, "reason": "Lighter tone"},
        ],
        selected="seed_919",
        reason="Initial sample selection",
    )
    assert d1["decision_id"] == "d-001"

    d2 = log_decision(
        tmp_path,
        "demo",
        stage="compose",
        category="voice_selection",
        subject="Narration TTS voice",
        options_considered=[
            {"option_id": "seed_3029", "label": "Seed 3029", "score": 0.95, "reason": "96 Hz cinema gravitas"},
        ],
        selected="seed_3029",
        reason="User requested deeper cinematic voice",
    )
    assert d2["decision_id"] == "d-002"
    superseded = [o for o in d2["options_considered"] if o["option_id"] == "seed_919"]
    assert len(superseded) == 1
    assert "Superseded" in superseded[0]["rejected_because"]

    root_log = json.loads((tmp_path / "demo" / "decision_log.json").read_text())
    art_log = json.loads((art_dir / "decision_log.json").read_text())
    assert root_log == art_log
    assert len(root_log["decisions"]) == 2

    with pytest.raises(CheckpointValidationError, match="non-empty"):
        write_checkpoint(
            tmp_path,
            "demo",
            "research",
            "awaiting_human",
            {"research_brief": sample_artifact("research_brief")},
            pipeline_type="framework-smoke",
            review={},
        )

    with pytest.raises(CheckpointValidationError, match="require_review=True"):
        write_checkpoint(
            tmp_path,
            "demo",
            "research",
            "awaiting_human",
            {"research_brief": sample_artifact("research_brief")},
            pipeline_type="framework-smoke",
            require_review=True,
        )

    cp = write_checkpoint(
        tmp_path,
        "demo",
        "research",
        "awaiting_human",
        {"research_brief": sample_artifact("research_brief")},
        pipeline_type="framework-smoke",
        review={"status": "passed", "rounds": 1, "checks_performed": ["schema"]},
    )
    assert cp.is_file()
