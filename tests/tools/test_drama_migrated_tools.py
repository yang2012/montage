"""Unit and integration tests for capabilities migrated from drama into OpenMontage.

Covers:
1. H3 prompt CJK/slot lint & 5 + 17k frame grid (`tools._comfyui.h3_prompt_lint`)
2. H3 audio-edge inspection & de-click scene stitching (`h3_scene_stitch`)
3. Deterministic local media signal diagnosis (`media_diagnose`)
4. Multi-shot continuity locks, last-frame extraction, and cut previews (`shot_continuity`)
5. Spark local VoxCPM2 zero-shot TTS rules + `tts_selector` `TTS_LOCAL_MODEL=voxcpm2` pin
6. Spark local FunASR forced timestamp alignment & SRT generation (`spark_funasr_align`)
7. `short-drama` pipeline manifest & stage director skills
"""

from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from lib.pipeline_loader import load_pipeline
from tools._comfyui.h3_prompt_lint import (
    VALID_H3_FRAMES,
    check_h3_reference_labels,
    h3_frame_tier,
    lint_h3_prompt_cjk,
    snap_duration_to_h3_frames,
)
from tools.analysis.media_diagnose import MediaDiagnose
from tools.analysis.spark_funasr_align import (
    SparkFunASRAlign,
    build_srt_from_segments,
    group_words_into_clauses,
)
from tools.audio.tts_selector import TTSSelector
from tools.audio.voxcpm2_local_tts import (
    VoxCPM2LocalTTS,
    split_voxcpm2_clauses,
    validate_voxcpm2_style_and_text,
)
from tools.base_tool import ToolStatus
from tools.video.h3_scene_stitch import H3SceneStitch
from tools.video.shot_continuity import ShotContinuity


def _make_test_clip(
    dest: Path,
    *,
    color: str = "navy",
    duration_sec: float = 1.6,
    silent_head_sec: float = 0.0,
    freq_hz: int = 220,
) -> Path:
    """Create a real 24fps H.264 + AAC test MP4 via ffmpeg lavfi."""
    af = f"volume=0.25"
    if silent_head_sec > 0:
        af = f"volume='if(lt(t,{silent_head_sec:.3f}),0,0.35)':eval=frame"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=320x180:r=24:d={duration_sec}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:sample_rate=48000:duration={duration_sec}",
            "-af",
            af,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return dest


def test_h3_frame_grid_and_cjk_lint():
    assert VALID_H3_FRAMES[0] == 22
    assert VALID_H3_FRAMES[-1] == 362
    assert all((f - 5) % 17 == 0 for f in VALID_H3_FRAMES)
    assert h3_frame_tier(56) == "measured-short"
    assert h3_frame_tier(124) == "trained"
    assert snap_duration_to_h3_frames(5.0)["recommended_frames"] == 124
    assert snap_duration_to_h3_frames(1.0)["recommended_frames"] == 39

    bad_labels = check_h3_reference_labels("Use <Picture 1> and <Picture 3>.", num_images=2, num_videos=0)
    assert bad_labels["valid"] is False
    assert any("<Picture 3>" in e for e in bad_labels["errors"])
    ok_labels = check_h3_reference_labels("Use <Picture 1> and <Video 1>.", num_images=1, num_videos=1)
    assert ok_labels["valid"] is True

    clean_res = lint_h3_prompt_cjk(
        "subject_definitions:\n<Picture 1> is Chen Ye.\n"
        "detailed_description:\nHe turns and says <d>[Chinese] 先把灯关掉。</d>"
    )
    assert clean_res["clean"] is True
    assert clean_res["cjk_chars_outside_dialogue"] == 0

    dirty_res = lint_h3_prompt_cjk(
        "subject_definitions:\n主角站在门口。\n"
        "detailed_description:\nHe opens the door."
    )
    assert dirty_res["clean"] is False
    assert dirty_res["cjk_chars_outside_dialogue"] > 0


def test_h3_scene_stitch_edges_and_assembly(tmp_path):
    clip1 = _make_test_clip(
        tmp_path / "c1.mp4", color="darkblue", duration_sec=1.6, silent_head_sec=0.14, freq_hz=180
    )
    clip2 = _make_test_clip(
        tmp_path / "c2.mp4", color="darkslategray", duration_sec=1.6, silent_head_sec=0.12, freq_hz=190
    )

    tool = H3SceneStitch()
    edge_res = tool.execute({"operation": "check_edges", "clips": [str(clip1), str(clip2)]})
    assert edge_res.success is True, edge_res.error
    assert len(edge_res.data["clips"]) == 2
    assert edge_res.data["clips"][0]["head_silent_run_ms"] >= 80

    out_mp4 = tmp_path / "stitched.mp4"
    stitch_res = tool.execute({
        "operation": "stitch",
        "clips": [str(clip1), str(clip2)],
        "tone_ramp_frames": 12,
        "output_path": str(out_mp4),
    })
    assert stitch_res.success is True, stitch_res.error
    assert out_mp4.is_file()
    assert len(stitch_res.data["seams"]) == 1
    assert stitch_res.data["verdict"] in {"PASS", "WARN"}


def test_media_diagnose_image_video_and_invented_speech(tmp_path):
    diag = MediaDiagnose()

    # 1) All-black image -> FAIL
    black_png = tmp_path / "black.png"
    Image.new("RGB", (256, 256), (0, 0, 0)).save(black_png)
    r_black = diag.execute({"input_path": str(black_png)})
    assert r_black.success is True
    assert r_black.data["verdict"] == "FAIL"
    assert any(f["code"] == "black_or_underexposed_image" for f in r_black.data["findings"])

    # 2) Crisp patterned image -> PASS
    good_png = tmp_path / "good.png"
    img = Image.new("RGB", (256, 256), (90, 100, 115))
    draw = ImageDraw.Draw(img)
    for x in range(0, 256, 16):
        draw.line([(x, 0), (x, 255)], fill=(210, 215, 220), width=2)
    for y in range(0, 256, 16):
        draw.line([(0, y), (255, y)], fill=(40, 50, 60), width=2)
    img.save(good_png)
    r_good = diag.execute({"input_path": str(good_png)})
    assert r_good.success is True
    assert r_good.data["verdict"] == "PASS"

    # 3) Audio with bursty 1kHz speech-band energy when expect_no_dialogue=True -> WARN
    speech_wav = tmp_path / "babble.wav"
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    envelope = ((np.sin(2 * np.pi * 4.0 * t) > 0).astype(np.float32)) * 0.4
    carrier = np.sin(2 * np.pi * 1100.0 * t).astype(np.float32)
    pcm = np.clip(envelope * carrier * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(speech_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    r_speech = diag.execute({"input_path": str(speech_wav), "expect_no_dialogue": True})
    assert r_speech.success is True
    assert any(f["code"] == "possible_invented_speech" for f in r_speech.data["findings"])


def test_shot_continuity_locks_last_frame_and_preview(tmp_path):
    cont = ShotContinuity()
    shots = [
        {
            "shot_id": "s1",
            "start_state": {"wardrobe": "coat", "prop": "key"},
            "end_state": {"wardrobe": "coat", "prop": "key"},
        },
        {
            "shot_id": "s2",
            "start_state": {"wardrobe": "hoodie", "prop": "key"},
            "end_state": {"wardrobe": "hoodie", "prop": "key"},
        },
    ]
    bad_check = cont.execute({
        "operation": "check",
        "shots": shots,
        "links": [{"from_shot_id": "s1", "to_shot_id": "s2", "locks": ["wardrobe"], "allowed_changes": []}],
    })
    assert bad_check.success is True
    assert bad_check.data["verdict"] == "FAIL"
    assert any(v["code"] == "locked_state_drift" for v in bad_check.data["violations"])

    draft = cont.execute({"operation": "draft_link", "shots": shots})
    assert draft.success is True
    assert draft.data["draft_links"][0]["locks"] == ["prop"]
    assert draft.data["draft_links"][0]["allowed_changes"] == ["wardrobe"]

    c1 = _make_test_clip(tmp_path / "sh1.mp4", color="maroon", duration_sec=1.2)
    c2 = _make_test_clip(tmp_path / "sh2.mp4", color="teal", duration_sec=1.2)
    last_png = tmp_path / "sh1_last.png"
    lf_res = cont.execute({
        "operation": "extract_last_frame",
        "video_path": str(c1),
        "output_image_path": str(last_png),
    })
    assert lf_res.success is True, lf_res.error
    assert last_png.is_file()

    prev_dir = tmp_path / "preview"
    prev_res = cont.execute({
        "operation": "preview",
        "shots": [
            {"shot_id": "s1", "video_path": str(c1), "end_state": {"loc": "dock"}},
            {"shot_id": "s2", "video_path": str(c2), "start_state": {"loc": "dock"}},
        ],
        "edge_seconds": 0.5,
        "output_dir": str(prev_dir),
    })
    assert prev_res.success is True, prev_res.error
    assert (prev_dir / "scene.mp4").is_file()
    assert (prev_dir / "cuts.mp4").is_file()
    assert (prev_dir / "manifest.json").is_file()


def test_voxcpm2_rules_and_tts_selector_pin(tmp_path, monkeypatch):
    # Reject English style_prefix and English parenthetical prefix in text
    with pytest.raises(ValueError, match="English"):
        validate_voxcpm2_style_and_text("先把灯关掉。", style_prefix="calm, firm")
    with pytest.raises(ValueError, match="English parenthetical"):
        validate_voxcpm2_style_and_text("(calm, firm) 先把灯关掉。")

    prefix, warns = validate_voxcpm2_style_and_text("等一下……他们来了。", style_prefix="压低声音")
    assert prefix == "(压低声音)"
    assert warns  # ellipsis warning

    clauses, split_warns = split_voxcpm2_clauses(
        "外面的雨下得越来越大了，巡逻艇的探照灯刚刚扫过三号仓库。我们只剩下不到两分钟的时间撤离这里。"
    )
    assert len(clauses) == 2
    assert not split_warns

    # Mock Spark SSH execution and verify 7s reference trimming + TTS_LOCAL_MODEL=voxcpm2 pin
    ref_wav = tmp_path / "ref_10s.wav"
    sr = 24000
    samples = np.zeros(sr * 10, dtype=np.int16)
    with wave.open(str(ref_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())

    tts = VoxCPM2LocalTTS()
    monkeypatch.setattr("tools.audio.voxcpm2_local_tts.spark_ssh_reachable", lambda *a, **k: True)
    monkeypatch.setattr(
        "tools.audio.voxcpm2_local_tts.ssh_run",
        lambda *a, **k: subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr("tools.audio.voxcpm2_local_tts.scp_to_spark", lambda *a, **k: None)

    def fake_scp_from(remote_path, local_path, **kw):
        tone = (np.sin(np.linspace(0, 50, 24000)) * 8000).astype(np.int16)
        with wave.open(str(local_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(tone.tobytes())

    monkeypatch.setattr("tools.audio.voxcpm2_local_tts.scp_from_spark", fake_scp_from)
    out_wav = tmp_path / "out_speech.wav"
    res = tts.execute({
        "text": "先把灯关掉。外面的巡逻艇还没走远。",
        "reference_wav_path": str(ref_wav),
        "style_prefix": "冷静",
        "seed": 88,
        "output_path": str(out_wav),
    })
    assert res.success is True, res.error
    assert res.data["reference_prepared_duration_sec"] == pytest.approx(7.0, abs=0.15)
    assert out_wav.is_file()

    # Verify TTSSelector pins preferred_provider='auto' to voxcpm2_local_tts when TTS_LOCAL_MODEL=voxcpm2
    monkeypatch.setenv("TTS_LOCAL_MODEL", "voxcpm2")
    selector = TTSSelector()

    class DummyCloudTTS(VoxCPM2LocalTTS):
        name = "dummy_cloud_tts"
        provider = "elevenlabs"

        def get_status(self):
            return ToolStatus.AVAILABLE

    chosen, _ = selector._select_best_tool(
        {"text": "测试", "preferred_provider": "auto"},
        [DummyCloudTTS(), tts],
        selector._prepare_task_context({"text": "测试"}),
    )
    assert chosen is not None and chosen.name == "voxcpm2_local_tts"


def test_spark_funasr_align_and_short_drama_pipeline(tmp_path, monkeypatch):
    words = [
        {"word": "先", "start": 0.10, "end": 0.25},
        {"word": "关", "start": 0.25, "end": 0.42},
        {"word": "灯", "start": 0.42, "end": 0.65},
        {"word": "快", "start": 0.85, "end": 1.05},
        {"word": "走", "start": 1.05, "end": 1.30},
    ]
    segs = group_words_into_clauses("先关灯。快走！", words)
    assert len(segs) == 2
    assert segs[0]["text"] == "先关灯"
    assert segs[1]["text"] == "快走"
    srt = build_srt_from_segments(segs)
    assert "00:00:00,100 --> 00:00:00,650" in srt

    src_wav = tmp_path / "line.wav"
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype=np.int16).tobytes())

    aligner = SparkFunASRAlign()
    monkeypatch.setattr(
        "tools.analysis.spark_funasr_align.ssh_run",
        lambda *a, **k: subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr("tools.analysis.spark_funasr_align.scp_to_spark", lambda *a, **k: None)
    monkeypatch.setattr(
        "tools.analysis.spark_funasr_align.scp_from_spark",
        lambda remote, local, **kw: Path(local).write_text(
            json.dumps({"words": words}, ensure_ascii=False), encoding="utf-8"
        ),
    )
    srt_out = tmp_path / "line.srt"
    a_res = aligner.execute({
        "audio_path": str(src_wav),
        "operation": "align",
        "transcript": "先关灯。快走！",
        "output_srt_path": str(srt_out),
    })
    assert a_res.success is True, a_res.error
    assert srt_out.is_file()
    assert len(a_res.data["segments"]) == 2
    assert a_res.data["backend"] == "funasr"

    # Qwen3-ForcedAligner & Qwen3-ASR backend routing
    q_res = aligner.execute({
        "audio_path": str(src_wav),
        "operation": "align",
        "backend": "qwen3",
        "transcript": "先关灯。快走！",
    })
    assert q_res.success is True, q_res.error
    assert q_res.data["backend"] == "qwen3"
    assert q_res.model == "Qwen3-ForcedAligner-0.6B"
    assert len(q_res.data["segments"]) == 2

    bad_combo = aligner.execute({
        "audio_path": str(src_wav),
        "operation": "transcribe",
        "backend": "funasr",
    })
    assert bad_combo.success is False

    # Verify short-drama pipeline loads and all declared skill files exist
    manifest = load_pipeline("short-drama")
    assert manifest["name"] == "short-drama"
    repo_root = Path(__file__).resolve().parents[2]
    for skill_rel in manifest["required_skills"]:
        assert (repo_root / "skills" / f"{skill_rel}.md").is_file(), f"Missing skill {skill_rel}"


def test_yue2_abc_compile_and_mocked_spark_music(tmp_path, monkeypatch):
    from tools.audio.yue2_local_music import YuE2LocalMusic

    music = YuE2LocalMusic()
    abc_file = tmp_path / "theme.abc"
    comp = music.execute({
        "operation": "compile_score",
        "score_events": {
            "bpm": 76,
            "key": "Dm",
            "bars": [
                {"meter": "4/4", "key": "Dm", "section": "intro"},
                {"meter": "4/4", "key": "Dm", "section": "intro"},
            ],
            "notes": [
                [0, 2, 62],
                [2, 2, 65],
                [4, 4, 69],
            ],
            "chords": [
                [0, "Dm"],
                [4, "Am"],
            ],
        },
        "output_path": str(abc_file),
    })
    assert comp.success is True, comp.error
    assert abc_file.is_file()
    assert "Q:1/4=76" in comp.data["music_score"]
    assert comp.data["score_check"]["event_roundtrip"] is True

    # Mocked Spark YuE2 generation
    monkeypatch.setattr(
        "tools.audio.yue2_local_music.ssh_run",
        lambda *a, **k: subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="", stderr=""),
    )
    monkeypatch.setattr("tools.audio.yue2_local_music.scp_to_spark", lambda *a, **k: None)

    def fake_yue_scp_from(remote_path, local_path, **kw):
        if str(remote_path).endswith("candidate.wav"):
            tone = (np.sin(np.linspace(0, 40, 48000)) * 6000).astype(np.int16)
            with wave.open(str(local_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(np.column_stack([tone, tone]).tobytes())
        else:
            Path(local_path).write_text(
                json.dumps(
                    {
                        "abc": comp.data["music_score"],
                        "cot": "full",
                        "duration_seconds": 1.0,
                        "sample_rate": 48000,
                    }
                ),
                encoding="utf-8",
            )

    monkeypatch.setattr("tools.audio.yue2_local_music.scp_from_spark", fake_yue_scp_from)
    out_bgm = tmp_path / "bgm.wav"
    gen = music.execute({
        "operation": "generate",
        "prompt": "dark suspense strings and low pulse",
        "music_score": comp.data["music_score"],
        "bpm": 76,
        "seed": 2026,
        "output_path": str(out_bgm),
    })
    assert gen.success is True, gen.error
    assert out_bgm.is_file()
    assert "CC-BY-NC-4.0" in gen.data["license"]


def test_local_sfx_and_pose_reference_catalogs(tmp_path):
    from tools.audio.local_sfx_library import LocalSFXLibrary
    from tools.graphics.blender_world import find_blender
    from tools.graphics.pose_reference_catalog import PoseReferenceCatalog

    repo_root = Path(__file__).resolve().parents[2]
    sfx_tool = LocalSFXLibrary()
    if (repo_root / ".local" / "sfx-library" / "catalog.json").is_file():
        assert sfx_tool.get_status() == ToolStatus.AVAILABLE
        srch = sfx_tool.execute({"operation": "search", "category": "impact", "limit": 3})
        assert srch.success is True, srch.error
        assert srch.data["returned"] >= 1
        first_sfx = srch.data["items"][0]
        assert first_sfx["exists"] is True
        assert "/drama/" not in first_sfx["file_path"]

        clip = _make_test_clip(tmp_path / "base.mp4", duration_sec=1.5)
        mixed_mp4 = tmp_path / "mixed_sfx.mp4"
        mix_res = sfx_tool.execute({
            "operation": "cue_mix",
            "video_path": str(clip),
            "cues": [{"id": first_sfx["id"], "start": 0.2, "gain_db": -8.0, "fade_out": 0.1}],
            "output_path": str(mixed_mp4),
        })
        assert mix_res.success is True, mix_res.error
        assert mixed_mp4.is_file()
        assert Path(mix_res.data["attributions_path"]).is_file()

    ref_tool = PoseReferenceCatalog()
    if (repo_root / ".local" / "reference-library" / "catalog.json").is_file():
        assert ref_tool.get_status() == ToolStatus.AVAILABLE
        trio = ref_tool.execute({
            "operation": "bundle_trio",
            "series": "upper",
            "view": "front",
            "category": "autumn",
        })
        assert trio.success is True, trio.error
        assert len(trio.data["image_paths"]) == 3
        for p in trio.data["image_paths"]:
            assert Path(p).is_file()
            assert "/drama/" not in p

        voices = ref_tool.execute({"operation": "list_voices"})
        assert voices.success is True
        assert voices.data["count"] >= 1
        assert all(v["exists"] and "/drama/" not in v["wav_path"] for v in voices.data["voices"])

        assets_3d = ref_tool.execute({"operation": "list_3d_assets"})
        assert assets_3d.success is True
        assert assets_3d.data["count"] >= 1

    if (repo_root / ".runtime" / "blender" / "Blender.app").is_dir():
        bl = find_blender()
        assert bl is not None and bl.is_file()
        assert "/drama/" not in str(bl)
