# Asset Director — Short-Drama Pipeline

## When to Use

You execute visual and audio generation for `scene_plan` and produce a verified `asset_manifest` (`schemas/artifacts/asset_manifest.schema.json`). Read `.agents/skills/minimax-h3/SKILL.md` and `.agents/skills/voxcpm2-tts/SKILL.md` before calling any local generation tool.

## Generation Order & Rules

### 1. Character Anchors, Pose/Costume/Face Trio Plates & Multi-Ref Keyframes
1. Query `pose_reference_catalog` (`operation="bundle_trio"` or `operation="search"`) when you need exact camera-angle pose plates (`front`/`side`/`diag`/`high`/`low`), seasonal wardrobe plates, or face plates (`<Picture 1>` pose + `<Picture 2>` costume + `<Picture 3>` face — strictly for local conditioning, never ship raw plates).
2. Compose shot-specific opening keyframes with `minimax_h3_local_image` (`image_paths`), binding character anchors and clean location plates.

```python
pose_reference_catalog.execute({
    "operation": "bundle_trio",
    "series": "upper",
    "view": "diag",
    "category": "autumn",
})
```

### 2. H3 Video Shots (`minimax_h3_local_video` / `video_selector`)
- Write every prompt in the **6-section English Ref2VA structure** (`subject_definitions` -> `summary` -> `retention_analysis` R1–R5 -> `detailed_description` -> `overall_soundscape` -> `non_diegetic_music`).
- **Close-up framing lock**: When a shot requires exact close-up/medium-close framing that `Ref2VA` might drift out of, use `recipe: "i2va-firstframe"` with `lock_framing: True` (wires the designed keyframe to both `first_frame` and `last_frame`), or pass a same-scene crop to `last_frame_path` for controlled push-in/pull-out.
- Pass `spatial_layout` (scene geography), `actor_count_lock`, and `location_picture_indices` to prevent axis flips, extra characters, and location-plate framing bleed.
- Keep all structural prose in **English**; wrap Mandarin lip-sync lines strictly in `<d>[Chinese] ...</d>`.
- On 209-frame shots where external dialogue or score covers the second half, pass `mute_209_tail: True`.

### 3. Character Dialogue, Local YuE2 Score & Timestamp Alignment
- Discover migrated character voice references via `pose_reference_catalog.execute({"operation": "list_voices"})`, then synthesize recurring character lines with `voxcpm2_local_tts` (`trim_reference_to_7s: True`, Chinese-only `style_prefix`, `reference_speed_atempo` for tight shot windows).
- For bespoke instrumental score on DGX Spark, compile beat-domain notes/chords or generate 48 kHz BGM with `yue2_local_music` (`operation="compile_score"` / `"generate"`), and search 2,605 offline CC0/Mixkit Foley & ambience WAVs via `local_sfx_library` (`operation="search"`).
- Run `spark_funasr_align` (`operation="align"`) with the exact spoken `transcript` to produce frame-accurate `.srt` and word timestamps (falling back to `transcriber` / `subtitle_gen` when Spark SSH is offline).

```python
spark_funasr_align.execute({
    "audio_path": "projects/my-drama/assets/audio/sc01_line01.wav",
    "operation": "align",
    "transcript": "先把灯关掉。外面的巡逻艇还没走远。",
    "output_srt_path": "projects/my-drama/assets/subs/sc01_line01.srt",
})
```

### 4. Mandatory Signal Screening (`media_diagnose`)
Run `media_diagnose` on every generated still, video clip, and speech file before registering it in `asset_manifest`:

```python
media_diagnose.execute({
    "input_path": "projects/my-drama/assets/clips/sc01_sh01.mp4",
    "expect_no_dialogue": True,
    "check_h3_audio_edges": True,
})
```

- Any `FAIL` finding (`black_frames_detected`, `audio_clipping`, `black_or_underexposed_image`) must be regenerated before advancing.
- Any `possible_invented_speech` warning on a non-dialogue clip requires auditing/muting the offending segment or regenerating with explicit `No speech, no vocalization` in `overall_soundscape`.
