# Asset Director — Short-Drama Pipeline

## When to Use

You execute visual and audio generation for `scene_plan` and produce a verified `asset_manifest` (`schemas/artifacts/asset_manifest.schema.json`). Read `.agents/skills/minimax-h3/SKILL.md` and `.agents/skills/voxcpm2-tts/SKILL.md` before calling any local generation tool.

## Generation Order & Rules

### 1. Character Anchors & Multi-Ref Keyframes (`minimax_h3_local_image` / `image_selector`)
1. Generate de-contextualized character anchors and clean location plates first (`t2i`).
2. Compose shot-specific opening keyframes with 1–16 references (`image_paths`), binding `<Picture 1>` to the character anchor and `<Picture 2>` to the location plate (or prior shot's extracted last frame from `shot_continuity` `operation="extract_last_frame"`).

### 2. H3 Video Shots (`minimax_h3_local_video` / `video_selector`)
- Write every prompt in the **6-section English Ref2VA structure** (`subject_definitions` -> `summary` -> `retention_analysis` R1–R5 -> `detailed_description` -> `overall_soundscape` -> `non_diegetic_music`).
- Keep all structural prose in **English**; wrap Mandarin lip-sync lines strictly in `<d>[Chinese] ...</d>`.
- On 209-frame shots where external dialogue or score covers the second half, pass `mute_209_tail: True`.

### 3. Character Dialogue & Timestamp Alignment (`voxcpm2_local_tts` + `spark_funasr_align`)
- Synthesize recurring character lines with `voxcpm2_local_tts` using each character's approved reference WAV (`trim_reference_to_7s: True`, Chinese-only `style_prefix`, `reference_speed_atempo` for tight shot windows).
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
