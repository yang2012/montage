# Compose Director — Short-Drama Pipeline

## When to Use

You render the master narrative video and produce `render_report` + `final_review`.

## Mandatory Post-Production Workflow

### 1. Optional Per-Shot High-Resolution Refinement (`seedvr2_local_upscale`)
- When the approved proposal calls for `1536p` or `2k` delivery, run `seedvr2_local_upscale` on **each individual shot (`<= 30s`, `24fps`)** with a consistent `seed` (default `17`) **before** stitching or composing. Never feed a stitched >30s master into `seedvr2_local_upscale`.

```python
seedvr2_local_upscale.execute({
    "video_path": "projects/my-drama/assets/clips/sh01.mp4",
    "target": "1536p",
    "seed": 17,
    "output_path": "projects/my-drama/work/upscaled/sh01_1536p.mp4",
})
```

### 2. Seam De-Click & Diegetic Bed Assembly (`h3_scene_stitch`)
- Never use raw `ffmpeg concat` on H3 clips. Run `h3_scene_stitch` to apply `30 Hz` high-pass rumble removal, `220ms` room-tone head-fill over H3's silent clip heads, `80ms` cosine de-click across hard-cut tails, `400ms` low-band seam level matching, and loudnorm:

```python
h3_scene_stitch.execute({
    "operation": "stitch",
    "clips": [
        "projects/my-drama/assets/clips/sh01.mp4",
        "projects/my-drama/assets/clips/sh02.mp4",
    ],
    "tone_ramp_frames": 0,
    "narration_path": "projects/my-drama/work/dialogue_track.wav",
    "bed_path": "projects/my-drama/assets/audio/bgm.wav",
    "output_path": "projects/my-drama/work/stitched_scene.mp4",
})
```

- Check `seams` and `verdict` in the tool result (`PASS` / `WARN` / `FAIL`). Set `tone_ramp_frames: 24` only when two consecutive shots have an intentional exposure jump that needs a 24-frame edge ramp.
- Layer discrete Foley hits, transitions, or looped environmental beds from the 2,605-item offline library via `local_sfx_library` (`operation="cue_mix"`, lossless `-c:v copy` + automatic `.attributions.md`):

```python
local_sfx_library.execute({
    "operation": "cue_mix",
    "video_path": "projects/my-drama/work/stitched_scene.mp4",
    "base_audio": "keep",
    "cues": [
        {"id": "kenney_impact-sounds_footstep_concrete_000", "start": 0.4, "gain_db": -10.0, "fade_out": 0.15}
    ],
    "output_path": "projects/my-drama/work/stitched_with_sfx.mp4",
})
```

### 3. Composition Runtime Execution (`video_compose` / `hyperframes_compose`)
- Honor `edit_decisions.render_runtime` strictly (`remotion` vs `hyperframes` vs `ffmpeg` — silent runtime substitution is a CRITICAL governance violation).
- When `render_runtime="hyperframes"`:
  - Supported narrative canvas presets: `1024x576`, `576x1024`, `768x768`, `1536x864`, `1920x1080`, `1080x1920`. Scale subtitle font size, stroke, and safe-margin proportionally when rendering at `1536x864` or `2k` instead of upscaling rasterized 576p captions.
  - **Validated V8b Amber-Gold Narrative Caption & Dialogue Preset** (baseline @ `1024x576`):
    - **Explanatory / chapter caption** (top-left `alignment: 7`, `marginL/R: 72`, `marginV: 44`): two-line layout with amber-gold lead line (`#FFC94D`, `16px` bold, tracking `4`, `#E0A93F` rule) + crisp off-white body (`#F2F6F5`, `26px` bold `Hiragino Sans GB`, tracking `2`) over a subtle `600px` dark scrim (`#000000` @ `0.62` opacity) so bright highlights never wash out text.
    - **Spoken dialogue subtitle** (bottom-center `alignment: 2`, `marginL/R: 56`, `marginV: 40`): `Hiragino Sans GB` `30px` bold `#FFFFFF`, `#000000` outline `1.8px`, shadow `1`.

### 4. Final Technical Verification (`media_diagnose`)
- Run `media_diagnose` on the final rendered master MP4 and record its `sha256`, `verdict`, and `metrics` inside `render_report` and `final_review`.
