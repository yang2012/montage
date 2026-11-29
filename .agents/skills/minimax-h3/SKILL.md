---
name: minimax-h3
description: |
  Generate MiniMax H3 (Hailuo 3.0) video and H3-Image stills/edits through the official MiniMax v2 API, fal.ai, Runway, ComfyUI Partner Nodes, or local open weights in ComfyUI. Covers the 4 local DGX Spark video recipes, H3-Image 1-16 reference editing, the 6-section Ref2VA identity prompt contract, 5 + 17k frame grid, 209-frame tail audio policy, audio-edge seam stitching, and H3 Community License compliance.
---

# MiniMax H3 & H3-Image Production Guide

MiniMax H3 is the Hailuo 3.0 family. Provider model identifiers differ and must not be mixed across APIs:
- MiniMax direct v2 API (`minimax_video`): `MiniMax-H3`
- fal.ai (`minimax_fal_video`): `hailuo-03`
- Runway (`runway_video`): `hailuo3`
- ComfyUI Partner Nodes (`comfyui_video`): `model_family: "minimax_h3_api"`
- Dedicated local open-weight tools: `minimax_h3_local_image` + `minimax_h3_local_video`

---

## 1. Local Open-Weight Route (`minimax_h3_local_image` & `minimax_h3_local_video`)

Configure `.env` to route `image_selector` and `video_selector` to the local ComfyUI/DGX Spark stack:
- `COMFYUI_IMAGE_SERVER_URL` (e.g. `http://10.10.10.2:8197`, resident `h3image-image.service`)
- `COMFYUI_VIDEO_SERVER_URL` (e.g. `http://10.10.10.2:8188`, `comfyui.service`)
- `COMFYUI_SUPERVISOR_URL` (e.g. `http://10.10.10.2:8300` — automatically wakes sleeping systemd ComfyUI executors via `POST /ensure` before submission)
- `IMAGE_GEN_LOCAL_MODEL=minimax-h3-local` and `VIDEO_GEN_LOCAL_MODEL=minimax-h3-local`

### H3-Image (`minimax_h3_local_image`) — Text-to-Image & 1–16 Reference Editing

- Supports both text-to-image (`t2i`, 6 steps, CFG 1) and multi-reference editing (`edit`, 1–16 reference images via `image_path` or `image_paths`).
- Reference images map 1-indexed in prompt order to `<Picture 1>` … `<Picture 16>` (`MiniMaxH3ImageConditioning` V3 dotted autogrow `images.image_1` … `images.image_N`).
- **De-contextualized character anchors**: When generating character reference sheets for downstream `Ref2VA` shots, use neutral daylight studio backdrops without scene props or dramatic colored lighting so environment colors do not bleed into shots.

```python
minimax_h3_local_image.execute({
    "prompt": "Keep the protagonist's face and trench coat from <Picture 1>, standing inside the rain-lit dock warehouse from <Picture 2>, 35mm medium shot.",
    "image_paths": [
        "projects/demo/assets/anchors/chenye_neutral.png",
        "projects/demo/assets/anchors/warehouse_plate.png",
    ],
    "aspect_ratio": "16:9",
    "seed": 1024,
    "output_path": "projects/demo/assets/keyframes/sc02_kf01.png",
})
```

### Local H3 Video Recipes (`minimax_h3_local_video`)

| Recipe (`recipe`) | Geometry | Frames @ 24fps | Conditioning | When `recipe="auto"` selects it |
|---|---|---|---|---|
| `ref2va-209` | `1024x576` (`16:9`) | `209` (`8.708s`) | 1 soft image (`<Picture 1>`) | Default single-ref landscape shot with no custom frame length |
| `sol-attn-portrait-124` | `576x1024` (`9:16`) | `124` (`5.167s`) | 1 soft image (`<Picture 1>`) | Single-ref `9:16` portrait shot at 124 frames (`BlockSparseAttention(selection="sol-attn")`, ~1.7x faster) |
| `omniref-vsa-124` | `1024x576` (`16:9`) | `124` (`5.167s`) | 1 composite image (`visible_actors >= 2`) | Multi-actor (`visible_actors >= 2`) 16:9 124f shot when FastH3 OmniRef 8-step INT8 + VSA is installed |
| `multi-ref-turbo` | `1024x576` or `576x1024` | `22..362` (`5 + 17k`) | 1–9 images (`<Picture 1..9>`) + 0–3 motion videos (`<Video 1..3>`) | Multi-image/video refs or any non-209/non-124 grid duration |
| `i2va-firstframe` | `1024x576` or `576x1024` | `22..362` (`5 + 17k`) | 1 hard `first_frame` + optional `lock_framing` / `last_frame_path` | Auto-selected when `lock_framing=True` or `last_frame_path` is supplied; pins exact close-up framing |

### When to Choose `i2va-firstframe` vs `ref2va` (Empirically Verified W1.2 Rules)

- `Ref2VA` treats `<Picture 1>` as a **soft appearance reference**, so close-up keyframes often drift back into wide shots (`person height ratio ~0.256`).
- `i2va-firstframe` (`MiniMaxH3ImageToVideo.first_frame`) reproduces the opening frame nearly pixel-for-pixel (MAE `~3.0`) and boosts close-up subject framing by `+52%`:
  - **Static / locked close-up (`lock_framing: True`)**: Wires the designed keyframe to **both `first_frame` and `last_frame`** (`FL2VA`), preventing tail framing drift (frame-123 MAE stays `~4.8` vs `~40` without `last_frame`).
  - **Controlled push-in / pull-out**: Either pass `first_frame` alone (`lock_framing: False`) with slow push-in/pull-out camera wording, or pass a **same-scene crop** via `last_frame_path`. **Never** pass two unrelated compositions as `first_frame` and `last_frame` — H3 morphs wardrobe/identity mid-shot instead of moving the camera.
  - In `i2va-firstframe` prompts, state `<Picture 1> is the first frame at 0.00 seconds` (never write `"not a hard first frame"`).

```python
minimax_h3_local_video.execute({
    "prompt": "Medium tracking shot. <Picture 1> turns toward the metal door as rain drums on the skylight; <d>[Chinese] 别开灯，他们在外面。</d>",
    "recipe": "auto",
    "reference_image_paths": ["projects/demo/assets/keyframes/sc02_kf01.png"],
    "aspect_ratio": "16:9",
    "length": 124,
    "seed": 202601,
    "output_path": "projects/demo/assets/clips/sc02_sh01.mp4",
})
```

---

## 2. Frame Grid (`5 + 17k`) & Duration Policy

H3's temporal VAE operates on an exact `5 + 17k` frame grid at 24 fps:
- **Short tier (`22, 39, 56, 73, 90, 107` — `0.917s` to `4.458s`)**: Valid on `multi-ref-turbo` for reaction beats, inserts, and fast cuts. **Mandatory closure rule**: short-tier prompts must describe **one micro-action that finishes and settles** inside the clip; never compress a multi-stage walk-and-turn into <5 seconds.
- **Trained tier (`124, 141, 158, 175, 192, 209, 226, 243, 260, 277, 294, 311, 328, 345, 362` — `5.167s` to `15.083s`)**: Primary narrative range (`124f = 5.167s`, `209f = 8.708s`).
- Passing `duration` (seconds) snaps upward to the smallest covering `5 + 17k` frame count (`<= 15.083s`). Passing an off-grid `length` fails fast.
- **209-frame native audio tail rule**: On 209-frame singlepass clips, H3 native audio frequently degrades into metallic/static noise or hallucinated babble after `4.1s`. Set `mute_209_tail: True` (fades and mutes `[4.1s -> end]`) whenever the back half of a 209f shot will sit over BGM or external `voxcpm2_local_tts` dialogue.

---

## 3. Six-Section Ref2VA Identity & Audio Prompt Contract

Local open-weight H3 runs **without** MiniMax's cloud prompt rewriter, so Qwen3-VL-32B reads your prompt verbatim. For high-identity character shots, structure prompts in this exact 6-section order:

1. **`subject_definitions`** — Bind every reference slot (`<Picture 1>`, `<Picture 2>`, `<Video 1>`) to its concrete role, face/hair/wardrobe identifiers, and screen position. Never cite a `<Picture N>` or `<Video N>` higher than the number of supplied files.
2. **`summary`** — One sentence stating shot size, camera movement, single primary dramatic action, and location.
3. **`retention_analysis` (Rules R1–R5)**:
   - **R1 (Face & cranial geometry)**: Preserve facial bone structure, eye spacing, hairline, and skin tone from the character anchor.
   - **R2 (Wardrobe & silhouette)**: Lock collar, fabric texture, coat length, and accessories across the motion.
   - **R3 (Prop & hand state)**: State explicitly which hand holds any prop from start to end of the shot.
   - **R4 (Lighting & environment separation)**: Override neutral anchor studio lighting with the scene's motivated key/rim light without changing facial identity.
   - **R5 (Motion reference isolation)**: When `<Video N>` is supplied, borrow **only** camera trajectory or body blocking — never copy the reference video's actor identity or audio (`GetVideoComponents` strips reference video audio automatically).
4. **`detailed_description`** — Chronological beat-by-beat physical action (`0–2s`, `2–5s`) with explicit camera path and settling pose.
5. **`overall_soundscape`** — Concrete diegetic Foley and room tone (`rain hitting corrugated iron, wet footsteps, coat rustle`). If the shot has **no spoken dialogue**, state `No speech, no vocalization, no whispers` explicitly so H3 does not invent background speech, and verify afterward with `media_diagnose` (`expect_no_dialogue: True`).
6. **`non_diegetic_music`** — Either `No background music; pure diegetic soundscape` (preferred when mixing external BGM in post) or a concise instrumentation/mood cue.

### English Structure + `<d>[Chinese] …</d>` Rule

- Write all structural sections (`subject_definitions` through `non_diegetic_music`) in **English**. Unwrapped Chinese prose in structural sections degrades Qwen3-VL motion/retention adherence and triggers CJK lint warnings from `minimax_h3_local_video`.
- Place spoken Mandarin dialogue **strictly inside `<d>[Chinese] 台词内容</d>`** tags. Note: H3 native `<d>` lip-sync locks facial performance timing, **not** cloned voice identity — replace or layer character-locked speech in post with `voxcpm2_local_tts` when exact recurring voice timbre is required.

### High-ROI Optional Prompt Locks & Verified Anti-Patterns

`minimax_h3_local_video` supports three opt-in structural locks validated by gap audits:
- **`spatial_layout`**: Scene-level geography string (landmarks, screen-left/right, camera side, 180° axis — no character actions) injected verbatim before `Camera:` across all shots in the same scene.
- **`actor_count_lock`**: Injects `EXACT N CHARACTERS — NO DUPLICATES.` into `summary:` to suppress phantom background extras.
- **`location_picture_indices`**: Marks 1-based `<Picture K>` slots that are environment/location plates, adding `do not inherit its framing, camera angle, or color grade`.
- **Silent listener rule**: When multiple actors are visible and only one speaks, state positively that non-speaking actors keep resting closed/still lips (`Visible listeners keep lips closed at rest; do not mouth off-screen or other speakers' lines`).
- **Mandatory keyframe-first rule for complex shots (`i2va-firstframe`)**: Multi-subject shots, over-the-shoulder dialogue, and complex blocking fail ~50% of the time under unanchored `ref2va`/`multi-ref-turbo` vs ~12.5% when anchored to an approved keyframe via `i2va-firstframe`. Generate and approve the 16:9 keyframe still first, then lock `first_frame_path`.
- **TTS-overridden shot audio hygiene**: When voiceover or cloned dialogue (`voxcpm2_local_tts`) will replace native speech, explicitly write `No speech, no vocalization, no whispers; pure diegetic ambience only` in `overall_soundscape`, run `clip_qc` / `media_diagnose` (`expect_no_dialogue: True`), and mute or stem-separate any clip with `possible_invented_speech` before mixing.
- **Batch screening**: Always run `clip_qc` across generated H3 clips (start/mid/end contact sheets, `scdet` cut check, 540p `rough_cut_preview.mp4`) before the assets gate.
- **Falsified anti-patterns (do NOT use)**:
  - Decapitated 3-view character sheets showed zero consistency gain across 14 A/B pairs.
  - Realism skin LoRAs degraded H3 output compared to `LoRA 0` control.
  - Automated vision-LLM frame scoring had `0/3` defect recall with high hallucination; use deterministic `media_diagnose` for signal screening plus human full-clip review.

---

## 4. Multi-Shot Seam Stitching & Post-Refinement

- **Raw H3 audio edges**: Every raw H3 clip exhibits `30–200ms` of leading silence and a `~50ms` trailing hard cut that clicks on straight `ffmpeg concat`. Always run `h3_scene_stitch` (`30 Hz` HPF, `220ms` head-fill from `0.40s` room tone, `80ms` cosine de-click crossfade, `400ms` low-band seam level match, and `PASS`/`WARN`/`FAIL` seam telemetry) when assembling consecutive H3 shots.
- **High-resolution mastering**: Keep generation at native `1024x576` / `576x1024` for speed and motion stability, then refine approved cuts per shot (`<= 30s`, `24fps`) to `1536p` or `2k` via `seedvr2_local_upscale` (preserves exact frame count and losslessly copies audio).

---

## 5. License & Distribution Compliance (MiniMax H3 Community License)

Before publishing outputs generated with MiniMax H3 open weights (`publish` stage):
- **Excluded territories**: Commercial or public distribution under the MiniMax H3 Community License excludes **EU, UK, South Korea, and US** territories unless covered by a separate enterprise agreement. Verify target distribution region in `publish_log`.
- **AI-generated content disclosure**: Prominent AI-generated media disclosure metadata and visible viewer labeling must be retained in published deliverables.
