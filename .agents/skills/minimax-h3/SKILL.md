---
name: minimax-h3
description: |
  Generate MiniMax H3 (Hailuo 3.0) video through the official MiniMax v2 API, fal.ai, Runway, ComfyUI Partner Nodes, or local open weights in ComfyUI. Use for 4-15 second 2K clips, first/last-frame animation, and image/video/audio reference-conditioned video.
---

# MiniMax H3

MiniMax H3 is the Hailuo 3.0 family. The first-party API identifier is
`MiniMax-H3`; fal.ai exposes the family as `hailuo-03`, and Runway uses
`hailuo3`. Do not substitute one provider's identifier into another API.

## Choose a route

| Route | Tool call | Execution |
|-------|-----------|-----------|
| MiniMax direct | `minimax_video`, `model: "MiniMax-H3"` | Hosted first-party v2 API; global or mainland-China region |
| fal.ai | `minimax_fal_video` | Hosted gateway; T2V, I2V, reference-to-video |
| Runway | `runway_video`, `model: "hailuo3"` | Hosted; 768P or 2K, 5–15 seconds |
| ComfyUI Partner Node | `comfyui_video`, `model_family: "minimax_h3_api"` | Hosted and billed in Comfy credits |
| ComfyUI open weights | `comfyui_video`, `model_family: "minimax_h3_local"` | Local GPU with official workflow and model stack |

For local ComfyUI, export the official workflow in API format and pass
`workflow_json` or `workflow_path` plus `output_node`. OpenMontage reports the
required diffusion model, Qwen3-VL text encoder, video VAE, and audio VAE; it
does not silently download large weights.

### Dedicated local tools (bundled recipe, reference-conditioned)

Two tools ship the open-weight graphs as a first-class local path, so the common
cases do not need a hand-exported workflow:

| Tool | Recipe | Inputs it handles for you |
|------|--------|---------------------------|
| `minimax_h3_local_image` | H3-Image t2i, 6 steps, CFG 1 | full prompt (no enhancer runs locally) |
| `minimax_h3_local_video` | H3 ref2va, 209 frames, 1024x576, 24fps, native audio | **uploads the reference image**, injects prompt + seed, `<Picture 1>` handling |

Use these when the request is "one still, then a shot from it". Reach for
`comfyui_video` with `model_family: "minimax_h3_local"` plus a custom
`workflow_path`/`output_node` only when you need a different graph: its generic
custom-workflow path does not inject prompts, seeds, or reference images, and it
cannot upload a local file for a `LoadImage` node.

Recipe facts are fixed, not knobs — 8.708s per shot, landscape `16:9` (`1024x576`)
only, one reference image, no audio reference. Ask for another geometry,
`aspect_ratio`, or `duration`/`length` and the tool fails fast instead of
resampling. Shoot the full 209 frames and cut what you need in the edit stage.
Record the returned `seed`, `workflow_hash` and the reference still, because
that triplet plus the prompt is the reproducibility contract. Point
`COMFYUI_SERVER_URL` (or `COMFYUI_VIDEO_SERVER_URL` /
`COMFYUI_IMAGE_SERVER_URL`) at the host; set `VIDEO_GEN_LOCAL_MODEL=minimax-h3-local`
and `IMAGE_GEN_LOCAL_MODEL=minimax-h3-local` to make `video_selector` (when
`reference_image_path` is supplied) and `image_selector` default to the bundled
local H3 tools. `get_status()` stays `degraded` while any weight or required
node in the stack is missing.

## Operations and prompting

- Text-to-video: concrete ratio; do not use `adaptive` without visual input.
- Image-to-video: provide a first frame.
- First/last-frame: provide both images and describe the motion between them.
- Reference-to-video: images, videos, and audio can be combined. Audio needs at
  least one visual reference.

Write prompts as subject + action + camera path + environment + lighting +
audio intent. MiniMax responds well to explicit camera direction. Keep the
requested motion achievable within 4–15 seconds and inspect native audio as
carefully as the image track.

## Provider differences

The direct MiniMax v2 route currently outputs 2K and supports 4–15 seconds.
Runway's Hailuo 3.0 route supports 768P/2K and documents 5–15 seconds. Partner
Nodes require network access and credits. Only the open-weight ComfyUI route is
local/offline after all models are installed.
