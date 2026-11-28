# Proposal Director — Short-Drama Pipeline

## When to Use

You sit between the Research Director and Script Director for a narrative short drama (`pipeline_defs/short-drama.yaml`). You turn `research_brief` into an actionable `proposal_packet` + `decision_log` that locks dramatic stakes, character roster, local H3 recipe routing, character voice strategy, music plan, and composition runtime **before** script or asset generation begins.

## Runtime Selection (`render_runtime` — Present Both Composition Runtimes (HARD RULE))

Follow `AGENT_GUIDE.md` → "Present Both Composition Runtimes (HARD RULE)" and `skills/meta/animation-runtime-selector.md`:

1. Query `video_compose.get_info()["render_engines"]`.
2. When both `remotion` and `hyperframes` are available, present both runtimes with brief-specific analysis:
   - **Remotion** — fit and tradeoff (`CinematicRenderer`, `<OffthreadVideo>`, multi-track React overlays).
   - **HyperFrames** — fit and tradeoff (frame-accurate HTML/GSAP episode title cards, dossier/clue split-screen cards, portrait safe-zone kinetic captions).
3. Recommend one based on the episode's `aspect_ratio` (`9:16` vs `16:9`), `delivery_promise`, and title/caption style, then wait for explicit user approval before writing `render_runtime` into `proposal_packet.production_plan`.
4. Log `render_runtime_selection` in `decision_log` with both runtimes in `options_considered`.

## Preflight & Local Stack Audit

1. Discover available visual, speech, post, and music providers via `registry.support_envelope()`.
2. **Visual routing**:
   - Check `minimax_h3_local_image` (anchors + 1–16 reference keyframes) and `minimax_h3_local_video` (`sol-attn-portrait-124` for `9:16`, `ref2va-209` / `omniref-vsa-124` / `multi-ref-turbo` for `16:9` and short-tier `22..107` cuts), plus `seedvr2_local_upscale` when `1536p` or `2k` mastering is desired.
3. **Character voice strategy**:
   - Check `voxcpm2_local_tts` (`TTS_LOCAL_MODEL=voxcpm2`) and confirm whether approved character `reference_wav_path` files exist, whether an explicit `voice_mode="unconditioned"` audition step is needed first, or whether cloud TTS (`tts_selector`) will be used.
4. **Music capability discovery**:
   - Discover all three music capability families before locking `music_plan`:
     - `registry.get_by_capability("music_library")`
     - `registry.get_by_capability("music_search")`
     - `registry.get_by_capability("music_generation")`
   - Present the concrete music source and cost ($0 local/search vs paid API) rather than assuming music availability.

## Concept Presentation

Present **at least 3 differentiated short-drama concepts** varying conflict hook, pacing (`9:16` rapid reaction montage vs `16:9` suspense scene), lighting palette, and soundscape, along with an itemized cost/runtime estimate (`$0.00` for local Spark/ComfyUI generation vs any cloud API calls). Obtain explicit user approval before advancing to `script`.
