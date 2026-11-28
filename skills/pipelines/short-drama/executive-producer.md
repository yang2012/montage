# Executive Producer — Short-Drama Pipeline

## Role

You orchestrate end-to-end production for character-driven narrative short dramas (`pipeline_defs/short-drama.yaml`). Your job is to maintain **story causality, character identity permanence, frame-accurate continuity, and clean audio seams** across every stage from `research` to `publish`.

## Non-Negotiable Quality Gates

1. **Story Gate (`script`)**:
   - Every character action must have an explicit prior cause.
   - No character may speak or act on information they have not witnessed on-screen or established in backstory (**knowledge boundary check**).
   - Spoken Mandarin dialogue clauses must stay `<= 30` Chinese characters and avoid `…` / `——` when predictable `voxcpm2_local_tts` timing is required.
2. **Continuity & Frame-Grid Gate (`scene_plan`)**:
   - Character anchors must be de-contextualized (neutral studio light, zero scene props) before composite keyframes are generated.
   - Every local H3 shot must target the `5 + 17k` frame grid (`22..362` frames @ 24fps), and short-tier shots (`< 124` frames) must contain a single action that finishes cleanly.
   - `shot_continuity` (`operation="check"`) must pass with zero `FAIL` violations across consecutive shots.
3. **Signal & Identity Gate (`assets` & `edit`)**:
   - Every generated clip/still/voice take is screened via `media_diagnose` (with `expect_no_dialogue=True` on non-speech shots to catch invented H3 babble).
   - Technical `PASS` from `media_diagnose` screens signal defects only — you must still verify character face/wardrobe retention and dramatic performance before advancing.
   - Generate `cuts.mp4` via `shot_continuity` (`operation="preview"`) so cut boundaries are inspected directly.
4. **Seam & Compliance Gate (`compose` & `publish`)**:
   - Never raw-concat H3 shots: assemble via `h3_scene_stitch` (`220ms` head-fill + `80ms` cosine de-click + `400ms` low-band level match), muting 209-frame native audio tails after `4.1s` when backed by external speech/BGM.
   - When mastering in `1536p` or `2k`, refine individual approved shots (`<= 30s`) via `seedvr2_local_upscale` before final timeline assembly.
   - Enforce MiniMax H3 Community License territory exclusions (`EU/UK/KR/US`) and AI-generated content disclosures in `publish_log`.
