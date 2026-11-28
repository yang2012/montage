# Publish Director — Short-Drama Pipeline

## When to Use

You package the finished short-drama episode, metadata, subtitles, and compliance disclosures into `publish_log` (`schemas/artifacts/publish_log.schema.json`).

## Mandatory Compliance & Review Boundary Checks

1. **MiniMax H3 Community License Territory Gate**:
   - When any shot or keyframe in `asset_manifest` was produced with local MiniMax H3 / H3-Image open weights (`minimax_h3_local_video`, `minimax_h3_local_image`), verify target distribution territories.
   - Under the MiniMax H3 Community License, commercial/public distribution excludes **European Union (EU), United Kingdom (UK), South Korea (KR), and United States (US)** territories unless covered by a separate commercial license from MiniMax. Record territory clearance explicitly in `publish_log`.
2. **AI-Generated Media Disclosure**:
   - Include prominent AI-generated video/audio disclosure in exported platform metadata, description copy, and container/manifest notes (covering both H3 visual synthesis and `voxcpm2_local_tts` voice synthesis).
3. **Voice Cloning & Likeness Consent**:
   - Confirm every `reference_wav_path` used by `voxcpm2_local_tts` has documented voice-use authorization recorded in the project's asset provenance.
4. **Technical vs. Creative Acceptance Boundary**:
   - State clearly in the final handoff that `media_diagnose`, `h3_scene_stitch`, and `ffprobe` checks certify signal integrity only; final dramatic, character-identity, and audio performance sign-off belongs to the human producer.
