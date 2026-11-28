# Edit Director — Short-Drama Pipeline

## When to Use

You assemble shot trims, cut points, dialogue placement, and runtime lock into `edit_decisions` (`schemas/artifacts/edit_decisions.schema.json`).

## Process

1. **Preserve `render_runtime` Governance**:
   - Copy `render_runtime` verbatim from `proposal_packet.production_plan` into `edit_decisions`. Never swap runtimes silently.
2. **Trim Raw H3 Clips Cleanly**:
   - Respect action-settling frames at shot tails.
   - For `209`-frame (`8.708s`) clips that were not already muted at generation time, trim before `4.1s` if native audio degrades, or mark the `[4.1s -> out]` tail for bed/dialogue replacement.
3. **Render & Inspect Cut-Window Previews (`shot_continuity`)**:
   - Generate `scene.mp4` and `cuts.mp4` (`edge_seconds: 2.0`) to verify eyelines, screen direction, lighting levels, and audio transitions across every cut:

```python
shot_continuity.execute({
    "operation": "preview",
    "shots": [
        {"shot_id": "sh01", "video_path": "projects/my-drama/assets/clips/sh01.mp4", "in_sec": 0.0, "out_sec": 5.1},
        {"shot_id": "sh02", "video_path": "projects/my-drama/assets/clips/sh02.mp4", "in_sec": 0.0, "out_sec": 5.1},
    ],
    "edge_seconds": 2.0,
    "output_dir": "projects/my-drama/work/continuity_preview",
})
```

4. **Dialogue & Soundscape Layering Plan**:
   - Keep H3 native Foley/ambience as the diegetic bed where clean, ducking it `-8` to `-12 dB` under `voxcpm2_local_tts` character lines so voice timbre stays 100% consistent across shots.
