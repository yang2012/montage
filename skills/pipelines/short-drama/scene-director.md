# Scene Director — Short-Drama Pipeline

## When to Use

You turn the approved `script` into a schema-valid `scene_plan` (`schemas/artifacts/scene_plan.schema.json`) with a 7-column storyboard, H3 `5 + 17k` frame budgets, de-contextualized character anchor specs, and verified shot-to-shot continuity locks.

## Process

### 1. De-Contextualized Character & Prop Anchors First
- Define one neutral-studio reference sheet per recurring character (front/3-quarter view, neutral daylight, plain grey backdrop, exact signature wardrobe, zero environmental props or colored rim lights).
- Define clean location plates separately so `minimax_h3_local_image` multi-ref editing combines `<Picture 1>` (character) + `<Picture 2>` (location) without color bleed.

### 2. Snap Every Shot to H3's `5 + 17k` Frame Grid (@ 24fps)
- **Short tier (`22, 39, 56, 73, 90, 107` frames — `0.92s..4.46s`)**: Use for insert close-ups, prop reveals, eye-line reactions, and quick cuts via `recipe: "multi-ref-turbo"`. **Closure rule**: assign **one single micro-action that completes and settles**; never cram two actions into a short-tier clip.
- **Trained tier (`124, 141, 158, 175, 192, 209..362` frames — `5.17s..15.08s`)**:
  - `9:16` single-ref 124f (`5.167s`) -> `sol-attn-portrait-124`
  - `16:9` multi-actor (`visible_actors >= 2`) 124f -> `omniref-vsa-124` (or `multi-ref-turbo`)
  - `16:9` single-ref 209f (`8.708s`) -> `ref2va-209` (plan `mute_209_tail: True` if dialogue/BGM covers `[4.1s -> end]`)

### 3. Seven-Column Storyboard Specification per Shot
Document in each scene/shot plan:
1. `shot_id` & grid `length` / `recipe`
2. Framing & camera trajectory (`35mm MCU, slow dolly-in`)
3. Reference bindings (`<Picture 1>` character anchor / prior last frame, `<Picture 2>` location)
4. Physical blocking & settling pose (with retention rules R1–R5)
5. Spoken line (`<d>[Chinese] ...</d>` vs external `voxcpm2_local_tts` dub)
6. Diegetic soundscape (`overall_soundscape`, explicitly `No speech` on silent shots)
7. `start_state` & `end_state` (`wardrobe`, `prop_hand`, `lighting`, `screen_direction`, `location`)

### 4. Validate Continuity Graph with `shot_continuity`
Before finishing `scene_plan`, run `shot_continuity` to verify zero locked-state drift across cuts:

```python
shot_continuity.execute({
    "operation": "check",
    "shots": [
        {
            "shot_id": "sh01",
            "start_state": {"location": "corridor", "wardrobe": "black_trench", "screen_direction": "left_to_right"},
            "end_state": {"location": "corridor", "wardrobe": "black_trench", "screen_direction": "left_to_right"},
        },
        {
            "shot_id": "sh02",
            "start_state": {"location": "corridor", "wardrobe": "black_trench", "screen_direction": "left_to_right"},
            "end_state": {"location": "corridor", "wardrobe": "black_trench", "screen_direction": "left_to_right"},
        },
    ],
    "links": [
        {
            "from_shot_id": "sh01",
            "to_shot_id": "sh02",
            "locks": ["location", "wardrobe", "screen_direction"],
            "allowed_changes": [],
        }
    ],
})
```
