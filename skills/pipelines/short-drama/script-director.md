# Script Director — Short-Drama Pipeline

## When to Use

You transform the approved `proposal_packet` into a schema-valid `script` (`schemas/artifacts/script.schema.json`) engineered for character-consistent H3 visual acting and frame-predictable `voxcpm2_local_tts` dialogue.

## Mandatory Story & Dialogue Gates

### 1. Causal Chain & Value Shift Table
Before writing dialogue, verify internally for every scene/section:
- **Entry state -> Trigger -> Action -> Exit state**: Every scene must flip a dramatic value (e.g., *safe -> exposed*, *trust -> suspicion*). Cut purely decorative exposition.
- **No unmotivated turns**: Every emotional shift must be caused by an observable action, prop reveal, or line inside the scene.

### 2. Character Knowledge Boundary Gate
- Track what each character knows at every beat. A character **cannot** reference a clue, betrayal, or off-screen event unless an earlier beat showed them learning it.

### 3. VoxCPM2 & H3 Dialogue Budgeting Rules
Read `.agents/skills/voxcpm2-tts/SKILL.md` and `.agents/skills/minimax-h3/SKILL.md` when drafting Mandarin lines:
- **<= 30 Chinese characters per clause**: VoxCPM2 internal punctuation pauses collapse past ~30 Han characters (`0.52/s` -> `0.09/s` at 38 chars). Break longer thoughts with `。`, `！`, or `？` into crisp `8–26` character beats.
- **No ellipses (`…`) or em-dashes (`——`) in timed shots**: Both cause 33–34% cross-seed duration variance. Use `，` or `。` instead, and express hesitation through physical acting beats in the shot description.
- **Chinese-only delivery cues**: Write voice performance cues in Chinese (e.g., `压低声音、克制`), never English `(calm, firm)`, so downstream `voxcpm2_local_tts` prosody is never contaminated.
- **Duration fit**: At normal Mandarin drama cadence (~3.8–4.5 chars/sec), a `124`-frame (`5.167s`) shot comfortably fits `14–20` characters of speech plus a reaction beat; a `209`-frame (`8.708s`) shot fits `22–32` characters (or `<= 16` characters in the first `4.0s` when `mute_209_tail: True` is planned).
