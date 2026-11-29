---
name: voxcpm2-tts
description: |
  Synthesize zero-shot Chinese and multilingual character dialogue or narration locally on DGX Spark with OpenBMB VoxCPM2 (`voxcpm2_local_tts`). Covers the 8 production rules for reference audio trimming, Chinese-only style prefixes, tempo control, 30-character sentence splitting, and punctuation discipline.
---

# VoxCPM2 Local Speech (`voxcpm2_local_tts`)

`voxcpm2_local_tts` runs `OpenBMB/VoxCPM2` (`voxcpm2-v1`, BF16, 48 kHz mono, 10 steps, CFG 2.0) in its isolated Python environment on DGX Spark over direct LAN SSH (`SPARK_SSH_HOST`, default `spark-justin`). Set `TTS_LOCAL_MODEL=voxcpm2` in `.env` so `tts_selector` pins `preferred_provider="auto"` to `voxcpm2_local_tts` whenever Spark is reachable.

## Production Rules (Empirically Verified Across 97 Takes)

1. **Trim reference audio to the first 7 seconds (`trim_reference_to_7s: True`)**
   Using the first 7.0 seconds of a clean reference clip cuts cross-seed timbre dispersion from `0.299` down to `0.178` without hurting speaker similarity or transcript completeness. Do **not** trim down to 3.5 seconds (dispersion regresses).
2. **Never use English style prefixes — Chinese or none only**
   An English prefix like `(calm, firm, no shouting)` is not spoken aloud, **but** it contaminates Mandarin prosody: F0 drops by ~15 Hz, dynamic range shrinks by ~3 dB, and voiced ratio drops by ~11 percentage points ("mixed Chinese-English" accent drift). `voxcpm2_local_tts` rejects ASCII letters inside `style_prefix` or leading `(...)` prefixes in `text`. Use Chinese tags like `平静、坚定` or omit `style_prefix` completely.
3. **Control speaking rate ONLY via reference tempo (`reference_speed_atempo`)**
   VoxCPM2 `generate()` has no speed parameter. Reference speaking rate transfers monotonically to output duration (`0.85` slower -> ~7.68s, `1.0` normal -> ~7.31s, `1.18` faster -> ~5.87s). Use `reference_speed_atempo` (`0.7`–`1.4`) to time-stretch the 16 kHz PCM16 reference with pitch preserved (`atempo`), rather than time-stretching the generated take.
4. **Split lines longer than 30 Chinese characters (`auto_split_long_text: True`)**
   Internal punctuation pauses collapse on long lines (pause rate drops from `0.52/s` at 28 chars to `0.09/s` at 38 chars). Keep dialogue beats <= 30 Han characters per clause; `voxcpm2_local_tts` automatically splits longer multi-sentence inputs at `。！？；` and joins the 48 kHz takes with a clean `silence_gap_ms` pause.
5. **Avoid ellipses (`…`) and em-dashes (`——`) when duration must be predictable**
   Lines containing `…` or `——` exhibit 33–34% cross-seed duration spread versus ~6% with plain periods (`。`). Replace them with `，` or `。` when cutting to a tight shot window.
6. **Reference clip selection sets the character's emotional baseline**
   A calm declarative 7s reference yields narrower dynamic range (25–31 dB) than a reference containing a question or emotional turn (32–35 dB). Picking the reference clip chooses the performance baseline more strongly than prompt wording.
7. **Screen new candidate references for clone fidelity**
   Normal zero-shot clones shift pitch by `+4` to `+26 Hz`, while incompatible reference clips can collapse pitch/timbre completely. Audition one short line with a fixed `seed` before batching a full scene.
8. **Never use `prompt_wav_path` continuation mode**
   VoxCPM2's continuation mode (`prompt_wav_path` + `prompt_text`) reads stage directions aloud 18/18 times and flattens prosody. `voxcpm2_local_tts` exclusively uses zero-shot `reference_wav_path` (or explicit audition-only `voice_mode: "unconditioned"` when no reference exists yet).
9. **Blind A/B auditions & global `voice_library` persistence**
   Before auditioning from scratch, query `voice_library` (`operation: "list"`) for an existing approved 7s reference anchor. When auditioning a new voice, generate **3–5 unlabelled candidates (`Voice A/B/C...`)** on the same line and let the user select by ear—never choose a voice timbre unilaterally. Save newly approved 7s references with `voice_library` (`operation: "save"`).

## Usage Examples

### Character line with approved reference WAV

```python
voxcpm2_local_tts.execute({
    "text": "先把灯关掉。外面的巡逻艇还没走远。",
    "reference_wav_path": "projects/my-drama/assets/voices/chenye_ref.wav",
    "style_prefix": "压低声音、冷静",
    "trim_reference_to_7s": True,
    "reference_speed_atempo": 0.95,
    "seed": 20261118,
    "output_path": "projects/my-drama/assets/audio/sc01_line01.wav",
})
```

### Unconditioned voice audition (candidates only, requires human listen review)

```python
voxcpm2_local_tts.execute({
    "text": "档案室第三排，少了一份去年的航行记录。",
    "voice_mode": "unconditioned",
    "seed": 108,
    "output_path": "projects/my-drama/assets/audio/audition_108.wav",
})
```
