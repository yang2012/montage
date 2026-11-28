"""Standard-library YuE2 two-voice ABC score parser, validator, and beat-event compiler.

Ported from drama's validated `yue2-abc` helper suite (`abc_tools`, `compile_score`,
`instrumentalize`, `instrumental`). All rhythmic positions use exact quarter-note
`Fraction` arithmetic with zero external dependencies.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm
from typing import Any

VOICES = ("Vocal", "Ins")
DURATIONS = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48}
SECTIONS = {
    "intro",
    "verse",
    "pre-chorus",
    "chorus",
    "bridge",
    "interlude",
    "outro",
    "instrumental",
}
QUALITIES = (
    "",
    "m",
    "dim",
    "aug",
    "7",
    "maj7",
    "m7",
    "dim7",
    "m7b5",
    "sus4",
    "sus2",
    "6",
    "m6",
    "7sus4",
    "m(maj7)",
)
PITCH_NAME = r"[A-G](?:bb|##|b|#)?"
CHORD_RE = re.compile(
    PITCH_NAME
    + "(?:"
    + "|".join(re.escape(q) for q in QUALITIES)
    + ")(?:/"
    + PITCH_NAME
    + ")?"
)
TOKEN_RE = re.compile(
    r'"(?P<chord>[^"\n]*)"|\[K:(?P<key>[^\]\n]+)\]|'
    r"(?P<acc>\^\^|__|\^|_|=)?(?P<note>[A-Ga-gz])"
    r"(?P<oct>[,']*)(?P<duration>[0-9]*)(?P<tie>-?)"
    r"(?P<lyric>w:(?:(?![A-Ga-g][,']*[0-9])[^\s|])+)?"
)
NATURAL = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
KEYS = {
    **dict(
        zip(
            ("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"),
            range(-7, 8),
        )
    ),
    **dict(
        zip(
            ("Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"),
            range(-7, 8),
        )
    ),
}


class AbcError(ValueError):
    """Unsupported ABC notation or failed structural invariant."""


def _fail(condition: bool, message: str) -> None:
    if condition:
        raise AbcError(message)


def key_accidentals(key: str) -> dict[str, int]:
    _fail(key not in KEYS, f"Unsupported key {key!r}; use a standard major or minor K: field")
    count = KEYS[key]
    result = {letter: 0 for letter in NATURAL}
    for letter in ("FCGDAEB" if count > 0 else "BEADGCF")[: abs(count)]:
        result[letter] = 1 if count > 0 else -1
    return result


def meter_value(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", text)
    _fail(match is None, f"Unsupported meter {text!r}; write an explicit fraction")
    assert match is not None
    n, d = map(int, match.groups())
    _fail(d > 1024 or d & (d - 1) != 0, f"Unsupported meter denominator {d}")
    return n, d


@dataclass
class Voice:
    meter: tuple[int, int]
    key: str
    time: Fraction = Fraction(0)
    notes: list[list[Any]] = field(default_factory=list)
    lyrics: list[tuple[Fraction, str]] = field(default_factory=list)
    bars: list[tuple[Fraction, Fraction, tuple[int, int]]] = field(default_factory=list)
    chords: list[tuple[Fraction, str]] = field(default_factory=list)
    keys: list[tuple[Fraction, str]] = field(default_factory=list)
    pending: tuple[int, int] | None = None


@dataclass
class Score:
    text: str
    unit: Fraction
    bpm: int
    voices: dict[str, Voice]
    music_lines: dict[int, str]


def _parse_bar(body: str, voice: Voice, unit: Fraction, context: str) -> None:
    n, d = voice.meter
    length = Fraction(4 * n, d)
    start = voice.time
    offset = Fraction(0)
    local: dict[str, int] = {}
    if body == "Z":
        _fail(voice.pending is not None, f"{context}: tie enters a full-measure rest")
        offset = length
    else:
        cursor = 0
        while cursor < len(body):
            if body[cursor].isspace():
                cursor += 1
                continue
            match = TOKEN_RE.match(body, cursor)
            _fail(match is None, f"{context}: unsupported token at {body[cursor:cursor + 24]!r}")
            assert match is not None
            cursor = match.end()
            chord, key = match.group("chord", "key")
            _fail(offset >= length, f"{context}: event after measure end")
            if chord is not None:
                _fail(CHORD_RE.fullmatch(chord) is None, f"{context}: unsupported chord {chord!r}")
                voice.chords.append((start + offset, chord))
                continue
            if key is not None:
                key_accidentals(key)
                voice.key = key
                voice.keys.append((start + offset, key))
                local = {}
                continue
            note, acc, octave, tie = match.group("note", "acc", "oct", "tie")
            lyric = match.group("lyric")
            units = int(match.group("duration") or "1")
            _fail(units not in DURATIONS, f"{context}: unsupported duration {units}")
            duration = units * unit * 4
            _fail(offset + duration > length, f"{context}: note/rest exceeds meter duration")
            _fail("," in octave and "'" in octave, f"{context}: mixed octave marks")
            if note == "z":
                _fail(bool(acc or octave or tie), f"{context}: rest cannot carry accidental/octave/tie")
                _fail(voice.pending is not None, f"{context}: tie enters a rest")
            else:
                letter = note.upper()
                written = 60 + NATURAL[letter] + (12 if note.islower() else 0)
                written += 12 * (octave.count("'") - octave.count(","))
                alteration = local.get(letter, key_accidentals(voice.key)[letter])
                if acc:
                    alteration = {"=": 0, "_": -1, "__": -2, "^": 1, "^^": 2}[acc]
                    local[letter] = alteration
                pitch = written + alteration
                if voice.pending is not None:
                    old_pitch, old_written = voice.pending
                    if not acc and written == old_written:
                        pitch = old_pitch
                    _fail(pitch != old_pitch, f"{context}: tie changes pitch from {old_pitch} to {pitch}")
                    voice.notes[-1][2] += duration
                else:
                    _fail(not 0 <= pitch <= 127, f"{context}: pitch {pitch} outside MIDI range")
                    voice.notes.append([start + offset, pitch, duration])
                voice.pending = (pitch, written) if tie else None
            if lyric:
                voice.lyrics.append((start + offset, lyric[2:]))
            offset += duration
    _fail(offset != length, f"{context}: duration {offset} != meter duration {length}")
    voice.bars.append((start, length, voice.meter))
    voice.time += length


def parse_abc(text: str) -> Score:
    """Parse and structurally verify a YuE2 two-voice ABC score."""
    lines = text.splitlines()
    _fail(len(lines) < 12, "Incomplete native two-voice ABC")
    _fail(lines[0:2] != ["X:1", "T:"], "Expected native X:1 and blank T: header")
    _fail(not lines[2].startswith("M:"), "Missing header M:")
    meter = meter_value(lines[2][2:])
    unit_match = re.fullmatch(r"L:1/([1-9][0-9]*)", lines[3])
    _fail(unit_match is None, "Expected L:1/<power of two>")
    assert unit_match is not None
    denominator = int(unit_match.group(1))
    _fail(denominator > 1024 or denominator & (denominator - 1) != 0, "Unsupported L: denominator")
    unit = Fraction(1, denominator)
    tempo_match = re.fullmatch(r"Q:1/4=([1-9][0-9]*)", lines[4])
    _fail(tempo_match is None, "Expected integer quarter-note tempo Q:1/4=<BPM>")
    assert tempo_match is not None
    expected_voices = [
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
    ]
    _fail(lines[5:7] != expected_voices, "Preserve native Vocal and Ins voice definitions")
    _fail(not lines[7].startswith("K:"), "Missing header K:")
    key = lines[7][2:]
    key_accidentals(key)
    voices = {name: Voice(meter, key, keys=[(Fraction(0), key)]) for name in VOICES}
    music_lines: dict[int, str] = {}
    cursor = 8
    group = 0
    while cursor < len(lines):
        while cursor < len(lines) and lines[cursor].startswith("% "):
            cursor += 1
        _fail(cursor == len(lines), "Dangling section comment without music")
        group += 1
        counts = []
        for name in VOICES:
            context = f"group {group}, {name}"
            _fail(cursor >= len(lines) or lines[cursor] != f"V: {name}", f"{context}: expected V: {name}")
            cursor += 1
            voice = voices[name]
            fields: set[str] = set()
            while cursor < len(lines) and lines[cursor].startswith(("M:", "K:")):
                field_name, value = lines[cursor].split(":", 1)
                _fail(field_name in fields, f"{context}: duplicate {field_name}: field")
                fields.add(field_name)
                if field_name == "M":
                    voice.meter = meter_value(value)
                else:
                    key_accidentals(value)
                    voice.key = value
                    voice.keys.append((voice.time, value))
                cursor += 1
            _fail(cursor >= len(lines), f"{context}: missing music line")
            line = lines[cursor]
            _fail(not line.endswith("|"), f"{context}: music line must end with a plain barline")
            music_lines[cursor] = name
            cursor += 1
            bars: list[str] = []
            for bar in line[:-1].split("|"):
                bar = bar.strip()
                _fail(not bar, f"{context}: empty measure or unsupported barline")
                rest = re.fullmatch(r"Z([2-4])?", bar)
                if rest:
                    bars.extend(["Z"] * int(rest.group(1) or "1"))
                else:
                    bars.append(bar)
            _fail(not 1 <= len(bars) <= 4, f"{context}: expected 1-4 measures per group")
            counts.append(len(bars))
            for bar in bars:
                _parse_bar(bar, voice, unit, f"{context}, bar {len(voice.bars) + 1}")
        _fail(counts[0] != counts[1], f"group {group}: voices have different measure counts")
    for name, voice in voices.items():
        _fail(voice.pending is not None, f"{name}: unresolved tie at end of score")
    _fail(voices["Ins"].chords != [], "Native chord symbols belong in Vocal, not Ins")
    _fail(voices["Vocal"].bars != voices["Ins"].bars, "Voice meter/time grids differ")
    _fail(voices["Vocal"].keys != voices["Ins"].keys, "Voice key-change timelines differ")
    return Score(text, unit, int(tempo_match.group(1)), voices, music_lines)


def score_report(score: Score) -> dict[str, Any]:
    return {
        "sha256": hashlib.sha256(score.text.encode("utf-8")).hexdigest(),
        "bpm": score.bpm,
        "unit_length": str(score.unit),
        "duration_quarters": str(score.voices["Vocal"].time),
        "nominal_duration_seconds": round(float(score.voices["Vocal"].time * 60 / score.bpm), 3),
        "voices": {
            name: {
                "sounding_notes": len(v.notes),
                "measures": len(v.bars),
                "chords": [[str(t), sym] for t, sym in v.chords],
            }
            for name, v in score.voices.items()
        },
    }


def validate_yue2_score(text: str) -> Score:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("ABC must be non-empty text.")
    score = parse_abc(text)
    has_lyrics = any(bool(v.lyrics) for v in score.voices.values())
    if score.voices["Vocal"].notes and not has_lyrics:
        raise ValueError(
            "Vocal voice contains sounding notes without lyrics; move lead melody to Ins for instrumental BGM."
        )
    if not score.voices["Ins"].notes and not has_lyrics:
        raise ValueError("Ins voice has no sounding notes.")
    for _, _, (_, d) in score.voices["Ins"].bars:
        if score.unit.denominator % (4 * d):
            raise ValueError("L: unit length is too coarse for the four-subbeat grid.")
    prev = None
    for line in text.splitlines():
        if line.startswith("% "):
            label = line[2:]
            if label not in SECTIONS or label == prev:
                raise ValueError(f"Invalid or duplicate section comment: {label!r}")
            prev = label
    return score


def lyric_tags(text: str) -> str:
    labels = [line[2:] for line in text.splitlines() if line.startswith("% ")]
    return "\n\n".join("[" + x.title() + "]" for x in labels) + ("\n" if labels else "")


def score_lyrics(text: str) -> str:
    score = parse_abc(text)
    words = [
        syllable
        for voice in score.voices.values()
        for _, syllable in voice.lyrics
        if syllable and syllable != "-"
    ]
    if not words:
        return ""
    sections = lyric_tags(text)
    body = " ".join(words)
    return f"{sections}{body}" if sections else body


def _fraction(value: Any, context: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{context}: use integer or fraction string, not float")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"{context}: invalid fraction {value!r}") from exc


def _lengths(value: Fraction) -> list[int]:
    if value.denominator != 1 or value <= 0:
        raise ValueError(f"Unrepresentable duration in ABC units: {value}")
    left = int(value)
    result: list[int] = []
    for part in sorted(DURATIONS, reverse=True):
        while left >= part:
            result.append(part)
            left -= part
    return result


def _spelling(pitch: int, key: str, active: dict[str, int]) -> str:
    signature = key_accidentals(key)
    prefer_sharp = sum(signature.values()) >= 0
    candidates = []
    for letter, pc in NATURAL.items():
        for alteration in (-1, 0, 1):
            base = pitch - alteration - 60 - pc
            if base % 12:
                continue
            octave = base // 12
            rank = (
                alteration != signature[letter],
                abs(alteration),
                (alteration < 0) if prefer_sharp else (alteration > 0),
            )
            candidates.append((rank, letter, alteration, octave))
    _, letter, alteration, octave = min(candidates)
    accidental = ""
    if alteration != active.get(letter, signature[letter]):
        accidental = {-1: "_", 0: "=", 1: "^"}[alteration]
        active[letter] = alteration
    name = (
        letter + "," * (-octave)
        if octave < 0
        else (letter if octave == 0 else letter.lower() + "'" * (octave - 1))
    )
    return accidental + name


def _compress_bars(bars: list[str]) -> str:
    result: list[str] = []
    index = 0
    while index < len(bars):
        if bars[index] != "Z":
            result.append(bars[index] + "|")
            index += 1
            continue
        end = index + 1
        while end < len(bars) and bars[end] == "Z":
            end += 1
        count = end - index
        result.append("Z" + (str(count) if count > 1 else "") + "|")
        index = end
    return "".join(result)


def compile_yue2_events(data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Compile `{bpm, key, bars, notes, chords?}` into YuE2 instrumental ABC."""
    if not isinstance(data, dict) or set(data) - {"bpm", "key", "bars", "notes", "chords"}:
        raise ValueError("Score requires bpm, key, bars, notes, and optional chords.")
    bpm = data.get("bpm")
    if type(bpm) is not int or bpm <= 0:
        raise ValueError("bpm must be a positive integer quarter-note tempo.")
    key = str(data.get("key", "C"))
    key_accidentals(key)
    raw_bars = data.get("bars")
    if not isinstance(raw_bars, list) or not raw_bars:
        raise ValueError("bars must be a non-empty list.")

    bars: list[dict[str, Any]] = []
    cur_time = Fraction(0)
    meter = "4/4"
    section: str | None = None
    unit_denominator = 32
    for i, item in enumerate(raw_bars):
        if not isinstance(item, dict) or set(item) - {"meter", "key", "section"}:
            raise ValueError(f"bar {i + 1}: only meter, key, and section are supported")
        meter = str(item.get("meter", meter))
        key = str(item.get("key", key))
        n, d = meter_value(meter)
        key_accidentals(key)
        unit_denominator = lcm(unit_denominator, 4 * d)
        incoming = item.get("section", section)
        if incoming is not None and incoming not in SECTIONS:
            raise ValueError(f"bar {i + 1}: section must be one of {sorted(SECTIONS)}")
        section = incoming
        end = cur_time + Fraction(4 * n, d)
        bars.append({"start": cur_time, "end": end, "meter": meter, "key": key, "section": section})
        cur_time = end

    notes: list[tuple[Fraction, int, Fraction]] = []
    for i, item in enumerate(data.get("notes") or []):
        if not isinstance(item, list) or len(item) != 3:
            raise ValueError(f"note {i + 1}: expected [onset, duration, MIDI_pitch]")
        start = _fraction(item[0], f"note {i + 1} onset")
        duration = _fraction(item[1], f"note {i + 1} duration")
        pitch = item[2]
        if type(pitch) is not int or not 0 <= pitch <= 127:
            raise ValueError(f"note {i + 1}: MIDI pitch must be an integer 0..127")
        if start < 0 or duration <= 0 or start + duration > cur_time:
            raise ValueError(f"note {i + 1}: onset/duration exceeds score length")
        notes.append((start, pitch, duration))
        unit_denominator = lcm(unit_denominator, (start / 4).denominator, (duration / 4).denominator)
    notes.sort()
    if not notes:
        raise ValueError("Instrumental score has no sounding notes.")
    for a, b in zip(notes, notes[1:]):
        if a[0] + a[2] > b[0]:
            raise ValueError(f"Overlapping melody notes at quarter {b[0]}; reduce to monophonic lead.")

    chords: list[tuple[Fraction, str]] = []
    for i, item in enumerate(data.get("chords") or []):
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"chord {i + 1}: expected [onset, symbol]")
        when = _fraction(item[0], f"chord {i + 1} onset")
        symbol = str(item[1])
        if when < 0 or when >= cur_time or not CHORD_RE.fullmatch(symbol):
            raise ValueError(f"chord {i + 1}: unsupported chord symbol or onset")
        chords.append((when, symbol))
        unit_denominator = lcm(unit_denominator, (when / 4).denominator)
    chords.sort()
    if any(a[0] == b[0] for a, b in zip(chords, chords[1:])):
        raise ValueError("Duplicate chord events at the same onset.")
    if unit_denominator > 1024 or unit_denominator & (unit_denominator - 1):
        raise ValueError("Rhythm falls outside power-of-two grid; quantize tuplets explicitly.")

    unit_quarters = Fraction(4, unit_denominator)
    ins: list[str] = []
    vocal: list[str] = []
    for bar in bars:
        start, end = bar["start"], bar["end"]
        bar_events = [x for x in notes if x[0] < end and x[0] + x[2] > start]
        pieces: list[str] = []
        cursor = start
        active: dict[str, int] = {}
        for onset, pitch, duration in bar_events:
            a, b = max(start, onset), min(end, onset + duration)
            if a > cursor:
                pieces.extend(
                    "z" + (str(n) if n != 1 else "")
                    for n in _lengths((a - cursor) / unit_quarters)
                )
            parts = _lengths((b - a) / unit_quarters)
            for idx_p, cnt in enumerate(parts):
                tie = "-" if idx_p < len(parts) - 1 or b < onset + duration else ""
                pieces.append(_spelling(pitch, bar["key"], active) + (str(cnt) if cnt != 1 else "") + tie)
            cursor = b
        if cursor < end:
            pieces.extend(
                "z" + (str(n) if n != 1 else "")
                for n in _lengths((end - cursor) / unit_quarters)
            )
        ins.append("".join(pieces) if bar_events else "Z")

        cur_chord = next((sym for when, sym in reversed(chords) if when <= start), None)
        changes = [(start, cur_chord)] + [(when, sym) for when, sym in chords if start < when < end]
        v_chunks: list[str] = []
        for idx_c, (when, sym) in enumerate(changes):
            stop = changes[idx_c + 1][0] if idx_c + 1 < len(changes) else end
            v_chunks.append(('"' + sym + '"') if sym else "")
            v_chunks.append(
                "".join(
                    "z" + (str(n) if n != 1 else "")
                    for n in _lengths((stop - when) / unit_quarters)
                )
            )
        vocal.append("".join(v_chunks) if any(sym for _, sym in changes) else "Z")

    lines = [
        "X:1",
        "T:",
        "M:" + bars[0]["meter"],
        f"L:1/{unit_denominator}",
        f"Q:1/4={bpm}",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
        "K:" + bars[0]["key"],
    ]
    index = 0
    while index < len(bars):
        bar = bars[index]
        prev = bars[index - 1] if index else bar
        end_idx = index + 1
        while (
            end_idx < len(bars)
            and end_idx - index < 4
            and all(bars[end_idx][k] == bar[k] for k in ("meter", "key", "section"))
        ):
            end_idx += 1
        if bar["section"] is not None and (index == 0 or bar["section"] != prev["section"]):
            lines.append("% " + bar["section"])
        for v_name, rendered in (("Vocal", vocal), ("Ins", ins)):
            lines.append("V: " + v_name)
            if bar["meter"] != prev["meter"]:
                lines.append("M:" + bar["meter"])
            if bar["key"] != prev["key"]:
                lines.append("K:" + bar["key"])
            lines.append(_compress_bars(rendered[index:end_idx]))
        index = end_idx

    text = "\n".join(lines) + "\n"
    parsed = validate_yue2_score(text)
    rep = score_report(parsed)
    rep["event_roundtrip"] = True
    return text, rep
