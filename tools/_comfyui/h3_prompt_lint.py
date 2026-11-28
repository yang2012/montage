"""MiniMax H3 duration grid, reference-slot verifier, and prompt lint helpers.

Ported from the DGX Spark production rules:
- Frame grid: ``5 + 17k`` at 24fps — trained tier ``124..362`` (5.167s..15.083s),
  measured short tier ``22..107`` (0.917s..4.458s).
- Structure-field CJK lint: everything outside ``<d>...</d>`` dialogue payloads
  should be written in English across the six official Ref2VA sections.
- Reference slot bounds & R1-R5 identity compliance checks.
"""

from __future__ import annotations

import re
from typing import Any

FPS = 24
TRAINED_FRAMES: tuple[int, ...] = tuple(124 + 17 * i for i in range(15))  # 124..362
SHORT_FRAMES: tuple[int, ...] = tuple(22 + 17 * i for i in range(6))      # 22..107
VALID_H3_FRAMES: tuple[int, ...] = SHORT_FRAMES + TRAINED_FRAMES
MAX_H3_FRAMES: int = VALID_H3_FRAMES[-1]
MAX_H3_DURATION_SEC: float = MAX_H3_FRAMES / FPS

SECTIONS: tuple[str, ...] = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "integrated_multimodal_description",
    "overall_soundscape",
    "non_diegetic_music",
)
_HEADER_RE = re.compile(
    r"^(%s):\s*$" % "|".join(re.escape(s) for s in SECTIONS), re.MULTILINE
)
_HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_FULLWIDTH_RE = re.compile(r"[\u3000-\u303f\uff01-\uff60\uffe0-\uffee]")
_DIALOGUE_RE = re.compile(r"<d>.*?</d>", re.DOTALL)
_PIC_RE = re.compile(r"<Picture\s+(\d+)>")
_VID_RE = re.compile(r"<Video\s+(\d+)>")
_AUD_RE = re.compile(r"<Audio\s+(\d+)>")


def h3_frame_tier(frames: int) -> str | None:
    """Return ``'trained'``, ``'measured-short'``, or ``None`` if off-grid."""
    if frames in TRAINED_FRAMES:
        return "trained"
    if frames in SHORT_FRAMES:
        return "measured-short"
    return None


def snap_duration_to_h3_frames(seconds: float) -> dict[str, Any]:
    """Find the smallest covering H3 grid point (``up``) and closest point (``near``)."""
    if seconds <= 0:
        raise ValueError(f"duration must be positive; got {seconds}")
    if seconds > MAX_H3_DURATION_SEC + 1e-6:
        raise ValueError(
            f"requested duration {seconds:.3f}s exceeds single-shot H3 ceiling "
            f"{MAX_H3_FRAMES} frames ({MAX_H3_DURATION_SEC:.3f}s); split into two shots "
            "and chain via last-frame continuation."
        )
    up = next(f for f in VALID_H3_FRAMES if (f / FPS) >= seconds - 1e-6)
    near = min(VALID_H3_FRAMES, key=lambda f: abs((f / FPS) - seconds))
    return {
        "requested_seconds": round(seconds, 4),
        "recommended_frames": up,
        "recommended_seconds": round(up / FPS, 4),
        "recommended_tier": h3_frame_tier(up),
        "nearest_frames": near,
        "nearest_seconds": round(near / FPS, 4),
        "nearest_tier": h3_frame_tier(near),
    }


def check_h3_reference_labels(
    prompt: str,
    *,
    num_images: int,
    num_videos: int = 0,
    num_audios: int = 0,
) -> dict[str, Any]:
    """Validate ``<Picture i>`` / ``<Video k>`` / ``<Audio j>`` against bound slots."""
    errors: list[str] = []
    warnings: list[str] = []

    pics = [int(m) for m in _PIC_RE.findall(prompt)]
    vids = [int(m) for m in _VID_RE.findall(prompt)]
    auds = [int(m) for m in _AUD_RE.findall(prompt)]

    for p in pics:
        if p < 1 or p > num_images:
            errors.append(
                f"<Picture {p}> is out of bounds for {num_images} bound reference image(s)"
            )
    for v in vids:
        if v < 1 or v > num_videos:
            errors.append(
                f"<Video {v}> is out of bounds for {num_videos} bound motion video(s)"
            )
    for a in auds:
        if a < 1 or a > num_audios:
            errors.append(
                f"<Audio {a}> is out of bounds for {num_audios} bound audio input(s)"
            )

    uncited_pics = [i for i in range(1, num_images + 1) if i not in set(pics)]
    if uncited_pics:
        warnings.append(
            f"connected image slot(s) not cited in prompt: {[f'<Picture {i}>' for i in uncited_pics]}"
        )
    uncited_vids = [i for i in range(1, num_videos + 1) if i not in set(vids)]
    if uncited_vids:
        warnings.append(
            f"connected video slot(s) not cited in prompt: {[f'<Video {i}>' for i in uncited_vids]}"
        )

    # Check R4 weakener anti-pattern from h3-ref2va-identity-spec.md
    if "soft appearance reference" in prompt.lower():
        warnings.append(
            "R4 advisory: avoid 'soft appearance reference'; use official retention_analysis markers "
            "(fully_preserved / partially_preserved / attribute_transfer / weak_reference)."
        )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "cited_pictures": sorted(set(pics)),
        "cited_videos": sorted(set(vids)),
        "cited_audios": sorted(set(auds)),
    }


def lint_h3_prompt_cjk(prompt: str) -> dict[str, Any]:
    """Measure Han characters outside ``<d>...</d>`` dialogue payloads."""
    masked = _DIALOGUE_RE.sub(lambda m: " " * len(m.group(0)), prompt)
    positions = [(m.start(), m.group(1)) for m in _HEADER_RE.finditer(prompt)]
    hits: list[tuple[int, str]] = []
    for match in _HAN_RE.finditer(masked):
        sec_name = "(headerless)"
        for start, name in positions:
            if start <= match.start():
                sec_name = name
            else:
                break
        hits.append((match.start(), sec_name))

    by_section: dict[str, int] = {}
    for _, sec_name in hits:
        by_section[sec_name] = by_section.get(sec_name, 0) + 1

    snippets = []
    for pos, sec_name in hits[:3]:
        s = max(0, pos - 30)
        e = min(len(masked), pos + 30)
        snippets.append(
            {"section": sec_name, "context": masked[s:e].replace("\n", " ").strip()}
        )

    return {
        "total_chars": len(prompt),
        "cjk_chars_outside_dialogue": len(hits),
        "cjk_ratio": round(len(hits) / len(prompt), 6) if prompt else 0.0,
        "fullwidth_punctuation": len(_FULLWIDTH_RE.findall(masked)),
        "by_section": by_section,
        "snippets": snippets,
        "clean": len(hits) == 0,
    }


def inject_h3_prompt_enhancements(
    prompt: str,
    *,
    actor_count: int | None = None,
    spatial_layout: str | None = None,
    location_picture_indices: list[int] | None = None,
) -> str:
    """Inject opt-in Hell Grind high-ROI prompt clauses without mutating omitted fields.

    1. ``actor_count``: Inserts ``EXACT N CHARACTERS — NO DUPLICATES.`` into ``summary:``.
    2. ``spatial_layout``: Inserts scene-level spatial map before ``Camera:`` in
       ``detailed_description:`` (or appends to ``detailed_description:``).
    3. ``location_picture_indices``: Appends ``do not inherit its framing, camera angle,
       or color grade`` guard for environment/location reference slots.
    """
    out = prompt
    if actor_count is not None and int(actor_count) > 0:
        header = f"EXACT {int(actor_count)} CHARACTERS — NO DUPLICATES."
        if header not in out:
            if "summary:\n" in out:
                out = out.replace("summary:\n", f"summary:\n{header} ", 1)
            else:
                out = f"{header}\n{out}"

    if spatial_layout and spatial_layout.strip():
        clean_layout = " ".join(spatial_layout.strip().split())
        clause = f"Spatial layout: {clean_layout}"
        if clause not in out:
            if "Camera:" in out:
                out = out.replace("Camera:", f"{clause}\nCamera:", 1)
            elif "detailed_description:\n" in out:
                out = out.replace(
                    "detailed_description:\n",
                    f"detailed_description:\n{clause}\n",
                    1,
                )
            else:
                out = f"{out}\n{clause}"

    if location_picture_indices:
        guards = [
            f"<Picture {int(idx)}> (location/environment reference): do not inherit its framing, camera angle, or color grade."
            for idx in sorted({int(x) for x in location_picture_indices if int(x) >= 1})
        ]
        if guards:
            block = "\n".join(guards)
            if "retention_analysis:\n" in out:
                out = out.replace(
                    "retention_analysis:\n",
                    f"retention_analysis:\n{block}\n",
                    1,
                )
            else:
                out = f"{out}\n{block}"

    return out
