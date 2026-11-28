"""Local Pose/Costume/Face reference plate, character voice reference, and 3D asset catalog.

Indexes the migrated standalone asset libraries under `<repo>/.local/`:
- `.local/reference-library/` (`POSE_REFERENCE_LIBRARY_DIR`): 3,739 prepared PNG
  reference plates (1,439 poses across 5 views, 1,407 costumes across 8 categories,
  893 faces) ready for `minimax_h3_local_image` multi-reference conditioning
  (`<Picture 1>` pose + `<Picture 2>` costume + `<Picture 3>` face).
- `.local/voice-references/`: Approved character voice reference WAVs for
  `voxcpm2_local_tts`.
- `.local/3d-assets/polyhaven/`: Local PolyHaven PBR 3D assets.

Compliance rule: Reference plates are strictly for local conditioning input; never
copy raw reference plate bytes into published deliverables.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tools.base_tool import (
    BaseTool,
    Determinism,
    ExecutionMode,
    ResourceProfile,
    ToolResult,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REF_LIB_DIR = _REPO_ROOT / ".local" / "reference-library"
DEFAULT_VOICE_REF_DIR = _REPO_ROOT / ".local" / "voice-references"
DEFAULT_POLYHAVEN_DIR = _REPO_ROOT / ".local" / "3d-assets" / "polyhaven"


def resolve_reference_library_dir(override: str | None = None) -> Path:
    if override and override.strip():
        return Path(override.strip()).expanduser().resolve()
    env_val = os.environ.get("POSE_REFERENCE_LIBRARY_DIR", "").strip()
    if env_val:
        return Path(env_val).expanduser().resolve()
    return DEFAULT_REF_LIB_DIR


def _resolve_plate_path(root: Path, item: dict[str, Any]) -> Path | None:
    rel = str(item.get("preparedFile") or "")
    candidates: list[Path] = []
    if rel:
        candidates.append(root / rel)
        # Fallback to direct role/<filename> folder if _prepared/ is absent
        p_rel = Path(rel)
        if len(p_rel.parts) >= 2 and p_rel.parts[0] == "_prepared":
            candidates.append(root.joinpath(*p_rel.parts[1:]))
    role = str(item.get("role") or "")
    local_id = str(item.get("localId") or "")
    if role and local_id:
        candidates.append(root / role / f"{local_id}.png")
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return candidates[0].resolve() if candidates else None


class PoseReferenceCatalog(BaseTool):
    """Search 3,739 local pose/costume/face conditioning plates, voice refs, and 3D assets."""

    name = "pose_reference_catalog"
    version = "0.1.0"
    tier = ToolTier.CORE
    capability = "graphics"
    provider = "local_catalog"
    stability = ToolStability.BETA
    runtime = ToolRuntime.LOCAL
    execution_mode = ExecutionMode.SYNC
    determinism = Determinism.DETERMINISTIC
    cost_per_unit = 0.0

    dependencies = []
    agent_skills = ["minimax-h3", "voxcpm2-tts"]

    capabilities = [
        "pose_reference_search",
        "costume_reference_search",
        "face_reference_search",
        "trio_reference_bundle",
        "voice_reference_lookup",
    ]
    best_for = [
        "selecting exact pose (front/side/diag/high/low), costume, and face reference PNGs for H3-Image multi-ref character keyframes",
        "discovering migrated local character voice reference WAVs for VoxCPM2 TTS and local PolyHaven 3D assets",
    ]
    fallback = "image_selector"
    fallback_tools = ["image_selector"]

    resource_profile = ResourceProfile(
        cpu_cores=1,
        ram_mb=256,
        vram_mb=0,
        disk_mb=50,
        network_required=False,
    )

    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["search", "bundle_trio", "list_voices", "list_3d_assets"],
                "default": "search",
            },
            "role": {
                "type": "string",
                "enum": ["pose", "costume", "face"],
                "description": "Reference plate category for operation='search'.",
            },
            "view": {
                "type": "string",
                "enum": ["front", "side", "diag", "diagonal", "high", "low"],
                "description": "Camera angle filter for pose plates.",
            },
            "series": {
                "type": "string",
                "enum": ["full_std", "full_sexy", "upper", "duo"],
                "description": "Pose framing series ('upper' for medium/close-up, 'full_std' for full body, 'duo' for two-shots).",
            },
            "category": {
                "type": "string",
                "description": "Costume season/style category (e.g. 'autumn', 'winter', 'spring', 'summer', 'party').",
            },
            "hair_length": {
                "type": "string",
                "enum": ["short", "semilong", "medium", "long"],
                "description": "Hair length filter for face plates.",
            },
            "query": {
                "type": "string",
                "description": "Free-text keyword filter matched against tags, color, group, main item, and localId.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 8,
            },
            "library_dir": {
                "type": "string",
                "description": "Optional override path to reference-library directory.",
            },
        },
    }

    def get_status(self) -> ToolStatus:
        root = resolve_reference_library_dir()
        if (root / "catalog.json").is_file():
            return ToolStatus.AVAILABLE
        return ToolStatus.UNAVAILABLE

    def estimate_cost(self, inputs: dict[str, Any]) -> float:
        return 0.0

    @staticmethod
    def _matches(item: dict[str, Any], inputs: dict[str, Any], *, force_role: str | None = None) -> bool:
        role = force_role or inputs.get("role")
        if role and item.get("role") != role:
            return False

        item_role = item.get("role")
        local_id = str(item.get("localId") or "").lower()
        hay = " ".join(
            [
                local_id,
                str(item.get("cat") or ""),
                str(item.get("group") or ""),
                str(item.get("main") or ""),
                str(item.get("color") or ""),
                str(item.get("view") or ""),
                str(item.get("series") or ""),
                str(item.get("hairLength") or item.get("hair") or ""),
                " ".join(str(t) for t in (item.get("tags") or [])),
            ]
        ).lower()

        if item_role == "pose":
            view = str(inputs.get("view") or "").strip().lower()
            if view:
                norm_v = "diag" if view == "diagonal" else view
                if norm_v not in hay and view not in hay:
                    return False
            series = str(inputs.get("series") or "").strip().lower()
            if series and series not in hay:
                return False

        if item_role == "costume":
            cat = str(inputs.get("category") or "").strip().lower()
            if cat and cat not in hay:
                return False

        if item_role == "face":
            hl = str(inputs.get("hair_length") or "").strip().lower()
            if hl and hl not in hay:
                return False

        q = str(inputs.get("query") or "").strip().lower()
        if q and item_role in (role, None):
            for tok in q.split():
                if tok not in hay:
                    return False
        return True

    @staticmethod
    def _serialize_plate(root: Path, item: dict[str, Any]) -> dict[str, Any]:
        p = _resolve_plate_path(root, item)
        return {
            "asset_id": item.get("assetId"),
            "local_id": item.get("localId"),
            "role": item.get("role"),
            "file_path": str(p) if p else None,
            "exists": bool(p and p.is_file()),
            "size": item.get("preparedSize"),
            "category": item.get("cat"),
            "group": item.get("group"),
            "main": item.get("main"),
            "color": item.get("color"),
            "tags": item.get("tags") or [],
            "local_conditioning_only": True,
        }

    def execute(self, inputs: dict[str, Any]) -> ToolResult:
        try:
            op = str(inputs.get("operation") or "search").strip()

            if op == "list_voices":
                v_cat = DEFAULT_VOICE_REF_DIR / "catalog.json"
                if not v_cat.is_file():
                    return ToolResult(
                        success=True,
                        data={"operation": "list_voices", "count": 0, "voices": []},
                    )
                raw_v = json.loads(v_cat.read_text(encoding="utf-8"))
                voices = []
                q = str(inputs.get("query") or "").strip().lower()
                for v in raw_v.get("items") or []:
                    if q and q not in str(v.get("name", "")).lower():
                        continue
                    fp = (DEFAULT_VOICE_REF_DIR / str(v["file"])).resolve()
                    voices.append(
                        {
                            "name": v.get("name"),
                            "version_id": v.get("versionId"),
                            "wav_path": str(fp),
                            "exists": fp.is_file(),
                            "bytes": v.get("bytes"),
                            "license_note": ((v.get("metadata") or {}).get("source") or {}).get("license"),
                        }
                    )
                return ToolResult(
                    success=True,
                    data={"operation": "list_voices", "count": len(voices), "voices": voices},
                )

            if op == "list_3d_assets":
                assets = []
                if DEFAULT_POLYHAVEN_DIR.is_dir():
                    for child in sorted(DEFAULT_POLYHAVEN_DIR.iterdir()):
                        if child.is_dir():
                            files = [str(f.resolve()) for f in sorted(child.rglob("*")) if f.is_file()]
                            assets.append({"name": child.name, "dir": str(child.resolve()), "files": files})
                return ToolResult(
                    success=True,
                    data={"operation": "list_3d_assets", "count": len(assets), "assets": assets},
                )

            root = resolve_reference_library_dir(inputs.get("library_dir"))
            cat_file = root / "catalog.json"
            if not cat_file.is_file():
                return ToolResult(
                    success=False,
                    error=f"Pose reference catalog not found at {cat_file}.",
                )
            items = json.loads(cat_file.read_text(encoding="utf-8")).get("items") or []

            if op == "search":
                limit = int(inputs.get("limit", 8))
                matched = [it for it in items if self._matches(it, inputs)]
                serialized = [self._serialize_plate(root, it) for it in matched[:limit]]
                return ToolResult(
                    success=True,
                    data={
                        "operation": "search",
                        "total_matches": len(matched),
                        "returned": len(serialized),
                        "items": serialized,
                        "usage_note": (
                            "Pass file_path(s) into minimax_h3_local_image(image_paths=[...]). "
                            "Reference plates are for local conditioning only — never ship raw plate files."
                        ),
                    },
                )

            if op == "bundle_trio":
                pose_inputs = {**inputs, "query": ""}
                pose_it = next((it for it in items if self._matches(it, pose_inputs, force_role="pose")), None)
                costume_it = next((it for it in items if self._matches(it, inputs, force_role="costume")), None)
                face_it = next((it for it in items if self._matches(it, pose_inputs, force_role="face")), None)
                if not (pose_it and costume_it and face_it):
                    return ToolResult(
                        success=False,
                        error=(
                            f"Could not assemble complete trio (pose={bool(pose_it)}, "
                            f"costume={bool(costume_it)}, face={bool(face_it)}); relax filters."
                        ),
                    )
                pose_s = self._serialize_plate(root, pose_it)
                costume_s = self._serialize_plate(root, costume_it)
                face_s = self._serialize_plate(root, face_it)
                return ToolResult(
                    success=True,
                    data={
                        "operation": "bundle_trio",
                        "image_paths": [
                            pose_s["file_path"],
                            costume_s["file_path"],
                            face_s["file_path"],
                        ],
                        "picture_slot_mapping": {
                            "<Picture 1>": pose_s,
                            "<Picture 2>": costume_s,
                            "<Picture 3>": face_s,
                        },
                        "prompt_hint": (
                            "Follow exact body pose and camera angle from <Picture 1>, dress the subject "
                            "in the outfit from <Picture 2>, and preserve facial features and hairstyle from <Picture 3>."
                        ),
                    },
                )

            return ToolResult(
                success=False,
                error=f"Invalid operation {op!r}; expected search, bundle_trio, list_voices, or list_3d_assets.",
            )
        except Exception as exc:
            return ToolResult(success=False, error=str(exc))
