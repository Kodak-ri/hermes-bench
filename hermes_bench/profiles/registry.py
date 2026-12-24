"""Profile registry for loading built-in and user-configured model profiles."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from hermes_bench.schemas import ModelProfile

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "defaults.json"
VALID_PROFILE_STATUSES = ("baseline", "candidate", "observation")
_PROFILE_FIELD_NAMES = {f.name for f in fields(ModelProfile)}


def _validate_profile(profile: ModelProfile) -> None:
    if not isinstance(profile.id, str) or not profile.id.strip():
        raise ValueError("Profile 'id' must be a non-empty string.")
    if not isinstance(profile.display_name, str) or not profile.display_name.strip():
        raise ValueError(f"Profile '{profile.id}': 'display_name' must be a non-empty string.")
    if profile.status not in VALID_PROFILE_STATUSES:
        raise ValueError(
            f"Profile '{profile.id}': invalid status {profile.status!r}; "
            f"expected one of {VALID_PROFILE_STATUSES}."
        )
    if not isinstance(profile.quantization, str):
        raise ValueError(f"Profile '{profile.id}': 'quantization' must be a string.")
    if not isinstance(profile.notes, str):
        raise ValueError(f"Profile '{profile.id}': 'notes' must be a string.")
    if not isinstance(profile.target_context_tokens, int) or isinstance(profile.target_context_tokens, bool) or profile.target_context_tokens <= 0:
        raise ValueError(f"Profile '{profile.id}': 'target_context_tokens' must be a positive integer.")
    for float_field in ("target_vram_mb", "target_ram_mb"):
        val = getattr(profile, float_field)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"Profile '{profile.id}': '{float_field}' must be a positive finite number.")
    if (
        isinstance(profile.min_sustained_decode_tok_s_at_64k, bool)
        or not isinstance(profile.min_sustained_decode_tok_s_at_64k, (int, float))
        or not math.isfinite(profile.min_sustained_decode_tok_s_at_64k)
        or profile.min_sustained_decode_tok_s_at_64k < 0
    ):
        raise ValueError(
            f"Profile '{profile.id}': 'min_sustained_decode_tok_s_at_64k' must be a non-negative finite number."
        )
    for ratio_field in ("min_code_edit_pass_rate", "min_long_context_recall"):
        val = getattr(profile, ratio_field)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"Profile '{profile.id}': '{ratio_field}' must be within [0.0, 1.0].")
    for bool_field in ("require_clean_tool_calls", "require_no_loop"):
        if not isinstance(getattr(profile, bool_field), bool):
            raise ValueError(f"Profile '{profile.id}': '{bool_field}' must be a boolean.")
    for int_field in ("max_reasoning_tokens", "max_output_tokens"):
        val = getattr(profile, int_field)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"Profile '{profile.id}': '{int_field}' must be a positive integer.")
    if not isinstance(profile.extra, dict):
        raise ValueError(f"Profile '{profile.id}': 'extra' must be a JSON object/dict.")


def _iter_profile_entries(payload: Any, source_label: str) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Normalize supported JSON profile formats into (profile_id, raw_dict) pairs."""
    if isinstance(payload, dict) and "profiles" in payload:
        entries = payload["profiles"]
    else:
        entries = payload

    if isinstance(entries, list):
        for idx, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"{source_label}: profile entry at index {idx} must be an object.")
            pid = item.get("id")
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(f"{source_label}: profile entry at index {idx} is missing a valid 'id'.")
            yield pid.strip(), dict(item)
    elif isinstance(entries, dict):
        for pid, item in entries.items():
            if not isinstance(pid, str) or not pid.strip():
                raise ValueError(f"{source_label}: profile key must be a non-empty string.")
            if not isinstance(item, dict):
                raise ValueError(f"{source_label}: profile '{pid}' must map to an object.")
            merged = dict(item)
            merged.setdefault("id", pid.strip())
            if merged["id"] != pid.strip():
                raise ValueError(
                    f"{source_label}: profile key '{pid}' does not match inner id '{merged['id']}'."
                )
            yield pid.strip(), merged
    else:
        raise ValueError(
            f"{source_label}: expected a JSON list or object containing profiles."
        )


def _build_or_merge_profile(
    pid: str,
    raw: Dict[str, Any],
    base: Optional[ModelProfile],
    source_label: str,
) -> ModelProfile:
    unknown_keys = set(raw.keys()) - _PROFILE_FIELD_NAMES
    if unknown_keys:
        raise ValueError(
            f"{source_label}: profile '{pid}' contains unknown field(s): {sorted(unknown_keys)}."
        )

    if base is not None:
        data = asdict(base)
        base_extra = dict(base.extra)
        override_extra = raw.get("extra")
        if override_extra is not None:
            if not isinstance(override_extra, dict):
                raise ValueError(f"{source_label}: profile '{pid}' field 'extra' must be an object.")
            base_extra.update(override_extra)
        data.update(raw)
        data["extra"] = base_extra
    else:
        data = {
            "id": pid,
            "display_name": raw.get("display_name", pid),
            "status": raw.get("status", "candidate"),
            "quantization": raw.get("quantization", "unknown"),
            "notes": raw.get("notes", ""),
            "target_context_tokens": 65536,
            # Gate budgets (tetos) with headroom below the physical
            # 8192 MB VRAM / 16384 MB RAM totals.
            "target_vram_mb": 7168.0,
            "target_ram_mb": 14336.0,
            "min_sustained_decode_tok_s_at_64k": 15.0,
            "require_clean_tool_calls": True,
            "require_no_loop": True,
            "min_code_edit_pass_rate": 1.0,
            "min_long_context_recall": 0.90,
            "max_reasoning_tokens": 2048,
            "max_output_tokens": 4096,
            "extra": {},
        }
        data.update(raw)
        if data.get("extra") is None:
            data["extra"] = {}

    # Normalize float fields cleanly from ints in JSON.
    for float_field in (
        "target_vram_mb",
        "target_ram_mb",
        "min_sustained_decode_tok_s_at_64k",
        "min_code_edit_pass_rate",
        "min_long_context_recall",
    ):
        val = data[float_field]
        if isinstance(val, int) and not isinstance(val, bool):
            data[float_field] = float(val)

    profile = ModelProfile(**data)
    _validate_profile(profile)
    return profile


def _read_json_file(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Profile config file not found: {path}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in profile config {path}: {exc}") from exc


def load_profiles(config_path: Optional[str] = None) -> Dict[str, ModelProfile]:
    """Load built-in profiles and optionally apply a JSON override/extension file.

    Supported JSON layouts for ``config_path``:
    - ``{"profiles": [{"id": "...", ...}, ...]}``
    - ``{"profiles": {"<id>": {...}, ...}}``
    - ``[{"id": "...", ...}, ...]``
    - ``{"<id>": {...}, ...}``

    Entries whose ``id`` matches a built-in profile merge onto that built-in
    profile; entries with a new ``id`` register a new profile.
    """
    defaults_payload = _read_json_file(DEFAULT_PROFILES_PATH)
    profiles: Dict[str, ModelProfile] = {}
    for pid, raw in _iter_profile_entries(defaults_payload, str(DEFAULT_PROFILES_PATH)):
        profiles[pid] = _build_or_merge_profile(pid, raw, None, str(DEFAULT_PROFILES_PATH))

    if config_path is not None:
        override_path = Path(config_path)
        override_payload = _read_json_file(override_path)
        for pid, raw in _iter_profile_entries(override_payload, str(override_path)):
            profiles[pid] = _build_or_merge_profile(
                pid, raw, profiles.get(pid), str(override_path)
            )

    return profiles


def get_profile(profile_id: str, config_path: Optional[str] = None) -> ModelProfile:
    """Return a single ModelProfile by ID, raising KeyError if unknown."""
    profiles = load_profiles(config_path=config_path)
    if profile_id not in profiles:
        available = ", ".join(profiles.keys())
        raise KeyError(f"Unknown profile '{profile_id}'. Available profiles: {available}")
    return profiles[profile_id]


def list_profile_ids(config_path: Optional[str] = None) -> List[str]:
    """Return all configured profile IDs in deterministic order."""
    return list(load_profiles(config_path=config_path).keys())
