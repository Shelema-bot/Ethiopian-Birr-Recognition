"""
settings_store.py
=================
Persistent application settings for the Ethiopian Birr Recognition desktop app.
Stored as JSON in <project_root>/app_settings.json.

Defaults
--------
  theme              : "dark"       — "dark" or "light"
  voice_enabled      : True         — announce denomination after recognition
  conf_threshold     : 0.22         — YOLO detection confidence (0.10 – 0.60)

Public API
----------
  load()           -> dict   # always returns a complete dict with all keys
  save(settings)   # writes dict back to disk
  get(key)         # read one value (with default)
  set(key, value)  # write one value and persist immediately
"""

import json
import pathlib

_SETTINGS_FILE = pathlib.Path(__file__).resolve().parent.parent / "app_settings.json"

DEFAULTS = {
    "theme":           "dark",
    "voice_enabled":   True,
    "conf_threshold":  0.22,
}


def load() -> dict:
    """Return settings dict. Missing keys are filled from DEFAULTS."""
    settings = dict(DEFAULTS)
    if _SETTINGS_FILE.exists():
        try:
            on_disk = json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
            # Merge: on-disk values override defaults, unknown keys are ignored
            for k in DEFAULTS:
                if k in on_disk:
                    settings[k] = on_disk[k]
        except Exception:
            pass   # corrupted file → use defaults
    return settings


def save(settings: dict) -> None:
    """Write settings to disk. Only known keys are persisted."""
    to_write = {k: settings[k] for k in DEFAULTS if k in settings}
    _SETTINGS_FILE.write_text(
        json.dumps(to_write, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def get(key: str):
    """Read a single setting value."""
    return load().get(key, DEFAULTS.get(key))


def set(key: str, value) -> None:
    """Write a single setting and persist immediately."""
    if key not in DEFAULTS:
        return
    s = load()
    s[key] = value
    save(s)
