"""
history.py
==========
Recognition history store for the Ethiopian Birr desktop application.

Stores each recognition session as a JSON record:
  {
    "id":        int,
    "timestamp": "YYYY-MM-DD HH:MM:SS",
    "source":    "filename or Camera",
    "counts":    {"5": 0, "10": 2, "50": 0, "100": 0, "200": 1},
    "total_notes": 3,
    "total_amount": 220
  }

History is persisted to a JSON file in the project root so it survives
application restarts.  No personal information is stored.

Public API
----------
  add(source, counts, total_notes, total_amount)  -> record dict
  get_all()   -> list of records (newest first)
  clear()
  export_csv(path)  -> write CSV for external review
"""

import json
import pathlib
from datetime import datetime

_HISTORY_FILE = pathlib.Path(__file__).resolve().parent.parent / "recognition_history.json"
_CLASS_NAMES  = ["5", "10", "50", "100", "200"]


def _load() -> list:
    if _HISTORY_FILE.exists():
        try:
            return json.loads(_HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def _save(records: list) -> None:
    _HISTORY_FILE.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def add(source: str, counts: dict, total_notes: int, total_amount: int) -> dict:
    """Append one recognition session to history and return the record."""
    records = _load()
    next_id = (records[0]["id"] + 1) if records else 1
    record  = {
        "id":           next_id,
        "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source":       source,
        "counts":       {d: int(counts.get(d, 0)) for d in _CLASS_NAMES},
        "total_notes":  int(total_notes),
        "total_amount": int(total_amount),
    }
    records.insert(0, record)   # newest first
    _save(records)
    return record


def get_all() -> list:
    """Return all history records, newest first."""
    return _load()


def clear() -> None:
    """Delete all history."""
    if _HISTORY_FILE.exists():
        _HISTORY_FILE.unlink()


def export_csv(path: str) -> None:
    """Write history to a CSV file."""
    import csv
    records = _load()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Timestamp", "Source",
                         "5 Birr", "10 Birr", "50 Birr", "100 Birr", "200 Birr",
                         "Total Notes", "Total Amount (Birr)"])
        for r in records:
            writer.writerow([
                r["id"], r["timestamp"], r["source"],
                r["counts"].get("5",   0),
                r["counts"].get("10",  0),
                r["counts"].get("50",  0),
                r["counts"].get("100", 0),
                r["counts"].get("200", 0),
                r["total_notes"],
                r["total_amount"],
            ])
