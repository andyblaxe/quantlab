"""Activity log for the status dashboard: what is being worked on, and how far along it is.

One JSON file (``<data_dir>/status/activity.json``, git-ignored). Each activity has a key, a title,
optional named steps, a progress fraction, a note and a state (running / done / failed). Progress is
either set directly, derived from steps, or estimated from elapsed time against an expected
duration (shown as an estimate). Writes are atomic so a dashboard reading mid-write never sees a
partial file. Nothing here affects research results.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantlab.config import get_settings


def _path() -> Path:
    p = Path(get_settings().data_dir) / "status" / "activity.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load() -> dict[str, dict[str, Any]]:
    p = _path()
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _save(d: dict) -> None:
    p = _path()
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(d, indent=1, default=str))
    os.replace(tmp, p)


def start(key: str, title: str, steps: list[str] | None = None, kind: str = "claude",
          expected_seconds: float | None = None, note: str = "", parent: str | None = None) -> None:
    d = load()
    d[key] = {"key": key, "title": title, "kind": kind, "state": "running", "started": _now(), "updated": _now(),
              "steps": [{"name": s, "done": False} for s in (steps or [])], "current_step": 0 if steps else None,
              "progress": None, "expected_seconds": expected_seconds, "note": note, "parent": parent,
              "started_ts": time.time()}
    _save(d)


def update(key: str, progress: float | None = None, step: int | None = None, note: str | None = None,
           title: str | None = None) -> None:
    """``step``: index of the step now in progress (earlier steps are marked done)."""
    d = load()
    a = d.get(key)
    if a is None:
        return
    if progress is not None:
        a["progress"] = max(0.0, min(1.0, float(progress)))
    if step is not None and a["steps"]:
        step = max(0, min(step, len(a["steps"])))
        for i, s in enumerate(a["steps"]):
            s["done"] = i < step
        a["current_step"] = step if step < len(a["steps"]) else None
    if note is not None:
        a["note"] = note
    if title is not None:
        a["title"] = title
    a["updated"] = _now()
    _save(d)


def finish(key: str, ok: bool = True, note: str | None = None) -> None:
    d = load()
    a = d.get(key)
    if a is None:
        return
    a["state"] = "done" if ok else "failed"
    a["progress"] = 1.0 if ok else a.get("progress")
    for s in a["steps"]:
        s["done"] = s["done"] or ok
    a["current_step"] = None
    if note is not None:
        a["note"] = note
    a["updated"] = a["finished"] = _now()
    _save(d)


def remove(key: str) -> None:
    d = load()
    d.pop(key, None)
    _save(d)


def effective_progress(a: dict) -> tuple[float | None, bool]:
    """(fraction, is_estimate). Explicit progress wins; then steps; then elapsed / expected time."""
    if a.get("state") == "done":
        return 1.0, False
    if a.get("progress") is not None:
        return float(a["progress"]), False
    if a.get("steps"):
        n = len(a["steps"])
        return sum(s["done"] for s in a["steps"]) / n, False
    if a.get("expected_seconds"):
        el = time.time() - float(a.get("started_ts", time.time()))
        return min(0.95, el / float(a["expected_seconds"])), True
    return None, False
