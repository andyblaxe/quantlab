"""Status page and activity log: render without errors, progress arithmetic, hypothesis notes."""

import json

from quantlab import status, statuspage
from quantlab.config import get_settings


def test_activity_progress_from_steps_and_estimates(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    status.start("a", "Steps", steps=["one", "two", "three", "four"])
    status.update("a", step=2)
    frac, est = status.effective_progress(status.load()["a"])
    assert frac == 0.5 and not est
    status.start("b", "Timed", expected_seconds=1e9)
    frac, est = status.effective_progress(status.load()["b"])
    assert est and 0 <= frac < 0.01
    status.update("b", progress=0.4)
    assert status.effective_progress(status.load()["b"]) == (0.4, False)
    status.finish("a")
    assert status.effective_progress(status.load()["a"]) == (1.0, False)
    get_settings.cache_clear()  # back to the real settings for later tests


def test_notes_cover_every_range_and_page_renders():
    notes = json.loads(statuspage.NOTES.read_text())
    expanded = statuspage._expand_notes(notes["notes"])
    assert "H-000015" in expanded and expanded["H-000015"]["group"] == "H-000011..H-000019"
    hyps = [{"id": "H-000001", "name": "h1", "family": "trend", "status": "CONCLUDED", "question": "Q?", "statement": "S",
             "posthoc": False, "evaluated": True, "kind": "strategy", "result": "Rejected at screening",
             "stage": "screening", "passed_screen": False, "passed_validation": False, "test_opened": False,
             "failed": [{"name": "train_p_value", "passed": False, "value": 0.3, "threshold": 0.05}],
             "train": {"net": 0.01, "sharpe": 0.4, "p": 0.3, "mdd": -0.2}, "validation": {"net": 0.0, "sharpe": 0.1, "p": 0.5, "mdd": -0.1}}]
    acts = {"x": {"key": "x", "title": "Doing <things>", "kind": "claude", "state": "running", "steps": [{"name": "s", "done": False}],
                  "current_step": 0, "progress": None, "note": "", "started": None, "updated": None}}
    from datetime import datetime
    page = statuspage.render({"hyps": hyps, "notes": notes, "acts": acts, "backfill": None, "git": [("abc", "now", "msg")],
                              "journal": [], "built": datetime.now().astimezone()})
    assert "Doing &lt;things&gt;" in page  # escaped
    assert "Why it didn't work" in page and "0.30 (needs below 0.05)" in page
