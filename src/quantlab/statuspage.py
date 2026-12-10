"""Status dashboard: one self-contained HTML page showing what is being worked on (with progress),
where every hypothesis stands, why the rejected ones failed, and why the current one was chosen.

``quantlab status-page`` writes ``reports/status/index.html``; ``quantlab status-page --serve`` serves
it on http://127.0.0.1:8766 and rebuilds it on every reload. Reads only the registry, the activity
log, the intraday backfill log, the notes file and git. Shows summary statistics only (never data
tables), so it stays within the Sharadar personal-use terms. Read-only: changes nothing.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantlab import status

ROOT = Path(__file__).resolve().parents[2]
NOTES = ROOT / "docs" / "hypothesis_notes.json"
BACKFILL_LOG = ROOT / "data" / "raw" / "tiingo_iex" / "_backfill.log"
BACKFILL_MONTH_CAP_MB = 850.0
BACKFILL_REQ_PER_HOUR = 40

CRITERIA_PLAIN = {
    "train_effective_n": "Enough independent observations to judge",
    "train_net_mean_positive": "Makes money after costs (2002-2012)",
    "train_p_value": "Evidence strong enough to rule out luck (p below the bar on both tests)",
    "dev_effective_n": "Enough observations overall",
    "validation_effective_n": "Enough observations in 2013-2018",
    "validation_net_mean_positive": "Still makes money after costs in 2013-2018",
    "validation_sharpe_vs_train": "Did not collapse from train to validation",
    "walk_forward": "Keeps working when re-fitted on the past and traded forward",
    "multiple_testing_by_q": "Survives the correction for testing many ideas",
    "deflated_sharpe": "Beats the luckiest of all the strategies we have tried",
    "bootstrap_ci_excludes_zero": "Profit is clearly above zero (confidence interval)",
    "cost_stress": "Still profitable at double the trading costs",
    "outlier_robustness": "Still profitable without the best 5% of trades",
    "year_concentration": "Profit not concentrated in a single year",
    "parameter_sensitivity": "Nearby settings also work",
}


def _esc(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _pct(x: Any, digits: int = 2, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    return f"{x * 100:+.{digits}f}%" if sign else f"{x * 100:.{digits}f}%"


def _num(x: Any, digits: int = 2) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "–"
    if isinstance(x, (int, float)):
        return f"{x:.{digits}f}"
    return _esc(x)


def _ago(iso: str | None) -> str:
    if not iso:
        return ""
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if t.tzinfo is None:
        t = t.astimezone()
    s = (datetime.now(timezone.utc) - t).total_seconds()
    if s < 90:
        return f"{int(s)}s ago"
    if s < 5400:
        return f"{int(s / 60)} min ago"
    if s < 172800:
        return f"{s / 3600:.1f} h ago"
    return f"{int(s / 86400)} days ago"


def _dur(sec: float) -> str:
    if sec < 90:
        return f"{int(sec)} s"
    if sec < 5400:
        return f"{int(sec / 60)} min"
    return f"{sec / 3600:.1f} h"


# ------------------------------------------------------------------------------------------------
# collection
# ------------------------------------------------------------------------------------------------

def _expand_notes(notes: dict) -> dict[str, dict]:
    out = {}
    for k, v in notes.items():
        m = re.fullmatch(r"H-(\d+)\.\.H-(\d+)", k)
        if m:
            for i in range(int(m.group(1)), int(m.group(2)) + 1):
                out[f"H-{i:06d}"] = {**v, "group": k}
        else:
            out[k] = v
    return out


def _in_range(hid: str, rng: str) -> bool:
    m = re.fullmatch(r"H-(\d+)\.\.H-(\d+)", rng)
    n = int(hid.split("-")[1])
    return bool(m) and int(m.group(1)) <= n <= int(m.group(2))


def collect_hypotheses(reg) -> list[dict]:
    from quantlab.research.hypotheses import hypothesis_status
    rows = []
    for h in reg.find("hypotheses"):
        hid = h["id"]
        spec = h["payload"].get("spec", {})
        exs = reg.find("experiments", hypothesis_id=hid, kind="development")
        p = exs[-1]["payload"] if exs else None
        r: dict[str, Any] = {"id": hid, "name": h["name"], "family": h["family"], "status": str(hypothesis_status(reg, hid)),
                             "question": spec.get("question", ""), "statement": spec.get("statement", ""),
                             "posthoc": "posthoc_of" in (h.get("generated_by") or ""), "evaluated": p is not None,
                             "kind": "measurement" if p and p.get("kind") == "measurement" else "strategy",
                             "failed": [], "passed_screen": False, "passed_validation": False}
        if p is None:
            r["result"], r["stage"] = "Not yet evaluated", "registered"
        elif r["kind"] == "measurement":
            out = p.get("outcome", "?")
            r["result"], r["stage"] = out.title(), "measurement"
            r["passed_screen"] = out == "SUPPORTED"
        else:
            scr = p.get("screening") or {}
            val = p.get("validation_decision") or {}
            r["passed_screen"] = scr.get("outcome") == "PASS"
            r["passed_validation"] = val.get("outcome") == "PASS"
            if not r["passed_screen"]:
                r["result"], r["stage"] = "Rejected at screening", "screening"
                r["failed"] = [c for c in scr.get("results", []) if c.get("passed") is False]
            elif not r["passed_validation"]:
                r["result"], r["stage"] = "Rejected at validation", "validation"
                r["failed"] = [c for c in val.get("results", []) if c.get("passed") is False]
            else:
                r["result"], r["stage"] = "Passed development", "frozen"
            for part in ("train", "validation"):
                d = p.get(part) or {}
                r[part] = {"net": (d.get("trades_net") or {}).get("mean"),
                           "sharpe": (d.get("daily_net") or {}).get("sharpe"),
                           "cagr": (d.get("daily_net") or {}).get("cagr"),
                           "vol": (d.get("daily_net") or {}).get("ann_vol"),
                           "mdd": (d.get("daily_net") or {}).get("max_drawdown"),
                           "p": d.get("p_primary"),
                           "excess": (d.get("random_entry") or {}).get("excess_over_random"),
                           "start": d.get("start"), "end": d.get("end")}
        r["test_opened"] = bool(reg.find("vault_access", hypothesis_id=hid))
        rows.append(r)
    return rows


def backfill_status() -> dict | None:
    if not BACKFILL_LOG.exists():
        return None
    lines = [ln for ln in BACKFILL_LOG.read_text().splitlines() if ln.strip()]
    last = next((ln for ln in reversed(lines) if "windows_left=" in ln), None)
    out: dict[str, Any] = {"last_line": lines[-1] if lines else "", "alive": False}
    try:
        out["alive"] = subprocess.run(["pgrep", "-f", "intraday_backfill.py"], capture_output=True).returncode == 0
    except OSError:
        pass
    if last:
        m = re.search(r"month_total=(\d+)MB windows_left=(\d+)/(\d+)", last)
        if m:
            used, left, total = float(m.group(1)), int(m.group(2)), int(m.group(3))
            out.update(used_mb=used, left=left, total=total, done=total - left, frac=(total - left) / total,
                       last_time=last[:19], hours_left=left / BACKFILL_REQ_PER_HOUR)
            mb_per = [float(x) for x in re.findall(r"MB=([\d.]+)", "\n".join(lines[-10:]))]
            per_window = (sum(mb_per) / (len(mb_per) * BACKFILL_REQ_PER_HOUR)) if mb_per else 0.9
            out["mb_needed"] = left * per_window
            out["fits_this_month"] = used + out["mb_needed"] <= BACKFILL_MONTH_CAP_MB
    if "sleeping until" in out["last_line"]:
        out["paused"] = out["last_line"]
    if "bars_intraday:" in out["last_line"]:
        out["finished"] = True
    return out


def git_log(n: int = 8) -> list[tuple[str, str, str]]:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "log", f"-{n}", "--pretty=%h\x1f%cr\x1f%s"],
                           capture_output=True, text=True, timeout=5)
        return [tuple(ln.split("\x1f")) for ln in r.stdout.splitlines() if ln]  # type: ignore[misc]
    except (OSError, subprocess.SubprocessError):
        return []


def collect() -> dict:
    from quantlab.research.session import open_workspace
    reg = open_workspace().registry
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    journal = reg.find("journal", order="DESC", limit=10)
    return {"hyps": collect_hypotheses(reg), "notes": notes, "acts": status.load(), "backfill": backfill_status(),
            "git": git_log(), "journal": journal, "built": datetime.now().astimezone()}


# ------------------------------------------------------------------------------------------------
# rendering
# ------------------------------------------------------------------------------------------------

CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--muted:#6b7280;--line:#e5e7eb;--accent:#2563eb;--good:#15803d;
--bad:#b91c1c;--warn:#b45309;--chip:#eef2ff;--bar:#e8ecf3}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#171b23;--ink:#e6e8ec;--muted:#9aa3b2;--line:#2a303b;
--accent:#60a5fa;--good:#4ade80;--bad:#f87171;--warn:#fbbf24;--chip:#1f2737;--bar:#252b36}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,
"Segoe UI",Roboto,sans-serif}main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0}h2{font-size:18px;margin:34px 0 12px}h3{font-size:15px;margin:0 0 6px}
.sub{color:var(--muted);font-size:13px}.top{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.bar{height:12px;background:var(--bar);border-radius:99px;overflow:hidden;margin:8px 0 4px}
.bar>div{height:100%;background:var(--accent);border-radius:99px;transition:width .4s}
.bar.est>div{background:repeating-linear-gradient(45deg,var(--accent),var(--accent) 8px,transparent 8px,transparent 12px),var(--accent);opacity:.75}
.bar.done>div{background:var(--good)}.bar.budget>div{background:var(--warn)}
.pct{font-weight:650;font-variant-numeric:tabular-nums}.row{display:flex;justify-content:space-between;gap:10px;align-items:baseline}
.steps{list-style:none;padding:0;margin:8px 0 0;font-size:14px}.steps li{padding:2px 0}
.steps .d{color:var(--good)}.steps .c{font-weight:600}.steps .t{color:var(--muted)}
.chip{display:inline-block;padding:1px 9px;border-radius:99px;font-size:12px;font-weight:600;background:var(--chip);white-space:nowrap}
.chip.bad{color:var(--bad)}.chip.good{color:var(--good)}.chip.warn{color:var(--warn)}.chip.run{color:var(--accent)}
.live{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--good);margin-right:6px;animation:p 1.6s infinite}
.dead{background:var(--muted);animation:none}@keyframes p{50%{opacity:.3}}
.funnel{display:flex;gap:6px;align-items:stretch;flex-wrap:wrap}.fstep{flex:1;min-width:120px;text-align:center;padding:10px 6px;border-radius:10px;background:var(--chip)}
.fstep b{display:block;font-size:26px}.fstep span{font-size:12px;color:var(--muted)}.arrow{align-self:center;color:var(--muted)}
table{width:100%;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:7px 6px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--muted);font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
details{border-bottom:1px solid var(--line)}details:last-child{border-bottom:0}summary{cursor:pointer;padding:9px 2px;list-style:none;display:grid;
grid-template-columns:86px 1fr auto;gap:10px;align-items:baseline}summary::-webkit-details-marker{display:none}
summary .id{font-family:ui-monospace,Menlo,monospace;font-size:12.5px;color:var(--muted)}
.why{padding:4px 4px 14px 96px;font-size:14px}.why p{margin:6px 0}.crit{font-size:13px;color:var(--muted);margin:6px 0 0;padding-left:18px}
.lineage{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin:6px 0 12px}.node{padding:8px 12px;border:1px solid var(--line);border-radius:10px;background:var(--chip);font-size:13px}
.node b{font-family:ui-monospace,Menlo,monospace}.big{font-size:22px;color:var(--accent)}
ul.tight{margin:6px 0;padding-left:20px}ul.tight li{margin:4px 0}.muted{color:var(--muted)}
button{font:inherit;font-size:13px;padding:4px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px;margin-top:8px;font-size:13px}
.kv div{background:var(--chip);border-radius:8px;padding:6px 9px}.kv b{display:block;font-size:15px}
code{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
"""

JS = """
const K='ql_autorefresh';const btn=document.getElementById('ar');let on=localStorage.getItem(K)!=='off';
function paint(){btn.textContent=on?'Auto-refresh: on (15 s)':'Auto-refresh: off'}paint();
btn.onclick=()=>{on=!on;localStorage.setItem(K,on?'on':'off');paint();if(on)setTimeout(()=>location.reload(),15000)};
if(on)setTimeout(()=>{if(localStorage.getItem(K)!=='off')location.reload()},15000);
const OK='ql_open';const open=new Set(JSON.parse(localStorage.getItem(OK)||'[]'));
document.querySelectorAll('details[data-id]').forEach(d=>{if(open.has(d.dataset.id))d.open=true;
d.addEventListener('toggle',()=>{d.open?open.add(d.dataset.id):open.delete(d.dataset.id);localStorage.setItem(OK,JSON.stringify([...open]))})});
"""


def _bar(frac: float | None, cls: str = "") -> str:
    w = 0 if frac is None else max(0.0, min(1.0, frac)) * 100
    return f'<div class="bar {cls}"><div style="width:{w:.1f}%"></div></div>'


def _activity_card(a: dict) -> str:
    frac, est = status.effective_progress(a)
    state = a.get("state", "running")
    chip = {"running": '<span class="chip run">running</span>', "done": '<span class="chip good">done</span>',
            "failed": '<span class="chip bad">failed</span>'}[state]
    who = "Claude" if a.get("kind") == "claude" else "Background job"
    pct = "–" if frac is None else f"{frac * 100:.0f}%" + (" (est.)" if est else "")
    h = [f'<div class="card"><div class="row"><h3>{_esc(a["title"])}</h3>{chip}</div>',
         f'<div class="sub">{who} · started {_ago(a.get("started"))} · updated {_ago(a.get("updated"))}</div>']
    if frac is not None:
        h.append(_bar(frac, "done" if state == "done" else ("est" if est else "")))
        h.append(f'<div class="row"><span class="pct">{pct}</span>')
        if est and a.get("expected_seconds") and state == "running":
            left = max(0.0, float(a["expected_seconds"]) - (time.time() - float(a.get("started_ts", time.time()))))
            h.append(f'<span class="sub">about {_dur(left)} left</span>' if left > 0 else '<span class="sub">finishing…</span>')
        h.append("</div>")
    if a.get("steps"):
        h.append('<ul class="steps">')
        cur = a.get("current_step")
        for i, s in enumerate(a["steps"]):
            mark, cls = ("✓", "d") if s["done"] else (("▸", "c") if i == cur and state == "running" else ("○", "t"))
            h.append(f'<li class="{cls}">{mark} {_esc(s["name"])}</li>')
        h.append("</ul>")
    if a.get("note"):
        h.append(f'<div class="sub" style="margin-top:6px">{_esc(a["note"])}</div>')
    h.append("</div>")
    return "".join(h)


def _backfill_card(b: dict) -> str:
    if b.get("finished"):
        return ('<div class="card"><div class="row"><h3>Intraday history download (Tiingo IEX)</h3>'
                '<span class="chip good">done</span></div>' + _bar(1.0, "done") + "</div>")
    alive = b.get("alive")
    dot = f'<span class="live{"" if alive else " dead"}"></span>'
    chip = '<span class="chip run">running</span>' if alive else '<span class="chip warn">not running</span>'
    h = [f'<div class="card"><div class="row"><h3>{dot}Intraday history download (Tiingo IEX, 13 symbols, 2017-2026)</h3>{chip}</div>']
    if "frac" in b:
        h.append(f'<div class="sub">Background job · last batch {_esc(b["last_time"])} · 40 requests per hour</div>')
        h.append(_bar(b["frac"]))
        h.append(f'<div class="row"><span class="pct">{b["frac"] * 100:.1f}%</span><span class="sub">'
                 f'{b["done"]:,} of {b["total"]:,} monthly chunks · about {b["hours_left"]:.0f} h of fetching left</span></div>')
        used = b["used_mb"]
        h.append(f'<div class="row" style="margin-top:10px"><span class="sub">This month\'s free data budget</span>'
                 f'<span class="sub">{used:.0f} of {BACKFILL_MONTH_CAP_MB:.0f} MB (Tiingo free limit 1 GB)</span></div>')
        h.append(_bar(used / BACKFILL_MONTH_CAP_MB, "budget"))
        if not b.get("fits_this_month"):
            h.append(f'<div class="sub">Needs about {b["mb_needed"]:.0f} MB more: it will pause when the budget is used '
                     "and finish after the 1st of next month.</div>")
    if b.get("paused"):
        h.append(f'<div class="sub">Paused: {_esc(b["paused"][20:])}</div>')
    if not alive:
        h.append('<div class="sub">Restart with <code>.venv/bin/python scripts/intraday_backfill.py</code> '
                 "(it resumes where it stopped).</div>")
    h.append("</div>")
    return "".join(h)


def _result_chip(r: dict, running: bool) -> str:
    if running:
        return '<span class="chip run">evaluating now</span>'
    res = r["result"]
    cls = "good" if res in ("Supported", "Passed development") else ("warn" if res in ("Inconclusive", "Not yet evaluated") else "bad")
    return f'<span class="chip {cls}">{_esc(res)}</span>'


def _crit_line(c: dict) -> str:
    name = c.get("name", "")
    plain = CRITERIA_PLAIN.get(name, c.get("explanation", name))
    v, t = c.get("value"), c.get("threshold")
    if name in ("train_p_value", "multiple_testing_by_q"):
        vt = f"{_num(v)} (needs below {_num(t)})"
    elif name in ("train_net_mean_positive", "validation_net_mean_positive", "cost_stress", "outlier_robustness",
                  "bootstrap_ci_excludes_zero"):
        vt = f"{_pct(v)} per trade (needs above 0)"
    elif name in ("walk_forward", "parameter_sensitivity"):
        vt = f"{_pct(v, 0, False)} (needs {_pct(t, 0, False) if isinstance(t, (int, float)) else _esc(t)})"
    elif name == "deflated_sharpe":
        vt = f"{_num(v)} (needs {_num(t)})"
    else:
        vt = f"{_num(v)} (needs {_esc(t)})"
    return f"<li>✗ {_esc(plain)}: {vt}</li>"


def _hyp_details(r: dict, note: dict | None, running: bool) -> str:
    title = r["question"] or r["name"]
    h = [f'<details data-id="{r["id"]}"><summary><span class="id">{r["id"]}</span><span>{_esc(title)}'
         + (' <span class="chip warn">post-hoc</span>' if r["posthoc"] else "") + f"</span>{_result_chip(r, running)}</summary>",
         '<div class="why">']
    if note and note.get("why"):
        label = "Why it didn't work" if r["result"].startswith("Rejected") else "What we found"
        if running or r["result"] == "Not yet evaluated":
            label = "Status"
        why = note["why"] if not (running and r["id"] == "H-000032") else "Evaluation in progress: see the progress bar at the top."
        h.append(f"<p><b>{label}:</b> {_esc(why)}</p>")
    if r.get("train"):
        t, v = r["train"], r["validation"]
        h.append('<div class="kv">'
                 f'<div>Net per holding<b>{_pct(t["net"])} → {_pct(v["net"])}</b><span class="muted">train → validation</span></div>'
                 f'<div>Sharpe<b>{_num(t["sharpe"])} → {_num(v["sharpe"])}</b><span class="muted">train → validation</span></div>'
                 f'<div>p-value (screening)<b>{_num(t["p"])}</b><span class="muted">needs below 0.05</span></div>'
                 f'<div>Max drawdown<b>{_pct(t["mdd"], 0)} / {_pct(v["mdd"], 0)}</b><span class="muted">train / validation</span></div>'
                 "</div>")
    if r["failed"]:
        h.append('<div class="sub" style="margin-top:8px">Pre-registered checks it failed:</div><ul class="crit">'
                 + "".join(_crit_line(c) for c in r["failed"]) + "</ul>")
    h.append(f'<p class="sub">Claim tested: {_esc(r["statement"])}</p></div></details>')
    return "".join(h)


def render(d: dict) -> str:
    hyps, notes = d["hyps"], d["notes"]
    acts = sorted(d["acts"].values(), key=lambda a: (a.get("state") != "running", a.get("updated", "")), reverse=False)
    running_ids = {a["key"].split(":", 1)[1] for a in acts if a["key"].startswith("eval:") and a.get("state") == "running"}
    note_map = _expand_notes(notes.get("notes", {}))
    now = d["built"]

    out = [f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>QuantLab status</title><style>{CSS}</style></head><body><main>",
           '<div class="top"><div><h1>QuantLab: what Claude is working on</h1>'
           f'<div class="sub">Built {now:%a %d %b %Y, %H:%M:%S} · reload the page for the latest state</div></div>'
           '<button id="ar"></button></div>']

    # ---- now ----
    live = [a for a in acts if a.get("state") == "running"]
    recent = [a for a in acts if a.get("state") != "running"][-4:]
    out.append("<h2>Working on now</h2>")
    cards = [_activity_card(a) for a in live]
    if d["backfill"]:
        cards.append(_backfill_card(d["backfill"]))
    out.append('<div class="grid">' + ("".join(cards) or '<div class="card muted">Nothing running.</div>') + "</div>")
    if recent:
        out.append('<details class="card" data-id="recent-acts"><summary style="display:block">Recently finished '
                   f"({len(recent)})</summary>" + "".join(_activity_card(a) for a in reversed(recent)) + "</details>")

    # ---- funnel ----
    strat = [r for r in hyps]
    n_eval = sum(r["evaluated"] for r in strat)
    n_screen = sum(r["passed_screen"] for r in strat)
    n_val = sum(r["passed_validation"] for r in strat)
    n_test = sum(bool(r.get("test_opened")) for r in strat)
    n_acc = sum(r["status"] in ("ACCEPTED",) for r in strat)
    steps = [(len(hyps), "ideas pre-registered"), (n_eval, "tested on 2002-2018"), (n_screen, "passed first check (2002-12)"),
             (n_val, "passed 2013-18 check"), (n_test, "given the one-time 2019+ test"), (n_acc, "accepted")]
    out.append("<h2>Research funnel</h2><div class='card'><div class='funnel'>"
               + "<div class='arrow'>›</div>".join(f"<div class='fstep'><b>{n}</b><span>{_esc(t)}</span></div>" for n, t in steps)
               + "</div><p class='sub' style='margin:10px 0 0'>Every idea is written down with its pass rules before any "
                 "result is seen. It must pass on 2002-2012 data, then again on 2013-2018. The 2019+ data stays sealed and is "
                 "opened once, only for an idea that passes both. Passed first check: " +
                 ", ".join(r["id"] for r in strat if r["passed_screen"]) + " (H-000007 is a measurement, not a "
                 "strategy).</p></div>")

    # ---- why each new line of work was chosen (newest first) ----
    def _group_state(rng: str) -> str:
        ids = [r for r in hyps if r["id"] == rng or _in_range(r["id"], rng if ".." in rng else f"{rng}..{rng}")]
        if not ids:
            return ""
        if any(r["id"] in running_ids for r in ids):
            return "evaluating now"
        if len(ids) == 1:
            return ids[0]["result"]
        n_rej = sum(r["result"].startswith("Rejected") for r in ids)
        n_wait = sum(r["result"] == "Not yet evaluated" for r in ids)
        return f"{n_rej} of {len(ids)} rejected" + (f", {n_wait} waiting" if n_wait else "")

    for k, ln in enumerate(reversed(notes.get("lineage", []))):
        body = ("<b>Why</b><ul class='tight'>" + "".join(f"<li>{_esc(x)}</li>" for x in ln["why"]) + "</ul>"
                "<b>Caveats</b><ul class='tight'>" + "".join(f"<li>{_esc(x)}</li>" for x in ln.get("caveats", [])) + "</ul>"
                + (f"<b>Outcome</b><p style='margin:4px 0 0'>{_esc(ln['outcome'])}</p>" if ln.get("outcome") else ""))
        nodes = (f"<div class='lineage'><div class='node'><b>{_esc(ln['from'])}</b> {_esc(ln.get('from_label', ''))}"
                 f"<br><span class='muted'>{_esc(ln.get('from_state', _group_state(ln['from'])))}</span></div>"
                 f"<div class='big'>→</div><div class='node'><b>{_esc(ln['to'])}</b> {_esc(ln.get('to_label', ''))}"
                 f"<br><span class='muted'>{_esc(_group_state(ln['to']))}</span></div></div>")
        if k == 0:
            out.append(f"<h2>{_esc(ln['title'])}</h2><div class='card'>{nodes}{body}</div>")
        else:
            out.append(f"<details class='card' data-id='lineage-{_esc(ln['to'])}'><summary style='display:block'>"
                       f"<b>Earlier: {_esc(ln['title'])}</b></summary>{nodes}{body}</details>")

    # ---- programs ----
    out.append("<h2>Every hypothesis, and why it did or didn't work</h2>"
               "<p class='sub'>Click a row for the explanation, key numbers and the checks it failed. Net per holding is "
               "the average return of each position after estimated trading costs.</p>")
    seen = set()
    for prog in notes.get("programs", []):
        members = [r for r in hyps if _in_range(r["id"], prog["ids"])]
        if not members:
            continue
        seen.update(r["id"] for r in members)
        n_rej = sum(r["result"].startswith("Rejected") for r in members)
        out.append(f"<div class='card'><div class='row'><h3>{_esc(prog['name'])}</h3><span class='sub'>{len(members)} ideas · "
                   f"{n_rej} rejected</span></div><div class='sub'>{_esc(prog.get('data', ''))}</div>"
                   f"<p style='margin:8px 0'>{_esc(prog['summary'])}</p>"
                   + "".join(_hyp_details(r, note_map.get(r["id"]), r["id"] in running_ids) for r in members) + "</div>")
    rest = [r for r in hyps if r["id"] not in seen]
    if rest:
        out.append("<div class='card'><h3>Other</h3>" + "".join(_hyp_details(r, note_map.get(r["id"]), r["id"] in running_ids)
                                                             for r in rest) + "</div>")

    # ---- history ----
    out.append("<h2>Recent history</h2><div class='grid'><div class='card'><h3>Research log</h3><table>")
    for j in d["journal"]:
        hid = j.get("hypothesis_id") or ""
        out.append(f"<tr><td class='sub' style='white-space:nowrap'>{_ago(j.get('created_at'))}</td>"
                   f"<td>{_esc(j.get('action', '').replace('_', ' '))} <span class='sub'>{_esc(hid)}</span></td></tr>")
    out.append("</table></div><div class='card'><h3>Code changes (git)</h3><table>")
    for h_, when, msg in d["git"]:
        out.append(f"<tr><td><code>{_esc(h_)}</code></td><td>{_esc(msg)}<div class='sub'>{_esc(when)}</div></td></tr>")
    out.append("</table></div></div>")
    out.append("<p class='sub' style='margin-top:30px'>Summary statistics only; no market data tables are shown "
               "(Sharadar personal-use terms). Explanations: <code>docs/hypothesis_notes.json</code>. Activity log: "
               "<code>data/status/activity.json</code>.</p>")
    out.append(f"</main><script>{JS}</script></body></html>")
    return "".join(out)


def build(path: Path | None = None) -> Path:
    path = path or ROOT / "reports" / "status" / "index.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(collect()))
    return path


def serve(port: int = 8766) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path not in ("/", "/index.html"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                body = render(collect()).encode()
                code = 200
            except Exception as e:  # noqa: BLE001 - show the error instead of a dead page
                body = f"<pre>dashboard error: {html.escape(repr(e))}</pre>".encode()
                code = 500
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):  # quiet
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"QuantLab status: http://127.0.0.1:{port}  (rebuilt on every reload; Ctrl-C to stop)", flush=True)
    srv.serve_forever()
