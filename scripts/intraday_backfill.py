"""Resumable Tiingo IEX minute-bar backfill within the free plan's limits.

Fetches month windows (cached under data/raw/tiingo_iex) for the symbols below, at most
``--per-hour`` requests per hour (free plan: 50/h, 1,000/day) and at most ``--month-mb`` of
response bytes per calendar month (free plan: 1 GB/month; usage is logged in
data/raw/tiingo_iex/_usage.json). When every window is cached it saves one ``bars_intraday``
version and exits. Safe to stop and restart at any time.

    nohup .venv/bin/python scripts/intraday_backfill.py > data/raw/tiingo_iex/_backfill.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta

import pandas as pd

from quantlab.config import get_settings
from quantlab.data.providers.tiingo_iex import (RateLimited, RequestBudgetExhausted, TiingoIEXProvider,
                                                 month_windows)

SYMBOLS = "SPY,QQQ,IWM,AAPL,MSFT,NVDA,AMZN,GOOGL,META,JPM,XOM,JNJ,V"


def log(msg: str) -> None:
    print(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=SYMBOLS)
    ap.add_argument("--start", default="2016-12-12")
    ap.add_argument("--end", default="2026-11-30")
    ap.add_argument("--per-hour", type=int, default=40)
    ap.add_argument("--month-mb", type=float, default=850.0)
    ap.add_argument("--name", default="iex_2017_2026")
    a = ap.parse_args()
    syms = [s.strip().upper() for s in a.symbols.split(",") if s.strip()]
    usage_path = get_settings().data_dir / "raw" / "tiingo_iex" / "_usage.json"
    usage = json.loads(usage_path.read_text()) if usage_path.exists() else {}
    windows = [(s, ws, we) for s in syms for ws, we in month_windows(a.start, a.end)]

    while True:
        month = f"{datetime.now():%Y-%m}"
        used = usage.get(month, 0.0)
        if used >= a.month_mb:
            nxt = (datetime.now().replace(day=1) + timedelta(days=32)).replace(day=1, hour=0, minute=10)
            log(f"{month}: {used:.0f} MB used (cap {a.month_mb:.0f}); sleeping until {nxt}")
            time.sleep(max(60.0, (nxt - datetime.now()).total_seconds()))
            continue
        p = TiingoIEXProvider(min_interval=75.0, max_requests=a.per_hour)
        hour_start = time.monotonic()
        todo = [w for w in windows if not p._cache_path(w[0], w[1], w[2], "1min").exists()]
        if not todo:
            break
        stop = None
        try:
            for sym, ws, we in todo:
                if usage.get(month, 0.0) + p.bytes / 1e6 >= a.month_mb:
                    break
                p.fetch_window(sym, ws, we, "1min")
        except (RequestBudgetExhausted, RateLimited) as e:
            stop = type(e).__name__
        usage[month] = usage.get(month, 0.0) + p.bytes / 1e6
        usage_path.write_text(json.dumps(usage, indent=1))
        left = sum(not p._cache_path(*w, "1min").exists() for w in windows)
        log(f"requests={p.requests} MB={p.bytes / 1e6:.1f} month_total={usage[month]:.0f}MB "
            f"windows_left={left}/{len(windows)} stop={stop}")
        if left == 0:
            break
        time.sleep(max(60.0, 3600.0 - (time.monotonic() - hour_start) + 30))

    log("all windows cached; building the store version")
    from quantlab.data.store import DataStore
    p = TiingoIEXProvider(max_requests=0)
    ds = p.get_intraday_bars(syms, a.start, a.end, "1min", regular_only=True)
    h = DataStore(get_settings().store_dir).save("bars_intraday", ds, name=a.name)
    log(f"bars_intraday: {h} ({len(ds.frame):,} rows, flags={sorted(ds.provenance.flags)})")


if __name__ == "__main__":
    main()
