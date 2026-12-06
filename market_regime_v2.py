"""Experimental A-share market regime engine. No Drive, no saved state required.
Run: python market_regime_v2.py [--self-test]
Research-only market exposure ceiling; NOT an order signal.
"""
from __future__ import annotations
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import exchange_calendars as xcals

TZ = "Asia/Shanghai"
SYMBOLS = {"SSE": "000001", "CSI300": "000300", "CSI1000": "000852"}
MAX_QUOTE_AGE_SEC = 180
TRIAL_CAP = 30
OUT = Path("output/market_regime.json")


def now_cn():
    return pd.Timestamp.now(tz=TZ)


def local_time(value):
    t = pd.Timestamp(value)
    return t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)


def session_context(now, cal):
    now = local_time(now)
    day = now.tz_localize(None).normalize()
    session = cal.is_session(day)
    last = day if session else pd.Timestamp(cal.date_to_session(day, direction="previous")).tz_localize(None).normalize()
    hm = now.hour * 60 + now.minute
    if not session:
        mode = "NON_TRADING"
    elif hm < 570:
        mode = "PRE_MARKET"
        last = pd.Timestamp(cal.previous_session(day)).tz_localize(None).normalize()
    elif hm < 690 or 780 <= hm < 900:
        mode = "INTRADAY"
        last = pd.Timestamp(cal.previous_session(day)).tz_localize(None).normalize()
    elif hm < 780:
        mode = "MIDDAY"
        last = pd.Timestamp(cal.previous_session(day)).tz_localize(None).normalize()
    elif hm < 915:
        mode = "CLOSE_PENDING"
        last = pd.Timestamp(cal.previous_session(day)).tz_localize(None).normalize()
    else:
        mode = "POST_MARKET"
    return mode, day, last


def normalize_daily(raw):
    cols = {"日期": "date", "开盘": "open", "最高": "high", "最低": "low", "收盘": "close", "成交额": "amount"}
    d = raw.rename(columns=cols).copy()
    required = ["date", "open", "high", "low", "close", "amount"]
    if not set(required).issubset(d.columns):
        raise ValueError("daily OHLC/amount schema missing")
    d = d[required]
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()
    d = d.dropna(subset=["date"]).set_index("date").sort_index()
    if d.index.has_duplicates:
        raise ValueError("duplicate daily dates")
    for col in required[1:]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    return d


def validate_history(d, cal, last):
    expected = pd.DatetimeIndex(cal.sessions_window(last, -80)).tz_localize(None).normalize()
    if d.index.max() < last:
        raise ValueError("missing expected completed session")
    x = d.reindex(expected)
    if x.isna().any().any():
        raise ValueError("missing/non-numeric OHLC/amount in required sessions")
    if (x[["open", "high", "low", "close", "amount"]] <= 0).any().any():
        raise ValueError("non-positive OHLC/amount")
    if ((x.high < x[["open", "close", "low"]].max(axis=1)) |
        (x.low > x[["open", "close", "high"]].min(axis=1))).any():
        raise ValueError("inconsistent OHLC")
    return x


def minute_quote(raw, day, now, mode):
    if not {"时间", "收盘"}.issubset(raw.columns):
        raise ValueError("minute timestamp/close missing")
    d = raw[["时间", "收盘"]].copy()
    d["stamp"] = d["时间"].map(local_time)
    d["price"] = pd.to_numeric(d["收盘"], errors="coerce")
    d = d.dropna(subset=["stamp", "price"]).sort_values("stamp")
    if d.empty:
        raise ValueError("empty minute data")
    row = d.iloc[-1]
    stamp = row.stamp
    price = float(row.price)
    if stamp.tz_localize(None).normalize() != day or stamp > now or not math.isfinite(price) or price <= 0:
        raise ValueError("wrong session/future/invalid quote")
    hm = stamp.hour * 60 + stamp.minute
    if not (570 <= hm <= 690 or 780 <= hm <= 900):
        raise ValueError("quote outside regular session")
    if mode == "MIDDAY":
        expected = day.tz_localize(TZ) + pd.Timedelta(hours=11, minutes=30)
    elif mode == "CLOSE_PENDING":
        expected = day.tz_localize(TZ) + pd.Timedelta(hours=15)
    else:
        expected = now
        if now.hour * 60 + now.minute >= 780 and hm < 780:
            raise ValueError("morning quote cannot authorize afternoon risk")
    if abs((expected - stamp).total_seconds()) > MAX_QUOTE_AGE_SEC:
        raise ValueError("stale minute quote")
    return {"price": price, "quote_at": stamp.isoformat()}


def fetch_index(key, symbol, mode, day, last, cal):
    import akshare as ak
    start = (last - pd.Timedelta(days=3650)).strftime("%Y%m%d")
    daily_fn = getattr(ak, "index_zh_hist_em", None) or getattr(ak, "index_zh_a_hist", None)
    if daily_fn is None:
        raise RuntimeError("AKShare daily index endpoint unavailable")
    raw = daily_fn(symbol=symbol, period="daily", start_date=start, end_date=last.strftime("%Y%m%d"))
    history = normalize_daily(raw).loc[:last]
    d = validate_history(history, cal, last)
    quote = None
    if mode in {"INTRADAY", "MIDDAY", "CLOSE_PENDING"}:
        minute_fn = getattr(ak, "index_zh_hist_min_em", None) or getattr(ak, "index_zh_a_hist_min_em", None)
        if minute_fn is None:
            raise RuntimeError("AKShare minute index endpoint unavailable")
        date = day.strftime("%Y-%m-%d")
        raw_min = minute_fn(symbol=symbol, period="1", start_date=date+" 09:30:00", end_date=date+" 15:00:00")
        quote = minute_quote(raw_min, day, now_cn(), mode)
    return d, quote, monthly_context(history, quote, last, day, cal)


def monthly_context(history, quote, last, day, cal):
    # Validate at least five years of sessions, without borrowing future closes.
    try:
        start = last - pd.DateOffset(years=5)
        sessions = pd.DatetimeIndex(cal.sessions_in_range(start, last)).tz_localize(None).normalize()
        c = history.close.reindex(sessions)
        if len(c) < 1000 or c.isna().any() or (c <= 0).any():
            raise ValueError('monthly history incomplete')
        c = history.close.dropna().loc[:last]
        if quote:
            c = pd.concat([c, pd.Series([quote['price']], index=[day])])
        m = c.groupby(c.index.to_period('M')).last()
        if len(m) < 60:
            raise ValueError('monthly EMA warmup insufficient')
        dif = m.ewm(span=12, adjust=False).mean()-m.ewm(span=26, adjust=False).mean()
        dea = dif.ewm(span=9, adjust=False).mean()
        gap = dif-dea
        live = bool(quote or pd.Timestamp(cal.next_session(last)).month == last.month)
        return {'status': 'PROVISIONAL' if live else 'COMPLETED_MONTH', 'gap': float(gap.iloc[-1]), 'prior_gap': float(gap.iloc[-2]), 'bearish': bool(gap.iloc[-1]<0), 'as_of': str(c.index[-1].date())}
    except Exception as exc:
        return {'status': 'UNAVAILABLE', 'reason': str(exc)}


def atr(d, n=14):
    p = d.close.shift()
    tr = pd.concat([d.high-d.low, (d.high-p).abs(), (d.low-p).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def setup(d, pause_days=3):
    """Only completed daily bars. Candidate pause after a measurable rebound."""
    c = d.close
    anchor = float(c.iloc[-1-pause_days])
    past = d.iloc[:-pause_days]
    a = atr(past)
    base = float(past.close.tail(12).min())
    rebound = (anchor-base)/a
    near_peak = anchor >= float(past.close.tail(12).max())-a
    recent = d.tail(pause_days)
    progress = (float(c.iloc[-1])-anchor)/a
    band = (max(anchor, float(recent.close.max()))-min(anchor, float(recent.close.min())))/a
    volume_ratio = float(recent.amount.mean()/past.amount.tail(20).mean())
    clv = ((recent.close-recent.low)/(recent.high-recent.low).replace(0, np.nan)).fillna(0.5)
    weak_closes = int((clv < .35).sum())
    low = min(anchor, float(recent.low.min()))
    high = max(anchor, float(recent.high.max()))
    pause = bool(rebound >= 3 and (anchor/base-1) >= .02 and near_peak and abs(progress) <= .8 and band <= 1.8)
    # A quiet pause and a heavy-volume failed advance are different hypotheses.
    distribution = bool(pause and volume_ratio >= 1.15 and weak_closes >= math.ceil(pause_days*2/3))
    healthy = bool(pause and volume_ratio <= .85 and weak_closes <= math.floor(pause_days/3) and progress >= -.4)
    return {"pause_days": pause_days, "pause": pause, "distribution": distribution, "healthy": healthy,
            "rebound_atr": round(rebound, 3), "rebound_pct": round((anchor/base-1)*100, 3),
            "progress_atr": round(progress, 3), "range_atr": round(band, 3),
            "volume_ratio": round(volume_ratio, 3), "weak_closes": weak_closes,
            "support": low, "resistance": high, "atr": a}


def index_features(d, quote):
    c = d.close
    price = float(quote["price"] if quote else c.iloc[-1])
    previous = float(c.iloc[-1] if quote else c.iloc[-2])
    a = atr(d.iloc[:-1] if quote is None else d)
    # Use the completed setup as of yesterday to test today's break.
    prior = setup(d if quote else d.iloc[:-1])
    current = setup(d)
    early = setup(d, 2)
    series = pd.concat([c, pd.Series([price])], ignore_index=True) if quote else c.reset_index(drop=True)
    ma20 = float(series.tail(20).mean())
    ma60 = float(series.tail(60).mean())
    ma20_prev = float(series.iloc[:-5].tail(20).mean())
    trend_votes = sum([price > ma20, price > ma60, ma20 > ma60, ma20 > ma20_prev])
    broken = bool(prior["pause"] and price < prior["support"]-.15*prior["atr"])
    breakout = bool(prior["pause"] and price > prior["resistance"]+.15*prior["atr"])
    return {"price": price, "change_pct": (price/previous-1)*100,
            "change_atr": (price-previous)/a, "trend_votes": int(trend_votes),
            "above_ma20": bool(price > ma20), "above_ma60": bool(price > ma60),
            "return_5d_pct": (price/float(series.iloc[-6])-1)*100,
            "drawdown_20d_pct": (price/float(series.tail(20).max())-1)*100,
            "setup_completed": current, "early_setup": early, "prior_pause_break": broken,
            "prior_pause_breakout": breakout, "quote_at": quote["quote_at"] if quote else None}


def classify(f):
    """All numbers are initial research hypotheses, not calibrated probabilities."""
    values = list(f.values())
    n = len(values)
    if n != len(SYMBOLS):
        raise ValueError("all required index features must be available")
    trend = 100*sum(v["trend_votes"] for v in values)/(4*n)
    down = sum(v["change_atr"] <= -.6 for v in values)
    shock = sum(v["change_atr"] <= -1.5 and v["change_pct"] <= -1.5 for v in values)
    broken = sum(v["prior_pause_break"] for v in values)
    pause = sum(v["setup_completed"]["pause"] for v in values)
    distribution = sum(v["setup_completed"]["distribution"] for v in values)
    healthy = sum(v["setup_completed"]["healthy"] for v in values)
    breakout = sum(v["prior_pause_breakout"] for v in values)
    spread = max(v["return_5d_pct"] for v in values)-min(v["return_5d_pct"] for v in values)
    rotation_proxy = bool(spread >= 3 and max(v["return_5d_pct"] for v in values) > 0)
    early_distribution = sum(v.get("early_setup", {}).get("distribution", False) for v in values)
    # Weak smaller-cap performance while SSE holds up is cross-index divergence,
    # not a verified stock-level breadth or sector observation.
    divergence = f["CSI1000"]["return_5d_pct"] < min(0, f["SSE"]["return_5d_pct"]-2)
    reasons = [f"trend={trend:.1f}; down={down}/{n}; shock={shock}/{n}",
               f"pause={pause}; distribution={distribution}; healthy={healthy}; break={broken}; breakout={breakout}",
               f"style spread={spread:.2f}pp; style proxy is NOT sector persistence"]
    if shock >= 2:
        state, cap = "SYSTEMIC_SHOCK", 0
    elif broken >= 2 or (broken >= 1 and down >= 2):
        state, cap = "FAILED_PAUSE", 10
    elif distribution >= 2 or (distribution >= 1 and pause >= 2 and down >= 2):
        state, cap = "REBOUND_EXHAUSTION_WARNING", 10
    elif early_distribution >= 2 or (distribution >= 1 and divergence):
        state, cap = "EARLY_EXHAUSTION_WATCH", 15
    elif breakout >= 2 and down == 0:
        state, cap = "PAUSE_BREAKOUT_PROVISIONAL", 30
    elif healthy >= 2 and down == 0 and not divergence:
        state, cap = "HEALTHY_CONSOLIDATION_CANDIDATE", 30 if trend >= 65 else 20
    elif pause >= 1:
        state, cap = "PAUSE_UNRESOLVED", 15
    elif trend < 35 and rotation_proxy:
        state, cap = "BEAR_ROTATION_CANDIDATE", 20
    elif trend < 35:
        state, cap = "BEAR_BROAD_WEAKNESS", 10
    elif trend < 65 or down >= 2:
        state, cap = "MIXED_OR_REPAIR", 20
    else:
        state, cap = "TREND_POSITIVE", 30
    return {"market_regime": state, "trend_score": round(trend, 1),
            "exhaustion_evidence_count": distribution, "early_distribution_count": early_distribution,
            "small_cap_divergence": bool(divergence), "healthy_pause_count": healthy,
            "style_dispersion_pp": round(spread, 3), "rotation_candidate": rotation_proxy,
            "market_position_cap_pct": min(cap, TRIAL_CAP), "reasons": reasons}


def evaluate(no_live=False):
    started = now_cn()
    report = {"engine_version": "2.1-experimental", "research_only": True,
              "started_at": started.isoformat(), "market_regime": "DATA_FREEZE",
              "market_position_cap_pct": None, "allow_new_position": False,
              "market_allows_new_risk": False, "data_quality": "UNVERIFIED",
              "sector_opportunity_score": None, "breadth_verified": False,
              "reasons": [], "index_features": {}}
    try:
        if no_live:
            raise ValueError("offline run cannot verify current data")
        cal = xcals.get_calendar("XSHG")
        mode, day, last = session_context(started, cal)
        report.update(mode=mode, expected_completed_session=str(last.date()), local_date=str(day.date()))
        def task(item):
            key, symbol = item
            t = time.monotonic()
            try:
                d, q, monthly = fetch_index(key, symbol, mode, day, last, cal)
                v = index_features(d, q)
                v['monthly_macd'] = monthly
                return key, v, None, round(time.monotonic()-t, 3)
            except Exception as exc:
                return key, None, str(exc), round(time.monotonic()-t, 3)
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(task, SYMBOLS.items()))
        report["fetch_seconds"] = {key: elapsed for key, _, _, elapsed in rows}
        errors = {key: error for key, _, error, _ in rows if error is not None}
        if errors:
            report["errors"] = errors
            raise ValueError("required index data incomplete")
        f = {key: v for key, v, _, _ in rows}
        report["index_features"] = f
        finished = now_cn()
        if session_context(finished, cal) != (mode, day, last):
            raise ValueError("market session changed during fetch; rerun")
        stamps = [local_time(v["quote_at"]) for v in f.values() if v["quote_at"]]
        if stamps:
            if (max(stamps)-min(stamps)).total_seconds() > 120:
                raise ValueError("index quote timestamps not synchronized")
            if mode == "INTRADAY" and (finished-min(stamps)).total_seconds() > MAX_QUOTE_AGE_SEC:
                raise ValueError("quotes expired during calculation")
            report["quote_at"] = min(stamps).isoformat()
            report["valid_until"] = (min(stamps)+pd.Timedelta(seconds=MAX_QUOTE_AGE_SEC)).isoformat() if mode == "INTRADAY" else None
        report.update(classify(f))
        monthly = [v["monthly_macd"] for v in f.values()]
        available = [m for m in monthly if m.get("status") != "UNAVAILABLE"]
        # Slow trend may lower a ceiling; it cannot cancel fast risk or force zero.
        strategic_cap = 20 if len(available) < len(SYMBOLS) or sum(m.get("bearish", False) for m in available) >= 2 else TRIAL_CAP
        report["strategic_cap_pct"] = strategic_cap
        report["market_position_cap_pct"] = min(report["market_position_cap_pct"], strategic_cap)
        state = report["market_regime"]
        report["data_quality"] = "INDEX_MINUTE_TIMESTAMP_CHECKED" if stamps else "EXPECTED_DAILY_SESSION_PRESENT"
        report["signal_status"] = "PROVISIONAL" if stamps else "DAILY_DATE_CHECKED"
        blocked = {"SYSTEMIC_SHOCK", "FAILED_PAUSE", "REBOUND_EXHAUSTION_WARNING",
                   "BEAR_BROAD_WEAKNESS", "PAUSE_UNRESOLVED", "BEAR_ROTATION_CANDIDATE", "EARLY_EXHAUSTION_WATCH"}
        report["market_allows_new_risk"] = bool(mode == "INTRADAY" and state not in blocked)
        report["requires_sector_confirmation"] = state == "BEAR_ROTATION_CANDIDATE"
        # Full-market breadth/sector feeds have no verified event timestamps yet.
        # This module may provide a risk ceiling but cannot authorize orders.
        report["allow_new_position"] = False
        report["reasons"].append("Index-only ceiling; verified market breadth and sector opportunity are not implemented. No order authorization.")
    except Exception as exc:
        report.update(market_regime="DATA_FREEZE", market_position_cap_pct=None,
                      allow_new_position=False, market_allows_new_risk=False, data_quality="UNVERIFIED")
        report["reasons"].append(str(exc))
    report["calculated_at"] = now_cn().isoformat()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("\n=== Market Regime V2.1 (experimental; index-only risk ceiling) ===")
    print(json.dumps({k:v for k,v in report.items() if k != "index_features"}, ensure_ascii=False, indent=2))
    print(f"Full details: {OUT}")
    return report


def self_test():
    cal = xcals.get_calendar("XSHG")
    day = pd.Timestamp("2024-06-03")
    assert session_context(local_time("2024-06-03 10:00"), cal)[0] == "INTRADAY"
    assert session_context(local_time("2024-06-03 12:00"), cal)[0] == "MIDDAY"
    assert session_context(local_time("2024-06-03 15:05"), cal)[0] == "CLOSE_PENDING"
    assert session_context(local_time("2024-06-03 15:20"), cal)[0] == "POST_MARKET"
    assert session_context(local_time("2024-06-02 15:20"), cal)[2] == pd.Timestamp("2024-05-31")
    good = pd.DataFrame({"时间":["2024-06-03 09:59:00"], "收盘":[3000]})
    assert minute_quote(good, day, local_time("2024-06-03 10:00"), "INTRADAY")["price"] == 3000
    for ts in ("2024-05-31 14:59", "2024-06-03 09:40", "2024-06-03 10:01"):
        try:
            minute_quote(pd.DataFrame({"时间":[ts],"收盘":[3000]}), day, local_time("2024-06-03 10:00"), "INTRADAY")
        except ValueError:
            pass
        else:
            raise AssertionError("accepted stale/future quote")
    def fake(pause=False, distribution=False, healthy=False, broken=False, delta=0, trend=3):
        return {"trend_votes":trend, "change_atr":delta, "change_pct":delta,
                "prior_pause_break":broken, "prior_pause_breakout":False,
                "return_5d_pct":1, "setup_completed":{"pause":pause,"distribution":distribution,"healthy":healthy}}
    for kwargs, expected in [
        ({"pause":True,"distribution":True}, "REBOUND_EXHAUSTION_WARNING"),
        ({"pause":True,"healthy":True}, "HEALTHY_CONSOLIDATION_CANDIDATE"),
        ({"pause":True}, "PAUSE_UNRESOLVED"),
        ({"broken":True}, "FAILED_PAUSE"),
        ({"delta":-2}, "SYSTEMIC_SHOCK")]:
        assert classify({k:fake(**kwargs) for k in SYMBOLS})["market_regime"] == expected
    # Exercise actual setup computation with synthetic, completed bars.
    idx = pd.bdate_range("2024-01-01", periods=81)
    close = np.r_[np.linspace(95,100,66), np.linspace(100,110,12), [110.1,109.9,110.0]]
    frame = pd.DataFrame({"close":close,"open":close-.1,"high":close+.5,"low":close-.5,"amount":100.}, index=idx)
    quiet = frame.copy()
    quiet.loc[idx[-3:],"amount"] = 70.
    quiet.loc[idx[-3:],"high"] = quiet.loc[idx[-3:],"close"]+.2
    assert setup(quiet)["healthy"]
    heavy = frame.copy()
    heavy.loc[idx[-3:],"amount"] = 150.
    heavy.loc[idx[-3:],"high"] = heavy.loc[idx[-3:],"close"]+1.5
    assert setup(heavy)["distribution"]
    assert index_features(quiet, {"price":105., "quote_at":"2024-06-03T10:00:00+08:00"})["prior_pause_break"]
    print("Synthetic tests passed (not a backtest).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--no-live", action="store_true")
    args = p.parse_args()
    self_test() if args.self_test else evaluate(args.no_live)
