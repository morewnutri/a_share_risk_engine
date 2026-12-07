"""Experimental A-share market regime engine. No Drive, no saved state required.
Run: python market_regime_v2.py [--self-test]
Research-only market exposure ceiling; NOT an order signal.
"""
from __future__ import annotations
import argparse
import inspect
import html
import os
import json
import math
import time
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
    if d.columns.has_duplicates:
        raise ValueError("ambiguous minute columns")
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


def first_valid(candidates, validate, attempts):
    for name, fetch in candidates:
        try:
            value = validate(fetch())
            attempts.append({"source": name, "status": "OK"})
            return value, name
        except Exception as exc:
            attempts.append({"source": name, "status": "FAILED", "reason": str(exc)[:500]})
    raise ValueError("all independent candidates failed")


def bao_daily(symbol, start, last):
    import baostock as bs
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(login.error_msg)
    try:
        fields = "date,open,high,low,close,amount"
        result = bs.query_history_k_data_plus("sh."+symbol, fields,
                    start_date=start.strftime("%Y-%m-%d"),
                    end_date=last.strftime("%Y-%m-%d"), frequency="d", adjustflag="3")
        if result.error_code != "0":
            raise RuntimeError(result.error_msg)
        rows = []
        while result.error_code == "0" and result.next():
            rows.append(result.get_row_data())
        if result.error_code != "0":
            raise RuntimeError(result.error_msg)
        return pd.DataFrame(rows, columns=fields.split(","))
    finally:
        bs.logout()


def sina_daily(symbol):
    import akshare as ak
    fn = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily", None)
    if fn is None:
        raise RuntimeError("Sina daily endpoint not installed")
    return fn(symbol="sh"+symbol)


def yahoo_daily(symbol, start, last):
    import yfinance as yf
    raw = yf.download(symbol+".SS", start=start.strftime("%Y-%m-%d"),
                      end=(last+pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                      auto_adjust=False, progress=False, threads=False, timeout=15)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw.rename_axis("date").reset_index()
    raw.columns = [str(c).lower() for c in raw.columns]
    if "date" in raw and getattr(raw["date"].dt, "tz", None) is not None:
        raw["date"] = raw["date"].dt.tz_localize(None)
    return raw


def em_daily(symbol, start, last):
    import akshare as ak
    fn = getattr(ak, "index_zh_hist_em", None) or getattr(ak, "index_zh_a_hist", None)
    if fn is None:
        raise RuntimeError("EM daily endpoint unavailable")
    return fn(symbol=symbol, period="daily", start_date=start.strftime("%Y%m%d"), end_date=last.strftime("%Y%m%d"))


def sina_minute(symbol):
    import akshare as ak
    fn = getattr(ak, "stock_zh_a_hist_min_sina", None) or getattr(ak, "stock_zh_a_minute", None)
    if fn is None:
        raise RuntimeError("Sina minute endpoint unavailable")
    return fn(symbol="sh"+symbol, period="1", adjust="").rename(columns={"day":"时间", "close":"收盘", "datetime":"时间", "time":"时间"})


def em_minute(symbol, day):
    import akshare as ak
    fn = getattr(ak, "index_zh_hist_min_em", None) or getattr(ak, "index_zh_a_hist_min_em", None)
    if fn is None:
        raise RuntimeError("EM minute endpoint unavailable")
    date = day.strftime("%Y-%m-%d")
    return fn(symbol=symbol, period="1", start_date=date+" 09:30:00", end_date=date+" 15:00:00")


def fetch_index(key, symbol, mode, day, last, cal, diagnostics, enable_em=False, histories=None):
    start = last - pd.Timedelta(days=3650)
    daily_attempts = diagnostics.setdefault("daily", [])
    minute_attempts = diagnostics.setdefault("minute", [])
    def prepare(raw, activity):
        # Volume and turnover are different measures. Never splice the series.
        if activity == "volume":
            raw = raw.drop(columns=["amount", "成交额"], errors="ignore").rename(columns={"volume": "amount", "成交量": "成交额"})
        history = normalize_daily(raw).loc[:last]
        d = validate_history(history, cal, last)
        return history, d
    candidates = [
        ("BaoStock:turnover", lambda: prepare(bao_daily(symbol,start,last), "turnover")),
        ("Sina:volume_proxy", lambda: prepare(sina_daily(symbol), "volume")),
        ("Yahoo:volume_proxy", lambda: prepare(yahoo_daily(symbol,start,last), "volume")),
    ]
    if enable_em:
        candidates.append(("Eastmoney:turnover", lambda: prepare(em_daily(symbol,start,last), "turnover")))
    (history,d), daily_source = first_valid(candidates, lambda v:v, daily_attempts)
    if histories is not None:
        histories[key] = history
    diagnostics["daily_source"] = daily_source
    diagnostics["activity_kind"] = "volume_proxy" if "volume_proxy" in daily_source else "turnover"
    quote = None
    if mode in {"INTRADAY", "MIDDAY", "CLOSE_PENDING"}:
        candidates = [("Sina:minute", lambda: sina_minute(symbol))]
        if enable_em:
            candidates.append(("Eastmoney:minute", lambda: em_minute(symbol,day)))
        quote, minute_source = first_valid(candidates, lambda raw: minute_quote(raw, day, now_cn(), mode), minute_attempts)
        diagnostics["minute_source"] = minute_source
        quote["source"] = minute_source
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
        return {'status': 'PROVISIONAL' if live else 'COMPLETED_MONTH', 'dif': float(dif.iloc[-1]), 'dea': float(dea.iloc[-1]), 'gap': float(gap.iloc[-1]), 'prior_gap': float(gap.iloc[-2]), 'bearish': bool(gap.iloc[-1]<0), 'as_of': str(c.index[-1].date())}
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
            "anchor_close": anchor, "base_close_12": base, "near_peak": bool(near_peak),
            "clv_values": [float(x) for x in clv],
            "pause_checks": {"rebound_atr_ge_3": bool(rebound >= 3), "rebound_pct_ge_2": bool((anchor/base-1) >= .02), "near_peak": bool(near_peak), "abs_progress_atr_le_0_8": bool(abs(progress) <= .8), "close_band_atr_le_1_8": bool(band <= 1.8)},
            "distribution_checks": {"pause": pause, "activity_ratio_ge_1_15": bool(volume_ratio >= 1.15), "weak_closes_ge_required": bool(weak_closes >= math.ceil(pause_days*2/3))},
            "healthy_checks": {"pause": pause, "activity_ratio_le_0_85": bool(volume_ratio <= .85), "weak_closes_le_allowed": bool(weak_closes <= math.floor(pause_days/3)), "progress_atr_ge_minus_0_4": bool(progress >= -.4)},
            "rebound_atr": round(rebound, 3), "rebound_pct": round((anchor/base-1)*100, 3),
            "progress_atr": round(progress, 3), "range_atr": round(band, 3),
            "volume_ratio": round(volume_ratio, 3), "weak_closes": weak_closes,
            "support": low, "resistance": high, "atr": a}


def exhaustion_evidence(d):
    """Multi-window, completed bars only. Do not require exact legacy pause geometry.
    Equal evidence votes are hypotheses; no fitting to a particular date.
    """
    windows = []
    for n in (2, 3, 5):
        past, recent = d.iloc[:-n], d.tail(n)
        anchor = float(past.close.iloc[-1])
        a = atr(past)
        base = float(past.close.tail(12).min())
        if a <= 0 or base <= 0:
            continue
        rebound = (anchor-base)/a
        progress = (float(recent.close.iloc[-1])-anchor)/a
        near_peak = anchor >= float(past.close.tail(12).max())-a
        # Broad context, separate from the strict legacy pause.
        context = rebound >= 2 and anchor/base-1 >= .02 and near_peak
        stalled = progress <= .5 and progress >= -1.5
        activity = float(recent.amount.mean()/past.amount.tail(20).mean())
        clv = ((recent.close-recent.low)/(recent.high-recent.low).replace(0,np.nan)).fillna(.5)
        path = pd.concat([pd.Series([anchor]), recent.close.reset_index(drop=True)], ignore_index=True)
        travelled = float(path.diff().abs().sum())
        efficiency = (float(path.iloc[-1])-anchor)/travelled if travelled > 0 else 0.
        # Evidence families: failed price progress, weak closes, active supply,
        # downward displacement. Do not count multiple windows as independent.
        votes = {"weak_close": bool(clv.mean() < .45),
                 "active_stall": bool(activity >= 1.0 and efficiency <= .15),
                 "lower_close": bool(progress < -.25)}
        quiet = bool(activity <= .85 and clv.mean() >= .5 and progress >= -.4)
        warning = bool(context and stalled and sum(votes.values()) >= 2 and not quiet)
        windows.append({"days":n,"context":bool(context),"stalled":bool(stalled),
                        "rebound_atr":float(rebound),"progress_atr":float(progress),
                        "activity_ratio":activity,"mean_clv":float(clv.mean()),
                        "efficiency":float(efficiency),"votes":votes,
                        "vote_count":sum(votes.values()),"quiet":quiet,"warning":warning})
    return {"warning":any(w["warning"] for w in windows),
            "windows":windows}


def index_features(d, quote):
    c = d.close
    price = float(quote["price"] if quote else c.iloc[-1])
    previous = float(c.iloc[-1] if quote else c.iloc[-2])
    a = atr(d.iloc[:-1] if quote is None else d)
    # Use the completed setup as of yesterday to test today's break.
    prior = setup(d if quote else d.iloc[:-1])
    current = setup(d)
    early = setup(d, 2)
    soft = exhaustion_evidence(d)
    series = pd.concat([c, pd.Series([price])], ignore_index=True) if quote else c.reset_index(drop=True)
    ma20 = float(series.tail(20).mean())
    ma60 = float(series.tail(60).mean())
    ma20_prev = float(series.iloc[:-5].tail(20).mean())
    trend_checks = {"price_gt_ma20": bool(price > ma20), "price_gt_ma60": bool(price > ma60),
                    "ma20_gt_ma60": bool(ma20 > ma60), "ma20_gt_ma20_5d_ago": bool(ma20 > ma20_prev)}
    trend_votes = sum(trend_checks.values())
    broken = bool(prior["pause"] and price < prior["support"]-.15*prior["atr"])
    breakout = bool(prior["pause"] and price > prior["resistance"]+.15*prior["atr"])
    return {"price": price, "previous_close": previous, "atr14_previous": a,
            "ma5": float(series.tail(5).mean()), "ma10": float(series.tail(10).mean()),
            "ma20": ma20, "ma60": ma60, "ma20_5d_ago": ma20_prev, "trend_checks": trend_checks,
            "previous_setup": prior, "break_threshold": prior["support"]-.15*prior["atr"],
            "breakout_threshold": prior["resistance"]+.15*prior["atr"],
            "completed_session": str(d.index[-1].date()),
            "setup_reference_session": str(d.index[-1 if quote else -2].date()),
            "change_pct": (price/previous-1)*100,
            "change_atr": (price-previous)/a, "trend_votes": int(trend_votes),
            "above_ma20": bool(price > ma20), "above_ma60": bool(price > ma60),
            "return_5d_pct": (price/float(series.iloc[-6])-1)*100,
            "drawdown_20d_pct": (price/float(series.tail(20).max())-1)*100,
            "setup_completed": current, "early_setup": early, "soft_exhaustion": soft, "prior_pause_break": broken,
            "prior_pause_breakout": breakout, "quote_at": quote["quote_at"] if quote else None}


def classify(f, legacy=False):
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
    soft_count = sum(v.get("soft_exhaustion", {}).get("warning", False) for v in values)
    extreme_count = sum(v["change_pct"] <= -3.0 for v in values)
    broad_stress = bool(extreme_count >= 1 and down >= 2)
    reasons = [f"trend={trend:.1f}; down={down}/{n}; shock={shock}/{n}",
               f"pause={pause}; distribution={distribution}; healthy={healthy}; break={broken}; breakout={breakout}",
               f"style spread={spread:.2f}pp; style proxy is NOT sector persistence"]
    # One ordered rule table drives both classification and the audit output.
    rules = [
        ("SYSTEMIC_SHOCK", "系统性下跌", "shock >= 2", shock >= 2, 0),
        ("FAILED_PAUSE", "整理平台破位", "broken >= 2 or (broken >= 1 and down >= 2)", broken >= 2 or (broken >= 1 and down >= 2), 10),
        ("REBOUND_EXHAUSTION_WARNING", "反弹衰竭警告", "distribution >= 2 or (distribution >= 1 and pause >= 2 and down >= 2)", distribution >= 2 or (distribution >= 1 and pause >= 2 and down >= 2), 10),
        ("EARLY_EXHAUSTION_WATCH", "早期衰竭观察", "early_distribution >= 2 or (distribution >= 1 and divergence)", early_distribution >= 2 or (distribution >= 1 and divergence), 15),
        ("PAUSE_BREAKOUT_PROVISIONAL", "整理突破候选", "breakout >= 2 and down == 0", breakout >= 2 and down == 0, 30),
        ("HEALTHY_CONSOLIDATION_CANDIDATE", "良性整理候选", "healthy >= 2 and down == 0 and not divergence", healthy >= 2 and down == 0 and not divergence, 30 if trend >= 65 else 20),
        ("PAUSE_UNRESOLVED", "整理方向未明", "pause >= 1", pause >= 1, 15),
        ("BEAR_ROTATION_CANDIDATE", "弱市风格分化候选", "trend < 35 and rotation_proxy", trend < 35 and rotation_proxy, 20),
        ("BEAR_BROAD_WEAKNESS", "指数普遍弱势", "trend < 35", trend < 35, 10),
        ("MIXED_OR_REPAIR", "震荡或修复", "trend < 65 or down >= 2", trend < 65 or down >= 2, 20),
        ("TREND_POSITIVE", "趋势向好", "otherwise", True, 30),
    ]
    if not legacy:
        # Preserve the old hard signals; independent risk evidence adds a warning tier.
        rules.insert(1, ("BROAD_STRESS", "广泛下跌伴单指数极端跌幅", "extreme_count >= 1 and down >= 2", broad_stress, 10))
        pos = next(i for i,r in enumerate(rules) if r[0] == "PAUSE_BREAKOUT_PROVISIONAL")
        rules.insert(pos, ("SOFT_EXHAUSTION_WATCH", "多证据衰竭观察", "soft_count >= 2 or (soft_count >= 1 and divergence)", soft_count >= 2 or (soft_count >= 1 and divergence), 15))
        rules = [(name,label,condition,matched,10 if name=="BEAR_ROTATION_CANDIDATE" else cap)
                 for name,label,condition,matched,cap in rules]
    state, _, _, _, cap = next(rule for rule in rules if rule[3])
    trace = [{"priority": i+1, "state": name, "description": label, "condition": condition,
              "condition_true": bool(matched), "selected": name == state, "cap_pct": ceiling}
             for i, (name,label,condition,matched,ceiling) in enumerate(rules)]
    inputs = {"trend": trend, "down": int(down), "shock": int(shock), "broken": int(broken),
              "pause": int(pause), "distribution": int(distribution), "healthy": int(healthy),
              "breakout": int(breakout), "early_distribution": int(early_distribution),
              "divergence": bool(divergence), "rotation_proxy": bool(rotation_proxy), "spread_pp": spread,
              "soft_count":int(soft_count), "extreme_count":int(extreme_count), "broad_stress":broad_stress}
    return {"market_regime": state, "trend_score": round(trend, 1),
            "rule_inputs": inputs, "decision_trace": trace, "tactical_cap_pct": cap,
            "exhaustion_evidence_count": distribution, "early_distribution_count": early_distribution,
            "small_cap_divergence": bool(divergence), "healthy_pause_count": healthy,
            "style_dispersion_pp": round(spread, 3), "rotation_candidate": rotation_proxy,
            "market_position_cap_pct": min(cap, TRIAL_CAP), "reasons": reasons}


def print_calculation_rules(report=None, source=False):
    """Readable rules plus the actual values/branch trace; no network calls."""
    print("\n========== 市场环境计算规则（研究版，非实盘授权） ==========")
    print("数据：三个指数必须有预期交易日完整OHLC和正值成交活跃度；盘中分钟行情最长180秒，跨指数时间差最多120秒。")
    print("趋势分 = 100 × 三指数满足条件总数 / 12；每指数4票：P>MA20、P>MA60、MA20>MA60、MA20>5个交易日前MA20。")
    print("ATR14 = 最近14个交易日真实波幅算术平均；TR=max(H-L, |H-昨收|, |L-昨收|)。")
    print("弱势下跌：当日变化/前序ATR14 <= -0.6；剧烈下跌：<= -1.5 ATR且当日跌幅<=-1.5%。")
    print("整理候选（分别观察2/3个已完成日线）：之前12日最低收盘至整理前收盘反弹>=3 ATR且>=2%；整理前收盘距前12日最高收盘<=1 ATR；整理净变化绝对值<=0.8 ATR且收盘区间<=1.8 ATR。")
    print("成交活跃度比 = 整理期日均成交额（或同源成交量）/整理前20日均值；CLV=(收盘-最低)/(最高-最低)，零振幅记0.5。")
    print("衰竭：满足整理条件、活跃度比>=1.15，且CLV<0.35的天数>=ceil(整理天数*2/3)。")
    print("良性整理候选：满足整理条件、活跃度比<=0.85，弱收盘天数<=floor(整理天数/3)，净变化>=-0.4 ATR。")
    print("破位/突破：前序3日整理必须成立，当前价格<前序支撑-0.15 ATR或>前序压力+0.15 ATR；支撑/压力取整理期极值与整理前收盘的较小/较大值。")
    print("多证据衰竭：2/3/5日窗口、反弹背景及推进停滞后，弱收盘/活跃不涨/收盘下移至少两项；缩量稳定排除；至少两指数或一指数加背离。")
    print("广泛压力：单指数跌幅<=-3%且至少两指数弱势；上限10%。风格分化不单独增加上限。")
    print("大小盘背离：中证1000五日收益 < min(0, 上证五日收益-2个百分点)。风格分化候选：三指数五日收益极差>=3个百分点且至少一个为正；并非板块确认。")
    print("月线：12/26/9 EMA；月线MACD gap=DIF-DEA；三指数中至少两个gap<0或任一月线缺失，战略上限20%，否则30%。")
    print(f"最终研究上限=min(战术上限,战略上限,试验上限{TRIAL_CAP}%)；全市场宽度、板块持续性未验证，正式开仓授权始终关闭。")
    # Generate the full rule catalogue from the same classifier, not a duplicate table.
    dummy = {"trend_votes":0,"change_atr":0,"change_pct":0,"prior_pause_break":False,
             "prior_pause_breakout":False,"return_5d_pct":0,
             "setup_completed":{"pause":False,"distribution":False,"healthy":False}}
    catalogue = classify({k:dummy for k in SYMBOLS})["decision_trace"]
    print("\n--- 市场状态规则（由上至下，首个满足的规则生效） ---")
    for t in catalogue:
        cap = "20%或30%（趋势分>=65为30%）" if t["state"] == "HEALTHY_CONSOLIDATION_CANDIDATE" else f'{t["cap_pct"]}%'
        print(f'{t["priority"]:02d}. {t["state"]} {t["description"]} | {t["condition"]} | {cap}')
    print("变量：down=弱势指数数，shock=剧烈下跌指数数，broken=破位指数数，breakout=突破指数数，pause=3日整理指数数，distribution=3日衰竭数，early_distribution=2日衰竭数，healthy=3日良性整理数。")
    if report is not None:
        print("\n========== 本次逐指数计算明细 ==========")
        for key, v in report.get("index_features", {}).items():
            print(f'\n[{key}] 历史交易日={v["completed_session"]}, 行情时间={v.get("quote_at") or "日线"}, 来源={v.get("daily_source")}, 口径={v.get("activity_kind")}')
            print(f'价格={v["price"]:.4f}, 昨收={v["previous_close"]:.4f}, ATR14={v["atr14_previous"]:.4f}, 当日变化={v["change_pct"]:.3f}%, 变化/ATR={v["change_atr"]:.3f}')
            print(f'MA20={v["ma20"]:.4f}, MA60={v["ma60"]:.4f}, 五日前MA20={v["ma20_5d_ago"]:.4f}, 趋势票={v["trend_votes"]}/4')
            print("趋势条件:", json.dumps(v["trend_checks"], ensure_ascii=False))
            print(f'五日收益={v["return_5d_pct"]:.3f}%, 20日收盘回撤={v["drawdown_20d_pct"]:.3f}%')
            for label, k in [("最新3日", "setup_completed"), ("最新2日","early_setup"), ("破位参照3日","previous_setup")]:
                p = v[k]
                print(f'{label}: 反弹={p["rebound_pct"]:.3f}%/{p["rebound_atr"]:.3f}ATR, 净进展={p["progress_atr"]:.3f}ATR, 收盘区间={p["range_atr"]:.3f}ATR, 活跃度比={p["volume_ratio"]:.3f}, 弱收盘天数={p["weak_closes"]}, 近高点={p["near_peak"]}')
                print(f'  CLV={p["clv_values"]}; 整理={p["pause"]}; 衰竭={p["distribution"]}; 良性候选={p["healthy"]}')
                for checks in ("pause_checks","distribution_checks","healthy_checks"):
                    print(" ", checks, json.dumps(p[checks], ensure_ascii=False))
            p = v["previous_setup"]
            print(f'前序参照日={v["setup_reference_session"]}, 支撑={p["support"]:.4f}, 破位阈值={v["break_threshold"]:.4f}, 实际价格={v["price"]:.4f}, 破位={v["prior_pause_break"]}')
            print(f'压力={p["resistance"]:.4f}, 突破阈值={v["breakout_threshold"]:.4f}, 突破={v["prior_pause_breakout"]}')
            print("月线MACD:", json.dumps(v.get("monthly_macd"), ensure_ascii=False))
        print("\n--- 实际决策路径 ---")
        print(json.dumps(report.get("rule_inputs", {}), ensure_ascii=False))
        for t in report.get("decision_trace", []):
            status = "选中" if t["selected"] else ("满足但优先级较低" if t["condition_true"] else "不满足")
            print(f'{t["priority"]:02d}. {t["description"]}: {status} | {t["condition"]}')
        print("战略条件:", json.dumps(report.get("strategic_rule_inputs", {}), ensure_ascii=False))
        print(f'最终状态={report.get("market_regime")}; 战术上限={report.get("tactical_cap_pct")}; 战略上限={report.get("strategic_cap_pct")}; 最终上限={report.get("market_position_cap_pct")}; 正式开仓许可={report.get("allow_new_position")}')
        if report.get("errors"):
            print("数据错误:", json.dumps(report["errors"], ensure_ascii=False))
    if source:
        print("\n========== 实际计算函数源码 ==========")
        print(calculation_source())


def apply_position_limits(result, f):
    """Shared by live calculation and historical replay; no parameter changes."""
    available = [v["monthly_macd"] for v in f.values()
                 if v["monthly_macd"].get("status") != "UNAVAILABLE"]
    bearish = sum(m.get("bearish", False) for m in available)
    strategic = 20 if len(available) < len(SYMBOLS) or bearish >= 2 else TRIAL_CAP
    result["strategic_cap_pct"] = strategic
    result["strategic_rule_inputs"] = {"monthly_available": len(available),
                                      "monthly_bearish": bearish, "required": len(SYMBOLS)}
    result["market_position_cap_pct"] = min(result["market_position_cap_pct"], strategic)
    return result


def replay_history(histories, cal, last, count=20):
    """Close-of-session reconstruction, using only rows dated <= each session.
    Uses today's downloaded historical series, not archived point-in-time vintages.
    No live quotes, later prices, account state or additional network calls.
    """
    sessions = pd.DatetimeIndex(cal.sessions_in_range(last-pd.Timedelta(days=max(90,count*3)), last)).tz_localize(None).normalize()[-count:]
    rows = []
    for day in sessions:
        row = {"date": str(day.date()), "market_regime": "DATA_FREEZE",
               "market_position_cap_pct": None, "signal_status": "HISTORICAL_RECONSTRUCTION"}
        try:
            f = {}
            for key in SYMBOLS:
                h = histories[key].loc[:day]
                d = validate_history(h, cal, day)
                v = index_features(d, None)
                v["monthly_macd"] = monthly_context(h, None, day, day, cal)
                f[key] = v
                row[key+"_close"] = v["price"]
                row[key+"_change_pct"] = v["change_pct"]
                row[key+"_atr14"] = v["atr14_previous"]
            result = apply_position_limits(classify(f), f)
            old = apply_position_limits(classify(f, legacy=True), f)
            row.update(legacy_state=old["market_regime"], legacy_cap_pct=old["market_position_cap_pct"],
                       soft_count=result["rule_inputs"]["soft_count"], extreme_count=result["rule_inputs"]["extreme_count"])
            selected = next(t for t in result["decision_trace"] if t["selected"])
            row.update({k: result[k] for k in ("market_regime", "trend_score",
                       "tactical_cap_pct", "strategic_cap_pct", "market_position_cap_pct",
                       "exhaustion_evidence_count", "early_distribution_count", "healthy_pause_count",
                       "small_cap_divergence", "strategic_rule_inputs")})
            row.update(down=result["rule_inputs"]["down"], shock=result["rule_inputs"]["shock"],
                       broken=result["rule_inputs"]["broken"], pause=result["rule_inputs"]["pause"],
                       breakout=result["rule_inputs"]["breakout"], selected_rule=selected["condition"],
                       state_cn=selected["description"], decision_priority=selected["priority"])
        except Exception as exc:
            row.update(error=str(exc), state_cn="数据不足")
        if rows:
            prev = rows[-1]
            old_cap, new_cap = prev.get("market_position_cap_pct"), row.get("market_position_cap_pct")
            row["cap_change_pp"] = new_cap-old_cap if old_cap is not None and new_cap is not None else None
            row["state_changed"] = row["market_regime"] != prev["market_regime"]
        rows.append(row)
    return rows


def compare_warning_models(rows, horizon=5):
    """Research diagnostic on fixed thresholds; no parameter search.
    Event: at least two indices reach a closing decline of 2 prior ATR within
    the next five complete sessions. Repeated days are not independent events.
    """
    warning={"PAUSE_UNRESOLVED","EARLY_EXHAUSTION_WATCH","REBOUND_EXHAUSTION_WARNING","SOFT_EXHAUSTION_WATCH"}
    observed=[]
    for i,row in enumerate(rows):
        future=rows[i+1:i+1+horizon]
        if len(future)!=horizon or any(x.get("market_regime")=="DATA_FREEZE" for x in [row,*future]):
            continue
        try:
            drops=sum(min(x[key+"_close"] for x in future)<=row[key+"_close"]-2*row[key+"_atr14"] for key in SYMBOLS)
            observed.append((drops>=2,row))
        except (KeyError,TypeError):
            continue
    results=[]
    for label,state_col,cap_col in (("V2.3","legacy_state","legacy_cap_pct"),("V2.4","market_regime","market_position_cap_pct")):
        valid=[(event,row) for event,row in observed if row.get(state_col) is not None]
        tp=sum(event and row[state_col] in warning for event,row in valid)
        alerts=sum(row[state_col] in warning for event,row in valid)
        events=sum(event for event,row in valid)
        results.append({"模型":label,"有效观察日":len(valid),"未来风险日":events,"预警日":alerts,"正确预警日":tp,
            "预警命中率":tp/alerts if alerts else None,"风险日召回率":tp/events if events else None,
            "误报日":alerts-tp,"平均研究上限%":sum(row[cap_col] for _,row in valid)/len(valid) if valid else None})
    return results


INDEX_CN = {"SSE":"上证指数", "CSI300":"沪深300", "CSI1000":"中证1000"}

def report_tables(report):
    """All display tables use report values, not re-evaluated rounded thresholds."""
    def yn(v):
        return "是" if v is True else "否" if v is False else "—"
    features = report.get("index_features", {})
    trace = report.get("decision_trace", [])
    selected = next((t for t in trace if t["selected"]), {})
    summary = pd.DataFrame([
        ("版本",report.get("engine_version")), ("运行模式",report.get("mode")),
        ("计算时间",report.get("calculated_at")), ("报告发布时间",report.get("published_at")), ("预期完整交易日",report.get("expected_completed_session")),
        ("数据质量",report.get("data_quality")), ("市场状态",report.get("market_regime")),
        ("命中规则",selected.get("description")), ("趋势分",report.get("trend_score")),
        ("战术上限%",report.get("tactical_cap_pct")), ("战略上限%",report.get("strategic_cap_pct")),
        ("最终研究上限%",report.get("market_position_cap_pct")), ("正式开仓授权",yn(report.get("allow_new_position"))),
        ("全市场宽度已验证",yn(report.get("breadth_verified"))), ("实时行情时间",report.get("quote_at")),
        ("实时信号有效截止",report.get("valid_until"))], columns=["项目","结果"])
    check_labels = {"rebound_atr_ge_3":"反弹≥3ATR", "rebound_pct_ge_2":"反弹≥2%", "near_peak":"锚点近高点",
                    "abs_progress_atr_le_0_8":"净进展绝对值≤0.8ATR", "close_band_atr_le_1_8":"收盘区间≤1.8ATR",
                    "pause":"整理成立", "activity_ratio_ge_1_15":"活跃度比≥1.15", "weak_closes_ge_required":"弱收盘数达标",
                    "activity_ratio_le_0_85":"活跃度比≤0.85", "weak_closes_le_allowed":"弱收盘数不超限", "progress_atr_ge_minus_0_4":"净进展≥-0.4ATR"}
    index_rows=[]; trend_rows=[]; monthly_rows=[]; setup_rows=[]; check_rows=[]; break_rows=[]; source_rows=[]; soft_rows=[]
    for key,v in features.items():
        name=INDEX_CN.get(key,key)
        index_rows.append(dict(zip(["指数","交易日","行情时间","价格","昨收","当日涨跌%","5日涨跌%","20日收盘回撤%","ATR14","变化/ATR","MA5(展示)","MA10(展示)","MA20","MA60","5日前MA20"],
            [name,v.get("completed_session"),v.get("quote_at") or "日线",v["price"],v["previous_close"],v["change_pct"],v["return_5d_pct"],v["drawdown_20d_pct"],v["atr14_previous"],v["change_atr"],v["ma5"],v["ma10"],v["ma20"],v["ma60"],v["ma20_5d_ago"]])))
        trend_rows.append({"指数":name, **{label:yn(v["trend_checks"][k]) for k,label in
            [("price_gt_ma20","价格>MA20"),("price_gt_ma60","价格>MA60"),("ma20_gt_ma60","MA20>MA60"),("ma20_gt_ma20_5d_ago","MA20向上")]},
            "票数":v["trend_votes"],"弱势下跌":yn(v["change_atr"]<=-.6),
            "剧烈下跌":yn(v["change_atr"]<=-1.5 and v["change_pct"]<=-1.5)})
        m=v["monthly_macd"]
        monthly_rows.append({"指数":name,"状态":m.get("status"),"日期":m.get("as_of"),"DIF":m.get("dif"),"DEA":m.get("dea"),
                             "DIF-DEA":m.get("gap"),"上月差值":m.get("prior_gap"),"空头":yn(m.get("bearish")),"异常":m.get("reason")})
        for label,k in [("最新3日","setup_completed"),("最新2日","early_setup"),("前序3日","previous_setup")]:
            p=v[k]
            setup_rows.append({"指数":name,"窗口":label,"反弹%":p["rebound_pct"],"反弹/ATR":p["rebound_atr"],"近高点":yn(p["near_peak"]),
                "净进展/ATR":p["progress_atr"],"收盘区间/ATR":p["range_atr"],"活跃度比":p["volume_ratio"],"活跃度口径":v.get("activity_kind"),
                "CLV":", ".join(f"{x:.3f}" for x in p["clv_values"]),"弱收盘数":p["weak_closes"],"整理":yn(p["pause"]),"衰竭":yn(p["distribution"]),"良性":yn(p["healthy"])})
            for group,label2 in [("pause_checks","整理"),("distribution_checks","衰竭"),("healthy_checks","良性")]:
                for condition, matched in p[group].items():
                    check_rows.append({"指数":name,"窗口":label,"规则组":label2,
                        "条件":check_labels.get(condition,condition),"是否满足":yn(matched)})
        for w in v.get("soft_exhaustion",{}).get("windows",[]):
            soft_rows.append({"指数":name,"窗口":w["days"],"反弹背景":yn(w["context"]),"推进停滞":yn(w["stalled"]),
                              "反弹/ATR":w["rebound_atr"],"净进展/ATR":w["progress_atr"],"活跃度比":w["activity_ratio"],
                              "平均CLV":w["mean_clv"],"推进效率":w["efficiency"],"弱收盘":yn(w["votes"]["weak_close"]),
                              "活跃却不涨":yn(w["votes"]["active_stall"]),"收盘下移":yn(w["votes"]["lower_close"]),
                              "良性排除":yn(w["quiet"]),"警告":yn(w["warning"])})
        p=v["previous_setup"]
        break_rows.append({"指数":name,"前序参照日":v["setup_reference_session"],"前序整理成立":yn(p["pause"]),"支撑":p["support"],"压力":p["resistance"],
                           "参照ATR":p["atr"],"破位阈值":v["break_threshold"],"突破阈值":v["breakout_threshold"],"实际价格":v["price"],
                           "破位":yn(v["prior_pause_break"]),"突破":yn(v["prior_pause_breakout"])})
    for key,d in report.get("source_diagnostics",{}).items():
        for kind in ("daily","minute"):
            for a in d.get(kind,[]):
                source_rows.append({"指数":INDEX_CN.get(key,key),"类型":kind,"来源":a.get("source"),"状态":a.get("status"),
                                    "实际采用":yn(a.get("source")==d.get(kind+"_source")),"原因":a.get("reason"),"指数总耗时秒":report.get("fetch_seconds",{}).get(key)})
    decision = pd.DataFrame([{"优先级":t["priority"],"市场状态":t["description"],"规则":t["condition"],"条件成立":yn(t["condition_true"]),
                              "是否选中":"选中" if t["selected"] else "—","战术上限%":t["cap_pct"]} for t in trace])
    input_labels={"trend":"趋势分","down":"弱势指数数","shock":"剧烈下跌指数数","broken":"破位指数数","pause":"三日整理数","distribution":"三日衰竭数","healthy":"良性整理数","breakout":"突破数","early_distribution":"两日衰竭数","divergence":"大小盘背离","rotation_proxy":"风格分化候选","spread_pp":"五日收益极差(百分点)"}
    inputs = pd.DataFrame([{"变量":k,"含义":input_labels.get(k,k),"实际值":v} for k,v in report.get("rule_inputs",{}).items()])
    caps = pd.DataFrame([{"变量":k,"实际值":v} for k,v in report.get("strategic_rule_inputs",{}).items()])
    replay = pd.DataFrame(report.get("history_replay",[]))
    if not replay.empty:
        cols = {"date":"日期","state_cn":"市场状态","trend_score":"趋势分","SSE_change_pct":"上证涨跌%","CSI300_change_pct":"沪深300涨跌%","CSI1000_change_pct":"中证1000涨跌%",
                "down":"弱势数","shock":"剧跌数","pause":"整理数","early_distribution_count":"2日衰竭数","exhaustion_evidence_count":"3日衰竭数",
                "healthy_pause_count":"良性数","broken":"破位数","breakout":"突破数","small_cap_divergence":"大小盘背离","tactical_cap_pct":"战术%",
                "strategic_cap_pct":"战略%","market_position_cap_pct":"最终上限%","legacy_state":"V2.3状态","legacy_cap_pct":"V2.3上限%","soft_count":"多证据预警数","extreme_count":"极端跌幅数","cap_change_pp":"上限变化百分点","state_changed":"状态变化","selected_rule":"命中条件","error":"异常"}
        replay = replay.reindex(columns=list(cols)).rename(columns=cols)
    formula = [
        ("趋势分","100×三个指数趋势票总数/12；每指数4票"),
        ("ATR14","最近14日TR算术均值；TR=max(H-L,|H-昨收|,|L-昨收|)"),
        ("弱势 / 剧跌","价格变化/前序ATR <= -0.6；剧跌 <= -1.5 且涨跌幅<=-1.5%"),
        ("整理候选","前12日最低收盘至锚点反弹>=3 ATR且>=2%；锚点距最高收盘<=1 ATR；净变化绝对值<=0.8 ATR，收盘区间<=1.8 ATR"),
        ("活跃度比","整理期日均成交额或同源成交量 / 整理前20日均值"),
        ("CLV","(收盘-最低)/(最高-最低)，零振幅记0.5；CLV<0.35为弱收盘"),
        ("衰竭","整理成立，活跃度比>=1.15，弱收盘数>=ceil(窗口×2/3)"),
        ("良性","整理成立，活跃度比<=0.85，弱收盘数<=floor(窗口/3)，净变化>=-0.4 ATR"),
        ("破位/突破","前序3日整理成立，价格<支撑-0.15 ATR或价格>压力+0.15 ATR"),
        ("大小盘背离","中证1000五日收益<min(0,上证五日收益-2个百分点)"),
        ("风格分化","五日收益极差>=3个百分点且至少一个为正；无已验证板块证据不再提高10%弱市上限"),
        ("多证据衰竭","2/3/5日窗口：前12日反弹>=2ATR且>=2%，锚点近高点；净进展在[-1.5,0.5]ATR；平均CLV<0.45、活跃度>=1且推进效率<=0.15、净进展<-0.25ATR三项中至少两项；缩量稳定排除；跨指数确认"),
        ("广泛压力","单指数跌幅<=-3%且至少两个指数弱势；研究上限10%，不等同系统性熔断"),
        ("月线MACD","12/26/9 EMA，gap=DIF-DEA；至少两个空头或任一缺失，战略上限20%，否则30%"),
        ("最终上限","min(战术,战略,试验上限30%)；正式开仓授权关闭"),
        ("时效性","预期完整交易日，分钟时间差<=120秒，盘中年龄<=180秒"),
    ]
    dummy={"trend_votes":0,"change_atr":0,"change_pct":0,"prior_pause_break":False,"prior_pause_breakout":False,"return_5d_pct":0,
           "setup_completed":{"pause":False,"distribution":False,"healthy":False}}
    catalogue=classify({k:dummy for k in SYMBOLS})["decision_trace"]
    rules=pd.DataFrame([{"优先级":t["priority"],"状态":t["description"],"代码":t["state"],"条件":t["condition"],
                         "战术上限%":"趋势>=65时30，否则20" if t["state"]=="HEALTHY_CONSOLIDATION_CANDIDATE" else t["cap_pct"]} for t in catalogue])
    errors=pd.DataFrame([{"项目":k,"原因":v} for k,v in report.get("errors",{}).items()]+
                        [{"项目":"说明","原因":v} for v in report.get("reasons",[])]+
                        ([{"项目":"回放","原因":report["history_replay_error"]}] if report.get("history_replay_error") else []))
    return [("01 市场环境摘要",summary),("02 核心指数行情及均线",pd.DataFrame(index_rows)),("03 趋势四票及下跌判定",pd.DataFrame(trend_rows)),
            ("04 月线MACD",pd.DataFrame(monthly_rows)),("05 反弹衰竭与良性整理",pd.DataFrame(setup_rows)),("06 整理各条件真假",pd.DataFrame(check_rows)),("06B 多窗口衰竭证据",pd.DataFrame(soft_rows)),
            ("07 支撑、压力与破位",pd.DataFrame(break_rows)),("08 决策变量",inputs),("09 决策路径（首条满足生效）",decision),
            ("10 战略仓位变量",caps),("11 最近20个完整交易日回放",replay),("11B 近120日固定规则对照（未来5日两指数跌2ATR；非收益回测）",pd.DataFrame(report.get("warning_validation",[]))),("11C 板块结构反馈（独立研究，不改变仓位）",pd.DataFrame(report.get("sector_structure_feedback",{}).get("rows",[])) if report.get("sector_structure_feedback",{}).get("rows") else pd.DataFrame([{"状态":report.get("sector_structure_feedback",{}).get("status","UNAVAILABLE"),"说明":report.get("sector_structure_feedback",{}).get("note","先运行板块模块")}])),("12 数据来源与耗时",pd.DataFrame(source_rows)),
            ("13 计算公式与参数",pd.DataFrame(formula,columns=["指标","计算规则"])),("14 完整市场状态规则",rules),("15 数据异常与限制",errors)]


def calculation_source():
    return "\n\n".join(inspect.getsource(fn) for fn in
        (session_context, validate_history, minute_quote, atr, setup, exhaustion_evidence, index_features, monthly_context, classify, apply_position_limits, replay_history, compare_warning_models, read_sector_feedback, evaluate))


def write_structured_report(report):
    tables=report_tables(report)
    parts=["<style>.regime-report{font:14px Arial,sans-serif;line-height:1.5;background:#fff;color:#172033;color-scheme:light;padding:12px}.regime-report h3{margin-top:24px}.regime-report table{border-collapse:collapse;white-space:nowrap;font-size:13px}.regime-report th,.regime-report td{padding:6px 10px;border:1px solid #b6bec9;text-align:left;color:#172033 !important;background:#fff !important}.regime-report tbody tr:nth-child(even) td{background:#eef3f8 !important}.regime-report th{background:#24364b !important;color:#fff !important}.regime-report .scroll{overflow-x:auto;max-width:100%}.regime-report pre{white-space:pre;overflow:auto;padding:12px;border:1px solid #aab3c0;max-height:500px}</style>",
           '<div class="regime-report"><h2>A股市场环境 V2.4.1 研究报告</h2><p>回放使用当前下载的历史日线重建各日收盘状态，不是当日存档；未使用之后日期的行情，不代表盘中信号或已成交收益。收盘信号最早在数据发布后可用。MA5/MA10仅展示。</p>']
    for title,df in tables:
        print("\n=== "+title+" ===")
        print("无可用数据" if df.empty else df.to_string(index=False, na_rep="—", float_format=lambda x:f"{x:.4f}"))
        parts.append("<h3>"+html.escape(title)+"</h3>")
        parts.append("<p>无可用数据</p>" if df.empty else '<div class="scroll">'+df.to_html(index=False,escape=True,na_rep="—",float_format=lambda x:f"{x:.4f}")+"</div>")
    source=calculation_source()
    print("\n=== 实际计算函数源码（默认打印） ===\n"+source)
    parts.append("<h3>16 实际计算函数源码（默认展开）</h3><pre>"+html.escape(source)+"</pre></div>")
    path=OUT.with_name("market_regime_report.html")
    path.write_text("".join(parts),encoding="utf-8")
    pd.DataFrame(report.get("history_replay",[])).to_csv(OUT.with_name("market_regime_replay_20d.csv"),index=False,encoding="utf-8-sig")
    pd.DataFrame(report.get("validation_history",[])).to_csv(OUT.with_name("market_regime_validation_120d.csv"),index=False,encoding="utf-8-sig")
    pd.DataFrame(report.get("warning_validation",[])).to_csv(OUT.with_name("market_regime_warning_comparison.csv"),index=False,encoding="utf-8-sig")
    OUT.with_name("market_regime_calculation_source.py.txt").write_text(source,encoding="utf-8")
    print("结构化报告:",path)


def read_sector_feedback(expected_session, now, path=None):
    """Read-only close structure overlay. Never changes an index risk ceiling."""
    path=Path(path or os.getenv("ASHARE_SECTOR_FEEDBACK","/content/a-share-mainline-results/market_structure_feedback.json"))
    result={"status":"UNAVAILABLE","note":"No current-session structural report; index ceiling unchanged","rows":[]}
    if not path.is_file() or not expected_session:
        return result
    try:
        data=json.loads(path.read_text(encoding="utf-8"))
        if data.get("schema_version")!="4.0" or data.get("scope")!="CLOSE_ONLY_CURRENT_UNIVERSE" or data.get("as_of")!=expected_session:
            raise ValueError("schema, scope or trading date mismatch")
        stamp=local_time(data["generated_at"])
        if stamp>now or (now-stamp).total_seconds()>86400*4:
            raise ValueError("feedback time invalid or older than 4 days")
        if data.get("risk_overlay_authorized") is not False or data.get("trade_authorized") is not False:
            raise ValueError("unexpected permissions")
        rows=[r for r in data.get("latest",[]) if r.get("date")==expected_session and r.get("kind") in ("industry","concept")]
        if not rows: raise ValueError("no matching structure rows")
        result.update(status="CLOSE_RESEARCH_ONLY",note="板块指数样本结构；非实时/非全A广度；不改变仓位",rows=rows,generated_at=data["generated_at"])
    except Exception as exc:
        result.update(status="REJECTED",note=str(exc))
    return result


def evaluate(no_live=False):
    started = now_cn()
    report = {"engine_version": "2.4.1-experimental", "research_only": True,
              "started_at": started.isoformat(), "market_regime": "DATA_FREEZE",
              "market_position_cap_pct": None, "allow_new_position": False,
              "market_allows_new_risk": False, "data_quality": "UNVERIFIED",
              "sector_opportunity_score": None, "breadth_verified": False,
              "reasons": [], "index_features": {}}
    histories = {}
    cal = last = None
    try:
        if no_live:
            raise ValueError("offline run cannot verify current data")
        cal = xcals.get_calendar("XSHG")
        mode, day, last = session_context(started, cal)
        report.update(mode=mode, expected_completed_session=str(last.date()), local_date=str(day.date()))
        diagnostics = {}
        report["source_diagnostics"] = diagnostics
        enable_em = os.getenv("ASHARE_ENABLE_EASTMONEY", "0") == "1"
        report["eastmoney_enabled"] = enable_em
        def task(item):
            key, symbol = item
            t = time.monotonic()
            try:
                diagnostics[key] = {}
                d, q, monthly = fetch_index(key, symbol, mode, day, last, cal, diagnostics[key], enable_em, histories)
                v = index_features(d, q)
                v['monthly_macd'] = monthly
                v['daily_source'] = diagnostics[key]['daily_source']
                v['activity_kind'] = diagnostics[key]['activity_kind']
                v['minute_source'] = diagnostics[key].get('minute_source')
                return key, v, None, round(time.monotonic()-t, 3)
            except Exception as exc:
                return key, None, str(exc), round(time.monotonic()-t, 3)
        # BaoStock's connection is global; avoid concurrent login/query/logout.
        rows = [task(item) for item in SYMBOLS.items()]
        report["fetch_seconds"] = {key: elapsed for key, _, _, elapsed in rows}
        report["index_features"] = {key: v for key, v, _, _ in rows if v is not None}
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
        report.update(apply_position_limits(classify(f), f))
        state = report["market_regime"]
        report["data_quality"] = "INDEX_MINUTE_TIMESTAMP_CHECKED" if stamps else "EXPECTED_DAILY_SESSION_PRESENT"
        report["signal_status"] = "PROVISIONAL" if stamps else "DAILY_DATE_CHECKED"
        blocked = {"SYSTEMIC_SHOCK", "FAILED_PAUSE", "REBOUND_EXHAUSTION_WARNING",
                   "BEAR_BROAD_WEAKNESS", "PAUSE_UNRESOLVED", "BEAR_ROTATION_CANDIDATE", "EARLY_EXHAUSTION_WATCH", "BROAD_STRESS", "SOFT_EXHAUSTION_WATCH"}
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
    report["history_replay"] = []
    report["warning_validation"] = []
    if cal is not None and last is not None:
        try:
            history_rows = replay_history(histories, cal, last, count=120)
            report["history_replay"] = history_rows[-20:]
            report["warning_validation"] = compare_warning_models(history_rows)
            report["validation_history"] = history_rows
        except Exception as exc:
            report["history_replay_error"] = str(exc)
    report["replay_note"] = "Current-vintage daily reconstruction, no intraday or actual historical orders."
    published=now_cn()
    report["published_at"]=published.isoformat()
    if report["market_regime"]!="DATA_FREEZE":
        expired=bool(report.get("valid_until") and published>local_time(report["valid_until"]))
        changed=session_context(published,cal)!=(mode,day,last)
        if expired or changed:
            report["pre_expiry_state"]=report["market_regime"]
            report["pre_expiry_cap_pct"]=report["market_position_cap_pct"]
            report.update(market_regime="DATA_FREEZE",market_position_cap_pct=None,
                          allow_new_position=False,market_allows_new_risk=False,data_quality="UNVERIFIED",
                          signal_status="EXPIRED_BEFORE_PUBLICATION")
            report["reasons"].append("Current signal expired or session changed during historical replay; decision trace is diagnostic only. Rerun.")

    report["sector_structure_feedback"] = read_sector_feedback(report.get("expected_completed_session"),now_cn())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("\n=== Market Regime V2.4.1 (experimental; index-only risk ceiling) ===")
    write_structured_report(report)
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
        result = classify({k:fake(**kwargs) for k in SYMBOLS})
        assert result["market_regime"] == expected
        assert [t["state"] for t in result["decision_trace"] if t["selected"]] == [expected]
        assert next(t for t in result["decision_trace"] if t["condition_true"])["state"] == expected
    ff={k:fake() for k in SYMBOLS}
    ff["CSI1000"].update(change_pct=-4,change_atr=-1.1)
    ff["CSI300"].update(change_pct=-1,change_atr=-.7)
    assert classify(ff)["market_regime"]=="BROAD_STRESS"
    ff={k:fake() for k in SYMBOLS}
    for k in ("SSE","CSI300"):
        ff[k]["soft_exhaustion"]={"warning":True}
    assert classify(ff)["market_regime"]=="SOFT_EXHAUSTION_WATCH"
    assert classify(ff,legacy=True)["market_regime"]=="TREND_POSITIVE"
    attempts = []
    def fail():
        raise ValueError("provider unavailable")
    assert first_valid([("bad", fail), ("good", lambda: 42)], lambda x: x, attempts) == (42, "good")
    assert [a["status"] for a in attempts] == ["FAILED", "OK"]
    # Exercise actual setup computation with synthetic, completed bars.
    idx = pd.bdate_range("2024-01-01", periods=81)
    close = np.r_[np.linspace(95,100,66), np.linspace(100,110,12), [110.1,109.9,110.0]]
    frame = pd.DataFrame({"close":close,"open":close-.1,"high":close+.5,"low":close-.5,"amount":100.}, index=idx)
    quiet = frame.copy()
    quiet.loc[idx[-3:],"amount"] = 70.
    quiet.loc[idx[-3:],"high"] = quiet.loc[idx[-3:],"close"]+.2
    assert setup(quiet)["healthy"]
    assert not exhaustion_evidence(quiet)["warning"]
    heavy = frame.copy()
    heavy.loc[idx[-3:],"amount"] = 150.
    heavy.loc[idx[-3:],"high"] = heavy.loc[idx[-3:],"close"]+1.5
    assert setup(heavy)["distribution"]
    assert exhaustion_evidence(heavy)["warning"]
    assert index_features(quiet, {"price":105., "quote_at":"2024-06-03T10:00:00+08:00"})["prior_pause_break"]
    # Replay test: complete synthetic sessions, no use of later dates, same live rules.
    dates = pd.DatetimeIndex(cal.sessions_in_range(pd.Timestamp("2018-01-02"), pd.Timestamp("2024-06-03"))).tz_localize(None).normalize()
    c = np.linspace(100, 200, len(dates))
    hist = pd.DataFrame({"open":c,"high":c+1,"low":c-1,"close":c,"amount":100.}, index=dates)
    histories = {k:hist.copy() for k in SYMBOLS}
    rows = replay_history(histories, cal, dates[-1])
    assert len(rows)==20 and all(row["market_regime"]!="DATA_FREEZE" for row in rows), rows
    f = {k:index_features(validate_history(hist,cal,dates[-1]),None) for k in SYMBOLS}
    for v in f.values():
        v["monthly_macd"]=monthly_context(hist,None,dates[-1],dates[-1],cal)
    assert rows[-1]["market_position_cap_pct"]==apply_position_limits(classify(f),f)["market_position_cap_pct"]
    earlier=replay_history(histories,cal,dates[-2])[-1]
    for h in histories.values():
        h.loc[dates[-1],["open","high","low","close"]]=[1000,1001,999,1000]
    assert replay_history(histories,cal,dates[-2])[-1]==earlier
    assert rows[-1]["cap_change_pp"] is not None
    assert len(compare_warning_models(rows))==2
    assert all(x["有效观察日"]==15 for x in compare_warning_models(rows))
    tables=report_tables(dict(apply_position_limits(classify(f),f),index_features=f,history_replay=rows))
    assert any(title.startswith("11 ") and len(table)==20 for title,table in tables)
    assert "def replay_history(" in calculation_source()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"feedback.json"
        stamp=now_cn()
        payload={"schema_version":"4.0","scope":"CLOSE_ONLY_CURRENT_UNIVERSE","as_of":"2025-05-30",
                 "generated_at":stamp.isoformat(),"risk_overlay_authorized":False,"trade_authorized":False,
                 "latest":[{"date":"2025-05-30","kind":"industry","coverage":.9,"narrowing_watch":True}]}
        p.write_text(json.dumps(payload),encoding="utf-8")
        assert read_sector_feedback("2025-05-30",stamp,p)["status"]=="CLOSE_RESEARCH_ONLY"
        assert read_sector_feedback("2025-05-29",stamp,p)["status"]=="REJECTED"
        payload["trade_authorized"]=True
        p.write_text(json.dumps(payload),encoding="utf-8")
        assert read_sector_feedback("2025-05-30",stamp,p)["status"]=="REJECTED"
    print("Synthetic tests passed (not a backtest).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--show-rules", action="store_true", help="Print calculation rules without fetching data")
    p.add_argument("--show-rule-source", action="store_true", help="Print rules and actual calculation function source, no network")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--no-live", action="store_true")
    args = p.parse_args()
    if args.show_rules or args.show_rule_source:
        print_calculation_rules(source=args.show_rule_source)
    elif args.self_test:
        self_test()
    else:
        evaluate(args.no_live)
