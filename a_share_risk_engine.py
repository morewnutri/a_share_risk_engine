#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股多因子外部风险评分引擎
================================
用途：
1) 自动/半自动采集 A股、港股、美股、日韩、汇率、美债、信用利差、商品、融资余额等数据；
2) 同时考虑“绝对值 + 5日/20日变化速度 + 相对位置/共振”；
3) 输出 0-100 买入分、卖出分、数据置信度；
4) 对缺失/过期数据报警；
5) 输出透明的规则型决策树（DOT，可选渲染 PNG）；
6) 保存 A 股每日横截面快照，以便后续计算成交额 MA20、市场宽度历史。

重要：
- 这是研究/风控框架，不是自动交易指令。
- 阈值是“初始启发式参数”，应使用你自己的历史数据回测后校准。
- 默认不会因为单个指标达到某个绝对值就直接发出买卖信号。
"""

from __future__ import annotations

import argparse
from io import StringIO
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable, Set

import numpy as np
import pandas as pd
import requests

try:
    import yfinance as yf
except Exception:
    yf = None

try:
    import akshare as ak
except Exception:
    ak = None

try:
    import baostock as bs
except Exception:
    bs = None

try:
    import exchange_calendars as xcals
except Exception:
    xcals = None

DEFAULT_HISTORY_DAYS = 220
MACD_HISTORY_DAYS = 3650
STATE_DIR = Path("state")
OUTPUT_DIR = Path("output")
CACHE_DIR = STATE_DIR / "series_cache"
MANUAL_FILE = Path("manual_overrides.json")

YF_TICKER_CANDIDATES = {
    "SSE": ["000001.SS"],
    "CSI300": ["000300.SS"],
    "CSI1000": ["000852.SS"],
    "CHINEXT": ["399006.SZ"],
    "STAR50": ["000688.SS"],
    "HSI": ["^HSI"],
    "HSTECH": ["^HSTECH", "3033.HK", "3067.HK"],
    "A50": ["XIN9.SI", "2823.HK"],
    "VIX": ["^VIX"],
    "NASDAQ100": ["^NDX"],
    "SOX": ["^SOX"],
    "DXY": ["DX-Y.NYB"],
    "NIKKEI": ["^N225"],
    "KOSPI": ["^KS11"],
    "USDCNH": ["CNH=X"],
    "USDJPY": ["JPY=X"],
    "COPPER": ["HG=F"],
    "OIL": ["CL=F"],
    "IRON_ORE": ["TIO=F"],
}

AK_INDEX_SYMBOLS = {
    "SSE": "sh000001",
    "CSI300": "sh000300",
    "CSI1000": "sh000852",
    "CHINEXT": "sz399006",
    "STAR50": "sh000688",
}

BAOSTOCK_INDEX_SYMBOLS = {
    "SSE": "sh.000001",
    "CSI300": "sh.000300",
    "CSI1000": "sh.000852",
    "CHINEXT": "sz.399006",
    "STAR50": "sh.000688",
}

FRED_SERIES = {
    "US10Y": "DGS10",
    "US10Y_REAL": "DFII10",
    "US2Y": "DGS2",
    "HY_OAS": "BAMLH0A0HYM2",
    "FED_FUNDS": "DFF",
}

CRITICAL_KEYS = {
    "US10Y", "US10Y_REAL", "USDCNH", "VIX",
    "HSTECH", "CSI300", "A_BREADTH"
}

MAX_AGE_DAYS = {
    "market": 5,
    "fred": 10,
    "ak_macro": 15,
    "snapshot": 5,
    "manual": 7,
}

NETWORK_RETRIES = 3
NETWORK_BACKOFF_SEC = 1.0
DEFAULT_REQUEST_TIMEOUT = (5, 20)

INDEX_NAMES = {
    "SSE": "上证指数",
    "CSI300": "沪深300",
    "CSI1000": "中证1000",
    "CHINEXT": "创业板指",
    "STAR50": "科创50",
}

AK_INDEX_FALLBACK_SYMBOLS = {
    "SSE": "000001",
    "CSI300": "000300",
    "CSI1000": "000852",
    "CHINEXT": "399006",
    "STAR50": "000688",
}
MACD_INDEX_KEYS = tuple(INDEX_NAMES)
MONTHLY_MACD_FACTOR_WEIGHTS = {
    "SSE": 8.0,
    "CSI300": 4.0,
    "CSI1000": 2.0,
    "CHINEXT": 2.0,
    "STAR50": 2.0,
}
MONTHLY_MACD_SIGNAL_MAP = {
    "DEATH_CROSS_CONFIRMED": 1.00,
    "DEATH_CROSS_LIVE": 0.80,
    "BEARISH": 0.55,
    "BEARISH_RECOVERING": 0.20,
    "PRE_DEATH_CROSS_CRITICAL": 0.50,
    "PRE_DEATH_CROSS_WARNING": 0.30,
    "WATCH": 0.10,
    "SAFE": 0.00,
    "BULLISH": -0.20,
    "GOLDEN_CROSS_LIVE": -0.50,
    "GOLDEN_CROSS_CONFIRMED": -0.75,
}
MONTHLY_MACD_BEARISH_LEVELS = {
    "DEATH_CROSS_LIVE",
    "DEATH_CROSS_CONFIRMED",
    "BEARISH",
    "BEARISH_RECOVERING",
}
FEATURE_FRESHNESS_DEPENDENCIES = {
    "US10Y_20D_BP": ["US10Y"],
    "DXY_5D": ["DXY"],
    "USDCNH_5D": ["USDCNH"],
    "US10Y_REAL": ["US10Y_REAL"],
    "VIX": ["VIX"],
    "HSTECH_1D": ["HSTECH"],
    "SOX_1D": ["SOX"],
    "USDJPY_5D": ["USDJPY"],
    "NIKKEI_5D": ["NIKKEI"],
    "A_BREADTH": ["A_BREADTH"],
    "A_TURNOVER_MA20_RATIO": ["A_TURNOVER_HIST"],
    "HSTECH_5D": ["HSTECH"],
    "CSI300_5D": ["CSI300"],
}
A_SHARE_CALENDAR_KEYS = {
    "SSE", "CSI300", "CSI1000", "CHINEXT", "STAR50",
    "A_BREADTH", "A_DECLINERS", "A_STRONG3", "A_WEAK3",
    "A_LIMIT_DOWN_APPROX", "A_LIMIT_DOWN_RATIO", "A_TURNOVER",
    "A_BREADTH_HIST", "A_TURNOVER_HIST", "MARGIN_BALANCE",
    "CSI300_INDEX_AMOUNT", "CSI1000_INDEX_AMOUNT",
    "CHINEXT_INDEX_AMOUNT", "STAR50_INDEX_AMOUNT",
}
_XSHG_CALENDAR = None


def get_xshg_calendar():
    """Return the exchange calendar lazily; callers retain a weekday fallback."""
    global _XSHG_CALENDAR
    if _XSHG_CALENDAR is None and xcals is not None:
        try:
            _XSHG_CALENDAR = xcals.get_calendar("XSHG")
        except Exception:
            return None
    return _XSHG_CALENDAR

@dataclass
class DataSeries:
    key: str
    values: pd.Series
    source: str
    last_date: Optional[pd.Timestamp] = None
    note: str = ""

@dataclass
class FactorResult:
    name: str
    group: str
    weight: float
    signal: Optional[float]   # -1=偏多, +1=偏空
    value: Optional[float]
    detail: str
    source: str
    missing: bool = False
    stale: bool = False

    @property
    def contribution(self) -> Optional[float]:
        if self.signal is None or self.missing or self.stale:
            return None
        return self.weight * self.signal

@dataclass
class MonthlyMACDAlert:
    index_key: str
    index_name: str
    as_of: Optional[str]
    source: str
    level: str
    action: str
    is_live_month: bool
    close: Optional[float]
    dif: Optional[float]
    dea: Optional[float]
    gap: Optional[float]
    previous_completed_gap: Optional[float]
    gap_daily_slope: Optional[float]
    estimated_trading_days_to_cross: Optional[float]
    cross_price: Optional[float]
    distance_to_cross_pct: Optional[float]
    reason: str

@dataclass
class EngineResult:
    timestamp: str
    buy_score: float
    sell_score: float
    confidence: float
    action: str
    risk_level: str
    resonance_adjustment: float
    missing_critical: List[str]
    stale_critical: List[str]
    stale_keys: List[str]
    warnings: List[str]
    factors: List[FactorResult]
    monthly_macd_alerts: List[MonthlyMACDAlert]
    decision_path: List[str]

def clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))

def latest(s: Optional[pd.Series]) -> Optional[float]:
    if s is None or len(s.dropna()) == 0:
        return None
    return float(s.dropna().iloc[-1])

def pct_change_n(s: Optional[pd.Series], n: int) -> Optional[float]:
    if s is None:
        return None
    s = s.dropna()
    if len(s) <= n:
        return None
    old, new = float(s.iloc[-1-n]), float(s.iloc[-1])
    if old == 0:
        return None
    return (new / old - 1.0) * 100.0

def bp_change_n(s: Optional[pd.Series], n: int) -> Optional[float]:
    if s is None:
        return None
    s = s.dropna()
    if len(s) <= n:
        return None
    return (float(s.iloc[-1]) - float(s.iloc[-1-n])) * 100.0

def zscore_last(s: Optional[pd.Series], window: int = 60) -> Optional[float]:
    if s is None:
        return None
    s = s.dropna().tail(window)
    if len(s) < max(15, window // 3):
        return None
    std = float(s.std(ddof=0))
    if std == 0 or math.isnan(std):
        return 0.0
    return float((s.iloc[-1] - s.mean()) / std)

def linear_slope_per_day(s: Optional[pd.Series], window: int = 20) -> Optional[float]:
    if s is None:
        return None
    s = s.dropna().tail(window)
    if len(s) < max(8, window // 2):
        return None
    y = s.astype(float).values
    x = np.arange(len(y), dtype=float)
    return float(np.polyfit(x, y, 1)[0])

def previous_window_mean_ratio(s: Optional[pd.Series], window: int = 20) -> Optional[float]:
    if s is None:
        return None
    s = s.dropna().astype(float)
    if len(s) <= window:
        return None
    prev = s.iloc[-1-window:-1]
    if len(prev) < window:
        return None
    base = float(prev.mean())
    if base <= 0 or math.isnan(base):
        return None
    return float(s.iloc[-1] / base)

def freshness_filtered_features(features: Dict[str, Optional[float]],
                                stale_keys: Set[str]) -> Dict[str, Optional[float]]:
    filtered = dict(features)
    for feature_key, source_keys in FEATURE_FRESHNESS_DEPENDENCIES.items():
        if any(source_key in stale_keys for source_key in source_keys):
            filtered[feature_key] = None
    return filtered

def piecewise_risk(x: float, points: List[Tuple[float, float]]) -> float:
    points = sorted(points)
    if x <= points[0][0]:
        return clip(points[0][1])
    if x >= points[-1][0]:
        return clip(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        if x0 <= x <= x1:
            t = (x - x0) / (x1 - x0)
            return clip(y0 + t * (y1 - y0))
    return 0.0

def trend_risk_from_return(ret: Optional[float],
                           bullish_at: float,
                           bearish_at: float) -> Optional[float]:
    if ret is None:
        return None
    if bearish_at == bullish_at:
        return 0.0
    x = (ret - bullish_at) / (bearish_at - bullish_at)
    return clip(2.0 * x - 1.0)

class DataHub:
    def __init__(self, history_days: int = DEFAULT_HISTORY_DAYS):
        self.history_days = history_days
        self.series: Dict[str, DataSeries] = {}
        self.warnings: List[str] = []
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _normalise_series(s: pd.Series) -> pd.Series:
        s = pd.Series(s).copy()
        try:
            idx = pd.to_datetime(s.index, errors="coerce")
            if isinstance(idx, pd.DatetimeIndex) and idx.tz is not None:
                idx = idx.tz_localize(None)
            if isinstance(idx, pd.DatetimeIndex):
                valid = ~idx.isna()
                s = s.loc[valid]
                s.index = idx[valid]
                s = s[~s.index.duplicated(keep="last")].sort_index()
        except Exception:
            pass
        return pd.to_numeric(s, errors="coerce").dropna()

    @staticmethod
    def _normalise_timestamp(ts: pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(ts)
        if ts.tzinfo is not None:
            ts = ts.tz_localize(None)
        return ts

    def add(self, key: str, s: pd.Series, source: str, note: str = "",
            merge: bool = False, prefer_new: bool = True,
            persist: bool = True) -> None:
        if s is None:
            return
        s = self._normalise_series(s)
        if len(s) == 0:
            return
        if merge and key in self.series:
            old = self.series[key].values
            if prefer_new:
                s = s.combine_first(old).sort_index()
                combined_source = f"{source} | fallback:{self.series[key].source}"
            else:
                s = old.combine_first(s).sort_index()
                combined_source = f"{self.series[key].source} | fallback:{source}"
            source = combined_source
        last_date = s.index[-1] if isinstance(s.index, pd.DatetimeIndex) else None
        self.series[key] = DataSeries(key, s, source, last_date, note)
        if persist and isinstance(s.index, pd.DatetimeIndex):
            self._save_series_cache(key, s, source)

    def _cache_path(self, key: str) -> Path:
        safe_key = "".join(c for c in key if c.isalnum() or c in "_-")
        return CACHE_DIR / f"{safe_key}.csv"

    def _save_series_cache(self, key: str, s: pd.Series, source: str) -> None:
        """Persist successful observations so a temporary provider outage is not data loss."""
        try:
            path = self._cache_path(key)
            cached = pd.DataFrame({"date": s.index, "value": s.values})
            cached["source"] = source
            cached.to_csv(path, index=False, encoding="utf-8-sig")
        except Exception as e:
            self.warnings.append(f"缓存写入失败 {key}: {e}")

    def load_series_cache(self) -> None:
        if not CACHE_DIR.exists():
            return
        loaded = 0
        for path in CACHE_DIR.glob("*.csv"):
            try:
                df = pd.read_csv(path)
                if not {"date", "value"}.issubset(df.columns):
                    continue
                origin = str(df["source"].dropna().iloc[-1]) if "source" in df and not df["source"].dropna().empty else "unknown"
                primary_origin = origin.split("|", 1)[0].strip()
                if primary_origin.startswith("local-cache:"):
                    primary_origin = primary_origin[len("local-cache:"):]
                self.add(
                    path.stem,
                    pd.Series(pd.to_numeric(df["value"], errors="coerce").values,
                              index=pd.to_datetime(df["date"], errors="coerce")),
                    f"local-cache:{primary_origin}",
                    note=f"cached source: {origin}",
                    persist=False,
                )
                loaded += 1
            except Exception as e:
                self.warnings.append(f"缓存读取失败 {path.name}: {e}")
        if loaded:
            self.warnings.append(f"已加载 {loaded} 个本地序列缓存；实时数据会覆盖同日缓存。")

    def get(self, key: str) -> Optional[pd.Series]:
        obj = self.series.get(key)
        return obj.values if obj else None

    def source(self, key: str) -> str:
        return self.series[key].source if key in self.series else "MISSING"

    def _is_transient_error(self, e: Exception) -> bool:
        msg = str(e).lower()
        transient_tokens = [
            "timed out", "timeout", "remote end closed", "remotedisconnected",
            "connection aborted", "connection reset", "temporarily unavailable",
            "429", "503", "504", "502", "too many requests"
        ]
        return any(x in msg for x in transient_tokens)

    def _call_with_retry(self, label: str, fn: Callable[[], Any], retries: int = NETWORK_RETRIES) -> Any:
        if retries < 1:
            retries = 1
        last_error = None
        for i in range(retries):
            try:
                return fn()
            except Exception as e:
                last_error = e
                if i >= retries - 1 or not self._is_transient_error(e):
                    break
                time.sleep(NETWORK_BACKOFF_SEC * (i + 1))
        self.warnings.append(f"{label} 获取失败: {last_error}")
        return None

    @staticmethod
    def _max_age_for_source(src: str) -> int:
        src = src.lower()
        if "fred" in src:
            return MAX_AGE_DAYS["fred"]
        if "manual" in src:
            return MAX_AGE_DAYS["manual"]
        if "snapshot" in src:
            return MAX_AGE_DAYS["snapshot"]
        if "akshare" in src and ("macro" in src or "bond" in src):
            return MAX_AGE_DAYS["ak_macro"]
        return MAX_AGE_DAYS["market"]

    @classmethod
    def _age_days(cls, last_date: pd.Timestamp, source: str,
                  now: Optional[pd.Timestamp] = None,
                  key: Optional[str] = None) -> int:
        now = pd.Timestamp.now().normalize() if now is None else pd.Timestamp(now).normalize()
        last = cls._normalise_timestamp(last_date).normalize()
        if last > now:
            return 0
        source = source.lower()
        if "akshare" in source and ("macro" in source or "bond" in source):
            return int((now - last).days)
        uses_a_share_calendar = (
            key in A_SHARE_CALENDAR_KEYS
            or "local snapshot" in source
            or "baostock" in source
            or "akshare:stock_zh" in source
            or "akshare:index_zh_a" in source
            or "sse+sz margin" in source
        )
        if uses_a_share_calendar:
            calendar = get_xshg_calendar()
            if calendar is not None:
                try:
                    sessions = calendar.sessions_in_range(
                        last + pd.Timedelta(days=1),
                        cls._normalise_timestamp(now),
                    )
                    return len(sessions)
                except Exception:
                    pass
        return max(len(pd.bdate_range(last, now)) - 1, 0)

    @classmethod
    def _a_share_session_context(
        cls, now_shanghai: Optional[pd.Timestamp] = None
    ) -> Tuple[pd.Timestamp, bool]:
        """Resolve the applicable XSHG session and whether turnover is final."""
        if now_shanghai is None:
            now_shanghai = pd.Timestamp.now(tz="Asia/Shanghai")
        else:
            now_shanghai = pd.Timestamp(now_shanghai)
            if now_shanghai.tzinfo is None:
                now_shanghai = now_shanghai.tz_localize("Asia/Shanghai")
            else:
                now_shanghai = now_shanghai.tz_convert("Asia/Shanghai")

        calendar_date = now_shanghai.tz_localize(None).normalize()
        calendar = get_xshg_calendar()
        if calendar is not None:
            try:
                is_session = bool(calendar.is_session(calendar_date))
                session_date = (
                    calendar_date
                    if is_session
                    else cls._normalise_timestamp(
                        calendar.date_to_session(calendar_date, direction="previous")
                    ).normalize()
                )
                close_reached = (now_shanghai.hour, now_shanghai.minute) >= (15, 0)
                return session_date, bool(is_session and close_reached)
            except Exception:
                pass

        session_date = calendar_date
        if session_date.weekday() >= 5:
            session_date = (session_date - pd.offsets.BDay(1)).normalize()
        close_reached = (now_shanghai.hour, now_shanghai.minute) >= (15, 0)
        return session_date, bool(session_date == calendar_date and close_reached)

    def get_stale_keys(self) -> Set[str]:
        out = set()
        now = pd.Timestamp.now().normalize()
        for key, ds in self.series.items():
            if ds.last_date is None:
                continue
            age = self._age_days(ds.last_date, ds.source, now=now, key=key)
            if age > self._max_age_for_source(ds.source):
                out.add(key)
        return out

    def fetch_yfinance(self) -> None:
        if yf is None:
            self.warnings.append("未安装 yfinance：海外指数/汇率/商品等自动行情将缺失。")
            return
        end = datetime.now().date() + timedelta(days=1)
        for key, tickers in YF_TICKER_CANDIDATES.items():
            lookback = max(self.history_days * 2, MACD_HISTORY_DAYS) if key in MACD_INDEX_KEYS else self.history_days * 2
            start = end - timedelta(days=lookback)
            ok = False
            for ticker in tickers:
                df = self._call_with_retry(
                    f"yfinance {key}({ticker})",
                    lambda t=ticker: yf.download(
                        t,
                        start=start.isoformat(),
                        end=end.isoformat(),
                        auto_adjust=False,
                        progress=False,
                        threads=False,
                    ),
                )
                if df is None or df.empty:
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    close = df["Close"] if "Close" in df.columns.get_level_values(0) else df.iloc[:, 0]
                    if isinstance(close, pd.DataFrame):
                        close = close.iloc[:, 0]
                else:
                    close = df["Close"] if "Close" in df.columns else df.iloc[:, 0]
                self.add(key, close, f"Yahoo Finance via yfinance ({ticker})", merge=True)
                ok = True
                if len(tickers) > 1 and ticker != tickers[0]:
                    self.warnings.append(f"yfinance 主ticker不可用，{key} 已回退到 {ticker}")
                break
            if not ok:
                self.warnings.append(f"yfinance 无数据: {key} ({', '.join(tickers)})")

    def fetch_fred(self) -> None:
        api_key = os.getenv("FRED_API_KEY", "").strip()
        start = (datetime.now().date() - timedelta(days=self.history_days * 2)).isoformat()
        api_url = "https://api.stlouisfed.org/fred/series/observations"
        csv_url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
        if not api_key:
            self.warnings.append(
                "未设置 FRED_API_KEY：已自动改用 FRED 官方公开 CSV；"
                "如公开端点受限，再配置 API Key。"
            )
        for key, sid in FRED_SERIES.items():
            if api_key:
                params = {
                    "series_id": sid,
                    "api_key": api_key,
                    "file_type": "json",
                    "observation_start": start,
                    "sort_order": "asc",
                }
                url = api_url
            else:
                params = {"id": sid, "cosd": start}
                url = csv_url
            r = self._call_with_retry(
                f"FRED:{sid}",
                lambda url=url, params=params: requests.get(
                    url, params=params, timeout=DEFAULT_REQUEST_TIMEOUT
                ),
            )
            if r is None:
                continue
            try:
                r.raise_for_status()
                if api_key:
                    obs = r.json().get("observations", [])
                    rows = [(x["date"], float(x["value"])) for x in obs if x.get("value") not in (None, ".")]
                    source = f"FRED API:{sid}"
                else:
                    df = pd.read_csv(StringIO(r.text))
                    date_col = self._find_col(df, ["observation_date", "date"])
                    value_col = self._find_col(df, [sid])
                    if not date_col or not value_col:
                        raise ValueError(f"FRED CSV 字段异常: {list(df.columns)}")
                    values = pd.to_numeric(df[value_col], errors="coerce")
                    valid = values.notna()
                    rows = list(zip(df.loc[valid, date_col].astype(str), values.loc[valid].astype(float)))
                    source = f"FRED public CSV:{sid}"
                if rows:
                    self.add(
                        key,
                        pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows])),
                        source,
                        merge=True,
                    )
                else:
                    self.warnings.append(f"FRED 无有效数据: {sid}")
            except Exception as e:
                self.warnings.append(f"FRED 获取失败 {sid}: {e}")

    def fetch_ak_bond_yields(self) -> None:
        if ak is None:
            self.warnings.append("未安装 AKShare：A股横截面、融资余额、中国10Y、BOJ等数据将缺失。")
            return
        start = (datetime.now().date() - timedelta(days=self.history_days * 2)).strftime("%Y%m%d")
        df = self._call_with_retry(
            "AKShare bond_zh_us_rate",
            lambda: ak.bond_zh_us_rate(start_date=start),
        )
        if df is None or df.empty:
            return
        try:
            date_col = self._find_col(df, ["日期", "date"])
            if not date_col:
                self.warnings.append("bond_zh_us_rate 找不到日期列。")
                return
            idx = pd.to_datetime(df[date_col], errors="coerce")
            cn10 = self._find_col(df, ["中国国债收益率10年", "中国10年", "中国国债10年"])
            us10 = self._find_col(df, ["美国国债收益率10年", "美国10年", "美国国债10年"])
            if cn10:
                self.add("CN10Y", pd.Series(pd.to_numeric(df[cn10], errors="coerce").values, index=idx),
                         "AKShare:bond_zh_us_rate", merge=True)
            if us10:
                self.add("US10Y", pd.Series(pd.to_numeric(df[us10], errors="coerce").values, index=idx),
                         "AKShare:bond_zh_us_rate (fallback)", merge=True, prefer_new=False)
        except Exception as e:
            self.warnings.append(f"AKShare 中美国债收益率获取失败: {e}")

    def fetch_a_index_history(self) -> None:
        """Fetch and merge A-share indices from AKShare and Baostock.

        AKShare remains the preferred source. Baostock is queried independently and
        fills missing dates instead of being used only after a total AKShare failure.
        This prevents a partially truncated primary response from looking healthy.
        """
        if ak is None and bs is None:
            self.warnings.append("未安装 AKShare 和 baostock：A股指数历史将只使用本地缓存/Yahoo。")
            return
        bs_login_ok = False
        if bs is not None:
            try:
                lg = bs.login()
                if getattr(lg, "error_code", "1") == "0":
                    bs_login_ok = True
                else:
                    self.warnings.append(f"baostock 登录失败: {getattr(lg, 'error_msg', 'unknown')}")
            except Exception as e:
                self.warnings.append(f"baostock 登录失败: {e}")

        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=max(self.history_days * 2, MACD_HISTORY_DAYS))

        def ingest(key: str, df: pd.DataFrame, source: str,
                   prefer_new: bool = True) -> bool:
            if df is None or df.empty:
                return False
            date_col = self._find_col(df, ["date", "日期"])
            close_col = self._find_col(df, ["close", "收盘"])
            amount_col = self._find_col(df, ["amount", "成交额"])
            volume_col = self._find_col(df, ["volume", "成交量"])
            if not date_col or not close_col:
                self.warnings.append(f"A股指数历史字段不完整: {key}, 来源={source}")
                return False
            idx = pd.to_datetime(df[date_col], errors="coerce")
            self.add(key,
                     pd.Series(pd.to_numeric(df[close_col], errors="coerce").values, index=idx),
                     source, merge=True, prefer_new=prefer_new)
            if amount_col:
                self.add(key + "_INDEX_AMOUNT",
                         pd.Series(pd.to_numeric(df[amount_col], errors="coerce").values, index=idx),
                         source, merge=True, prefer_new=prefer_new)
            if volume_col:
                self.add(key + "_INDEX_VOLUME",
                         pd.Series(pd.to_numeric(df[volume_col], errors="coerce").values, index=idx),
                         source, merge=True, prefer_new=prefer_new)
            return True

        for key, symbol in AK_INDEX_SYMBOLS.items():
            success = key in self.series and len(self.series[key].values) > 0
            if ak is not None:
                df = self._call_with_retry(
                    f"AKShare stock_zh_index_daily_em {key}({symbol})",
                    lambda sym=symbol: ak.stock_zh_index_daily_em(symbol=sym),
                )
                success = ingest(
                    key, df, f"AKShare:stock_zh_index_daily_em({symbol})", prefer_new=True
                ) or success
                if (df is None or df.empty) and hasattr(ak, "index_zh_a_hist"):
                    plain = AK_INDEX_FALLBACK_SYMBOLS[key]
                    df2 = self._call_with_retry(
                        f"AKShare index_zh_a_hist {key}({plain})",
                        lambda sym=plain: ak.index_zh_a_hist(
                            symbol=sym,
                            period="daily",
                            start_date=start_date.strftime("%Y%m%d"),
                            end_date=end_date.strftime("%Y%m%d"),
                        ),
                    )
                    success = ingest(
                        key, df2, f"AKShare:index_zh_a_hist({plain})", prefer_new=True
                    ) or success

            if bs_login_ok and key in BAOSTOCK_INDEX_SYMBOLS:
                code = BAOSTOCK_INDEX_SYMBOLS[key]
                rs = self._call_with_retry(
                    f"baostock {key}({code})",
                    lambda c=code: bs.query_history_k_data_plus(
                        c,
                        "date,close,volume,amount",
                        start_date=start_date.isoformat(),
                        end_date=end_date.isoformat(),
                        frequency="d",
                        adjustflag="3",
                    ),
                )
                if rs is not None and getattr(rs, "error_code", "1") == "0":
                    rows = []
                    while rs.next():
                        rows.append(rs.get_row_data())
                    if rows:
                        dfb = pd.DataFrame(rows, columns=["date", "close", "volume", "amount"])
                        success = ingest(
                            key, dfb,
                            f"baostock:query_history_k_data_plus({code})",
                            prefer_new=False,
                        ) or success
            if not success:
                self.warnings.append(f"A股指数历史仍缺失: {key}")
        if bs_login_ok:
            try:
                bs.logout()
            except Exception:
                pass

    def fetch_a_share_snapshot(self) -> None:
        if ak is None:
            return
        try:
            source = None
            df = self._call_with_retry("AKShare stock_zh_a_spot_em", lambda: ak.stock_zh_a_spot_em())
            if df is not None and not df.empty:
                source = "AKShare:stock_zh_a_spot_em"
            elif hasattr(ak, "stock_zh_a_spot"):
                df = self._call_with_retry("AKShare stock_zh_a_spot", lambda: ak.stock_zh_a_spot())
                if df is not None and not df.empty:
                    source = "AKShare:stock_zh_a_spot"
            if df is None or df.empty:
                self.warnings.append("A股实时横截面为空。")
                return

            pct_col = self._find_col(df, ["涨跌幅"])
            amount_col = self._find_col(df, ["成交额"])
            if not pct_col:
                self.warnings.append("A股横截面缺少涨跌幅列，无法计算市场宽度。")
                return

            pct = pd.to_numeric(df[pct_col], errors="coerce").dropna()
            n = len(pct)
            if n == 0:
                return

            adv = float((pct > 0).sum() / n)
            dec = float((pct < 0).sum() / n)
            strong = float((pct >= 3).sum() / n)
            weak = float((pct <= -3).sum() / n)
            approx_limit_down = int((pct <= -9.5).sum())
            approx_limit_down_ratio = float(approx_limit_down / n)

            total_amount = np.nan
            if amount_col:
                total_amount = pd.to_numeric(df[amount_col], errors="coerce").sum(min_count=1)

            now, turnover_ready_for_history = self._a_share_session_context()
            src = source or "AKShare:stock_zh_a_spot_em"
            self.add("A_BREADTH", pd.Series([adv], index=[now]), src, merge=True)
            self.add("A_DECLINERS", pd.Series([dec], index=[now]), src, merge=True)
            self.add("A_STRONG3", pd.Series([strong], index=[now]), src, merge=True)
            self.add("A_WEAK3", pd.Series([weak], index=[now]), src, merge=True)
            self.add("A_LIMIT_DOWN_APPROX", pd.Series([approx_limit_down], index=[now]), src, merge=True)
            self.add("A_LIMIT_DOWN_RATIO", pd.Series([approx_limit_down_ratio], index=[now]), src, merge=True)
            if pd.notna(total_amount):
                self.add("A_TURNOVER", pd.Series([float(total_amount)], index=[now]), src, merge=True)
            if pd.notna(total_amount) and not turnover_ready_for_history:
                self.warnings.append("A股成交额为盘中快照，已跳过写入历史以避免污染日度成交额序列。")

            snapshot_row = {
                "date": now.strftime("%Y-%m-%d"),
                "breadth": adv,
                "decliners": dec,
                "strong3": strong,
                "weak3": weak,
                "limit_down_approx": approx_limit_down,
                "limit_down_ratio": approx_limit_down_ratio,
            }
            if pd.notna(total_amount) and turnover_ready_for_history:
                snapshot_row["turnover"] = float(total_amount)
            self._save_snapshot(snapshot_row)

            hist = self._load_snapshot_history()
            if not hist.empty:
                hist.index = pd.to_datetime(hist["date"])
                if "breadth" in hist:
                    self.add("A_BREADTH_HIST", hist["breadth"], "local snapshot history", merge=True)
                if "turnover" in hist:
                    self.add("A_TURNOVER_HIST", hist["turnover"], "local snapshot history", merge=True)
        except Exception as e:
            self.warnings.append(f"A股横截面获取失败: {e}")

    def fetch_margin(self) -> None:
        if ak is None:
            return

        series_map: Dict[str, pd.Series] = {}
        try:
            end = datetime.now().date()
            start = end - timedelta(days=max(90, self.history_days))
            df = ak.stock_margin_sse(
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d")
            )
            if df is not None and not df.empty:
                date_col = self._find_col(df, ["信用交易日期", "日期"])
                bal_col = self._find_col(df, ["融资余额"])
                if date_col and bal_col:
                    s = pd.Series(
                        pd.to_numeric(df[bal_col], errors="coerce").values,
                        index=pd.to_datetime(df[date_col], errors="coerce"),
                    ).dropna()
                    series_map["SH"] = s.rename("SH")
        except Exception as e:
            self.warnings.append(f"上交所融资余额获取失败: {e}")

        try:
            if hasattr(ak, "macro_china_market_margin_sz"):
                df = ak.macro_china_market_margin_sz()
                if df is not None and not df.empty:
                    date_col = self._find_col(df, ["日期", "date"])
                    bal_col = self._find_col(df, ["融资余额"])
                    if date_col and bal_col:
                        s = pd.Series(
                            pd.to_numeric(df[bal_col], errors="coerce").values,
                            index=pd.to_datetime(df[date_col], errors="coerce"),
                        ).dropna()
                        series_map["SZ"] = s.rename("SZ")
        except Exception as e:
            self.warnings.append(f"深市融资余额获取失败: {e}")

        if {"SH", "SZ"}.issubset(series_map):
            merged = pd.concat(
                [series_map["SH"], series_map["SZ"]],
                axis=1,
                join="inner",
            ).dropna().sort_index()
            if merged.empty:
                self.warnings.append("沪深融资余额没有共同交易日；未合成 MARGIN_BALANCE 总量。")
            else:
                merged["TOTAL"] = merged["SH"] + merged["SZ"]
                self.add("MARGIN_BALANCE", merged["TOTAL"], "AKShare:SSE+SZ margin", merge=True)
        elif series_map:
            legs = "+".join(sorted(series_map))
            self.warnings.append(f"融资余额仅获取到 {legs} 单边数据；未合成 MARGIN_BALANCE 总量。")

    def fetch_boj_policy(self) -> None:
        if ak is None:
            return
        try:
            if not hasattr(ak, "macro_bank_japan_interest_rate"):
                return
            df = ak.macro_bank_japan_interest_rate()
            if df is None or df.empty:
                return
            date_col = self._find_col(df, ["日期", "date"])
            val_col = self._find_col(df, ["今值", "实际值", "利率"])
            if date_col and val_col:
                idx = pd.to_datetime(df[date_col], errors="coerce")
                vals = df[val_col].astype(str).str.replace("%", "", regex=False).replace({"--": np.nan})
                self.add("BOJ_RATE",
                         pd.Series(pd.to_numeric(vals, errors="coerce").values, index=idx).dropna(),
                         "AKShare:macro_bank_japan_interest_rate", merge=True)
        except Exception as e:
            self.warnings.append(f"日本央行利率获取失败: {e}")

    def load_manual_overrides(self, path: Path = MANUAL_FILE) -> None:
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            self.warnings.append(f"manual_overrides.json 解析失败: {e}")
            return

        now = pd.Timestamp.now().normalize()
        for key, obj in data.items():
            try:
                if obj is None:
                    continue
                if isinstance(obj, (int, float)):
                    self.add(key, pd.Series([float(obj)], index=[now]), "manual", merge=True)
                elif isinstance(obj, dict) and "value" in obj:
                    if obj.get("value") is None:
                        continue
                    date = pd.to_datetime(obj.get("date", now))
                    self.add(key, pd.Series([float(obj["value"])], index=[date]), "manual", merge=True)
                elif isinstance(obj, list):
                    idx, vals = [], []
                    for row in obj:
                        if row.get("value") is None:
                            continue
                        idx.append(pd.to_datetime(row["date"]))
                        vals.append(float(row["value"]))
                    if vals:
                        self.add(key, pd.Series(vals, index=idx), "manual", merge=True)
            except Exception as e:
                self.warnings.append(f"手工覆盖 {key} 读取失败: {e}")

    @staticmethod
    def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        cols = [str(c) for c in df.columns]
        for cand in candidates:
            for c in cols:
                if cand.lower() == c.lower():
                    return c
        for cand in candidates:
            for c in cols:
                if cand.lower() in c.lower():
                    return c
        return None

    def _save_snapshot(self, row: Dict[str, Any]) -> None:
        path = STATE_DIR / "a_market_snapshot.csv"
        new = pd.DataFrame([row])
        if path.exists():
            old = pd.read_csv(path)
            # Intraday rows deliberately omit turnover.  When a finalized row
            # for the same session already exists, retain its closing value
            # while refreshing breadth fields instead of replacing it with NaN.
            if "date" in old.columns and "date" in new.columns:
                same_date = old["date"].astype(str) == str(new.iloc[0]["date"])
                if same_date.any():
                    previous = old.loc[same_date].iloc[-1].to_dict()
                    current = {
                        key: value for key, value in row.items()
                        if not pd.isna(value)
                    }
                    new = pd.DataFrame([{**previous, **current}])
            all_df = pd.concat([old, new], ignore_index=True)
            all_df = all_df.drop_duplicates(subset=["date"], keep="last").sort_values("date")
        else:
            all_df = new
        all_df.to_csv(path, index=False, encoding="utf-8-sig")

    def _load_snapshot_history(self) -> pd.DataFrame:
        path = STATE_DIR / "a_market_snapshot.csv"
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()

    def data_quality_warnings(self) -> List[str]:
        out = []
        now = pd.Timestamp.now().normalize()
        for key, ds in self.series.items():
            if ds.last_date is None:
                continue
            last = self._normalise_timestamp(ds.last_date)
            age = self._age_days(last, ds.source, now=now, key=key)
            max_age = self._max_age_for_source(ds.source)
            if age > max_age:
                out.append(f"数据可能过期: {key} 最后日期={last.date()}, 已滞后 {age} 天, 来源={ds.source}")
        return out

def _monthly_macd_frame(daily_close: pd.Series) -> pd.DataFrame:
    """Return standard 12/26/9 MACD from month-end closes.

    The last row intentionally uses the latest daily close of the current month,
    so the engine sees an intramonth crossover instead of waiting for month-end.
    """
    s = DataHub._normalise_series(daily_close)
    if not isinstance(s.index, pd.DatetimeIndex) or s.empty:
        return pd.DataFrame(columns=["close", "dif", "dea", "gap", "histogram"])
    periods = s.index.to_period("M")
    monthly = s.groupby(periods).last().astype(float)
    monthly.index = monthly.index.to_timestamp(how="end").normalize()
    dif = monthly.ewm(span=12, adjust=False).mean() - monthly.ewm(span=26, adjust=False).mean()
    dea = dif.ewm(span=9, adjust=False).mean()
    gap = dif - dea
    return pd.DataFrame({
        "close": monthly,
        "dif": dif,
        "dea": dea,
        "gap": gap,
        "histogram": 2.0 * gap,
    })

def _macd_gap_for_candidate(completed_months: pd.Series, candidate_close: float) -> float:
    candidate_date = (
        completed_months.index[-1] + pd.offsets.MonthEnd(1)
        if len(completed_months) else pd.Timestamp.now().normalize()
    )
    candidate = pd.concat([
        completed_months.astype(float),
        pd.Series([float(candidate_close)], index=[candidate_date]),
    ])
    return float(_monthly_macd_frame(candidate)["gap"].iloc[-1])

def evaluate_monthly_macd(index_key: str, daily_close: Optional[pd.Series],
                          source: str = "MISSING",
                          now: Optional[pd.Timestamp] = None) -> MonthlyMACDAlert:
    name = INDEX_NAMES.get(index_key, index_key)
    now = pd.Timestamp.now().normalize() if now is None else pd.Timestamp(now).normalize()
    if daily_close is None:
        return MonthlyMACDAlert(index_key, name, None, source, "MISSING", "NO_SIGNAL", False,
                                None, None, None, None, None, None, None, None, None,
                                "指数日线缺失，无法计算月线MACD。")

    daily = DataHub._normalise_series(daily_close)
    frame = _monthly_macd_frame(daily)
    if len(frame) < 35:
        as_of = daily.index[-1].date().isoformat() if len(daily) else None
        return MonthlyMACDAlert(index_key, name, as_of, source, "INSUFFICIENT_HISTORY", "NO_SIGNAL", False,
                                latest(daily), None, None, None, None, None, None, None, None,
                                f"月线样本仅 {len(frame)} 个月，至少需要35个月。")

    as_of_ts = DataHub._normalise_timestamp(daily.index[-1])
    is_live = as_of_ts.to_period("M") == now.to_period("M")
    row = frame.iloc[-1]
    gap = float(row["gap"])
    previous_gap = float(frame["gap"].iloc[-2])

    # Track how the live monthly MACD gap moves after each daily close.
    live_gap_points: List[float] = []
    if is_live:
        current_period = as_of_ts.to_period("M")
        for d in daily[daily.index.to_period("M") == current_period].tail(10).index:
            partial = _monthly_macd_frame(daily.loc[:d])
            if not partial.empty:
                live_gap_points.append(float(partial["gap"].iloc[-1]))
    slope = None
    days_to_cross = None
    if len(live_gap_points) >= 3:
        slope = float(np.polyfit(np.arange(len(live_gap_points), dtype=float), live_gap_points, 1)[0])
        if slope < 0 and gap > 0:
            days_to_cross = float(gap / -slope)

    # Because EMA is linear in the current close, two nearby evaluations give the
    # exact price sensitivity (up to floating-point noise) and therefore the
    # current-month close that would put DIF exactly on DEA.
    cross_price = None
    distance = None
    if is_live and gap > 0:
        completed = frame["close"].iloc[:-1]
        close = float(row["close"])
        delta = max(abs(close) * 0.01, 1e-6)
        low_gap = _macd_gap_for_candidate(completed, close - delta)
        high_gap = _macd_gap_for_candidate(completed, close + delta)
        sensitivity = (high_gap - low_gap) / (2.0 * delta)
        if sensitivity > 0:
            estimate = close - gap / sensitivity
            estimate_distance = (close - estimate) / close * 100.0 if close else None
            if estimate > 0 and estimate_distance is not None and 0 <= estimate_distance <= 50:
                cross_price = float(estimate)
                distance = float(estimate_distance)

    confirmed_death_cross = False
    confirmed_golden_cross = False
    if is_live and len(frame) >= 3:
        prior_gap = float(frame["gap"].iloc[-2])
        prior_prior_gap = float(frame["gap"].iloc[-3])
        confirmed_death_cross = prior_gap <= 0 < prior_prior_gap
        confirmed_golden_cross = prior_gap >= 0 > prior_prior_gap
    elif not is_live:
        confirmed_death_cross = gap <= 0 < previous_gap
        confirmed_golden_cross = gap >= 0 > previous_gap

    shrinking = gap > 0 and (gap < previous_gap or (slope is not None and slope < 0))
    erosion = None
    if previous_gap > 0 and shrinking:
        erosion = (previous_gap - gap) / previous_gap

    if is_live and gap <= 0 < previous_gap:
        level, action = "DEATH_CROSS_LIVE", "RISK_UP"
        reason = "本月尚未收盘，但实时月线DIF已下穿DEA；属于未确认的实时死叉。"
    elif is_live and gap >= 0 > previous_gap:
        level, action = "GOLDEN_CROSS_LIVE", "RISK_DOWN"
        reason = "本月尚未收盘，但实时月线DIF已上穿DEA；属于未确认的实时金叉。"
    elif confirmed_death_cross:
        level, action = "DEATH_CROSS_CONFIRMED", "RISK_UP"
        reason = "最近一个已完成月线发生DIF下穿DEA，死叉已确认。"
    elif confirmed_golden_cross:
        level, action = "GOLDEN_CROSS_CONFIRMED", "RISK_DOWN"
        reason = "最近一个已完成月线发生DIF上穿DEA，金叉已确认。"
    elif gap < 0 and gap > previous_gap:
        level, action = "BEARISH_RECOVERING", "RISK_UP"
        reason = "月线DIF仍在DEA下方，但负差较上月收窄；空头结构正在修复，尚未转为多头。"
    elif gap < 0:
        level, action = "BEARISH", "RISK_UP"
        reason = "月线DIF仍在DEA下方，处于死叉后的空头区间。"
    elif shrinking and (
        (days_to_cross is not None and days_to_cross <= 5)
        or (distance is not None and distance <= 2.5)
        or (erosion is not None and erosion >= 0.75)
    ):
        level, action = "PRE_DEATH_CROSS_CRITICAL", "RISK_UP"
        reason = "月线MACD正差快速收窄，按日内斜率/临界价格判断已进入死叉高危区。"
    elif shrinking and (
        (days_to_cross is not None and days_to_cross <= 15)
        or (distance is not None and distance <= 6.0)
        or (erosion is not None and erosion >= 0.45)
    ):
        level, action = "PRE_DEATH_CROSS_WARNING", "RISK_UP"
        reason = "月线MACD正差持续收窄，已触发死叉提前预警。"
    elif shrinking:
        level, action = "WATCH", "WATCH"
        reason = "月线MACD仍为多头，但正差在收窄；需逐日监控。"
    elif gap > 0 and gap > previous_gap:
        level, action = "BULLISH", "RISK_DOWN"
        reason = "月线DIF仍在DEA上方且正差继续扩大，多头结构增强。"
    else:
        level, action = "SAFE", "NO_SIGNAL"
        reason = "月线MACD未显示死叉临近，也未出现强化的多头扩张。"

    return MonthlyMACDAlert(
        index_key=index_key,
        index_name=name,
        as_of=as_of_ts.date().isoformat(),
        source=source,
        level=level,
        action=action,
        is_live_month=is_live,
        close=round(float(row["close"]), 4),
        dif=round(float(row["dif"]), 6),
        dea=round(float(row["dea"]), 6),
        gap=round(gap, 6),
        previous_completed_gap=round(previous_gap, 6),
        gap_daily_slope=None if slope is None else round(slope, 6),
        estimated_trading_days_to_cross=None if days_to_cross is None else round(days_to_cross, 1),
        cross_price=None if cross_price is None else round(cross_price, 2),
        distance_to_cross_pct=None if distance is None else round(distance, 2),
        reason=reason,
    )

def build_monthly_macd_alerts(hub: DataHub) -> List[MonthlyMACDAlert]:
    stale = hub.get_stale_keys()
    alerts = []
    for key in MACD_INDEX_KEYS:
        alert = evaluate_monthly_macd(key, hub.get(key), hub.source(key))
        if key in stale and alert.level not in {"MISSING", "INSUFFICIENT_HISTORY"}:
            alert.level = "DATA_STALE"
            alert.action = "VERIFY_DATA"
            alert.reason = f"指数最后日期为 {alert.as_of}，数据已过期；禁止用旧数据触发交易动作。"
        alerts.append(alert)
    return alerts

def build_monthly_macd_factors(alerts: List[MonthlyMACDAlert]) -> List[FactorResult]:
    out = []
    for alert in alerts:
        weight = MONTHLY_MACD_FACTOR_WEIGHTS.get(alert.index_key, 1.0)
        name = f"{alert.index_name}月线MACD"
        detail = f"{alert.level}: {alert.reason}"
        if alert.level in {"MISSING", "INSUFFICIENT_HISTORY"}:
            out.append(factor_missing(name, "月线MACD", weight, alert.source, detail))
            continue
        if alert.level == "DATA_STALE":
            out.append(FactorResult(
                name=name,
                group="月线MACD",
                weight=weight,
                signal=0.0,
                value=alert.gap,
                detail=detail,
                source=alert.source,
                missing=False,
                stale=True,
            ))
            continue
        signal = MONTHLY_MACD_SIGNAL_MAP.get(alert.level)
        out.append(FactorResult(
            name=name,
            group="月线MACD",
            weight=weight,
            signal=signal,
            value=alert.gap,
            detail=detail,
            source=alert.source,
            missing=signal is None,
            stale=False,
        ))
    return out

def factor_missing(name, group, weight, source="MISSING", detail="缺失") -> FactorResult:
    return FactorResult(name, group, weight, None, None, detail, source, True)

def make_factor(name: str, group: str, weight: float, signal: Optional[float],
                value: Optional[float], detail: str, source: str, stale: bool = False) -> FactorResult:
    if signal is None or value is None:
        return factor_missing(name, group, weight, source, detail)
    return FactorResult(name, group, weight, clip(signal), float(value), detail, source, False, stale)

class FactorEngine:
    def __init__(self, hub: DataHub):
        self.hub = hub
        self.features: Dict[str, Optional[float]] = {}

    def build_features(self) -> Dict[str, Optional[float]]:
        h = self.hub
        f: Dict[str, Optional[float]] = {}

        for key in ["US10Y", "US10Y_REAL", "US2Y", "HY_OAS", "FED_FUNDS", "CN10Y", "BOJ_RATE"]:
            s = h.get(key)
            f[key] = latest(s)
            f[key+"_5D_BP"] = bp_change_n(s, 5)
            f[key+"_20D_BP"] = bp_change_n(s, 20)
            f[key+"_Z60"] = zscore_last(s, 60)

        if f.get("CN10Y") is not None and f.get("US10Y") is not None:
            f["CN_US_10Y_SPREAD_BP"] = (f["CN10Y"] - f["US10Y"]) * 100.0
            cn, us = h.get("CN10Y"), h.get("US10Y")
            x = pd.concat([cn.rename("cn"), us.rename("us")], axis=1).ffill().dropna()
            spread = (x["cn"] - x["us"]) * 100.0
            f["CN_US_SPREAD_20D_CHG_BP"] = float(spread.iloc[-1] - spread.iloc[-21]) if len(spread) > 21 else None
        else:
            f["CN_US_10Y_SPREAD_BP"] = None
            f["CN_US_SPREAD_20D_CHG_BP"] = None

        for key in [
            "SSE","CSI300","CSI1000","CHINEXT","STAR50","HSI","HSTECH","A50",
            "VIX","NASDAQ100","SOX","DXY","NIKKEI","KOSPI","USDCNH","USDJPY",
            "COPPER","OIL","IRON_ORE"
        ]:
            s = h.get(key)
            f[key] = latest(s)
            f[key+"_1D"] = pct_change_n(s, 1)
            f[key+"_5D"] = pct_change_n(s, 5)
            f[key+"_20D"] = pct_change_n(s, 20)
            f[key+"_Z60"] = zscore_last(s, 60)
            f[key+"_SLOPE20"] = linear_slope_per_day(s, 20)

        for key in ["A_BREADTH","A_DECLINERS","A_STRONG3","A_WEAK3","A_LIMIT_DOWN_APPROX","A_LIMIT_DOWN_RATIO","A_TURNOVER"]:
            f[key] = latest(h.get(key))
        if f.get("A_WEAK3") is not None and f.get("A_STRONG3") is not None:
            f["A_WEAK_STRONG_GAP"] = f["A_WEAK3"] - f["A_STRONG3"]
        else:
            f["A_WEAK_STRONG_GAP"] = None

        # 重要指数成交额/成交量相对20日均值。这里不用静态“多少亿”阈值。
        for key in ["SSE","CSI300","CSI1000","CHINEXT","STAR50"]:
            amt = h.get(key+"_INDEX_AMOUNT")
            vol = h.get(key+"_INDEX_VOLUME")
            if amt is not None and len(amt.dropna()) >= 21:
                a = amt.dropna().astype(float)
                f[key+"_AMOUNT_RATIO20"] = previous_window_mean_ratio(a, 20)
                f[key+"_AMOUNT_5D"] = pct_change_n(a, 5)
            else:
                f[key+"_AMOUNT_RATIO20"] = None
                f[key+"_AMOUNT_5D"] = None
            if vol is not None and len(vol.dropna()) >= 21:
                v = vol.dropna().astype(float)
                f[key+"_VOLUME_RATIO20"] = previous_window_mean_ratio(v, 20)
            else:
                f[key+"_VOLUME_RATIO20"] = None

        turnover_hist = h.get("A_TURNOVER_HIST")
        if turnover_hist is not None and len(turnover_hist.dropna()) >= 21:
            th = turnover_hist.dropna().astype(float)
            f["A_TURNOVER_MA20_RATIO"] = previous_window_mean_ratio(th, 20)
        else:
            f["A_TURNOVER_MA20_RATIO"] = None

        margin = h.get("MARGIN_BALANCE")
        f["MARGIN_BALANCE"] = latest(margin)
        f["MARGIN_5D"] = pct_change_n(margin, 5)
        f["MARGIN_20D"] = pct_change_n(margin, 20)

        for key in ["ETF_FLOW_5D_BN", "IF_BASIS_PCT", "IC_BASIS_PCT", "IM_BASIS_PCT"]:
            f[key] = latest(h.get(key))

        self.features = f
        return f

    def evaluate(self) -> List[FactorResult]:
        if not self.features:
            self.build_features()
        f, h, R = self.features, self.hub, []

        x = f.get("US10Y")
        sig = None if x is None else piecewise_risk(
            x, [(3.5,-0.4),(4.0,-0.1),(4.3,0.15),(4.5,0.35),(4.8,0.70),(5.0,0.90),(5.2,1.0)]
        )
        R.append(make_factor("美债10Y绝对水平","全球利率",5.0,sig,x,
            f"10Y={x:.2f}%（绝对值仅低权重使用）" if x is not None else "缺失", h.source("US10Y")))

        d5, d20 = f.get("US10Y_5D_BP"), f.get("US10Y_20D_BP")
        if d5 is None and d20 is None:
            sig, val = None, x
        else:
            s5 = 0 if d5 is None else piecewise_risk(d5, [(-30,-1),(-10,-0.4),(0,0),(15,0.35),(30,0.75),(45,1)])
            s20 = 0 if d20 is None else piecewise_risk(d20, [(-50,-1),(-20,-0.4),(0,0),(25,0.35),(40,0.70),(55,1)])
            sig, val = clip(0.45*s5 + 0.55*s20), d20 if d20 is not None else d5
        R.append(make_factor("美债10Y斜率/变化速度","全球利率",8.0,sig,val,
            f"5日={d5}bp, 20日={d20}bp；快速上行权重高于绝对值", h.source("US10Y")))

        x = f.get("US10Y_REAL")
        sig = None if x is None else piecewise_risk(
            x, [(0.5,-0.8),(1.0,-0.45),(1.5,0.0),(2.0,0.45),(2.4,0.80),(2.5,0.92),(2.8,1.0)]
        )
        R.append(make_factor("美债10Y实际利率","全球利率",8.5,sig,x,
            f"实际利率={x:.2f}%；对高估值成长股尤敏感" if x is not None else "缺失", h.source("US10Y_REAL")))

        d5, d20 = f.get("US2Y_5D_BP"), f.get("US2Y_20D_BP")
        if d5 is None and d20 is None:
            sig, val = None, f.get("US2Y")
        else:
            s5 = 0 if d5 is None else piecewise_risk(d5, [(-30,-1),(-10,-0.3),(0,0),(15,0.4),(25,0.75),(40,1)])
            s20 = 0 if d20 is None else piecewise_risk(d20, [(-50,-1),(-20,-0.4),(0,0),(30,0.5),(50,1)])
            sig, val = clip(0.6*s5 + 0.4*s20), d5 if d5 is not None else d20
        R.append(make_factor("美债2Y/Fed预期重定价","全球利率",5.0,sig,val,
            f"2Y: 5日={d5}bp, 20日={d20}bp", h.source("US2Y")))

        d20 = f.get("FED_FUNDS_20D_BP")
        sig = None if d20 is None else piecewise_risk(d20, [(-50,-0.5),(-25,-0.25),(0,0),(25,0.25),(50,0.5)])
        R.append(make_factor("美联储政策利率方向","央行政策",2.0,sig,f.get("FED_FUNDS"),
            f"Fed Funds={f.get('FED_FUNDS')}%, 20日变化={d20}bp；低权重", h.source("FED_FUNDS")))

        d20 = f.get("BOJ_RATE_20D_BP")
        sig = None if d20 is None else piecewise_risk(d20, [(-25,-0.2),(0,0),(10,0.25),(25,0.6),(50,1)])
        R.append(make_factor("日本央行政策利率方向","央行政策",2.0,sig,f.get("BOJ_RATE"),
            f"BOJ={f.get('BOJ_RATE')}%, 20日变化={d20}bp", h.source("BOJ_RATE")))

        x, d5 = f.get("HY_OAS"), f.get("HY_OAS_5D_BP")
        if x is None:
            sig = None
        else:
            level = piecewise_risk(x, [(2.5,-0.6),(3.5,-0.1),(4.0,0.15),(4.5,0.4),(5.5,0.75),(7.0,1)])
            speed = 0 if d5 is None else piecewise_risk(d5, [(-50,-0.5),(0,0),(20,0.3),(50,0.7),(100,1)])
            sig = clip(0.65*level + 0.35*speed)
        R.append(make_factor("美国高收益债OAS","全球信用",4.0,sig,x,
            f"HY OAS={x}%, 5日变化={d5}bp", h.source("HY_OAS")))

        d5, d20 = f.get("USDCNH_5D"), f.get("USDCNH_20D")
        if d5 is None and d20 is None:
            sig, val = None, f.get("USDCNH")
        else:
            s5 = 0 if d5 is None else trend_risk_from_return(d5, -1.0, 1.2)
            s20 = 0 if d20 is None else trend_risk_from_return(d20, -2.0, 2.5)
            sig, val = clip(0.55*s5 + 0.45*s20), d5 if d5 is not None else d20
        R.append(make_factor("离岸人民币USD/CNH","汇率",8.5,sig,val,
            f"现值={f.get('USDCNH')}, 5日={d5}%, 20日={d20}%；上涨=人民币走弱", h.source("USDCNH")))

        d5, d20 = f.get("DXY_5D"), f.get("DXY_20D")
        if d5 is None and d20 is None:
            sig, val = None, f.get("DXY")
        else:
            s5 = 0 if d5 is None else trend_risk_from_return(d5, -1.5, 1.5)
            s20 = 0 if d20 is None else trend_risk_from_return(d20, -3.0, 3.0)
            sig, val = clip(0.55*s5 + 0.45*s20), d5 if d5 is not None else d20
        R.append(make_factor("美元指数DXY","汇率",4.5,sig,val,
            f"DXY={f.get('DXY')}, 5日={d5}%, 20日={d20}%", h.source("DXY")))

        spread, spread_chg = f.get("CN_US_10Y_SPREAD_BP"), f.get("CN_US_SPREAD_20D_CHG_BP")
        if spread is None:
            sig = None
        else:
            level = piecewise_risk(spread, [(-300,0.9),(-200,0.55),(-100,0.2),(0,-0.1),(100,-0.3)])
            chg = 0 if spread_chg is None else piecewise_risk(spread_chg, [(-60,0.8),(-30,0.4),(0,0),(30,-0.3),(60,-0.6)])
            sig = clip(0.65*level + 0.35*chg)
        R.append(make_factor("中美10Y国债利差","汇率",3.0,sig,spread,
            f"CN-US={spread}bp, 20日变化={spread_chg}bp", f"{h.source('CN10Y')} + {h.source('US10Y')}"))

        x, v5 = f.get("VIX"), f.get("VIX_5D")
        if x is None:
            sig = None
        else:
            level = piecewise_risk(x, [(12,-0.7),(15,-0.4),(20,0.0),(25,0.45),(30,0.7),(40,0.9),(50,1.0)])
            speed = 0 if v5 is None else trend_risk_from_return(v5, -20, 40)
            sig = clip(0.75*level + 0.25*speed)
        R.append(make_factor("VIX恐慌指数","全球风险",7.5,sig,x,
            f"VIX={x}, 5日={v5}%", h.source("VIX")))

        equity_specs = [
            ("HSTECH","恒生科技","中国资产外盘",6.0,-6.0,6.0),
            ("HSI","恒生指数","中国资产外盘",3.0,-5.0,5.0),
            ("A50","富时中国A50","中国资产外盘",4.0,-5.0,5.0),
            ("NASDAQ100","纳斯达克100","全球科技",3.5,-5.0,5.0),
            ("SOX","费城半导体SOX","全球科技",4.5,-7.0,7.0),
            ("NIKKEI","日经225","亚洲风险",2.0,-6.0,6.0),
            ("KOSPI","韩国KOSPI","亚洲/半导体周期",1.5,-6.0,6.0),
        ]
        for key, name, group, weight, bull, bear in equity_specs:
            r1, r5, r20 = f.get(key+"_1D"), f.get(key+"_5D"), f.get(key+"_20D")
            if r5 is None and r20 is None:
                sig, val = None, f.get(key)
            else:
                s1 = 0 if r1 is None else trend_risk_from_return(r1, bull/5, bear/5)
                s5 = 0 if r5 is None else trend_risk_from_return(r5, bull, bear)
                s20 = 0 if r20 is None else trend_risk_from_return(r20, bull*2, bear*2)
                sig, val = clip(-(0.20*s1 + 0.50*s5 + 0.30*s20)), r5 if r5 is not None else r20
            R.append(make_factor(name, group, weight, sig, val,
                f"1日={r1}%, 5日={r5}%, 20日={r20}%；看变化速度", h.source(key)))

        r1, r5 = f.get("USDJPY_1D"), f.get("USDJPY_5D")
        if r1 is None and r5 is None:
            sig, val = None, f.get("USDJPY")
        else:
            s1 = 0 if r1 is None else piecewise_risk(-r1, [(-2,-0.4),(0,0),(1,0.25),(2,0.6),(3.5,1)])
            s5 = 0 if r5 is None else piecewise_risk(-r5, [(-4,-0.5),(0,0),(2,0.3),(4,0.7),(6,1)])
            sig, val = clip(0.4*s1 + 0.6*s5), r5 if r5 is not None else r1
        R.append(make_factor("日元套息平仓风险","亚洲流动性",3.0,sig,val,
            f"USDJPY 1日={r1}%, 5日={r5}%；负值越大=日元升值越快", h.source("USDJPY")))

        c20 = f.get("COPPER_20D")
        sig = None if c20 is None else piecewise_risk(c20, [(-20,1),(-10,0.6),(-3,0.15),(0,0),(8,-0.3),(15,-0.4),(25,-0.2)])
        R.append(make_factor("铜价趋势","商品/增长",1.5,sig,c20,
            f"铜20日={c20}%；大跌偏风险，大涨只给有限利多", h.source("COPPER")))

        o20 = f.get("OIL_20D")
        if o20 is None:
            sig = None
        elif o20 >= 0:
            sig = piecewise_risk(o20, [(0,0),(8,0.15),(15,0.5),(25,0.9),(35,1)])
        else:
            sig = piecewise_risk(-o20, [(0,0),(10,0.15),(20,0.45),(30,0.75),(40,1)])
        R.append(make_factor("原油趋势","商品/通胀",1.5,sig,o20,
            f"原油20日={o20}%；暴涨=通胀风险，暴跌=需求/信用风险", h.source("OIL")))

        i20 = f.get("IRON_ORE_20D")
        sig = None if i20 is None else piecewise_risk(i20, [(-25,0.8),(-12,0.45),(-3,0.1),(0,0),(10,-0.2),(20,-0.25)])
        R.append(make_factor("铁矿石趋势","商品/中国需求",1.0,sig,i20,
            f"铁矿20日={i20}%；仅作为中国周期温度计", h.source("IRON_ORE")))

        r5, r20 = f.get("CSI300_5D"), f.get("CSI300_20D")
        if r5 is None and r20 is None:
            sig, val = None, f.get("CSI300")
        else:
            s5 = 0 if r5 is None else trend_risk_from_return(r5, -5, 5)
            s20 = 0 if r20 is None else trend_risk_from_return(r20, -10, 10)
            sig, val = clip(-(0.6*s5 + 0.4*s20)), r5 if r5 is not None else r20
        R.append(make_factor("沪深300自身趋势","A股内部",5.0,sig,val,
            f"5日={r5}%, 20日={r20}%；确认外部冲击是否传入", h.source("CSI300")))

        for key, name, w in [("CHINEXT","创业板趋势",2.0),("STAR50","科创50趋势",2.0),("CSI1000","中证1000趋势",2.0)]:
            r5, r20 = f.get(key+"_5D"), f.get(key+"_20D")
            if r5 is None and r20 is None:
                sig, val = None, f.get(key)
            else:
                s5 = 0 if r5 is None else trend_risk_from_return(r5, -6, 6)
                s20 = 0 if r20 is None else trend_risk_from_return(r20, -12, 12)
                sig, val = clip(-(0.6*s5 + 0.4*s20)), r5 if r5 is not None else r20
            R.append(make_factor(name,"A股内部",w,sig,val,f"5日={r5}%, 20日={r20}%",h.source(key)))

        b = f.get("A_BREADTH")
        sig = None if b is None else piecewise_risk(
            b, [(0.15,1.0),(0.25,0.75),(0.35,0.35),(0.50,0.0),(0.60,-0.35),(0.70,-0.65),(0.80,-0.9)]
        )
        R.append(make_factor("A股上涨家数比例","A股内部",5.5,sig,b,
            f"上涨比例={None if b is None else round(b*100,1)}%；<30%偏空，>60%偏多", h.source("A_BREADTH")))

        gap = f.get("A_WEAK_STRONG_GAP")
        sig = None if gap is None else piecewise_risk(
            gap, [(-0.20,-0.8),(-0.10,-0.45),(0,0),(0.10,0.45),(0.20,0.8),(0.30,1.0)]
        )
        R.append(make_factor("A股强弱扩散差","A股内部",2.5,sig,gap,
            f"跌幅>=3%占比 - 涨幅>=3%占比 = {gap}；正值越大说明弱股扩散", h.source("A_BREADTH")))

        ldr = f.get("A_LIMIT_DOWN_RATIO")
        sig = None if ldr is None else piecewise_risk(
            ldr, [(0.0002,-0.1),(0.001,0.1),(0.003,0.35),(0.006,0.65),(0.012,0.9),(0.02,1.0)]
        )
        R.append(make_factor("A股近似跌停比例","A股内部",2.0,sig,ldr,
            f"近似跌停股占全部A股={None if ldr is None else round(ldr*100,3)}%；使用比例而非固定家数",
            h.source("A_LIMIT_DOWN_RATIO")))

        # 重要指数：方向 × 放量确认。下跌放量 -> 风险增加；上涨放量 -> 偏多。
        for key, name, w in [
            ("CSI300","沪深300成交额确认",1.5),
            ("CSI1000","中证1000成交额确认",1.2),
            ("CHINEXT","创业板成交额确认",1.2),
            ("STAR50","科创50成交额确认",1.2),
        ]:
            ratio = f.get(key+"_AMOUNT_RATIO20")
            r5 = f.get(key+"_5D")
            if ratio is None or r5 is None:
                sig = None
                val = ratio
            else:
                direction = clip(-r5 / 5.0)  # 跌5%约 +1，涨5%约 -1
                volume_conviction = float(np.clip((ratio - 0.75) / 0.65, 0, 1))
                sig = clip(direction * volume_conviction)
                val = ratio
            R.append(make_factor(name,"A股成交结构",w,sig,val,
                f"成交额/MA20={ratio}, 指数5日={r5}%；放量只用于确认方向",
                h.source(key+"_INDEX_AMOUNT")))

        tr = f.get("A_TURNOVER_MA20_RATIO")
        sig = None if tr is None else piecewise_risk(tr, [(0.55,0.35),(0.70,0.2),(0.9,0.05),(1.0,0),(1.2,-0.05),(1.5,0)])
        R.append(make_factor("A股成交额/MA20","A股内部",2.0,sig,tr,
            f"成交额比={tr}；量本身无方向，主要用于共振规则", h.source("A_TURNOVER_HIST")))

        m5, m20 = f.get("MARGIN_5D"), f.get("MARGIN_20D")
        if m5 is None and m20 is None:
            sig, val = None, f.get("MARGIN_BALANCE")
        else:
            s5 = 0 if m5 is None else trend_risk_from_return(m5, -2.0, 2.0)
            s20 = 0 if m20 is None else trend_risk_from_return(m20, -4.0, 4.0)
            sig, val = clip(-(0.6*s5 + 0.4*s20)), m5 if m5 is not None else m20
        R.append(make_factor("融资余额变化","A股内部",2.5,sig,val,
            f"5日={m5}%, 20日={m20}%；持续下降偏风险", h.source("MARGIN_BALANCE")))

        etf = f.get("ETF_FLOW_5D_BN")
        sig = None if etf is None else piecewise_risk(etf, [(-500,1),(-200,0.6),(-50,0.2),(0,0),(100,-0.3),(300,-0.7),(600,-1)])
        R.append(make_factor("主要宽基ETF 5日净流入","A股资金",2.0,sig,etf,
            f"5日净流入={etf}亿元；正值偏多", h.source("ETF_FLOW_5D_BN")))

        for key, name, w in [("IF_BASIS_PCT","IF基差",1.0),("IC_BASIS_PCT","IC基差",0.8),("IM_BASIS_PCT","IM基差",0.8)]:
            x = f.get(key)
            sig = None if x is None else piecewise_risk(x, [(-3,1),(-1.5,0.6),(-0.5,0.2),(0,0),(0.5,-0.1),(1.5,-0.2)])
            R.append(make_factor(name,"A股衍生品",w,sig,x,f"{key}={x}%；负值贴水偏风险",h.source(key)))

        stale_keys = h.get_stale_keys()
        factor_source_keys = {
            "美债10Y绝对水平": ["US10Y"],
            "美债10Y斜率/变化速度": ["US10Y"],
            "美债10Y实际利率": ["US10Y_REAL"],
            "美债2Y/Fed预期重定价": ["US2Y"],
            "美联储政策利率方向": ["FED_FUNDS"],
            "日本央行政策利率方向": ["BOJ_RATE"],
            "美国高收益债OAS": ["HY_OAS"],
            "离岸人民币USD/CNH": ["USDCNH"],
            "美元指数DXY": ["DXY"],
            "中美10Y国债利差": ["CN10Y", "US10Y"],
            "VIX恐慌指数": ["VIX"],
            "恒生科技": ["HSTECH"],
            "恒生指数": ["HSI"],
            "富时中国A50": ["A50"],
            "纳斯达克100": ["NASDAQ100"],
            "费城半导体SOX": ["SOX"],
            "日经225": ["NIKKEI"],
            "韩国KOSPI": ["KOSPI"],
            "日元套息平仓风险": ["USDJPY"],
            "铜价趋势": ["COPPER"],
            "原油趋势": ["OIL"],
            "铁矿石趋势": ["IRON_ORE"],
            "沪深300自身趋势": ["CSI300"],
            "创业板趋势": ["CHINEXT"],
            "科创50趋势": ["STAR50"],
            "中证1000趋势": ["CSI1000"],
            "A股上涨家数比例": ["A_BREADTH"],
            "A股强弱扩散差": ["A_WEAK3", "A_STRONG3"],
            "A股近似跌停比例": ["A_LIMIT_DOWN_RATIO"],
            "沪深300成交额确认": ["CSI300_INDEX_AMOUNT"],
            "中证1000成交额确认": ["CSI1000_INDEX_AMOUNT"],
            "创业板成交额确认": ["CHINEXT_INDEX_AMOUNT"],
            "科创50成交额确认": ["STAR50_INDEX_AMOUNT"],
            "A股成交额/MA20": ["A_TURNOVER", "A_TURNOVER_HIST"],
            "融资余额变化": ["MARGIN_BALANCE"],
            "主要宽基ETF 5日净流入": ["ETF_FLOW_5D_BN"],
            "IF基差": ["IF_BASIS_PCT"],
            "IC基差": ["IC_BASIS_PCT"],
            "IM基差": ["IM_BASIS_PCT"],
        }
        for r in R:
            keys = factor_source_keys.get(r.name, [])
            r.stale = any(k in stale_keys for k in keys)

        return R

def compute_resonance(f: Dict[str, Optional[float]],
                      monthly_macd_alerts: Optional[List[MonthlyMACDAlert]] = None,
                      stale_keys: Optional[Set[str]] = None) -> Tuple[float, List[str]]:
    adj, notes = 0.0, []
    stale_keys = stale_keys or set()
    f = freshness_filtered_features(f, stale_keys)
    us10_20, dxy5, cnh5 = f.get("US10Y_20D_BP"), f.get("DXY_5D"), f.get("USDCNH_5D")
    real10, vix = f.get("US10Y_REAL"), f.get("VIX")
    hstech1, sox1 = f.get("HSTECH_1D"), f.get("SOX_1D")
    jpy5, nik5 = f.get("USDJPY_5D"), f.get("NIKKEI_5D")
    breadth, turnover = f.get("A_BREADTH"), f.get("A_TURNOVER_MA20_RATIO")
    hs5, csi5 = f.get("HSTECH_5D"), f.get("CSI300_5D")

    if us10_20 is not None and us10_20 >= 40 and dxy5 is not None and dxy5 >= 1.0 and cnh5 is not None and cnh5 >= 1.0:
        adj += 8; notes.append("红色共振：10Y美债20日+40bp以上 + DXY走强 + CNH贬值。")
    if real10 is not None and real10 >= 2.0 and cnh5 is not None and cnh5 >= 1.0 and vix is not None and vix >= 25:
        adj += 7; notes.append("红色共振：实际利率>=2% + CNH一周明显走弱 + VIX>=25。")
    if vix is not None and vix >= 25 and hstech1 is not None and hstech1 <= -3 and sox1 is not None and sox1 <= -3:
        adj += 7; notes.append("红色共振：VIX>=25 + 恒生科技单日<-3% + SOX单日<-3%。")
    if jpy5 is not None and jpy5 <= -4 and nik5 is not None and nik5 <= -5:
        adj += 6; notes.append("红色共振：5日日元快速升值 + 日经大跌。")
    if breadth is not None and breadth < 0.30 and turnover is not None and turnover >= 1.20:
        adj += 6; notes.append("内部确认：上涨家数<30% 且成交额>=MA20×1.2。")
    if us10_20 is not None and us10_20 <= -30 and dxy5 is not None and dxy5 <= -1.0 and cnh5 is not None and cnh5 <= -1.0:
        adj -= 7; notes.append("绿色共振：美债快速下行 + 美元走弱 + 人民币升值。")
    if hs5 is not None and hs5 >= 5 and breadth is not None and breadth >= 0.60 and turnover is not None and turnover >= 1.20 and csi5 is not None and csi5 > 0:
        adj -= 7; notes.append("绿色共振：恒生科技强 + A股宽度>60% + 放量 + 沪深300上涨。")
    bearish_indexes = {
        alert.index_key for alert in (monthly_macd_alerts or [])
        if alert.index_key in MACD_INDEX_KEYS
        and alert.index_key not in stale_keys
        and alert.level in MONTHLY_MACD_BEARISH_LEVELS
    }
    bearish_count = len(bearish_indexes)
    if bearish_count >= 4:
        adj += 5; notes.append("月线MACD共振：5个核心指数中至少4个处于死叉/空头状态。")
    elif bearish_count >= 3:
        adj += 3; notes.append("月线MACD共振：5个核心指数中至少3个处于死叉/空头状态。")
    return float(np.clip(adj, -12, 12)), notes

def rule_decision_tree(buy: float, sell: float, confidence: float,
                       missing_critical: List[str],
                       stale_critical: List[str],
                       f: Dict[str, Optional[float]]) -> Tuple[str, List[str]]:
    path = []
    unavailable_critical = sorted(set(missing_critical) | set(stale_critical))
    if confidence < 65 or len(unavailable_critical) >= 3:
        path.append(f"数据置信度={confidence:.1f}，或关键数据不可用过多 -> DATA_INCOMPLETE")
        return "DATA_INCOMPLETE / 不根据信号交易", path
    breadth = f.get("A_BREADTH")

    if sell >= 75:
        path.append(f"综合卖出分={sell:.1f}>=75 -> 显著降低仓位")
        return "RISK_OFF / 显著降低仓位", path

    if sell >= 68:
        path.append(f"综合卖出分={sell:.1f}>=68 -> 偏卖出")
        return "REDUCE / 偏卖出", path

    if buy >= 65 and breadth is not None and breadth >= 0.60:
        path.append(f"买入分={buy:.1f}>=65 + 市场宽度>=60% -> 偏买入")
        return "BUY_BIAS / 分批偏买入", path

    if buy >= 60:
        path.append(f"买入分={buy:.1f}>=60，但内部确认不足 -> 观察/小仓试错")
        return "WATCH_BUY / 观察偏多", path

    path.append("买卖分均未达到强阈值 -> HOLD")
    return "HOLD / 中性等待", path

def score_engine(factors: List[FactorResult],
                 features: Dict[str, Optional[float]],
                 hub: DataHub,
                 monthly_macd_alerts: Optional[List[MonthlyMACDAlert]] = None) -> EngineResult:
    valid = [x for x in factors if not x.missing and not x.stale and x.signal is not None]
    total_weight = sum(x.weight for x in factors)
    valid_weight = sum(x.weight for x in valid)

    base_risk = 50.0 if valid_weight <= 0 else (
        50.0 + 50.0 * sum(x.weight*x.signal for x in valid) / valid_weight
    )
    stale_keys_set = hub.get_stale_keys()
    fresh_features = freshness_filtered_features(features, stale_keys_set)
    resonance, resonance_notes = compute_resonance(fresh_features, monthly_macd_alerts, stale_keys_set)
    risk = float(np.clip(base_risk + resonance, 0, 100))
    sell, buy = risk, 100.0-risk

    weight_coverage = valid_weight / total_weight if total_weight else 0
    missing_critical = [k for k in sorted(CRITICAL_KEYS) if features.get(k) is None]
    stale_critical = [k for k in sorted(CRITICAL_KEYS) if k in stale_keys_set and features.get(k) is not None]
    stale_keys = sorted(stale_keys_set)
    unavailable_critical = sorted(set(missing_critical) | set(stale_critical))
    critical_coverage = 1.0 - len(unavailable_critical) / len(CRITICAL_KEYS)
    critical_coverage = float(np.clip(critical_coverage, 0, 1))
    confidence = float(np.clip(100.0*(0.65*weight_coverage + 0.35*critical_coverage), 0, 100))

    warnings = list(hub.warnings) + hub.data_quality_warnings()
    if missing_critical:
        warnings.append("关键数据缺失: " + ", ".join(missing_critical))
    if stale_critical:
        warnings.append("关键数据过期(stale): " + ", ".join(stale_critical))

    monthly_macd_alerts = monthly_macd_alerts or []
    action, path = rule_decision_tree(
        buy, sell, confidence, missing_critical, stale_critical, fresh_features
    )
    path = resonance_notes + path

    if sell >= 75: level = "极高"
    elif sell >= 65: level = "高"
    elif sell >= 55: level = "中高"
    elif sell >= 45: level = "中性"
    elif sell >= 35: level = "中低"
    else: level = "低"

    return EngineResult(
        timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
        buy_score=round(buy, 1),
        sell_score=round(sell, 1),
        confidence=round(confidence, 1),
        action=action,
        risk_level=level,
        resonance_adjustment=round(resonance, 1),
        missing_critical=missing_critical,
        stale_critical=stale_critical,
        stale_keys=stale_keys,
        warnings=warnings,
        factors=factors,
        monthly_macd_alerts=monthly_macd_alerts,
        decision_path=path,
    )

def decision_tree_dot() -> str:
    return r"""digraph AShareRiskTree {
    rankdir=TB;
    graph [fontname="Microsoft YaHei"];
    node [shape=box, style="rounded", fontname="Microsoft YaHei"];
    edge [fontname="Microsoft YaHei"];

    A [label="数据置信度 >= 65%\n且关键不可用 < 3?"];
    B [label="DATA_INCOMPLETE\n不根据信号交易"];
    C [label="卖出分 >= 75 ?"];
    D [label="RISK_OFF\n显著降低仓位"];
    E [label="卖出分 >= 68 ?"];
    F [label="REDUCE\n偏卖出"];
    G [label="买入分 >=65 且\n上涨家数 >=60% ?"];
    H [label="BUY_BIAS\n分批偏买入"];
    I [label="买入分 >=60 ?"];
    J [label="WATCH_BUY\n观察偏多"];
    K [label="HOLD\n中性等待"];
    A -> B [label="否"];
    A -> C [label="是"];
    C -> D [label="是"];
    C -> E [label="否"];
    E -> F [label="是"];
    E -> G [label="否"];
    G -> H [label="是"];
    G -> I [label="否"];
    I -> J [label="是"];
    I -> K [label="否"];
}"""

def save_decision_tree() -> Tuple[Path, Optional[Path]]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dot_path = OUTPUT_DIR / "decision_tree.dot"
    dot_path.write_text(decision_tree_dot(), encoding="utf-8")
    try:
        import graphviz
        src = graphviz.Source(decision_tree_dot())
        rendered = Path(src.render(filename="decision_tree", directory=str(OUTPUT_DIR), format="png", cleanup=True))
        return dot_path, rendered
    except Exception:
        return dot_path, None

def factor_dataframe(factors: List[FactorResult]) -> pd.DataFrame:
    return pd.DataFrame([{
        "group": x.group,
        "factor": x.name,
        "weight": x.weight,
        "signal_-1bull_+1bear": None if x.signal is None else round(x.signal,3),
        "weighted_contribution": None if x.contribution is None else round(x.contribution,3),
        "value": x.value,
        "missing": x.missing,
        "stale": x.stale,
        "source": x.source,
        "detail": x.detail,
    } for x in factors])

def monthly_macd_dataframe(alerts: List[MonthlyMACDAlert]) -> pd.DataFrame:
    return pd.DataFrame([asdict(x) for x in alerts])

def data_source_health_dataframe(hub: DataHub) -> pd.DataFrame:
    now = pd.Timestamp.now().normalize()
    stale = hub.get_stale_keys()
    rows = []
    for key, ds in sorted(hub.series.items()):
        values = ds.values.dropna()
        first_date = values.index[0] if len(values) and isinstance(values.index, pd.DatetimeIndex) else None
        last_date = ds.last_date
        age_days = None
        if last_date is not None:
            age_days = DataHub._age_days(last_date, ds.source, now=now, key=key)
        rows.append({
            "key": key,
            "source_chain": ds.source,
            "observations": int(len(values)),
            "first_date": None if first_date is None else pd.Timestamp(first_date).date().isoformat(),
            "last_date": None if last_date is None else pd.Timestamp(last_date).date().isoformat(),
            "age_days": age_days,
            "stale": key in stale,
            "note": ds.note,
        })
    return pd.DataFrame(rows)

def print_console(result: EngineResult) -> None:
    print("\n" + "="*76)
    print("A股多因子外部风险评分")
    print("="*76)
    print(f"时间       : {result.timestamp}")
    print(f"买入分     : {result.buy_score:5.1f} / 100")
    print(f"卖出分     : {result.sell_score:5.1f} / 100")
    print(f"风险等级   : {result.risk_level}")
    print(f"数据置信度 : {result.confidence:5.1f}%")
    print(f"共振调整   : {result.resonance_adjustment:+.1f}")
    print(f"最终动作   : {result.action}")

    if result.missing_critical:
        print("关键缺失   :", ", ".join(result.missing_critical))
    if result.stale_critical:
        print("关键过期   :", ", ".join(result.stale_critical))

    print("\n月线MACD实时/提前预警（最后一根为本月未完成月线）：")
    macd_show = monthly_macd_dataframe(result.monthly_macd_alerts)
    if macd_show.empty:
        print("  无可用指数数据")
    else:
        columns = [
            "index_name", "as_of", "level", "action", "gap",
            "gap_daily_slope", "estimated_trading_days_to_cross",
            "cross_price", "distance_to_cross_pct",
        ]
        with pd.option_context("display.max_colwidth", 80, "display.width", 180):
            print(macd_show[columns].to_string(index=False))

    print("\n决策路径：")
    for x in result.decision_path:
        print("  -", x)

    print("\n因子明细：")
    show = factor_dataframe(result.factors)[
        ["group","factor","weight","signal_-1bull_+1bear","value","missing","stale","detail"]
    ]
    with pd.option_context("display.max_rows", 100, "display.max_colwidth", 80, "display.width", 180):
        print(show.to_string(index=False))

    if result.warnings:
        print("\n⚠ 数据提醒：")
        for w in result.warnings:
            print("  -", w)

def save_outputs(result: EngineResult, features: Dict[str, Optional[float]],
                 hub: Optional[DataHub] = None) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    obj = asdict(result)
    obj["factors"] = [asdict(x) for x in result.factors]
    (OUTPUT_DIR / "latest_score.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    factor_dataframe(result.factors).to_csv(
        OUTPUT_DIR / "factor_report.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([features]).to_csv(
        OUTPUT_DIR / "feature_snapshot.csv", index=False, encoding="utf-8-sig"
    )
    macd_df = monthly_macd_dataframe(result.monthly_macd_alerts)
    macd_df.to_csv(
        OUTPUT_DIR / "monthly_macd_alerts.csv", index=False, encoding="utf-8-sig"
    )
    (OUTPUT_DIR / "monthly_macd_alerts.json").write_text(
        json.dumps([asdict(x) for x in result.monthly_macd_alerts], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if hub is not None:
        data_source_health_dataframe(hub).to_csv(
            OUTPUT_DIR / "data_source_health.csv", index=False, encoding="utf-8-sig"
        )
    save_decision_tree()

def calibration_notes() -> str:
    return """
建议回测校准方式：
1. 保存每天 feature_snapshot.csv / latest_score.json；
2. 使用至少2~3年日频样本，最好覆盖2015、2018、2020、2021、2022、2023、2024等不同环境；
3. 目标变量可设为 CSI300 未来1日/5日/20日收益、最大回撤、是否跌破-3%/-5%；
4. 对 US10Y_20D_BP、US10Y_REAL、USDCNH_5D、VIX 等阈值逐一做 walk-forward 校准；
5. 若训练 sklearn 决策树，必须采用 expanding-window / walk-forward，避免未来数据泄漏。
"""

def run(history_days: int = DEFAULT_HISTORY_DAYS, no_live: bool = False) -> EngineResult:
    hub = DataHub(history_days)
    hub.load_series_cache()
    if not no_live:
        hub.fetch_yfinance()
        hub.fetch_fred()
        hub.fetch_ak_bond_yields()
        hub.fetch_a_index_history()
        hub.fetch_a_share_snapshot()
        hub.fetch_margin()
        hub.fetch_boj_policy()
    hub.load_manual_overrides()

    fe = FactorEngine(hub)
    features = fe.build_features()
    factors = fe.evaluate()
    monthly_macd_alerts = build_monthly_macd_alerts(hub)
    factors.extend(build_monthly_macd_factors(monthly_macd_alerts))
    result = score_engine(factors, features, hub, monthly_macd_alerts)
    print_console(result)
    save_outputs(result, features, hub)
    return result

def build_manual_template() -> None:
    if MANUAL_FILE.exists():
        print(f"{MANUAL_FILE} 已存在，不覆盖。")
        return
    today = datetime.now().date().isoformat()
    template = {
        "ETF_FLOW_5D_BN": {"value": None, "date": today},
        "IF_BASIS_PCT": {"value": None, "date": today},
        "IC_BASIS_PCT": {"value": None, "date": today},
        "IM_BASIS_PCT": {"value": None, "date": today}
    }
    MANUAL_FILE.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已生成 {MANUAL_FILE}")

def main():
    # Windows shells may inherit a legacy code page; keep Chinese alerts readable
    # and avoid terminating a risk run only because stdout cannot encode them.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
    p = argparse.ArgumentParser(description="A股多因子外部风险评分引擎")
    p.add_argument("--history-days", type=int, default=DEFAULT_HISTORY_DAYS)
    p.add_argument("--no-live", action="store_true", help="不联网，只使用手工/本地数据")
    p.add_argument("--make-manual-template", action="store_true")
    p.add_argument("--show-calibration-notes", action="store_true")
    args = p.parse_args()

    if args.make_manual_template:
        build_manual_template()
        return
    if args.show_calibration_notes:
        print(calibration_notes())
        return
    # V2 is the experimental market exposure controller; legacy score is diagnostic only.
    from market_regime_v2 import evaluate as evaluate_market_regime
    evaluate_market_regime(no_live=args.no_live)
    print('\\nLegacy external risk score follows; NOT a market entry authorization.')
    run(args.history_days, args.no_live)

if __name__ == "__main__":
    main()
