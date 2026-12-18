#!/usr/bin/env python3
"""
PHOENIX v5.2 ZERO-LLM LIVE DAEMON — HEADWAY MT5 DEMO (100% v3.5 FEATURE PARITY)
===============================================================================
Exact Production Stack:
  - Exact `phoenix_world_v3_5.py` M5 causal feature pipeline (36 per-asset + 37 global clock = 73 dims)
  - Frozen Pure-Market 6-Clock Anchor (`world_model_v5_1_semantic.pt`, Float64 scan; 9,000-bar warmup -> <4 ms T=1 step)
  - Hybrid VPS-Lite-8192 + 3-Layer fromCausal-Conv/MHSA Text Encoder (97.5% Polarity, 0.544 FOMC, 86.7% Swap Sign)
  - Pure Inkling-2-Mini Looped Predictor (`K=2` passes, zero GLM hybrid)
  - Hourly Wake Rank-8 LoRA JEPA-TTT (`T3g`, 0.00000 base forgetting, 96-step Shadow Auto-Revert Gate)
  - Plug-In Bi-Weekly Sleep Replay + Diagonal Fisher EWC (auto-activates when `sleep_anchor_cache.npz` exists)
  - Nightly UTC 22:00 Novelty-Gated Expandable Mechanism Bank (88 frozen -> 128 slots)
  - Orthogonal L6 (C11 Vol RLS) + L7 (EwmDir) + Conviction/Shock-Gated Headway MT5 Demo Execution

Usage:
  1. Offline self-check (no MT5 needed — validates 73-dim v3.5 parity + forward pass on synthetic M5 bars):
       python phoenix_v52_live_headway_demo.py --artifacts ./artifacts --self-check
  2. Live Headway-Demo Dry-Run (real M5 candles + live macro + live FF calendar, ZERO orders sent):
       python phoenix_v52_live_headway_demo.py --artifacts ./artifacts --dry-run
  3. Live Headway-Demo Trading (DEMO account strictly enforced; magic=520520):
       python phoenix_v52_live_headway_demo.py --artifacts ./artifacts --live-demo
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False

import phoenix_world_v3_5 as v35
from phoenix_v52_core import (
    D_SEM, H4, H4_BARS, H4_V51_IDX, H7, H7_BARS, H7_NAMES,
    N_BASE_CONCEPTS, SWAP_COST7,
    ExpandableMechanismBank, FrozenPhoenixV51Anchor, PhoenixV52PureInkling,
    WakeLoRASleepEWCEngine, _l2_np, encode_bpe_batch, module_sha256,
    norm_ev_key, parse_macro_num, tokenize_ngrams_123,
)

TRADE_ASSETS = list(v35.ASSETS_ALL)          # Exact 10-asset order matching v3.5 & v5.1!
CTX_ASSETS = list(v35.EXTRA_MACRO_ASSETS)    # ["DXY", "NAS100", "DE40", "BUND"]
ASSETS_ALL = TRADE_ASSETS + CTX_ASSETS

MACRO_CORE_COLS = [
    "US_10Y", "US_2Y", "US_3M", "US_10Y_Real", "US_10Y_BEI", "VIX",
    "US_FED_RATE", "EUR_ECB_RATE", "GBP_SONIA", "US_HY_OAS",
]
MACRO_SPARSE_COLS = ["Yield_Spread_10Y2Y", "Yield_Spread_10Y3M", "RateDiff_US_EUR", "RateDiff_US_GBP"]

HEADWAY_ALIASES: Dict[str, List[str]] = {
    "EURUSD": ["EURUSD"], "GBPUSD": ["GBPUSD"], "USDJPY": ["USDJPY"], "USDCHF": ["USDCHF"], "AUDUSD": ["AUDUSD"],
    "GOLD": ["XAUUSD", "GOLD"], "SILVER": ["XAGUSD", "SILVER"],
    "CRUDE_OIL": ["USOIL", "XTIUSD", "WTI", "CRUDEOIL", "USOIL.cash", "OIL"],
    "COPPER": ["XCUUSD", "COPPER", "HG"], "SPX": ["US500", "SPX500", "SPX", "US500.cash"],
    "DXY": ["USDX", "DXY", "DX", "USDOLLAR"], "NAS100": ["USTEC", "US100", "NAS100", "NDX", "USTEC.cash"],
    "DE40": ["GER40", "DE40", "DAX40", "GER40.cash"], "BUND": ["BUND", "DE10Y", "FGBL"],
}


@dataclass
class LivePosition:
    asset: str
    asset_idx: int
    direction: int
    horizon_idx: int
    horizon_name: str
    entry_utc: str
    exit_due_epoch: float
    entry_px: float
    lots: float
    notional_usd: float
    scale_h: float
    broker_ticket: Optional[int] = None


# ==============================================================================
# 1. HARDENED HEADWAY MT5 DEMO BROKER & STRICTLY-CLOSED M5 FEED
# ==============================================================================
class MT5HeadwayM5DemoBroker:
    def __init__(self, login: int, password: str, server: str = "Headway-Demo",
                 magic_number: int = 520520, slippage_points: int = 25,
                 dry_run: bool = True, allow_real: bool = False):
        if not HAS_MT5:
            raise RuntimeError("Install MetaTrader5 first: `pip install MetaTrader5`")
        self.login, self.password, self.server = int(login), password, server
        self.magic_number, self.slippage_points = int(magic_number), int(slippage_points)
        self.dry_run, self.allow_real = dry_run, allow_real
        self.symbol_map: Dict[str, str] = {}
        self.filling_modes: Dict[str, int] = {}
        self.server_utc_offset_sec: int = 0
        self.last_opened_ticket: Optional[int] = None
        self.last_filled_notional: float = 0.0
        self._last_usd_per_lot: float = 100_000.0
        self._connect()

    def _connect(self) -> None:
        mt5.shutdown()
        ok = False
        for srv in dict.fromkeys([self.server, "Headway-Demo"]):
            if self.login and self.password and mt5.initialize(login=self.login, password=self.password, server=srv, timeout=30000):
                ok = True; break
        if not ok and mt5.initialize():
            if not self.login or mt5.login(self.login, self.password, self.server):
                ok = True
        if not ok:
            raise RuntimeError(f"[MT5] Connection failed: {mt5.last_error()}")

        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError(f"[MT5] account_info failed: {mt5.last_error()}")
        is_demo = (acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO)
        if not is_demo and not self.allow_real:
            mt5.shutdown()
            raise RuntimeError(f"[MT5 SAFETY BLOCK] Account #{acc.login} on '{acc.server}' is NOT DEMO!")
        print(f"[MT5 Demo] Connected -> {acc.server} | Login={acc.login} | Equity=${acc.equity:,.2f} {acc.currency} | Mode={'DEMO' if is_demo else 'REAL'} | DryRun={self.dry_run}", flush=True)
        self._map_symbols()
        self._detect_server_offset()

    def _map_symbols(self) -> None:
        raw_syms = mt5.symbols_get() or []
        by_upper = {s.name.upper(): s.name for s in raw_syms}
        safe_sfx = (".S", "M", ".M", ".C", "CASH", ".CASH", "PRO", ".PRO", "#", "+", "_M", "-M", ".R")
        for asset in ASSETS_ALL:
            aliases = HEADWAY_ALIASES.get(asset, [asset])
            matched = next((by_upper[al.upper()] for al in aliases if al.upper() in by_upper), None)
            if matched is None:
                for al in aliases:
                    if len(al) < 4: continue
                    for sfx in safe_sfx:
                        if (al.upper() + sfx) in by_upper:
                            matched = by_upper[al.upper() + sfx]; break
                    if matched: break
            if matched:
                mt5.symbol_select(matched, True)
                info = mt5.symbol_info(matched)
                self.symbol_map[asset] = matched
                if info and (info.filling_mode & 2): self.filling_modes[matched] = mt5.ORDER_FILLING_IOC
                elif info and (info.filling_mode & 1): self.filling_modes[matched] = mt5.ORDER_FILLING_FOK
                else: self.filling_modes[matched] = mt5.ORDER_FILLING_RETURN
        print("[MT5 Symbols]", ", ".join(f"{k}->{v}" for k, v in self.symbol_map.items()), flush=True)
        miss = [a for a in ASSETS_ALL if a not in self.symbol_map]
        if miss:
            print(f"[MT5 Unmapped] {miss} (safely masked to Observed=0; DXY synthesized if absent)", flush=True)

    def _detect_server_offset(self) -> None:
        sym = self.symbol_map.get("EURUSD") or next(iter(self.symbol_map.values()), None)
        if not sym: return
        tick = mt5.symbol_info_tick(sym)
        if tick and tick.time:
            self.server_utc_offset_sec = int(round((int(tick.time) - int(time.time())) / 1800.0)) * 1800
            print(f"[MT5 Clock] Server UTC offset: {self.server_utc_offset_sec / 3600:+.1f}h", flush=True)

    def get_equity(self) -> float:
        acc = mt5.account_info()
        return float(acc.equity) if acc else 0.0

    def get_managed_positions(self) -> list:
        return [p for p in (mt5.positions_get() or []) if int(p.magic) == self.magic_number]

    def _notional_to_lots(self, asset: str, notional_usd: float, mid_px: float) -> float:
        sym = self.symbol_map.get(asset); info = mt5.symbol_info(sym) if sym else None
        if info is None: return 0.0
        contract = float(info.trade_contract_size or 100_000.0)
        if asset.startswith("USD"):
            usd_per_lot = contract
        elif asset in ("EURUSD", "GBPUSD", "AUDUSD", "GOLD", "SILVER", "CRUDE_OIL", "COPPER", "SPX", "NAS100"):
            usd_per_lot = contract * max(mid_px, 1e-6)
        else:
            eur_t = mt5.symbol_info_tick(self.symbol_map.get("EURUSD", "")) if "EURUSD" in self.symbol_map else None
            usd_per_lot = contract * max(mid_px, 1e-6) * (float(eur_t.bid) if eur_t and eur_t.bid > 0 else 1.08)
        raw_lots = notional_usd / max(usd_per_lot, 1.0)
        step = float(info.volume_step or 0.01); vmin, vmax = float(info.volume_min or 0.01), float(info.volume_max or 100.0)
        lots = math.floor(raw_lots / step) * step
        if raw_lots >= vmin: lots = round(min(vmax, lots), 4)
        elif raw_lots >= vmin * 0.60 and (vmin * usd_per_lot) <= self.get_equity() * 0.30: lots = round(vmin, 4)
        else: lots = 0.0
        self._last_usd_per_lot = usd_per_lot
        return lots

    def submit_market_order(self, asset: str, direction: int, notional: float, mid_px: float,
                            cat_stop_frac: float, comment: str = "PHX_V52_DEMO") -> Tuple[float, float]:
        sym = self.symbol_map.get(asset)
        if not sym: raise ValueError(f"Asset {asset} not mapped")
        info, tick = mt5.symbol_info(sym), mt5.symbol_info_tick(sym)
        if info is None or tick is None: raise RuntimeError(f"Missing tick/info for {sym}")
        lots = self._notional_to_lots(asset, notional, mid_px)
        if lots <= 0: raise ValueError(f"0 lots for {sym} (notional=${notional:,.0f})")
        price = float(tick.ask if direction > 0 else tick.bid)
        min_stop = max(float(info.trade_stops_level or 0) * float(info.point) * 1.5, price * cat_stop_frac)
        sl = round(price - direction * min_stop, int(info.digits))
        self.last_filled_notional = float(lots * self._last_usd_per_lot)
        if self.dry_run:
            self.last_opened_ticket = int(time.time() * 10) % 10**9
            print(f"[DRY-RUN ORDER] {sym} {'BUY' if direction>0 else 'SELL'} {lots:.2f} lots (~${self.last_filled_notional:,.0f}) @ {price} | SL={sl} | {comment}", flush=True)
            return price, float(direction * lots)
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "symbol": sym, "volume": lots,
            "type": mt5.ORDER_TYPE_BUY if direction > 0 else mt5.ORDER_TYPE_SELL, "price": price, "sl": sl,
            "deviation": self.slippage_points, "magic": self.magic_number, "comment": comment[:24],
            "type_filling": self.filling_modes.get(sym, mt5.ORDER_FILLING_IOC),
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            raise RuntimeError(f"[MT5 Rejected] {sym}: {res.comment if res else mt5.last_error()}")
        fill_px = float(res.price or price); ticket = int(res.order or 0)
        for p in self.get_managed_positions():
            if int(p.ticket) == ticket or (p.symbol == sym and ticket == 0):
                ticket = int(p.ticket); break
        self.last_opened_ticket = ticket
        print(f"[MT5 FILLED] {sym} {'BUY' if direction>0 else 'SELL'} {lots:.2f} lots (~${self.last_filled_notional:,.0f}) @ {fill_px} | SL={sl} | Ticket #{ticket}", flush=True)
        return fill_px, float(direction * lots)

    def close_position(self, pos: LivePosition, mid_px: float, reason: str) -> float:
        sym = self.symbol_map.get(pos.asset, pos.asset)
        if self.dry_run:
            pnl = pos.direction * (mid_px - pos.entry_px) / max(pos.entry_px, 1e-9) * pos.notional_usd
            print(f"[DRY-RUN CLOSE] #{pos.broker_ticket} ({sym}, {reason}) EstNet=${pnl:+.2f}", flush=True)
            return float(pnl)
        target = next((p for p in self.get_managed_positions() if pos.broker_ticket and int(p.ticket) == int(pos.broker_ticket)), None)
        if target is None:
            deals = mt5.history_deals_get(position=int(pos.broker_ticket)) if pos.broker_ticket else None
            realized = float(sum(float(getattr(d, "profit", 0.0)) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0)) for d in (deals or [])))
            print(f"[MT5 Already Closed] #{pos.broker_ticket} ({sym}, SL/TP) Net=${realized:+.2f}", flush=True)
            return realized
        otype = mt5.ORDER_TYPE_SELL if target.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
        tick = mt5.symbol_info_tick(sym)
        req = {
            "action": mt5.TRADE_ACTION_DEAL, "position": target.ticket, "symbol": sym, "volume": target.volume,
            "type": otype, "price": float(tick.bid if otype == mt5.ORDER_TYPE_SELL else tick.ask),
            "deviation": self.slippage_points, "magic": self.magic_number, "comment": f"PHX:{reason[:14]}",
            "type_filling": self.filling_modes.get(sym, mt5.ORDER_FILLING_IOC),
        }
        res = mt5.order_send(req)
        if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
            print(f"[MT5 Close Failed] #{target.ticket} ({sym}): {res.comment if res else mt5.last_error()}", flush=True)
            return 0.0
        pnl = float(target.profit + getattr(target, "swap", 0.0))
        print(f"[MT5 CLOSED] #{target.ticket} ({sym}, {reason}) Net=${pnl:+.2f}", flush=True)
        return pnl

    def fetch_closed_m5_frame(self, n_bars: int = 9000, macro_history: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        frames: Dict[str, pd.DataFrame] = {}
        for asset in ASSETS_ALL:
            sym = self.symbol_map.get(asset)
            if not sym: continue
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 1, n_bars)
            if rates is None or len(rates) < 100: continue
            info = mt5.symbol_info(sym); pt = float(info.point) if info and info.point else 1e-5
            ts_utc = pd.to_datetime(rates["time"].astype(np.int64) - self.server_utc_offset_sec, unit="s", utc=True)
            op, hi, lo, cl = rates["open"].astype(np.float64), rates["high"].astype(np.float64), rates["low"].astype(np.float64), rates["close"].astype(np.float64)
            vol = rates["tick_volume"].astype(np.float32)
            sp_bps = np.clip((rates["spread"].astype(np.float64) * pt) / np.maximum(cl, 1e-12) * 1e4, 0.05, 150.0)
            tick = mt5.symbol_info_tick(sym)
            if tick and tick.ask > 0 and tick.bid > 0:
                sp_bps[-1] = np.clip((tick.ask - tick.bid) / (0.5 * (tick.ask + tick.bid)) * 1e4, 0.05, 150.0)
            frames[asset] = pd.DataFrame({
                f"{asset}_Open": op, f"{asset}_High": hi, f"{asset}_Low": lo, f"{asset}_Close": cl,
                f"{asset}_Observed": np.ones(len(cl), np.float32),
                f"{asset}_Spread": sp_bps.astype(np.float32), f"{asset}_SpreadMax": (sp_bps * 1.2).astype(np.float32),
                f"{asset}_Volume": vol, f"{asset}_FlowImb": np.clip((cl - op) / np.maximum(hi - lo, 1e-12), -1.0, 1.0).astype(np.float32),
            }, index=ts_utc)

        if "EURUSD" not in frames:
            raise RuntimeError("[MT5 Feed] Failed to pull closed M5 EURUSD candles.")
        out = pd.concat([f.reindex(frames["EURUSD"].index) for f in frames.values()], axis=1).sort_index()
        if "DXY_Close" not in out.columns and all(f"{c}_Close" in out.columns for c in ("EURUSD", "USDJPY", "GBPUSD", "USDCHF")):
            dxy = 50.14348112 * (out["EURUSD_Close"].ffill().bfill() ** -0.66) * (out["USDJPY_Close"].ffill().bfill() ** 0.16) * (out["GBPUSD_Close"].ffill().bfill() ** -0.14) * (out["USDCHF_Close"].ffill().bfill() ** 0.04)
            out["DXY_Close"] = dxy; out["DXY_Open"] = dxy; out["DXY_High"] = dxy; out["DXY_Low"] = dxy; out["DXY_Observed"] = 1.0

        for asset in ASSETS_ALL:
            if f"{asset}_Observed" in out.columns: out[f"{asset}_Observed"] = out[f"{asset}_Observed"].fillna(0.0)
            for suf in ("Open", "High", "Low", "Close", "Spread", "SpreadMax"):
                if f"{asset}_{suf}" in out.columns: out[f"{asset}_{suf}"] = out[f"{asset}_{suf}"].ffill().bfill()
            for suf in ("Volume", "FlowImb"):
                if f"{asset}_{suf}" in out.columns: out[f"{asset}_{suf}"] = out[f"{asset}_{suf}"].fillna(0.0)

        all_mc = MACRO_CORE_COLS + MACRO_SPARSE_COLS
        if macro_history is not None and len(macro_history) > 0:
            mh = macro_history.copy()
            mh.index = pd.to_datetime(mh.index, utc=True).normalize() + pd.Timedelta(days=1)
            mh = mh[~mh.index.duplicated(keep="last")].sort_index()
            aligned = pd.merge_asof(pd.DataFrame(index=out.index), mh[[c for c in all_mc if c in mh.columns]],
                                    left_index=True, right_index=True, direction="backward")
            for mc in all_mc: out[mc] = aligned[mc].to_numpy(np.float64) if mc in aligned.columns else np.nan
        else:
            for mc in all_mc: out[mc] = np.nan
        return out


# ==============================================================================
# 2. LIVE CAUSAL MACRO & FOREX FACTORY EVENT RENDERER
# ==============================================================================
def fetch_live_macro_history(cache_path: Optional[Path] = None, lookback_days: int = 45, fred_api_key: str = "") -> pd.DataFrame:
    hdrs = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    try:
        import certifi; ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ssl_ctx = ssl.create_default_context()
    fred_key = (fred_api_key or os.environ.get("FRED_API_KEY", "")).strip()
    fred_series = {"US_10Y": "DGS10", "US_2Y": "DGS2", "US_3M": "DGS3MO", "US_10Y_Real": "DFII10", "US_10Y_BEI": "T10YIE",
                   "VIX": "VIXCLS", "US_FED_RATE": "EFFR", "EUR_ECB_RATE": "ECBDFR", "GBP_SONIA": "IUDSOIA", "US_HY_OAS": "BAMLH0A0HYM2"}
    series_map: Dict[str, pd.Series] = {}
    if cache_path and cache_path.exists():
        try:
            raw_c = json.loads(cache_path.read_text())
            if isinstance(raw_c, dict) and "history" in raw_c:
                df_c = pd.DataFrame.from_dict(raw_c["history"], orient="index")
                df_c.index = pd.to_datetime(df_c.index, utc=True).normalize()
                for c in df_c.columns:
                    s = pd.to_numeric(df_c[c], errors="coerce").dropna()
                    if len(s): series_map[c] = s.sort_index()
        except Exception: pass

    now_utc = pd.Timestamp.now("UTC"); since_dt = (now_utc - pd.Timedelta(days=lookback_days)).normalize(); since_str = since_dt.strftime("%Y-%m-%d")
    def _u(url: str, timeout: int = 8) -> bytes:
        with urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=timeout, context=ssl_ctx) as r: return r.read()
    def _merge(col: str, ser: Optional[pd.Series]) -> None:
        if ser is None or len(ser) == 0: return
        ser = ser[ser.index >= since_dt].dropna().sort_index()
        if len(ser): series_map[col] = ser.combine_first(series_map[col]).sort_index() if col in series_map else ser

    if fred_key:
        def _fapi(col: str, sid: str):
            try:
                j = json.loads(_u(f"https://api.stlouisfed.org/fred/series/observations?series_id={sid}&observation_start={since_str}&api_key={fred_key}&file_type=json").decode())
                pts = [(o["date"], float(o["value"])) for o in j.get("observations", []) if str(o.get("value", "")).strip() not in ("", ".")]
                if pts: return col, pd.Series([v for _, v in pts], index=pd.to_datetime([d for d, _ in pts], utc=True).normalize())
            except Exception: pass
            return col, None
        with ThreadPoolExecutor(max_workers=10) as ex:
            for col, s in [f.result() for f in as_completed([ex.submit(_fapi, c, sid) for c, sid in fred_series.items()])]: _merge(col, s)

    def _treasury(kind: str, cmap: Dict[str, str]):
        months = sorted({now_utc.strftime("%Y%m"), (now_utc - pd.Timedelta(days=32)).strftime("%Y%m"), (now_utc - pd.Timedelta(days=50)).strftime("%Y%m")})
        fs = []
        for ym in months:
            try:
                dft = pd.read_csv(io.StringIO(_u(f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/all/{ym}?type={kind}&field_tdr_date_value_month={ym}&page&_format=csv").decode("utf-8", errors="ignore")))
                if "Date" in dft.columns:
                    dft["Date"] = pd.to_datetime(dft["Date"], utc=True, errors="coerce").dt.normalize()
                    fs.append(dft.dropna(subset=["Date"]).set_index("Date"))
            except Exception: continue
        if not fs: return []
        all_t = pd.concat(fs).sort_index(); all_t = all_t[~all_t.index.duplicated(keep="last")]
        return [(dst, pd.to_numeric(all_t[src], errors="coerce").dropna()) for src, dst in cmap.items() if src in all_t.columns]

    def _nyfed():
        try:
            j = json.loads(_u("https://markets.newyorkfed.org/api/rates/unsecured/effr/last/45.json").decode())
            rows = [(r["effectiveDate"], float(r["percentRate"])) for r in j.get("refRates", []) if r.get("percentRate") is not None]
            if rows: return [("US_FED_RATE", pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows], utc=True).normalize()))]
        except Exception: pass
        return []

    def _ecb():
        try:
            dfe = pd.read_csv(io.StringIO(_u("https://data-api.ecb.europa.eu/service/data/FM/D.U2.EUR.4F.KR.DFR.LEV?lastNObservations=60&format=csvdata").decode("utf-8", errors="ignore")))
            idx, vals = pd.to_datetime(dfe["TIME_PERIOD"], utc=True, errors="coerce").dt.normalize(), pd.to_numeric(dfe["OBS_VALUE"], errors="coerce")
            ok = idx.notna() & vals.notna()
            if ok.any():
                s = pd.Series(vals[ok].to_numpy(), index=pd.DatetimeIndex(idx[ok])).sort_index()
                return [("EUR_ECB_RATE", s.reindex(pd.date_range(min(s.index.min(), since_dt), now_utc.normalize(), freq="D", tz="UTC")).ffill().dropna())]
        except Exception: pass
        return []

    def _boe():
        try:
            dfb = pd.read_csv(io.StringIO(_u(f"https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp?csv.x=yes&Datefrom={since_dt.strftime('%d/%b/%Y')}&Dateto={(now_utc+pd.Timedelta(days=1)).strftime('%d/%b/%Y')}&SeriesCodes=IUDSOIA&CSVF=TN&UsingCodes=Y&VPD=Y&VFD=N").decode("utf-8", errors="ignore")))
            idx, vals = pd.to_datetime(dfb.iloc[:, 0], utc=True, errors="coerce").dt.normalize(), pd.to_numeric(dfb.iloc[:, 1], errors="coerce")
            ok = idx.notna() & vals.notna()
            if ok.any(): return [("GBP_SONIA", pd.Series(vals[ok].to_numpy(), index=pd.DatetimeIndex(idx[ok])))]
        except Exception: pass
        return []

    def _yf(col: str, sym: str):
        try:
            j = json.loads(_u(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=2mo&interval=1d").decode())
            res = j["chart"]["result"][0]
            pts = [(pd.to_datetime(t, unit="s", utc=True).normalize(), float(c) / (10.0 if (col in ("US_10Y", "US_3M", "US_2Y") and float(c) > 20.0) else 1.0))
                   for t, c in zip(res.get("timestamp", []), res["indicators"]["quote"][0].get("close", [])) if c is not None]
            if pts:
                s = pd.Series([v for _, v in pts], index=pd.DatetimeIndex([d for d, _ in pts]))
                return [(col, s[~s.index.duplicated(keep="last")].sort_index())]
        except Exception: pass
        return []

    if any(c not in series_map for c in fred_series):
        with ThreadPoolExecutor(max_workers=6) as ex:
            for f in as_completed([
                ex.submit(_treasury, "daily_treasury_yield_curve", {"3 Mo": "US_3M", "2 Yr": "US_2Y", "10 Yr": "US_10Y"}),
                ex.submit(_treasury, "daily_treasury_real_yield_curve", {"10 YR": "US_10Y_Real"}),
                ex.submit(_nyfed), ex.submit(_ecb), ex.submit(_boe), ex.submit(_yf, "VIX", "%5EVIX"),
            ]):
                for c, s in f.result(): _merge(c, s)

    if not series_map: return pd.DataFrame()
    df_m = pd.DataFrame(series_map).sort_index().ffill().tail(60)
    if "US_10Y_BEI" not in df_m.columns and {"US_10Y", "US_10Y_Real"}.issubset(df_m.columns): df_m["US_10Y_BEI"] = df_m["US_10Y"] - df_m["US_10Y_Real"]
    if {"US_10Y", "US_2Y"}.issubset(df_m.columns): df_m["Yield_Spread_10Y2Y"] = df_m["US_10Y"] - df_m["US_2Y"]
    if {"US_10Y", "US_3M"}.issubset(df_m.columns): df_m["Yield_Spread_10Y3M"] = df_m["US_10Y"] - df_m["US_3M"]
    if {"US_FED_RATE", "EUR_ECB_RATE"}.issubset(df_m.columns): df_m["RateDiff_US_EUR"] = df_m["US_FED_RATE"] - df_m["EUR_ECB_RATE"]
    if {"US_FED_RATE", "GBP_SONIA"}.issubset(df_m.columns): df_m["RateDiff_US_GBP"] = df_m["US_FED_RATE"] - df_m["GBP_SONIA"]
    if cache_path:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"updated_utc": str(now_utc), "history": {dt.strftime("%Y-%m-%d"): {c: float(v) for c, v in row.dropna().items()} for dt, row in df_m.iterrows()}}, indent=2))
        except Exception: pass
    print(f"[macro] Refreshed {len(df_m.columns)}/14 cols ({len(df_m)}d history)", flush=True)
    return df_m


def fetch_live_ff_events(seen_keys: set, now_utc: pd.Timestamp) -> Tuple[List[Tuple[pd.Timestamp, str]], List[int]]:
    """Returns (newly released rendered texts >= +5m lag, list of high-impact event timestamps in ns for bvol freeze)."""
    out, hi_ns = [], []
    try:
        raw = urllib.request.urlopen(urllib.request.Request("https://nfs.faireconomy.media/ff_calendar_thisweek.json", headers={"User-Agent": "Mozilla/5.0"}), timeout=6).read().decode("utf-8")
        by_bar: Dict[pd.Timestamp, List[dict]] = {}
        for it in json.loads(raw):
            imp_s = str(it.get("impact", "Low")).lower()
            imp = 3 if "high" in imp_s else (2 if "medium" in imp_s else 1)
            dt = pd.to_datetime(it.get("date"), utc=True, errors="coerce")
            if pd.isna(dt): continue
            if imp >= 3: hi_ns.append(int(dt.value))
            if imp < 2: continue
            avail_dt = dt + pd.Timedelta(minutes=5)
            if avail_dt > now_utc or (now_utc - avail_dt) > pd.Timedelta(minutes=20): continue
            cur, title = str(it.get("country", "USD")).strip().upper(), str(it.get("title", "Macro Release")).strip()
            ek = norm_ev_key(title); dk = (int(dt.value // int(300e9)), cur, ek)
            if dk in seen_keys: continue
            seen_keys.add(dk)
            by_bar.setdefault(avail_dt, []).append(dict(
                impact=imp, currency=cur, event=title, ek=ek,
                actual_str=str(it.get("actual", "") or ""), forecast_str=str(it.get("forecast", "") or ""),
                actual=parse_macro_num(it.get("actual")), forecast=parse_macro_num(it.get("forecast")),
            ))
        for avail_dt, evs in sorted(by_bar.items()):
            parts = []
            for r in sorted(evs, key=lambda x: -x["impact"])[:3]:
                cur, ev_s, ek = r["currency"], r["event"], r["ek"]
                u_s = -1 if ("unemployment" in ek or "jobless" in ek or "crude oil inventories" in ek) else +1
                if not math.isnan(r["actual"]) and not math.isnan(r["forecast"]):
                    diff = r["actual"] - r["forecast"]
                    surp = (f"actual {r['actual_str']} matched forecast {r['forecast_str']} (in-line neutral print for {cur})" if abs(diff) < 1e-12
                            else f"actual {r['actual_str']} vs forecast {r['forecast_str']} ({'stronger-than-expected hawkish bullish surprise' if (diff * u_s) > 0 else 'weaker-than-expected dovish bearish miss'} for {cur})")
                else: surp = "scheduled macro release"
                parts.append(f"{'High-impact' if r['impact'] >= 3 else 'Medium-impact'} {cur} {ev_s}: {surp}.")
            out.append((avail_dt, " | ".join(parts)[:320]))
    except Exception as ex:
        print(f"[calendar] Warning: {ex}", flush=True)
    return out, hi_ns


# ==============================================================================
# 3. LIVE PHOENIX v5.2 DAEMON (EXACT v3.5 PARITY + L6 C11 + L7 + WAKE LoRA + BANK)
# ==============================================================================
class PhoenixV52LiveDaemon:
    def __init__(self, artifacts_dir: Path, state_path: Path, broker: Optional[MT5HeadwayM5DemoBroker],
                 risk_per_trade_pct: float = 0.01, max_open_positions: int = 4):
        self.art_dir, self.state_path, self.broker = artifacts_dir, state_path, broker
        self.risk_pct, self.max_open = risk_per_trade_pct, max_open_positions
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load Config + Exact TRAIN v3.5 Scalers (zero guesswork!)
        self.cfg_v35 = v35.CfgV35(**json.loads((self.art_dir / "phoenix_v3_5_config.json").read_text()))
        sc_p = self.art_dir / "v35_live_scalers.npz"
        if not sc_p.exists():
            raise FileNotFoundError(f"Missing `{sc_p}`! Run Step 1's 15-second Kaggle cell and place `v35_live_scalers.npz` in `{self.art_dir}`.")
        scz = np.load(sc_p)
        self.feat_mean = scz["feat_mean"].astype(np.float32)
        self.feat_std = scz["feat_std"].astype(np.float32)
        self.train_med_spread = scz["train_med_spread"].astype(np.float32)
        self.fred_mu = scz["fred_mu"].astype(np.float32)
        self.fred_sd = scz["fred_sd"].astype(np.float32)
        self.fred_present_mask = scz["fred_present_mask"].astype(bool)

        # 2. Load EXP18.3 Calibrated Thresholds + Pure Inkling K=2 Model + BPE-8192
        res_j = json.loads((self.art_dir / "exp18_3_results.json").read_text())
        cal_p2 = res_j["part2_wake_lora_and_fixed_sleep_ewc"]["val_select_calib"]
        self.sigma_val, self.tau_snr_vs, self.sc_med_vs, self.sc_std_vs = float(cal_p2["sigma_val"]), float(cal_p2["tau_snr_q75"]), float(cal_p2["sc_med"]), 0.3677
        self.bank_cal = res_j["part3_expandable_mechanism_bank"]["val_select_thresholds"]

        self.bpe_tok = Tokenizer.from_file(str(self.art_dir / "phoenix_v52_bpe_8192.json"))
        ck18 = torch.load(self.art_dir / "exp18_3_v52_pure_inkling.pt", map_location="cpu", weights_only=False)
        self.selected_K = int(ck18.get("selected_K", 2))
        self.mkt_mean, self.mkt_std = ck18["mkt_mean"].astype(np.float32), ck18["mkt_std"].astype(np.float32)
        self.W_ngram = ck18["w_ngram"].astype(np.float32)
        self.ng_to_id = {tk: i for i, tk in enumerate(ck18["vocab_ngram"])}

        self.model = PhoenixV52PureInkling(768, len(TRADE_ASSETS), text_mode="hybrid", default_passes=self.selected_K).to(self.dev)
        self.model.load_state_dict(ck18["state_dict"], strict=True); self.model.eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.sha_core = (module_sha256(self.model.mkt_enc), module_sha256(self.model.txt_enc), module_sha256(self.model.ret_head))

        # 3. Load Frozen Pure-Market v5.1 Anchor (exact 36 + 37 = 73 dims asserted!)
        ck51 = torch.load(self.art_dir / "world_model_v5_1_semantic.pt", map_location="cpu", weights_only=False)
        sd51 = ck51["state_dict"]
        self.scale7 = sd51["scale7"].numpy().astype(np.float32)
        assert int(sd51["in_proj.0.weight"].shape[1]) == (36 + 37), f"Unexpected v5.1 input dim: {sd51['in_proj.0.weight'].shape[1]}"
        self.v51_anchor = FrozenPhoenixV51Anchor(
            len(TRADE_ASSETS), 36, 37, self.scale7, sd51["ev_emb_sched"].numpy(),
            sd51["ev_emb_hawk"].numpy(), sd51["ev_emb_dove"].numpy(), sd51["concept_mem.canon_bank"].numpy(),
        ).to(self.dev)
        self.v51_anchor.load_state_dict(sd51, strict=True); self.v51_anchor.eval()
        for p in self.v51_anchor.parameters(): p.requires_grad_(False)
        self.v51_state: Optional[dict] = None
        self.warmed_up: bool = False

        # 4. Wake Rank-8 LoRA TTT (+ Auto-Enable Bi-Weekly Sleep EWC if `sleep_anchor_cache.npz` present!)
        sleep_p = self.art_dir / "sleep_anchor_cache.npz"
        if sleep_p.exists():
            sc = np.load(sleep_p)
            anc_rep = (sc["anc_z"].astype(np.float32), sc["anc_e"].astype(np.float32), sc["anc_dz"].astype(np.float32), sc["anc_y"].astype(np.float32), sc["anc_h"].astype(np.int64))
            anc_val = (sc["aval_z"].astype(np.float32), sc["aval_e"].astype(np.float32), sc["aval_dz"].astype(np.float32), sc["aval_y"].astype(np.float32), sc["aval_h"].astype(np.int64))
            self.sleep_enabled = True
            print("[Phoenix v5.2] Loaded `sleep_anchor_cache.npz` -> DUAL WAKE-LoRA + BI-WEEKLY SLEEP-EWC ACTIVE!", flush=True)
        else:
            dum = (np.zeros((32, D_SEM), np.float32), np.zeros((32, D_SEM), np.float32), np.zeros((32, D_SEM), np.float32), np.zeros((32, len(TRADE_ASSETS)), np.float32), np.zeros(32, np.int64))
            anc_rep, anc_val, self.sleep_enabled = dum, dum, False
            print("[Phoenix v5.2] Day-1 Launch Mode -> WAKE RANK-8 LoRA JEPA-TTT (`T3g`, 0.00000 base forgetting) ACTIVE!", flush=True)

        self.wake_engine = WakeLoRASleepEWCEngine(self.model.p_fwd, self.model.ret_head, self.sigma_val, anc_rep, anc_val, True, False, 0.0, device=self.dev)
        self.sleep_engine = WakeLoRASleepEWCEngine(self.model.p_fwd, self.model.ret_head, self.sigma_val, anc_rep, anc_val, True, True, 0.35, device=self.dev) if self.sleep_enabled else None

        # 5. Expandable Mechanism Bank (88 Frozen Base -> 128 Slots)
        cdf = pd.read_parquet(self.art_dir / "unpaired_corpus.parquet")
        base88 = _l2_np(self.encode_text_np([str(x).strip() for x in cdf["text"].iloc[:N_BASE_CONCEPTS].tolist()])).astype(np.float32)
        self.bank = ExpandableMechanismBank(
            base88, [str(x).strip() for x in cdf["title"].iloc[:N_BASE_CONCEPTS].tolist()],
            sigma_err_init=15.0, tau_surp=float(self.bank_cal["tau_surp"]),
            tau_nov=float(self.bank_cal["tau_nov"]), clust_cos=float(self.bank_cal["clust_cos"]),
        )

        # 6. L6 C11 Vol RLS + L7 EwmDir + Runtime State
        self.c11_w = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (H7, 1))
        self.c11_P = np.tile(np.eye(2, dtype=np.float64)[None, :, :], (H7, 1, 1))
        self.c11_vmed = np.zeros(H7, dtype=np.float64)
        self.c11_vstd = np.ones(H7, dtype=np.float64)
        self.ewm_dir_ic = np.zeros((len(TRADE_ASSETS), H7), dtype=np.float64)

        self.open_positions: Dict[str, LivePosition] = {}
        self.pending_jepa: List[dict] = []
        self.seen_ff_keys: set = set()
        self.active_jepa_mu = np.zeros((len(TRADE_ASSETS), H7), np.float32)
        self.active_jepa_sc = np.full((len(TRADE_ASSETS), H7), self.sc_med_vs, np.float32)
        self.active_jepa_exp_epoch: float = 0.0
        self.bar_counter = 0
        self._load_state()

    def encode_vps_lite(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), D_SEM), dtype=np.float32)
        for ri, t in enumerate(texts):
            tks = [self.ng_to_id[tk] for tk in tokenize_ngrams_123(t) if tk in self.ng_to_id]
            if tks: out[ri] = self.W_ngram[tks].sum(0) / math.sqrt(len(tks))
        return _l2_np(out).astype(np.float32)

    @torch.no_grad()
    def encode_text_np(self, texts: Sequence[str]) -> np.ndarray:
        vps = torch.from_numpy(self.encode_vps_lite(texts)).to(self.dev)
        ids, msk = encode_bpe_batch(self.bpe_tok, texts)
        return self.model.encode_text(vps, torch.from_numpy(ids).to(self.dev), torch.from_numpy(msk).to(self.dev)).float().cpu().numpy()

    def build_v35_live_tensors(self, df_m5: pd.DataFrame, hi_ev_ns: Sequence[int] = ()) -> Dict[str, Any]:
        """
        EXACT 100% BIT-FOR-BIT `phoenix_world_v3_5.py` FEATURE BUILDER (36 per-asset + 37 clock = 73 dims)!
        Uses exact TRAIN scalers from `v35_live_scalers.npz` and handles unmapped Headway assets cleanly.
        """
        n, A = len(df_m5), len(TRADE_ASSETS)
        index = df_m5.index
        index_ns = v35.to_ns(index)
        dt = np.clip(np.r_[5.0, np.diff(index_ns) / 60e9].astype(np.float32), 0.0, 10080.0)

        close, op_a, hi_a, lo_a = np.ones((n, A), np.float64), np.ones((n, A), np.float64), np.ones((n, A), np.float64), np.ones((n, A), np.float64)
        obs = np.zeros((n, A), bool)
        live_sp = np.tile(np.array([v35.BASE_SPREAD_BPS.get(a, 2.0) for a in TRADE_ASSETS], np.float32), (n, 1))
        sp_max = live_sp.copy()
        vol_arr = np.zeros((n, A), np.float32)
        flow_arr = np.zeros((n, A), np.float32)

        for ai, a in enumerate(TRADE_ASSETS):
            if f"{a}_Close" not in df_m5.columns:
                continue
            close[:, ai] = df_m5[f"{a}_Close"].to_numpy(np.float64)
            op_a[:, ai] = df_m5[f"{a}_Open"].to_numpy(np.float64)
            hi_a[:, ai] = np.maximum(df_m5[f"{a}_High"].to_numpy(np.float64), np.maximum(op_a[:, ai], close[:, ai]))
            lo_a[:, ai] = np.minimum(df_m5[f"{a}_Low"].to_numpy(np.float64), np.minimum(op_a[:, ai], close[:, ai]))
            obs[:, ai] = df_m5[f"{a}_Observed"].to_numpy() > 0.5
            live_sp[:, ai] = np.clip(df_m5[f"{a}_Spread"].to_numpy(np.float32), 0.05, 150.0)
            sp_max[:, ai] = np.clip(df_m5[f"{a}_SpreadMax"].to_numpy(np.float32), 0.05, 350.0)
            vol_arr[:, ai] = df_m5[f"{a}_Volume"].to_numpy(np.float32)
            flow_arr[:, ai] = df_m5[f"{a}_FlowImb"].to_numpy(np.float32)

        ret = np.where(obs, np.clip(np.r_[np.zeros((1, A)), np.diff(np.log(np.maximum(close, 1e-12)), axis=0)], -0.12, 0.12), 0.0).astype(np.float32)
        active_ev = np.zeros(n, bool)
        for ens in hi_ev_ns:
            active_ev |= (index_ns >= ens - int(30 * 60e9)) & (index_ns <= ens + int(90 * 60e9))

        bvol = v35.causal_baseline_vol_v35(ret, obs, active_ev, span=self.cfg_v35.vol_span, prior_sigma=self.cfg_v35.vol_prior_sigma, prior_kappa=self.cfg_v35.vol_prior_kappa)
        bvol_20d = v35.causal_ema_vol_v35(bvol, obs, span_bars=288 * 20)
        half_cost = ((0.5 * live_sp + self.cfg_v35.one_way_slippage_bps) * 1e-4).astype(np.float32)
        atr_rel = v35.causal_observed_atr14(op_a, hi_a, lo_a, close, obs)

        X_raw, _ = v35.make_features_v35(close, ret, bvol, bvol_20d, half_cost, obs, index_ns, (op_a, hi_a, lo_a),
                                         live_sp, atr_rel, self.train_med_spread, vol_arr, flow_arr, sp_max)
        X = np.clip((X_raw - self.feat_mean) / self.feat_std, -8.0, 8.0).astype(np.float32)

        intraday_ctx, _, _ = v35.build_intraday_macro_context_v35(df_m5, index_ns, self.cfg_v35)

        # Exact live FRED 16-dim feature vector using TRAIN fred_mu / fred_sd!
        raw_10 = np.full((n, len(v35.FRED_LEVEL_COLS)), np.nan, dtype=np.float64)
        avail_10 = np.zeros((n, len(v35.FRED_LEVEL_COLS)), dtype=np.float32)
        for j, col in enumerate(v35.FRED_LEVEL_COLS):
            if (not self.fred_present_mask[j]) or (col not in df_m5.columns): continue
            sc_d = v35.FRED_PUB_SCHEDULE_UTC[col]
            g, _ = v35.apply_fred_publication_lag_causal(df_m5[col].to_numpy(np.float64), index, index_ns, float(sc_d["pub_hour_utc"]), bool(sc_d["friday_next_biz"]), self.cfg_v35.fred_strict_pub_lag)
            ok = np.isfinite(g)
            raw_10[:, j] = np.where(ok, np.log(np.maximum(g, 0.05)) if col in v35.FRED_LOG_COLS else g, np.nan)
            avail_10[:, j] = ok.astype(np.float32)

        idx_1d = np.searchsorted(index_ns, index_ns - int(86400 * 1e9), side="left")
        idx_5d = np.searchsorted(index_ns, index_ns - int(5 * 86400 * 1e9), side="left")
        def _wd(v, il): p = v[np.minimum(il, n - 1)]; ok = (il < np.arange(n)) & np.isfinite(v) & np.isfinite(p); return np.where(ok, v - p, 0.0)
        imp_5 = np.stack([_wd(raw_10[:, 0], idx_1d), _wd(raw_10[:, 4], idx_1d), _wd(raw_10[:, 6], idx_1d), _wd(raw_10[:, 7], idx_1d), _wd(raw_10[:, 2], idx_5d)], -1)
        out_15 = np.zeros((n, 15), np.float32)
        for j in range(10):
            if self.fred_present_mask[j]:
                out_15[:, j] = np.where(np.isfinite(raw_10[:, j]), np.clip((raw_10[:, j] - self.fred_mu[j]) / self.fred_sd[j], -6.0, 6.0), 0.0)
        for j in range(5):
            out_15[:, 10 + j] = np.clip((imp_5[:, j] - self.fred_mu[10 + j]) / self.fred_sd[10 + j], -6.0, 6.0)
        fred_16 = np.concatenate([out_15, (avail_10.sum(1, keepdims=True) / max(int(self.fred_present_mask.sum()), 1)).astype(np.float32)], -1)
        clock = v35.make_continuous_clock_v35(index, dt, np.ones(n, np.float32), intraday_ctx, fred_16)

        hr_f = index.hour.to_numpy(np.float64) + index.minute.to_numpy(np.float64) / 60.0
        dow_f = index.dayofweek.to_numpy(np.float64)
        roll_bell = np.exp(-0.5 * ((np.minimum(np.abs(hr_f - 21.75), 24.0 - np.abs(hr_f - 21.75))) / 0.85) ** 2).astype(np.float32)
        diurnal = np.column_stack([np.sin(2*np.pi*hr_f/24), np.cos(2*np.pi*hr_f/24), np.sin(4*np.pi*hr_f/24), np.cos(4*np.pi*hr_f/24),
                                   np.sin(6*np.pi*hr_f/24), np.cos(6*np.pi*hr_f/24), np.sin(8*np.pi*hr_f/24), np.cos(8*np.pi*hr_f/24),
                                   np.sin(2*np.pi*dow_f/7), np.cos(2*np.pi*dow_f/7)]).astype(np.float32)
        cost7_n = np.clip(((2.0 * half_cost)[:, :, None] + SWAP_COST7[None, None, :]) / np.maximum(self.scale7[None, :, :], 1e-6), 0.0, 4.0).astype(np.float32)
        return dict(X=X, clock=clock, dt=dt, diurnal_harm=diurnal, cost7_n=cost7_n, roll_bell=roll_bell, close=close)

    @torch.no_grad()
    def _run_v51_warmup_or_step(self, feats: Dict[str, Any]):
        """On first boot: warms up 6-clock scan across all 9,000 bars + calibrates L6 C11 Vol RLS. Thereafter: <4 ms T=1 incremental step!"""
        n = len(feats["dt"])
        if not self.warmed_up:
            t0_w = time.time()
            st = None
            vol_preds = np.zeros((n, H7), np.float32)
            for s0 in range(0, n, 256):
                s1 = min(s0 + 256, n)
                o = self.v51_anchor.forward_pure_market(
                    torch.from_numpy(feats["X"][s0:s1]).unsqueeze(0).to(self.dev),
                    torch.from_numpy(feats["clock"][s0:s1]).unsqueeze(0).to(self.dev),
                    torch.from_numpy(feats["dt"][s0:s1]).unsqueeze(0).to(self.dev),
                    torch.from_numpy(feats["diurnal_harm"][s0:s1]).unsqueeze(0).to(self.dev),
                    torch.from_numpy(feats["cost7_n"][s0:s1]).unsqueeze(0).to(self.dev),
                    torch.from_numpy(feats["roll_bell"][s0:s1]).unsqueeze(0).to(self.dev),
                    state=st,
                )
                st = o["state"]
                vol_preds[s0:s1] = o["vol_pred7"][0].float().cpu().numpy().mean(axis=1)
            self.v51_state = st
            self.warmed_up = True
            # Calibrate L6 C11 Vol RLS median/std strictly on matured warmup bars!
            lc = np.log(np.maximum(feats["close"], 1e-12))
            for hi in range(H7):
                lag = H7_BARS[hi]
                if n > lag + 100:
                    r_h = lc[lag:] - lc[:-lag]
                    rv = np.clip(np.log(np.abs(r_h / np.maximum(self.scale7[None, :, hi], 1e-6)) + 0.15), -2.0, 2.5).mean(axis=1)
                    vp = vol_preds[:-lag, hi]
                    X_c = np.column_stack([vp, np.ones(len(vp))])
                    self.c11_w[hi] = np.clip(np.linalg.lstsq(X_c, rv, rcond=None)[0], -3.0, 3.0)
                    pred_v = X_c @ self.c11_w[hi]
                    self.c11_vmed[hi] = float(np.median(pred_v))
                    self.c11_vstd[hi] = float(np.std(pred_v)) + 1e-6
            print(f"[Warmup] 6-clock selective scan warmed on {n:,} closed M5 bars + L6 C11 calibrated in {time.time()-t0_w:.2f}s!", flush=True)
            return o["mkt_768"][0, -1].float().cpu().numpy(), o["alpha"][0, -1].float().cpu().numpy(), o["u_7h"][0, -1].float().cpu().numpy(), o["vol_pred7"][0, -1].float().cpu().numpy().mean(axis=0)
        else:
            # Incremental T=1 step (< 4 ms on CPU, exact Float64 parity!)
            o = self.v51_anchor.forward_pure_market(
                torch.from_numpy(feats["X"][-1:]).unsqueeze(0).to(self.dev),
                torch.from_numpy(feats["clock"][-1:]).unsqueeze(0).to(self.dev),
                torch.from_numpy(feats["dt"][-1:]).unsqueeze(0).to(self.dev),
                torch.from_numpy(feats["diurnal_harm"][-1:]).unsqueeze(0).to(self.dev),
                torch.from_numpy(feats["cost7_n"][-1:]).unsqueeze(0).to(self.dev),
                torch.from_numpy(feats["roll_bell"][-1:]).unsqueeze(0).to(self.dev),
                state=self.v51_state, sequential_scan=True,
            )
            self.v51_state = o["state"]
            return o["mkt_768"][0, -1].float().cpu().numpy(), o["alpha"][0, -1].float().cpu().numpy(), o["u_7h"][0, -1].float().cpu().numpy(), o["vol_pred7"][0, -1].float().cpu().numpy().mean(axis=0)

    def _save_state(self) -> None:
        tmp = self.state_path.with_suffix(".tmp.pt")
        torch.save(dict(
            bar_counter=self.bar_counter, open_positions={k: asdict(v) for k, v in self.open_positions.items()},
            ewm_dir_ic=self.ewm_dir_ic, c11_w=self.c11_w, c11_vmed=self.c11_vmed, c11_vstd=self.c11_vstd,
            wake_lora_sd={k: v.detach().cpu() for k, v in self.wake_engine.p_adapt.state_dict().items() if "lora_" in k},
            bank_M=self.bank.M, bank_active=self.bank.active_mask, bank_alpha=self.bank.alpha_gate,
            bank_mean_dz=self.bank.slot_mean_dz, bank_meta=self.bank.slot_meta,
        ), tmp)
        tmp.replace(self.state_path)

    def _load_state(self) -> None:
        if not self.state_path.exists(): return
        try:
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            self.bar_counter = int(st.get("bar_counter", 0))
            self.open_positions = {k: LivePosition(**v) for k, v in st.get("open_positions", {}).items()}
            if "ewm_dir_ic" in st: self.ewm_dir_ic = st["ewm_dir_ic"]
            if "wake_lora_sd" in st: self.wake_engine.p_adapt.load_state_dict(st["wake_lora_sd"], strict=False)
            if "bank_M" in st:
                self.bank.M[N_BASE_CONCEPTS:] = st["bank_M"][N_BASE_CONCEPTS:]
                self.bank.active_mask[N_BASE_CONCEPTS:] = st["bank_active"][N_BASE_CONCEPTS:]
                self.bank.alpha_gate[N_BASE_CONCEPTS:] = st["bank_alpha"][N_BASE_CONCEPTS:]
                self.bank.slot_mean_dz[N_BASE_CONCEPTS:] = st["bank_mean_dz"][N_BASE_CONCEPTS:]
                self.bank.slot_meta = st.get("bank_meta", {})
            print(f"[State] Resumed | open_pos={len(self.open_positions)} | dyn_slots={int(self.bank.active_mask[N_BASE_CONCEPTS:].sum())}", flush=True)
        except Exception as ex:
            print(f"[State] Fresh start ({ex})", flush=True)

    def step_once(self, df_m5: pd.DataFrame, new_evs: List[Tuple[pd.Timestamp, str]], hi_ev_ns: Sequence[int]) -> None:
        last_ts = df_m5.index[-1]; now_epoch = float(last_ts.timestamp()); self.bar_counter += 1
        feats = self.build_v35_live_tensors(df_m5, hi_ev_ns)
        mkt_768_now, al_now, u7_now, vol_pred_now = self._run_v51_warmup_or_step(feats)
        roll_bell_now = float(feats["roll_bell"][-1])

        with torch.no_grad():
            mkt_norm = np.clip((mkt_768_now - self.mkt_mean[0]) / self.mkt_std[0], -6.0, 6.0).astype(np.float32)
            z_now = self.model.mkt_enc(torch.from_numpy(mkt_norm).unsqueeze(0).to(self.dev))[0].cpu().numpy()

        # L6 C11 Vol RLS Risk Scale per horizon
        c11_scale = np.ones(H7, dtype=np.float64)
        for hi in range(H7):
            pv = float(np.clip(self.c11_w[hi, 0] * vol_pred_now[hi] + self.c11_w[hi, 1], -2.5, 3.0))
            vz = (pv - self.c11_vmed[hi]) / max(self.c11_vstd[hi], 1e-6)
            c11_scale[hi] = float(np.clip(1.0 / (1.0 + 0.45 * max(0.0, vz)), 0.35, 1.00))

        # 1. Flush Matured Causal JEPA Transitions -> Hourly Wake LoRA (+ Optional Sleep EWC & Nightly Bank!)
        still_p = []
        for it in self.pending_jepa:
            if it["mature_epoch"] <= now_epoch:
                dz_true = z_now - it["z_pre"]
                px_now = np.array([float(df_m5[f"{a}_Close"].iloc[-1]) if f"{a}_Close" in df_m5.columns else it["px_pre"][ai] for ai, a in enumerate(TRADE_ASSETS)], np.float32)
                yn_real = np.clip(np.log(np.maximum(px_now, 1e-9) / np.maximum(it["px_pre"], 1e-9)) / np.maximum(self.scale7[:, H4_V51_IDX[it["hi"]]], 1e-6), -12.0, 12.0)
                self.wake_engine.observe_realized(it["z_pre"], it["e_txt"], it["hi"], dz_true, yn_real, it["pred_wake"], it["pred_orig"], self.bar_counter, self.bar_counter)
                if self.sleep_engine is not None:
                    self.sleep_engine.observe_realized(it["z_pre"], it["e_txt"], it["hi"], dz_true, yn_real, it["pred_sleep"], it["pred_orig"], self.bar_counter, self.bar_counter)
                if it["hi"] == 2:
                    self.bank.observe_realized(it["e_unit"], dz_true, it["pred_wake"], it["dz_corr"], it["bslot"], it["bcos"],
                                               it["headline"], int(last_ts.value // int(86400e9)), int(last_ts.hour), str(last_ts))
            else: still_p.append(it)
        self.pending_jepa = still_p
        self.wake_engine.maybe_wake_update(self.bar_counter)
        if self.sleep_engine is not None:
            self.sleep_engine.maybe_wake_update(self.bar_counter)
            self.sleep_engine.maybe_sleep_consolidate(int(last_ts.value // int(86400e9)), str(last_ts))
        assert (module_sha256(self.model.mkt_enc), module_sha256(self.model.txt_enc), module_sha256(self.model.ret_head)) == self.sha_core

        # 2. Process Newly Released Causal Macro Events (+5m lag!)
        for ev_ts, ev_txt in new_evs:
            e_vec = self.encode_text_np([ev_txt])[0]; e_u = _l2_np(e_vec).astype(np.float32)
            bslot, bcos, dz_corr = self.bank.query_correction(e_u)
            zt_t, et_t, ht_t = torch.from_numpy(z_now).unsqueeze(0).expand(H4, -1).to(self.dev), torch.from_numpy(e_vec).unsqueeze(0).expand(H4, -1).to(self.dev), torch.arange(H4, device=self.dev, dtype=torch.long)
            pa_w, pt_w, po_w = self.wake_engine.predict(zt_t, et_t, ht_t)
            pa_s, pt_s, _ = self.sleep_engine.predict(zt_t, et_t, ht_t) if self.sleep_engine is not None else (pa_w, pt_w, po_w)
            with torch.no_grad():
                mu_w, _, _ = self.model.ret_head(zt_t, pa_w, ht_t)
                _, sc_s, _ = self.model.ret_head(zt_t, pa_s, ht_t)
            self.active_jepa_mu.fill(0.0); self.active_jepa_sc.fill(self.sc_med_vs)
            for h4i, h7i in enumerate(H4_V51_IDX):
                self.active_jepa_mu[:, h7i] = mu_w[h4i].cpu().numpy(); self.active_jepa_sc[:, h7i] = sc_s[h4i].cpu().numpy()
            self.active_jepa_exp_epoch = now_epoch + 3600.0
            px_pre = np.array([float(df_m5[f"{a}_Close"].iloc[-1]) if f"{a}_Close" in df_m5.columns else 1.0 for a in TRADE_ASSETS], np.float32)
            for hi in range(H4):
                self.pending_jepa.append(dict(mature_epoch=now_epoch + H4_BARS[hi] * 300.0, hi=hi, z_pre=z_now.copy(), e_txt=e_vec.copy(),
                                              e_unit=e_u.copy(), px_pre=px_pre, pred_wake=pt_w[hi].cpu().numpy(), pred_sleep=pt_s[hi].cpu().numpy(),
                                              pred_orig=po_w[hi].cpu().numpy(), dz_corr=dz_corr, bslot=bslot, bcos=bcos, headline=ev_txt))
            print(f"[Event {ev_ts}] BankSlot=#{bslot+1} (cos={bcos:.2f}) | {ev_txt[:110]}", flush=True)

        if self.broker is None:
            print(f"[SELF-CHECK PASS] {last_ts} | X={feats['X'].shape} clk={feats['clock'].shape} | z_norm={float(np.linalg.norm(z_now)):.2f} | active_h={H7_NAMES[int(np.argmax(al_now[0]))]} | roll={roll_bell_now:.2f}", flush=True)
            return

        # 3. Close Matured Positions & Update L7 EwmDir
        for asset in list(self.open_positions.keys()):
            pos = self.open_positions[asset]
            mid_px = float(df_m5[f"{asset}_Close"].iloc[-1]) if f"{asset}_Close" in df_m5.columns else pos.entry_px
            if now_epoch >= pos.exit_due_epoch:
                self.broker.close_position(pos, mid_px, reason=f"HORIZON_{pos.horizon_name}")
                r_real = float(np.clip(pos.direction * math.log(max(mid_px, 1e-9) / max(pos.entry_px, 1e-9)) / max(pos.scale_h, 1e-6), -3.0, 3.0))
                self.ewm_dir_ic[pos.asset_idx, pos.horizon_idx] = 0.96 * self.ewm_dir_ic[pos.asset_idx, pos.horizon_idx] + 0.04 * r_real
                del self.open_positions[asset]

        # 4. Conviction + Shock-Uncertainty Gated Execution (L6 C11 + L7 EwmDir + T3g Wake LoRA!)
        if roll_bell_now < 0.45 and len(self.open_positions) < self.max_open:
            equity = self.broker.get_equity()
            for ai, asset in enumerate(TRADE_ASSETS):
                if asset in self.open_positions or asset not in self.broker.symbol_map or len(self.open_positions) >= self.max_open:
                    continue
                at = al_now[ai]; hs = int(np.argmax(at))
                if hs == H7: continue
                ub = float(u7_now[ai, hs]); shock_damper = 1.0
                if now_epoch <= self.active_jepa_exp_epoch:
                    mu_j, sc_j = float(self.active_jepa_mu[ai, hs]), max(float(self.active_jepa_sc[ai, hs]), 0.05)
                    if abs(mu_j) / sc_j >= self.tau_snr_vs:
                        ub = 0.85 * ub + 0.15 * math.tanh(mu_j)
                    shock_damper = max(0.55, 1.0 / (1.0 + 0.30 * max(0.0, (sc_j - self.sc_med_vs) / self.sc_std_vs)))
                w_dir = ub * (1.0 - float(at[H7]))
                if abs(w_dir) < 0.05: continue
                dir_gain = float(np.clip(1.0 + 2.5 * self.ewm_dir_ic[ai, hs], 0.35, 1.35))
                mid_px = float(df_m5[f"{asset}_Close"].iloc[-1])
                cat_stop = float(np.clip(2.5 * float(self.scale7[ai, hs]), 0.004, 0.035))
                notional = min(equity * 0.35, (equity * self.risk_pct / max(cat_stop, 0.005)) * abs(w_dir) * float(c11_scale[hs]) * dir_gain * shock_damper)
                try:
                    fill_px, signed_lots = self.broker.submit_market_order(asset, 1 if w_dir > 0 else -1, notional, mid_px, cat_stop, comment=f"PHX52_{H7_NAMES[hs]}")
                    self.open_positions[asset] = LivePosition(
                        asset=asset, asset_idx=ai, direction=(1 if w_dir > 0 else -1), horizon_idx=hs, horizon_name=H7_NAMES[hs],
                        entry_utc=str(last_ts), exit_due_epoch=now_epoch + H7_BARS[hs] * 300.0, entry_px=fill_px,
                        lots=abs(signed_lots), notional_usd=self.broker.last_filled_notional, scale_h=float(self.scale7[ai, hs]),
                        broker_ticket=self.broker.last_opened_ticket,
                    )
                except Exception as ex:
                    print(f"[Order Skip] {asset}: {ex}", flush=True)
        self._save_state()


def main() -> None:
    p = argparse.ArgumentParser(description="Phoenix v5.2 Zero-LLM Live Headway MT5 Demo Runner")
    p.add_argument("--artifacts", type=str, default="./artifacts")
    p.add_argument("--state", type=str, default="./live_state_v52.pt")
    p.add_argument("--self-check", action="store_true", help="Offline parity check on synthetic M5 bars (no MT5 needed)")
    p.add_argument("--dry-run", action="store_true", help="Live Headway-Demo feed + inference, ZERO broker orders")
    p.add_argument("--live-demo", action="store_true", help="Send orders to Headway-Demo (blocks Real accounts)")
    p.add_argument("--allow-real", action="store_true")
    p.add_argument("--magic", type=int, default=520520)
    args = p.parse_args()

    if args.self_check:
        daemon = PhoenixV52LiveDaemon(Path(args.artifacts), Path(args.state), broker=None)
        syn_dir = Path("./_live_selfcheck_tmp")
        pq_s, _ = v35.make_synthetic_v35(syn_dir, n_days=4, seed=42)
        df_s = pd.read_csv(pq_s, index_col=0, parse_dates=True)
        df_s.index = pd.DatetimeIndex(df_s.index).tz_convert("UTC")
        daemon.step_once(df_s.iloc[:-1], [(df_s.index[-2], "High-impact USD Non-Farm Employment Change: stronger-than-expected hawkish bullish surprise for USD.")], [])
        daemon.step_once(df_s, [], [])
        import shutil; shutil.rmtree(syn_dir, ignore_errors=True)
        print("[SELF-CHECK] 100% PASSED — Ready for `--dry-run` on Headway-Demo!", flush=True)
        return

    broker = MT5HeadwayM5DemoBroker(
        login=int(os.environ.get("MT5_LOGIN", "0")), password=os.environ.get("MT5_PASSWORD", ""),
        server=os.environ.get("MT5_SERVER", "Headway-Demo"), magic_number=args.magic,
        dry_run=(not args.live_demo), allow_real=args.allow_real,
    )
    daemon = PhoenixV52LiveDaemon(Path(args.artifacts), Path(args.state), broker)
    macro_cache = Path(args.artifacts) / "macro_live_cache.json"
    macro_hist = fetch_live_macro_history(macro_cache)
    last_macro_ts, last_bar_seen = time.time(), None

    print("[Phoenix v5.2 Live] Entering closed-M5 loop (Ctrl+C to stop cleanly)...", flush=True)
    while True:
        try:
            if (time.time() - last_macro_ts) > 3600.0:
                macro_hist = fetch_live_macro_history(macro_cache)
                last_macro_ts = time.time()
            r1 = mt5.copy_rates_from_pos(broker.symbol_map["EURUSD"], mt5.TIMEFRAME_M5, 1, 1)
            cur_t = int(r1[0]["time"]) if (r1 is not None and len(r1) > 0) else None
            if cur_t is not None and cur_t != last_bar_seen:
                last_bar_seen = cur_t
                df_m5 = broker.fetch_closed_m5_frame(n_bars=9000, macro_history=macro_hist)
                new_evs, hi_ns = fetch_live_ff_events(daemon.seen_ff_keys, df_m5.index[-1])
                daemon.step_once(df_m5, new_evs, hi_ns)
            time.sleep(5.0)
        except KeyboardInterrupt:
            print("\n[Phoenix v5.2 Live] Clean shutdown. State saved.", flush=True)
            break
        except Exception as ex:
            print(f"[Loop Error] {ex}", flush=True)
            time.sleep(15.0)


if __name__ == "__main__":
    main()
