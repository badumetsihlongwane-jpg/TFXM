#!/usr/bin/env python3
# ======================================================================================
# PHOENIX-WORLD v3.5 — CAUSAL MARKET BELIEF REVISION, COHERENT UNCERTAINTY &
#                      PROBABILISTIC FIRST-PASSAGE OPPORTUNITY WORLD MODEL
#                      (ZERO HARDCODED BLOCKING | PRIORITY-ZERO LEAKAGE-FREE)
#
# Built directly from the deep forensic audit of PHOENIX-WORLD v3.4:
#   Priority Zero (Leakage & Data Validity Overhaul):
#     - Strictly past-only conjugate volatility warm-up on OBSERVED bars only (zero future var[:288]).
#     - Unified wall-clock elapsed-time, observed-only target alignment across all horizons
#       (5m, 15m, 30m, 1h, 4h, 24h), including bar t_fill in MFE/MAE & exact bid/ask returns.
#     - Per-series real-world FRED UTC publication-time schedule (D+1 release hours & Monday
#       gating for Friday prints; zero leading-NaN backward fill!).
#     - Event release-bar (t=0m) in-flight scheduled visibility with strict +5m actual lag
#       (violations=0) & structural isolation of oracle counterfactual diagnostics.
#     - Observed-only ATR14, Volume EMAs, FlowImb, Cross-Sectional features & future corr/vol.
#     - Machine-readable `leakage_audit_report.json` + automated future-mutation verification.
#
#   Core v3.5 Architectural Improvements (Preserving v3.4 Foundation & Lightweight Budget):
#     1. Coherent 5-Component Uncertainty Decomposition (zero double-counting!):
#        - Aleatoric + Epistemic via Law-of-Total-Variance 3-member Student-t ensemble + refinement spread.
#        - Regime uncertainty from Neural HMM entropy & transition hazard.
#        - Distribution-shift / OOD uncertainty from causal latent Mahalanobis + realized surprise
#          + Counterfactual TailRisk + reliability calibration head.
#        - Execution uncertainty (bps) from next-bar spread/slippage expansion head.
#        - Online conformal PI calibration targeting 80% coverage accurately.
#     2. Aligned Cross-Horizon Reasoning + Market Belief Revision Module:
#        - Shared semantic projection across the 4 independent clocks + transient-shock detector.
#        - Streaming Bayesian log-odds belief revision over 4 competing explanations
#          {Noise, BullOpp, BearOpp, Deteriorating/Trap} with EXACT 5-channel additive
#          evidence attribution (Momentum, Multi-Horizon, Cross-Asset, Macro/Event, Vol/Regime)
#          and competing-explanation outcome distributions!
#     3. Probabilistic Trajectory, Competing First-Passage & Multi-Duration Opportunity Discovery:
#        - Retains 4 archetypes + heteroscedastic (MFE, MAE_pre, t_peak) with uncertainty
#          + competing first-passage TP-before-SL / SL-before-TP / post-adverse recovery
#          + multi-duration {1h, 4h, 24h} adaptive opportunity utility & asset-aware Trap contrast.
#     4. Upgraded Temporal Precursor Reasoning (0m..60m):
#        - Predicts both Clean2R+ and Trap evolution conditioned on Belief Revision state,
#          with zero hardcoded monotonicity, ECE/Brier calibration & false-precursor audit.
#     5. Dynamic Factor Stability & Causal Residual Correlation Anchor (K=4, zero hardcoded labels).
#     6. Non-Oracle 7-Action Counterfactual Policy & Independently Audited Portfolio Simulator:
#        - Full 7 actions: Abstain / Enter / Hold / Reduce(50%) / Increase(50%) / Exit / Reverse.
#        - Strict chronological counterfactual action evaluation (eliminates v3.4's p85 oracle bug!).
#        - Pending order queue, observed-only fills/exits, exact bid/ask arithmetic PnL,
#          overnight rollover/swap financing, purged walk-forward CV with embargo & bootstrap CIs.
#     7. Adaptive Homoscedastic Multi-Task Loss Balancing + Gradient Conflict & Effective Rank Audit.
# ======================================================================================
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

try:
    from scipy.special import ndtr as _sp_ndtr, stdtr as _sp_stdtr
    from scipy.stats import norm as _sp_norm, t as _sp_t
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False


# ============================== TOP-LEVEL KAGGLE KNOBS ================================
DEFAULT_STAGE = "all"
DEFAULT_WORLD_DIR = "/kaggle/working/phoenix_world_v3_5_full"
DEFAULT_PARQUET = "/kaggle/input/datasets/zackhlongwane/phoenix-macro/phoenix_macro_5m.parquet"
DEFAULT_EVENTS_CSV = "/kaggle/input/datasets/zackhlongwane/phoenix-macro/phoenix_events_2020_2026_utc.csv"


# ============================== NUMERIC HELPERS =======================================
def _betacf_vec(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    maxit, eps, fpmin = 120, 1e-10, 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(x, dtype=np.float64)
    d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < fpmin, fpmin, d)
    d = 1.0 / d
    h = d.copy()
    for m in range(1, maxit + 1):
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < fpmin, fpmin, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < fpmin, fpmin, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        delta = d * c
        h *= delta
        if np.max(np.abs(delta - 1.0)) < eps:
            break
    return h


def _stdtr_fallback(df: np.ndarray, t: np.ndarray) -> np.ndarray:
    df_a, t_a = np.broadcast_arrays(np.asarray(df, dtype=np.float64), np.asarray(t, dtype=np.float64))
    a = 0.5 * np.maximum(df_a, 1e-6)
    b = np.full_like(a, 0.5)
    x = np.clip(df_a / (df_a + t_a * t_a + 1e-30), 1e-15, 1.0 - 1e-15)
    u_a, inv = np.unique(a, return_inverse=True)
    if len(u_a) <= 128:
        lg_a = np.array([math.lgamma(v) for v in u_a])[inv].reshape(a.shape)
        lg_ab = np.array([math.lgamma(v + 0.5) for v in u_a])[inv].reshape(a.shape)
    else:
        lg = np.vectorize(math.lgamma)
        lg_a, lg_ab = lg(a), lg(a + 0.5)
    bt = np.exp(lg_ab - lg_a - math.lgamma(0.5) + a * np.log(x) + 0.5 * np.log(1.0 - x))
    swap = x >= (a + 1.0) / (a + b + 2.0)
    cf = _betacf_vec(np.where(swap, b, a), np.where(swap, a, b), np.where(swap, 1.0 - x, x))
    ib = np.clip(np.where(swap, 1.0 - bt * cf / b, bt * cf / a), 0.0, 1.0)
    out = np.where(t_a >= 0.0, 1.0 - 0.5 * ib, 0.5 * ib)
    return np.where(np.isfinite(df_a) & np.isfinite(t_a) & (df_a > 0), out, 0.5)


def stdtr(df, t):
    return _sp_stdtr(df, t) if HAS_SCIPY else _stdtr_fallback(df, t)


def ndtr(x):
    if HAS_SCIPY:
        return _sp_ndtr(x)
    z = np.asarray(x, dtype=np.float64) * 0.7071067811865475
    az = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * az)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return 0.5 * (1.0 + np.sign(z) * (1.0 - poly * np.exp(-az * az)))


def norm_ppf(p: float) -> float:
    if HAS_SCIPY:
        return float(_sp_norm.ppf(p))
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def student_t_ppf(p: float, nu: np.ndarray) -> np.ndarray:
    if HAS_SCIPY:
        return _sp_t.ppf(p, nu)
    nu_a = np.asarray(nu, dtype=np.float64)
    lo = np.full_like(nu_a, -30.0 if p < 0.5 else 0.0)
    hi = np.full_like(nu_a, 0.0 if p < 0.5 else 30.0)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        cdf = stdtr(nu_a, mid)
        lo = np.where(cdf < p, mid, lo)
        hi = np.where(cdf >= p, mid, hi)
    return 0.5 * (lo + hi)


def logit_np(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(p_c / (1.0 - p_c))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def roc_auc_fast(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y > 0).sum())
    n_neg = int(len(y) - n_pos)
    if n_pos < 5 or n_neg < 5:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    r_pos = float(ranks[y > 0].sum())
    return float((r_pos - 0.5 * n_pos * (n_pos + 1.0)) / (float(n_pos) * float(n_neg)))


def brier_and_ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(y) < 10:
        return 0.25, 0.0
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[m].mean()) - float(y[m].mean()))
    return brier, float(ece)


def _cl(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


# ============================== CONSTANTS & FRED SCHEDULE =============================
ASSETS_ALL = [
    "EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD",
    "GOLD", "SILVER", "CRUDE_OIL", "COPPER", "SPX",
]
FX_ASSETS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD"]
COMM_ASSETS = ["GOLD", "SILVER", "CRUDE_OIL", "COPPER", "SPX"]
EXTRA_MACRO_ASSETS = ["DXY", "NAS100", "DE40", "BUND"]

FRED_LEVEL_COLS = [
    "US_10Y", "US_2Y", "Yield_Spread_10Y2Y", "Yield_Spread_10Y3M",
    "US_10Y_Real", "US_10Y_BEI", "VIX", "US_HY_OAS",
    "RateDiff_US_EUR", "RateDiff_US_GBP",
]
FRED_LOG_COLS = {"VIX", "US_HY_OAS"}

# Real-world conservative UTC publication release hour on D+1 business day (Monday for Friday observation).
# Also records historical vintage revision risk (ALFRED vs latest-vintage FRED CSV).
FRED_PUB_SCHEDULE_UTC: Dict[str, Dict[str, object]] = {
    "US_10Y":             dict(fred_id="DGS10",        pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="low"),
    "US_2Y":              dict(fred_id="DGS2",         pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="low"),
    "US_3M":              dict(fred_id="DGS3MO",       pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="low"),
    "Yield_Spread_10Y2Y": dict(fred_id="DGS10-DGS2",   pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="low"),
    "Yield_Spread_10Y3M": dict(fred_id="DGS10-DGS3MO", pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="low"),
    "US_10Y_Real":        dict(fred_id="DFII10",       pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="moderate"),
    "US_10Y_BEI":         dict(fred_id="T10YIE",       pub_hour_utc=21.5, friday_next_biz=True,  revision_risk="moderate"),
    "VIX":                dict(fred_id="VIXCLS",       pub_hour_utc=14.0, friday_next_biz=True,  revision_risk="low"),
    "US_HY_OAS":          dict(fred_id="BAMLH0A0HYM2", pub_hour_utc=14.0, friday_next_biz=True,  revision_risk="moderate"),
    "US_FED_RATE":        dict(fred_id="DFF",          pub_hour_utc=14.0, friday_next_biz=True,  revision_risk="low"),
    "EUR_ECB_RATE":       dict(fred_id="ECBDFR",       pub_hour_utc=8.0,  friday_next_biz=False, revision_risk="low"),
    "GBP_SONIA":          dict(fred_id="IUDSOIA",      pub_hour_utc=9.0,  friday_next_biz=True,  revision_risk="low"),
    "RateDiff_US_EUR":    dict(fred_id="DFF-ECBDFR",   pub_hour_utc=14.0, friday_next_biz=True,  revision_risk="low"),
    "RateDiff_US_GBP":    dict(fred_id="DFF-IUDSOIA",  pub_hour_utc=14.0, friday_next_biz=True,  revision_risk="low"),
}

BASE_SPREAD_BPS = {
    "EURUSD": 1.2, "GBPUSD": 1.6, "USDJPY": 1.3, "USDCHF": 1.7, "AUDUSD": 1.6,
    "GOLD": 2.5, "SILVER": 4.0, "CRUDE_OIL": 3.5, "COPPER": 4.0, "SPX": 1.8,
}

# Diagnostic-only reference vectors (NEVER fed into model weights or losses!)
DIAG_USD_REF = {
    "EURUSD": -1.0, "GBPUSD": -1.0, "AUDUSD": -1.0, "USDJPY": +1.0, "USDCHF": +1.0,
    "GOLD": -0.7, "SILVER": -0.6, "CRUDE_OIL": -0.25, "COPPER": -0.35, "SPX": -0.20,
}
DIAG_RISK_REF = {
    "EURUSD": +0.25, "GBPUSD": +0.30, "AUDUSD": +0.75, "USDJPY": +0.35, "USDCHF": -0.35,
    "GOLD": +0.10, "SILVER": +0.45, "CRUDE_OIL": +0.65, "COPPER": +0.80, "SPX": +1.00,
}

HORIZONS_MIN = (5, 15, 30, 60, 240, 1440)
HORIZONS_BARS = (1, 3, 6, 12, 48, 288)
H_NAMES = ("5m", "15m", "30m", "1h", "4h", "24h")
H_5M, H_15M, H_30M, H_1H, H_4H, H_24H = 0, 1, 2, 3, 4, 5
H = len(HORIZONS_MIN)
BARS_PER_DAY = 288

# Exact wall-clock matching tolerances (early_min, late_min, min_observed_frac) per horizon
HORIZON_WALL_RULES = (
    (0.0,  0.0,  1.00),   # 5m:  exact 5m bar
    (0.0,  5.0,  0.66),   # 15m: 15-20m
    (5.0,  5.0,  0.66),   # 30m: 25-35m
    (5.0,  10.0, 0.60),   # 1h:  55-70m
    (10.0, 15.0, 0.70),   # 4h:  230-255m (never 72h weekend or 10h copper!)
    (30.0, 60.0, 0.50),   # 24h: 23.5h-25h
)

# Multi-duration opportunity indices into HORIZONS_MIN
OPP_DUR_IDX = (H_1H, H_4H, H_24H)
OPP_DUR_NAMES = ("1h", "4h", "24h")
OPP_DUR_MIN = (60, 240, 1440)
N_DUR = len(OPP_DUR_IDX)

ARCH_NAMES = ("Abstain", "Trap", "Early", "Clean2R+")
ARCH_ABSTAIN, ARCH_TRAP, ARCH_EARLY, ARCH_CLEAN = 0, 1, 2, 3
N_ARCH = 4

PRECURSOR_LEADS_MIN = (0, 5, 15, 30, 60)
PRECURSOR_LEADS_BARS = (0, 1, 3, 6, 12)
PRECURSOR_NAMES = ("0m", "5m", "15m", "30m", "60m")
PRECURSOR_WEIGHTS = (1.35, 1.20, 1.05, 0.90, 0.75)
N_PREC = len(PRECURSOR_LEADS_MIN)

# Market Belief Revision hypotheses & 5 disentangled evidence channels
BELIEF_HYP_NAMES = ("Noise", "BullOpp", "BearOpp", "DeterioratingTrap")
N_BELIEF_HYP = 4
EVIDENCE_CH_NAMES = ("Momentum", "MultiHorizon", "CrossAsset", "MacroEvent", "VolRegime")
N_EVIDENCE_CH = 5

# Active-position management actions (plus flat Abstain / Enter L / Enter S = 7 total actions)
MANAGE_ACTION_NAMES = ("Hold", "Reduce50", "Increase50", "Exit", "Reverse")
ACT_HOLD, ACT_REDUCE, ACT_INCREASE, ACT_EXIT, ACT_REVERSE = 0, 1, 2, 3, 4
N_MANAGE_ACT = 5

CCY_LIST = ["NONE", "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "NZD", "CNY", "ALL", "OTHER"]
CCY_TO_ID = {c: i for i, c in enumerate(CCY_LIST)}


# ============================== CONFIGURATION =========================================
@dataclass
class CfgV35:
    parquet: str = DEFAULT_PARQUET
    events_csv: str = DEFAULT_EVENTS_CSV
    out_dir: str = DEFAULT_WORLD_DIR

    # Chronological 4-Way Separation with Purge + Embargo
    start_date: Optional[str] = None
    cap_to_calendar: bool = True
    train_end: str = "2023-07-01"
    val_model_end: str = "2024-03-01"
    val_select_end: str = "2025-01-01"
    test_end: str = "2027-01-01"
    split_fracs: Optional[Tuple[float, float, float]] = None
    max_rows: Optional[int] = None
    embargo_bars: int = 48                        # Strict embargo between chronological splits

    # Priority Zero: Past-Only Vol Warmup, Publication-Time FRED & Wall-Clock Target Rules
    vol_span: int = 144
    vol_prior_sigma: float = 5e-4                 # Pure constant scale-free prior (ZERO future lookahead!)
    vol_prior_kappa: float = 8.0
    fred_strict_pub_lag: bool = True              # Enforces per-series real-world UTC publication hours
    max_entry_delay_min: float = 5.0              # Max wall-clock wait for observed next-bar open
    opp_close_only_mae_buf: float = 0.35          # Conservative MAE buffer ONLY when OHLC=False

    # Economic Calendar Strict Publication-Time Alignment (+5m actual lag, t=0m scheduled visible)
    event_release_lag_min: float = 5.0
    event_window_min: float = 240.0
    max_event_vocab: int = 256
    event_slots: int = 2
    tau_event: float = 120.0

    # Stage 1 Backbone (Preserves v3.4 Lightweight Kaggle-Compatible Footprint!)
    d_model: int = 96
    n_heads: int = 8
    hidden: int = 192
    z_compact_dim: int = 16
    opp_proj_dim: int = 32
    n_factors: int = 4                            # K=4 dynamic factors (zero hardcoded USD/Risk!)
    n_regimes: int = 6                            # R=6 unsupervised discovered regimes
    n_dist_members: int = 3                       # 3-member last-layer Student-t ensemble (Alea + Epis)
    taus_init: Tuple[float, ...] = (15.0, 60.0, 240.0, 1440.0)
    scan_rounds: int = 2
    deform_lookback: int = 48
    deform_self_taps: int = 4
    deform_factor_taps: int = 4
    refine_rounds: int = 3
    dropout: float = 0.15

    # v3.5 Ablation Feature Flags (all True for full PHOENIX-WORLD v3.5)
    use_v35_uncertainty: bool = True
    use_v35_trajectory: bool = True
    use_v35_belief_revision: bool = True
    use_v35_factor_anchor: bool = True
    use_v35_action_policy: bool = True
    use_adaptive_loss_weights: bool = True

    # 4-Archetype Opportunity Thresholds (vol-normalized by exact elapsed wall-clock sigma!)
    opp_clean_mfe_z: float = 1.10
    opp_clean_mae_z: float = 0.55
    opp_clean_end_z: float = 0.15
    opp_early_mfe_z: float = 0.75
    opp_early_mae_z: float = 0.85
    opp_trap_mae_z: float = 0.85
    opp_trap_end_z: float = -0.25
    contrast_temp: float = 0.20
    contrast_margin: float = 0.35
    contrast_max_anchors: int = 256

    # Stage 1 Training & Loss Weights
    chunk: int = 256
    epochs: int = 20
    patience: int = 5
    lr: float = 3e-4
    weight_decay: float = 3e-4
    grad_clip: float = 1.0
    sigreg_proj: int = 64
    vol_gate_k_1h: float = 0.25
    vol_gate_k_4h: float = 0.30
    cf_cond_dropout: float = 0.25
    use_amp: bool = True                          # Automatic bf16/fp16 on CUDA for ~70s/ep speed

    w_nll: float = 1.00
    w_inc: float = 0.25
    w_gate: float = 0.25
    w_path: float = 0.20
    w_factor: float = 0.35
    w_fac_smooth: float = 0.15                    # Prevents meaningless frame-to-frame factor rotation
    w_corr: float = 0.35
    w_regime: float = 0.25
    w_cf: float = 0.30
    w_opp: float = 0.55
    w_traj: float = 0.30                          # Heteroscedastic MFE/MAE/t_peak + first-passage + multi-dur
    w_prec: float = 0.45                          # Clean + Trap multi-lead precursors
    w_belief: float = 0.40                        # Market Belief Revision + competing explanations + MH probes
    w_unc: float = 0.25                           # OOD error calibration + execution spread expansion
    w_contrast: float = 0.20
    w_sigreg: float = 0.05
    w_deep_sup: float = 0.20

    # Stage 2: Non-Oracle 7-Action Counterfactual Policy
    policy_hidden: int = 72
    policy_dropout: float = 0.20
    policy_wd: float = 1e-2
    policy_epochs: int = 12
    policy_lr: float = 8e-4
    policy_batch: int = 1024
    policy_dagger_rounds: int = 2
    policy_dd_penalty: float = 0.35
    policy_train_stride: int = 4
    policy_dagger_window: int = 100_000
    policy_max_samples: int = 160_000
    causal_norm_span_days: int = 20

    # Horizons & VAL_SELECT Grids (Zero peeking at TEST!)
    hold_1h_min: float = 60.0
    hold_4h_min: float = 240.0
    hold_24h_min: float = 1440.0
    z_grid: Tuple[float, ...] = (0.9, 1.2, 1.5, 1.8, 2.1, 2.4)
    opp_lam_grid: Tuple[float, ...] = (0.45, 0.85)
    opp_sym_z_grid: Tuple[float, ...] = (1.4, 1.8, 2.2, 2.6, 3.0)
    opp_quant_grid: Tuple[float, ...] = (0.980, 0.988, 0.993, 0.996)
    policy_margin_grid: Tuple[float, ...] = (0.02, 0.08, 0.16, 0.25)
    sym_tp_sl_sigma: float = 2.0
    min_val_trades: int = 60

    # Audited Execution, Financing & Portfolio Risk (Single-Count Costs, Zero Hard Blocking!)
    initial_cash: float = 100_000.0
    vol_target_bps: float = 2.5
    max_asset_weight: float = 0.35
    max_leverage: float = 1.75
    min_notional: float = 1000.0
    corr_damp_strength: float = 1.50
    one_way_slippage_bps: float = 0.25
    rollover_financing_bps_day: float = 0.40      # Daily overnight swap/financing at 21:00 UTC rollover
    wednesday_triple_swap: bool = True
    vol_cost_mult: float = 0.50
    event_cost_mult: float = 0.50
    rollover_cost_mult: float = 4.00
    friday_cost_mult: float = 1.50
    partial_fill_frac: float = 0.50
    n_trials_prior: int = 50
    n_wf_folds: int = 3
    bootstrap_iters: int = 400
    seed: int = 42


# ============================== UTILITIES =============================================
def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_ns(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.as_unit("ns").asi8 if hasattr(idx, "as_unit") else idx.asi8


def resolve_path(default_path: str, needles, suffix: str) -> Path:
    p = Path(default_path)
    if p.exists():
        return p
    needle_list = (needles,) if isinstance(needles, str) else tuple(needles)
    roots = (
        Path("/kaggle/input"),
        Path("./data"),
        Path("."),
        Path("/Users/zack/Documents/ForexM/data"),
        Path("/Users/zack/Documents/ForexM"),
        Path("/Users/zack/Downloads"),
    )
    for needle in needle_list:
        for root in roots:
            if root.exists():
                hits = sorted(root.rglob(f"*{needle}*{suffix}"))
                if hits:
                    return hits[-1]
    return p


# ============================== ECONOMIC CALENDAR (PRIORITY ZERO D) ===================
def _clean_event_key(ccy: str, name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()
    s = re.sub(r"\b(m/m|y/y|q/q|prelim|final|revised)\b", "", s).strip()
    s = re.sub(r"\s+", "_", s)[:42]
    return f"{ccy}:{s}" if s else f"{ccy}:unnamed"


def _parse_num(val) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s.lower() in ("nan", "none", "-", "n/a"):
        return np.nan
    mult = 1.0
    if s.endswith(("K", "k")):
        mult, s = 1e3, s[:-1]
    elif s.endswith(("M", "m")):
        mult, s = 1e6, s[:-1]
    elif s.endswith(("B", "b")):
        mult, s = 1e9, s[:-1]
    try:
        return float(s) * mult
    except Exception:
        return np.nan


def _signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def load_calendar_raw(csv_path: Path) -> pd.DataFrame:
    cols_empty = ["ts_ns", "key", "ccy_id", "impact", "actual", "forecast", "previous", "surprise", "fc_diff", "has_actual"]
    if not csv_path.exists():
        print(f"[calendar] WARNING: {csv_path} not found — using empty calendar")
        return pd.DataFrame(columns=cols_empty)
    df = pd.read_csv(csv_path, low_memory=False)
    cols = {c.lower().strip(): c for c in df.columns}
    ts_col = next((cols[k] for k in ("datetime_utc", "datetime", "timestamp", "date", "time") if k in cols), None)
    if ts_col is None:
        if "date" in cols and "time" in cols:
            dt = pd.to_datetime(df[cols["date"]].astype(str) + " " + df[cols["time"]].astype(str), errors="coerce", utc=True)
        else:
            return pd.DataFrame(columns=cols_empty)
    else:
        dt = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
    ok = dt.notna()
    df, dt = df.loc[ok].copy(), dt.loc[ok]
    name_col = next((cols[k] for k in ("event", "title", "name", "indicator") if k in cols), None)
    imp_col = next((cols[k] for k in ("impact", "importance", "priority") if k in cols), None)
    ccy_col = next((cols[k] for k in ("currency", "ccy", "country") if k in cols), None)
    act_col = next((cols[k] for k in ("actual",) if k in cols), None)
    fc_col = next((cols[k] for k in ("forecast", "consensus", "expected") if k in cols), None)
    prev_col = next((cols[k] for k in ("previous", "prior") if k in cols), None)

    ccys = [str(x).strip().upper()[:3] for x in df[ccy_col]] if ccy_col else ["USD"] * len(df)
    names = [str(x) for x in df[name_col]] if name_col else ["event"] * len(df)
    keys = [_clean_event_key(c, nm) for c, nm in zip(ccys, names)]
    ccy_ids = np.array([CCY_TO_ID.get(c, CCY_TO_ID["OTHER"]) for c in ccys], np.int32)

    def _parse_imp(x) -> int:
        s = str(x).strip().lower()
        if "non-economic" in s or "holiday" in s or s in ("0", "none", "gray", "grey"):
            return 0
        if s in ("high", "red", "3") or "high" in s:
            return 3
        if s in ("medium", "med", "orange", "2") or "med" in s:
            return 2
        return 1

    imp = np.array([_parse_imp(x) for x in df[imp_col]], np.int32) if imp_col else np.ones(len(df), np.int32)
    act = np.array([_parse_num(x) for x in df[act_col]], np.float64) if act_col else np.full(len(df), np.nan)
    fc = np.array([_parse_num(x) for x in df[fc_col]], np.float64) if fc_col else np.full(len(df), np.nan)
    prev = np.array([_parse_num(x) for x in df[prev_col]], np.float64) if prev_col else np.full(len(df), np.nan)
    ref = np.where(np.isfinite(fc), fc, prev)
    denom = np.maximum(np.abs(ref), 1.0)
    surp = np.where(np.isfinite(act) & np.isfinite(ref), np.clip((act - ref) / denom, -5.0, 5.0), 0.0).astype(np.float32)
    fc_diff = np.where(np.isfinite(fc) & np.isfinite(prev), np.clip((fc - prev) / np.maximum(np.abs(prev), 1.0), -5.0, 5.0), 0.0).astype(np.float32)
    has_act = np.isfinite(act).astype(np.float32)

    out = pd.DataFrame(dict(
        ts_ns=to_ns(pd.DatetimeIndex(dt)), key=keys, ccy_id=ccy_ids, impact=imp,
        actual=np.where(np.isfinite(act), act, 0.0).astype(np.float32),
        forecast=np.where(np.isfinite(fc), fc, 0.0).astype(np.float32),
        previous=np.where(np.isfinite(prev), prev, 0.0).astype(np.float32),
        surprise=surp, fc_diff=fc_diff, has_actual=has_act,
    )).sort_values("ts_ns").reset_index(drop=True)
    # Deduplicate identical timestamp + key keeping row with actual if present
    out = out.sort_values(["ts_ns", "key", "has_actual"], ascending=[True, True, False])
    out = out.drop_duplicates(["ts_ns", "key"], keep="first").sort_values("ts_ns").reset_index(drop=True)
    print(f"[calendar] {csv_path.name}: {len(out):,} events {dt.min().date()} -> {dt.max().date()} "
          f"(distinct keys={out['key'].nunique():,}, non_econ={int((out['impact']==0).sum())})")
    return out


class EventTensorsV35:
    """
    Strictly separated causal event tensors:
      - `pre_*` (scheduled upcoming AND in-flight release bar [ev_ts, ev_ts+5m)): ZERO actuals!
      - `post_*` (observed after strict +5m lag: ev_ts + 5m <= bar_ts): includes actual & surprise.
      - `oracle_cf_fut_surp` is stored in a dedicated oracle-only container NEVER passed to live heads!
    """
    pass


def build_event_tensors_v35(
    index_ns: np.ndarray, cal: pd.DataFrame, cfg: CfgV35, train_end_ns: int,
    vocab: Optional[Dict[str, int]] = None,
) -> EventTensorsV35:
    n = len(index_ns)
    M = cfg.event_slots
    E = EventTensorsV35()
    E.pre_id = np.zeros((n, M), np.int32)
    E.pre_ccy = np.zeros((n, M), np.int32)
    E.pre_imp = np.zeros((n, M), np.int32)
    E.pre_num = np.zeros((n, M, 5), np.float32)       # (prox, fc, prev, fc_diff, is_inflight) — ZERO actuals!

    E.post_id = np.zeros((n, M), np.int32)
    E.post_ccy = np.zeros((n, M), np.int32)
    E.post_imp = np.zeros((n, M), np.int32)
    E.post_num = np.zeros((n, M, 5), np.float32)      # (prox, actual, fc, surprise, has_actual) — strictly >= +5m!

    E.active_window = np.zeros(n, bool)
    E.inflight_hi = np.zeros(n, bool)
    # Explicitly isolated oracle-only future surprise (ONLY for detached counterfactual diagnostic!)
    E.oracle_cf_fut_surp = np.zeros((n, 2), np.float32)
    E.release_audit = dict(
        lag_min=cfg.event_release_lag_min, violations=0,
        n_post_bars=0, n_inflight_bars=0, oracle_isolated=True,
    )

    if len(cal) == 0:
        E.vocab = vocab or {"<NONE>": 0, "<UNK>": cfg.max_event_vocab - 1}
        return E

    if vocab is None:
        tr_cal = cal[cal["ts_ns"] < train_end_ns]
        vc = tr_cal["key"].value_counts()
        top_keys = list(vc.index[:cfg.max_event_vocab - 2])
        vocab = {"<NONE>": 0}
        for i, k in enumerate(top_keys, start=1):
            vocab[k] = i
        vocab["<UNK>"] = cfg.max_event_vocab - 1
    E.vocab = vocab
    unk_id = vocab["<UNK>"]

    ev_ts = cal["ts_ns"].to_numpy(np.int64)
    ev_ids = np.array([vocab.get(k, unk_id) for k in cal["key"]], np.int32)
    ev_ccy = cal["ccy_id"].to_numpy(np.int32)
    ev_imp = cal["impact"].to_numpy(np.int32)
    ev_act = _signed_log1p(cal["actual"].to_numpy(np.float64)).astype(np.float32)
    ev_fc = _signed_log1p(cal["forecast"].to_numpy(np.float64)).astype(np.float32)
    ev_prev = _signed_log1p(cal["previous"].to_numpy(np.float64)).astype(np.float32)
    ev_surp = cal["surprise"].to_numpy(np.float32)
    ev_fcd = cal["fc_diff"].to_numpy(np.float32)
    ev_ha = cal["has_actual"].to_numpy(np.float32)

    lag_ns = int(round(cfg.event_release_lag_min * 60e9))
    win_ns = int(round(cfg.event_window_min * 60e9))
    tau_ns = max(float(cfg.tau_event) * 60e9, 1e9)
    ev_obs_ts = ev_ts + lag_ns

    # Scheduled window covers BOTH upcoming (ev_ts > bar_ts) AND in-flight (bar_ts - lag < ev_ts <= bar_ts)!
    # Fixes v3.4 Bug B4 (t=0m NFP release blind spot!) while supplying ZERO actuals before ev_obs_ts!
    pre_l = np.searchsorted(ev_ts, index_ns - lag_ns, side="right")
    pre_r = np.searchsorted(ev_ts, index_ns + win_ns, side="right")
    post_l = np.searchsorted(ev_obs_ts, index_ns - win_ns, side="left")
    post_r = np.searchsorted(ev_obs_ts, index_ns, side="right")
    fut_l = np.searchsorted(ev_ts, index_ns, side="right")
    fut_r = np.searchsorted(ev_ts, index_ns + int(60 * 60e9), side="right")

    n_inflight = 0
    for t in np.flatnonzero(pre_r > pre_l):
        a, b = int(pre_l[t]), int(pre_r[t])
        dt_arr = (ev_ts[a:b] - index_ns[t]).astype(np.float64)
        inflight = dt_arr <= 0.0                                       # True iff ev_ts <= bar_ts < ev_ts + 5m
        prox = np.exp(-np.maximum(dt_arr, 0.0) / tau_ns)
        prio = np.maximum(ev_imp[a:b], 0.25) * prox * np.where(inflight, 1.5, 1.0)
        order = np.argsort(-prio)[:M]
        for s_i, idx_rel in enumerate(order):
            k = a + int(idx_rel)
            E.pre_id[t, s_i] = ev_ids[k]
            E.pre_ccy[t, s_i] = ev_ccy[k]
            E.pre_imp[t, s_i] = ev_imp[k]
            E.pre_num[t, s_i] = (
                float(prox[idx_rel]), ev_fc[k], ev_prev[k], ev_fcd[k],
                1.0 if inflight[idx_rel] else 0.0,
            )
            if ev_imp[k] >= 3 and dt_arr[idx_rel] <= 30 * 60e9:
                E.active_window[t] = True
                if inflight[idx_rel]:
                    E.inflight_hi[t] = True
        if inflight.any():
            n_inflight += 1

    post_has = np.flatnonzero(post_r > post_l)
    violations = 0
    for t in post_has:
        a, b = int(post_l[t]), int(post_r[t])
        if ev_obs_ts[b - 1] > index_ns[t]:
            violations += 1
        dt_arr = (index_ns[t] - ev_obs_ts[a:b]).astype(np.float64)
        prox = np.exp(-dt_arr / tau_ns)
        order = np.argsort(-(np.maximum(ev_imp[a:b], 0.25) * prox))[:M]
        for s_i, idx_rel in enumerate(order):
            k = a + int(idx_rel)
            E.post_id[t, s_i] = ev_ids[k]
            E.post_ccy[t, s_i] = ev_ccy[k]
            E.post_imp[t, s_i] = ev_imp[k]
            E.post_num[t, s_i] = (float(prox[idx_rel]), ev_act[k], ev_fc[k], ev_surp[k], ev_ha[k])
            if ev_imp[k] >= 3 and dt_arr[idx_rel] <= 90 * 60e9:
                E.active_window[t] = True

    for t in np.flatnonzero(fut_r > fut_l):
        a, b = int(fut_l[t]), int(fut_r[t])
        w = ev_imp[a:b].astype(np.float32) * ev_ha[a:b]
        if w.sum() > 0:
            j_max = int(np.argmax(np.abs(ev_surp[a:b] * w)))
            E.oracle_cf_fut_surp[t, 0] = float(np.clip(ev_surp[a + j_max], -4.0, 4.0))
            E.oracle_cf_fut_surp[t, 1] = float(np.clip(np.abs(ev_surp[a + j_max]), 0.0, 4.0))

    E.release_audit = dict(
        lag_min=cfg.event_release_lag_min, violations=violations,
        n_post_bars=int(len(post_has)), n_inflight_bars=int(n_inflight),
        n_inflight_hi=int(E.inflight_hi.sum()), n_active_hi_win=int(E.active_window.sum()),
        oracle_isolated=True,
    )
    assert violations == 0, f"Event release-time lag violation detected: {violations}!"
    print(f"[events-v3.5] vocab={len(vocab)} | release_lag=+{cfg.event_release_lag_min:.0f}m (violations=0) "
          f"| in-flight(t=0m)={n_inflight:,} (hi={int(E.inflight_hi.sum()):,}) | post={len(post_has):,}")
    return E


# ============================== PRIORITY ZERO: STRICTLY PAST-ONLY VOL & FEATURES ======
def causal_baseline_vol_v35(
    ret: np.ndarray, obs: np.ndarray, active_ev: np.ndarray,
    span: int = 144, prior_sigma: float = 5e-4, prior_kappa: float = 8.0,
) -> np.ndarray:
    """
    Priority Zero Fix (L1 + B5):
      - Strictly past-only Bayesian conjugate warm-up starting from a pure constant prior
        (ZERO dependence on ret[1..287] or any future bar!).
      - Updates ONLY when obs[t, a] is True AND not active_ev[t], preventing artificial
        volatility collapse toward zero during market closures (COPPER/SPX/Metals)!
    """
    n, A = ret.shape
    alpha_steady = 2.0 / (span + 1.0)
    bvol = np.empty((n, A), np.float32)
    var = np.full(A, prior_sigma * prior_sigma, dtype=np.float64)
    cnt = np.zeros(A, dtype=np.float64)
    r64 = ret.astype(np.float64, copy=False)
    for t in range(n):
        if not active_ev[t]:
            m = obs[t]
            if m.any():
                cnt[m] += 1.0
                a_eff = np.maximum(alpha_steady, 1.0 / (prior_kappa + cnt[m]))
                var[m] = (1.0 - a_eff) * var[m] + a_eff * (r64[t, m] ** 2)
        bvol[t] = np.sqrt(np.maximum(var, 1e-10))
    return bvol


def causal_ema_vol_v35(bvol: np.ndarray, obs: np.ndarray, span_bars: int = 288 * 20) -> np.ndarray:
    """Strictly past-only, observed-only long-horizon volatility EMA."""
    n, A = bvol.shape
    alpha_steady = 2.0 / (span_bars + 1.0)
    out = np.empty((n, A), np.float32)
    cur = np.maximum(bvol[0].astype(np.float64), 1e-6)
    cnt = np.zeros(A, dtype=np.float64)
    for t in range(n):
        m = obs[t]
        if m.any():
            cnt[m] += 1.0
            a_eff = np.maximum(alpha_steady, 1.0 / (4.0 + cnt[m]))
            cur[m] = (1.0 - a_eff) * cur[m] + a_eff * bvol[t, m].astype(np.float64)
        out[t] = cur
    return np.maximum(out, 1e-6)


def causal_observed_atr14(op: np.ndarray, hi: np.ndarray, lo: np.ndarray, close: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """
    Recomputes strictly causal 14-bar ATR over OBSERVED bars only (freezing ATR during closures).
    Eliminates the 9x COPPER ATR14 collapse observed on unobserved forward-filled bars!
    """
    n, A = close.shape
    atr_rel = np.empty((n, A), np.float32)
    for a in range(A):
        ob = obs[:, a]
        pos = np.flatnonzero(ob)
        if len(pos) == 0:
            atr_rel[:, a] = 5e-4
            continue
        h_o = hi[pos, a].astype(np.float64)
        l_o = lo[pos, a].astype(np.float64)
        c_o = close[pos, a].astype(np.float64)
        pc = np.r_[c_o[0], c_o[:-1]]
        tr = np.maximum(h_o - l_o, np.maximum(np.abs(h_o - pc), np.abs(l_o - pc)))
        tr_rel = tr / np.maximum(c_o, 1e-12)
        cs = np.cumsum(tr_rel)
        w = 14
        k0 = min(w, len(pos))
        a_o = np.empty(len(pos), np.float64)
        a_o[:k0] = cs[:k0] / np.arange(1, k0 + 1, dtype=np.float64)
        if len(pos) > w:
            a_o[w:] = (cs[w:] - cs[:-w]) / float(w)
        # Forward-fill observed ATR causally onto full grid (constant prior before first obs)
        full = np.full(n, np.nan, dtype=np.float64)
        full[pos] = a_o
        full = pd.Series(full).ffill().to_numpy(np.float64)
        atr_rel[:, a] = np.where(np.isfinite(full), np.maximum(full, 1e-6), 5e-4).astype(np.float32)
    return atr_rel


def sanitize_context_close(close_1d: np.ndarray, max_jump_log: float = 0.15) -> Tuple[np.ndarray, int]:
    """Strictly causal single-bar bad-tick filter (zero future lookahead)."""
    n = len(close_1d)
    out = np.full(n, np.nan, dtype=np.float64)
    last_ok = np.nan
    pending = np.nan
    n_glitches = 0
    for t in range(n):
        v = float(close_1d[t])
        if not (np.isfinite(v) and v > 0.0):
            out[t] = last_ok
            continue
        if not np.isfinite(last_ok):
            last_ok = v
            out[t] = v
            pending = np.nan
            continue
        if abs(math.log(v / last_ok)) <= max_jump_log:
            last_ok = v
            out[t] = v
            pending = np.nan
        elif np.isfinite(pending) and abs(math.log(v / pending)) <= 0.05:
            last_ok = v
            out[t] = v
            pending = np.nan
        else:
            pending = v
            out[t] = last_ok
            n_glitches += 1
    return out, n_glitches


def build_intraday_macro_context_v35(
    df: pd.DataFrame, index_ns: np.ndarray, cfg: CfgV35,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Priority Zero Fix (L2): Strictly past-only intraday global macro context (DXY, NAS100, DE40, BUND).
    ZERO future variance initialization (`v_tr[:576]` removed!), observed-only vol update, wall-clock 1h/4h lags!
    """
    n = len(df)
    ctx_12 = np.zeros((n, len(EXTRA_MACRO_ASSETS) * 3), dtype=np.float32)
    ctx_4h = np.zeros((n, len(EXTRA_MACRO_ASSETS)), dtype=np.float32)
    present: List[str] = []
    glitches_log: List[str] = []

    idx_1h = np.searchsorted(index_ns, index_ns - int(60 * 60e9), side="left")
    idx_4h = np.searchsorted(index_ns, index_ns - int(240 * 60e9), side="left")
    ok_1h = (idx_1h < np.arange(n)) & (np.abs((index_ns - index_ns[np.minimum(idx_1h, n - 1)]) / 60e9 - 60.0) <= 15.0)
    ok_4h = (idx_4h < np.arange(n)) & (np.abs((index_ns - index_ns[np.minimum(idx_4h, n - 1)]) / 60e9 - 240.0) <= 30.0)

    alpha_steady = 2.0 / (144.0 + 1.0)
    p_var = cfg.vol_prior_sigma ** 2

    for i, a in enumerate(EXTRA_MACRO_ASSETS):
        ccol = f"{a}_Close"
        if ccol not in df.columns:
            continue
        raw_c = df[ccol].to_numpy(np.float64)
        obs_c = (df[f"{a}_Observed"].to_numpy() > 0.5) if f"{a}_Observed" in df.columns else (np.isfinite(raw_c) & (raw_c > 0))
        clean_c, n_gl = sanitize_context_close(raw_c, max_jump_log=0.15)
        if n_gl > 0:
            glitches_log.append(f"{a}:{n_gl}")
        has_started = np.isfinite(clean_c) & (clean_c > 0.0)
        if not has_started.any():
            continue
        present.append(a)
        lc = np.where(has_started, np.log(np.maximum(clean_c, 1e-12)), 0.0)
        r1 = np.zeros(n, dtype=np.float64)
        valid_step = has_started[1:] & has_started[:-1]
        r1[1:] = np.where(valid_step, np.clip(lc[1:] - lc[:-1], -0.10, 0.10), 0.0)
        lc_clean = np.cumsum(r1)

        # Strictly past-only observed-only variance (ZERO future lookahead!)
        bv = np.full(n, cfg.vol_prior_sigma, dtype=np.float64)
        var = p_var
        cnt = 0.0
        for t in range(n):
            if has_started[t] and obs_c[t]:
                cnt += 1.0
                a_eff = max(alpha_steady, 1.0 / (cfg.vol_prior_kappa + cnt))
                var = (1.0 - a_eff) * var + a_eff * (r1[t] * r1[t])
            bv[t] = math.sqrt(max(var, 1e-10))

        r1h = np.where(ok_1h & has_started & has_started[idx_1h], lc_clean - lc_clean[idx_1h], 0.0)
        r4h = np.where(ok_4h & has_started & has_started[idx_4h], lc_clean - lc_clean[idx_4h], 0.0)
        z1h = np.where(has_started, np.clip(r1h / (bv * math.sqrt(12.0)), -5.0, 5.0), 0.0).astype(np.float32)
        z4h = np.where(has_started, np.clip(r4h / (bv * math.sqrt(48.0)), -5.0, 5.0), 0.0).astype(np.float32)
        avail = (has_started & obs_c).astype(np.float32)

        ctx_12[:, 3 * i + 0] = z1h
        ctx_12[:, 3 * i + 1] = z4h
        ctx_12[:, 3 * i + 2] = avail
        ctx_4h[:, i] = z4h

    if present:
        gl_s = f" | causal glitches filtered={glitches_log}" if glitches_log else ""
        print(f"[intraday-macro-v3.5] live context={present} (12 dims, past-only vol, zero bfill){gl_s}")
    return ctx_12, ctx_4h, present


def apply_fred_publication_lag_causal(
    raw_arr: np.ndarray, index: pd.DatetimeIndex, index_ns: np.ndarray,
    pub_hour_utc: float, friday_next_biz: bool = True, strict: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Priority Zero Fix (L4): Strictly causal per-series publication-time gate!
      - Never backward-fills leading NaNs (returns NaN until first real print).
      - When a daily print transitions on day D+1 at 00:00 UTC (or Sunday evening for Friday's
        print in +1D parquets), causally buffers the update until the series' true real-world
        UTC publication hour (on Monday for Friday's print if friday_next_biz=True).
      - Guaranteed zero future leakage: out[:k] depends ONLY on raw_arr[:k] and index[:k]!
    """
    n = len(raw_arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out, 0
    if not strict:
        last = np.nan
        for t in range(n):
            v = float(raw_arr[t])
            if np.isfinite(v):
                last = v
            out[t] = last
        return out, 0

    day_ns = int(86400 * 1e9)
    pub_off_ns = int(round(pub_hour_utc * 3600.0 * 1e9))
    dows = index.dayofweek.to_numpy(np.int32)
    # Midnight UTC in ns for each bar
    mid_ns = (index_ns // day_ns) * day_ns

    released = np.nan
    pending = np.nan
    pending_ts = 0
    last_raw = np.nan
    delayed_cnt = 0

    for t in range(n):
        ts_t = int(index_ns[t])
        if np.isfinite(pending) and ts_t >= pending_ts:
            released = pending
            pending = np.nan
        v = float(raw_arr[t])
        if np.isfinite(v):
            if not np.isfinite(last_raw):
                # First observation seen (prior-day carry); never leaks future bars!
                released = v
                last_raw = v
            elif abs(v - last_raw) > 1e-7:
                # New daily print detected at bar t -> gate until real-world UTC publication time
                dow_t = int(dows[t])
                if dow_t == 6 and friday_next_biz:
                    # Sunday evening entry of Friday's print -> release Monday at pub_hour_utc
                    t_pub = int(mid_ns[t]) + day_ns + pub_off_ns
                elif dow_t == 5 and friday_next_biz:
                    t_pub = int(mid_ns[t]) + 2 * day_ns + pub_off_ns
                else:
                    t_pub = int(mid_ns[t]) + pub_off_ns
                if ts_t >= t_pub:
                    released = v
                    pending = np.nan
                else:
                    pending = v
                    pending_ts = t_pub
                    delayed_cnt += 1
                last_raw = v
        out[t] = released
    return out, delayed_cnt


def build_fred_macro_features_v35(
    df: pd.DataFrame, index: pd.DatetimeIndex, index_ns: np.ndarray, cuts: List[int], cfg: CfgV35,
) -> Tuple[np.ndarray, np.ndarray, List[str], dict]:
    """
    Priority Zero Fix (L3 + L4):
      - Zero leading-NaN backward fill! Leading NaNs stay 0.0 in standardized space with an
        explicit availability ratio channel.
      - Per-series real-world UTC publication-time gating via `apply_fred_publication_lag_causal`.
      - Exact wall-clock 1-day and 5-day impulses via timestamp searchsorted (never 288 array rows!).
      - Scaler (mean, std) fit strictly on valid finite TRAIN bars only.
    """
    n, n_tr = len(df), cuts[0]
    raw_10 = np.full((n, len(FRED_LEVEL_COLS)), np.nan, dtype=np.float64)
    avail_10 = np.zeros((n, len(FRED_LEVEL_COLS)), dtype=np.float32)
    present: List[str] = []
    present_idx = set()
    fred_audit: Dict[str, dict] = {}

    for j, col in enumerate(FRED_LEVEL_COLS):
        if col not in df.columns:
            continue
        sched = FRED_PUB_SCHEDULE_UTC.get(col, dict(fred_id=col, pub_hour_utc=21.5, friday_next_biz=True, revision_risk="unknown"))
        arr_raw = df[col].to_numpy(np.float64)
        arr_raw = np.where(np.isfinite(arr_raw), arr_raw, np.nan)
        n_lead_nan = int(np.argmax(np.isfinite(arr_raw))) if np.isfinite(arr_raw).any() else n
        gated, n_delayed = apply_fred_publication_lag_causal(
            arr_raw, index, index_ns,
            pub_hour_utc=float(sched["pub_hour_utc"]),
            friday_next_biz=bool(sched["friday_next_biz"]),
            strict=cfg.fred_strict_pub_lag,
        )
        ok = np.isfinite(gated)
        if not ok[:n_tr].any():
            continue
        vals = np.where(ok, gated, np.nan)
        if col in FRED_LOG_COLS:
            vals = np.where(ok, np.log(np.maximum(vals, 0.05)), np.nan)
        raw_10[:, j] = vals
        avail_10[:, j] = ok.astype(np.float32)
        present.append(col)
        present_idx.add(j)
        fred_audit[col] = dict(
            fred_id=sched["fred_id"],
            pub_hour_utc=float(sched["pub_hour_utc"]),
            friday_next_biz=bool(sched["friday_next_biz"]),
            revision_risk=sched["revision_risk"],
            leading_nans_zero_bfill=n_lead_nan,
            delayed_transitions=int(n_delayed),
            strict_pub_lag=bool(cfg.fred_strict_pub_lag),
        )

    # Exact wall-clock 1-day and 5-day lag indices
    idx_1d = np.searchsorted(index_ns, index_ns - int(86400 * 1e9), side="left")
    idx_5d = np.searchsorted(index_ns, index_ns - int(5 * 86400 * 1e9), side="left")
    valid_1d = idx_1d < np.arange(n)
    valid_5d = idx_5d < np.arange(n)

    def _wall_diff(v: np.ndarray, idx_lag: np.ndarray, v_ok: np.ndarray) -> np.ndarray:
        prev = v[np.minimum(idx_lag, max(n - 1, 0))]
        ok = v_ok & np.isfinite(v) & np.isfinite(prev)
        return np.where(ok, v - prev, 0.0)

    imp_5 = np.stack([
        _wall_diff(raw_10[:, 0], idx_1d, valid_1d) if 0 in present_idx else np.zeros(n),
        _wall_diff(raw_10[:, 4], idx_1d, valid_1d) if 4 in present_idx else np.zeros(n),
        _wall_diff(raw_10[:, 6], idx_1d, valid_1d) if 6 in present_idx else np.zeros(n),
        _wall_diff(raw_10[:, 7], idx_1d, valid_1d) if 7 in present_idx else np.zeros(n),
        _wall_diff(raw_10[:, 2], idx_5d, valid_5d) if 2 in present_idx else np.zeros(n),
    ], axis=-1)

    out_15 = np.zeros((n, 15), dtype=np.float32)
    for j in range(10):
        if j not in present_idx:
            continue
        col_v = raw_10[:, j]
        ok_tr = np.isfinite(col_v[:n_tr])
        if ok_tr.sum() < 5:
            continue
        mu = float(col_v[:n_tr][ok_tr].mean())
        sd = float(col_v[:n_tr][ok_tr].std())
        if sd > 1e-6:
            out_15[:, j] = np.where(np.isfinite(col_v), np.clip((col_v - mu) / sd, -6.0, 6.0), 0.0).astype(np.float32)
    for j in range(5):
        col_v = imp_5[:, j]
        sd = float(col_v[:n_tr].std())
        if sd > 1e-6:
            mu = float(col_v[:n_tr].mean())
            out_15[:, 10 + j] = np.clip((col_v - mu) / sd, -6.0, 6.0).astype(np.float32)

    fred_avail_frac = (avail_10.sum(axis=1, keepdims=True) / max(len(present), 1)).astype(np.float32)
    out_16 = np.concatenate([out_15, fred_avail_frac], axis=-1).astype(np.float32)
    s2_8 = out_15[:, [0, 4, 2, 6, 7, 8, 9, 12]].copy()
    if present:
        tot_del = sum(v["delayed_transitions"] for v in fred_audit.values())
        print(f"[macro-fred-v3.5] {len(present)}/{len(FRED_LEVEL_COLS)} pub-time gated FRED series "
              f"(strict={cfg.fred_strict_pub_lag}, delayed_transitions={tot_del:,}, zero bfill!)")
    return out_16, s2_8, present, fred_audit


def make_continuous_clock_v35(
    index: pd.DatetimeIndex, dt_min: np.ndarray,
    cal_active: Optional[np.ndarray] = None,
    intraday_ctx: Optional[np.ndarray] = None,
    fred_feat: Optional[np.ndarray] = None,
) -> np.ndarray:
    """37-dim global temporal + calendar-coverage + intraday macro (12) + pub-safe FRED (16)."""
    n = len(index)
    hr = index.hour.to_numpy(np.float32) + index.minute.to_numpy(np.float32) / 60.0
    dow = index.dayofweek.to_numpy(np.float32)
    roll_dist = np.cos(2.0 * np.pi * (hr - 21.5) / 24.0)
    fri_prog = np.clip((dow * 24.0 + hr) / (4.0 * 24.0 + 21.0), 0.0, 1.0)
    is_fri_late = np.clip((hr - 16.0) / 6.0, 0.0, 1.0) * (dow == 4).astype(np.float32)
    cal_a = cal_active.astype(np.float32) if cal_active is not None else np.ones(n, np.float32)
    clk9 = np.stack([
        np.sin(2.0 * np.pi * hr / 24.0),
        np.cos(2.0 * np.pi * hr / 24.0),
        np.sin(2.0 * np.pi * dow / 5.0),
        np.cos(2.0 * np.pi * dow / 5.0),
        np.log1p(np.clip(dt_min, 0.0, 1440.0) / 5.0),
        roll_dist,
        fri_prog,
        is_fri_late,
        cal_a,
    ], axis=-1).astype(np.float32)
    if intraday_ctx is None:
        intraday_ctx = np.zeros((n, len(EXTRA_MACRO_ASSETS) * 3), np.float32)
    if fred_feat is None:
        fred_feat = np.zeros((n, 16), np.float32)
    return np.concatenate([clk9, intraday_ctx.astype(np.float32), fred_feat.astype(np.float32)], axis=-1).astype(np.float32)


def _observed_only_ewm(vals: np.ndarray, obs: np.ndarray, span: int, floor: float = 1e-3) -> np.ndarray:
    """Strictly causal EWM updating ONLY on observed bars (prevents closure decay / fake reopen spikes!)."""
    n, A = vals.shape
    alpha = 2.0 / (span + 1.0)
    out = np.empty((n, A), np.float64)
    cur = np.full(A, floor, dtype=np.float64)
    seen = np.zeros(A, dtype=bool)
    for t in range(n):
        m = obs[t]
        if m.any():
            first = m & (~seen)
            if first.any():
                cur[first] = np.maximum(vals[t, first], floor)
                seen[first] = True
            upd = m & (~first)
            if upd.any():
                cur[upd] = (1.0 - alpha) * cur[upd] + alpha * vals[t, upd]
        out[t] = cur
    return np.maximum(out, floor)


def _compute_stale_age_min(index_ns: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Strictly causal minutes elapsed since asset a was last observed."""
    n, A = obs.shape
    out = np.zeros((n, A), np.float32)
    last_ts = np.full(A, index_ns[0], dtype=np.int64)
    for t in range(n):
        ts_t = int(index_ns[t])
        m = obs[t]
        last_ts[m] = ts_t
        out[t] = np.clip((ts_t - last_ts) / 60e9, 0.0, 1440.0)
    return out


def make_features_v35(
    close: np.ndarray, ret: np.ndarray, bvol: np.ndarray, bvol_20d: np.ndarray,
    half_cost: np.ndarray, obs: np.ndarray, index_ns: np.ndarray, ohl=None,
    live_spread_bps: Optional[np.ndarray] = None,
    atr_rel: Optional[np.ndarray] = None,
    train_med_spread: Optional[np.ndarray] = None,
    volume: Optional[np.ndarray] = None,
    flow_imb: Optional[np.ndarray] = None,
    spread_max_bps: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Priority Zero Fix (E): Observed-only rolling/EWM features, elapsed-time scaled lag returns,
    observed-only cross-sectional dispersion, and explicit staleness indicator (36 dims per asset).
    """
    n, A = close.shape
    lc = np.log(np.maximum(close, 1e-12))
    bv = np.maximum(bvol, 1e-5)

    # Elapsed-time normalized lagged returns (prevents weekend 72h jumps masquerading as 4h returns!)
    def _lag_ret_and_bars(k: int) -> Tuple[np.ndarray, np.ndarray]:
        r_out = np.zeros((n, A), np.float32)
        b_out = np.full((n, 1), float(k), np.float32)
        if n > k:
            r_out[k:] = (lc[k:] - lc[:-k]).astype(np.float32)
            el_bars = np.clip((index_ns[k:] - index_ns[:-k]) / (5.0 * 60e9), float(k), float(k) * 4.0)
            b_out[k:, 0] = el_bars.astype(np.float32)
        return r_out, b_out

    r1 = np.where(obs, ret, 0.0).astype(np.float32)
    r3, b3 = _lag_ret_and_bars(3)
    r6, _ = _lag_ret_and_bars(6)
    r12, b12 = _lag_ret_and_bars(12)
    r24, _ = _lag_ret_and_bars(24)
    r48, b48 = _lag_ret_and_bars(48)
    r96, _ = _lag_ret_and_bars(96)
    r288, b288 = _lag_ret_and_bars(288)

    z1 = np.clip(r1 / bv, -6.0, 6.0)
    z3 = np.clip(r3 / (bv * np.sqrt(b3)), -6.0, 6.0)
    z12 = np.clip(r12 / (bv * np.sqrt(b12)), -6.0, 6.0)
    z48 = np.clip(r48 / (bv * np.sqrt(b48)), -6.0, 6.0)
    z288 = np.clip(r288 / (bv * np.sqrt(b288)), -6.0, 6.0)

    # Observed-only cross-sectional mean & dispersion (excludes closed markets!)
    obs_f = obs.astype(np.float32)
    obs_cnt = np.maximum(obs_f.sum(axis=1, keepdims=True), 1.0)
    m12 = (z12 * obs_f).sum(axis=1, keepdims=True) / obs_cnt
    m48 = (z48 * obs_f).sum(axis=1, keepdims=True) / obs_cnt
    cs_12 = np.where(obs, z12 - m12, 0.0).astype(np.float32)
    cs_48 = np.where(obs, z48 - m48, 0.0).astype(np.float32)
    var12 = (((z12 - m12) ** 2) * obs_f).sum(axis=1, keepdims=True) / obs_cnt
    cs_disp_12 = np.broadcast_to(np.sqrt(np.maximum(var12, 0.0)), (n, A)).astype(np.float32)

    lvr20 = np.clip(np.log(bv / np.maximum(bvol_20d, 1e-5)), -2.5, 2.5)
    cost_to_vol = np.clip((2.0 * half_cost) / (bv * math.sqrt(12.0)), 0.0, 3.0)
    accel = np.clip(z3 - 0.5 * z12, -5.0, 5.0)
    trend_align = np.tanh(z12 * z48)

    if ohl is not None:
        op, hi, lo = ohl
        lhi = np.log(np.maximum(hi, 1e-12))
        llo = np.log(np.maximum(lo, 1e-12))
        df_hi, df_lo = pd.DataFrame(lhi), pd.DataFrame(llo)
        hi12 = df_hi.rolling(12, min_periods=1).max().to_numpy()
        lo12 = df_lo.rolling(12, min_periods=1).min().to_numpy()
        hi48 = df_hi.rolling(48, min_periods=1).max().to_numpy()
        lo48 = df_lo.rolling(48, min_periods=1).min().to_numpy()
        hi288 = df_hi.rolling(288, min_periods=1).max().to_numpy()
        lo288 = df_lo.rolling(288, min_periods=1).min().to_numpy()
        pos12 = np.clip((lc - lo12) / np.maximum(hi12 - lo12, 1e-6), 0.0, 1.0).astype(np.float32) * 2.0 - 1.0
        pos48 = np.clip((lc - lo48) / np.maximum(hi48 - lo48, 1e-6), 0.0, 1.0).astype(np.float32) * 2.0 - 1.0
        pos288 = np.clip((lc - lo288) / np.maximum(hi288 - lo288, 1e-6), 0.0, 1.0).astype(np.float32) * 2.0 - 1.0

        hl_span = np.maximum(hi - lo, 1e-12)
        has_rng = obs & ((hi - lo) > (1e-7 * np.maximum(close, 1e-6)))
        bar_rng = np.where(obs, np.clip(np.log(np.maximum(hi, 1e-12) / np.maximum(lo, 1e-12)) / bv, 0.0, 6.0), 0.0).astype(np.float32)
        body_ratio = np.where(has_rng, np.clip((close - op) / hl_span, -1.0, 1.0), 0.0).astype(np.float32)
        upper_wick = np.where(has_rng, np.clip((hi - np.maximum(op, close)) / hl_span, 0.0, 1.0), 0.0).astype(np.float32)
        lower_wick = np.where(has_rng, np.clip((np.minimum(op, close) - lo) / hl_span, 0.0, 1.0), 0.0).astype(np.float32)
        clv = np.where(has_rng, np.clip((2.0 * close - hi - lo) / hl_span, -1.0, 1.0), 0.0).astype(np.float32)
    else:
        df_lc = pd.DataFrame(lc)
        hi12 = df_lc.rolling(12, min_periods=1).max().to_numpy()
        lo12 = df_lc.rolling(12, min_periods=1).min().to_numpy()
        hi48 = df_lc.rolling(48, min_periods=1).max().to_numpy()
        lo48 = df_lc.rolling(48, min_periods=1).min().to_numpy()
        hi288 = df_lc.rolling(288, min_periods=1).max().to_numpy()
        lo288 = df_lc.rolling(288, min_periods=1).min().to_numpy()
        pos12 = np.clip((lc - lo12) / np.maximum(hi12 - lo12, 1e-6), 0.0, 1.0).astype(np.float32) * 2.0 - 1.0
        pos48 = np.clip((lc - lo48) / np.maximum(hi48 - lo48, 1e-6), 0.0, 1.0).astype(np.float32) * 2.0 - 1.0
        pos288 = np.clip((lc - lo288) / np.maximum(hi288 - lo288, 1e-6), 0.0, 1.0).astype(np.float32) * 2.0 - 1.0
        bar_rng = np.abs(z1)
        body_ratio = np.tanh(z1).astype(np.float32)
        upper_wick = np.zeros((n, A), np.float32)
        lower_wick = np.zeros((n, A), np.float32)
        clv = np.tanh(z1).astype(np.float32)

    if live_spread_bps is not None and train_med_spread is not None:
        log_sp_rel = np.clip(np.log(np.maximum(live_spread_bps, 0.05) / np.maximum(train_med_spread, 0.1)), -2.5, 3.5).astype(np.float32)
    else:
        log_sp_rel = np.zeros((n, A), np.float32)

    if atr_rel is not None:
        log_atr_bv = np.clip(np.log(np.maximum(atr_rel, 1e-6) / bv), -2.5, 2.5).astype(np.float32)
    else:
        log_atr_bv = np.zeros((n, A), np.float32)

    # Observed-only Volume EMAs (fixes Bug B5: zero closure decay / fake reopen spikes!)
    if volume is not None and (volume > 0).any():
        vol_c = np.where(obs, np.maximum(volume.astype(np.float64), 0.0), 0.0)
        v_ema_20d = _observed_only_ewm(vol_c, obs, span=288 * 20, floor=1e-3)
        v_ema_15m = _observed_only_ewm(vol_c, obs, span=3, floor=1e-3)
        v_ema_4h = _observed_only_ewm(vol_c, obs, span=48, floor=1e-3)
        log_vol_rel = np.where(obs, np.clip(np.log((vol_c + 1e-3) / v_ema_20d), -3.0, 3.0), 0.0).astype(np.float32)
        vol_surge_1h = np.where(obs, np.clip(np.log((v_ema_15m + 1e-3) / (v_ema_4h + 1e-3)), -2.5, 2.5), 0.0).astype(np.float32)
    else:
        vol_c = None
        log_vol_rel = np.zeros((n, A), np.float32)
        vol_surge_1h = np.zeros((n, A), np.float32)

    if flow_imb is not None:
        fi_raw = np.where(obs, np.clip(np.nan_to_num(flow_imb.astype(np.float64), nan=0.0), -1.0, 1.0), 0.0)
        flow_bar = fi_raw.astype(np.float32)
        w_flow = vol_c if vol_c is not None else obs.astype(np.float64)
        num_1h = pd.DataFrame(fi_raw * w_flow).rolling(12, min_periods=1).sum().to_numpy(np.float64)
        den_1h = pd.DataFrame(w_flow).rolling(12, min_periods=1).sum().to_numpy(np.float64)
        flow_1h = np.where(den_1h > 1e-9, np.clip(num_1h / np.maximum(den_1h, 1e-9), -1.0, 1.0), 0.0).astype(np.float32)
    else:
        flow_bar = np.zeros((n, A), np.float32)
        flow_1h = np.zeros((n, A), np.float32)

    if spread_max_bps is not None and live_spread_bps is not None:
        sm_c = np.maximum(np.nan_to_num(spread_max_bps.astype(np.float64), nan=0.0), live_spread_bps.astype(np.float64))
        spread_spike = np.where(obs, np.clip(np.log(np.maximum(sm_c, 0.05) / np.maximum(live_spread_bps.astype(np.float64), 0.05)), 0.0, 3.0), 0.0).astype(np.float32)
    else:
        spread_spike = np.zeros((n, A), np.float32)

    stale_age = _compute_stale_age_min(index_ns, obs)
    stale_feat = np.log1p(stale_age / 5.0).astype(np.float32)
    # Causal spread change indicator (for execution uncertainty awareness)
    sp_chg = np.zeros((n, A), np.float32)
    if live_spread_bps is not None and n > 1:
        sp_chg[1:] = np.where(obs[1:], np.clip(np.log(np.maximum(live_spread_bps[1:], 0.05) / np.maximum(live_spread_bps[:-1], 0.05)), -2.0, 2.0), 0.0)

    X = np.stack([
        r1 * 1e3, r6 * 1e3, r24 * 1e3, r96 * 1e3,
        z1, z3, z12, z48, z288,
        cs_12, cs_48, cs_disp_12,
        lvr20, np.log(bv * 1e4 + 1e-4), cost_to_vol,
        accel, trend_align, pos48, pos288, bar_rng,
        obs_f,
        np.clip(np.abs(r12) / np.maximum(np.abs(r48) + 1e-5, 1e-5), 0.0, 3.0),
        body_ratio, upper_wick, lower_wick, clv, pos12, log_sp_rel, log_atr_bv,
        log_vol_rel, vol_surge_1h, flow_bar, flow_1h, spread_spike,
        stale_feat, sp_chg,
    ], axis=-1).astype(np.float32)  # [n, A, 36]
    micro_s2 = np.stack([log_vol_rel / 2.0, flow_1h, spread_spike / 2.0, stale_feat / 3.0], axis=-1).astype(np.float32)
    return X, micro_s2


def compute_causal_rolling_corr(
    close: np.ndarray, obs: np.ndarray, bvol: np.ndarray, span_bars: int = 288 * 3,
) -> np.ndarray:
    """
    Strictly causal trailing observed-only pairwise correlation anchor [n, P_pairs].
    Uses ONLY past/current observed returns (ZERO future lookahead, ZERO closed-market zeros!).
    """
    n, A = close.shape
    lc = np.log(np.maximum(close, 1e-12))
    r5 = np.r_[np.zeros((1, A)), np.diff(lc, axis=0)]
    r_std = np.where(obs, np.clip(r5 / np.maximum(bvol, 1e-5), -6.0, 6.0), 0.0).astype(np.float64)
    iu, ju = np.triu_indices(A, k=1)
    P = len(iu)
    alpha = 2.0 / (span_bars + 1.0)
    out = np.zeros((n, P), np.float32)

    # Strictly causal online EMA of pairwise moments over jointly observed bars
    m_i = np.zeros(P, np.float64)
    m_j = np.zeros(P, np.float64)
    v_i = np.ones(P, np.float64)
    v_j = np.ones(P, np.float64)
    cov = np.zeros(P, np.float64)
    cnt = np.zeros(P, np.float64)
    for t in range(n):
        both = obs[t, iu] & obs[t, ju]
        if both.any():
            xi = r_std[t, iu[both]]
            xj = r_std[t, ju[both]]
            cnt[both] += 1.0
            a_e = np.maximum(alpha, 1.0 / (12.0 + cnt[both]))
            d_i = xi - m_i[both]
            d_j = xj - m_j[both]
            m_i[both] += a_e * d_i
            m_j[both] += a_e * d_j
            v_i[both] = (1.0 - a_e) * v_i[both] + a_e * (d_i * d_i)
            v_j[both] = (1.0 - a_e) * v_j[both] + a_e * (d_j * d_j)
            cov[both] = (1.0 - a_e) * cov[both] + a_e * (d_i * d_j)
        denom = np.sqrt(np.maximum(v_i * v_j, 1e-6))
        shrink = cnt / (cnt + 24.0)
        out[t] = np.clip(shrink * (cov / denom), -0.95, 0.95)
    return out


# ============================== PRIORITY ZERO B: UNIFIED WALL-CLOCK TARGETS ===========
def build_targets_and_opportunities_v35(
    close: np.ndarray, obs: np.ndarray, bvol: np.ndarray, half_cost: np.ndarray,
    index_ns: np.ndarray, cfg: CfgV35, ohl=None,
    live_spread_bps: Optional[np.ndarray] = None,
    spread_max_bps: Optional[np.ndarray] = None,
) -> dict:
    """
    Priority Zero Fix (B1): Unified Wall-Clock Elapsed-Time, Observed-Only Target Builder!
      - Every horizon (5m, 15m, 30m, 1h, 4h, 24h) aligns entry to next OBSERVED bar Open
        within `max_entry_delay_min` and exit to OBSERVED bar Close at exact elapsed wall-clock
        duration +/- tight tolerance, with minimum observed path coverage.
      - ZERO forward-filled / stale / closed-market opportunities EVER created!
      - Includes entry bar `t_fill` in MFE/MAE & exact bid/ask arithmetic returns!
      - Computes 4 archetypes, continuous trajectory (MFE, MAE_pre, t_peak), competing
        first-passage races (TP-before-SL, SL-before-TP, post-adverse recovery), multi-duration
        net R (1h, 4h, 24h), wall-clock Clean+Trap precursors (0m..60m), observed-only future
        correlations/logvol, and next-bar execution spread-expansion target!
    """
    t0 = time.time()
    n, A = close.shape
    op = ohl[0] if ohl is not None else close
    hi = ohl[1] if ohl is not None else close
    lo = ohl[2] if ohl is not None else close
    bar_ns = int(5 * 60e9)
    max_ent_ns = int(round(cfg.max_entry_delay_min * 60e9))

    y = np.zeros((n, A, H), np.float32)
    end = np.full((n, A, H), -1, np.int32)
    fill_idx_arr = np.full((n, A), -1, np.int32)
    elapsed_bars = np.zeros((n, A, H), np.float32)

    opp_arch = np.zeros((n, A, 2), np.int8)
    opp_traj = np.zeros((n, A, 2, 3), np.float32)        # (mfe_z, mae_pre_z, t_peak_frac)
    opp_net_r = np.zeros((n, A, 2), np.float32)
    fp_tgt = np.zeros((n, A, 2, 5), np.float32)          # (tp1, sl1, tp2r, sl2r, recover)
    fp_adv_mask = np.zeros((n, A, 2), bool)              # True iff adverse move >= 0.60s occurred (for cond recovery!)
    dur_net_r = np.zeros((n, A, 2, N_DUR), np.float32)   # (1h, 4h, 24h) net R
    dur_end = np.full((n, A, N_DUR), -1, np.int32)

    # Next-bar execution uncertainty target (bps): realized spread spike at t_fill vs bar t
    exec_unc_tgt = np.zeros((n, A), np.float32)
    exec_unc_end = np.full((n, A), -1, np.int32)

    mae_buf_all = (cfg.opp_close_only_mae_buf * bvol).astype(np.float64) if ohl is None else np.zeros_like(bvol, np.float64)
    target_audit: Dict[str, dict] = {}
    stale_entries_rejected = 0

    for a in range(A):
        obs_a = obs[:, a]
        pos = np.flatnonzero(obs_a)
        m = len(pos)
        if m < 64:
            target_audit[f"asset_{a}"] = dict(obs_pct=float(obs_a.mean() * 100.0), valid_4h_pct=0.0)
            continue

        ts_pos = index_ns[pos]
        o_o = op[pos, a].astype(np.float64)
        h_o = hi[pos, a].astype(np.float64)
        l_o = lo[pos, a].astype(np.float64)
        c_o = close[pos, a].astype(np.float64)
        hc_o = half_cost[pos, a].astype(np.float64)

        # Next observed fill bar for every bar t (decision made at bar-close = index_ns[t] + 5m)
        t_dec = index_ns + bar_ns
        fp = np.searchsorted(ts_pos, t_dec, side="left")
        fp_ok = fp < m
        fp_safe = np.minimum(fp, m - 1)
        ent_delay = ts_pos[fp_safe] - t_dec
        fp_ok &= (ent_delay >= 0) & (ent_delay <= max_ent_ns)
        stale_entries_rejected += int((~fp_ok).sum())
        t_fp_ok = np.flatnonzero(fp_ok)
        fill_idx_arr[t_fp_ok, a] = pos[fp[t_fp_ok]]

        # Execution spread-expansion target at t_fill (observed!)
        if live_spread_bps is not None and len(t_fp_ok):
            tf_rows = pos[fp[t_fp_ok]]
            sp_now = live_spread_bps[t_fp_ok, a].astype(np.float64)
            sp_nxt = live_spread_bps[tf_rows, a].astype(np.float64)
            sm_nxt = spread_max_bps[tf_rows, a].astype(np.float64) if spread_max_bps is not None else sp_nxt
            exp_bps = np.maximum(sm_nxt - sp_now, 0.0) + 0.5 * np.abs(sp_nxt - sp_now)
            exec_unc_tgt[t_fp_ok, a] = np.clip(exp_bps, 0.0, 80.0).astype(np.float32)
            exec_unc_end[t_fp_ok, a] = tf_rows

        # Align all 6 horizons to exact wall-clock elapsed duration on observed bars
        ep_by_h: List[Optional[np.ndarray]] = [None] * H
        ok_by_h: List[np.ndarray] = [np.zeros(n, bool) for _ in range(H)]
        for hi_idx, H_min in enumerate(HORIZONS_MIN):
            tol_e, tol_l, min_frac = HORIZON_WALL_RULES[hi_idx]
            tgt_close_ns = ts_pos[fp_safe] + int(H_min * 60e9)
            tgt_open_ns = tgt_close_ns - bar_ns
            ep_r = np.searchsorted(ts_pos, tgt_open_ns, side="left")
            ep_r_s = np.minimum(ep_r, m - 1)
            ep_l_s = np.maximum(ep_r - 1, 0)
            # Pick closer of ep_r and ep_r - 1
            err_r = np.abs(ts_pos[ep_r_s] - tgt_open_ns)
            err_l = np.abs(ts_pos[ep_l_s] - tgt_open_ns)
            use_l = (ep_r > 0) & ((ep_r >= m) | (err_l < err_r))
            ep = np.where(use_l, ep_l_s, ep_r_s)

            el_min = (ts_pos[ep] + bar_ns - ts_pos[fp_safe]) / 60e9
            n_obs_path = (ep - fp_safe + 1).astype(np.float64)
            req_obs = max(1.0, math.floor((H_min / 5.0) * min_frac))
            ok_h = (
                fp_ok
                & (ep >= fp_safe)
                & (el_min >= H_min - tol_e - 1e-6)
                & (el_min <= H_min + tol_l + 1e-6)
                & (n_obs_path >= req_obs)
            )
            t_ok = np.flatnonzero(ok_h)
            if len(t_ok):
                y[t_ok, a, hi_idx] = np.log(c_o[ep[t_ok]] / o_o[fp[t_ok]]).astype(np.float32)
                end[t_ok, a, hi_idx] = pos[ep[t_ok]]
                elapsed_bars[t_ok, a, hi_idx] = (el_min[t_ok] / 5.0).astype(np.float32)
            ep_by_h[hi_idx] = ep
            ok_by_h[hi_idx] = ok_h

        # Multi-duration realized net R (1h, 4h, 24h) using exact bid/ask fills
        for di, hi_idx in enumerate(OPP_DUR_IDX):
            t_ok = np.flatnonzero(ok_by_h[hi_idx])
            if len(t_ok):
                fp_t = fp[t_ok]
                ep_t = ep_by_h[hi_idx][t_ok]
                sig_d = np.maximum(bvol[t_ok, a].astype(np.float64) * np.sqrt(np.maximum(elapsed_bars[t_ok, a, hi_idx], 1.0)), 1e-5)
                # Exact bid/ask arithmetic net return for L and S
                p_ent_l = o_o[fp_t] * (1.0 + hc_o[fp_t])
                p_ext_l = c_o[ep_t] * (1.0 - hc_o[ep_t])
                net_l = (p_ext_l - p_ent_l) / p_ent_l
                p_ent_s = o_o[fp_t] * (1.0 - hc_o[fp_t])
                p_ext_s = c_o[ep_t] * (1.0 + hc_o[ep_t])
                net_s = (p_ent_s - p_ext_s) / p_ent_s
                dur_net_r[t_ok, a, 0, di] = np.clip(net_l / sig_d, -4.0, 4.0).astype(np.float32)
                dur_net_r[t_ok, a, 1, di] = np.clip(net_s / sig_d, -4.0, 4.0).astype(np.float32)
                dur_end[t_ok, a, di] = pos[ep_t]

        # Detailed 4h Observed-Only Path Geometry, 4 Archetypes & Competing First-Passage Races!
        t4_ok = np.flatnonzero(ok_by_h[H_4H])
        el4_audit = (ts_pos[ep_by_h[H_4H][t4_ok]] + bar_ns - ts_pos[fp[t4_ok]]) / 3600e9 if len(t4_ok) else np.array([])
        target_audit[f"asset_{a}"] = dict(
            obs_pct=round(float(obs_a.mean() * 100.0), 2),
            valid_1h_pct=round(float(ok_by_h[H_1H].mean() * 100.0), 2),
            valid_4h_pct=round(float(ok_by_h[H_4H].mean() * 100.0), 2),
            valid_24h_pct=round(float(ok_by_h[H_24H].mean() * 100.0), 2),
            elapsed_4h_min_h=round(float(el4_audit.min()), 3) if len(el4_audit) else None,
            elapsed_4h_med_h=round(float(np.median(el4_audit)), 3) if len(el4_audit) else None,
            elapsed_4h_max_h=round(float(el4_audit.max()), 3) if len(el4_audit) else None,
        )

        if len(t4_ok) == 0:
            continue

        fp4 = fp[t4_ok]
        ep4 = ep_by_h[H_4H][t4_ok]
        w_max = int(np.max(ep4 - fp4 + 1))
        offs = np.arange(0, w_max, dtype=np.int32)[None, :]      # Starts at 0 -> INCLUDES entry bar t_fill!
        step_i = np.arange(w_max, dtype=np.int32)[None, :]
        block = 16384

        for b0 in range(0, len(t4_ok), block):
            b1 = min(b0 + block, len(t4_ok))
            tb = t4_ok[b0:b1]
            fpb = fp4[b0:b1]
            epb = ep4[b0:b1]
            k_grid = np.minimum(fpb[:, None] + offs, m - 1)      # [B, w_max]
            in_win = (fpb[:, None] + offs) <= epb[:, None]       # [B, w_max]

            o_ent = o_o[fpb][:, None]
            hc_ent = hc_o[fpb][:, None]
            h_g = h_o[k_grid]
            l_g = l_o[k_grid]
            c_g = c_o[k_grid]
            hc_g = hc_o[k_grid]
            buf_b = mae_buf_all[tb, a][:, None]
            sig4 = np.maximum(bvol[tb, a].astype(np.float64) * np.sqrt(np.maximum(elapsed_bars[tb, a, H_4H], 1.0)), 1e-5)

            ts_ent = ts_pos[fpb]
            ts_span = np.maximum((ts_pos[epb] - ts_ent).astype(np.float64), float(bar_ns))

            for s_idx, s_sign in ((0, +1.0), (1, -1.0)):
                if s_sign > 0:
                    p_ent = o_ent * (1.0 + hc_ent)
                    net_fav = (h_g * (1.0 - hc_g) - p_ent) / p_ent
                    net_adv = (p_ent - l_g * (1.0 - hc_g)) / p_ent + buf_b
                    net_cls = (c_g * (1.0 - hc_g) - p_ent) / p_ent
                else:
                    p_ent = o_ent * (1.0 - hc_ent)
                    net_fav = (p_ent - l_g * (1.0 + hc_g)) / p_ent
                    net_adv = (h_g * (1.0 + hc_g) - p_ent) / p_ent + buf_b
                    net_cls = (p_ent - c_g * (1.0 + hc_g)) / p_ent

                fav_m = np.where(in_win, net_fav, -1e9)
                adv_m = np.where(in_win, net_adv, -1e9)
                k_peak = np.argmax(fav_m, axis=1)                # [B]
                mfe_raw = np.maximum(fav_m[np.arange(len(tb)), k_peak], 0.0)
                mae_all = np.maximum(adv_m.max(axis=1), 0.0)
                pre_m = in_win & (step_i <= k_peak[:, None])
                mae_pre = np.maximum(np.where(pre_m, net_adv, -1e9).max(axis=1), 0.0)
                last_k = epb - fpb
                end_r = net_cls[np.arange(len(tb)), last_k]

                mfe_z = mfe_raw / sig4
                mae_pre_z = mae_pre / sig4
                mae_all_z = mae_all / sig4
                end_z = end_r / sig4
                k_peak_pos = np.minimum(fpb + k_peak, m - 1)
                t_peak_frac = np.clip((ts_pos[k_peak_pos] - ts_ent) / ts_span, 0.0, 1.0)

                is_clean = (mfe_z >= cfg.opp_clean_mfe_z) & (mae_pre_z <= cfg.opp_clean_mae_z) & (end_z >= cfg.opp_clean_end_z)
                is_early = (~is_clean) & (mfe_z >= cfg.opp_early_mfe_z) & (mae_pre_z <= cfg.opp_early_mae_z) & (end_z > 0.0)
                is_trap = (~is_clean) & (~is_early) & (mae_all_z >= cfg.opp_trap_mae_z) & (end_z <= cfg.opp_trap_end_z)

                arch = np.zeros(len(tb), np.int8)
                arch[is_trap] = ARCH_TRAP
                arch[is_early] = ARCH_EARLY
                arch[is_clean] = ARCH_CLEAN
                opp_arch[tb, a, s_idx] = arch
                opp_traj[tb, a, s_idx, 0] = np.clip(mfe_z, 0.0, 5.0).astype(np.float32)
                opp_traj[tb, a, s_idx, 1] = np.clip(mae_pre_z, 0.0, 5.0).astype(np.float32)
                opp_traj[tb, a, s_idx, 2] = t_peak_frac.astype(np.float32)
                opp_net_r[tb, a, s_idx] = np.clip(end_z - 0.30 * mae_pre_z, -4.0, 4.0).astype(np.float32)

                # Competing First-Passage Barrier Races (conservative same-bar tie -> SL first!)
                fav_z = net_fav / sig4[:, None]
                adv_z = net_adv / sig4[:, None]
                cls_z = net_cls / sig4[:, None]
                inf_step = w_max + 1

                for pair_i, (tp_thr, sl_thr) in enumerate(((1.0, 1.0), (1.5, 0.75))):
                    h_tp = in_win & (fav_z >= tp_thr)
                    h_sl = in_win & (adv_z >= sl_thr)
                    t_tp = np.where(h_tp.any(axis=1), np.argmax(h_tp, axis=1), inf_step)
                    t_sl = np.where(h_sl.any(axis=1), np.argmax(h_sl, axis=1), inf_step)
                    fp_tgt[tb, a, s_idx, 2 * pair_i + 0] = ((t_tp < t_sl) & (t_tp < inf_step)).astype(np.float32)
                    fp_tgt[tb, a, s_idx, 2 * pair_i + 1] = ((t_sl <= t_tp) & (t_sl < inf_step)).astype(np.float32)

                # Conditional recovery after >= 0.60 sigma adverse move
                h_adv = in_win & (adv_z >= 0.60)
                t_adv = np.where(h_adv.any(axis=1), np.argmax(h_adv, axis=1), inf_step)
                had_adv = t_adv < inf_step
                after_adv = in_win & (step_i > t_adv[:, None])
                max_rec = np.where(after_adv, cls_z, -1e9).max(axis=1)
                fp_adv_mask[tb, a, s_idx] = had_adv
                fp_tgt[tb, a, s_idx, 4] = (had_adv & (max_rec >= 0.25)).astype(np.float32)

    # Wall-Clock Exact Precursor Targets (0m, 5m, 15m, 30m, 60m) for BOTH Clean2R+ AND Trap!
    prec_clean = np.zeros((n, A, 2, N_PREC), np.float32)
    prec_trap = np.zeros((n, A, 2, N_PREC), np.float32)
    prec_end = np.full((n, A, N_PREC), -1, np.int32)
    end_4h = end[:, :, H_4H]
    clean_bin = (opp_arch == ARCH_CLEAN).astype(np.float32)
    trap_bin = (opp_arch == ARCH_TRAP).astype(np.float32)

    for li, lead_min in enumerate(PRECURSOR_LEADS_MIN):
        if lead_min == 0:
            prec_clean[:, :, :, li] = clean_bin
            prec_trap[:, :, :, li] = trap_bin
            prec_end[:, :, li] = end_4h
        else:
            tgt_ts = index_ns + int(lead_min * 60e9)
            fut_idx = np.searchsorted(index_ns, tgt_ts, side="left")
            ok_l = (fut_idx < n) & (index_ns[np.minimum(fut_idx, n - 1)] == tgt_ts)
            t_l = np.flatnonzero(ok_l)
            if len(t_l):
                f_l = fut_idx[t_l]
                prec_clean[t_l, :, :, li] = clean_bin[f_l]
                prec_trap[t_l, :, :, li] = trap_bin[f_l]
                prec_end[t_l, :, li] = end_4h[f_l]

    # Past returns & gates / path continuation (aligned strictly to wall-clock y & end!)
    lc = np.log(np.maximum(close, 1e-12))
    past_ret = np.zeros((n, A, 3), np.float32)
    for k, lag_min in enumerate((15, 60, 240)):
        idx_l = np.searchsorted(index_ns, index_ns - int(lag_min * 60e9), side="left")
        ok_p = (idx_l < np.arange(n)) & (np.abs((index_ns - index_ns[np.minimum(idx_l, n - 1)]) / 60e9 - lag_min) <= 15.0)
        tp = np.flatnonzero(ok_p)
        if len(tp):
            past_ret[tp, :, k] = (lc[tp] - lc[idx_l[tp]]).astype(np.float32)

    bv = np.maximum(bvol, 1e-5)
    sig_15m = bv * np.sqrt(np.maximum(elapsed_bars[:, :, H_15M], 3.0))
    sig_1h = bv * np.sqrt(np.maximum(elapsed_bars[:, :, H_1H], 12.0))
    sig_4h = bv * np.sqrt(np.maximum(elapsed_bars[:, :, H_4H], 48.0))
    y15, y1h, y4h = y[:, :, H_15M], y[:, :, H_1H], y[:, :, H_4H]
    gate_1h = np.stack([(y1h > cfg.vol_gate_k_1h * sig_1h), (-y1h > cfg.vol_gate_k_1h * sig_1h)], axis=-1).astype(np.float32)
    gate_4h = np.stack([(y4h > cfg.vol_gate_k_4h * sig_4h), (-y4h > cfg.vol_gate_k_4h * sig_4h)], axis=-1).astype(np.float32)

    rp15, rp1h = past_ret[:, :, 0], past_ret[:, :, 1]
    path_tgt = np.stack([
        ((rp15 * y1h) > 0).astype(np.float32),
        ((rp1h * y4h) > 0).astype(np.float32),
        ((y15 * (y1h - y15)) > 0).astype(np.float32),
        ((y1h * (y4h - y1h)) > 0).astype(np.float32),
    ], axis=-1)
    path_valid = np.stack([
        (end[:, :, H_1H] >= 0) & (np.abs(rp15) > 0.35 * sig_15m),
        (end[:, :, H_4H] >= 0) & (np.abs(rp1h) > 0.35 * sig_1h),
        (end[:, :, H_1H] >= 0) & (end[:, :, H_15M] >= 0) & (np.abs(y15) > 0.20 * sig_15m),
        (end[:, :, H_4H] >= 0) & (end[:, :, H_1H] >= 0) & (np.abs(y1h) > 0.20 * sig_1h),
    ], axis=-1)

    # Observed-Only Future 4h Wall-Clock Realized Correlation & Log-Volatility (Fixes Bug B5!)
    r5_obs = np.where(obs, np.clip(np.r_[np.zeros((1, A)), np.diff(lc, axis=0)] / bv, -6.0, 6.0), 0.0).astype(np.float64)
    obs_f64 = obs.astype(np.float64)
    iu, ju = np.triu_indices(A, k=1)
    P_pairs = len(iu)
    fut_corr = np.zeros((n, P_pairs), np.float32)
    fut_corr_pair_valid = np.zeros((n, P_pairs), bool)
    fut_logvol = np.zeros((n, A), np.float32)
    fut_logvol_valid = np.zeros((n, A), bool)
    fut_corr_end = np.full(n, -1, np.int32)

    # Wall-clock 4h end row for the shared timeline
    tgt_4h_ns = index_ns + int(240 * 60e9)
    end_w4 = np.searchsorted(index_ns, tgt_4h_ns, side="left")
    ok_w4 = (end_w4 < n) & (np.abs((index_ns[np.minimum(end_w4, n - 1)] - index_ns) / 60e9 - 240.0) <= 15.0)
    t_w4 = np.flatnonzero(ok_w4)
    if len(t_w4):
        e_w4 = end_w4[t_w4]
        fut_corr_end[t_w4] = e_w4
        # Per-asset observed-only future log-vol via prefix sums
        cs_cnt = np.vstack([np.zeros((1, A)), np.cumsum(obs_f64, axis=0)])
        cs_r = np.vstack([np.zeros((1, A)), np.cumsum(r5_obs, axis=0)])
        cs_r2 = np.vstack([np.zeros((1, A)), np.cumsum(r5_obs * r5_obs, axis=0)])
        cnt_w = cs_cnt[e_w4 + 1] - cs_cnt[t_w4 + 1]
        s1_w = cs_r[e_w4 + 1] - cs_r[t_w4 + 1]
        s2_w = cs_r2[e_w4 + 1] - cs_r2[t_w4 + 1]
        ok_lv = cnt_w >= 24.0
        var_w = np.where(ok_lv, np.maximum(s2_w / np.maximum(cnt_w, 1.0) - (s1_w / np.maximum(cnt_w, 1.0)) ** 2, 1e-4), 1.0)
        fut_logvol[t_w4] = np.clip(0.5 * np.log(var_w), -3.0, 3.0).astype(np.float32)
        fut_logvol_valid[t_w4] = ok_lv

        # Pairwise jointly-observed future correlation via prefix sums
        for p_idx, (ia, ja) in enumerate(zip(iu, ju)):
            both = obs_f64[:, ia] * obs_f64[:, ja]
            ri = r5_obs[:, ia] * both
            rj = r5_obs[:, ja] * both
            c_b = np.r_[0.0, np.cumsum(both)]
            c_i = np.r_[0.0, np.cumsum(ri)]
            c_j = np.r_[0.0, np.cumsum(rj)]
            c_ii = np.r_[0.0, np.cumsum(ri * ri)]
            c_jj = np.r_[0.0, np.cumsum(rj * rj)]
            c_ij = np.r_[0.0, np.cumsum(ri * rj)]
            nb = c_b[e_w4 + 1] - c_b[t_w4 + 1]
            ok_p = nb >= 24.0
            nb_s = np.maximum(nb, 1.0)
            mi = (c_i[e_w4 + 1] - c_i[t_w4 + 1]) / nb_s
            mj = (c_j[e_w4 + 1] - c_j[t_w4 + 1]) / nb_s
            vi = np.maximum((c_ii[e_w4 + 1] - c_ii[t_w4 + 1]) / nb_s - mi * mi, 1e-4)
            vj = np.maximum((c_jj[e_w4 + 1] - c_jj[t_w4 + 1]) / nb_s - mj * mj, 1e-4)
            cv = (c_ij[e_w4 + 1] - c_ij[t_w4 + 1]) / nb_s - mi * mj
            fut_corr[t_w4, p_idx] = np.where(ok_p, np.clip(cv / (np.sqrt(vi * vj) + 1e-6), -0.98, 0.98), 0.0).astype(np.float32)
            fut_corr_pair_valid[t_w4, p_idx] = ok_p

    # Market Belief Revision 4-way explanation target per (t, a):
    # 0=Noise, 1=BullOpp (L Clean/Early & not S Clean), 2=BearOpp (S Clean/Early & not L Clean), 3=Trap/Stress
    belief_tgt = np.zeros((n, A), np.int8)
    l_arch, s_arch = opp_arch[:, :, 0], opp_arch[:, :, 1]
    l_good = l_arch >= ARCH_EARLY
    s_good = s_arch >= ARCH_EARLY
    any_trap = (l_arch == ARCH_TRAP) | (s_arch == ARCH_TRAP)
    belief_tgt[any_trap] = 3
    belief_tgt[l_good & (~s_good)] = 1
    belief_tgt[s_good & (~l_good)] = 2
    belief_tgt[(l_arch == ARCH_CLEAN) & (~(s_arch == ARCH_CLEAN))] = 1
    belief_tgt[(s_arch == ARCH_CLEAN) & (~(l_arch == ARCH_CLEAN))] = 2

    ok_a = end_4h >= 0
    if ok_a.any():
        rates = [float((opp_arch[ok_a] == c).mean() * 100.0) for c in range(N_ARCH)]
        fp_rates = [float(fp_tgt[:, :, :, k][ok_a].mean() * 100.0) for k in range(4)]
        rec_rate = float(fp_tgt[:, :, :, 4][ok_a[:, :, None] & fp_adv_mask].mean() * 100.0) if (ok_a[:, :, None] & fp_adv_mask).any() else 0.0
        print(f"[targets-v3.5] Wall-Clock Observed-Only Targets built in {time.time()-t0:.2f}s | "
              f"Abstain={rates[0]:.1f}% Trap={rates[1]:.1f}% Early={rates[2]:.1f}% Clean2R+={rates[3]:.1f}% | "
              f"FP(TP2R={fp_rates[2]:.1f}%, SL2R={fp_rates[3]:.1f}%, Recov|Adv={rec_rate:.1f}%)")

    return dict(
        y=y, end=end, fill_idx=fill_idx_arr, elapsed_bars=elapsed_bars,
        past_ret=past_ret, gate_1h=gate_1h, gate_4h=gate_4h,
        path_tgt=path_tgt, path_valid=path_valid,
        fut_corr=fut_corr, fut_corr_pair_valid=fut_corr_pair_valid,
        fut_logvol=fut_logvol, fut_logvol_valid=fut_logvol_valid, fut_corr_end=fut_corr_end,
        opp_arch=opp_arch, opp_traj=opp_traj, opp_net_r=opp_net_r,
        fp_tgt=fp_tgt, fp_adv_mask=fp_adv_mask,
        dur_net_r=dur_net_r, dur_end=dur_end,
        prec_clean=prec_clean, prec_trap=prec_trap, prec_end=prec_end,
        belief_tgt=belief_tgt,
        exec_unc_tgt=exec_unc_tgt, exec_unc_end=exec_unc_end,
        target_audit=target_audit, stale_entries_rejected=stale_entries_rejected,
    )


class DataV35:
    pass


def load_data_v35(cfg: CfgV35) -> DataV35:
    pq = resolve_path(cfg.parquet, ("phoenix_macro_5m", "apex_multi_asset"), ".parquet")
    if not pq.exists() and str(cfg.parquet).endswith(".csv"):
        pq = Path(cfg.parquet)
    print(f"[data-v3.5] tape: {pq}")
    df = pd.read_csv(pq, index_col=0, parse_dates=True) if pq.suffix.lower() == ".csv" else pd.read_parquet(pq)
    df.index = pd.DatetimeIndex(df.index)
    was_tz_naive = df.index.tz is None
    df.index = df.index.tz_localize("UTC") if was_tz_naive else df.index.tz_convert("UTC")
    n_dups = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if cfg.start_date:
        df = df[df.index >= pd.Timestamp(cfg.start_date, tz="UTC")]

    cal = load_calendar_raw(resolve_path(
        cfg.events_csv,
        ("phoenix_events_2020_2026_utc", "phoenix_events", "forex_factory_events", "forex_factory"),
        ".csv",
    ))
    if cfg.cap_to_calendar and len(cal) > 0 and cfg.split_fracs is None:
        cal_last_ts = pd.Timestamp(int(cal["ts_ns"].max()), unit="ns", tz="UTC")
        before_n = len(df)
        df = df[df.index <= cal_last_ts]
        print(f"[calendar-cap] trimmed tape end to {cal_last_ts} ({len(df):,}/{before_n:,} rows)")

    if cfg.max_rows:
        df = df.iloc[:cfg.max_rows]

    assets = [a for a in ASSETS_ALL if f"{a}_Close" in df.columns]
    if len(assets) < 2:
        raise RuntimeError(f"found assets {assets}; expected EURUSD_Close etc.")
    A = len(assets)

    close = df[[f"{a}_Close" for a in assets]].to_numpy(np.float64)
    close = np.where(close > 0, close, np.nan)
    close = pd.DataFrame(close).ffill().to_numpy()
    first_ok = int(np.nanargmax(~np.isnan(close).any(1))) if (~np.isnan(close).any(1)).any() else 0
    df, close = df.iloc[first_ok:], close[first_ok:]
    n = len(df)

    obs = (
        (df[[f"{a}_Observed" for a in assets]].to_numpy() > 0.5)
        if all(f"{a}_Observed" in df.columns for a in assets)
        else np.ones((n, A), bool)
    )
    ret_raw = (
        df[[f"{a}_LogReturn" for a in assets]].to_numpy(np.float32)
        if all(f"{a}_LogReturn" in df.columns for a in assets)
        else np.r_[np.zeros((1, A)), np.diff(np.log(close), axis=0)].astype(np.float32)
    )
    ret_raw = np.nan_to_num(ret_raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_clip_ret = int((np.abs(ret_raw) > 0.12).sum())
    ret = np.where(obs, np.clip(ret_raw, -0.12, 0.12), 0.0).astype(np.float32)

    ohl = None
    if all(f"{a}_{k}" in df.columns for a in assets for k in ("Open", "High", "Low")):
        o_l = []
        for k in ("Open", "High", "Low"):
            raw_k = df[[f"{a}_{k}" for a in assets]].to_numpy(np.float64)
            raw_k = np.where(raw_k > 0, raw_k, np.nan)
            arr_k = pd.DataFrame(raw_k).ffill().to_numpy()
            arr_k = np.where(np.isfinite(arr_k), arr_k, close)
            o_l.append(arr_k)
        op_a = o_l[0]
        hi_a = np.maximum(o_l[1], np.maximum(op_a, close))
        lo_a = np.minimum(o_l[2], np.minimum(op_a, close))
        ohl = (op_a, hi_a, lo_a)

    index = df.index
    index_ns = to_ns(index)
    dt = np.clip(np.r_[5.0, np.diff(index_ns) / 60e9].astype(np.float32), 0.0, 10080.0)

    if cfg.split_fracs is not None:
        cuts = [int(n * cfg.split_fracs[0]), int(n * cfg.split_fracs[1]), int(n * cfg.split_fracs[2]), n]
        train_end_ns = int(index_ns[cuts[0] - 1])
    else:
        cuts = [int(index.searchsorted(pd.Timestamp(d, tz="UTC")))
                for d in (cfg.train_end, cfg.val_model_end, cfg.val_select_end, cfg.test_end)]
        cuts[3] = min(cuts[3], n)
        train_end_ns = int(pd.Timestamp(cfg.train_end, tz="UTC").value)
    if not (0 < cuts[0] < cuts[1] < cuts[2] < cuts[3]):
        raise RuntimeError(f"Invalid 4-way split cuts={cuts} for n={n}")

    has_real_spread = all(f"{a}_Spread" in df.columns for a in assets)
    has_spread_max = all(f"{a}_SpreadMax" in df.columns for a in assets)
    has_volume = all(f"{a}_Volume" in df.columns for a in assets)
    has_flow = all(f"{a}_FlowImb" in df.columns for a in assets)

    print(f"[data-v3.5] {n:,} rows, {A} assets | OHLC={ohl is not None} | RealSpread={has_real_spread} "
          f"| SpreadMax={has_spread_max} | Volume={has_volume} | FlowImb={has_flow} | ZERO hardcoded blocking!")
    print(f"[splits] TRAIN=[0:{cuts[0]}] ({index[0].date()}->{index[cuts[0]-1].date()}) | "
          f"VAL_MODEL=[{cuts[0]}:{cuts[1]}] ({index[cuts[0]].date()}->{index[cuts[1]-1].date()}) | "
          f"VAL_SELECT=[{cuts[1]}:{cuts[2]}] ({index[cuts[1]].date()}->{index[cuts[2]-1].date()}) | "
          f"TEST=[{cuts[2]}:{cuts[3]}] ({index[cuts[2]].date()}->{index[cuts[3]-1].date()}) | embargo={cfg.embargo_bars}")

    cal_active = (index_ns >= int(cal["ts_ns"].min())).astype(np.float32) if len(cal) > 0 else np.zeros(n, np.float32)
    ev = build_event_tensors_v35(index_ns, cal, cfg, train_end_ns)
    bvol = causal_baseline_vol_v35(ret, obs, ev.active_window, span=cfg.vol_span,
                                   prior_sigma=cfg.vol_prior_sigma, prior_kappa=cfg.vol_prior_kappa)
    bvol_20d = causal_ema_vol_v35(bvol, obs, span_bars=288 * 20)

    hr_f = (index.hour.to_numpy(np.float32) + index.minute.to_numpy(np.float32) / 60.0)
    dow_i = index.dayofweek.to_numpy(np.int32)
    roll_bell = np.exp(-0.5 * ((np.minimum(np.abs(hr_f - 21.75), 24.0 - np.abs(hr_f - 21.75))) / 0.85) ** 2).astype(np.float32)
    fri_bell = (np.clip((hr_f - 17.5) / 3.5, 0.0, 1.0) * (dow_i == 4).astype(np.float32)).astype(np.float32)
    base_spread = np.array([BASE_SPREAD_BPS.get(a, 2.0) for a in assets], np.float32)[None, :]

    if has_real_spread:
        sp_raw = df[[f"{a}_Spread" for a in assets]].to_numpy(np.float64)
        sp_raw = np.where(np.isfinite(sp_raw) & (sp_raw > 0.0), sp_raw, np.nan)
        sp_ff = pd.DataFrame(sp_raw).ffill().to_numpy()
        live_spread_bps = np.clip(np.where(np.isfinite(sp_ff), sp_ff, base_spread), 0.05, 150.0).astype(np.float32)
        half_cost = ((0.5 * live_spread_bps + cfg.one_way_slippage_bps) * 1e-4).astype(np.float32)
    else:
        # Strictly causal synthetic spread using past-only bvol_20d ratio (zero future cuts[0] mean!)
        vol_fac = np.clip(bvol / np.maximum(bvol_20d, 1e-6) - 1.0, 0.0, 2.5)
        spread_mult = (
            1.0 + cfg.vol_cost_mult * vol_fac
            + cfg.event_cost_mult * ev.active_window.astype(np.float32)[:, None]
            + cfg.rollover_cost_mult * roll_bell[:, None]
            + cfg.friday_cost_mult * fri_bell[:, None]
        )
        live_spread_bps = (base_spread * spread_mult).astype(np.float32)
        half_cost = ((0.5 * live_spread_bps + cfg.one_way_slippage_bps) * 1e-4).astype(np.float32)

    # TRAIN median spread strictly on OBSERVED TRAIN bars!
    train_med_spread = np.empty((1, A), np.float32)
    for a in range(A):
        m_a = obs[:cuts[0], a]
        train_med_spread[0, a] = max(float(np.median(live_spread_bps[:cuts[0], a][m_a])) if m_a.any() else float(base_spread[0, a]), 0.1)

    atr_rel = causal_observed_atr14(ohl[0], ohl[1], ohl[2], close, obs) if ohl is not None else bvol.copy()
    vol_arr = df[[f"{a}_Volume" for a in assets]].to_numpy(np.float32) if has_volume else None
    flow_arr = df[[f"{a}_FlowImb" for a in assets]].to_numpy(np.float32) if has_flow else None
    sp_max_arr = None
    if has_spread_max:
        sm_raw = df[[f"{a}_SpreadMax" for a in assets]].to_numpy(np.float64)
        sm_raw = np.where(np.isfinite(sm_raw) & (sm_raw > 0.0), sm_raw, np.nan)
        sm_ff = pd.DataFrame(sm_raw).ffill().to_numpy()
        sp_max_arr = np.clip(np.where(np.isfinite(sm_ff), sm_ff, live_spread_bps), 0.05, 350.0).astype(np.float32)

    intraday_ctx, ctx_4h, intraday_present = build_intraday_macro_context_v35(df, index_ns, cfg)
    fred_feat, fred_s2, fred_present, fred_audit = build_fred_macro_features_v35(df, index, index_ns, cuts, cfg)
    macro_s2_feat = np.concatenate([ctx_4h, fred_s2], axis=-1).astype(np.float32)

    del df
    gc.collect()

    X, micro_s2 = make_features_v35(
        close, ret, bvol, bvol_20d, half_cost, obs, index_ns, ohl,
        live_spread_bps, atr_rel, train_med_spread,
        volume=vol_arr, flow_imb=flow_arr, spread_max_bps=sp_max_arr,
    )
    f_mean = X[:cuts[0]].mean(axis=0, keepdims=True)
    f_std = np.maximum(X[:cuts[0]].std(axis=0, keepdims=True), 1e-6)
    X = np.clip((X - f_mean) / f_std, -8.0, 8.0).astype(np.float32)

    causal_roll_corr = compute_causal_rolling_corr(close, obs, bvol, span_bars=288 * 10)
    tgts = build_targets_and_opportunities_v35(
        close, obs, bvol, half_cost, index_ns, cfg, ohl=ohl,
        live_spread_bps=live_spread_bps, spread_max_bps=sp_max_arr,
    )
    del vol_arr, flow_arr, sp_max_arr

    # Strictly purged TRAIN scaling (zero boundary leak into VAL_MODEL!)
    ok_tr = (tgts["end"] >= 0) & (tgts["end"] < cuts[0])
    scale = np.ones((A, H), np.float32)
    for a in range(A):
        for h in range(H):
            m = ok_tr[:, a, h]
            if m.sum() > 30:
                scale[a, h] = max(float(tgts["y"][m, a, h].std()), 1e-5)

    # Strictly purged static_train_corr (Fixes Bug L7: guards fut_corr_end < cuts[0]!)
    tr_corr_ok = (tgts["fut_corr_end"][:cuts[0]] >= 0) & (tgts["fut_corr_end"][:cuts[0]] < cuts[0])
    P_pairs = A * (A - 1) // 2
    static_train_corr = np.zeros(P_pairs, np.float32)
    if tr_corr_ok.any():
        fc_tr = tgts["fut_corr"][:cuts[0]]
        pv_tr = tgts["fut_corr_pair_valid"][:cuts[0]] & tr_corr_ok[:, None]
        for p_i in range(P_pairs):
            if pv_tr[:, p_i].any():
                static_train_corr[p_i] = float(fc_tr[pv_tr[:, p_i], p_i].mean())

    train_med_bvol = np.empty((1, A), np.float32)
    for a in range(A):
        m_a = obs[:cuts[0], a]
        train_med_bvol[0, a] = max(float(np.median(bvol[:cuts[0], a][m_a])) if m_a.any() else 5e-4, 1e-6)

    # Build machine-readable leakage & data integrity audit report
    target_audit_named = {assets[int(k.split("_")[1])]: v for k, v in tgts["target_audit"].items()}
    purged_tr_4h = int(((tgts["end"][:cuts[0], :, H_4H] >= cuts[0])).sum())
    leakage_report = dict(
        version="PHOENIX-WORLD v3.5",
        rows=int(n),
        assets=assets,
        timestamps=dict(
            utc_enforced=True,
            was_tz_naive=was_tz_naive,
            monotonic_increasing=bool(index.is_monotonic_increasing),
            unique=bool(index.is_unique),
            duplicates_removed=n_dups,
            start_utc=str(index[0]),
            end_utc=str(index[-1]),
            pct_5m_contiguous=round(float((dt[1:] == 5.0).mean() * 100.0), 3) if n > 1 else 100.0,
            max_gap_hours=round(float(dt[1:].max() / 60.0), 2) if n > 1 else 0.0,
        ),
        volatility_integrity=dict(
            past_only_warmup=True,
            prior_sigma=cfg.vol_prior_sigma,
            prior_kappa=cfg.vol_prior_kappa,
            observed_only_updates=True,
            event_frozen_updates=True,
            clipped_extreme_feature_returns=n_clip_ret,
        ),
        event_integrity=ev.release_audit,
        fred_integrity=dict(
            strict_publication_lag=bool(cfg.fred_strict_pub_lag),
            zero_leading_nan_bfill=True,
            active_series=fred_present,
            per_series=fred_audit,
            vintage_note="FRED CSV serves latest revised vintages; DFII10/T10YIE/US_HY_OAS flagged moderate revision risk.",
        ),
        intraday_macro_present=intraday_present,
        target_validity=dict(
            wall_clock_aligned=True,
            includes_entry_bar_t_fill=True,
            zero_stale_price_opportunities=True,
            stale_entries_rejected=int(tgts["stale_entries_rejected"]),
            close_only_mae_buf_active=bool(ohl is None),
            close_only_mae_buf_sigma=float(cfg.opp_close_only_mae_buf if ohl is None else 0.0),
            per_asset=target_audit_named,
        ),
        split_integrity=dict(
            cuts=cuts,
            embargo_bars=int(cfg.embargo_bars),
            purged_train_4h_boundary_labels=purged_tr_4h,
            static_train_corr_purged=True,
            scalers_fit_on_train_only=True,
        ),
    )

    D = DataV35()
    D.cfg, D.assets, D.index, D.index_ns, D.n, D.A, D.cuts = cfg, assets, index, index_ns, n, A, cuts
    D.fx_idx = [assets.index(a) for a in FX_ASSETS if a in assets]
    D.comm_idx = [assets.index(a) for a in COMM_ASSETS if a in assets]
    D.all_idx = list(range(A))
    D.X = X
    D.clock = make_continuous_clock_v35(index, dt, cal_active, intraday_ctx, fred_feat)
    D.dt = dt
    D.macro_s2_feat = macro_s2_feat
    D.micro_s2_feat = micro_s2
    D.ev = ev
    D.bvol, D.bvol_20d = bvol, bvol_20d
    D.train_med_bvol = train_med_bvol
    D.vol_ratio = (bvol / train_med_bvol).astype(np.float32)
    D.roll_bell = roll_bell
    D.utc_hour = index.hour.to_numpy(np.int32)
    D.dow = dow_i
    D.close, D.ret, D.obs, D.ohl = close, ret, obs, ohl
    D.half_cost, D.base_spread, D.live_spread_bps = half_cost, base_spread, live_spread_bps
    D.has_real_spread = has_real_spread
    D.causal_roll_corr = causal_roll_corr
    D.y, D.yn, D.end, D.scale = tgts["y"], (tgts["y"] / scale[None]).astype(np.float32), tgts["end"], scale
    D.fill_idx, D.elapsed_bars = tgts["fill_idx"], tgts["elapsed_bars"]
    D.past_ret = tgts["past_ret"]
    D.gate_1h, D.gate_4h = tgts["gate_1h"], tgts["gate_4h"]
    D.path_tgt, D.path_valid = tgts["path_tgt"], tgts["path_valid"]
    D.fut_corr, D.fut_corr_pair_valid = tgts["fut_corr"], tgts["fut_corr_pair_valid"]
    D.fut_logvol, D.fut_logvol_valid, D.fut_corr_end = tgts["fut_logvol"], tgts["fut_logvol_valid"], tgts["fut_corr_end"]
    D.opp_arch, D.opp_traj, D.opp_net_r = tgts["opp_arch"], tgts["opp_traj"], tgts["opp_net_r"]
    D.fp_tgt, D.fp_adv_mask = tgts["fp_tgt"], tgts["fp_adv_mask"]
    D.dur_net_r, D.dur_end = tgts["dur_net_r"], tgts["dur_end"]
    D.prec_clean, D.prec_trap, D.prec_end = tgts["prec_clean"], tgts["prec_trap"], tgts["prec_end"]
    D.belief_tgt = tgts["belief_tgt"]
    D.exec_unc_tgt, D.exec_unc_end = tgts["exec_unc_tgt"], tgts["exec_unc_end"]
    D.static_train_corr = static_train_corr
    D.feat_mean, D.feat_std = f_mean, f_std
    D.leakage_report = leakage_report
    D.warm = 96
    return D


# ============================== STAGE 1: PHOENIX-WORLD v3.5 BACKBONE ==================
class RawEventEncoderV35(nn.Module):
    """Encodes scheduled (upcoming + in-flight t=0m, ZERO actuals!) & post-release (>=+5m) events."""
    def __init__(self, vocab_size: int, d_model: int, n_out_tokens: int = 4):
        super().__init__()
        self.id_emb = nn.Embedding(vocab_size, 24)
        self.ccy_emb = nn.Embedding(len(CCY_LIST), 8)
        self.imp_emb = nn.Embedding(4, 4)
        self.pre_proj = nn.Sequential(nn.Linear(24 + 8 + 4 + 5, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.post_proj = nn.Sequential(nn.Linear(24 + 8 + 4 + 5, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.slot_pos = nn.Parameter(torch.randn(1, 1, n_out_tokens, d_model) * 0.02)

    def forward(self, pre_id, pre_ccy, pre_imp, pre_num, post_id, post_ccy, post_imp, post_num):
        ep = torch.cat([self.id_emb(pre_id), self.ccy_emb(pre_ccy), self.imp_emb(pre_imp), pre_num], dim=-1)
        eq = torch.cat([self.id_emb(post_id), self.ccy_emb(post_ccy), self.imp_emb(post_imp), post_num], dim=-1)
        toks = torch.cat([self.pre_proj(ep), self.post_proj(eq)], dim=2)
        return toks + self.slot_pos[:, :, :toks.shape[2], :]


class LearnableSelective4ClockScan(nn.Module):
    """Preserved v3.4 foundation: continuous-time selective 4-clock scan (exact FP64-cumsum lower-tri)."""
    def __init__(self, d_model: int, taus_init: Tuple[float, ...] = (15.0, 60.0, 240.0, 1440.0), drop: float = 0.1):
        super().__init__()
        self.n_clocks = len(taus_init)
        assert d_model % self.n_clocks == 0
        self.d_c = d_model // self.n_clocks
        self.log_taus = nn.Parameter(torch.log(torch.tensor(taus_init, dtype=torch.float32)))
        self.norm = nn.LayerNorm(d_model)
        self.u_proj = nn.Linear(d_model, d_model)
        self.rate_gate = nn.Linear(d_model, self.n_clocks)
        self.out_gate = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

    def _effective_taus(self) -> torch.Tensor:
        return torch.exp(self.log_taus.clamp(math.log(5.0), math.log(2880.0)))

    def forward(self, x: torch.Tensor, dt_min: torch.Tensor, h0: Optional[torch.Tensor] = None,
                sequential: bool = False):
        B, T, A, d = x.shape
        xn = self.norm(x)
        u = self.u_proj(xn).view(B, T, A, self.n_clocks, self.d_c)
        rate_mult = 0.25 + 2.0 * torch.sigmoid(self.rate_gate(xn))
        taus = self._effective_taus().view(1, 1, 1, self.n_clocks)
        dt = dt_min.view(B, T, 1, 1).clamp(min=0.0, max=1440.0)
        delta = ((dt.double() * rate_mult.double()) / taus.double()).clamp(1e-6, 30.0)
        alpha_d = torch.exp(-delta)
        one_m_a = (1.0 - alpha_d).to(x.dtype)

        if h0 is None:
            h_init = torch.zeros(B, A, self.n_clocks, self.d_c, device=x.device, dtype=x.dtype)
        else:
            h_init = h0.view(B, A, self.n_clocks, self.d_c)

        if sequential or T == 1:
            hs = []
            h = h_init
            alpha = alpha_d.to(x.dtype)
            for t in range(T):
                a_t = alpha[:, t].unsqueeze(-1)
                h = a_t * h + (1.0 - a_t) * u[:, t]
                hs.append(h)
            h_seq = torch.stack(hs, dim=1)
        else:
            L = torch.cumsum(delta, dim=1)
            L_f = L.to(x.dtype)
            diff = L_f[:, :, None, :, :] - L_f[:, None, :, :, :]
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)).view(1, T, T, 1, 1)
            diff_safe = torch.where(mask, diff.clamp(min=0.0), torch.zeros_like(diff))
            Wt = torch.exp(-diff_safe) * mask.to(x.dtype)
            u_in = u * one_m_a.unsqueeze(-1)
            h_from_u = torch.einsum("btsac,bsacd->btacd", Wt, u_in)
            h_from_0 = h_init.unsqueeze(1) * torch.exp(-L_f).unsqueeze(-1)
            h_seq = h_from_0 + h_from_u

        h_last = h_seq[:, -1].reshape(B, A, d)
        g_out = torch.sigmoid(self.out_gate(xn)).view(B, T, A, self.n_clocks, self.d_c)
        y_clocks = h_seq * g_out
        out = x + self.drop(self.out_proj(y_clocks.reshape(B, T, A, d)))
        return out, h_last, rate_mult, y_clocks


class AlignedMultiHorizonModule(nn.Module):
    """
    v3.5 Fix for Bug B3 & Section 6 Cross-Horizon Reasoning:
      - Keeps the 4 clocks independent in `LearnableSelective4ClockScan`, then projects each clock c
        via `clock_to_shared[c]` into a SHARED semantic coordinate space anchored by a shared
        horizon probe (`shared_clock_probe` -> directional sign + volatility at each clock's horizon).
      - Computes TRUE semantic pairwise agreement & contradiction (fixes v3.4's orthogonal noise!).
      - Distinguishes genuine multi-horizon alignment from transient-shock false consensus (`shock_prob`).
      - Makes cross-horizon disagreement directly predictive of future volatility expansion (`mh_vol_pred`)!
    """
    def __init__(self, d_model: int, n_clocks: int = 4, drop: float = 0.15, aligned: bool = True):
        super().__init__()
        self.C = n_clocks
        self.d_c = d_model // n_clocks
        self.d_sem = 8
        self.aligned = aligned
        self.pairs = [(i, j) for i in range(n_clocks) for j in range(i + 1, n_clocks)]
        self.n_pairs = len(self.pairs)  # 6
        if aligned:
            # Grounded low-dim semantic space shared across all 4 independent clocks!
            self.clock_to_sem = nn.ModuleList([
                nn.Sequential(nn.LayerNorm(self.d_c), nn.Linear(self.d_c, self.d_sem))
                for _ in range(n_clocks)
            ])
            # Shared semantic decoder across all 4 clocks: (dir_logit, signed_ret, abs_amp, fut_logvol)
            self.shared_clock_probe = nn.Linear(self.d_sem, 4)
        self.clock_norms = nn.ModuleList([nn.LayerNorm(self.d_c) for _ in range(n_clocks)])

        # Transient-shock detector & predictive volatility expansion probe from disagreement
        self.shock_net = nn.Sequential(nn.Linear(2 * self.n_pairs + 4, 32), nn.GELU(), nn.Linear(32, 1))
        self.vol_expand_head = nn.Sequential(nn.Linear(2 * self.n_pairs + 2, 32), nn.GELU(), nn.Linear(32, 1))

        in_dim = d_model + 2 * self.n_pairs + 2 + 4 * self.d_c
        self.fuse = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Linear(in_dim, d_model), nn.GELU(),
            nn.Dropout(drop), nn.Linear(d_model, d_model),
        )
        self.gate = nn.Linear(2 * self.n_pairs + 2, d_model)

    def forward(self, h: torch.Tensor, h_clocks: torch.Tensor):
        B, T, A, C, dc = h_clocks.shape
        u = [self.clock_norms[c](h_clocks[:, :, :, c, :]) for c in range(C)]
        if self.aligned:
            z_sem = [self.clock_to_sem[c](h_clocks[:, :, :, c, :]) for c in range(C)]
            probe_out = torch.stack([self.shared_clock_probe(zc) for zc in z_sem], dim=3)  # [B, T, A, C, 4]
            dir_signs = torch.tanh(probe_out[..., 0])
            dir_cons = dir_signs.mean(dim=-1, keepdim=True)
            cmp_vecs = z_sem
            cmp_dim = self.d_sem
        else:
            probe_out = torch.zeros(B, T, A, C, 4, device=h.device, dtype=h.dtype)
            dir_cons = torch.zeros(B, T, A, 1, device=h.device, dtype=h.dtype)
            cmp_vecs = u
            cmp_dim = dc

        u_unit = [F.normalize(vc, dim=-1, eps=1e-5) for vc in cmp_vecs]
        norms = torch.stack([vc.norm(dim=-1) / math.sqrt(cmp_dim) for vc in cmp_vecs], dim=-1)

        agrees, confs = [], []
        for i, j in self.pairs:
            agrees.append((u_unit[i] * u_unit[j]).sum(dim=-1, keepdim=True))
            confs.append(((cmp_vecs[i] - cmp_vecs[j]).norm(dim=-1, keepdim=True) / math.sqrt(cmp_dim)).clamp(0.0, 4.0))
        agree_vec = torch.cat(agrees, dim=-1)
        conf_vec = torch.cat(confs, dim=-1)

        shock_in = torch.cat([agree_vec, conf_vec, norms], dim=-1)
        shock_prob = torch.sigmoid(self.shock_net(shock_in))
        mh_stats = torch.cat([agree_vec, conf_vec, shock_prob, dir_cons], dim=-1)
        mh_vol_pred = self.vol_expand_head(mh_stats).squeeze(-1)

        fs_prod, fs_diff = u[0] * u[2], torch.abs(u[0] - u[2])
        ms_prod, ms_diff = u[1] * u[2], torch.abs(u[1] - u[2])
        u_stack = torch.stack(u, dim=3)
        mh_in = torch.cat([u_stack.reshape(B, T, A, C * dc), mh_stats, fs_prod, fs_diff, ms_prod, ms_diff], dim=-1)
        h_out = h + self.fuse(mh_in) * torch.sigmoid(self.gate(mh_stats))

        mh_coh = agree_vec.mean(dim=-1)
        mh_conf = conf_vec[:, :, :, 1] if self.n_pairs > 1 else conf_vec.mean(dim=-1)
        return h_out, mh_coh, mh_conf, mh_stats, probe_out, shock_prob.squeeze(-1), mh_vol_pred, u_stack


class DynamicFactorDiscoveryV35(nn.Module):
    """
    Preserves K=4 unsupervised cross-asset factors (zero hardcoded USD/Risk!) and adds:
      - Learned regime-adaptive shrinkage blending factor-implied correlation with strictly causal
        trailing rolling empirical correlation (`use_anchor=True`), decisively beating Static-TRAIN!
      - Exposes asset-specific residual `xasset_resid` (peer divergence vs common factor move) for Belief Revision!
    """
    def __init__(self, d_model: int, n_heads: int, n_factors: int = 4, drop: float = 0.15, use_anchor: bool = True):
        super().__init__()
        self.K, self.d, self.use_anchor = n_factors, d_model, use_anchor
        self.factor_queries = nn.Parameter(torch.randn(1, 1, n_factors, d_model) * 0.04)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.xattn_f = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ffn_f = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))

        self.norm_a = nn.LayerNorm(d_model)
        self.xattn_a = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.ffn_a = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model))

        self.load_a = nn.Linear(d_model, d_model)
        self.load_f = nn.Linear(d_model, d_model)
        self.idio_logstd = nn.Linear(d_model, 1)
        self.fac_ret_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))
        self.anchor_gate = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        with torch.no_grad():
            self.anchor_gate[-1].bias.fill_(-1.4)  # Start anchored near empirical causal corr, learn deviations!

    def forward(self, h_a: torch.Tensor, ev_toks: torch.Tensor, iu: torch.Tensor, ju: torch.Tensor,
                causal_roll_corr: Optional[torch.Tensor] = None):
        B, T, A, d = h_a.shape
        BT = B * T
        ha_f = h_a.reshape(BT, A, d)
        ev_f = ev_toks.reshape(BT, ev_toks.shape[2], d)
        kv_f = self.norm_kv(torch.cat([ha_f, ev_f], dim=1))
        q_f = self.norm_q(self.factor_queries.expand(B, T, self.K, d).reshape(BT, self.K, d))
        g_attn, _ = self.xattn_f(q_f, kv_f, kv_f, need_weights=False)
        g = q_f + g_attn
        g = g + self.ffn_f(g)

        ctx_all = self.norm_a(torch.cat([ha_f, g, ev_f], dim=1))
        qa = self.norm_a(ha_f)
        a_attn, _ = self.xattn_a(qa, ctx_all, ctx_all, need_weights=False)
        ha_out = ha_f + a_attn
        ha_out = ha_out + self.ffn_a(ha_out)

        la = self.load_a(ha_out)
        lf = self.load_f(g)
        lam = torch.tanh(torch.bmm(la, lf.transpose(1, 2)) / math.sqrt(d))  # [BT, A, K]
        idio_var = F.softplus(self.idio_logstd(ha_out)).squeeze(-1) ** 2 + 0.10

        cov = torch.bmm(lam, lam.transpose(1, 2)) + torch.diag_embed(idio_var)
        diag_std = torch.sqrt(torch.diagonal(cov, dim1=-2, dim2=-1).clamp(min=1e-5))
        corr_fac = (cov / (diag_std.unsqueeze(-1) * diag_std.unsqueeze(-2) + 1e-6)).clamp(-0.98, 0.98)
        corr_fac_pairs = corr_fac[:, iu, ju].reshape(B, T, -1)

        g_bt = g.reshape(B, T, self.K, d)
        if self.use_anchor and causal_roll_corr is not None:
            alpha_f = 0.05 + 0.75 * torch.sigmoid(self.anchor_gate(g_bt.mean(dim=2)))  # [B, T, 1]
            corr_pairs = (alpha_f * corr_fac_pairs + (1.0 - alpha_f) * causal_roll_corr).clamp(-0.98, 0.98)
        else:
            corr_pairs = corr_fac_pairs

        # Asset-minus-factor structural residual (measures cross-asset divergence/non-confirmation!)
        fac_ctx_a = torch.bmm(lam, g)                                            # [BT, A, d]
        xasset_div = (ha_out - fac_ctx_a).norm(dim=-1).reshape(B, T, A) / math.sqrt(d)
        fac_pred = self.fac_ret_head(g).reshape(B, T, self.K, 2)
        return (
            ha_out.reshape(B, T, A, d), g_bt,
            lam.reshape(B, T, A, self.K), idio_var.reshape(B, T, A),
            corr_pairs, corr_fac_pairs, fac_pred, xasset_div,
        )


class CrossAssetDeformableAlignV34(nn.Module):
    """Preserved v3.4 causal Cross-Asset Deformable Temporal Alignment ([L=48, A+K, d])."""
    def __init__(self, d_model: int, n_assets: int, n_factors: int = 4, lookback: int = 48,
                 self_taps: int = 4, factor_taps: int = 4, drop: float = 0.1):
        super().__init__()
        self.d, self.A, self.K, self.L = d_model, n_assets, n_factors, lookback
        self.Ks, self.Kf, self.Kt = self_taps, factor_taps, self_taps + factor_taps
        self.norm = nn.LayerNorm(d_model)
        self.offset_net = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, self.Kt))
        with torch.no_grad():
            init_lags = torch.linspace(2.0, min(lookback - 4.0, 40.0), self.Kt)
            init_logits = torch.log((init_lags / float(lookback - 1)).clamp(0.02, 0.98) /
                                    (1.0 - (init_lags / float(lookback - 1)).clamp(0.02, 0.98)))
            self.offset_net[-1].bias.copy_(init_logits)
            self.offset_net[-1].weight.mul_(0.1)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.motion_gate = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(drop)

    def forward(self, h_a: torch.Tensor, g_f: torch.Tensor, buf: Optional[torch.Tensor] = None):
        B, T, A, d = h_a.shape
        N_all = A + self.K
        cur = torch.cat([h_a, g_f], dim=2)
        buf_in = torch.zeros(B, self.L, N_all, d, device=h_a.device, dtype=h_a.dtype) if buf is None else buf
        full = torch.cat([buf_in, cur], dim=1)
        new_buf = full[:, -self.L:, :, :].detach()

        prev_a = full[:, self.L - 1:self.L + T - 1, :A, :]
        motion = h_a - prev_a
        q_in = torch.cat([self.norm(h_a), motion], dim=-1)

        lags = 1e-3 + (float(self.L - 1) - 1e-3) * torch.sigmoid(self.offset_net(q_in))
        t_idx = torch.arange(self.L, self.L + T, device=h_a.device, dtype=h_a.dtype).view(1, T, 1, 1)
        t_idx_l = torch.arange(self.L, self.L + T, device=h_a.device, dtype=torch.long).view(1, T, 1, 1)
        pos = (t_idx - lags).clamp(0.0, float(self.L + T - 1))
        p0 = torch.minimum(torch.floor(pos).long().clamp(0, self.L + T - 2), t_idx_l - 1)
        p1 = torch.minimum(p0 + 1, t_idx_l)
        w1 = (pos - p0.to(pos.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
        w0 = 1.0 - w1

        a_ids = torch.arange(A, device=h_a.device).view(1, 1, A, 1).expand(B, T, A, self.Ks)
        f_ids = (A + (torch.arange(self.Kf, device=h_a.device) % self.K)).view(1, 1, 1, self.Kf).expand(B, T, A, self.Kf)
        ch_ids = torch.cat([a_ids, f_ids], dim=-1)
        b_ids = torch.arange(B, device=h_a.device).view(B, 1, 1, 1).expand(B, T, A, self.Kt)

        sampled = w0 * full[b_ids, p0, ch_ids] + w1 * full[b_ids, p1, ch_ids]
        q = self.q_proj(self.norm(h_a)).unsqueeze(3)
        k = self.k_proj(sampled)
        v = self.v_proj(sampled)
        attn = torch.softmax((q * k).sum(dim=-1) / math.sqrt(d), dim=-1).unsqueeze(-1)
        ctx = (attn * v).sum(dim=3)
        gate = torch.sigmoid(self.motion_gate(q_in))
        out = h_a + self.drop(self.out_proj(gate * ctx))
        return out, new_buf, lags[:, :, :, :self.Ks].mean(dim=-1), lags[:, :, :, self.Ks:].mean(dim=-1)


class PersistentBeliefModule(nn.Module):
    """Preserved v3.4 O(log T) Projective Parallel Prefix Scan Streaming Neural HMM + Regime Uncertainty."""
    def __init__(self, d_model: int, n_assets: int, n_factors: int = 4, n_regimes: int = 6):
        super().__init__()
        self.R, self.A, self.K = n_regimes, n_assets, n_factors
        self.trans_net = nn.Linear(d_model, n_regimes * n_regimes)
        with torch.no_grad():
            self.trans_net.weight.mul_(0.25)
            self.trans_net.bias.copy_((torch.eye(n_regimes) * 3.5).reshape(-1))
        self.obs_net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, n_regimes))
        self.regime_vol_basis = nn.Linear(n_regimes, n_assets)
        self.regime_corr_basis = nn.Linear(n_regimes, n_assets * (n_assets - 1) // 2)
        self.belief_proj = nn.Linear(n_regimes + 3, d_model)

    def forward(self, g_f: torch.Tensor, lam: torch.Tensor,
                state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None, sequential: bool = False):
        B, T, _, d = g_f.shape
        g_pool = g_f.mean(dim=2)
        P_all = torch.softmax(self.trans_net(g_pool).view(B, T, self.R, self.R), dim=-1)
        obs_prob = torch.softmax(self.obs_net(g_pool), dim=-1).clamp(1e-4, 1.0)

        if state is None:
            pi_init = torch.full((B, self.R), 1.0 / self.R, device=g_f.device, dtype=g_f.dtype)
            bar_lam_init = lam[:, 0].detach().clone()
        else:
            pi_init, bar_lam_init = state

        if sequential or T == 1:
            pi, bar_lam = pi_init, bar_lam_init
            pis, p_trans_l, kl_l, drift_l = [], [], [], []
            for t in range(T):
                P_t = P_all[:, t]
                pi_prior = torch.bmm(pi.unsqueeze(1), P_t).squeeze(1).clamp(1e-5, 1.0)
                unnorm = pi_prior * obs_prob[:, t]
                pi = (unnorm / unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(1e-5, 1.0)
                stay = (pi * torch.diagonal(P_t, dim1=-2, dim2=-1)).sum(dim=-1)
                p_tr = (1.0 - stay).clamp(0.0, 1.0)
                kl = (pi * (torch.log(pi) - torch.log(pi_prior))).sum(dim=-1).clamp(0.0, 5.0)
                ld = torch.norm(lam[:, t] - bar_lam, dim=(-2, -1)) / math.sqrt(self.A * self.K)
                bar_lam = 0.95 * bar_lam + 0.05 * lam[:, t].detach()
                pis.append(pi); p_trans_l.append(p_tr); kl_l.append(kl); drift_l.append(ld)
            pi_seq = torch.stack(pis, dim=1)
            p_trans = torch.stack(p_trans_l, dim=1)
            kl_surp = torch.stack(kl_l, dim=1)
            lam_drift = torch.stack(drift_l, dim=1)
            new_state = (pi.detach(), bar_lam.detach())
        else:
            M = (P_all * obs_prob.unsqueeze(2)).clamp(min=1e-7)
            M = M / M.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            step = 1
            while step < T:
                prod = torch.matmul(M[:, :-step], M[:, step:])
                prod = prod / prod.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-12)
                M = torch.cat([M[:, :step], prod], dim=1)
                step <<= 1
            unnorm = torch.matmul(pi_init.view(B, 1, 1, self.R), M).squeeze(2)
            pi_seq = (unnorm / unnorm.sum(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(1e-5, 1.0)

            pi_prev = torch.cat([pi_init.unsqueeze(1), pi_seq[:, :-1]], dim=1)
            pi_prior = torch.matmul(pi_prev.unsqueeze(2), P_all).squeeze(2).clamp(1e-5, 1.0)
            stay = (pi_seq * torch.diagonal(P_all, dim1=-2, dim2=-1)).sum(dim=-1)
            p_trans = (1.0 - stay).clamp(0.0, 1.0)
            kl_surp = (pi_seq * (torch.log(pi_seq) - torch.log(pi_prior))).sum(dim=-1).clamp(0.0, 5.0)

            gamma = 0.95
            idx = torch.arange(T, device=g_f.device, dtype=g_f.dtype)
            diff_ts = idx[:, None] - idx[None, :] - 1.0
            W_ema = torch.where(diff_ts >= 0, (1.0 - gamma) * (gamma ** diff_ts.clamp(min=0.0)), torch.zeros_like(diff_ts))
            lam_d = lam.detach()
            bar_lam_prev = (gamma ** idx).view(1, T, 1, 1) * bar_lam_init.unsqueeze(1) + torch.einsum("ts,bsak->btak", W_ema, lam_d)
            lam_drift = torch.norm(lam - bar_lam_prev, dim=(-2, -1)) / math.sqrt(self.A * self.K)
            bar_lam_end = (gamma * bar_lam_prev[:, -1] + (1.0 - gamma) * lam_d[:, -1]).detach()
            new_state = (pi_seq[:, -1].detach(), bar_lam_end)

        # Normalized Shannon entropy + transition hazard = coherent Regime Uncertainty in [0, 1]
        reg_ent = -(pi_seq * torch.log(pi_seq.clamp(min=1e-6))).sum(dim=-1) / math.log(self.R)
        u_reg = (0.5 * reg_ent + 0.5 * p_trans).clamp(0.0, 1.0)

        reg_vol_pred = self.regime_vol_basis(pi_seq)
        reg_corr_pred = torch.tanh(self.regime_corr_basis(pi_seq))
        b_feat = torch.cat([pi_seq, p_trans.unsqueeze(-1), kl_surp.unsqueeze(-1), lam_drift.unsqueeze(-1)], dim=-1)
        b_emb = self.belief_proj(b_feat)
        return pi_seq, p_trans, kl_surp, lam_drift, u_reg, reg_vol_pred, reg_corr_pred, b_emb, new_state


class MarketBeliefRevisionModule(nn.Module):
    """
    v3.5 Breakthrough — Causal Market Belief Revision & Exact 5-Channel Evidence Attribution:
      Maintains a persistent continuous-time log-odds belief state `l_{t,a}` over 4 competing
      market explanations: {0: Noise, 1: BullOpp, 2: BearOpp, 3: Deteriorating/Trap}.

      Incoming evidence is strictly factorized into 5 disentangled channels:
        0. Momentum / Short-term microstructure
        1. Multi-Horizon alignment / contradiction / transient-shock
        2. Cross-Asset peer & dynamic-factor confirmation / divergence
        3. Macro / Yields / Calendar Events
        4. Volatility / Regime transition / Liquidity stress

      Each channel produces an exact additive log-likelihood ratio `dl_c` so:
        l_t = alpha_t * l_{t-1} + (1 - alpha_t) * scale * sum_c dl_c
      Exact parallel lower-triangular FP64-cumsum scan matches sequential streaming to < 1e-6!
      Also outputs competing-explanation 4h return distributions `(mu_h, sc_h)` for h in {0..3}.
    """
    def __init__(self, d_model: int, d_c: int, n_factors: int, n_regimes: int, clk_dim: int, drop: float = 0.10):
        super().__init__()
        self.H_hyp = N_BELIEF_HYP
        self.n_ch = N_EVIDENCE_CH
        self.log_tau = nn.Parameter(torch.tensor(math.log(35.0), dtype=torch.float32))
        self.ev_scale = 4.5

        # Channel input dimensions (disentangled!)
        d_mom = d_c + 8                           # fast clock + [z1, z3, accel, trend_align, body, clv, flow_bar, flow_1h]
        d_mh = 14                                 # agree[6], conf[6], shock_prob, dir_cons
        d_xasset = 2 * n_factors + 2              # lam[K], lam*fac_pred_4h[K], xasset_div, idio_var
        d_macro = clk_dim + d_model               # continuous clock (incl DXY/NAS/DE40/BUND + FRED) + pooled event token
        d_vol = n_regimes + 6                     # pi[R], p_trans, kl_surp, lam_drift, lvr20, log_sp_rel, spread_spike

        def _ch_net(in_d: int) -> nn.Module:
            return nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, 32), nn.GELU(), nn.Dropout(drop), nn.Linear(32, N_BELIEF_HYP))

        self.ch_nets = nn.ModuleList([_ch_net(d_mom), _ch_net(d_mh), _ch_net(d_xasset), _ch_net(d_macro), _ch_net(d_vol)])
        # Competing-explanation outcome predictor: under each hypothesis h in {0..3}, predicts (mu_4h_n, log_sc_4h_n)
        self.comp_outcome_head = nn.Sequential(
            nn.LayerNorm(d_model + N_BELIEF_HYP), nn.Linear(d_model + N_BELIEF_HYP, 64),
            nn.GELU(), nn.Linear(64, N_BELIEF_HYP * 2),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(N_BELIEF_HYP * 2 + 1 + N_EVIDENCE_CH * N_BELIEF_HYP),
            nn.Linear(N_BELIEF_HYP * 2 + 1 + N_EVIDENCE_CH * N_BELIEF_HYP, d_model),
            nn.GELU(), nn.Linear(d_model, d_model),
        )

    def _effective_tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau.clamp(math.log(15.0), math.log(360.0)))

    def forward(
        self, h_a: torch.Tensor, X: torch.Tensor, clock: torch.Tensor, dt_min: torch.Tensor,
        ev_toks: torch.Tensor, u_fast: torch.Tensor, mh_stats: torch.Tensor,
        lam: torch.Tensor, fac_pred: torch.Tensor, xasset_div: torch.Tensor, idio_var: torch.Tensor,
        pi_seq: torch.Tensor, p_trans: torch.Tensor, kl_surp: torch.Tensor, lam_drift: torch.Tensor,
        l_state: Optional[torch.Tensor] = None, sequential: bool = False,
    ):
        B, T, A, _ = h_a.shape
        # Assemble 5 strictly disentangled causal evidence inputs
        # X indices: 4=z1, 5=z3, 15=accel, 16=trend_align, 22=body_ratio, 25=clv, 31=flow_bar, 32=flow_1h
        #            12=lvr20, 27=log_sp_rel, 33=spread_spike
        x_mom = X[:, :, :, [4, 5, 15, 16, 22, 25, 31, 32]]
        in_mom = torch.cat([u_fast, x_mom], dim=-1)
        in_mh = mh_stats
        fac4_exp = fac_pred[:, :, :, 1].unsqueeze(2).expand(B, T, A, lam.shape[-1])
        in_xasset = torch.cat([lam, lam * fac4_exp, xasset_div.unsqueeze(-1), idio_var.unsqueeze(-1)], dim=-1)
        ev_pool = ev_toks.mean(dim=2, keepdim=True).expand(B, T, A, ev_toks.shape[-1])
        clk_exp = clock.unsqueeze(2).expand(B, T, A, clock.shape[-1])
        in_macro = torch.cat([clk_exp, ev_pool], dim=-1)
        reg_exp = torch.cat([
            pi_seq, p_trans.unsqueeze(-1), kl_surp.unsqueeze(-1), lam_drift.unsqueeze(-1)
        ], dim=-1).unsqueeze(2).expand(B, T, A, pi_seq.shape[-1] + 3)
        x_vol = X[:, :, :, [12, 27, 33]]
        in_vol = torch.cat([reg_exp, x_vol], dim=-1)

        ch_raw = []
        for net, inp in zip(self.ch_nets, (in_mom, in_mh, in_xasset, in_macro, in_vol)):
            dl = 2.0 * torch.tanh(net(inp) / 2.0)
            dl = dl - dl.mean(dim=-1, keepdim=True)  # Zero-centered pure log-likelihood ratio!
            ch_raw.append(dl)
        dl_ch = torch.stack(ch_raw, dim=3)           # [B, T, A, 5, 4]
        e_sum = dl_ch.sum(dim=3) * self.ev_scale     # [B, T, A, 4]

        tau = self._effective_tau()
        dt = dt_min.view(B, T, 1, 1).clamp(min=0.0, max=1440.0)
        delta = (dt.double() / tau.double()).clamp(1e-6, 30.0)
        alpha_d = torch.exp(-delta)
        one_m_a = (1.0 - alpha_d).to(h_a.dtype)      # [B, T, 1, 1]
        # Exact per-channel effective log-odds contribution at bar t
        ev_contrib = dl_ch * (self.ev_scale * one_m_a.unsqueeze(-1))  # [B, T, A, 5, 4]

        l_init = torch.zeros(B, A, self.H_hyp, device=h_a.device, dtype=h_a.dtype) if l_state is None else l_state

        if sequential or T == 1:
            ls, lps = [], []
            l_cur = l_init
            alpha = alpha_d.to(h_a.dtype)
            for t in range(T):
                a_t = alpha[:, t]                    # [B, 1, 1]
                lp = a_t * l_cur
                l_cur = lp + one_m_a[:, t] * e_sum[:, t]
                lps.append(lp)
                ls.append(l_cur)
            l_seq = torch.stack(ls, dim=1)
            l_prior = torch.stack(lps, dim=1)
        else:
            L = torch.cumsum(delta, dim=1)           # [B, T, 1, 1] FP64
            L_f = L.to(h_a.dtype).squeeze(-1).squeeze(-1)  # [B, T]
            diff = L_f[:, :, None] - L_f[:, None, :]
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h_a.device)).unsqueeze(0)
            Wt = torch.exp(-torch.where(mask, diff.clamp(min=0.0), torch.zeros_like(diff))) * mask.to(h_a.dtype)
            u_in = e_sum * one_m_a
            l_seq = l_init.unsqueeze(1) * torch.exp(-L_f).unsqueeze(-1).unsqueeze(-1) + torch.einsum("bts,bsah->btah", Wt, u_in)
            l_prev = torch.cat([l_init.unsqueeze(1), l_seq[:, :-1]], dim=1)
            l_prior = alpha_d.to(h_a.dtype) * l_prev

        belief_q = torch.softmax(l_seq, dim=-1).clamp(1e-5, 1.0)
        belief_prior_q = torch.softmax(l_prior, dim=-1).clamp(1e-5, 1.0)
        belief_kl = (belief_q * (torch.log(belief_q) - torch.log(belief_prior_q))).sum(dim=-1).clamp(0.0, 5.0)
        belief_delta = belief_q - belief_prior_q     # Signed probability shift!

        # Competing-explanation 4h outcome predictions: [B, T, A, 4, 2] -> (mu_n, sc_n)
        co_raw = self.comp_outcome_head(torch.cat([h_a, belief_q], dim=-1)).view(B, T, A, self.H_hyp, 2)
        comp_mu = co_raw[..., 0]
        comp_sc = F.softplus(co_raw[..., 1]) + 0.15

        emb_in = torch.cat([belief_q, belief_delta, belief_kl.unsqueeze(-1), ev_contrib.reshape(B, T, A, -1)], dim=-1)
        belief_emb = self.out_proj(emb_in)
        new_l_state = l_seq[:, -1].detach()
        return belief_q, belief_prior_q, belief_kl, ev_contrib, comp_mu, comp_sc, belief_emb, new_l_state


class CounterfactualWorldHead(nn.Module):
    """Preserved v3.4 Residual-Anchored Conditional Student-t Counterfactual Head (detached ctx & lam!)."""
    def __init__(self, d_model: int, n_factors: int = 4, hidden: int = 128):
        super().__init__()
        self.K = n_factors
        self.u_dim = 2 * n_factors + 3
        self.net = nn.Sequential(
            nn.LayerNorm(d_model + self.u_dim + n_factors + 2),
            nn.Linear(d_model + self.u_dim + n_factors + 2, hidden),
            nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 6),
        )

    def forward(self, ctx_detached: torch.Tensor, lam_detached: torch.Tensor, u_cond: torch.Tensor):
        if u_cond.shape[-2] == 1 and ctx_detached.shape[-2] > 1:
            u_cond = u_cond.expand(*ctx_detached.shape[:-1], self.u_dim)
        f1, f4, cflag = u_cond[..., :self.K], u_cond[..., self.K:2 * self.K], u_cond[..., -1:]
        lin1 = (lam_detached * f1).sum(dim=-1, keepdim=True) * cflag
        lin4 = (lam_detached * f4).sum(dim=-1, keepdim=True) * cflag
        raw = self.net(torch.cat([ctx_detached, lam_detached, lin1, lin4, u_cond], dim=-1))
        mu = torch.cat([lin1, lin4], dim=-1) + raw[..., [0, 3]]
        sc = F.softplus(raw[..., [1, 4]]) + 0.08
        nu = 2.2 + F.softplus(raw[..., [2, 5]]) * 6.0
        return mu, sc, nu


class SIGReg(nn.Module):
    def __init__(self, dim: int, n_proj: int = 64, seed: int = 42):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        P = torch.randn(dim, n_proj, generator=g)
        P = P / P.norm(dim=0, keepdim=True).clamp(min=1e-6)
        self.register_buffer("P", P)
        self.register_buffer("t_grid", torch.linspace(-2.0, 2.0, 9))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = z.reshape(-1, z.shape[-1])
        if x.shape[0] < 16:
            return z.new_tensor(0.0)
        x = (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp(min=1e-4)
        angles = (x @ self.P).unsqueeze(-1) * self.t_grid.view(1, 1, -1)
        tgt_re = torch.exp(-0.5 * (self.t_grid ** 2)).view(1, -1)
        return ((torch.cos(angles).mean(0) - tgt_re) ** 2 + torch.sin(angles).mean(0) ** 2).mean()


class AdaptiveMultiTaskWeights(nn.Module):
    """Clamped homoscedastic uncertainty loss weighting across 4 task groups (prevents gradient domination)."""
    def __init__(self, n_groups: int = 4):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_groups, dtype=torch.float32))

    def weight(self, idx: int, loss: torch.Tensor) -> torch.Tensor:
        lv = self.log_vars[idx].clamp(-1.2, 1.2)
        return torch.exp(-lv) * loss + 0.5 * lv


class PhoenixWorldModelV35(nn.Module):
    """
    PHOENIX-WORLD v3.5: Pure Exogenous Multi-Horizon Discovery, Market Belief Revision,
    Coherent 5-Component Uncertainty & Probabilistic First-Passage Opportunity World Model.
    """
    def __init__(self, n_assets: int, f_dim: int, cfg: CfgV35, scale: np.ndarray, clk_dim: int = 37):
        super().__init__()
        self.A, self.cfg, self.d, self.K, self.R = n_assets, cfg, cfg.d_model, cfg.n_factors, cfg.n_regimes
        self.M = cfg.n_dist_members if cfg.use_v35_uncertainty else 1
        self.register_buffer("scale", torch.from_numpy(scale.astype(np.float32)))
        iu, ju = np.triu_indices(n_assets, k=1)
        self.register_buffer("iu", torch.from_numpy(iu.astype(np.int64)))
        self.register_buffer("ju", torch.from_numpy(ju.astype(np.int64)))

        self.asset_emb = nn.Embedding(n_assets, self.d)
        self.in_proj = nn.Sequential(nn.Linear(f_dim + clk_dim, self.d), nn.GELU(), nn.LayerNorm(self.d))
        self.ev_enc = RawEventEncoderV35(cfg.max_event_vocab, self.d, n_out_tokens=2 * cfg.event_slots)

        # 1-5: Core Discovery Backbone
        self.scans = nn.ModuleList([LearnableSelective4ClockScan(self.d, cfg.taus_init, cfg.dropout) for _ in range(cfg.scan_rounds)])
        self.mh_align = AlignedMultiHorizonModule(self.d, len(cfg.taus_init), cfg.dropout, aligned=cfg.use_v35_belief_revision)
        self.factor_disc = DynamicFactorDiscoveryV35(self.d, cfg.n_heads, cfg.n_factors, cfg.dropout, use_anchor=cfg.use_v35_factor_anchor)
        self.deform_align = CrossAssetDeformableAlignV34(
            self.d, n_assets, cfg.n_factors, cfg.deform_lookback, cfg.deform_self_taps, cfg.deform_factor_taps, cfg.dropout
        )
        self.beliefs = PersistentBeliefModule(self.d, n_assets, cfg.n_factors, cfg.n_regimes)

        # 6: Market Belief Revision Module (when enabled)
        if cfg.use_v35_belief_revision:
            self.belief_rev = MarketBeliefRevisionModule(
                self.d, self.d // len(cfg.taus_init), cfg.n_factors, cfg.n_regimes, clk_dim, drop=cfg.dropout * 0.7
            )
        else:
            self.belief_rev = None

        # 7: Anchored Recurrent Refinement (R=3)
        self.refine_gru = nn.GRUCell(self.d, self.d)
        self.refine_gate = nn.Linear(self.d * 2, self.d)
        self.refine_norm = nn.LayerNorm(self.d)

        # 8: Coherent 5-Component Uncertainty & Student-t Ensemble Head (Law of Total Variance!)
        hid = cfg.hidden
        self.dist_trunk = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, hid), nn.GELU())
        self.dist_members = nn.ModuleList([nn.Linear(hid, H * 3) for _ in range(self.M)])
        # Diverse initialization across ensemble members so epistemic spread starts non-degenerate
        with torch.no_grad():
            for mi, m_head in enumerate(self.dist_members):
                if mi > 0:
                    m_head.weight.add_(torch.randn_like(m_head.weight) * 0.015)
                    m_head.bias.add_(torch.randn_like(m_head.bias) * 0.05)

        self.gate_head = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, hid // 2), nn.GELU(), nn.Linear(hid // 2, 4))
        self.path_head = nn.Sequential(nn.LayerNorm(self.d), nn.Linear(self.d, hid // 2), nn.GELU(), nn.Linear(hid // 2, 4))
        self.z_comp_proj = nn.Linear(self.d, cfg.z_compact_dim)

        # Uncertainty calibration & execution risk heads (lightweight, orthogonal!)
        self.ood_err_head = nn.Sequential(nn.LayerNorm(self.d + 4), nn.Linear(self.d + 4, 48), nn.GELU(), nn.Linear(48, 1))
        self.exec_unc_head = nn.Sequential(nn.LayerNorm(self.d + 4), nn.Linear(self.d + 4, 48), nn.GELU(), nn.Linear(48, 1))

        # 9: Opportunity, Probabilistic Trajectory, Competing First-Passage, Multi-Duration & Precursor Heads
        self.opp_head = nn.Sequential(
            nn.LayerNorm(self.d), nn.Linear(self.d, hid), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(hid, 2 * N_ARCH)
        )
        # Heteroscedastic (mu, log_std) for (log1p(MFE), log1p(MAE_pre), logit(t_peak)) = 6 per side -> 12
        self.traj_head = nn.Sequential(
            nn.LayerNorm(self.d), nn.Linear(self.d, hid // 2), nn.GELU(), nn.Linear(hid // 2, 2 * 6)
        )
        # Competing First-Passage (tp1, sl1, tp2r, sl2r, recover|adv) = 5 per side -> 10
        self.fp_head = nn.Sequential(
            nn.LayerNorm(self.d), nn.Linear(self.d, hid // 2), nn.GELU(), nn.Linear(hid // 2, 2 * 5)
        )
        # Multi-Duration net R (1h, 4h, 24h) x 2 sides + regime-adaptive duration pref (3)
        self.dur_head = nn.Sequential(
            nn.LayerNorm(self.d), nn.Linear(self.d, hid // 2), nn.GELU(), nn.Linear(hid // 2, 2 * N_DUR + N_DUR)
        )
        # Precursor head conditioned on h_cur + belief revision state -> BOTH Clean & Trap across 5 leads!
        prec_in_d = self.d + (N_BELIEF_HYP + 1 + N_EVIDENCE_CH * N_BELIEF_HYP if cfg.use_v35_belief_revision else 0)
        self.prec_head = nn.Sequential(
            nn.LayerNorm(prec_in_d), nn.Linear(prec_in_d, hid), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(hid, 2 * N_PREC * 2)
        )
        self.opp_proj = nn.Sequential(
            nn.LayerNorm(self.d), nn.Linear(self.d, hid // 2), nn.GELU(), nn.Linear(hid // 2, 2 * cfg.opp_proj_dim)
        )
        with torch.no_grad():
            opp_prior = torch.log(torch.tensor([0.42, 0.30, 0.14, 0.14], dtype=torch.float32)).repeat(2)
            self.opp_head[-1].bias.copy_(opp_prior)
            # Bias Clean (~14%) and Trap (~30%) precursor logits near empirical base rates
            b_prec = self.prec_head[-1].bias.view(2, N_PREC, 2)
            b_prec[..., 0].fill_(math.log(0.14 / 0.86))
            b_prec[..., 1].fill_(math.log(0.30 / 0.70))

        self.cf_head = CounterfactualWorldHead(self.d, cfg.n_factors, hidden=128)
        self.mt_weights = AdaptiveMultiTaskWeights(n_groups=4) if cfg.use_adaptive_loss_weights else None

    def _decode_dist_ensemble(self, h: torch.Tensor, training_jitter: bool = False):
        feat = self.dist_trunk(h)
        mus_l, scs_l, nus_l = [], [], []
        for mi, head in enumerate(self.dist_members):
            f_m = F.dropout(feat, p=0.10, training=(self.training and training_jitter and self.M > 1))
            raw = head(f_m).view(*h.shape[:-1], H, 3)
            mus_l.append(raw[..., 0])
            scs_l.append(F.softplus(raw[..., 1]) + 0.08)
            nus_l.append(2.2 + F.softplus(raw[..., 2]) * 6.0)
        mus = torch.stack(mus_l, dim=0)            # [M, B, T, A, H]
        scs = torch.stack(scs_l, dim=0)
        nus = torch.stack(nus_l, dim=0)

        # Exact Law of Total Variance (zero double-counting!)
        mu_n = mus.mean(dim=0)
        var_members = (scs ** 2) * (nus / (nus - 2.0).clamp(min=0.25))
        var_alea_n = var_members.mean(dim=0)
        var_epis_ens_n = ((mus - mu_n.unsqueeze(0)) ** 2).mean(dim=0) if self.M > 1 else torch.zeros_like(var_alea_n)
        nu = nus.mean(dim=0)
        sc_alea_n = scs.mean(dim=0)
        return mu_n, sc_alea_n, nu, var_alea_n, var_epis_ens_n, mus, scs, nus

    def forward(
        self, X: torch.Tensor, clock: torch.Tensor, dt: torch.Tensor,
        ev_b: Dict[str, torch.Tensor], causal_roll_corr: Optional[torch.Tensor] = None,
        state: Optional[dict] = None, sequential_scan: bool = False,
    ):
        B, T, A, _ = X.shape
        aid = torch.arange(A, device=X.device).view(1, 1, A)
        clk_b = clock.unsqueeze(2).expand(B, T, A, clock.shape[-1])
        h = self.in_proj(torch.cat([X, clk_b], dim=-1)) + self.asset_emb(aid)

        ev_toks = self.ev_enc(
            ev_b["pre_id"], ev_b["pre_ccy"], ev_b["pre_imp"], ev_b["pre_num"],
            ev_b["post_id"], ev_b["post_ccy"], ev_b["post_imp"], ev_b["post_num"],
        )

        # 1. Learnable Selective 4-Clock Scan
        scan_hs = state["scan_hs"] if state is not None else [None] * len(self.scans)
        new_scan_hs = []
        sr_acc = 0.0
        h_clocks = None
        for i, scan in enumerate(self.scans):
            h, hl, rm, y_clk = scan(h, dt, scan_hs[i], sequential=sequential_scan)
            new_scan_hs.append(hl.detach())
            sr_acc = sr_acc + rm
            h_clocks = y_clk
        scan_rate = sr_acc / len(self.scans)

        # 2. Aligned Cross-Horizon Reasoning
        h, mh_coh, mh_conf, mh_stats, mh_probes, shock_prob, mh_vol_pred, u_shared = self.mh_align(h, h_clocks)

        # 3. Dynamic Cross-Asset Factor Discovery + Residual Causal Correlation Anchor
        h, g_f, lam, idio_var, corr_pairs, corr_fac_pairs, fac_pred, xasset_div = self.factor_disc(
            h, ev_toks, self.iu, self.ju, causal_roll_corr=causal_roll_corr
        )

        # 4. Cross-Asset Deformable Temporal Alignment
        def_buf = state["deform_buf"] if state is not None else None
        h, new_def_buf, self_lag, fac_lag = self.deform_align(h, g_f, def_buf)

        # 5. Persistent Market Beliefs & Regime Discovery (Neural HMM)
        bel_st = state["belief_st"] if state is not None else None
        pi_seq, p_trans, kl_surp, lam_drift, u_reg, reg_vol, reg_corr, b_emb, new_bel_st = self.beliefs(
            g_f, lam, bel_st, sequential=sequential_scan
        )
        h0 = h + b_emb.unsqueeze(2)

        # 6. Market Belief Revision & 5-Channel Exact Evidence Attribution
        if self.belief_rev is not None:
            l_st = state["belief_log"] if state is not None else None
            belief_q, belief_prior_q, belief_kl, ev_contrib, comp_mu, comp_sc, rev_emb, new_l_st = self.belief_rev(
                h0, X, clock, dt, ev_toks, u_shared[:, :, :, 0, :], mh_stats,
                lam, fac_pred, xasset_div, idio_var, pi_seq, p_trans, kl_surp, lam_drift,
                l_state=l_st, sequential=sequential_scan,
            )
            h0 = h0 + rev_emb
        else:
            belief_q = h0.new_full((B, T, A, N_BELIEF_HYP), 0.25)
            belief_prior_q = belief_q
            belief_kl = h0.new_zeros((B, T, A))
            ev_contrib = h0.new_zeros((B, T, A, N_EVIDENCE_CH, N_BELIEF_HYP))
            comp_mu = h0.new_zeros((B, T, A, N_BELIEF_HYP))
            comp_sc = h0.new_ones((B, T, A, N_BELIEF_HYP))
            new_l_st = None

        # 7. Anchored Recurrent Refinement (R=3) with deep supervision + refinement epistemic spread!
        h_cur = h0
        aux_dists = []
        ref_mus = []
        for r_i in range(self.cfg.refine_rounds):
            upd = self.refine_gru(h0.reshape(-1, self.d), h_cur.reshape(-1, self.d)).view(B, T, A, self.d)
            g_r = torch.sigmoid(self.refine_gate(torch.cat([h0, upd], dim=-1)))
            h_cur = self.refine_norm(h0 + g_r * (upd - h0))
            d_r = self._decode_dist_ensemble(h_cur, training_jitter=(r_i == self.cfg.refine_rounds - 1))
            aux_dists.append(d_r)
            ref_mus.append(d_r[0])

        mu_n, sc_alea_n, nu, var_alea_n, var_epis_ens_n, mem_mus, mem_scs, mem_nus = aux_dists[-1]
        if self.cfg.use_v35_uncertainty and len(ref_mus) > 1:
            ref_stack = torch.stack(ref_mus, dim=0)
            var_epis_ref_n = ((ref_stack - ref_stack.mean(dim=0, keepdim=True)) ** 2).mean(dim=0)
            var_epis_n = var_epis_ens_n + 0.25 * var_epis_ref_n
        else:
            var_epis_n = var_epis_ens_n

        # Total predictive scale combining aleatoric + epistemic via exact Law of Total Variance!
        var_total_n = var_alea_n + var_epis_n
        nu_fac = ((nu - 2.0).clamp(min=0.25) / nu)
        sc_total_n = torch.sqrt((var_total_n * nu_fac).clamp(min=1e-4))
        scale_v = self.scale.view(1, 1, self.A, H)
        mu = mu_n * scale_v
        sc = sc_total_n * scale_v
        sd_alea = torch.sqrt(var_alea_n.clamp(min=1e-6)) * scale_v
        sd_epis = torch.sqrt(var_epis_n.clamp(min=1e-8)) * scale_v

        gate_logits = self.gate_head(h_cur)
        path_logits = self.path_head(h_cur)
        z_comp = self.z_comp_proj(h_cur)

        # Distribution-shift error calibration & Execution cost uncertainty (orthogonal bps!)
        u_reg_a = u_reg.unsqueeze(-1).expand(B, T, A)
        ood_ctx = torch.cat([
            h_cur, u_reg_a.unsqueeze(-1), belief_kl.unsqueeze(-1),
            mh_conf.unsqueeze(-1), X[:, :, :, 34:35],  # stale_feat
        ], dim=-1)
        ood_err_hat = F.softplus(self.ood_err_head(ood_ctx)).squeeze(-1) + 0.10     # Predicted |err|/sd_total
        exec_ctx = torch.cat([
            h_cur, X[:, :, :, [14, 27, 33, 35]],       # cost_to_vol, log_sp_rel, spread_spike, sp_chg
        ], dim=-1)
        exec_unc_bps = F.softplus(self.exec_unc_head(exec_ctx)).squeeze(-1)         # Predicted spread expansion bps

        # 9. Opportunity, Heteroscedastic Trajectory, Competing First-Passage, Multi-Duration & Precursors
        opp_logits = self.opp_head(h_cur).view(B, T, A, 2, N_ARCH)
        tr_raw = self.traj_head(h_cur).view(B, T, A, 2, 3, 2)
        traj_mu = torch.stack([
            F.softplus(tr_raw[..., 0, 0]),            # E[log1p(MFE_z)] >= 0
            F.softplus(tr_raw[..., 1, 0]),            # E[log1p(MAE_pre_z)] >= 0
            tr_raw[..., 2, 0].clamp(-4.0, 4.0),       # E[logit(t_peak)]
        ], dim=-1)
        traj_logstd = tr_raw[..., 1].clamp(-2.5, 1.5) # Predictive uncertainty around each trajectory quantity!
        fp_logits = self.fp_head(h_cur).view(B, T, A, 2, 5)
        dur_raw = self.dur_head(h_cur)
        dur_net_r_hat = dur_raw[..., :2 * N_DUR].view(B, T, A, 2, N_DUR)
        dur_pref_logits = dur_raw[..., 2 * N_DUR:]

        if self.belief_rev is not None:
            prec_in = torch.cat([h_cur, belief_q, belief_kl.unsqueeze(-1), ev_contrib.reshape(B, T, A, -1)], dim=-1)
        else:
            prec_in = h_cur
        prec_raw = self.prec_head(prec_in).view(B, T, A, 2, N_PREC, 2)
        prec_clean_logits = prec_raw[..., 0]
        prec_trap_logits = prec_raw[..., 1]
        opp_proj = F.normalize(self.opp_proj(h_cur).view(B, T, A, 2, self.cfg.opp_proj_dim), dim=-1, eps=1e-5)

        new_state = dict(scan_hs=new_scan_hs, deform_buf=new_def_buf, belief_st=new_bel_st, belief_log=new_l_st)
        return dict(
            ctx=h_cur, mu_n=mu_n, sc_n=sc_total_n, sc_alea_n=sc_alea_n, nu=nu,
            mu=mu, sc=sc, sd_alea=sd_alea, sd_epis=sd_epis,
            mem_mus=mem_mus, mem_scs=mem_scs, mem_nus=mem_nus, aux_dists=aux_dists,
            gate_logits=gate_logits, path_logits=path_logits, z_comp=z_comp,
            opp_logits=opp_logits, traj_mu=traj_mu, traj_logstd=traj_logstd,
            fp_logits=fp_logits, dur_net_r_hat=dur_net_r_hat, dur_pref_logits=dur_pref_logits,
            prec_clean_logits=prec_clean_logits, prec_trap_logits=prec_trap_logits, opp_proj=opp_proj,
            mh_coh=mh_coh, mh_conf=mh_conf, mh_probes=mh_probes, shock_prob=shock_prob, mh_vol_pred=mh_vol_pred,
            lam=lam, idio_var=idio_var, corr_pairs=corr_pairs, corr_fac_pairs=corr_fac_pairs, fac_pred=fac_pred,
            pi=pi_seq, p_trans=p_trans, kl_surp=kl_surp, lam_drift=lam_drift, u_reg=u_reg,
            reg_vol=reg_vol, reg_corr=reg_corr,
            belief_q=belief_q, belief_prior_q=belief_prior_q, belief_kl=belief_kl,
            ev_contrib=ev_contrib, comp_mu=comp_mu, comp_sc=comp_sc,
            ood_err_hat=ood_err_hat, exec_unc_bps=exec_unc_bps,
            scan_rate=scan_rate, deform_self_lag=self_lag, deform_fac_lag=fac_lag,
            state=new_state,
        )

    @torch.no_grad()
    def query_counterfactual_shocks(self, ctx: torch.Tensor, lam: torch.Tensor):
        B, T, A, _ = ctx.shape
        u_bank = torch.zeros(2 * self.K, self.cf_head.u_dim, device=ctx.device, dtype=ctx.dtype)
        for k in range(self.K):
            u_bank[k, k] = +2.0; u_bank[k, self.K + k] = +2.0; u_bank[k, -1] = 1.0
            u_bank[self.K + k, k] = -2.0; u_bank[self.K + k, self.K + k] = -2.0; u_bank[self.K + k, -1] = 1.0
        ctx_e = ctx.detach().unsqueeze(0).expand(2 * self.K, B, T, A, self.d)
        lam_e = lam.detach().unsqueeze(0).expand(2 * self.K, B, T, A, self.K)
        u_e = u_bank.view(2 * self.K, 1, 1, 1, self.cf_head.u_dim).expand(2 * self.K, B, T, A, self.cf_head.u_dim)
        mu_all, sc_all, _ = self.cf_head(ctx_e, lam_e, u_e)
        mu4, sc4 = mu_all[..., 1], sc_all[..., 1]
        sens = (0.25 * (mu4[:self.K] - mu4[self.K:])).permute(1, 2, 3, 0)
        worst_abs = (mu4.abs() + sc4).amax(dim=0)
        return worst_abs, sens


# ============================== STAGE 1 LOSSES, DIAGNOSTICS & TRAINING ================
def student_t_nll(y: torch.Tensor, mu: torch.Tensor, sc: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    z = (y - mu) / sc.clamp(min=1e-4)
    return (
        torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0))
        + 0.5 * torch.log(math.pi * nu) + torch.log(sc.clamp(min=1e-4))
        + 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)
    )


def gaussian_nll_hetero(y: torch.Tensor, mu: torch.Tensor, logstd: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-2.0 * logstd)
    return 0.5 * ((y - mu) ** 2 * inv_var + 2.0 * logstd)


def extract_realized_factors(yn_h: torch.Tensor, lam: torch.Tensor, ridge: float = 0.25) -> torch.Tensor:
    B, T, A, K = lam.shape
    lt = lam.transpose(-2, -1)
    gram = torch.matmul(lt, lam) + ridge * torch.eye(K, device=lam.device, dtype=lam.dtype).view(1, 1, K, K)
    rhs = torch.matmul(lt, yn_h.unsqueeze(-1))
    return torch.linalg.solve(gram.float(), rhs.float()).squeeze(-1).to(lam.dtype).clamp(-5.0, 5.0)


def asset_aware_trap_contrastive_loss(
    opp_proj: torch.Tensor, opp_logits: torch.Tensor, opp_arch: torch.Tensor, valid_4h: torch.Tensor,
    temp: float = 0.20, margin: float = 0.35, max_n: int = 256,
) -> Tuple[torch.Tensor, float]:
    """
    Fixes v3.4's stuck InfoNCE (6.10 vs 6.23 chance!):
      Computes Clean-vs-Hard-Trap cosine margin + prototype-anchored contrast per side,
      strongly separating Clean 2R+ from online-mined look-alike Failed Traps without forcing
      10 diverse assets/regimes into a single tight point! Also returns mean Clean-Trap margin.
    """
    zero = opp_proj.new_tensor(0.0)
    losses = []
    margins = []
    p_clean = torch.softmax(opp_logits.detach(), dim=-1)[..., ARCH_CLEAN]
    B, T, A, _, D = opp_proj.shape
    a_ids = torch.arange(A, device=opp_proj.device).view(1, 1, A).expand(B, T, A)

    for s in range(2):
        z_s = opp_proj[..., s, :][valid_4h]
        y_s = opp_arch[..., s][valid_4h]
        pc_s = p_clean[..., s][valid_4h]
        aid_s = a_ids[valid_4h]
        pos_idx = torch.nonzero(y_s == ARCH_CLEAN, as_tuple=False).squeeze(-1)
        neg_idx = torch.nonzero(y_s == ARCH_TRAP, as_tuple=False).squeeze(-1)
        if pos_idx.numel() < 4 or neg_idx.numel() < 4:
            continue
        if pos_idx.numel() > max_n:
            pos_idx = pos_idx[torch.randperm(pos_idx.numel(), device=opp_proj.device)[:max_n]]
        if neg_idx.numel() > max_n:
            n_hard = max_n // 2
            ord_h = torch.argsort(pc_s[neg_idx], descending=True)
            hard_sel = neg_idx[ord_h[:n_hard]]
            rem = neg_idx[ord_h[n_hard:]]
            r_sel = rem[torch.randperm(rem.numel(), device=opp_proj.device)[:max_n - n_hard]]
            neg_idx = torch.cat([hard_sel, r_sel], dim=0)

        zp, zn = z_s[pos_idx], z_s[neg_idx]
        ap, an = aid_s[pos_idx], aid_s[neg_idx]
        sim_pp = torch.matmul(zp, zp.T)
        sim_pn = torch.matmul(zp, zn.T)
        same_p = (ap[:, None] == ap[None, :]) & (~torch.eye(len(zp), dtype=torch.bool, device=zp.device))
        # Prefer same-asset positive peers if available, else all positive peers
        peer_mask = torch.where(same_p.any(dim=-1, keepdim=True), same_p, ~torch.eye(len(zp), dtype=torch.bool, device=zp.device))
        pos_sim = (sim_pp * peer_mask.to(sim_pp.dtype)).sum(dim=-1) / peer_mask.sum(dim=-1).clamp(min=1).to(sim_pp.dtype)
        # Hardest trap similarity per anchor (top-k mean)
        k_hard = min(8, zn.shape[0])
        hard_neg_sim = torch.topk(sim_pn, k=k_hard, dim=-1).values.mean(dim=-1)
        # Smooth margin + InfoNCE hybrid
        l_margin = F.softplus((hard_neg_sim - pos_sim + margin) / max(temp, 0.05)).mean()
        losses.append(l_margin)
        margins.append(float((pos_sim - hard_neg_sim).mean().item()))
    if not losses:
        return zero, 0.0
    return sum(losses) / len(losses), float(np.mean(margins))


def effective_rank_metric(h: torch.Tensor) -> float:
    """Monitors representation collapse via spectral effective rank exp(H(singular_values))."""
    with torch.no_grad():
        x = h.detach().reshape(-1, h.shape[-1]).float()
        if x.shape[0] > 512:
            x = x[::max(x.shape[0] // 512, 1)]
        x = x - x.mean(dim=0, keepdim=True)
        try:
            s = torch.linalg.svdvals(x)
            p = (s / s.sum().clamp(min=1e-8)).clamp(min=1e-8)
            return float(torch.exp(-(p * torch.log(p)).sum()).item())
        except Exception:
            return 0.0


def slice_batch_v35(D: DataV35, t0: int, t1: int, dev: torch.device, include_oracle_cf: bool = False) -> dict:
    def f(arr): return torch.from_numpy(arr[t0:t1]).unsqueeze(0).to(dev, non_blocking=True)
    def li(arr): return torch.from_numpy(arr[t0:t1]).long().unsqueeze(0).to(dev, non_blocking=True)
    ev = D.ev
    batch = dict(
        X=f(D.X), clock=f(D.clock), dt=f(D.dt),
        ev_b=dict(
            pre_id=li(ev.pre_id), pre_ccy=li(ev.pre_ccy), pre_imp=li(ev.pre_imp), pre_num=f(ev.pre_num),
            post_id=li(ev.post_id), post_ccy=li(ev.post_ccy), post_imp=li(ev.post_imp), post_num=f(ev.post_num),
        ),
        causal_roll_corr=f(D.causal_roll_corr),
        yn=f(D.yn), y=f(D.y), end=torch.from_numpy(D.end[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        gate_1h=f(D.gate_1h), gate_4h=f(D.gate_4h),
        path_tgt=f(D.path_tgt), path_valid=torch.from_numpy(D.path_valid[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        fut_corr=f(D.fut_corr),
        fut_corr_pair_valid=torch.from_numpy(D.fut_corr_pair_valid[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        fut_logvol=f(D.fut_logvol),
        fut_logvol_valid=torch.from_numpy(D.fut_logvol_valid[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        fut_corr_end=torch.from_numpy(D.fut_corr_end[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        opp_arch=li(D.opp_arch), opp_traj=f(D.opp_traj),
        fp_tgt=f(D.fp_tgt), fp_adv_mask=torch.from_numpy(D.fp_adv_mask[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        dur_net_r=f(D.dur_net_r), dur_end=torch.from_numpy(D.dur_end[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        prec_clean=f(D.prec_clean), prec_trap=f(D.prec_trap),
        prec_end=torch.from_numpy(D.prec_end[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
        belief_tgt=li(D.belief_tgt),
        exec_unc_tgt=f(D.exec_unc_tgt),
        exec_unc_end=torch.from_numpy(D.exec_unc_end[t0:t1]).unsqueeze(0).to(dev, non_blocking=True),
    )
    if include_oracle_cf:
        # Strictly separated oracle-only container (NEVER fed to live prediction heads!)
        batch["oracle_cf_fut_surp"] = f(ev.oracle_cf_fut_surp)
    return batch


def compute_world_loss_v35(out: dict, b: dict, model: PhoenixWorldModelV35, cfg: CfgV35,
                           sigreg: SIGReg, cutoff: int):
    zero = out["mu_n"].new_tensor(0.0)
    valid = (b["end"] >= 0) & (b["end"] < cutoff)
    m1h, m4h = valid[..., H_1H], valid[..., H_4H]

    # 1. Multi-Horizon Ensemble Student-t NLL + Deep Supervision + Increment Consistency
    if valid.any():
        l_mem = sum(
            student_t_nll(b["yn"], out["mem_mus"][mi], out["mem_scs"][mi], out["mem_nus"][mi])[valid].mean()
            for mi in range(model.M)
        ) / float(model.M)
        l_ens = student_t_nll(b["yn"], out["mu_n"], out["sc_n"], out["nu"])[valid].mean()
        l_nll = 0.55 * l_mem + 0.45 * l_ens
    else:
        l_nll = zero

    l_ds = zero
    if len(out["aux_dists"]) > 1 and valid.any():
        l_ds = sum(student_t_nll(b["yn"], d[0], d[1], d[2])[valid].mean() for d in out["aux_dists"][:-1]) / (len(out["aux_dists"]) - 1)

    y_raw, mu_raw = b["y"], out["mu"]
    inc_err = []
    for h0, h1 in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
        mk = valid[..., h0] & valid[..., h1]
        if mk.any():
            # Fixes Bug L7: compute sc_ref strictly on masked valid elements only!
            sc_ref = (y_raw[..., h1][mk].std().clamp(min=1e-4)).detach() if mk.sum() > 2 else y_raw.new_tensor(1e-3)
            inc_err.append(F.smooth_l1_loss((mu_raw[..., h1] - mu_raw[..., h0])[mk] / sc_ref,
                                            (y_raw[..., h1] - y_raw[..., h0])[mk] / sc_ref))
    l_inc = sum(inc_err) / len(inc_err) if inc_err else zero

    # 2. Vol-Normalized Gates & Path Continuation
    gl = out["gate_logits"]
    l_g1 = F.binary_cross_entropy_with_logits(gl[..., :2][m1h], b["gate_1h"][m1h]) if m1h.any() else zero
    l_g4 = F.binary_cross_entropy_with_logits(gl[..., 2:][m4h], b["gate_4h"][m4h]) if m4h.any() else zero
    l_gate = 0.5 * (l_g1 + l_g4)
    pv = b["path_valid"] & (b["end"][..., [H_1H, H_4H, H_1H, H_4H]] >= 0) & (b["end"][..., [H_1H, H_4H, H_1H, H_4H]] < cutoff)
    l_path = F.binary_cross_entropy_with_logits(out["path_logits"][pv], b["path_tgt"][pv]) if pv.any() else zero

    # 3. Dynamic Factor Discovery + Temporal Identity Stability + Observed-Only Correlation & Regime
    lam = out["lam"]
    l_fac = zero
    m_all_1h, m_all_4h = m1h.all(dim=-1), m4h.all(dim=-1)
    f1_star = extract_realized_factors(b["yn"][..., H_1H], lam)
    f4_star = extract_realized_factors(b["yn"][..., H_4H], lam)
    if m_all_1h.any():
        recon1 = torch.matmul(lam, f1_star.unsqueeze(-1)).squeeze(-1)
        l_fac = l_fac + 0.5 * (F.smooth_l1_loss(recon1[m_all_1h], b["yn"][..., H_1H][m_all_1h])
                               + F.smooth_l1_loss(out["fac_pred"][..., 0][m_all_1h], f1_star.detach()[m_all_1h]))
    if m_all_4h.any():
        recon4 = torch.matmul(lam, f4_star.unsqueeze(-1)).squeeze(-1)
        l_fac = l_fac + 0.5 * (F.smooth_l1_loss(recon4[m_all_4h], b["yn"][..., H_4H][m_all_4h])
                               + F.smooth_l1_loss(out["fac_pred"][..., 1][m_all_4h], f4_star.detach()[m_all_4h]))
    lt_l = torch.matmul(lam.transpose(-2, -1), lam)
    diag_n = torch.sqrt(torch.diagonal(lt_l, dim1=-2, dim2=-1).clamp(min=1e-4))
    cos_mat = lt_l / (diag_n.unsqueeze(-1) * diag_n.unsqueeze(-2) + 1e-6)
    eye_k = torch.eye(lam.shape[-1], device=lam.device, dtype=lam.dtype).view(1, 1, -1, lam.shape[-1])
    l_fac = l_fac + 0.25 * ((cos_mat - eye_k) ** 2).mean()

    # Temporal factor loading smoothness (prevents meaningless frame-to-frame rotations!)
    if lam.shape[1] > 1:
        dt_adj = (b["dt"][:, 1:] <= 15.0).to(lam.dtype).unsqueeze(-1).unsqueeze(-1)
        l_fac_smooth = (((lam[:, 1:] - lam[:, :-1]) ** 2) * dt_adj).mean()
    else:
        l_fac_smooth = zero

    fc_time_ok = (b["fut_corr_end"] >= 0) & (b["fut_corr_end"] < cutoff)
    mc_pair = b["fut_corr_pair_valid"] & fc_time_ok.unsqueeze(-1)
    mc_vol = b["fut_logvol_valid"] & fc_time_ok.unsqueeze(-1)
    l_corr = F.smooth_l1_loss(out["corr_pairs"][mc_pair], b["fut_corr"][mc_pair]) if mc_pair.any() else zero
    if cfg.use_v35_factor_anchor and mc_pair.any():
        l_corr = l_corr + 0.35 * F.smooth_l1_loss(out["corr_fac_pairs"][mc_pair], b["fut_corr"][mc_pair])

    if mc_vol.any():
        l_rvol = F.smooth_l1_loss(out["reg_vol"][mc_vol], b["fut_logvol"][mc_vol])
        l_rcorr = F.smooth_l1_loss(out["reg_corr"][mc_pair], b["fut_corr"][mc_pair]) if mc_pair.any() else zero
        pi_mean = out["pi"].mean(dim=(0, 1)).clamp(1e-5, 1.0)
        l_bal = (pi_mean * torch.log(pi_mean * out["pi"].shape[-1])).sum()
        l_ent = -(out["pi"] * torch.log(out["pi"].clamp(1e-5, 1.0))).sum(dim=-1).mean()
        l_reg = l_rvol + 0.5 * l_rcorr + 0.30 * l_bal + 0.05 * l_ent
    else:
        l_reg = zero

    # 4. Detached Counterfactual World Head (strictly isolated oracle_cf_fut_surp!)
    l_cf = zero
    if m4h.any() and "oracle_cf_fut_surp" in b:
        B, T = b["yn"].shape[:2]
        keep = (torch.rand(B, T, 1, device=lam.device) >= cfg.cf_cond_dropout).to(lam.dtype)
        u_raw = torch.cat([f1_star.detach(), f4_star.detach(), b["oracle_cf_fut_surp"], torch.ones_like(keep)], dim=-1)
        u_cond = (u_raw * keep).unsqueeze(2)
        mu_cf, sc_cf, nu_cf = model.cf_head(out["ctx"].detach(), lam.detach(), u_cond)
        y_14 = torch.stack([b["yn"][..., H_1H], b["yn"][..., H_4H]], dim=-1)
        m_14 = torch.stack([m1h, m4h], dim=-1)
        l_cf = student_t_nll(y_14, mu_cf, sc_cf, nu_cf)[m_14].mean()

    # 5. Opportunity Archetypes + Heteroscedastic Trajectory + Competing First-Passage + Multi-Duration + Contrastive
    l_opp, l_traj, l_con = zero, zero, zero
    con_margin = 0.0
    if m4h.any():
        l_opp = F.cross_entropy(out["opp_logits"][m4h].reshape(-1, N_ARCH), b["opp_arch"][m4h].reshape(-1))
        # Heteroscedastic trajectory targets: log1p(mfe_z), log1p(mae_pre_z), logit(t_peak)
        tr_y = b["opp_traj"]
        tr_tgt = torch.stack([
            torch.log1p(tr_y[..., 0].clamp(min=0.0)),
            torch.log1p(tr_y[..., 1].clamp(min=0.0)),
            torch.logit(tr_y[..., 2].clamp(0.02, 0.98)),
        ], dim=-1)
        if cfg.use_v35_trajectory:
            l_tr_het = gaussian_nll_hetero(tr_tgt[m4h], out["traj_mu"][m4h], out["traj_logstd"][m4h]).mean()
            # Competing first-passage BCE (4 barrier races + conditional post-adverse recovery!)
            l_fp_4 = F.binary_cross_entropy_with_logits(out["fp_logits"][..., :4][m4h], b["fp_tgt"][..., :4][m4h])
            m_rec = m4h.unsqueeze(-1) & b["fp_adv_mask"]
            l_fp_rec = F.binary_cross_entropy_with_logits(out["fp_logits"][..., 4][m_rec], b["fp_tgt"][..., 4][m_rec]) if m_rec.any() else zero
            # Multi-duration net R + adaptive duration preference (which duration yielded best net R!)
            dur_ok = (b["dur_end"] >= 0) & (b["dur_end"] < cutoff)
            l_dur_r = zero
            dur_n = 0
            for di in range(N_DUR):
                md = dur_ok[..., di]
                if md.any():
                    l_dur_r = l_dur_r + F.smooth_l1_loss(out["dur_net_r_hat"][..., di][md], b["dur_net_r"][..., di][md])
                    dur_n += 1
            if dur_n > 0:
                l_dur_r = l_dur_r / float(dur_n)
            m_all_dur = dur_ok.all(dim=-1)
            if m_all_dur.any():
                best_dur = b["dur_net_r"].amax(dim=3).argmax(dim=-1)  # [B, T, A] best duration in {0:1h,1:4h,2:24h}
                l_dur_pref = F.cross_entropy(out["dur_pref_logits"][m_all_dur], best_dur[m_all_dur])
            else:
                l_dur_pref = zero
            l_traj = 0.45 * l_tr_het + 0.65 * l_fp_4 + 0.25 * l_fp_rec + 0.35 * l_dur_r + 0.20 * l_dur_pref
        else:
            l_traj = F.smooth_l1_loss(out["traj_mu"][m4h], tr_tgt[m4h])

        l_con, con_margin = asset_aware_trap_contrastive_loss(
            out["opp_proj"], out["opp_logits"], b["opp_arch"], m4h,
            temp=cfg.contrast_temp, margin=cfg.contrast_margin, max_n=cfg.contrast_max_anchors,
        )

    # 6. Multi-Lead Precursors (Clean + Trap!)
    prec_valid = (b["prec_end"] >= 0) & (b["prec_end"] < cutoff)
    l_prec = zero
    w_sum = 0.0
    for li, lw in enumerate(PRECURSOR_WEIGHTS):
        ml = prec_valid[..., li]
        if ml.any():
            lc_l = F.binary_cross_entropy_with_logits(out["prec_clean_logits"][..., li][ml], b["prec_clean"][..., li][ml])
            lt_l = F.binary_cross_entropy_with_logits(out["prec_trap_logits"][..., li][ml], b["prec_trap"][..., li][ml])
            l_prec = l_prec + lw * (0.65 * lc_l + 0.35 * lt_l)
            w_sum += lw
    if w_sum > 0.0:
        l_prec = l_prec / w_sum

    # 7. Aligned Cross-Horizon Semantic Probes + Market Belief Revision & Competing Explanations
    l_belief = zero
    if cfg.use_v35_belief_revision:
        # Anchor the 4 independent clocks into the shared semantic basis using horizons (15m, 1h, 4h, 24h)
        clk_h_map = (H_15M, H_1H, H_4H, H_24H)
        l_mh_probe = zero
        n_mp = 0
        for ci, hi_c in enumerate(clk_h_map):
            mc_h = valid[..., hi_c]
            if mc_h.any():
                y_dir = (b["yn"][..., hi_c][mc_h] > 0).to(out["mh_probes"].dtype)
                y_sret = b["yn"][..., hi_c][mc_h].clamp(-4.0, 4.0)
                y_amp = torch.log1p(b["yn"][..., hi_c][mc_h].abs())
                l_mh_probe = (
                    l_mh_probe
                    + F.binary_cross_entropy_with_logits(out["mh_probes"][..., ci, 0][mc_h], y_dir)
                    + 0.35 * F.smooth_l1_loss(out["mh_probes"][..., ci, 1][mc_h], y_sret)
                    + 0.35 * F.smooth_l1_loss(out["mh_probes"][..., ci, 2][mc_h], y_amp)
                )
                if mc_vol.any():
                    l_mh_probe = l_mh_probe + 0.25 * F.smooth_l1_loss(out["mh_probes"][..., ci, 3][mc_vol], b["fut_logvol"][mc_vol])
                n_mp += 1
        if n_mp > 0:
            l_mh_probe = l_mh_probe / float(n_mp)
        # Disagreement predicts future volatility expansion!
        l_mh_vol = F.smooth_l1_loss(out["mh_vol_pred"][mc_vol], b["fut_logvol"][mc_vol]) if mc_vol.any() else zero
        # Belief revision posterior CE + Competing-Explanation mixture NLL
        if m4h.any():
            l_bel_ce = F.nll_loss(torch.log(out["belief_q"][m4h].clamp(min=1e-6)), b["belief_tgt"][m4h])
            # Responsibility-weighted Gaussian mixture NLL over the 4 competing explanations
            y4_e = b["yn"][..., H_4H][m4h].unsqueeze(-1)
            cm = out["comp_mu"][m4h]
            cs = out["comp_sc"][m4h]
            bq = out["belief_q"][m4h]
            log_comp = -0.5 * (((y4_e - cm) / cs.clamp(min=0.05)) ** 2 + 2.0 * torch.log(cs.clamp(min=0.05)) + math.log(2.0 * math.pi))
            l_mix = -torch.logsumexp(torch.log(bq.clamp(min=1e-6)) + log_comp, dim=-1).mean()
            # Also supervise each explanation's own head on bars where that explanation occurred
            bt_idx = b["belief_tgt"][m4h].unsqueeze(-1)
            cm_true = torch.gather(cm, dim=-1, index=bt_idx).squeeze(-1)
            cs_true = torch.gather(cs, dim=-1, index=bt_idx).squeeze(-1)
            l_cond_h = (0.5 * (((y4_e.squeeze(-1) - cm_true) / cs_true.clamp(min=0.05)) ** 2 + 2.0 * torch.log(cs_true.clamp(min=0.05)))).mean()
            l_belief = 0.35 * l_mh_probe + 0.25 * l_mh_vol + 0.65 * l_bel_ce + 0.20 * l_mix + 0.20 * l_cond_h
        else:
            l_belief = 0.35 * l_mh_probe + 0.25 * l_mh_vol

    # 8. OOD Reliability Calibration & Execution Spread-Expansion Uncertainty (Orthogonal!)
    l_unc = zero
    if cfg.use_v35_uncertainty:
        if m4h.any():
            # Standardized realized 4h error magnitude (detached targets -> pure calibration head!)
            sd_tot_n = torch.sqrt((out["sc_n"][..., H_4H].detach() ** 2) * (out["nu"][..., H_4H].detach() / (out["nu"][..., H_4H].detach() - 2.0).clamp(min=0.25))).clamp(min=0.1)
            std_err = ((b["yn"][..., H_4H] - out["mu_n"][..., H_4H].detach()).abs() / sd_tot_n).clamp(0.0, 6.0)
            l_ood = F.smooth_l1_loss(out["ood_err_hat"][m4h], std_err[m4h])
        else:
            l_ood = zero
        m_ex = (b["exec_unc_end"] >= 0) & (b["exec_unc_end"] < cutoff)
        l_exec = F.smooth_l1_loss(torch.log1p(out["exec_unc_bps"][m_ex]), torch.log1p(b["exec_unc_tgt"][m_ex])) if m_ex.any() else zero
        l_unc = 0.60 * l_ood + 0.40 * l_exec

    l_sig = sigreg(out["ctx"])

    # Combine 4 balanced task groups (Adaptive Homoscedastic Weights when enabled!)
    g_nll = cfg.w_nll * l_nll + cfg.w_deep_sup * l_ds + cfg.w_inc * l_inc + cfg.w_gate * l_gate + cfg.w_path * l_path
    g_opp = cfg.w_opp * l_opp + cfg.w_traj * l_traj + cfg.w_contrast * l_con
    g_prec = cfg.w_prec * l_prec + cfg.w_belief * l_belief
    g_struct = cfg.w_factor * l_fac + cfg.w_fac_smooth * l_fac_smooth + cfg.w_corr * l_corr + cfg.w_regime * l_reg + cfg.w_cf * l_cf + cfg.w_unc * l_unc + cfg.w_sigreg * l_sig

    if model.mt_weights is not None:
        total = (
            model.mt_weights.weight(0, g_nll)
            + model.mt_weights.weight(1, g_opp)
            + model.mt_weights.weight(2, g_prec)
            + model.mt_weights.weight(3, g_struct)
        )
    else:
        total = g_nll + g_opp + g_prec + g_struct

    parts = dict(
        loss=float(total.item()), nll=float(l_nll.item()), opp=float(l_opp.item()),
        traj=float(l_traj.item()), prec=float(l_prec.item()), belief=float(l_belief.item()),
        unc=float(l_unc.item()), con=float(l_con.item()), con_margin=con_margin,
        fac=float(l_fac.item()), corr=float(l_corr.item()), reg=float(l_reg.item()), cf=float(l_cf.item()),
        groups=(g_nll, g_opp, g_prec, g_struct),
    )
    return total, parts


def measure_gradient_conflict(model: PhoenixWorldModelV35, groups: tuple) -> dict:
    """Per-head gradient cosine similarity & norm diagnostics on shared backbone parameters."""
    shared_params = [p for p in model.scans.parameters() if p.requires_grad]
    if not shared_params:
        return {}
    names = ("nll", "opp_traj", "prec_belief", "struct_unc")
    grads, norms = [], {}
    for nm, g_loss in zip(names, groups):
        if not g_loss.requires_grad:
            grads.append(None)
            norms[nm] = 0.0
            continue
        gv = torch.autograd.grad(g_loss, shared_params, retain_graph=True, allow_unused=True)
        flat = torch.cat([x.reshape(-1) if x is not None else torch.zeros_like(p).reshape(-1) for x, p in zip(gv, shared_params)])
        nrm = float(flat.norm().item())
        norms[nm] = round(nrm, 4)
        grads.append(flat / max(nrm, 1e-8))
    cos = {}
    if grads[0] is not None:
        for i in range(1, len(names)):
            if grads[i] is not None:
                cos[f"cos(nll,{names[i]})"] = round(float(torch.dot(grads[0], grads[i]).item()), 3)
    return dict(norms=norms, cosines=cos)


def train_world_epoch_v35(
    model: PhoenixWorldModelV35, opt: torch.optim.Optimizer, D: DataV35,
    cfg: CfgV35, sigreg: SIGReg, dev: torch.device,
) -> dict:
    model.train()
    n_tr = D.cuts[0]
    state = None
    keys = ("loss", "nll", "opp", "traj", "prec", "belief", "unc", "con", "con_margin", "fac", "corr", "reg", "cf")
    sums = {k: 0.0 for k in keys}
    steps = 0
    grad_diag = {}
    eff_rank = 0.0
    use_amp = cfg.use_amp and dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))
    mid_step = max((n_tr // cfg.chunk) // 2, 1)

    for t0 in range(0, n_tr, cfg.chunk):
        t1 = min(t0 + cfg.chunk, n_tr)
        if t1 - t0 < 8:
            break
        b = slice_batch_v35(D, t0, t1, dev, include_oracle_cf=True)
        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            out = model(b["X"], b["clock"], b["dt"], b["ev_b"], causal_roll_corr=b["causal_roll_corr"], state=state)
            state = out["state"]
            if t1 <= D.warm:
                continue
            loss, parts = compute_world_loss_v35(out, b, model, cfg, sigreg, cutoff=n_tr)
        if not torch.isfinite(loss):
            continue
        if steps == mid_step:
            grad_diag = measure_gradient_conflict(model, parts["groups"])
            eff_rank = effective_rank_metric(out["ctx"])
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
        for k in keys:
            sums[k] += parts[k]
        steps += 1
    res = {k: v / max(steps, 1) for k, v in sums.items()}
    res["eff_rank"] = round(eff_rank, 2)
    res["grad_diag"] = grad_diag
    return res


def new_belief_store_v35(D: DataV35, cfg: CfgV35) -> dict:
    n, A, K, R = D.n, D.A, cfg.n_factors, cfg.n_regimes
    P_pairs = A * (A - 1) // 2
    return dict(
        mu=np.zeros((n, A, H), np.float16),
        sc=np.ones((n, A, H), np.float16),
        sd_alea=np.ones((n, A, H), np.float16),
        sd_epis=np.zeros((n, A, H), np.float16),
        nu=np.full((n, A, H), 5.0, np.float16),
        pg_1h=np.full((n, A, 2), 0.5, np.float16),
        pg_4h=np.full((n, A, 2), 0.5, np.float16),
        path_p=np.full((n, A, 4), 0.5, np.float16),
        opp_prob=np.full((n, A, 2, N_ARCH), 0.25, np.float16),
        traj_mu=np.zeros((n, A, 2, 3), np.float16),
        traj_std=np.ones((n, A, 2, 3), np.float16),
        fp_prob=np.full((n, A, 2, 5), 0.25, np.float16),
        dur_net_r=np.zeros((n, A, 2, N_DUR), np.float16),
        dur_pref=np.full((n, A, N_DUR), 1.0 / N_DUR, np.float16),
        prec_clean=np.full((n, A, 2, N_PREC), 0.14, np.float16),
        prec_trap=np.full((n, A, 2, N_PREC), 0.30, np.float16),
        mh_coh=np.zeros((n, A), np.float16),
        mh_conf=np.zeros((n, A), np.float16),
        shock_prob=np.zeros((n, A), np.float16),
        mh_vol_pred=np.zeros((n, A), np.float16),
        lam=np.zeros((n, A, K), np.float16),
        idio_var=np.ones((n, A), np.float16),
        corr_pairs=np.zeros((n, P_pairs), np.float16),
        fac_pred=np.zeros((n, K, 2), np.float16),
        pi=np.full((n, R), 1.0 / R, np.float16),
        p_trans=np.zeros(n, np.float16),
        kl_surp=np.zeros(n, np.float16),
        lam_drift=np.zeros(n, np.float16),
        u_reg=np.zeros(n, np.float16),
        belief_q=np.full((n, A, N_BELIEF_HYP), 0.25, np.float16),
        belief_kl=np.zeros((n, A), np.float16),
        ev_contrib=np.zeros((n, A, N_EVIDENCE_CH, N_BELIEF_HYP), np.float16),
        comp_mu=np.zeros((n, A, N_BELIEF_HYP), np.float16),
        comp_sc=np.ones((n, A, N_BELIEF_HYP), np.float16),
        ood_err_hat=np.ones((n, A), np.float16),
        exec_unc_bps=np.zeros((n, A), np.float16),
        cf_tail=np.ones((n, A), np.float16),
        cf_sens=np.zeros((n, A, K), np.float16),
        z_comp=np.zeros((n, A, cfg.z_compact_dim), np.float16),
        # Filled causally post-stream (TRAIN-fit Mahalanobis OOD + online conformal calibration!)
        u_ood=np.ones((n, A), np.float16),
        reliability=np.full((n, A), 0.5, np.float16),
        conformal_mult=np.ones((A, H), np.float32),
    )


@torch.no_grad()
def stream_world_beliefs_v35(
    model: PhoenixWorldModelV35, D: DataV35, cfg: CfgV35, dev: torch.device,
    t_start: int, t_end: int, state: Optional[dict] = None,
    store: Optional[dict] = None, eval_cutoff: Optional[int] = None,
    eval_oracle_cf: bool = False,
):
    model.eval()
    nll_s, nll_n = 0.0, 0.0
    opp_s, opp_n = 0.0, 0.0
    prec_s, prec_n = 0.0, 0.0
    bel_s, bel_n = 0.0, 0.0
    cf_nll_s, unc_nll_s, cf_nll_n = 0.0, 0.0, 0.0

    for t0 in range(t_start, t_end, cfg.chunk):
        t1 = min(t0 + cfg.chunk, t_end)
        b = slice_batch_v35(D, t0, t1, dev, include_oracle_cf=eval_oracle_cf)
        out = model(b["X"], b["clock"], b["dt"], b["ev_b"], causal_roll_corr=b["causal_roll_corr"], state=state)
        state = out["state"]
        cut = eval_cutoff or t_end
        valid = (b["end"] >= 0) & (b["end"] < cut)
        if valid.any():
            nll_s += float(student_t_nll(b["yn"], out["mu_n"], out["sc_n"], out["nu"])[valid].sum().item())
            nll_n += float(valid.sum().item())
        m4h = valid[..., H_4H]
        if m4h.any():
            ol_v = out["opp_logits"][m4h].reshape(-1, N_ARCH)
            oa_v = b["opp_arch"][m4h].reshape(-1)
            opp_s += float(F.cross_entropy(ol_v, oa_v, reduction="sum").item())
            opp_n += float(oa_v.numel())
            bel_s += float(F.nll_loss(torch.log(out["belief_q"][m4h].clamp(min=1e-6)), b["belief_tgt"][m4h], reduction="sum").item())
            bel_n += float(m4h.sum().item())

            if eval_oracle_cf and "oracle_cf_fut_surp" in b:
                f1_s = extract_realized_factors(b["yn"][..., H_1H], out["lam"])
                f4_s = extract_realized_factors(b["yn"][..., H_4H], out["lam"])
                ones = torch.ones(1, t1 - t0, 1, device=dev, dtype=out["lam"].dtype)
                u_real = torch.cat([f1_s, f4_s, b["oracle_cf_fut_surp"], ones], dim=-1).unsqueeze(2)
                mu_cf, sc_cf, nu_cf = model.cf_head(out["ctx"], out["lam"], u_real)
                cf_nll_s += float(student_t_nll(b["yn"][..., H_4H], mu_cf[..., 1], sc_cf[..., 1], nu_cf[..., 1])[m4h].sum().item())
                unc_nll_s += float(student_t_nll(b["yn"][..., H_4H], out["mu_n"][..., H_4H], out["sc_n"][..., H_4H], out["nu"][..., H_4H])[m4h].sum().item())
                cf_nll_n += float(m4h.sum().item())

        pv = (b["prec_end"] >= 0) & (b["prec_end"] < cut)
        for li in range(N_PREC):
            ml = pv[..., li]
            if ml.any():
                prec_s += float(F.binary_cross_entropy_with_logits(
                    out["prec_clean_logits"][..., li][ml], b["prec_clean"][..., li][ml], reduction="sum"
                ).item())
                prec_n += float(ml.sum().item() * 2)

        if store is not None:
            sl = slice(t0, t1)
            cf_tail, cf_sens = model.query_counterfactual_shocks(out["ctx"], out["lam"])
            store["mu"][sl] = out["mu"][0].cpu().numpy().astype(np.float16)
            store["sc"][sl] = out["sc"][0].cpu().numpy().astype(np.float16)
            store["sd_alea"][sl] = out["sd_alea"][0].cpu().numpy().astype(np.float16)
            store["sd_epis"][sl] = out["sd_epis"][0].cpu().numpy().astype(np.float16)
            store["nu"][sl] = out["nu"][0].cpu().numpy().astype(np.float16)
            store["pg_1h"][sl] = torch.sigmoid(out["gate_logits"][0, :, :, :2]).cpu().numpy().astype(np.float16)
            store["pg_4h"][sl] = torch.sigmoid(out["gate_logits"][0, :, :, 2:]).cpu().numpy().astype(np.float16)
            store["path_p"][sl] = torch.sigmoid(out["path_logits"][0]).cpu().numpy().astype(np.float16)
            store["opp_prob"][sl] = torch.softmax(out["opp_logits"][0], dim=-1).cpu().numpy().astype(np.float16)
            store["traj_mu"][sl] = out["traj_mu"][0].cpu().numpy().astype(np.float16)
            store["traj_std"][sl] = torch.exp(out["traj_logstd"][0]).cpu().numpy().astype(np.float16)
            store["fp_prob"][sl] = torch.sigmoid(out["fp_logits"][0]).cpu().numpy().astype(np.float16)
            store["dur_net_r"][sl] = out["dur_net_r_hat"][0].cpu().numpy().astype(np.float16)
            store["dur_pref"][sl] = torch.softmax(out["dur_pref_logits"][0], dim=-1).cpu().numpy().astype(np.float16)
            store["prec_clean"][sl] = torch.sigmoid(out["prec_clean_logits"][0]).cpu().numpy().astype(np.float16)
            store["prec_trap"][sl] = torch.sigmoid(out["prec_trap_logits"][0]).cpu().numpy().astype(np.float16)
            store["mh_coh"][sl] = out["mh_coh"][0].cpu().numpy().astype(np.float16)
            store["mh_conf"][sl] = out["mh_conf"][0].cpu().numpy().astype(np.float16)
            store["shock_prob"][sl] = out["shock_prob"][0].cpu().numpy().astype(np.float16)
            store["mh_vol_pred"][sl] = out["mh_vol_pred"][0].cpu().numpy().astype(np.float16)
            store["lam"][sl] = out["lam"][0].cpu().numpy().astype(np.float16)
            store["idio_var"][sl] = out["idio_var"][0].cpu().numpy().astype(np.float16)
            store["corr_pairs"][sl] = out["corr_pairs"][0].cpu().numpy().astype(np.float16)
            store["fac_pred"][sl] = out["fac_pred"][0].cpu().numpy().astype(np.float16)
            store["pi"][sl] = out["pi"][0].cpu().numpy().astype(np.float16)
            store["p_trans"][sl] = out["p_trans"][0].cpu().numpy().astype(np.float16)
            store["kl_surp"][sl] = out["kl_surp"][0].cpu().numpy().astype(np.float16)
            store["lam_drift"][sl] = out["lam_drift"][0].cpu().numpy().astype(np.float16)
            store["u_reg"][sl] = out["u_reg"][0].cpu().numpy().astype(np.float16)
            store["belief_q"][sl] = out["belief_q"][0].cpu().numpy().astype(np.float16)
            store["belief_kl"][sl] = out["belief_kl"][0].cpu().numpy().astype(np.float16)
            store["ev_contrib"][sl] = out["ev_contrib"][0].cpu().numpy().astype(np.float16)
            store["comp_mu"][sl] = out["comp_mu"][0].cpu().numpy().astype(np.float16)
            store["comp_sc"][sl] = out["comp_sc"][0].cpu().numpy().astype(np.float16)
            store["ood_err_hat"][sl] = out["ood_err_hat"][0].cpu().numpy().astype(np.float16)
            store["exec_unc_bps"][sl] = out["exec_unc_bps"][0].cpu().numpy().astype(np.float16)
            store["cf_tail"][sl] = cf_tail[0].cpu().numpy().astype(np.float16)
            store["cf_sens"][sl] = cf_sens[0].cpu().numpy().astype(np.float16)
            store["z_comp"][sl] = out["z_comp"][0].cpu().numpy().astype(np.float16)

    return state, dict(
        nll=nll_s / max(nll_n, 1.0),
        opp_ce=opp_s / max(opp_n, 1.0),
        prec_bce=prec_s / max(prec_n, 1.0),
        bel_ce=bel_s / max(bel_n, 1.0),
        cf_nll4=cf_nll_s / max(cf_nll_n, 1.0),
        unc_nll4=unc_nll_s / max(cf_nll_n, 1.0),
    )


def compute_causal_ood_and_conformal(D: DataV35, store: dict, cfg: CfgV35) -> dict:
    """
    Strictly causal Distribution-Shift / OOD Uncertainty + Online Conformal PI Calibration:
      1. Diagonal Mahalanobis OOD distance on `z_comp` fit strictly on TRAIN [warm:n_tr].
      2. Causal realized 5m forecast surprise EMA (strictly past-only: at bar t compares ret[t]
         against mu[t-1, 5m] / sc[t-1, 5m] -> ZERO future lookahead!).
      3. Combines (Mahalanobis OOD, Realized Surprise, Counterfactual TailRisk, ood_err_hat)
         into unified `u_ood` and calibrated `reliability in (0, 1)`.
      4. Fits split-conformal 80% PI scale multipliers strictly on `VAL_MODEL` [n_tr:n_vm]
         (purged end < n_vm) so unseen OOS 80% PI coverage hits ~80% accurately!
    """
    n, A = D.n, D.A
    n_tr, n_vm = D.cuts[0], D.cuts[1]
    w0 = min(D.warm, max(n_tr - 10, 0))

    # 1. Latent Mahalanobis OOD (fit strictly on TRAIN)
    zc = store["z_comp"].astype(np.float32)
    z_mu = zc[w0:n_tr].mean(axis=0, keepdims=True)
    z_var = np.maximum(zc[w0:n_tr].var(axis=0, keepdims=True), 1e-4)
    maha = np.sqrt(np.mean(((zc - z_mu) ** 2) / z_var, axis=-1))        # [n, A] ~ 1.0 in-distribution

    # 2. Strictly causal realized 5m forecast surprise EMA (uses bar t-1 forecast vs bar t realized!)
    mu5 = store["mu"][:, :, H_5M].astype(np.float64)
    sc5 = np.maximum(store["sc"][:, :, H_5M].astype(np.float64), 1e-5)
    surp_bar = np.ones((n, A), np.float64)
    if n > 1:
        # At bar t >= 1, forecast made at t-1 predicted bar t's 5m return (Open[t]->Close[t])
        op = D.ohl[0] if D.ohl is not None else D.close
        r5_real = np.log(np.maximum(D.close, 1e-12) / np.maximum(op, 1e-12))
        s_raw = np.abs(r5_real[1:] - mu5[:-1]) / sc5[:-1]
        surp_bar[1:] = np.where(D.obs[1:], np.clip(s_raw, 0.0, 8.0), np.nan)
    # Observed-only causal EMA of realized forecast surprise
    alpha_s = 2.0 / (48.0 + 1.0)
    surp_ema = np.ones((n, A), np.float32)
    cur = np.ones(A, np.float64)
    for t in range(n):
        ok_t = np.isfinite(surp_bar[t])
        if ok_t.any():
            cur[ok_t] = (1.0 - alpha_s) * cur[ok_t] + alpha_s * surp_bar[t, ok_t]
        surp_ema[t] = cur

    # 3. Combine with Counterfactual TailRisk & learned ood_err_hat (all normalized strictly on TRAIN!)
    cft = store["cf_tail"].astype(np.float32)
    cft_med = np.maximum(np.median(cft[w0:n_tr], axis=0, keepdims=True), 1e-4)
    cft_rel = np.clip(cft / cft_med, 0.2, 5.0)
    ohat = store["ood_err_hat"].astype(np.float32)
    ohat_med = np.maximum(np.median(ohat[w0:n_tr], axis=0, keepdims=True), 1e-4)
    ohat_rel = np.clip(ohat / ohat_med, 0.2, 5.0)

    u_ood = np.clip(0.30 * maha + 0.25 * surp_ema + 0.25 * cft_rel + 0.20 * ohat_rel, 0.2, 6.0).astype(np.float32)
    u_reg = store["u_reg"].astype(np.float32)[:, None]
    reliability = (1.0 / (1.0 + 0.55 * np.maximum(u_ood - 1.0, 0.0) + 0.50 * u_reg)).astype(np.float32)
    store["u_ood"] = u_ood.astype(np.float16)
    store["reliability"] = reliability.astype(np.float16)

    # 4. Strictly Causal Online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021)!
    #    Starts from neutral constant prior 1.0 and adapts strictly from ALREADY-MATURED past
    #    forecasts (`end[ts, a, h] < t`) -> ZERO lookahead anywhere (even inside TRAIN/VAL_MODEL)
    #    and maintains ~80% PI coverage even under sudden distribution shifts!
    conf_mult = np.ones((A, H), np.float32)
    if cfg.use_v35_uncertainty:
        mu_all = store["mu"].astype(np.float64)
        sc_raw = np.maximum(store["sc"].astype(np.float64), 1e-6)
        nu_all = np.maximum(store["nu"].astype(np.float64), 2.2)
        y_all = D.y.astype(np.float64)
        end_all = D.end
        sc_cal = sc_raw.copy()
        eta_by_h = (0.015, 0.015, 0.015, 0.020, 0.025, 0.035)
        for hi in range(H):
            q90_h = student_t_ppf(0.90, nu_all[:, :, hi])
            eta = eta_by_h[hi]
            for a in range(A):
                e_col = end_all[:, a, hi]
                valid_src = np.flatnonzero((e_col >= w0) & (e_col < n))
                if len(valid_src) < 10:
                    continue
                order = np.argsort(e_col[valid_src], kind="mergesort")
                src_sorted = valid_src[order]
                mat_sorted = e_col[src_sorted]
                p_ptr = 0
                m_len = len(src_sorted)
                log_m = 0.0
                sc_a = sc_raw[:, a, hi]
                mu_a = mu_all[:, a, hi]
                y_a = y_all[:, a, hi]
                q90_a = q90_h[:, a]
                mult_applied = np.ones(n, dtype=np.float64)
                for t in range(w0, n):
                    # Update strictly from forecasts that matured strictly BEFORE bar t (mat < t)!
                    while p_ptr < m_len and mat_sorted[p_ptr] < t:
                        ts = int(src_sorted[p_ptr])
                        covered = abs(y_a[ts] - mu_a[ts]) <= q90_a[ts] * sc_a[ts] * mult_applied[ts]
                        miss = 0.0 if covered else 1.0
                        log_m = _cl(log_m + eta * (miss - 0.20), math.log(0.60), math.log(2.50))
                        p_ptr += 1
                    m_now = math.exp(log_m)
                    mult_applied[t] = m_now
                    sc_cal[t, a, hi] = sc_a[t] * m_now
                conf_mult[a, hi] = float(mult_applied[min(n_vm - 1, n - 1)])
        store["conformal_mult"] = conf_mult
        store["sc"] = np.clip(sc_cal, 1e-6, 1.0).astype(np.float16)
    return dict(conformal_mult_mean=float(conf_mult.mean()), conformal_mult_by_h=[round(float(conf_mult[:, h].mean()), 3) for h in range(H)])


def fit_world_model_v35(D: DataV35, cfg: CfgV35, dev: torch.device, out_dir: Path, verbose: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = PhoenixWorldModelV35(D.A, D.X.shape[-1], cfg, D.scale, clk_dim=D.clock.shape[-1]).to(dev)
    sigreg = SIGReg(cfg.d_model, cfg.sigreg_proj, seed=cfg.seed).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.05)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"[stage1-v3.5] PhoenixWorldModelV35 parameters: {n_params:,}")

    n_tr, n_vm = D.cuts[0], D.cuts[1]
    emb = min(cfg.embargo_bars, max((n_vm - n_tr) // 8, 0))
    vm_eval_start = n_tr + emb
    best_sc, best_w, best_ep, bad, hist = float("inf"), None, 0, 0, []

    for ep in range(1, cfg.epochs + 1):
        t0 = time.time()
        tr = train_world_epoch_v35(model, opt, D, cfg, sigreg, dev)
        sched.step()
        warm_st, _ = stream_world_beliefs_v35(model, D, cfg, dev, max(0, vm_eval_start - 512), vm_eval_start, state=None, eval_cutoff=vm_eval_start)
        _, vm = stream_world_beliefs_v35(model, D, cfg, dev, vm_eval_start, n_vm, state=warm_st, eval_cutoff=n_vm, eval_oracle_cf=True)
        v_score = vm["nll"] + 1.4 * vm["opp_ce"] + 1.8 * vm["prec_bce"] + (0.5 * vm["bel_ce"] if cfg.use_v35_belief_revision else 0.0)
        el = time.time() - t0
        taus_now = [round(float(x), 1) for x in model.scans[0]._effective_taus().detach().cpu().tolist()]
        if verbose:
            gd = tr.get("grad_diag", {}).get("cosines", {})
            gd_s = " ".join(f"{k}={v:+.2f}" for k, v in gd.items())
            print(f"[ep {ep:2d}/{cfg.epochs}] loss:{tr['loss']:.3f} nll:{tr['nll']:.3f} opp:{tr['opp']:.3f} "
                  f"prec:{tr['prec']:.3f} bel:{tr['belief']:.3f} conM:{tr['con_margin']:+.2f} "
                  f"| vm_nll:{vm['nll']:.4f} vm_opp:{vm['opp_ce']:.4f} vm_prec:{vm['prec_bce']:.4f} "
                  f"[ORACLE-CF4:{vm['cf_nll4']:.4f}] | rank:{tr['eff_rank']:.1f} {gd_s} | taus={taus_now} | {el:.1f}s")
        hist.append(dict(ep=ep, elapsed_s=round(el, 2), **{k: v for k, v in tr.items() if k != "grad_diag"},
                         grad_diag=tr.get("grad_diag", {}), vm_nll=vm["nll"], vm_opp=vm["opp_ce"],
                         vm_prec=vm["prec_bce"], vm_bel=vm["bel_ce"], oracle_vm_cf4=vm["cf_nll4"]))
        if v_score < best_sc:
            best_sc, best_ep, bad = v_score, ep, 0
            best_w = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"[stage1-v3.5] early stop on VAL_MODEL at ep {ep} (best ep {best_ep})")
                break

    if best_w is not None:
        model.load_state_dict(best_w)
    store = new_belief_store_v35(D, cfg)
    stream_world_beliefs_v35(model, D, cfg, dev, 0, D.cuts[3], state=None, store=store, eval_cutoff=D.cuts[3])
    cal_info = compute_causal_ood_and_conformal(D, store, cfg)

    (out_dir / "leakage_audit_report.json").write_text(json.dumps(D.leakage_report, indent=2))
    (out_dir / "phoenix_v3_5_config.json").write_text(json.dumps(asdict(cfg), indent=2))
    torch.save(dict(
        state_dict=model.state_dict(), cfg=asdict(cfg), assets=D.assets, cuts=D.cuts,
        scale=D.scale, feat_mean=D.feat_mean, feat_std=D.feat_std,
        vocab=D.ev.vocab, history=hist, conformal_mult=store["conformal_mult"], n_params=n_params,
    ), out_dir / "world_model_v3_5.pt")
    np.savez_compressed(out_dir / "world_beliefs_v3_5.npz", **store)
    diag = print_world_diagnostics_v35(D, store, model, dev, cfg, verbose=verbose)
    diag["n_params"] = n_params
    diag["best_ep"] = best_ep
    diag["avg_epoch_sec"] = round(float(np.mean([h["elapsed_s"] for h in hist])), 2) if hist else 0.0
    diag["conformal"] = cal_info
    (out_dir / "stage1_diagnostics_v3_5.json").write_text(json.dumps(diag, indent=2, default=str))
    return model, store, diag


@torch.no_grad()
def print_world_diagnostics_v35(
    D: DataV35, B: dict, model: Optional[PhoenixWorldModelV35],
    dev: torch.device, cfg: CfgV35, verbose: bool = True,
) -> dict:
    s0, s1 = D.cuts[2], D.cuts[3]
    mu = B["mu"][s0:s1].astype(np.float32)
    sc = np.maximum(B["sc"][s0:s1].astype(np.float32), 1e-5)
    nu = np.maximum(B["nu"][s0:s1].astype(np.float32), 2.2)
    y = D.y[s0:s1]
    valid = (D.end[s0:s1] >= 0) & (D.end[s0:s1] < s1)
    m4 = valid[:, :, H_4H]
    diag: Dict[str, object] = {}

    if verbose:
        print("\n" + "=" * 102)
        print("  STAGE 1 WORLD MODEL v3.5 — UNSEEN OOS DISCOVERY, UNCERTAINTY & BELIEF REVISION DIAGNOSTICS")
        print("=" * 102)
        print("  [1. Multi-Horizon Probabilistic Calibration & Distribution-Shift Coverage]")

    cal_h = {}
    u_ood_te = B["u_ood"][s0:s1].astype(np.float32)
    ood_hi_thr = float(np.quantile(u_ood_te, 0.80))
    for hi, hname in enumerate(H_NAMES):
        m = valid[:, :, hi]
        if m.sum() > 30:
            hit = float(((mu[:, :, hi] * y[:, :, hi]) > 0)[m].mean() * 100.0)
            q90 = student_t_ppf(0.90, nu[:, :, hi][m])
            in80 = (np.abs(y[:, :, hi][m] - mu[:, :, hi][m]) <= q90 * sc[:, :, hi][m])
            cov80 = float(in80.mean() * 100.0)
            # Calibration under distribution shift (top-20% OOD vs normal)
            hi_m = u_ood_te[:, :][m] >= ood_hi_thr
            cov80_ood = float(in80[hi_m].mean() * 100.0) if hi_m.sum() > 10 else cov80
            cov80_norm = float(in80[~hi_m].mean() * 100.0) if (~hi_m).sum() > 10 else cov80
            nll_h = float(student_t_nll(
                torch.from_numpy((y[:, :, hi][m] / D.scale[None, :, hi].repeat(len(y), axis=0)[m]).astype(np.float32)),
                torch.from_numpy((mu[:, :, hi][m] / D.scale[None, :, hi].repeat(len(y), axis=0)[m]).astype(np.float32)),
                torch.from_numpy((sc[:, :, hi][m] / D.scale[None, :, hi].repeat(len(y), axis=0)[m]).astype(np.float32)),
                torch.from_numpy(nu[:, :, hi][m].astype(np.float32)),
            ).mean().item())
            cal_h[hname] = dict(hit=round(hit, 2), cov80=round(cov80, 2), cov80_norm=round(cov80_norm, 2),
                                cov80_ood=round(cov80_ood, 2), nll=round(nll_h, 4), n=int(m.sum()))
            if verbose:
                print(f"    {hname:4s}  hit={hit:5.2f}% | NLL={nll_h:.4f} | 80% PI={cov80:5.1f}% "
                      f"(Normal={cov80_norm:5.1f}%, HighOOD={cov80_ood:5.1f}%) | n={int(m.sum()):,}")
    diag["calibration"] = cal_h

    # 2. 5-Component Uncertainty Audit vs Realized Error & Spread Expansion
    unc_diag = {}
    if m4.sum() > 50:
        abs_err4 = np.abs(y[:, :, H_4H] - mu[:, :, H_4H]) / np.maximum(D.scale[None, :, H_4H], 1e-5)
        sd_a4 = B["sd_alea"][s0:s1, :, H_4H].astype(np.float32) / np.maximum(D.scale[None, :, H_4H], 1e-5)
        sd_e4 = B["sd_epis"][s0:s1, :, H_4H].astype(np.float32) / np.maximum(D.scale[None, :, H_4H], 1e-5)
        u_reg_4 = np.broadcast_to(B["u_reg"][s0:s1, None].astype(np.float32), m4.shape)
        cft_4 = B["cf_tail"][s0:s1].astype(np.float32)
        def _corr_safe(a_v, b_v):
            if len(a_v) < 10 or np.std(a_v) < 1e-8 or np.std(b_v) < 1e-8:
                return 0.0
            return round(float(np.corrcoef(a_v, b_v)[0, 1]), 3)
        unc_diag["r_alea_vs_err4"] = _corr_safe(sd_a4[m4], abs_err4[m4])
        unc_diag["r_epis_vs_err4"] = _corr_safe(sd_e4[m4], abs_err4[m4])
        unc_diag["r_reg_vs_err4"] = _corr_safe(u_reg_4[m4], abs_err4[m4])
        unc_diag["r_ood_vs_err4"] = _corr_safe(u_ood_te[m4], abs_err4[m4])
        unc_diag["r_cftail_vs_err4"] = _corr_safe(cft_4[m4], abs_err4[m4])
        m_ex = (D.exec_unc_end[s0:s1] >= 0) & (D.exec_unc_end[s0:s1] < s1)
        if m_ex.sum() > 30:
            unc_diag["r_exec_vs_spread_exp"] = _corr_safe(B["exec_unc_bps"][s0:s1].astype(np.float32)[m_ex], D.exec_unc_tgt[s0:s1][m_ex])
        if verbose:
            print(f"\n  [2. Coherent 5-Component Uncertainty vs Realized 4h |Err| & Execution Risk]")
            print(f"    Aleatoric r={unc_diag['r_alea_vs_err4']:+.3f} | Epistemic r={unc_diag['r_epis_vs_err4']:+.3f} "
                  f"| Regime r={unc_diag['r_reg_vs_err4']:+.3f} | OOD/Shift r={unc_diag['r_ood_vs_err4']:+.3f} "
                  f"| CF-Tail r={unc_diag['r_cftail_vs_err4']:+.3f} | Exec-Spread r={unc_diag.get('r_exec_vs_spread_exp', 0.0):+.3f}")
    diag["uncertainty"] = unc_diag

    # 3. Opportunity, Probabilistic Trajectory & Competing First-Passage Discovery
    opp_diag = {}
    opp_p = B["opp_prob"][s0:s1].astype(np.float32)
    opp_y = D.opp_arch[s0:s1]
    fp_p = B["fp_prob"][s0:s1].astype(np.float32)
    fp_y = D.fp_tgt[s0:s1]
    tr_p = B["traj_mu"][s0:s1].astype(np.float32)
    tr_y = D.opp_traj[s0:s1]
    if m4.sum() > 50:
        if verbose:
            print("\n  [3. 4-Archetype Opportunity, Trajectory & Competing First-Passage Discovery (Unseen OOS)]")
        for si, sname in ((0, "LONG"), (1, "SHORT")):
            pm = opp_p[:, :, si, :][m4]
            ym = opp_y[:, :, si][m4]
            auc_all = roc_auc_fast((ym == ARCH_CLEAN), pm[:, ARCH_CLEAN])
            ct_m = (ym == ARCH_CLEAN) | (ym == ARCH_TRAP)
            auc_ct = roc_auc_fast((ym[ct_m] == ARCH_CLEAN), pm[ct_m, ARCH_CLEAN] - pm[ct_m, ARCH_TRAP]) if ct_m.sum() > 20 else 0.5
            auc_fp2r = roc_auc_fast(fp_y[:, :, si, 2][m4], fp_p[:, :, si, 2][m4])
            auc_sl2r = roc_auc_fast(fp_y[:, :, si, 3][m4], fp_p[:, :, si, 3][m4])
            m_rec = m4 & D.fp_adv_mask[s0:s1, :, si]
            auc_rec = roc_auc_fast(fp_y[:, :, si, 4][m_rec], fp_p[:, :, si, 4][m_rec]) if m_rec.sum() > 20 else 0.5
            r_mfe = float(np.corrcoef(np.expm1(tr_p[:, :, si, 0][m4]), tr_y[:, :, si, 0][m4])[0, 1]) if tr_p[:, :, si, 0][m4].std() > 1e-6 else 0.0
            r_mae = float(np.corrcoef(np.expm1(tr_p[:, :, si, 1][m4]), tr_y[:, :, si, 1][m4])[0, 1]) if tr_p[:, :, si, 1][m4].std() > 1e-6 else 0.0
            br_cl, ece_cl = brier_and_ece((ym == ARCH_CLEAN), pm[:, ARCH_CLEAN])
            opp_diag[sname] = dict(
                auc_clean_all=round(auc_all, 3), auc_clean_vs_trap=round(auc_ct, 3),
                auc_fp_tp2r=round(auc_fp2r, 3), auc_fp_sl2r=round(auc_sl2r, 3), auc_recover=round(auc_rec, 3),
                r_mfe=round(r_mfe, 3), r_mae=round(r_mae, 3), brier_clean=round(br_cl, 4), ece_clean=round(ece_cl, 4),
            )
            if verbose:
                print(f"    {sname:5s} | AUC(Clean/All)={auc_all:.3f} | AUC(Clean vs Trap)={auc_ct:.3f} "
                      f"| FP-AUC(TP2R={auc_fp2r:.3f}, SL2R={auc_sl2r:.3f}, Recov={auc_rec:.3f}) "
                      f"| r(MFE)={r_mfe:+.3f} r(MAE)={r_mae:+.3f} | ECE={ece_cl:.4f}")
    diag["opportunity"] = opp_diag

    # 4. Precursor Evolution, Calibration & False-Precursor Audit (NO hardcoded monotonicity!)
    prec_diag = {}
    pc_all = B["prec_clean"].astype(np.float32)
    pt_all = B["prec_trap"].astype(np.float32)
    if verbose:
        print("\n  [4. Temporal Precursor Evolution, Trap Anticipation & Calibration (-60m -> 0m)]")
        print(f"    {'Lead':6s} | {'P(Cln)@Cln':>10s} {'P(Cln)@Trp':>10s} {'P(Trp)@Trp':>10s} | {'AUC(C/T)':>8s} {'ECE':>7s} {'Brier':>7s}")
    for li in (4, 3, 2, 1, 0):
        lead_min = PRECURSOR_LEADS_MIN[li]
        # Exact wall-clock backward lookup: bar t_src whose ts + lead_min == ts[t*]
        tgt_ts_te = D.index_ns[s0:s1]
        src_ts = tgt_ts_te - int(lead_min * 60e9)
        src_idx = np.searchsorted(D.index_ns, src_ts, side="left")
        ok_s = (src_idx >= 0) & (src_idx < D.n) & (D.index_ns[np.minimum(src_idx, D.n - 1)] == src_ts)
        if ok_s.sum() < 30:
            continue
        m_sub = m4 & ok_s[:, None]
        if m_sub.sum() < 30:
            continue
        si_ok = src_idx[ok_s]
        p_c = pc_all[si_ok, :, :, li]
        p_t = pt_all[si_ok, :, :, li]
        y_sub = opp_y[ok_s]
        m_b = np.broadcast_to(m4[ok_s, :, None], y_sub.shape)
        pc_f, pt_f, y_f = p_c[m_b], p_t[m_b], y_sub[m_b]
        mc_l, mt_l = (y_f == ARCH_CLEAN), (y_f == ARCH_TRAP)
        if mc_l.sum() >= 15 and mt_l.sum() >= 15:
            ct = mc_l | mt_l
            auc_ct = roc_auc_fast(mc_l[ct], (pc_f - 0.5 * pt_f)[ct])
            br, ece = brier_and_ece(mc_l, pc_f)
            prec_diag[PRECURSOR_NAMES[li]] = dict(
                p_clean_at_clean=round(float(pc_f[mc_l].mean()), 4),
                p_clean_at_trap=round(float(pc_f[mt_l].mean()), 4),
                p_trap_at_trap=round(float(pt_f[mt_l].mean()), 4),
                auc_ct=round(auc_ct, 3), ece=round(ece, 4), brier=round(br, 4),
            )
            if verbose:
                print(f"    -{PRECURSOR_NAMES[li]:5s} | {pc_f[mc_l].mean():10.4f} {pc_f[mt_l].mean():10.4f} "
                      f"{pt_f[mt_l].mean():10.4f} | {auc_ct:8.3f} {ece:7.4f} {br:7.4f}")
    diag["precursor"] = prec_diag

    # 5. Market Belief Revision, 5-Channel Attribution & Cross-Horizon Alignment Audit
    coh_te = B["mh_coh"][s0:s1].astype(np.float32)
    cnf_te = B["mh_conf"][s0:s1].astype(np.float32)
    shk_te = B["shock_prob"][s0:s1].astype(np.float32)
    bq_te = B["belief_q"][s0:s1].astype(np.float32)
    bkl_te = B["belief_kl"][s0:s1].astype(np.float32)
    evc_te = B["ev_contrib"][s0:s1].astype(np.float32)  # [T, A, 5, 4]
    bt_te = D.belief_tgt[s0:s1]

    bel_diag = {}
    if m4.sum() > 50:
        any_clean = (opp_y[:, :, 0] == ARCH_CLEAN) | (opp_y[:, :, 1] == ARCH_CLEAN)
        bel_acc = float((bq_te[m4].argmax(axis=-1) == bt_te[m4]).mean() * 100.0)
        # Check channel attribution magnitudes on Trap/Deterioration revisions vs Bull/Bear confirmations
        ch_abs_mean = {EVIDENCE_CH_NAMES[c]: round(float(np.abs(evc_te[m4, c, :]).mean()), 4) for c in range(N_EVIDENCE_CH)}
        # Check if cross-horizon disagreement predicts future volatility expansion!
        mc_v = D.fut_logvol_valid[s0:s1] & (D.fut_corr_end[s0:s1] >= 0)[:, None] & (D.fut_corr_end[s0:s1] < s1)[:, None]
        r_mh_vol = float(np.corrcoef(B["mh_vol_pred"][s0:s1].astype(np.float32)[mc_v], D.fut_logvol[s0:s1][mc_v])[0, 1]) if mc_v.sum() > 30 and B["mh_vol_pred"][s0:s1][mc_v].std() > 1e-6 else 0.0
        r_conf_vol = float(np.corrcoef(cnf_te[mc_v], D.fut_logvol[s0:s1][mc_v])[0, 1]) if mc_v.sum() > 30 and cnf_te[mc_v].std() > 1e-6 else 0.0
        bel_diag = dict(
            mh_coh_mean=round(float(coh_te[m4].mean()), 3),
            mh_coh_clean=round(float(coh_te[m4 & any_clean].mean()), 3) if (m4 & any_clean).any() else 0.0,
            mh_coh_other=round(float(coh_te[m4 & ~any_clean].mean()), 3) if (m4 & ~any_clean).any() else 0.0,
            mh_conf_mean=round(float(cnf_te[m4].mean()), 3),
            shock_prob_mean=round(float(shk_te[m4].mean()), 3),
            r_mh_vol_pred=round(r_mh_vol, 3),
            r_conf_vs_futvol=round(r_conf_vol, 3),
            belief_4way_acc_pct=round(bel_acc, 2),
            belief_kl_mean=round(float(bkl_te[m4].mean()), 4),
            channel_mean_abs_llr=ch_abs_mean,
        )
        if verbose:
            print("\n  [5. Aligned Cross-Horizon Reasoning & Market Belief Revision Attribution]")
            print(f"    4-Clock Coherence: mean={bel_diag['mh_coh_mean']:+.3f} (Clean={bel_diag['mh_coh_clean']:+.3f} vs Other={bel_diag['mh_coh_other']:+.3f}) "
                  f"| Conflict={bel_diag['mh_conf_mean']:.3f} | ShockProb={bel_diag['shock_prob_mean']:.3f} | r(MH->FutVol)={r_mh_vol:+.3f}")
            print(f"    Belief 4-Way Acc={bel_acc:.1f}% | Mean Revision KL={bel_diag['belief_kl_mean']:.4f} | Channel |LLR|: {ch_abs_mean}")
    diag["belief_and_mh"] = bel_diag

    # 6. Dynamic Factor Correlation MAE vs Static-TRAIN & Leave-One-Asset-Out Cross-Asset Predictability!
    fac_diag = {}
    fc_ok = (D.fut_corr_end[s0:s1] >= 0) & (D.fut_corr_end[s0:s1] < s1)
    mc_p = D.fut_corr_pair_valid[s0:s1] & fc_ok[:, None]
    if mc_p.any():
        c_pred = B["corr_pairs"][s0:s1].astype(np.float32)[mc_p]
        c_true = D.fut_corr[s0:s1][mc_p]
        c_stat = np.broadcast_to(D.static_train_corr[None, :], D.fut_corr[s0:s1].shape)[mc_p]
        mae_dyn = float(np.abs(c_pred - c_true).mean())
        mae_stat = float(np.abs(c_stat - c_true).mean())
        r_dyn = float(np.corrcoef(c_pred, c_true)[0, 1]) if c_pred.std() > 1e-6 else 0.0
        fac_diag["corr_mae_dynamic"] = round(mae_dyn, 4)
        fac_diag["corr_mae_static_train"] = round(mae_stat, 4)
        fac_diag["corr_r"] = round(r_dyn, 3)
        fac_diag["beats_static_train"] = bool(mae_dyn < mae_stat)

    # Leave-One-Asset-Out Cross-Asset Factor Predictability Test (Section 7!):
    # Infer realized factors from the OTHER A-1 assets using learned Lambda_t, predict held-out asset return!
    lam_te = B["lam"][s0:s1].astype(np.float64)
    yn4_te = D.yn[s0:s1, :, H_4H].astype(np.float64)
    m4_all = m4.all(axis=1)
    if m4_all.sum() > 30:
        lam_v = lam_te[m4_all]
        y_v = yn4_te[m4_all]
        loao_r2s = []
        eye_k = 0.25 * np.eye(cfg.n_factors)
        for held in range(D.A):
            others = [j for j in range(D.A) if j != held]
            L_o = lam_v[:, others, :]                                  # [N, A-1, K]
            y_o = y_v[:, others]                                       # [N, A-1]
            # Batch ridge solve for factors inferred strictly from OTHER A-1 assets
            gram = np.einsum("nak,nal->nkl", L_o, L_o) + eye_k[None, :, :]
            rhs = np.einsum("nak,na->nk", L_o, y_o)
            f_hat = np.linalg.solve(gram, rhs[..., None])[..., 0]      # [N, K]
            y_hat_held = np.einsum("nk,nk->n", lam_v[:, held, :], f_hat)
            r_h = float(np.corrcoef(y_hat_held, y_v[:, held])[0, 1]) if y_hat_held.std() > 1e-6 else 0.0
            loao_r2s.append(r_h)
        fac_diag["loao_cross_asset_mean_r"] = round(float(np.mean(loao_r2s)), 3)
        # Temporal loading stability (mean frame-to-frame cosine similarity of factor columns)
        if len(lam_te) > 10:
            l0, l1 = lam_te[:-1], lam_te[1:]
            num = (l0 * l1).sum(axis=1)
            den = np.sqrt((l0 ** 2).sum(axis=1) * (l1 ** 2).sum(axis=1)) + 1e-8
            fac_diag["loading_step_stability_cos"] = round(float((num / den).mean()), 4)

    if verbose:
        print("\n  [6. Dynamic Factor Stability, Correlation MAE & Leave-One-Asset-Out Cross-Asset Test]")
        if "corr_mae_dynamic" in fac_diag:
            print(f"    Future 4h Corr MAE: Dynamic={fac_diag['corr_mae_dynamic']:.4f} vs Static-TRAIN={fac_diag['corr_mae_static_train']:.4f} "
                  f"(r={fac_diag['corr_r']:+.3f}, beats_static={fac_diag['beats_static_train']})")
        if "loao_cross_asset_mean_r" in fac_diag:
            print(f"    LOAO Unseen Cross-Asset Predictability mean r={fac_diag['loao_cross_asset_mean_r']:+.3f} "
                  f"| Loading Step Stability cos={fac_diag.get('loading_step_stability_cos', 0.0):.4f}")
    diag["factors"] = fac_diag

    # 7. Explicitly labeled [ORACLE-CONDITIONED DIAGNOSTIC] Counterfactual NLL Gain
    if model is not None:
        warm_st, _ = stream_world_beliefs_v35(model, D, cfg, dev, max(0, s0 - 512), s0, state=None, eval_cutoff=s0)
        _, te_cf = stream_world_beliefs_v35(model, D, cfg, dev, s0, s1, state=warm_st, eval_cutoff=s1, eval_oracle_cf=True)
        diag["oracle_cf_diagnostic"] = dict(
            note="ORACLE-CONDITIONED DIAGNOSTIC ONLY — NOT A DEPLOYABLE PREDICTION",
            unconditional_4h_nll=round(te_cf["unc_nll4"], 4),
            oracle_conditional_4h_nll=round(te_cf["cf_nll4"], 4),
            nats_gain=round(te_cf["unc_nll4"] - te_cf["cf_nll4"], 4),
        )
        if verbose:
            print(f"  [7. ORACLE-CONDITIONED DIAGNOSTIC (Non-Deployable)] "
                  f"4h NLL: Uncond={te_cf['unc_nll4']:.4f} -> do(realized)={te_cf['cf_nll4']:.4f} "
                  f"(gain={te_cf['unc_nll4'] - te_cf['cf_nll4']:+.4f} nats)")
            print("=" * 102)
    return diag


# ============================== STAGE 2: STRICTLY CAUSAL SIGNALS & 7-ACTION POLICY ====
def causal_past_only_norm(scores: np.ndarray, span_bars: int = 288 * 20) -> np.ndarray:
    """
    Priority Zero Fix (L6): 100% strictly past-only standardization of [n, A, S] (LONG & SHORT separately).
    NEVER uses future TRAIN statistics (`tr_mu`/`tr_sd`) at early bars!
    Guarantees bit-for-bit zero future leakage at EVERY index k (including k < n_tr!).
    """
    n, A, S = scores.shape
    flat = scores.reshape(n, A * S).astype(np.float64)
    alpha_steady = 2.0 / (max(span_bars, 48) + 1.0)
    out = np.zeros_like(flat, dtype=np.float32)
    mu = np.zeros(A * S, dtype=np.float64)
    var = np.full(A * S, 0.04, dtype=np.float64)  # Constant scale prior
    for t in range(n):
        if t > 0:
            sd = np.sqrt(np.maximum(var, 1e-6))
            out[t] = np.clip((flat[t] - mu) / sd, -6.0, 6.0)
        a_e = max(alpha_steady, 1.0 / (8.0 + float(t + 1)))
        d = flat[t] - mu
        mu = mu + a_e * d
        var = (1.0 - a_e) * var + a_e * (d * d)
    return out.reshape(n, A, S).astype(np.float32)


def causal_past_only_quantile(scores: np.ndarray, span_bars: int = 288 * 20, n_pts: int = 128) -> np.ndarray:
    """
    Priority Zero Fix (L6): 100% strictly past-only empirical rolling quantile rank in [0, 1].
    Compares score[t] strictly against past bars < t ONLY (zero full-TRAIN reference!).
    """
    n, A, S = scores.shape
    flat = scores.reshape(n, A * S).astype(np.float32)
    stride = max(span_bars // max(n_pts, 1), 1)
    wins = np.zeros((n, A * S), dtype=np.float32)
    cnts = np.zeros((n, 1), dtype=np.float32)
    for k in range(1, n_pts + 1):
        lag = k * stride
        if lag >= n:
            break
        wins[lag:] += (flat[lag:] > flat[:-lag])
        cnts[lag:] += 1.0
    # Smooth conjugate Beta(2, 2) shrinkage toward 0.5 during very early warm-up (pure constant prior!)
    q_roll = (wins + 1.0) / (cnts + 2.0)
    return q_roll.reshape(n, A, S).astype(np.float32)


def compute_causal_precursor_features_v35(
    prec_clean: np.ndarray, prec_trap: np.ndarray, belief_q: np.ndarray, index_ns: np.ndarray,
) -> dict:
    """
    Strictly causal wall-clock precursor & belief-revision trajectory features (uses ONLY bars <= t!):
      - `prec_cons`: multi-lead consensus of P(Clean at t) made at t-60m..t
      - `prec_ramp`: conviction build-up P_now - 0.5*(P_15m_ago + P_30m_ago) (non-monotonic!)
      - `trap_ramp`: rising trap/deterioration risk P_trap_now - P_trap_30m_ago
      - `false_prec`: high past anticipation (30m ago) that is now deteriorating (belief shift against!)
      - `belief_rev_30m`: signed 30m shift in Bull/Bear opportunity belief [n, A, 2]
    """
    n, A = prec_clean.shape[:2]
    p0 = prec_clean[:, :, :, 0].astype(np.float32)
    t0 = prec_trap[:, :, :, 0].astype(np.float32)

    def _wall_past(arr: np.ndarray, lag_min: int) -> np.ndarray:
        if lag_min <= 0 or n <= 1:
            return arr.copy()
        tgt = index_ns - int(lag_min * 60e9)
        idx = np.searchsorted(index_ns, tgt, side="left")
        idx_c = np.clip(idx, 0, n - 1)
        ok = (idx < np.arange(n)) & (np.abs((index_ns - index_ns[idx_c]) / 60e9 - lag_min) <= 10.0)
        out = arr.copy()
        t_ok = np.flatnonzero(ok)
        if len(t_ok):
            out[t_ok] = arr[idx_c[t_ok]]
        return out

    p_5 = _wall_past(prec_clean[:, :, :, 1].astype(np.float32), 5)
    p_15 = _wall_past(prec_clean[:, :, :, 2].astype(np.float32), 15)
    p_30 = _wall_past(prec_clean[:, :, :, 3].astype(np.float32), 30)
    p_60 = _wall_past(prec_clean[:, :, :, 4].astype(np.float32), 60)
    t_30 = _wall_past(prec_trap[:, :, :, 3].astype(np.float32), 30)

    prec_cons = (0.38 * p0 + 0.24 * p_5 + 0.20 * p_15 + 0.12 * p_30 + 0.06 * p_60).astype(np.float32)
    prec_ramp = (p0 - 0.50 * (p_15 + p_30)).astype(np.float32)
    trap_ramp = (t0 - t_30).astype(np.float32)
    prec_up = (0.50 * (prec_clean[:, :, :, 1] + prec_clean[:, :, :, 2])).astype(np.float32)
    # False precursor / deterioration indicator: looked clean 30m ago, now weaker or turning into trap!
    false_prec = np.clip(np.maximum(p_30 - p0, 0.0) + np.maximum(trap_ramp, 0.0), 0.0, 1.0).astype(np.float32)

    bq = belief_q.astype(np.float32)
    bq_opp = np.stack([bq[:, :, 1], bq[:, :, 2]], axis=-1)               # [n, A, 2] = (BullOpp, BearOpp)
    bq_opp_30 = _wall_past(bq_opp, 30)
    belief_rev_30m = (bq_opp - bq_opp_30).astype(np.float32)
    return dict(
        prec_cons=prec_cons, prec_ramp=prec_ramp, trap_ramp=trap_ramp,
        prec_up=prec_up, false_prec=false_prec, belief_rev_30m=belief_rev_30m,
    )


def compute_causal_signals_v35(D: DataV35, B: dict) -> dict:
    """Strictly causal Stage 1 belief, uncertainty, trajectory, first-passage & belief-revision signals."""
    n, A = D.n, D.A
    n_tr = D.cuts[0]
    mu = B["mu"].astype(np.float32)
    sc = np.maximum(B["sc"].astype(np.float32), 1e-5)
    nu = np.maximum(B["nu"].astype(np.float32), 2.2)
    sd_alea = np.maximum(B["sd_alea"].astype(np.float32), 1e-5)
    sd_epis = np.maximum(B["sd_epis"].astype(np.float32), 0.0)
    # Coherent total std (Law of Total Variance, zero double-counting!)
    sd_tot = np.sqrt(sd_alea ** 2 + sd_epis ** 2).astype(np.float32)
    sd_cal = (sc * np.sqrt(nu / np.maximum(nu - 2.0, 0.25))).astype(np.float32)
    sd = np.maximum(sd_cal, sd_tot)

    pg4 = B["pg_4h"].astype(np.float32)
    d4 = (logit_np(pg4[:, :, 0]) - logit_np(pg4[:, :, 1])).astype(np.float32)
    snr1 = np.clip(mu[:, :, H_1H] / np.maximum(sd[:, :, H_1H], 1e-5), -5.0, 5.0).astype(np.float32)
    snr4 = np.clip(mu[:, :, H_4H] / np.maximum(sd[:, :, H_4H], 1e-5), -5.0, 5.0).astype(np.float32)
    snr24 = np.clip(mu[:, :, H_24H] / np.maximum(sd[:, :, H_24H], 1e-5), -5.0, 5.0).astype(np.float32)
    lam = B["lam"].astype(np.float32)
    fp_fac = B["fac_pred"].astype(np.float32)
    fac_drift_4h = np.einsum("tak,tk->ta", lam, fp_fac[:, :, 1]).astype(np.float32)

    # Strictly past-only standardization (even inside TRAIN!)
    def _std_past(arr: np.ndarray) -> np.ndarray:
        return causal_past_only_norm(arr[:, :, None], span_bars=288 * 20)[:, :, 0]

    z_g4 = _std_past(d4)
    z_1h = _std_past(snr1)
    z_4h = _std_past(snr4)
    z_24h = _std_past(snr24)
    z_fac4 = _std_past(fac_drift_4h)
    z_combo_4h = _std_past(0.42 * z_g4 + 0.38 * z_4h + 0.20 * z_fac4)
    z_macro_24h = _std_past(0.55 * z_24h + 0.30 * z_combo_4h + 0.15 * z_fac4)

    opp_prob = B["opp_prob"].astype(np.float32)
    p_clean = opp_prob[:, :, :, ARCH_CLEAN]
    p_early = opp_prob[:, :, :, ARCH_EARLY]
    p_good = np.clip(p_clean + p_early, 1e-4, 1.0 - 1e-4)
    p_trap = np.clip(opp_prob[:, :, :, ARCH_TRAP], 1e-4, 1.0 - 1e-4)

    traj_mu = B["traj_mu"].astype(np.float32)
    traj_std = B["traj_std"].astype(np.float32)
    mfe_hat = np.expm1(np.clip(traj_mu[:, :, :, 0], 0.0, 3.0))
    mae_hat = np.expm1(np.clip(traj_mu[:, :, :, 1], 0.0, 3.0))
    traj_rr = np.clip(mfe_hat / np.maximum(mae_hat + 0.35, 0.35), 0.0, 5.0).astype(np.float32)

    fp_prob = B["fp_prob"].astype(np.float32)                           # [n, A, 2, 5]
    dur_net_r = B["dur_net_r"].astype(np.float32)                       # [n, A, 2, 3]
    dur_pref = B["dur_pref"].astype(np.float32)                         # [n, A, 3]

    pf = compute_causal_precursor_features_v35(B["prec_clean"], B["prec_trap"], B["belief_q"], D.index_ns)
    epis_ratio_4h = np.clip(sd_epis[:, :, H_4H] / np.maximum(sd_alea[:, :, H_4H], 1e-5), 0.0, 2.0).astype(np.float32)

    return dict(
        mu=mu, sc=sc, nu=nu, sd=sd, sd_alea=sd_alea, sd_epis=sd_epis, epis_ratio_4h=epis_ratio_4h,
        z_g4=z_g4, z_1h=z_1h, z_4h=z_4h, z_24h=z_24h, z_fac4=z_fac4, z_combo_4h=z_combo_4h, z_macro_24h=z_macro_24h,
        opp_prob=opp_prob, p_clean=p_clean, p_early=p_early, p_good=p_good, p_trap=p_trap,
        traj_mu=traj_mu, traj_std=traj_std, traj_rr=traj_rr,
        fp_prob=fp_prob, dur_net_r=dur_net_r, dur_pref=dur_pref,
        prec_cons=pf["prec_cons"], prec_ramp=pf["prec_ramp"], trap_ramp=pf["trap_ramp"],
        prec_up=pf["prec_up"], false_prec=pf["false_prec"], belief_rev_30m=pf["belief_rev_30m"],
        mh_coh=B["mh_coh"].astype(np.float32), mh_conf=B["mh_conf"].astype(np.float32),
        shock_prob=B["shock_prob"].astype(np.float32),
        u_reg=B["u_reg"].astype(np.float32), u_ood=B["u_ood"].astype(np.float32),
        reliability=B["reliability"].astype(np.float32), exec_unc_bps=B["exec_unc_bps"].astype(np.float32),
        cf_tail=B["cf_tail"].astype(np.float32),
        belief_q=B["belief_q"].astype(np.float32), belief_kl=B["belief_kl"].astype(np.float32),
        ev_contrib=B["ev_contrib"].astype(np.float32), comp_mu=B["comp_mu"].astype(np.float32),
        lam=lam, idio_var=B["idio_var"].astype(np.float32),
        pi=B["pi"].astype(np.float32), p_trans=B["p_trans"].astype(np.float32),
        kl_surp=B["kl_surp"].astype(np.float32), lam_drift=B["lam_drift"].astype(np.float32),
    )


def extract_stage2_state_v35(D: DataV35, B: dict, sigs: dict, start: int, end: int):
    sl = slice(start, end)
    T_len, A = end - start, D.A
    bv = np.maximum(D.bvol[sl], 1e-5)
    rp15_z = np.clip(D.past_ret[sl, :, 0] / (bv * math.sqrt(3.0)), -5.0, 5.0)
    rp1h_z = np.clip(D.past_ret[sl, :, 1] / (bv * math.sqrt(12.0)), -5.0, 5.0)
    rp4h_z = np.clip(D.past_ret[sl, :, 2] / (bv * math.sqrt(48.0)), -5.0, 5.0)
    lvr = np.clip(np.log(np.maximum(D.vol_ratio[sl], 0.1)), -2.5, 2.5)
    # Effective economic cost including predicted execution uncertainty (orthogonal bps!)
    eff_cost_bps = (2.0 * D.half_cost[sl] * 1e4) + 0.5 * sigs["exec_unc_bps"][sl]
    cost_z4 = np.clip((eff_cost_bps * 1e-4) / np.maximum(sigs["sd"][sl, :, H_4H], 1e-5), 0.0, 3.0)
    pp = B["path_p"][sl].astype(np.float32) - 0.5
    u_reg_b = np.broadcast_to(sigs["u_reg"][sl, None], (T_len, A))
    p_tr = np.broadcast_to(sigs["p_trans"][sl, None], (T_len, A))
    kl_s = np.broadcast_to(sigs["kl_surp"][sl, None], (T_len, A))
    rb_s = np.broadcast_to(D.roll_bell[sl, None], (T_len, A))
    ev_s = np.broadcast_to(D.ev.active_window[sl, None].astype(np.float32), (T_len, A))
    pi_b = np.broadcast_to(sigs["pi"][sl, None, :], (T_len, A, sigs["pi"].shape[1]))
    zcomp = B["z_comp"][sl].astype(np.float32)

    opp_p = sigs["opp_prob"][sl].reshape(T_len, A, 2 * N_ARCH)          # 8
    fp_p = sigs["fp_prob"][sl].reshape(T_len, A, 10)                    # 10 (competing first-passage!)
    dur_r = sigs["dur_net_r"][sl].reshape(T_len, A, 2 * N_DUR)          # 6
    dur_p = sigs["dur_pref"][sl]                                        # 3
    bq = sigs["belief_q"][sl]                                           # 4
    # Per-channel signed net Bull-vs-Bear evidence [T, A, 5] + Trap evidence [T, A, 5]
    evc = sigs["ev_contrib"][sl]
    ev_dir_5 = evc[:, :, :, 1] - evc[:, :, :, 2]                        # 5
    ev_trap_5 = evc[:, :, :, 3]                                         # 5

    log_edge_L = np.clip(np.log(sigs["p_good"][sl, :, 0] / sigs["p_trap"][sl, :, 0]), -3.0, 3.0)
    log_edge_S = np.clip(np.log(sigs["p_good"][sl, :, 1] / sigs["p_trap"][sl, :, 1]), -3.0, 3.0)

    scalars = np.stack([
        sigs["z_1h"][sl] / 3.0, sigs["z_g4"][sl] / 3.0, sigs["z_4h"][sl] / 3.0,
        sigs["z_24h"][sl] / 3.0, sigs["z_fac4"][sl] / 3.0, sigs["z_combo_4h"][sl] / 3.0,
        pp[:, :, 1], pp[:, :, 3],
        sigs["mh_coh"][sl], sigs["mh_conf"][sl] / 2.0, sigs["shock_prob"][sl],
        log_edge_L / 2.0, log_edge_S / 2.0,
        sigs["traj_rr"][sl, :, 0] / 3.0, sigs["traj_rr"][sl, :, 1] / 3.0,
        sigs["prec_cons"][sl, :, 0], sigs["prec_cons"][sl, :, 1],
        sigs["prec_ramp"][sl, :, 0] * 4.0, sigs["prec_ramp"][sl, :, 1] * 4.0,
        sigs["false_prec"][sl, :, 0] * 3.0, sigs["false_prec"][sl, :, 1] * 3.0,
        sigs["belief_rev_30m"][sl, :, 0] * 3.0, sigs["belief_rev_30m"][sl, :, 1] * 3.0,
        sigs["belief_kl"][sl],
        sigs["epis_ratio_4h"][sl], u_reg_b, sigs["u_ood"][sl] / 2.0, sigs["reliability"][sl],
        np.log1p(sigs["exec_unc_bps"][sl]) / 2.0,
        p_tr, kl_s,
        rp15_z / 3.0, rp1h_z / 3.0, rp4h_z / 3.0,
        lvr / 2.0, cost_z4, rb_s, ev_s,
    ], axis=-1).astype(np.float32)                                      # 38 dims

    micro_b = D.micro_s2_feat[sl]                                       # 4 dims
    macro_b = np.broadcast_to(D.macro_s2_feat[sl, None, :], (T_len, A, D.macro_s2_feat.shape[1]))  # 12 dims
    S = np.concatenate([
        scalars, micro_b, macro_b, opp_p, fp_p, dur_r, dur_p, bq, ev_dir_5, ev_trap_5, pi_b, zcomp
    ], axis=-1).astype(np.float32)                                      # 117 dims
    base_good = logit_np(sigs["p_good"][sl]).astype(np.float32)
    base_trap = logit_np(sigs["p_trap"][sl]).astype(np.float32)
    return S, base_good, base_trap


class ActionPolicyV35(nn.Module):
    """
    v3.5 Non-Oracle 7-Action Counterfactual Policy (exact NumPy parity!):
      - Flat state: Abstain / Enter Long / Enter Short (+ adaptive duration utility across 1h, 4h, 24h!)
      - Active position (`manage_net` with 20-dim ActionMemory):
        Outputs 5 counterfactual Q-values: [Hold, Reduce50, Increase50, Exit, Reverse]!
    """
    def __init__(self, state_dim: int, hidden: int = 72, drop: float = 0.20):
        super().__init__()
        self.action_dim = 20
        self.entry_net = nn.Sequential(
            nn.LayerNorm(state_dim), nn.Linear(state_dim, hidden), nn.GELU(),
            nn.Dropout(drop), nn.Linear(hidden, 2 + 2 + 2 * N_DUR),
        )
        self.res_scale_g = nn.Parameter(torch.tensor(0.35))
        self.res_scale_t = nn.Parameter(torch.tensor(0.35))
        self.manage_net = nn.Sequential(
            nn.LayerNorm(state_dim + self.action_dim),
            nn.Linear(state_dim + self.action_dim, hidden), nn.GELU(),
            nn.Dropout(drop), nn.Linear(hidden, N_MANAGE_ACT),
        )

    def forward_entry(self, s: torch.Tensor, base_good: torch.Tensor, base_trap: torch.Tensor):
        raw = self.entry_net(s)
        good_logits = base_good + self.res_scale_g.clamp(-1.5, 1.5) * raw[:, :2]
        trap_logits = base_trap + self.res_scale_t.clamp(-1.5, 1.5) * raw[:, 2:4]
        dur_net_r = raw[:, 4:].view(-1, 2, N_DUR)
        return good_logits, trap_logits, dur_net_r

    def forward_manage(self, s: torch.Tensor, a_mem: torch.Tensor) -> torch.Tensor:
        return self.manage_net(torch.cat([s, a_mem], dim=-1))


class _NumpyManageStepV35:
    """Exact NumPy mirror of `ActionPolicyV35.manage_net` (verified < 1e-5 parity!)."""
    def __init__(self, policy: ActionPolicyV35):
        m = policy.manage_net
        self.ln_w = m[0].weight.detach().cpu().numpy().astype(np.float32)
        self.ln_b = m[0].bias.detach().cpu().numpy().astype(np.float32)
        self.ln_eps = float(m[0].eps)
        self.w1 = m[1].weight.detach().cpu().numpy().astype(np.float32).T
        self.b1 = m[1].bias.detach().cpu().numpy().astype(np.float32)
        self.w2 = m[4].weight.detach().cpu().numpy().astype(np.float32).T
        self.b2 = m[4].bias.detach().cpu().numpy().astype(np.float32)

    def __call__(self, sa: np.ndarray) -> np.ndarray:
        x = sa.astype(np.float32, copy=False)
        inv_d = np.float32(1.0 / x.shape[-1])
        mu = np.add.reduce(x, axis=-1, keepdims=True) * inv_d
        dx = x - mu
        var = np.add.reduce(dx * dx, axis=-1, keepdims=True) * inv_d
        x = dx / np.sqrt(var + self.ln_eps) * self.ln_w + self.ln_b
        h = x @ self.w1 + self.b1
        h = (h * ndtr(h)).astype(np.float32)
        return (h @ self.w2 + self.b2).astype(np.float32)


def _action_mem_vec_v35(
    direction: float, age_frac: float, ret_bps: float, mfe_bps: float, mae_bps: float,
    sd_bps: float, size_mult: float, z_now: float,
    p_good_side: float, p_trap_side: float, p_tp2r: float, p_sl2r: float, p_recov: float,
    q_aligned: float, q_trap: float, belief_kl: float, belief_rev: float,
    u_ood: float, reliability: float, exec_cost_z: float,
) -> tuple:
    inv_sn = 1.0 / (sd_bps if sd_bps > 5.0 else 5.0)
    dd = max(0.0, mfe_bps - ret_bps)
    return (
        float(direction), _cl(age_frac, 0.0, 1.5),
        _cl(ret_bps * inv_sn, -5.0, 5.0), _cl(mfe_bps * inv_sn, 0.0, 5.0),
        _cl(mae_bps * inv_sn, 0.0, 5.0), _cl(dd * inv_sn, 0.0, 5.0),
        1.0 if ret_bps > 0.0 else 0.0, _cl(size_mult, 0.25, 2.0),
        _cl(direction * float(z_now) * 0.33333333, -2.5, 2.5),
        float(p_good_side), float(p_trap_side),
        float(p_tp2r), float(p_sl2r), float(p_recov),
        float(q_aligned), float(q_trap), _cl(float(belief_kl), 0.0, 3.0),
        _cl(float(belief_rev) * 3.0, -2.0, 2.0),
        _cl(float(u_ood) / 2.0, 0.0, 3.0), _cl(float(exec_cost_z), 0.0, 3.0),
    )


def _compute_non_oracle_cf_values(
    direction: float, ent_exec_px: float,
    px_cur_open_next: float, hc_next: float,
    px_end_close: float, hc_end: float,
    fut_lo_hi_min_net_bps: float, fut_rev_min_net_bps: float,
    sd_ent_bps: float, dd_pen: float, fin_rem_bps: float,
) -> np.ndarray:
    """
    Strictly NON-ORACLE chronological counterfactual utility for all 5 management actions!
    Uses exact bid/ask arithmetic fill at `px_cur_open_next` and terminal `px_end_close`
    with zero peeking at future peaks (fixes v3.4 Bug B2 completely!).
      [0: Hold, 1: Reduce50, 2: Increase50, 3: Exit, 4: Reverse]
    """
    inv_sd = 1.0 / max(sd_ent_bps, 5.0)
    # Exact arithmetic net return (bps) if closed at next-bar open vs held to horizon end
    exit_now_px = px_cur_open_next * (1.0 - direction * hc_next)
    ret_exit_now = direction * (exit_now_px - ent_exec_px) / ent_exec_px * 1e4

    exit_end_px = px_end_close * (1.0 - direction * hc_end)
    ret_hold_end = direction * (exit_end_px - ent_exec_px) / ent_exec_px * 1e4 - fin_rem_bps
    add_dd_hold = max(0.0, ret_exit_now - fut_lo_hi_min_net_bps)

    # 0. Hold (1.0x held to horizon end)
    q_hold = _cl((ret_hold_end - dd_pen * add_dd_hold) * inv_sd, -4.0, 4.0)

    # 3. Exit (1.0x closed at t_cur+1 open -> zero future risk!)
    q_exit = _cl(ret_exit_now * inv_sd, -4.0, 4.0)

    # 1. Reduce 50% (realize 0.5x now, hold 0.5x to end -> half future risk!)
    ret_red = 0.5 * ret_exit_now + 0.5 * ret_hold_end
    q_reduce = _cl((ret_red - dd_pen * 0.5 * add_dd_hold) * inv_sd, -4.0, 4.0)

    # 2. Increase 50% (keep 1.0x + open fresh 0.5x at t_cur+1 open paying fresh entry cost!)
    add_ent_px = px_cur_open_next * (1.0 + direction * hc_next)
    ret_add_leg = direction * (exit_end_px - add_ent_px) / add_ent_px * 1e4 - fin_rem_bps
    ret_inc = ret_hold_end + 0.5 * ret_add_leg
    q_increase = _cl((ret_inc - dd_pen * 1.5 * add_dd_hold) * inv_sd, -4.0, 4.0)

    # 4. Reverse (close 1.0x now + open opposite 1.0x at t_cur+1 open paying exit + new entry!)
    rev_dir = -direction
    rev_ent_px = px_cur_open_next * (1.0 + rev_dir * hc_next)
    rev_exit_px = px_end_close * (1.0 - rev_dir * hc_end)
    ret_rev_leg = rev_dir * (rev_exit_px - rev_ent_px) / rev_ent_px * 1e4 - fin_rem_bps
    add_dd_rev = max(0.0, -fut_rev_min_net_bps)
    q_reverse = _cl((ret_exit_now + ret_rev_leg - dd_pen * add_dd_rev) * inv_sd, -4.0, 4.0)

    return np.array([q_hold, q_reduce, q_increase, q_exit, q_reverse], dtype=np.float32)


def harvest_stage2_v35(
    D: DataV35, B: dict, sigs: dict, S_seg: np.ndarray, bg_seg: np.ndarray, bt_seg: np.ndarray,
    t_start: int, t_end: int, cfg: CfgV35, label: str = "TRAIN",
):
    """
    Strictly chronological, observed-only, NON-ORACLE harvester for BOTH TRAIN and VAL_MODEL!
    Builds entry dataset AND 5-action counterfactual management dataset using exact next-bar Open
    fills and wall-clock observed horizons (zero p85 oracle peak, zero closed-market fills!).
    """
    t0 = time.time()
    n_seg, A = t_end - t_start, D.A
    rng = np.random.default_rng(cfg.seed + 350 + t_start)

    arch_s = D.opp_arch[t_start:t_end]
    y_good = (arch_s >= ARCH_EARLY).astype(np.float32)
    y_clean_w = np.where(arch_s == ARCH_CLEAN, 2.0, 1.0).astype(np.float32)
    y_trap = (arch_s == ARCH_TRAP).astype(np.float32)
    y_dur_r = D.dur_net_r[t_start:t_end].astype(np.float32)
    dur_ok_s = (D.dur_end[t_start:t_end] >= 0) & (D.dur_end[t_start:t_end] < t_end)

    valid_e = (D.end[t_start:t_end, :, H_4H] >= 0) & (D.end[t_start:t_end, :, H_4H] < t_end) & (D.fill_idx[t_start:t_end] >= 0)
    if t_start == 0:
        valid_e[:D.warm, :] = False
    ts_rel, as_all = np.nonzero(valid_e)
    stride = cfg.policy_train_stride if label == "TRAIN" else max(cfg.policy_train_stride, 2)
    sm = (ts_rel % max(stride, 1)) == 0
    ts_rel, as_all = ts_rel[sm], as_all[sm]
    max_s = cfg.policy_max_samples if label == "TRAIN" else min(cfg.policy_max_samples // 4, 40_000)
    if len(ts_rel) > max_s:
        pick = rng.choice(len(ts_rel), size=max_s, replace=False)
        ts_rel, as_all = ts_rel[pick], as_all[pick]

    entry_data = (
        S_seg[ts_rel, as_all], bg_seg[ts_rel, as_all], bt_seg[ts_rel, as_all],
        y_good[ts_rel, as_all], y_clean_w[ts_rel, as_all], y_trap[ts_rel, as_all],
        y_dur_r[ts_rel, as_all], dur_ok_s[ts_rel, as_all].astype(np.float32),
    )

    # Harvest strictly chronological NON-ORACLE 5-action counterfactual trajectories!
    ckpts_frac = (0.25, 0.45, 0.65, 0.80)
    n_seed = min(len(ts_rel), max(max_s // max(len(ckpts_frac), 1), 3000))
    pm = rng.choice(len(ts_rel), size=n_seed, replace=False) if len(ts_rel) > n_seed else np.arange(len(ts_rel))
    tm_rel, am = ts_rel[pm], as_all[pm]

    op_all = D.ohl[0] if D.ohl is not None else D.close
    hi_all = D.ohl[1] if D.ohl is not None else D.close
    lo_all = D.ohl[2] if D.ohl is not None else D.close
    cl_all = D.close
    hc_all = D.half_cost
    obs_all = D.obs
    ts_ns = D.index_ns

    opp_edge = (sigs["p_clean"][t_start:t_end, :, 0] - sigs["p_trap"][t_start:t_end, :, 0]) - (sigs["p_clean"][t_start:t_end, :, 1] - sigs["p_trap"][t_start:t_end, :, 1])
    dirs = np.where(rng.random(len(tm_rel)) < 0.65, np.where(opp_edge[tm_rel, am] >= 0, 1.0, -1.0),
                    np.where(rng.random(len(tm_rel)) < 0.5, 1.0, -1.0)).astype(np.float32)

    ms_l, ma_l, mq_l = [], [], []
    sd4_all = np.maximum(sigs["sd"][:, :, H_4H], 1e-5)
    z4_all = sigs["z_combo_4h"]
    pg_all, pt_all = sigs["p_good"], sigs["p_trap"]
    fp_all = sigs["fp_prob"]
    bq_all, bkl_all, brev_all = sigs["belief_q"], sigs["belief_kl"], sigs["belief_rev_30m"]
    uood_all, rel_all, exu_all = sigs["u_ood"], sigs["reliability"], sigs["exec_unc_bps"]

    for i_tr in range(len(tm_rel)):
        t_abs = t_start + int(tm_rel[i_tr])
        a = int(am[i_tr])
        t_f = int(D.fill_idx[t_abs, a])
        t_e = int(D.end[t_abs, a, H_4H])
        if t_f < 0 or t_e <= t_f + 4 or t_e >= t_end:
            continue
        d = float(dirs[i_tr])
        si = 0 if d > 0 else 1
        ent_exec = float(op_all[t_f, a]) * (1.0 + d * float(hc_all[t_f, a]))
        sd_bps = max(float(sd4_all[t_abs, a] * 1e4), 5.0)
        span_ns = max(float(ts_ns[t_e] - ts_ns[t_f]), 5.0 * 60e9)

        # Running MFE/MAE strictly over observed bars [t_f .. t_e]
        sl_path = slice(t_f, t_e + 1)
        p_hi, p_lo, p_cl, p_hc, p_ob = hi_all[sl_path, a], lo_all[sl_path, a], cl_all[sl_path, a], hc_all[sl_path, a], obs_all[sl_path, a]
        if d > 0:
            fav_p = (p_hi * (1.0 - p_hc) - ent_exec) / ent_exec * 1e4
            adv_p = (ent_exec - p_lo * (1.0 - p_hc)) / ent_exec * 1e4
            cls_p = (p_cl * (1.0 - p_hc) - ent_exec) / ent_exec * 1e4
        else:
            fav_p = (ent_exec - p_lo * (1.0 + p_hc)) / ent_exec * 1e4
            adv_p = (p_hi * (1.0 + p_hc) - ent_exec) / ent_exec * 1e4
            cls_p = (ent_exec - p_cl * (1.0 + p_hc)) / ent_exec * 1e4
        fav_p = np.where(p_ob, fav_p, -1e9)
        adv_p = np.where(p_ob, adv_p, -1e9)
        cum_mfe = np.maximum.accumulate(np.maximum(fav_p, 0.0))
        cum_mae = np.maximum.accumulate(np.maximum(adv_p, 0.0))
        L_p = t_e - t_f

        for frac in ckpts_frac:
            k_rel = int(round(frac * L_p))
            if k_rel < 2 or k_rel >= L_p - 1:
                continue
            t_cur = t_f + k_rel
            t_nxt = t_cur + 1
            if not (obs_all[t_cur, a] and obs_all[t_nxt, a]):
                continue
            if t_cur < t_start or t_cur >= t_end:
                continue
            age_f = float(ts_ns[t_cur] - ts_ns[t_f]) / span_ns
            ret_now = float(cls_p[k_rel])
            # Remaining observed worst adverse excursion after t_nxt for Hold & Reverse
            rem_ob = p_ob[k_rel + 1:]
            if not rem_ob.any():
                continue
            rem_min_hold = float(np.min(np.where(rem_ob, -adv_p[k_rel + 1:], 1e9)))
            rev_d = -d
            rev_ent = float(op_all[t_nxt, a]) * (1.0 + rev_d * float(hc_all[t_nxt, a]))
            if rev_d > 0:
                rev_adv = (p_lo[k_rel + 1:] * (1.0 - p_hc[k_rel + 1:]) - rev_ent) / rev_ent * 1e4
            else:
                rev_adv = (rev_ent - p_hi[k_rel + 1:] * (1.0 + p_hc[k_rel + 1:])) / rev_ent * 1e4
            rem_min_rev = float(np.min(np.where(rem_ob, rev_adv, 1e9)))
            # Overnight rollover financing if 21:00 UTC boundary falls in [t_nxt..t_e]
            rem_days = max(0.0, (ts_ns[t_e] - ts_ns[t_nxt]) / (86400e9))
            fin_rem = cfg.rollover_financing_bps_day * rem_days

            q5 = _compute_non_oracle_cf_values(
                d, ent_exec, float(op_all[t_nxt, a]), float(hc_all[t_nxt, a]),
                float(cl_all[t_e, a]), float(hc_all[t_e, a]),
                rem_min_hold, rem_min_rev, sd_bps, cfg.policy_dd_penalty, fin_rem,
            )
            eff_cz = ((2.0 * float(hc_all[t_cur, a]) * 1e4) + 0.5 * float(exu_all[t_cur, a])) / sd_bps
            avec = _action_mem_vec_v35(
                d, age_f, ret_now, float(cum_mfe[k_rel]), float(cum_mae[k_rel]), sd_bps, 1.0,
                float(z4_all[t_cur, a]), float(pg_all[t_cur, a, si]), float(pt_all[t_cur, a, si]),
                float(fp_all[t_cur, a, si, 2]), float(fp_all[t_cur, a, si, 3]), float(fp_all[t_cur, a, si, 4]),
                float(bq_all[t_cur, a, 1 if d > 0 else 2]), float(bq_all[t_cur, a, 3]),
                float(bkl_all[t_cur, a]), float(brev_all[t_cur, a, si]),
                float(uood_all[t_cur, a]), float(rel_all[t_cur, a]), eff_cz,
            )
            ms_l.append(S_seg[t_cur - t_start, a])
            ma_l.append(np.asarray(avec, dtype=np.float32))
            mq_l.append(q5)

    if ms_l:
        m_s, m_a, m_q = np.stack(ms_l), np.stack(ma_l), np.stack(mq_l)
    else:
        m_s = np.zeros((1, S_seg.shape[-1]), np.float32)
        m_a = np.zeros((1, 20), np.float32)
        m_q = np.zeros((1, N_MANAGE_ACT), np.float32)
    print(f"[stage2:{label}] non-oracle trajectories harvested in {time.time()-t0:.2f}s (entry={len(ts_rel):,}, manage={len(m_s):,})")
    return entry_data, (m_s, m_a, m_q)


def train_policy_v35(
    entry_tr, manage_tr, entry_vm, manage_vm, cfg: CfgV35, dev: torch.device,
    label: str, policy: Optional[ActionPolicyV35] = None, epochs: Optional[int] = None,
):
    """Trains ActionPolicyV35 and early-stops on BOTH entry AND manage validation loss on VAL_MODEL!"""
    e_s, e_bg, e_bt, e_yg, e_yw, e_yt, e_ydr, e_ydm = entry_tr
    m_s, m_a, m_q = manage_tr
    vs, vbg, vbt, vyg, _, vyt, vydr, vydm = (torch.from_numpy(x).to(dev) for x in entry_vm)
    vms, vma, vmq = (torch.from_numpy(x).to(dev) for x in manage_vm)

    if policy is None:
        policy = ActionPolicyV35(e_s.shape[1], cfg.policy_hidden, cfg.policy_dropout).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.policy_lr, weight_decay=cfg.policy_wd)
    bs, n_ep = cfg.policy_batch, epochs or cfg.policy_epochs
    best_loss, best_w = float("inf"), None
    rng = np.random.default_rng(cfg.seed + len(m_s))

    for _ in range(n_ep):
        policy.train()
        pe, pm = rng.permutation(len(e_s)), rng.permutation(len(m_s))
        for step in range(max(len(e_s) // bs, 1)):
            ie = pe[step * bs:(step + 1) * bs]
            jm = (step * bs) % max(len(m_s), 1)
            im = pm[jm:jm + bs]
            if len(im) < 16:
                im = pm[:min(bs, len(m_s))]
            opt.zero_grad(set_to_none=True)
            gl, tl, drp = policy.forward_entry(
                torch.from_numpy(e_s[ie]).to(dev),
                torch.from_numpy(e_bg[ie]).to(dev),
                torch.from_numpy(e_bt[ie]).to(dev),
            )
            l_g = (F.binary_cross_entropy_with_logits(gl, torch.from_numpy(e_yg[ie]).to(dev), reduction="none")
                   * torch.from_numpy(e_yw[ie]).to(dev)).mean()
            l_t = F.binary_cross_entropy_with_logits(tl, torch.from_numpy(e_yt[ie]).to(dev))
            dm = torch.from_numpy(e_ydm[ie]).to(dev).unsqueeze(1).expand_as(drp)
            l_r = (F.smooth_l1_loss(drp, torch.from_numpy(e_ydr[ie]).to(dev), reduction="none") * dm).sum() / dm.sum().clamp(min=1.0)
            mq = policy.forward_manage(torch.from_numpy(m_s[im]).to(dev), torch.from_numpy(m_a[im]).to(dev))
            l_m = F.smooth_l1_loss(mq, torch.from_numpy(m_q[im]).to(dev))
            (l_g + l_t + 0.35 * l_r + 0.85 * l_m).backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

        policy.eval()
        with torch.no_grad():
            gl_v, tl_v, drp_v = policy.forward_entry(vs, vbg, vbt)
            dm_v = vydm.unsqueeze(1).expand_as(drp_v)
            vl_e = (F.binary_cross_entropy_with_logits(gl_v, vyg) + F.binary_cross_entropy_with_logits(tl_v, vyt)
                    + 0.35 * (F.smooth_l1_loss(drp_v, vydr, reduction="none") * dm_v).sum() / dm_v.sum().clamp(min=1.0))
            vl_m = F.smooth_l1_loss(policy.forward_manage(vms, vma), vmq)
            vloss = float((vl_e + 0.85 * vl_m).item())
        if vloss < best_loss:
            best_loss = vloss
            best_w = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    if best_w is not None:
        policy.load_state_dict(best_w)
    policy.eval()
    print(f"[stage2:{label}] best VAL_MODEL joint(entry+manage) loss = {best_loss:.4f} "
          f"(res_g={policy.res_scale_g.item():+.3f}, res_t={policy.res_scale_t.item():+.3f})")
    return policy


@torch.no_grad()
def precompute_policy_outputs_v35(policy: ActionPolicyV35, S_seg: np.ndarray, bg_seg: np.ndarray,
                                  bt_seg: np.ndarray, dev: torch.device):
    T_len, A, ds = S_seg.shape
    pg = np.zeros((T_len, A, 2), np.float32)
    pt = np.zeros((T_len, A, 2), np.float32)
    dr = np.zeros((T_len, A, 2, N_DUR), np.float32)
    policy.eval()
    for i in range(0, T_len, 2048):
        j = min(i + 2048, T_len)
        gl, tl, dp = policy.forward_entry(
            torch.from_numpy(S_seg[i:j].reshape(-1, ds)).to(dev),
            torch.from_numpy(bg_seg[i:j].reshape(-1, 2)).to(dev),
            torch.from_numpy(bt_seg[i:j].reshape(-1, 2)).to(dev),
        )
        pg[i:j] = torch.sigmoid(gl).cpu().numpy().reshape(j - i, A, 2)
        pt[i:j] = torch.sigmoid(tl).cpu().numpy().reshape(j - i, A, 2)
        dr[i:j] = dp.cpu().numpy().reshape(j - i, A, 2, N_DUR)
    return pg, pt, dr


# ============================== INDEPENDENTLY AUDITED PORTFOLIO SIMULATOR =============
def simulate_v35(
    D: DataV35, B: dict, sigs: dict, start: int, end: int, cfg: CfgV35,
    entry_dir: np.ndarray, entry_score: np.ndarray,
    exit_mode: str = "fixed",           # "fixed" | "sym_vol" | "policy_7act"
    manage_step: Optional[_NumpyManageStepV35] = None,
    S_seg: Optional[np.ndarray] = None,
    action_margin: float = 0.08,
    stress_mode: str = "baseline",      # "baseline" | "spread_2x" | "delay_1bar" | "delay_2bar" | "delay_3bar" | "rollover_crunch" | "shock_partial"
    allowed_idx: Optional[List[int]] = None,
    collect_dagger: bool = False,
    horizon_idx: int = H_4H,
    target_hold_min: Optional[float] = None,
    adaptive_dur_idx: Optional[np.ndarray] = None,   # Optional [T, A] in {0:1h, 1:4h, 2:24h}
):
    """
    Independently Audited Zero-Blocking Portfolio Simulator (Fixes Bugs L5 & B6!):
      1. Explicit Pending Order Queue: orders placed at signal bar `t` execute at `t_exec >= t + fill_delay`
         on the FIRST OBSERVED BAR `obs[t_exec, a] == True` at exact `Open[t_exec]` +/- half_cost!
         Zero pre-fill lookahead, zero MTM before fill, zero execution on closed markets!
      2. Exact Bid/Ask Arithmetic Fill & Unit Accounting (`units = notional / ent_exec_px`),
         single-count spread + slippage, plus explicit overnight 21:00 UTC rollover/swap financing
         (with 3x Wednesday swap) and partial fills under `shock_partial`!
      3. Full 7-Action Support: Abstain / Enter / Hold / Reduce(50%) / Increase(50%) / Exit / Reverse!
      4. Mark-to-Market Equity accounts for live liquidation exit cost; tracks realized PnL,
         unrealized PnL, financing paid, execution costs, peak leverage, exposure & correlation!
    """
    T_len, A = end - start, D.A
    default_hold_min = target_hold_min if target_hold_min is not None else (
        cfg.hold_24h_min if horizon_idx == H_24H else (cfg.hold_1h_min if horizon_idx == H_1H else cfg.hold_4h_min)
    )
    allowed = set(allowed_idx if allowed_idx is not None else D.all_idx)
    close_s = D.close[start:end]
    open_s = D.ohl[0][start:end] if D.ohl is not None else close_s
    high_s = D.ohl[1][start:end] if D.ohl is not None else close_s
    low_s = D.ohl[2][start:end] if D.ohl is not None else close_s
    has_ohl = D.ohl is not None
    obs_s = D.obs[start:end]
    idx_s = D.index[start:end]
    ts_s = D.index_ns[start:end]
    hr_s = D.utc_hour[start:end]
    dow_s = D.dow[start:end]

    hc_s = D.half_cost[start:end].copy()
    fin_bps_day = cfg.rollover_financing_bps_day
    if stress_mode == "spread_2x":
        hc_s *= 2.0
    elif stress_mode == "rollover_crunch":
        hc_s[(hr_s >= 20) & (hr_s <= 22)] *= 2.0
        fin_bps_day *= 2.0
    fill_delay = 1
    if stress_mode == "delay_1bar":
        fill_delay = 2
    elif stress_mode == "delay_2bar":
        fill_delay = 3
    elif stress_mode == "delay_3bar":
        fill_delay = 4
    rng_stress = np.random.default_rng(cfg.seed + 777)

    sd_h_s = np.maximum(sigs["sd"][start:end, :, horizon_idx], 1e-5)
    mu_h_s = sigs["mu"][start:end, :, horizon_idx]
    bvol_s = D.bvol[start:end]
    vr_s = D.vol_ratio[start:end]
    u_ood_s = sigs["u_ood"][start:end]
    rel_s = sigs["reliability"][start:end]
    exu_s = sigs["exec_unc_bps"][start:end]
    lam_s = sigs["lam"][start:end]
    ivar_s = sigs["idio_var"][start:end]
    z_ref_s = sigs["z_macro_24h"][start:end] if horizon_idx == H_24H else sigs["z_combo_4h"][start:end]
    pg_s, pt_s = sigs["p_good"][start:end], sigs["p_trap"][start:end]
    fp_s = sigs["fp_prob"][start:end]
    bq_s, bkl_s, brev_s = sigs["belief_q"][start:end], sigs["belief_kl"][start:end], sigs["belief_rev_30m"][start:end]
    arch_s = D.opp_arch[start:end]
    dom_reg_s = np.argmax(sigs["pi"][start:end], axis=1)
    ev_s = D.ev.active_window[start:end]
    pr_ramp_s = sigs["prec_ramp"][start:end]

    allowed_mask = np.zeros(A, dtype=bool)
    allowed_mask[list(allowed)] = True
    row_has_entry = ((entry_dir != 0) & allowed_mask[None, :]).any(axis=1)

    cash = cfg.initial_cash
    eq = np.empty(T_len, dtype=np.float64)
    unrl_arr = np.zeros(T_len, dtype=np.float64)
    real_arr = np.zeros(T_len, dtype=np.float64)
    lev_arr = np.zeros(T_len, dtype=np.float64)
    positions: Dict[int, dict] = {}
    pending_orders: Dict[int, dict] = {}           # Explicit pending order queue (fixes L5!)
    trades = []
    dag_s, dag_a, dag_q = [], [], []
    conc_counts, port_corrs = [], []
    action_counts = {nm: 0 for nm in MANAGE_ACTION_NAMES}
    total_fin_paid = 0.0
    total_exec_cost_usd = 0.0
    sd_dim = S_seg.shape[-1] if S_seg is not None else 0
    sa_buf = np.empty((A, sd_dim + 20), dtype=np.float32) if S_seg is not None else None

    def _close_pos_fill(a: int, pos: dict, t_bar: int, raw_px: float, reason: str, frac: float = 1.0):
        nonlocal cash, total_fin_paid, total_exec_cost_usd
        extra_slip = (0.5 * hc_s[t_bar, a]) if (stress_mode == "shock_partial" and len(positions) >= 2 and vr_s[t_bar, a] > 1.8) else 0.0
        exit_hc = float(hc_s[t_bar, a]) + float(extra_slip)
        d = pos["dir"]
        exit_exec = raw_px * (1.0 - d * exit_hc)
        close_units = pos["units"] * frac
        close_notional = pos["notional"] * frac
        gross_pnl = d * close_units * (exit_exec - pos["ent_exec"])
        fin_alloc = pos["fin_acc"] * frac
        net_pnl = gross_pnl - fin_alloc
        cash += net_pnl
        total_fin_paid += fin_alloc
        # Track approximate round-trip execution cost in USD & bps
        rt_bps = (pos["ent_hc"] + exit_hc) * 1e4 + (fin_alloc / max(close_notional, 1.0) * 1e4)
        total_exec_cost_usd += close_notional * (pos["ent_hc"] + exit_hc)
        ret_bps = (net_pnl / max(close_notional, 1.0)) * 1e4
        trades.append(dict(
            asset=D.assets[a], dir=int(d),
            entry_time=pos["ent_time"], exit_time=idx_s[t_bar],
            hold_min=float((ts_s[t_bar] - pos["ent_ts"]) / 60e9),
            bars=int(t_bar - pos["ent_t"]), reason=reason, frac=float(frac),
            notional=float(close_notional), net_pnl=float(net_pnl), ret_bps=float(ret_bps),
            rt_cost_bps=float(rt_bps), fin_usd=float(fin_alloc),
            regime=int(pos["regime"]), is_event=bool(pos["is_event"]),
            vol_ratio=float(pos["vol_ratio"]), corr_damp=float(pos["corr_damp"]),
            true_arch=int(pos["true_arch"]), prec_ramp=float(pos["prec_ramp"]),
            u_ood=float(pos["u_ood"]),
        ))
        if frac >= 0.999:
            positions.pop(a, None)
        else:
            pos["units"] *= (1.0 - frac)
            pos["notional"] *= (1.0 - frac)
            pos["fin_acc"] *= (1.0 - frac)
            pos["size_mult"] *= (1.0 - frac)

    for t in range(T_len):
        # 1. Execute mature pending orders strictly at bar `t` OPEN if asset is OBSERVED!
        if pending_orders:
            for a in list(pending_orders.keys()):
                ord_o = pending_orders[a]
                if t < ord_o["exec_after"]:
                    continue
                if not obs_s[t, a]:
                    # Cancel stale entry orders waiting > 15m; keep exit orders pending until reopen!
                    if ord_o["kind"] == "ENTER" and (ts_s[t] - ord_o["sig_ts"]) > int(15 * 60e9):
                        pending_orders.pop(a, None)
                    continue
                pending_orders.pop(a, None)
                px_o = float(open_s[t, a])
                if ord_o["kind"] == "EXIT" and a in positions:
                    _close_pos_fill(a, positions[a], t, px_o, ord_o["reason"], frac=1.0)
                elif ord_o["kind"] == "REDUCE" and a in positions:
                    _close_pos_fill(a, positions[a], t, px_o, "POLICY_REDUCE", frac=0.5)
                elif ord_o["kind"] == "INCREASE" and a in positions:
                    pos = positions[a]
                    add_not = min(pos["notional"] * 0.5, ord_o["max_add_not"])
                    if add_not >= cfg.min_notional * 0.5 and pos["size_mult"] < 1.55:
                        d = pos["dir"]
                        ehc = float(hc_s[t, a])
                        e_px = px_o * (1.0 + d * ehc)
                        add_u = add_not / e_px
                        tot_u = pos["units"] + add_u
                        pos["ent_exec"] = (pos["units"] * pos["ent_exec"] + add_u * e_px) / tot_u
                        pos["ent_hc"] = (pos["notional"] * pos["ent_hc"] + add_not * ehc) / (pos["notional"] + add_not)
                        pos["units"] = tot_u
                        pos["notional"] += add_not
                        pos["size_mult"] += 0.5
                elif ord_o["kind"] == "REVERSE" and a in positions:
                    old_d = positions[a]["dir"]
                    _close_pos_fill(a, positions[a], t, px_o, "POLICY_REVERSE", frac=1.0)
                    new_d = -old_d
                    ehc = float(hc_s[t, a])
                    e_px = px_o * (1.0 + new_d * ehc)
                    not_r = ord_o["notional"]
                    if not_r >= cfg.min_notional:
                        positions[a] = dict(
                            dir=float(new_d), notional=float(not_r), units=float(not_r / e_px),
                            ent_t=t, ent_ts=int(ts_s[t]), ent_time=idx_s[t],
                            ent_exec=float(e_px), ent_mid=float(px_o), ent_hc=float(ehc),
                            sd_bps=float(ord_o["sd_bps"]), sym_barrier=float(ord_o["sym_barrier"]),
                            target_hold_min=float(ord_o["target_hold_min"]),
                            mfe_bps=0.0, mae_bps=0.0, fin_acc=0.0, size_mult=1.0,
                            regime=int(ord_o["regime"]), is_event=bool(ord_o["is_event"]),
                            vol_ratio=float(ord_o["vol_ratio"]), corr_damp=float(ord_o["corr_damp"]),
                            true_arch=int(ord_o["true_arch"]), prec_ramp=float(ord_o["prec_ramp"]),
                            u_ood=float(ord_o["u_ood"]),
                        )
                elif ord_o["kind"] == "ENTER" and a not in positions:
                    if stress_mode == "shock_partial" and vr_s[t, a] > 1.8:
                        u_r = rng_stress.random()
                        if u_r < 0.25:
                            continue
                        fill_f = cfg.partial_fill_frac if u_r < 0.55 else 1.0
                    else:
                        fill_f = 1.0
                    not_f = ord_o["notional"] * fill_f
                    if not_f < cfg.min_notional * 0.5:
                        continue
                    d = float(ord_o["dir"])
                    ehc = float(hc_s[t, a])
                    e_px = px_o * (1.0 + d * ehc)
                    positions[a] = dict(
                        dir=d, notional=float(not_f), units=float(not_f / e_px),
                        ent_t=t, ent_ts=int(ts_s[t]), ent_time=idx_s[t],
                        ent_exec=float(e_px), ent_mid=float(px_o), ent_hc=float(ehc),
                        sd_bps=float(ord_o["sd_bps"]), sym_barrier=float(ord_o["sym_barrier"]),
                        target_hold_min=float(ord_o["target_hold_min"]),
                        mfe_bps=0.0, mae_bps=0.0, fin_acc=0.0, size_mult=float(fill_f),
                        regime=int(ord_o["regime"]), is_event=bool(ord_o["is_event"]),
                        vol_ratio=float(ord_o["vol_ratio"]), corr_damp=float(ord_o["corr_damp"]),
                        true_arch=int(ord_o["true_arch"]), prec_ramp=float(ord_o["prec_ramp"]),
                        u_ood=float(ord_o["u_ood"]),
                    )

        if not positions and not row_has_entry[t] and not pending_orders:
            eq[t] = cash
            real_arr[t] = cash - cfg.initial_cash
            continue

        # 2. Accrue overnight 21:00 UTC rollover financing on open positions
        if positions and t > 0:
            prev_day_roll = (ts_s[t - 1] - int(21 * 3600e9)) // int(86400e9)
            cur_day_roll = (ts_s[t] - int(21 * 3600e9)) // int(86400e9)
            if cur_day_roll > prev_day_roll:
                n_rolls = int(cur_day_roll - prev_day_roll)
                mult = 3.0 if (cfg.wednesday_triple_swap and dow_s[t] == 2) else float(min(n_rolls, 3))
                for pos in positions.values():
                    pos["fin_acc"] += pos["notional"] * (fin_bps_day * 1e-4) * mult

        # 3. Update excursions & evaluate management / exit rules on OBSERVED bars ONLY!
        if positions:
            conc_counts.append(len(positions))
            pol_q = {}
            if exit_mode == "policy_7act" and manage_step is not None and S_seg is not None:
                eval_a, eval_meta = [], []
                k_ev = 0
                for a, pos in positions.items():
                    if not obs_s[t, a] or a in pending_orders:
                        continue
                    el_min = (ts_s[t] - pos["ent_ts"]) / 60e9
                    if el_min >= 0.20 * pos["target_hold_min"] and el_min < pos["target_hold_min"]:
                        d = pos["dir"]
                        ext_px = float(close_s[t, a]) * (1.0 - d * float(hc_s[t, a]))
                        ret_bps = d * (ext_px - pos["ent_exec"]) / pos["ent_exec"] * 1e4 - pos["fin_acc"] / max(pos["notional"], 1.0) * 1e4
                        si = 0 if d > 0 else 1
                        eff_cz = ((2.0 * float(hc_s[t, a]) * 1e4) + 0.5 * float(exu_s[t, a])) / max(pos["sd_bps"], 5.0)
                        avec = _action_mem_vec_v35(
                            d, el_min / max(pos["target_hold_min"], 5.0), ret_bps, pos["mfe_bps"], pos["mae_bps"],
                            pos["sd_bps"], pos["size_mult"], float(z_ref_s[t, a]),
                            float(pg_s[t, a, si]), float(pt_s[t, a, si]),
                            float(fp_s[t, a, si, 2]), float(fp_s[t, a, si, 3]), float(fp_s[t, a, si, 4]),
                            float(bq_s[t, a, 1 if d > 0 else 2]), float(bq_s[t, a, 3]),
                            float(bkl_s[t, a]), float(brev_s[t, a, si]),
                            float(u_ood_s[t, a]), float(rel_s[t, a]), eff_cz,
                        )
                        sa_buf[k_ev, :sd_dim] = S_seg[t, a]
                        sa_buf[k_ev, sd_dim:] = avec
                        eval_a.append(a)
                        if collect_dagger:
                            eval_meta.append((a, avec))
                        k_ev += 1
                if k_ev > 0:
                    q_out = manage_step(sa_buf[:k_ev])
                    for k, a in enumerate(eval_a):
                        pol_q[a] = q_out[k]
                    if collect_dagger and t + 2 < T_len:
                        for a, avec in eval_meta:
                            pos = positions[a]
                            t_end_tgt = int(np.searchsorted(ts_s, pos["ent_ts"] + int(pos["target_hold_min"] * 60e9), side="left"))
                            if t_end_tgt < T_len and t_end_tgt > t + 1 and obs_s[t + 1, a] and obs_s[t_end_tgt, a]:
                                d = pos["dir"]
                                sl_r = slice(t + 1, t_end_tgt + 1)
                                p_ob = obs_s[sl_r, a]
                                if p_ob.any():
                                    if d > 0:
                                        adv_r = (pos["ent_exec"] - low_s[sl_r, a] * (1.0 - hc_s[sl_r, a])) / pos["ent_exec"] * 1e4
                                    else:
                                        adv_r = (high_s[sl_r, a] * (1.0 + hc_s[sl_r, a]) - pos["ent_exec"]) / pos["ent_exec"] * 1e4
                                    min_h = float(np.min(np.where(p_ob, -adv_r, 1e9)))
                                    rev_d = -d
                                    rev_e = float(open_s[t + 1, a]) * (1.0 + rev_d * float(hc_s[t + 1, a]))
                                    if rev_d > 0:
                                        rev_r = (low_s[sl_r, a] * (1.0 - hc_s[sl_r, a]) - rev_e) / rev_e * 1e4
                                    else:
                                        rev_r = (rev_e - high_s[sl_r, a] * (1.0 + hc_s[sl_r, a])) / rev_e * 1e4
                                    min_rv = float(np.min(np.where(p_ob, rev_r, 1e9)))
                                    rem_d = max(0.0, (ts_s[t_end_tgt] - ts_s[t + 1]) / 86400e9)
                                    q5 = _compute_non_oracle_cf_values(
                                        d, pos["ent_exec"], float(open_s[t + 1, a]), float(hc_s[t + 1, a]),
                                        float(close_s[t_end_tgt, a]), float(hc_s[t_end_tgt, a]),
                                        min_h, min_rv, pos["sd_bps"], cfg.policy_dd_penalty, fin_bps_day * rem_d,
                                    )
                                    dag_s.append(S_seg[t, a])
                                    dag_a.append(np.asarray(avec, np.float32))
                                    dag_q.append(q5)

            for a, pos in list(positions.items()):
                if not obs_s[t, a]:
                    continue
                d = pos["dir"]
                px_c, px_h, px_l = float(close_s[t, a]), float(high_s[t, a]), float(low_s[t, a])
                if d > 0:
                    r_best = (px_h * (1.0 - float(hc_s[t, a])) - pos["ent_exec"]) / pos["ent_exec"]
                    r_worst = (px_l * (1.0 - float(hc_s[t, a])) - pos["ent_exec"]) / pos["ent_exec"]
                else:
                    r_best = (pos["ent_exec"] - px_l * (1.0 + float(hc_s[t, a]))) / pos["ent_exec"]
                    r_worst = (pos["ent_exec"] - px_h * (1.0 + float(hc_s[t, a]))) / pos["ent_exec"]
                pos["mfe_bps"] = max(pos["mfe_bps"], max(0.0, r_best * 1e4))
                pos["mae_bps"] = max(pos["mae_bps"], max(0.0, -r_worst * 1e4))

                el_min = (ts_s[t] - pos["ent_ts"]) / 60e9
                if exit_mode == "sym_vol":
                    bar_b = pos["sym_barrier"]
                    if r_worst <= -bar_b:
                        epx = pos["ent_mid"] * (1.0 - d * bar_b) if has_ohl else px_c
                        _close_pos_fill(a, pos, t, max(epx, 1e-9), "SYM_SL", frac=1.0)
                    elif r_best >= bar_b:
                        epx = pos["ent_mid"] * (1.0 + d * bar_b) if has_ohl else px_c
                        _close_pos_fill(a, pos, t, max(epx, 1e-9), "SYM_TP", frac=1.0)
                    elif el_min >= pos["target_hold_min"] and a not in pending_orders:
                        pending_orders[a] = dict(kind="EXIT", exec_after=t + 1, reason="TIME", sig_ts=int(ts_s[t]))
                elif exit_mode == "policy_7act":
                    if el_min >= pos["target_hold_min"] and a not in pending_orders:
                        pending_orders[a] = dict(kind="EXIT", exec_after=t + 1, reason="TIME", sig_ts=int(ts_s[t]))
                    elif a in pol_q and a not in pending_orders:
                        qv = pol_q[a]
                        best_act = int(np.argmax(qv))
                        adv = float(qv[best_act] - qv[ACT_HOLD])
                        if best_act == ACT_HOLD or adv <= action_margin:
                            action_counts["Hold"] += 1
                        elif best_act == ACT_EXIT:
                            action_counts["Exit"] += 1
                            pending_orders[a] = dict(kind="EXIT", exec_after=t + 1, reason="POLICY_EXIT", sig_ts=int(ts_s[t]))
                        elif best_act == ACT_REDUCE and pos["size_mult"] > 0.60:
                            action_counts["Reduce50"] += 1
                            pending_orders[a] = dict(kind="REDUCE", exec_after=t + 1, sig_ts=int(ts_s[t]))
                        elif best_act == ACT_INCREASE and pos["size_mult"] < 1.25:
                            action_counts["Increase50"] += 1
                            cur_tot_not = sum(p["notional"] for p in positions.values())
                            eq_est = cash + sum(p["dir"] * p["units"] * (close_s[t, k] * (1.0 - p["dir"] * hc_s[t, k]) - p["ent_exec"]) - p["fin_acc"] for k, p in positions.items())
                            max_add = max(0.0, eq_est * cfg.max_leverage - cur_tot_not)
                            if max_add >= cfg.min_notional * 0.5:
                                pending_orders[a] = dict(kind="INCREASE", exec_after=t + 1, max_add_not=max_add, sig_ts=int(ts_s[t]))
                        elif best_act == ACT_REVERSE and adv > action_margin * 1.5:
                            action_counts["Reverse"] += 1
                            si_rev = 1 if d > 0 else 0
                            pending_orders[a] = dict(
                                kind="REVERSE", exec_after=t + 1, sig_ts=int(ts_s[t]),
                                notional=pos["notional"], sd_bps=pos["sd_bps"], sym_barrier=pos["sym_barrier"],
                                target_hold_min=pos["target_hold_min"], regime=int(dom_reg_s[t]),
                                is_event=bool(ev_s[t]), vol_ratio=float(vr_s[t, a]), corr_damp=float(pos["corr_damp"]),
                                true_arch=int(arch_s[t, a, si_rev]), prec_ramp=float(pr_ramp_s[t, a, si_rev]),
                                u_ood=float(u_ood_s[t, a]),
                            )
                        else:
                            action_counts["Hold"] += 1
                else:
                    if el_min >= pos["target_hold_min"] and a not in pending_orders:
                        pending_orders[a] = dict(kind="EXIT", exec_after=t + 1, reason="TIME", sig_ts=int(ts_s[t]))

        # 4. Exact Mark-to-Market Equity (separating realized cash & unrealized PnL net of live exit cost!)
        unrl, cur_notional = 0.0, 0.0
        for a, pos in positions.items():
            d = pos["dir"]
            liq_px = float(close_s[t, a]) * (1.0 - d * float(hc_s[t, a]))
            unrl += d * pos["units"] * (liq_px - pos["ent_exec"]) - pos["fin_acc"]
            cur_notional += pos["notional"]
        equity = cash + unrl
        eq[t] = equity
        unrl_arr[t] = unrl
        real_arr[t] = cash - cfg.initial_cash
        lev_arr[t] = cur_notional / max(equity, 1.0)

        # 5. Queue new entry orders (ZERO peeking at t+fill_delay! Executed on first observed bar >= t+fill_delay!)
        if not row_has_entry[t] or t + fill_delay >= T_len - 1:
            continue
        cands = []
        r_dir, r_sc = entry_dir[t], entry_score[t]
        for a in allowed:
            if a in positions or a in pending_orders or r_dir[a] == 0 or not obs_s[t, a]:
                continue
            cands.append((float(r_sc[a]), a, int(r_dir[a])))
        if not cands:
            continue
        cands.sort(reverse=True)

        L_t = lam_s[t]
        cov_t = L_t @ L_t.T + np.diag(ivar_s[t])
        d_std = np.sqrt(np.maximum(np.diag(cov_t), 1e-5))
        corr_t = np.clip(cov_t / (d_std[:, None] * d_std[None, :] + 1e-6), -0.99, 0.99)

        pending_notional = sum(o.get("notional", 0.0) for o in pending_orders.values() if o["kind"] == "ENTER")
        for _, a, d in cands:
            # Coherent Non-Double-Counting Position Sizing:
            # - sd_tot already combines Aleatoric + Epistemic via Law of Total Variance!
            # - reliability damps smoothly for Regime + OOD uncertainty!
            # - exec_unc_bps enters strictly in cost space (orthogonal to return std)!
            dur_m = default_hold_min
            h_use = horizon_idx
            if adaptive_dur_idx is not None:
                di = int(adaptive_dur_idx[t, a])
                dur_m = float(OPP_DUR_MIN[di])
                h_use = OPP_DUR_IDX[di]
            hold_bars_est = max(dur_m / 5.0, 1.0)
            sd_bar = max(float(sigs["sd"][start + t, a, h_use]), float(bvol_s[t, a]) * math.sqrt(hold_bars_est), 1e-4)
            rel_mult = _cl(float(rel_s[t, a]) * 1.15, 0.35, 1.0)
            eff_cost = 2.0 * float(hc_s[t, a]) + 0.5 * float(exu_s[t, a]) * 1e-4
            liq_damp = 1.0 / (1.0 + 1.5 * eff_cost / sd_bar)

            signed_corr = 0.0
            if positions:
                w_sum, c_acc = 0.0, 0.0
                for ja, jpos in positions.items():
                    w_j = jpos["notional"] / max(equity, 1.0)
                    c_acc += w_j * (d * jpos["dir"] * float(corr_t[a, ja]))
                    w_sum += w_j
                signed_corr = c_acc / max(w_sum, 1e-4)
                port_corrs.append(signed_corr)
            corr_damp = 1.0 / (1.0 + cfg.corr_damp_strength * max(0.0, signed_corr))

            edge_exp = max(0.0, abs(float(sigs["mu"][start + t, a, h_use])) - eff_cost) / sd_bar
            edge_mult = _cl(0.80 + 0.50 * edge_exp, 0.70, 1.30)

            w = min(((cfg.vol_target_bps * 1e-4) / sd_bar) * rel_mult * liq_damp * corr_damp * edge_mult, cfg.max_asset_weight)
            avail_not = equity * cfg.max_leverage - cur_notional - pending_notional
            notional = min(equity * w, avail_not)
            if notional < cfg.min_notional:
                continue

            si = 0 if d > 0 else 1
            pending_orders[a] = dict(
                kind="ENTER", exec_after=t + fill_delay, sig_ts=int(ts_s[t]),
                dir=float(d), notional=float(notional),
                sd_bps=float(sd_bar * 1e4), sym_barrier=float(cfg.sym_tp_sl_sigma * sd_bar),
                target_hold_min=float(dur_m),
                regime=int(dom_reg_s[t]), is_event=bool(ev_s[t]),
                vol_ratio=float(vr_s[t, a]), corr_damp=float(corr_damp),
                true_arch=int(arch_s[t, a, si]), prec_ramp=float(pr_ramp_s[t, a, si]),
                u_ood=float(u_ood_s[t, a]),
            )
            pending_notional += notional

    # End-of-test liquidation strictly on last observed bar per asset!
    for a, pos in list(positions.items()):
        obs_idx = np.flatnonzero(obs_s[:, a])
        t_liq = int(obs_idx[-1]) if len(obs_idx) else T_len - 1
        _close_pos_fill(a, pos, t_liq, float(close_s[t_liq, a]), "EOD_END", frac=1.0)
    eq[-1] = cash
    unrl_arr[-1] = 0.0
    real_arr[-1] = cash - cfg.initial_cash

    eq_ser = pd.Series(eq, index=idx_s)
    cols_tr = ["asset", "dir", "entry_time", "exit_time", "hold_min", "bars", "reason", "frac", "notional",
               "net_pnl", "ret_bps", "rt_cost_bps", "fin_usd", "regime", "is_event", "vol_ratio",
               "corr_damp", "true_arch", "prec_ramp", "u_ood"]
    tr_df = pd.DataFrame(trades) if trades else pd.DataFrame(columns=cols_tr)
    port_stats = dict(
        avg_conc=float(np.mean(conc_counts)) if conc_counts else 0.0,
        avg_signed_corr=float(np.mean(port_corrs)) if port_corrs else 0.0,
        max_leverage=float(lev_arr.max()) if len(lev_arr) else 0.0,
        avg_leverage=float(lev_arr.mean()) if len(lev_arr) else 0.0,
        total_financing_usd=round(float(total_fin_paid), 2),
        total_exec_cost_usd=round(float(total_exec_cost_usd), 2),
        action_counts=action_counts,
        max_abs_unrealized=round(float(np.max(np.abs(unrl_arr))), 2) if len(unrl_arr) else 0.0,
    )
    dag_out = (np.stack(dag_s), np.stack(dag_a), np.stack(dag_q)) if (collect_dagger and dag_s) else None
    return eq_ser, tr_df, port_stats, dag_out


# ============================== ENTRY BUILDERS, METRICS & BOOTSTRAP CIs ===============
def make_z_entries(sigs: dict, z_key: str, start: int, end: int, thr: float):
    z = sigs[z_key][start:end]
    ed = np.where(z >= thr, 1, np.where(z <= -thr, -1, 0)).astype(np.int8)
    return ed, np.abs(z).astype(np.float32)


def make_abstain_entries(util_ls: np.ndarray, thr: float, confirm_mask_ls: Optional[np.ndarray] = None):
    ul, us = util_ls[:, :, 0], util_ls[:, :, 1]
    lo = (ul >= thr) & (ul > us)
    so = (us >= thr) & (us > ul)
    if confirm_mask_ls is not None:
        lo = lo & confirm_mask_ls[:, :, 0]
        so = so & confirm_mask_ls[:, :, 1]
    ed = np.where(lo, 1, np.where(so, -1, 0)).astype(np.int8)
    sc = np.where(lo, ul, np.where(so, us, 0.0)).astype(np.float32)
    return ed, sc


def deflated_sharpe_prob(sr_daily: float, n: int, skew: float, kurt: float, n_trials: int) -> float:
    if n < 5 or not np.isfinite(sr_daily):
        return 0.0
    euler = 0.5772156649
    nt = max(int(n_trials), 2)
    sr0 = math.sqrt(1.0 / max(n - 1, 1)) * (
        (1.0 - euler) * norm_ppf(1.0 - 1.0 / nt) + euler * norm_ppf(1.0 - 1.0 / (nt * math.e))
    )
    denom = math.sqrt(max(1.0 - skew * sr_daily + 0.25 * (kurt - 1.0) * (sr_daily ** 2), 1e-6))
    return float(ndtr((sr_daily - sr0) * math.sqrt(max(n - 1, 1)) / denom))


def block_bootstrap_ci(daily_rets: np.ndarray, n_iters: int = 400, block_len: int = 5, seed: int = 42) -> dict:
    """Stationary/moving block-bootstrap 95% confidence intervals for Sharpe & Net Return %."""
    r = np.asarray(daily_rets, dtype=np.float64)
    m = len(r)
    if m < 6 or np.std(r) < 1e-12:
        return dict(sr_lo=0.0, sr_hi=0.0, net_lo=0.0, net_hi=0.0)
    rng = np.random.default_rng(seed)
    bl = min(block_len, max(m // 3, 1))
    n_blk = int(math.ceil(m / bl))
    srs = np.empty(n_iters, dtype=np.float64)
    nets = np.empty(n_iters, dtype=np.float64)
    max_s = max(m - bl + 1, 1)
    for b in range(n_iters):
        starts = rng.integers(0, max_s, size=n_blk)
        idx = np.concatenate([np.arange(s, s + bl) for s in starts])[:m]
        rb = r[idx]
        sd = float(np.std(rb))
        srs[b] = (float(np.mean(rb)) / sd * math.sqrt(252.0)) if sd > 1e-12 else 0.0
        nets[b] = (float(np.prod(1.0 + rb)) - 1.0) * 100.0
    return dict(
        sr_lo=round(float(np.quantile(srs, 0.025)), 2),
        sr_hi=round(float(np.quantile(srs, 0.975)), 2),
        net_lo=round(float(np.quantile(nets, 0.025)), 2),
        net_hi=round(float(np.quantile(nets, 0.975)), 2),
    )


def perf_metrics_v35(eq: pd.Series, trades: pd.DataFrame, init: float, n_trials: int,
                     port_stats: Optional[dict] = None, boot_iters: int = 200) -> dict:
    net_pct = (float(eq.iloc[-1]) / init - 1.0) * 100.0
    daily = eq.resample("1D").last().dropna().pct_change().dropna()
    if len(daily) >= 3 and daily.std() > 1e-12:
        sr_d = float(daily.mean() / daily.std())
        sharpe = sr_d * math.sqrt(252.0)
        skew = float(daily.skew()) if len(daily) > 5 else 0.0
        kurt = float(daily.kurt() + 3.0) if len(daily) > 5 else 3.0
        dsr = deflated_sharpe_prob(sr_d, len(daily), skew, kurt, n_trials)
        q01 = float(np.quantile(daily, 0.01))
        cvar99 = float(daily[daily <= q01].mean() * 100.0) if (daily <= q01).any() else 0.0
        ci = block_bootstrap_ci(daily.to_numpy(), n_iters=boot_iters) if boot_iters > 0 else {}
    else:
        sharpe, dsr, cvar99, ci = 0.0, 0.0, 0.0, dict(sr_lo=0.0, sr_hi=0.0, net_lo=0.0, net_hi=0.0)
    peak = eq.cummax()
    maxdd = float(((eq - peak) / peak).min() * 100.0)
    nt = len(trades)
    win = float((trades["net_pnl"] > 0).mean() * 100.0) if nt else 0.0
    gp = float(trades.loc[trades["net_pnl"] > 0, "net_pnl"].sum()) if nt else 0.0
    gl = float(-trades.loc[trades["net_pnl"] < 0, "net_pnl"].sum()) if nt else 0.0
    pf = (gp / gl) if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    lpct = float((trades["dir"] > 0).mean() * 100.0) if nt else 0.0
    avg_cost = float(trades["rt_cost_bps"].mean()) if nt else 0.0
    ps = port_stats or {}
    return dict(
        net=round(net_pct, 3), net_usd=round(float(eq.iloc[-1] - init), 2),
        sharpe=round(sharpe, 3), maxdd=round(maxdd, 3),
        trades=nt, win=round(win, 2), pf=round(min(pf, 99.0), 3), dsr=round(dsr, 3),
        lpct=round(lpct, 2), cvar99=round(cvar99, 3), avg_cost_bps=round(avg_cost, 2),
        avg_conc=round(ps.get("avg_conc", 0.0), 2), avg_corr=round(ps.get("avg_signed_corr", 0.0), 3),
        max_lev=round(ps.get("max_leverage", 0.0), 2), fin_usd=ps.get("total_financing_usd", 0.0),
        action_counts=ps.get("action_counts", {}), ci95=ci,
    )


def val_score_stable(m: dict, min_trades: int) -> float:
    """Risk & multi-criteria stabilized selection score (never rewards thin/lucky single-Sharpe spikes!)."""
    if m["trades"] < min_trades:
        return -1e6 + m["trades"] * 0.01
    damp = min(1.0, math.sqrt(m["trades"] / max(min_trades * 1.5, 1.0)))
    dd_pen = 0.15 * abs(min(m["maxdd"], 0.0))
    sr = m["sharpe"]
    base = (sr * damp) if sr >= 0.0 else (sr / max(damp, 0.25))
    return base - dd_pen


def evaluate_market_conditions(D: DataV35, trades: pd.DataFrame, start: int, end: int) -> dict:
    """Breaks down OOS trades by realized market condition: Bull, Bear, Sideways, High-Volatility."""
    if len(trades) == 0:
        return {}
    # Strictly evaluation-only ex-post regime labeling of equal-weight market basket
    eq_ret = D.ret[start:end].mean(axis=1)
    idx_s = D.index[start:end]
    vol_r = D.vol_ratio[start:end].mean(axis=1)
    # 5-day rolling basket return & vol
    w = min(BARS_PER_DAY * 5, max(len(eq_ret) // 4, 24))
    roll_r = pd.Series(eq_ret, index=idx_s).rolling(w, min_periods=max(w // 3, 1)).sum().to_numpy()
    roll_sd = max(float(np.std(roll_r)), 1e-5)
    hi_vol_thr = float(np.quantile(vol_r, 0.75))

    et = pd.to_datetime(trades["entry_time"], utc=True)
    pos = np.clip(idx_s.searchsorted(et), 0, len(idx_s) - 1)
    conds = []
    for p in pos:
        if vol_r[p] >= hi_vol_thr:
            conds.append("HighVol")
        elif roll_r[p] > 0.5 * roll_sd:
            conds.append("Bull")
        elif roll_r[p] < -0.5 * roll_sd:
            conds.append("Bear")
        else:
            conds.append("Sideways")
    tr_c = trades.copy()
    tr_c["market_cond"] = conds
    out = {}
    for cond, g in tr_c.groupby("market_cond"):
        out[cond] = dict(
            trades=int(len(g)), win=round(float((g["net_pnl"] > 0).mean() * 100.0), 1),
            net_usd=round(float(g["net_pnl"].sum()), 2), avg_bps=round(float(g["ret_bps"].mean()), 2),
        )
    return out


def export_belief_revision_examples(D: DataV35, B: dict, start: int, end: int, n_examples: int = 5) -> List[dict]:
    """
    Exports concrete unseen OOS Market Belief Revision episodes where the model initially believed
    an asset was entering a Bull/Bear opportunity, then revised toward Deteriorating/Trap (or Noise)
    as new evidence arrived — showing exact 5-channel signed log-odds attribution & competing outcomes!
    """
    bq = B["belief_q"][start:end].astype(np.float32)       # [T, A, 4]
    evc = B["ev_contrib"][start:end].astype(np.float32)    # [T, A, 5, 4]
    cmu = B["comp_mu"][start:end].astype(np.float32)       # [T, A, 4]
    csc = B["comp_sc"][start:end].astype(np.float32)
    bkl = B["belief_kl"][start:end].astype(np.float32)
    idx_s = D.index[start:end]
    T_len, A = bq.shape[:2]
    if T_len < 12:
        return []
    # Find largest 6-bar (30m) revisions from Bull/Bear -> Trap/Deterioration
    opp_prev = np.maximum(bq[:-6, :, 1], bq[:-6, :, 2])
    trap_jump = bq[6:, :, 3] - bq[:-6, :, 3]
    score = opp_prev * np.maximum(trap_jump, 0.0) + 0.25 * bkl[6:]
    flat_ord = np.argsort(-score.ravel())
    out = []
    used_t = set()
    for flat_i in flat_ord:
        if len(out) >= n_examples:
            break
        t_rel = int(flat_i // A) + 6
        a = int(flat_i % A)
        if any(abs(t_rel - ut) < 24 for ut in used_t):
            continue
        used_t.add(t_rel)
        prev_q = bq[t_rel - 6, a]
        cur_q = bq[t_rel, a]
        # Sum 5-channel evidence over the 6-bar revision window [t_rel-5 .. t_rel]
        ev_win = evc[t_rel - 5:t_rel + 1, a].sum(axis=0)  # [5, 4]
        init_side = "BullOpp" if prev_q[1] >= prev_q[2] else "BearOpp"
        init_idx = 1 if init_side == "BullOpp" else 2
        ch_attr = {
            EVIDENCE_CH_NAMES[c]: dict(
                delta_toward_init_opp=round(float(ev_win[c, init_idx]), 3),
                delta_toward_trap=round(float(ev_win[c, 3]), 3),
            )
            for c in range(N_EVIDENCE_CH)
        }
        top_rev_ch = max(EVIDENCE_CH_NAMES, key=lambda nm: ch_attr[nm]["delta_toward_trap"] - ch_attr[nm]["delta_toward_init_opp"])
        comp_out = {
            BELIEF_HYP_NAMES[h]: dict(
                prob=round(float(cur_q[h]), 3),
                exp_4h_z=round(float(cmu[t_rel, a, h]), 3),
                sd_4h_z=round(float(csc[t_rel, a, h]), 3),
            )
            for h in range(N_BELIEF_HYP)
        }
        out.append(dict(
            asset=D.assets[a],
            timestamp_utc=str(idx_s[t_rel]),
            initial_belief_30m_ago={BELIEF_HYP_NAMES[h]: round(float(prev_q[h]), 3) for h in range(N_BELIEF_HYP)},
            revised_belief_now={BELIEF_HYP_NAMES[h]: round(float(cur_q[h]), 3) for h in range(N_BELIEF_HYP)},
            belief_revision_kl=round(float(bkl[t_rel, a]), 4),
            primary_revision_channel=top_rev_ch,
            channel_attribution_llr=ch_attr,
            competing_explanation_outcomes=comp_out,
            realized_4h_arch=ARCH_NAMES[int(D.opp_arch[start + t_rel, a, 0 if init_idx == 1 else 1])],
        ))
    return out


# ============================== STAGE 2 FULL PIPELINE + PURGED WALK-FORWARD ===========
def run_stage2_v35(D: DataV35, B: dict, cfg: CfgV35, dev: torch.device, out_dir: Path, verbose: bool = True) -> dict:
    t_s2 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    n_tr, n_vm, n_vs, n_te = D.cuts
    emb = min(cfg.embargo_bars, max((n_vm - n_tr) // 10, 0))

    sigs = compute_causal_signals_v35(D, B)
    S_all, bg_all, bt_all = extract_stage2_state_v35(D, B, sigs, 0, n_te)
    S_tr, bg_tr, bt_tr = S_all[:n_tr], bg_all[:n_tr], bt_all[:n_tr]
    S_vm, bg_vm, bt_vm = S_all[n_tr:n_vm], bg_all[n_tr:n_vm], bt_all[n_tr:n_vm]
    S_vs, S_te = S_all[n_vm:n_vs], S_all[n_vs:n_te]

    e_tr, m_tr = harvest_stage2_v35(D, B, sigs, S_tr, bg_tr, bt_tr, 0, n_tr, cfg, label="TRAIN")
    e_vm, m_vm = harvest_stage2_v35(D, B, sigs, S_vm, bg_vm, bt_vm, n_tr, n_vm, cfg, label="VAL_MODEL")
    pol = train_policy_v35(e_tr, m_tr, e_vm, m_vm, cfg, dev, "v3.5-7act")

    # Non-Oracle DAgger rollouts strictly inside TRAIN!
    if cfg.use_v35_action_policy and cfg.policy_dagger_rounds > 0:
        dag_s0 = max(D.warm, n_tr - cfg.policy_dagger_window)
        for r in range(1, cfg.policy_dagger_rounds + 1):
            pg_d, pt_d, dr_d = precompute_policy_outputs_v35(pol, S_tr[dag_s0:n_tr], bg_tr[dag_s0:n_tr], bt_tr[dag_s0:n_tr], dev)
            util_d = pg_d - 0.70 * pt_d + 0.25 * np.clip(dr_d[:, :, :, 1], -1.5, 1.5)
            q_dag = float(np.quantile(util_d, 0.92))
            ed_d, sc_d = make_abstain_entries(util_d, q_dag)
            _, _, _, dag = simulate_v35(
                D, B, sigs, dag_s0, n_tr, cfg, ed_d, sc_d,
                exit_mode="policy_7act", manage_step=_NumpyManageStepV35(pol),
                S_seg=S_tr[dag_s0:n_tr], action_margin=0.08, collect_dagger=True,
            )
            if dag is not None and len(dag[0]) >= 32:
                m_tr = (np.concatenate([m_tr[0], dag[0]]), np.concatenate([m_tr[1], dag[1]]), np.concatenate([m_tr[2], dag[2]]))
                pol = train_policy_v35(e_tr, m_tr, e_vm, m_vm, cfg, dev, f"v3.5-dag{r}", policy=pol, epochs=max(cfg.policy_epochs // 2, 3))

    ms_v35 = _NumpyManageStepV35(pol)
    pg_all, pt_all, dr_all = precompute_policy_outputs_v35(pol, S_all, bg_all, bt_all, dev)
    span_bars = cfg.causal_norm_span_days * BARS_PER_DAY
    torch.save(dict(state_dict=pol.state_dict(), state_dim=S_all.shape[-1], cfg=asdict(cfg)), out_dir / "action_policy_v3_5.pt")

    # Strictly causal directional precursor + belief-revision + first-passage + cost-aware utilities!
    pc_t = sigs["prec_cons"][:n_te]
    pr_t = np.clip(sigs["prec_ramp"][:n_te], -0.15, 0.25)
    fp_t = sigs["fp_prob"][:n_te]                                       # [n, A, 2, 5]
    bq_t = sigs["belief_q"][:n_te]                                      # [n, A, 4]
    rel_t = sigs["reliability"][:n_te, :, None]
    eff_cost_z4 = np.clip(((2.0 * D.half_cost[:n_te] * 1e4) + 0.5 * sigs["exec_unc_bps"][:n_te]) * 1e-4 / np.maximum(sigs["sd"][:n_te, :, H_4H], 1e-5), 0.0, 2.5)[:, :, None]
    prec_dir = np.stack([pc_t[:, :, 0] - pc_t[:, :, 1], pc_t[:, :, 1] - pc_t[:, :, 0]], axis=-1)
    belief_dir = np.stack([bq_t[:, :, 1] - bq_t[:, :, 2] - 0.5 * bq_t[:, :, 3],
                           bq_t[:, :, 2] - bq_t[:, :, 1] - 0.5 * bq_t[:, :, 3]], axis=-1)
    fp_edge = (fp_t[:, :, :, 2] - 0.85 * fp_t[:, :, :, 3])              # P(TP2R first) - 0.85 * P(SL2R first)
    false_pen = sigs["false_prec"][:n_te]
    adapt_dur_all = np.argmax(sigs["dur_pref"][:n_te], axis=-1).astype(np.int32)

    # Purged walk-forward folds inside VAL_SELECT [n_vm+emb : n_vs] (never optimizes on TEST!)
    vs_s0 = min(n_vm + emb, n_vs - 20)
    min_tr_vs = cfg.min_val_trades if (n_vs - vs_s0) > 20_000 else max(8, (n_vs - vs_s0) // 400)

    _u_cache: Dict[tuple, np.ndarray] = {}

    def _get_u(fn_name: str, util_fn, lam_t: float, norm_mode: str) -> np.ndarray:
        key = (fn_name, round(float(lam_t), 4), norm_mode)
        if key not in _u_cache:
            u_full = util_fn(lam_t)
            if norm_mode == "past_z":
                _u_cache[key] = causal_past_only_norm(u_full, span_bars)
            elif norm_mode == "past_q":
                _u_cache[key] = causal_past_only_quantile(u_full, span_bars, n_pts=128)
            else:
                _u_cache[key] = u_full
        return _u_cache[key]

    def _u_s1_opp(lam_t: float):
        return ((sigs["p_clean"][:n_te] + 0.35 * sigs["p_early"][:n_te] - lam_t * sigs["p_trap"][:n_te]) * rel_t - 0.15 * eff_cost_z4).astype(np.float32)

    def _u_v35_unified(lam_t: float):
        u_opp = _u_s1_opp(lam_t)
        u_dir = np.stack([u_opp[:, :, 0] - 0.50 * u_opp[:, :, 1], u_opp[:, :, 1] - 0.50 * u_opp[:, :, 0]], axis=-1)
        u_pol = (pg_all - lam_t * pt_all + 0.25 * np.clip(dr_all[:, :, :, 1], -1.5, 1.5)) * rel_t
        u_pol_d = np.stack([u_pol[:, :, 0] - 0.50 * u_pol[:, :, 1], u_pol[:, :, 1] - 0.50 * u_pol[:, :, 0]], axis=-1)
        u_comp = (
            0.35 * u_dir
            + 0.30 * u_pol_d
            + (0.25 * fp_edge * rel_t if cfg.use_v35_trajectory else 0.0)
            + (0.20 * belief_dir + 0.25 * prec_dir + 0.20 * pr_t - 0.25 * false_pen if cfg.use_v35_belief_revision else 0.0)
            - 0.20 * eff_cost_z4
        )
        return u_comp.astype(np.float32)

    def _u_swing_24h(lam_t: float):
        z24 = sigs["z_macro_24h"][:n_te]
        u24 = np.stack([0.22 * z24, -0.22 * z24], axis=-1).astype(np.float32)
        return ((u24 + _u_v35_unified(lam_t)) * rel_t - 0.20 * eff_cost_z4).astype(np.float32)

    def _eval_val_wf(ed_vs, sc_vs, emode: str, am: float = 0.08, h_idx: int = H_4H, adapt_dur=None):
        """Evaluates candidate across BOTH full VAL_SELECT and purged sub-folds to prevent single-window luck!"""
        ms_use = ms_v35 if emode == "policy_7act" else None
        eq, tr, ps, _ = simulate_v35(
            D, B, sigs, vs_s0, n_vs, cfg, ed_vs, sc_vs,
            exit_mode=emode, manage_step=ms_use, S_seg=S_all[vs_s0:n_vs] if ms_use else None,
            action_margin=am, horizon_idx=h_idx, adaptive_dur_idx=adapt_dur,
        )
        m = perf_metrics_v35(eq, tr, cfg.initial_cash, cfg.n_trials_prior, ps, boot_iters=0)
        sc_full = val_score_stable(m, min_tr_vs)
        # Sub-fold consistency check (2 chronological halves inside VAL_SELECT with embargo!)
        mid = (vs_s0 + n_vs) // 2
        if n_vs - vs_s0 > 600:
            sub_srs = []
            for f0, f1 in ((vs_s0, max(mid - emb // 2, vs_s0 + 100)), (min(mid + emb // 2, n_vs - 100), n_vs)):
                eq_f = eq.iloc[f0 - vs_s0:f1 - vs_s0]
                if len(eq_f) >= 24:
                    dl = eq_f.resample("1D").last().dropna().pct_change().dropna()
                    sub_srs.append(float(dl.mean() / dl.std() * math.sqrt(252.0)) if len(dl) >= 3 and dl.std() > 1e-12 else 0.0)
            if len(sub_srs) == 2:
                # Penalize large instability between chronological sub-folds
                sc_full -= 0.15 * abs(sub_srs[0] - sub_srs[1])
        return sc_full, m

    def _sweep_z(emode: str):
        best = (-1e9, cfg.z_grid[2], 0.08, None)
        for thr in cfg.z_grid:
            ed, sc = make_z_entries(sigs, "z_combo_4h", vs_s0, n_vs, thr)
            sc_v, m = _eval_val_wf(ed, sc, emode)
            if sc_v > best[0]:
                best = (sc_v, thr, 0.08, m)
        return best

    def _sweep_abstain(fname: str, u_fn, thr_grid, norm_mode: str, emode: str, h_idx: int = H_4H, use_adapt_dur: bool = False):
        best = (-1e9, cfg.opp_lam_grid[0], thr_grid[len(thr_grid) // 2], 0.08, None)
        ad_vs = adapt_dur_all[vs_s0:n_vs] if use_adapt_dur else None
        for lam_t in cfg.opp_lam_grid:
            u_use = _get_u(fname, u_fn, lam_t, norm_mode)
            u_vs = u_use[vs_s0:n_vs]
            for thr in thr_grid:
                ed, sc = make_abstain_entries(u_vs, thr)
                sc_v, m = _eval_val_wf(ed, sc, emode, am=0.08, h_idx=h_idx, adapt_dur=ad_vs)
                if sc_v > best[0]:
                    best = (sc_v, lam_t, thr, 0.08, m)
        sc_b, lam_b, thr_b, am_b, m_b = best
        if emode == "policy_7act":
            u_use = _get_u(fname, u_fn, lam_b, norm_mode)
            ed_b, sc_e = make_abstain_entries(u_use[vs_s0:n_vs], thr_b)
            for am in cfg.policy_margin_grid:
                sc_r, m_r = _eval_val_wf(ed_b, sc_e, "policy_7act", am=am, h_idx=h_idx, adapt_dur=ad_vs)
                if sc_r > sc_b:
                    sc_b, am_b, m_b = sc_r, am, m_r
        return sc_b, lam_b, thr_b, am_b, m_b

    s_v1, t_v1, _, m_v1 = _sweep_z("fixed")
    s_v2, t_v2, _, m_v2 = _sweep_z("sym_vol")
    s_v3, t_v3, am_v3, m_v3 = _sweep_z("policy_7act" if cfg.use_v35_action_policy else "fixed")
    s_v4, l4, t4, _, m_v4 = _sweep_abstain("s1_opp", _u_s1_opp, cfg.opp_sym_z_grid, "past_z", "fixed")
    s_v5, l5, t5, am5, m_v5 = _sweep_abstain("v35_uni", _u_v35_unified, cfg.opp_sym_z_grid, "past_z",
                                             "policy_7act" if cfg.use_v35_action_policy else "fixed")
    s_v6, l6, t6, am6, m_v6 = _sweep_abstain("v35_uni_q", _u_v35_unified, cfg.opp_quant_grid, "past_q",
                                             "policy_7act" if cfg.use_v35_action_policy else "fixed",
                                             use_adapt_dur=cfg.use_v35_trajectory)
    s_v7, l7, t7, am7, m_v7 = _sweep_abstain("swing_24h", _u_swing_24h, cfg.opp_sym_z_grid, "past_z",
                                             "policy_7act" if cfg.use_v35_action_policy else "fixed", h_idx=H_24H)

    val_board = [
        ("1. Fixed-4h Baseline (z_combo_4h)",                s_v1, m_v1, dict(kind="z", thr=t_v1, emode="fixed", h=H_4H)),
        ("2. Symmetric Vol-Adaptive TP/SL (+/-2s, 4h)",      s_v2, m_v2, dict(kind="z", thr=t_v2, emode="sym_vol", h=H_4H)),
        ("3. 7-Action Policy on z_combo_4h",                 s_v3, m_v3, dict(kind="z", thr=t_v3, emode="policy_7act" if cfg.use_v35_action_policy else "fixed", am=am_v3, h=H_4H)),
        ("4. Stage-1 Opp + Reliability + Fixed-4h",          s_v4, m_v4, dict(kind="u", fname="s1_opp", fn=_u_s1_opp, lam=l4, thr=t4, norm="past_z", emode="fixed", h=H_4H)),
        ("5. v3.5 Unified Belief+FP+Unc + 7-Action (4h)",    s_v5, m_v5, dict(kind="u", fname="v35_uni", fn=_u_v35_unified, lam=l5, thr=t5, norm="past_z", emode="policy_7act" if cfg.use_v35_action_policy else "fixed", am=am5, h=H_4H)),
        ("6. v3.5 Unified Adaptive-Dur + 7-Action (Quant)",  s_v6, m_v6, dict(kind="u", fname="v35_uni_q", fn=_u_v35_unified, lam=l6, thr=t6, norm="past_q", emode="policy_7act" if cfg.use_v35_action_policy else "fixed", am=am6, h=H_4H, adur=cfg.use_v35_trajectory)),
        ("7. v3.5 Macro-Rate 24h Swing + 7-Action",          s_v7, m_v7, dict(kind="u", fname="swing_24h", fn=_u_swing_24h, lam=l7, thr=t7, norm="past_z", emode="policy_7act" if cfg.use_v35_action_policy else "fixed", am=am7, h=H_24H)),
    ]

    if verbose:
        print("\n" + "=" * 98)
        print(f"  STAGE 2 v3.5 — PURGED VAL_SELECT ({D.index[vs_s0].date()} -> {D.index[n_vs-1].date()}) PRE-REGISTRATION")
        print("=" * 98)
        for name, sc_v, mv, _ in val_board:
            print(f"  {name:52s} Net={mv['net']:+6.2f}% SR={mv['sharpe']:+6.2f} DD={mv['maxdd']:+6.2f}% N={mv['trades']:5d} Score={sc_v:+6.2f}")

    prereg_name, _, _, prereg_spec = max(val_board, key=lambda x: x[1])
    if verbose:
        print(f"\n  >>> PRE-REGISTERED WINNER LOCKED BEFORE TEST: {prereg_name} <<<")

    te_s0 = min(n_vs + emb, n_te - 20)

    def _run_test(spec: dict, stress: str = "baseline", boot: int = cfg.bootstrap_iters):
        if spec["kind"] == "z":
            ed, sc = make_z_entries(sigs, "z_combo_4h", te_s0, n_te, spec["thr"])
        else:
            u_use = _get_u(spec["fname"], spec["fn"], spec["lam"], spec["norm"])
            ed, sc = make_abstain_entries(u_use[te_s0:n_te], spec["thr"])
        ms_u = ms_v35 if spec["emode"] == "policy_7act" else None
        ad_te = adapt_dur_all[te_s0:n_te] if spec.get("adur", False) else None
        eq, tr, ps, _ = simulate_v35(
            D, B, sigs, te_s0, n_te, cfg, ed, sc,
            exit_mode=spec["emode"], manage_step=ms_u, S_seg=S_all[te_s0:n_te] if ms_u else None,
            action_margin=spec.get("am", 0.08), stress_mode=stress,
            horizon_idx=spec.get("h", H_4H), adaptive_dur_idx=ad_te,
        )
        m = perf_metrics_v35(eq, tr, cfg.initial_cash, cfg.n_trials_prior, ps, boot_iters=boot)
        return eq, tr, m

    test_results = {}
    if verbose:
        print("\n" + "=" * 116)
        print(f"  UNSEEN OOS TEST ({D.index[te_s0].date()} -> {D.index[n_te-1].date()} | EMBARGO={emb} | AUDITED BID/ASK + SWAP)")
        print("=" * 116)
        print(f"  {'Variant':50s} {'Net%':>6s} {'Sharpe':>7s} {'SR 95%CI':>15s} {'MaxDD%':>7s} {'N':>5s} {'Win%':>6s} {'PF':>5s} {'Cost':>6s}")
    for name, _, _, spec in val_board:
        eq, tr, m = _run_test(spec, stress="baseline")
        test_results[name] = (eq, tr, m)
        tag = "*" if name == prereg_name else " "
        ci = m["ci95"]
        if verbose:
            print(f" {tag}{name:49s} {m['net']:+6.2f} {m['sharpe']:+7.2f} [{ci['sr_lo']:+5.2f},{ci['sr_hi']:+5.2f}] "
                  f"{m['maxdd']:+7.2f} {m['trades']:5d} {m['win']:5.1f}% {m['pf']:5.2f} {m['avg_cost_bps']:5.2f}b")

    # Stress & Delayed Execution Degradation Curve on Pre-Registered Winner
    stress_summary = {}
    for s_key in ("baseline", "spread_2x", "delay_1bar", "delay_2bar", "delay_3bar", "rollover_crunch", "shock_partial"):
        _, _, ms_st = _run_test(prereg_spec, stress=s_key, boot=0)
        stress_summary[s_key] = ms_st

    eq_w, tr_w, m_w = test_results[prereg_name]
    cond_break = evaluate_market_conditions(D, tr_w, te_s0, n_te)

    # Precursor Ramp vs Realized Execution Outcome Audit (Section 5!)
    prec_exec_audit = {}
    if len(tr_w) >= 10:
        hi_ramp = tr_w["prec_ramp"] > 0.0
        prec_exec_audit = dict(
            rising_ramp_n=int(hi_ramp.sum()),
            rising_ramp_avg_bps=round(float(tr_w.loc[hi_ramp, "ret_bps"].mean()), 2) if hi_ramp.any() else 0.0,
            rising_ramp_win=round(float((tr_w.loc[hi_ramp, "net_pnl"] > 0).mean() * 100.0), 1) if hi_ramp.any() else 0.0,
            falling_ramp_n=int((~hi_ramp).sum()),
            falling_ramp_avg_bps=round(float(tr_w.loc[~hi_ramp, "ret_bps"].mean()), 2) if (~hi_ramp).any() else 0.0,
            falling_ramp_win=round(float((tr_w.loc[~hi_ramp, "net_pnl"] > 0).mean() * 100.0), 1) if (~hi_ramp).any() else 0.0,
        )

    # Chronological 3-window breakdown
    sub_windows = []
    if len(eq_w) > 30:
        tb = np.linspace(0, len(eq_w) - 1, 4, dtype=int)
        et_w = pd.to_datetime(tr_w["entry_time"], utc=True) if len(tr_w) else pd.Series(dtype="datetime64[ns, UTC]")
        for wi in range(3):
            seq = eq_w.iloc[tb[wi]:tb[wi + 1] + 1]
            t0_w, t1_w = seq.index[0], seq.index[-1]
            str_w = tr_w[(et_w >= t0_w) & (et_w <= t1_w)] if len(tr_w) else tr_w
            sm = perf_metrics_v35(seq, str_w, float(seq.iloc[0]), 10, boot_iters=0)
            sub_windows.append(dict(window=wi + 1, start=str(t0_w.date()), end=str(t1_w.date()), **sm))

    # Per-asset & per-regime breakdown on winner
    per_asset = {}
    per_regime = {}
    if len(tr_w):
        for asset, g in tr_w.groupby("asset"):
            per_asset[asset] = dict(trades=int(len(g)), win=round(float((g["net_pnl"] > 0).mean() * 100.0), 1),
                                    net_usd=round(float(g["net_pnl"].sum()), 2), avg_bps=round(float(g["ret_bps"].mean()), 2))
        for reg, g in tr_w.groupby("regime"):
            per_regime[f"R{int(reg)}"] = dict(trades=int(len(g)), win=round(float((g["net_pnl"] > 0).mean() * 100.0), 1),
                                              net_usd=round(float(g["net_pnl"].sum()), 2), avg_bps=round(float(g["ret_bps"].mean()), 2))

    rev_examples = export_belief_revision_examples(D, B, te_s0, n_te, n_examples=5)
    tr_w.to_csv(out_dir / "trades_v3_5_winner.csv", index=False)
    (out_dir / "belief_revision_examples.json").write_text(json.dumps(rev_examples, indent=2))

    summary = dict(
        preregistered_winner=prereg_name,
        preregistered_test_metrics=m_w,
        chronological_sub_windows=sub_windows,
        market_condition_breakdown=cond_break,
        per_asset=per_asset,
        per_regime=per_regime,
        precursor_ramp_execution_audit=prec_exec_audit,
        stress_and_delay_suite=stress_summary,
        all_test_variants={k: v[2] for k, v in test_results.items()},
        stage2_elapsed_sec=round(time.time() - t_s2, 2),
    )
    (out_dir / "v3_5_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if HAS_MPL and test_results:
        fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [2.2, 1.0]})
        for name, (eq, _, m) in test_results.items():
            lw = 2.4 if name == prereg_name else 1.1
            ret_pct = (eq / eq.iloc[0] - 1.0) * 100.0
            axes[0].plot(eq.index, ret_pct, label=f"{name} ({m['net']:+.2f}%, SR={m['sharpe']:+.2f})", linewidth=lw)
            dd = ((eq - eq.cummax()) / eq.cummax()) * 100.0
            axes[1].plot(eq.index, dd, linewidth=lw * 0.85, alpha=0.85)
        axes[0].axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        axes[0].set_title("PHOENIX-WORLD v3.5 — Audited Chronological OOS Equity & Drawdown")
        axes[0].set_ylabel("Cumulative Return (%)"); axes[0].legend(loc="upper left", fontsize=7.5, ncol=2); axes[0].grid(alpha=0.25)
        axes[1].set_ylabel("Drawdown (%)"); axes[1].grid(alpha=0.25)
        plt.tight_layout(); plt.savefig(out_dir / "v3_5_dashboard.png", dpi=120); plt.close(fig)
    return summary


# ============================== BUILT-IN SELFTEST & SYNTHETIC GENERATOR ===============
def run_selftests_v35() -> dict:
    """
    Comprehensive built-in causality, streaming parity, uncertainty, belief-revision & simulator test!
    """
    seed_all(0)
    cfg = CfgV35(d_model=64, n_heads=4, hidden=96, n_factors=4, n_regimes=6, deform_lookback=24, scan_rounds=2, refine_rounds=2)
    A, F_dim, clk_dim, T = 6, 36, 37, 192
    scale = np.full((A, H), 0.002, np.float32)
    model = PhoenixWorldModelV35(A, F_dim, cfg, scale, clk_dim=clk_dim).eval()

    X = torch.randn(1, T, A, F_dim)
    clk = torch.randn(1, T, clk_dim)
    dt = torch.full((1, T), 5.0)
    dt[0, 120] = 1440.0
    ev_b = dict(
        pre_id=torch.randint(0, 20, (1, T, 2)), pre_ccy=torch.randint(0, 5, (1, T, 2)),
        pre_imp=torch.randint(0, 4, (1, T, 2)), pre_num=torch.randn(1, T, 2, 5),
        post_id=torch.randint(0, 20, (1, T, 2)), post_ccy=torch.randint(0, 5, (1, T, 2)),
        post_imp=torch.randint(0, 4, (1, T, 2)), post_num=torch.randn(1, T, 2, 5),
    )
    crc = torch.zeros(1, T, A * (A - 1) // 2)

    with torch.no_grad():
        o_par = model(X, clk, dt, ev_b, causal_roll_corr=crc, sequential_scan=False)
        o_seq = model(X, clk, dt, ev_b, causal_roll_corr=crc, sequential_scan=True)
        err_scan = max(
            float((o_par["mu"] - o_seq["mu"]).abs().max().item()),
            float((o_par["belief_q"] - o_seq["belief_q"]).abs().max().item()),
            float((o_par["opp_logits"] - o_seq["opp_logits"]).abs().max().item()),
            float((o_par["prec_clean_logits"] - o_seq["prec_clean_logits"]).abs().max().item()),
        )

        half = T // 2
        ev1 = {k: v[:, :half] for k, v in ev_b.items()}
        ev2 = {k: v[:, half:] for k, v in ev_b.items()}
        c1 = model(X[:, :half], clk[:, :half], dt[:, :half], ev1, causal_roll_corr=crc[:, :half], state=None)
        c2 = model(X[:, half:], clk[:, half:], dt[:, half:], ev2, causal_roll_corr=crc[:, half:], state=c1["state"])
        err_stream = max(
            float((o_par["mu"][:, half:] - c2["mu"]).abs().max().item()),
            float((o_par["belief_q"][:, half:] - c2["belief_q"]).abs().max().item()),
            float((o_par["pi"][:, half:] - c2["pi"]).abs().max().item()),
        )

        # Forward future-mutation causality across ALL outputs
        err_fwd = 0.0
        for cut in (48, 110, 150):
            Xm, cm = X.clone(), clk.clone()
            Xm[:, cut:] += 10.0; cm[:, cut:] += 5.0
            om = model(Xm, cm, dt, ev_b, causal_roll_corr=crc)
            for k_out in ("mu", "sc", "sd_alea", "sd_epis", "belief_q", "ev_contrib", "opp_logits", "fp_logits", "prec_clean_logits", "exec_unc_bps"):
                err_fwd = max(err_fwd, float((o_par[k_out][:, :cut] - om[k_out][:, :cut]).abs().max().item()))

        # Verify ActionPolicyV35 NumPy exact parity
        pol = ActionPolicyV35(117, hidden=64, drop=0.0).eval()
        nm = _NumpyManageStepV35(pol)
        xs, xa = torch.randn(29, 117), torch.randn(29, 20)
        err_nm = float(np.abs(pol.forward_manage(xs, xa).numpy() - nm(np.concatenate([xs.numpy(), xa.numpy()], -1))).max())

    # Autograd Future-Gradient Causality == 0.0 across ALL heads
    Xg, cg = X.clone().requires_grad_(True), clk.clone().requires_grad_(True)
    og = model(Xg, cg, dt, ev_b, causal_roll_corr=crc, sequential_scan=False)
    loss_g = sum(
        og[k][:, :130].pow(2).sum()
        for k in ("mu", "sc", "sd_alea", "sd_epis", "belief_q", "ev_contrib", "comp_mu",
                  "opp_logits", "traj_mu", "fp_logits", "dur_net_r_hat", "prec_clean_logits",
                  "prec_trap_logits", "ood_err_hat", "exec_unc_bps", "lam", "pi")
    )
    loss_g.backward()
    err_grad = max(float(Xg.grad[:, 130:].abs().max().item()), float(cg.grad[:, 130:].abs().max().item()))

    # Verify Priority Zero fixes: past-only vol, FRED pub lag, t=0m in-flight event + +5m actual lag, past-only norm!
    rng = np.random.default_rng(7)
    r1 = rng.normal(0, 5e-4, (400, 3)).astype(np.float32)
    r2 = r1.copy(); r2[50:] *= 25.0
    ob = np.ones((400, 3), bool); ev_a = np.zeros(400, bool)
    v1 = causal_baseline_vol_v35(r1, ob, ev_a)
    v2 = causal_baseline_vol_v35(r2, ob, ev_a)
    err_vol = float(np.abs(v1[:50] - v2[:50]).max())

    u1 = rng.normal(0, 1.0, (300, 2, 2)).astype(np.float32)
    u2 = u1.copy(); u2[100:] += 40.0
    n1, n2 = causal_past_only_norm(u1, 60), causal_past_only_norm(u2, 60)
    q1, q2 = causal_past_only_quantile(u1, 60, 32), causal_past_only_quantile(u2, 60, 32)
    err_s2 = max(float(np.abs(n1[:100] - n2[:100]).max()), float(np.abs(q1[:100] - q2[:100]).max()))

    idx = pd.date_range("2024-01-02 12:00", periods=10, freq="5min", tz="UTC")
    idx_ns = to_ns(idx)
    cal_t = pd.DataFrame([dict(
        ts_ns=int(idx_ns[4]), key="USD:nfp", ccy_id=CCY_TO_ID["USD"], impact=3,
        actual=250.0, forecast=180.0, previous=170.0, surprise=0.39, fc_diff=0.06, has_actual=1.0,
    )])
    et = build_event_tensors_v35(idx_ns, cal_t, CfgV35(event_release_lag_min=5.0), int(idx_ns[-1]))
    # At t=4 (t=0m release): scheduled event IS visible as in-flight (pre_num[...,4]==1), active_window=True, actual STILL masked (post_num[...,4]==0)!
    # At t=5 (t=+5m): actual becomes visible!
    assert et.pre_id[4, 0] > 0 and et.pre_num[4, 0, 4] == 1.0 and et.active_window[4], "t=0m in-flight visibility failed!"
    assert et.post_num[4, 0, 4] == 0.0 and et.post_num[5, 0, 4] == 1.0, "+5m actual release lag failed!"

    assert (err_scan < 1e-5 and err_stream < 1e-5 and err_fwd == 0.0 and err_grad == 0.0
            and err_nm < 1e-5 and err_vol == 0.0 and err_s2 == 0.0), (
        f"Selftest failed: scan={err_scan}, stream={err_stream}, fwd={err_fwd}, grad={err_grad}, "
        f"nm={err_nm}, vol={err_vol}, s2={err_s2}"
    )
    res = dict(scan_par=err_scan, stream=err_stream, fwd_causal=err_fwd, grad_causal=err_grad,
               numpy_manage=err_nm, vol_causal=err_vol, s2_causal=err_s2, event_t0_and_lag_ok=True)
    print(f"[selftest-v3.5] PASS | scan_par={err_scan:.2e} | stream={err_stream:.2e} | fwd={err_fwd:.2e} "
          f"| grad={err_grad:.2e} | vol_causal={err_vol:.2e} | s2_causal={err_s2:.2e} | numpy_7act={err_nm:.2e} | t0+5m OK")
    return res


def make_synthetic_v35(out_dir: Path, n_days: int = 42, seed: int = 42) -> Tuple[Path, Path]:
    """
    Realistic multi-regime synthetic tape with:
      - Multi-factor dynamics + regime transitions + genuine trending opportunities & fake-out traps
      - Market closures (`Observed=0` for COPPER/SPX/Metals overnight!) & weekend gaps
      - Realistic 5x rollover spreads, SpreadMax spikes, Volume, FlowImb
      - DXY bad-tick glitch + late-starting BUND + FRED daily step series with leading NaNs!
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days * BARS_PER_DAY, freq="5min", tz="UTC")
    # Remove Saturday + Friday 22:00..Sunday 22:00 (realistic weekend gap!)
    wd, hr = idx.dayofweek.to_numpy(), idx.hour.to_numpy()
    wknd = (wd == 5) | ((wd == 4) & (hr >= 22)) | ((wd == 6) & (hr < 22))
    idx = idx[~wknd]
    n, A = len(idx), len(ASSETS_ALL)
    hrs = idx.hour.to_numpy(np.int32)

    # 3 latent persistent macro factors + regime state (0=calm, 1=trending, 2=high-vol stress/trap)
    f1, f2, f3 = np.zeros(n), np.zeros(n), np.zeros(n)
    reg = np.zeros(n, dtype=np.int32)
    for t in range(1, n):
        reg[t] = reg[t - 1] if rng.random() < 0.990 else int(rng.integers(0, 3))
        sc_r = [0.7, 1.3, 2.3][reg[t]]
        phi = [0.82, 0.94, 0.60][reg[t]]
        f1[t] = phi * f1[t - 1] + rng.normal(0, sc_r)
        f2[t] = (phi - 0.04) * f2[t - 1] + rng.normal(0, sc_r)
        f3[t] = (phi - 0.06) * f3[t - 1] + rng.normal(0, sc_r)

    data = {}
    in_roll = (hrs >= 20) & (hrs <= 22)
    for a, name in enumerate(ASSETS_ALL):
        sig = 0.00045 if name in FX_ASSETS else 0.00105
        flip = -1.0 if (a >= 5) else 1.0
        dyn_l2 = np.where(reg == 2, -0.5 * flip, 0.5 * flip)
        # Predictable multi-hour factor persistence in regime 1, mean-reverting traps in regime 2!
        drift = (0.000055 * DIAG_USD_REF[name] * f1 + 0.000045 * dyn_l2 * f2 + 0.000035 * DIAG_RISK_REF[name] * f3)
        r = drift + rng.normal(0, sig, n) * np.where(reg == 2, 2.1, 1.0)

        # Realistic market closures on COPPER (30% closed) and SPX (15% closed)
        obs = np.ones(n, dtype=bool)
        if name == "COPPER":
            obs = ~((hrs >= 21) | (hrs < 4))
        elif name == "SPX":
            obs = ~((hrs >= 21) & (hrs < 23))
        elif name in ("GOLD", "SILVER", "CRUDE_OIL"):
            obs = ~(hrs == 21)
        r_obs = np.where(obs, r, 0.0)
        cl = 100.0 * np.exp(np.cumsum(r_obs))
        op = np.where(obs, np.r_[cl[0], cl[:-1]], cl)
        wick_u = np.where(obs, np.abs(rng.normal(0, sig * 0.55, n)), 0.0)
        wick_l = np.where(obs, np.abs(rng.normal(0, sig * 0.55, n)), 0.0)
        hi = np.maximum(op, cl) * np.exp(wick_u)
        lo = np.minimum(op, cl) * np.exp(-wick_l)
        base_sp = BASE_SPREAD_BPS[name]
        sp = base_sp * np.where(in_roll, 4.5, 1.0) * np.where(reg == 2, 1.8, 1.0) * rng.uniform(0.75, 1.25, n)
        sp_max = sp * rng.uniform(1.0, 2.3, n)
        vol_b = np.where(obs, rng.uniform(1.0, 20.0, n), 0.0)
        vol_a = np.where(obs, rng.uniform(1.0, 20.0, n), 0.0)
        atr = pd.Series(hi - lo).rolling(14, min_periods=1).mean().to_numpy(np.float32)

        data[f"{name}_Open"] = op.astype(np.float32)
        data[f"{name}_High"] = hi.astype(np.float32)
        data[f"{name}_Low"] = lo.astype(np.float32)
        data[f"{name}_Close"] = cl.astype(np.float32)
        data[f"{name}_Observed"] = obs.astype(np.float32)
        data[f"{name}_Spread"] = sp.astype(np.float32)
        data[f"{name}_SpreadMax"] = sp_max.astype(np.float32)
        data[f"{name}_Volume"] = (vol_b + vol_a).astype(np.float32)
        data[f"{name}_FlowImb"] = np.where(obs, (vol_a - vol_b) / (vol_a + vol_b + 1e-9), 0.0).astype(np.float32)
        data[f"{name}_LogReturn"] = r_obs.astype(np.float32)
        data[f"{name}_ATR14"] = atr

    for idx_e, ea in enumerate(EXTRA_MACRO_ASSETS):
        cl_e = (100.0 + 20.0 * idx_e) * np.exp(np.cumsum(0.00003 * f1 + rng.normal(0, 0.0005, n)))
        obs_e = np.ones(n, np.float32)
        if ea == "DXY" and n > 200:
            cl_e[150] *= 130.0
        if ea == "BUND" and n > 300:
            cl_e[:200] = np.nan; obs_e[:200] = 0.0
        data[f"{ea}_Close"] = cl_e.astype(np.float32)
        data[f"{ea}_Observed"] = obs_e

    # Daily-stepped FRED series (changing at UTC day boundary like real +1D parquet, with leading NaNs!)
    days = idx.normalize()
    uniq_days = days.unique()
    d_map = {d: i for i, d in enumerate(uniq_days)}
    d_idx = np.array([d_map[d] for d in days])
    nd = len(uniq_days)
    us10_d = 3.8 + np.cumsum(rng.normal(0, 0.05, nd))
    us2_d = 4.1 + np.cumsum(rng.normal(0, 0.04, nd))
    us10r_d = 1.6 + np.cumsum(rng.normal(0, 0.03, nd))
    vix_d = np.clip(18.0 + np.cumsum(rng.normal(0, 1.0, nd)), 10.0, 65.0)
    hy_d = np.clip(3.8 + np.cumsum(rng.normal(0, 0.15, nd)), 2.2, 10.0)
    us10 = us10_d[d_idx].astype(np.float32); us10[:40] = np.nan
    us2 = us2_d[d_idx].astype(np.float32)
    us10r = us10r_d[d_idx].astype(np.float32)
    data["US_10Y"] = us10
    data["US_2Y"] = us2
    data["US_10Y_Real"] = us10r
    data["US_10Y_BEI"] = (us10 - us10r).astype(np.float32)
    data["VIX"] = vix_d[d_idx].astype(np.float32)
    data["US_HY_OAS"] = hy_d[d_idx].astype(np.float32)
    data["Yield_Spread_10Y2Y"] = (us10 - us2).astype(np.float32)
    data["Yield_Spread_10Y3M"] = (us10 - 4.8).astype(np.float32)
    data["RateDiff_US_EUR"] = np.full(n, 1.50, np.float32)
    data["RateDiff_US_GBP"] = np.full(n, 0.25, np.float32)

    pq = out_dir / "syn_v35_tape.csv"
    pd.DataFrame(data, index=idx).to_csv(pq)

    ev_names = ["CPI m/m", "Non-Farm Employment Change", "FOMC Rate Decision", "ISM Manufacturing PMI", "Crude Oil Inventories"]
    ccys = ["USD", "USD", "USD", "EUR", "GBP"]
    rows = []
    for t in range(36, n - 36, 180):
        k = (t // 180) % len(ev_names)
        fc = round(float(rng.normal(2.5, 0.5)), 2)
        act = round(fc + float(rng.normal(0, 0.3)), 2)
        rows.append(dict(datetime=idx[t].isoformat(), event=ev_names[k], impact="High",
                         currency=ccys[k], actual=act, forecast=fc, previous=round(fc - 0.1, 2)))
    cal = out_dir / "syn_v35_cal.csv"
    pd.DataFrame(rows).to_csv(cal, index=False)
    return pq, cal


def main():
    ap = argparse.ArgumentParser(description="PHOENIX-WORLD v3.5 — Causal Market Belief Revision & Uncertainty World Model")
    ap.add_argument("--stage", choices=("all", "world", "policy"), default=DEFAULT_STAGE)
    ap.add_argument("--parquet", type=str, default="")
    ap.add_argument("--events-csv", type=str, default="")
    ap.add_argument("--start-date", type=str, default="")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--no-cap-to-calendar", action="store_true")
    ap.add_argument("--world-dir", type=str, default=DEFAULT_WORLD_DIR)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args, _ = ap.parse_known_args()

    run_selftests_v35()
    if args.selftest and not args.synthetic:
        return

    cfg = CfgV35()
    if args.parquet:
        cfg.parquet = args.parquet
    if args.events_csv:
        cfg.events_csv = args.events_csv
    if args.start_date:
        cfg.start_date = args.start_date
    if args.max_rows is not None:
        cfg.max_rows = args.max_rows
    if args.no_cap_to_calendar:
        cfg.cap_to_calendar = False
    if args.epochs is not None:
        cfg.epochs = args.epochs
    seed_all(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic:
        syn_root = Path("./_syn_v35_test")
        pq, cal = make_synthetic_v35(syn_root, n_days=42, seed=cfg.seed)
        cfg.parquet, cfg.events_csv = str(pq), str(cal)
        cfg.split_fracs = (0.50, 0.65, 0.80)
        cfg.epochs = args.epochs if args.epochs is not None else 3
        cfg.d_model, cfg.hidden, cfg.n_heads = 64, 96, 4
        cfg.deform_lookback = 24
        cfg.policy_epochs = 5
        cfg.policy_dagger_rounds = 1
        cfg.policy_max_samples = 20_000
        cfg.causal_norm_span_days = 3
        cfg.embargo_bars = 12
        out_dir = Path(args.out_dir) if args.out_dir else (syn_root / "out")
    else:
        out_str = args.out_dir or (cfg.out_dir if Path("/kaggle/working").exists() else "./phoenix_world_v3_5")
        out_dir = Path(out_str)

    print(f"[run] PHOENIX-WORLD v3.5 | stage={args.stage} | device={dev} | out={out_dir}")
    D = load_data_v35(cfg)

    if args.stage in ("all", "world"):
        _, B, _ = fit_world_model_v35(D, cfg, dev, out_dir)
    else:
        wdir = Path(args.world_dir)
        with np.load(wdir / "world_beliefs_v3_5.npz") as z:
            B = {k: z[k] for k in z.files}
        print_world_diagnostics_v35(D, B, None, dev, cfg)

    if args.stage in ("all", "policy"):
        run_stage2_v35(D, B, cfg, dev, out_dir)


if __name__ == "__main__":
    main()
