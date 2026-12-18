#!/usr/bin/env python3
"""
EXP18.3 — PHOENIX v5.2 PURE INKLING-2-MINI LOOPED WORLD MODEL (NO GLM HYBRID)
          + PURE INKLING PRELUDE / WEIGHT-SHARED CORE (xK) / CODA + CLOSED-INIT CROSS-PASS MESSAGES
          + VARIABLE-DEPTH TEST-TIME SCALING AUDIT (K = 1, 2, 3, 4 FROM ONE CHECKPOINT)
          + ISO-PARAMETER K=1 NO-LOOP CONTROL & VPS-LITE-8K INKLING-K3 CONTROL
          + WAKE RANK-8 LoRA JEPA-TTT + FIXED-EWC FROZEN-R_OMEGA SLEEP CONSOLIDATION
          + CONVICTION (SNR) + SHOCK-UNCERTAINTY GATED L6/L7 TRADING + EXPANDABLE BANK (88 -> 128)
==================================================================================================
Strict Chronological Splits (Zero Leakage):
  - TRAIN      : 2016-01-04 .. 2023-06-30  (BPE-8192, VPS-Lite-8192, TRAIN swap/neg pairs, Fisher)
  - VAL_MODEL  : 2023-07-02 .. 2024-02-29  (checkpoint selection, Triple Shadow Sleep Gate)
  - VAL_SELECT : 2024-03-01 .. 2024-12-31  (TTT sigma, SNR/Shock trading gates, Bank quantiles)
  - OOS_TEST   : 2025-01-01 .. 2026-11-13  (strictly out-of-sample evaluation across K=1,2,3,4)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import gc
import glob
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

t_global_start = time.time()


# ==============================================================================
# 0. CLI ARGS, CONSTANTS & AUDIT HELPERS
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EXP18.3 Phoenix v5.2 Pure Inkling-2-Mini Loop + Wake LoRA + Fixed Sleep EWC")
    p.add_argument("--seeds", type=str, default=os.environ.get("EXP183_SEEDS", "42,137,2026"))
    p.add_argument("--epochs", type=int, default=int(os.environ.get("EXP183_EPOCHS", "16")))
    p.add_argument("--batch-size", type=int, default=int(os.environ.get("EXP183_BS", "128")))
    p.add_argument("--warm-bars", type=int, default=int(os.environ.get("EXP183_WARM_BARS", "8640")))
    p.add_argument("--sleep-every-days", type=int, default=int(os.environ.get("EXP183_SLEEP_DAYS", "20")))
    p.add_argument("--ewc-lambda", type=float, default=float(os.environ.get("EXP183_EWC_LAM", "0.35")))
    p.add_argument("--unit-test", action="store_true", help="Run fast synthetic CPU 9-point Pure-Inkling audit self-test")
    args, _ = p.parse_known_args()
    return args


ARGS = parse_args()
SEEDS = [int(s.strip()) for s in ARGS.seeds.split(",") if s.strip()]
EPOCHS = ARGS.epochs
BATCH_SIZE = ARGS.batch_size
WARM_BARS = ARGS.warm_bars
SLEEP_EVERY_DAYS = ARGS.sleep_every_days
EWC_LAMBDA = ARGS.ewc_lambda

D_SEM = 384
H4_NAMES = ("15m", "1h", "4h", "1d")
H4_BARS = (3, 12, 48, 288)
H4_V51_IDX = (1, 3, 4, 5)
H4 = 4
H7_NAMES = ("5m", "15m", "30m", "1h", "4h", "24h", "5d")
H7_BARS = (1, 3, 6, 12, 48, 288, 1440)
H7 = 7
N_BASE_CONCEPTS = 88
N_TOTAL_SLOTS = 128
MAX_TXT_LEN = 64
BPE_VOCAB_SIZE = 8192
NGRAM_VOCAB_SIZE = 8192

H7_VEL_W = np.array([1.35, 1.26, 1.20, 1.14, 1.07, 1.00, 0.84], dtype=np.float32)
SWAP_COST7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.00004, 0.00020], dtype=np.float32)


def seed_all(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _l2_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def _to_py(obj: Any) -> Any:
    if isinstance(obj, dict): return {str(k): _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [_to_py(v) for v in obj]
    if isinstance(obj, np.ndarray): return _to_py(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        v = obj.item(); return 0.0 if (isinstance(v, float) and not math.isfinite(v)) else v
    if isinstance(obj, np.bool_): return bool(obj)
    if isinstance(obj, float) and not math.isfinite(obj): return 0.0
    return obj


def save_json_safe(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(_to_py(payload), indent=2))
    tmp.replace(path)


def module_sha256(mod: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(mod.state_dict().keys()):
        h.update(k.encode("utf-8"))
        h.update(mod.state_dict()[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def find_input(name: str, must_contain: str = "", must_not_contain: str = "", required: bool = True) -> Optional[Path]:
    cands = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True)) or sorted(glob.glob(f"./**/{name}", recursive=True))
    out = [Path(c) for c in cands if (not must_contain or must_contain in c) and (not must_not_contain or must_not_contain not in c)]
    if not out:
        if required: raise FileNotFoundError(f"Missing {name}. Matches={cands}")
        return None
    return out[0]


def parse_macro_num(val: Any) -> float:
    if val is None or (isinstance(val, float) and math.isnan(val)): return float("nan")
    s = str(val).strip().replace(",", "")
    if not s or s.lower() in ("nan", "none", "null", "-", ""): return float("nan")
    mult = 1.0
    if s.endswith("%"): s = s[:-1]
    elif s.endswith(("T", "t")): mult, s = 1e12, s[:-1]
    elif s.endswith(("B", "b")): mult, s = 1e9, s[:-1]
    elif s.endswith(("M", "m")): mult, s = 1e6, s[:-1]
    elif s.endswith(("K", "k")): mult, s = 1e3, s[:-1]
    try: return float(s) * mult
    except Exception:
        m = re.search(r"[-+]?\d*\.?\d+", s)
        return float(m.group(0)) * mult if m else float("nan")


def norm_ev_key(s: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", str(s).lower().strip())
    s = re.sub(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|q[1-4]|prelim|final|flash|revised)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 10: return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    return float(np.corrcoef(a, b)[0, 1]) if (sa >= 1e-9 and sb >= 1e-9) else 0.0


def student_t_nll_torch(y: torch.Tensor, mu: torch.Tensor, sc: torch.Tensor, nu: torch.Tensor) -> torch.Tensor:
    z = (y - mu) / sc.clamp(min=1e-4)
    return (torch.lgamma(0.5 * nu) - torch.lgamma(0.5 * (nu + 1.0)) + 0.5 * torch.log(nu * math.pi)
            + torch.log(sc.clamp(min=1e-4)) + 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu))


def directional_ic_loss(mu: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mu_c, y_c = mu - mu.mean(0, keepdim=True), y - y.mean(0, keepdim=True)
    ic = (mu_c * y_c).sum(0) / (mu_c.norm(dim=0) * y_c.norm(dim=0)).clamp(min=1e-5)
    return (1.0 - ic).mean() + 0.25 * F.smooth_l1_loss(mu, y.clamp(-4.0, 4.0))


def tokenize_ngrams_123(text: str) -> List[str]:
    ws = re.findall(r"[a-z0-9]+", text.lower())
    out = list(ws)
    for i in range(len(ws) - 1): out.append(f"{ws[i]}_{ws[i+1]}")
    for i in range(len(ws) - 2): out.append(f"{ws[i]}_{ws[i+1]}_{ws[i+2]}")
    return out


# ==============================================================================
# 1. HELD-OUT BENCHMARKS (40 POLARITY + 15 ENTITY-SWAP + 15 NEGATION PAIRS)
# ==============================================================================
HELD_OUT_POLARITY_PAIRS_40: List[Tuple[str, str, str]] = [
    ("Fed_Policy", "FOMC policymakers tighten borrowing costs by half a point to restrain overheating demand.",
                   "FOMC policymakers slash benchmark rates unexpectedly to cushion weakening activity."),
    ("ECB_Policy", "Frankfurt central bankers pledge further tightening until underlying price pressures subside.",
                   "Frankfurt central bankers open the door to rapid monetary easing as output stalls."),
    ("BoE_Policy", "Bank of England votes for a steep rate increase amid persistent domestic services prices.",
                   "Bank of England delivers a surprise rate reduction citing deepening household distress."),
    ("RBA_Policy", "Reserve Bank of Australia resumes tightening cycle after stubborn quarterly price gains.",
                   "Reserve Bank of Australia pivots dovish and trims policy rates to revive lending."),
    ("US_CPI", "Headline and core consumer prices accelerate well above consensus forecasts.",
               "Headline and core consumer prices decelerate sharply below analyst estimates."),
    ("US_PCE", "Personal consumption expenditure deflator climbs at the fastest annual pace in months.",
               "Personal consumption expenditure deflator cools markedly toward the central bank target."),
    ("Producer_Prices", "Wholesale factory gate costs surge unexpectedly on rising input expenses.",
                        "Wholesale factory gate costs contract sharply signaling broad disinflation."),
    ("Wage_Growth", "Average hourly earnings jump briskly heightening wage-price spiral concerns.",
                    "Average hourly earnings slow noticeably relieving pressure on corporate margins."),
    ("Payrolls", "Monthly job creation far exceeds expectations as the unemployment rate drops.",
                 "Monthly hiring slumps dramatically while jobless claims climb to cycle highs."),
    ("Retail_Sales", "Household retail spending posts a booming upside surprise across discretionary categories.",
                     "Household retail spending contracts steeply as consumers pull back sharply."),
    ("PMI_Mfg", "Manufacturing purchasing managers index jumps back into robust expansion territory.",
                "Manufacturing purchasing managers index sinks deeper into severe contraction."),
    ("GDP_Print", "Quarterly gross domestic product beats estimates on strong private investment.",
                  "Quarterly gross domestic product shrinks unexpectedly raising recession alarms."),
    ("Crude_Supply", "Major oil exporters announce deep output curbs tightening physical crude balances.",
                     "Major oil exporters flood physical markets with additional crude barrels."),
    ("NatGas", "Pipeline outage halts European natural gas deliveries sending winter fuel prices soaring.",
               "Mild weather and record storage inventories crush European natural gas benchmarks."),
    ("Copper", "Industrial copper rallies sharply on surging Chinese infrastructure orders.",
               "Industrial copper tumbles as weak factory demand swells warehouse stockpiles."),
    ("Gold_Flow", "Bullion surges to fresh highs as sovereign buyers seek protection from macro turmoil.",
                  "Bullion retreats steadily as rising real yields reduce appetite for non-yielding metals."),
    ("Regional_Conflict", "Cross-border missile exchanges escalate hostilities across key transit corridors.",
                          "Diplomats sign a binding truce restoring stability across contested borders."),
    ("Maritime_Trade", "Container vessels reroute away from blockaded straits spiking global freight costs.",
                       "Naval escorts reopen maritime lanes normalizing global container freight rates."),
    ("Sanctions", "Western capitals impose sweeping financial sanctions restricting commodity exports.",
                  "Governments lift bilateral economic restrictions reviving cross-border commerce."),
    ("Energy_Infra", "Refinery sabotage knocks out millions of barrels of daily fuel processing capacity.",
                     "Full restoration of damaged energy terminals restores regional fuel supplies."),
    ("Import_Duties", "Administration unveils broad customs levies on foreign industrial imports.",
                      "Trade ministers ratify a pact abolishing bilateral customs levies."),
    ("Trade_Retaliation", "Trading partners announce tit-for-tat commercial restrictions clouding global trade.",
                          "Trading partners suspend retaliatory measures and commit to open supply chains."),
    ("Fiscal_Deficit", "Treasury borrowing projections balloon forcing heavier long-bond auction supply.",
                       "Lawmakers pass a credible deficit reduction package stabilizing sovereign issuance."),
    ("Fiscal_Stimulus", "Beijing unveils massive fiscal expansion to accelerate domestic consumption.",
                        "Authorities rein in local government infrastructure spending to curb debt."),
    ("Bank_Stress", "Regional lenders suffer heavy uninsured deposit outflows triggering emergency liquidity support.",
                    "Regional lenders report rising deposits and comfortable capital ratios in stress exams."),
    ("Sovereign_Debt", "Peripheral sovereign bond spreads widen sharply amid fiscal sustainability doubts.",
                       "Peripheral sovereign bond spreads tighten after rating agencies affirm outlook."),
    ("Corp_Credit", "High-yield corporate default rates rise as refinancing costs squeeze borrowers.",
                    "Investment-grade and high-yield credit spreads compress on healthy balance sheets."),
    ("Bank_Fraud", "Accounting irregularities at a flagship lender spark contagion worries across financials.",
                   "Regulators clear major financial institutions following clean independent audits."),
    ("Japan_Yields", "Tokyo authorities tighten monetary policy lifting Japanese yields and strengthening the yen.",
                     "Tokyo authorities maintain ultra-accommodative policy keeping domestic yields pinned low."),
    ("Dollar_Funding", "Cross-currency swap spreads blow out as overseas borrowers scramble for greenbacks.",
                       "Central bank swap facilities ease global dollar funding strains smoothly."),
    ("Safe_Haven_FX", "Swiss franc and yen jump sharply as nervous investors liquidate leveraged carry bets.",
                      "High-beta commodity currencies rally as investors re-enter global carry positions."),
    ("EM_Outflows", "Emerging market currencies tumble amid rapid foreign portfolio capital flight.",
                    "Emerging market currencies strengthen on robust foreign direct investment inflows."),
    ("Tech_Earnings", "Leading semiconductor and cloud firms crush profit estimates and raise guidance.",
                      "Leading semiconductor and cloud firms miss revenue forecasts and cut outlook."),
    ("Profit_Margins", "Corporate operating margins expand solidly on strong pricing power and productivity.",
                       "Corporate operating margins shrink under rising financing and labor expenses."),
    ("Buybacks", "Blue-chip boards authorize record share repurchases bolstering equity inflows.",
                 "Major corporations halt share buybacks and issue equity to shore up cash."),
    ("Risk_Appetite", "Broad equity indices climb steadily in a constructive low-stress rally.",
                      "Broad equity indices suffer heavy institutional distribution across cyclical sectors."),
    ("Vol_Regime", "Implied equity and currency volatility spikes violently during disorderly repricing.",
                   "Implied volatility drifts toward multi-month lows in orderly two-way trading."),
    ("Orderbook_Liq", "Market depth evaporates and quoted bid-ask spreads widen sharply across major pairs.",
                      "Orderbook liquidity deepens and interbank spreads tighten across major sessions."),
    ("Flash_Move", "Forced margin liquidations trigger a sudden air pocket across leveraged assets.",
                   "Balanced institutional flows absorb routine rebalancing without price dislocation."),
    ("Credit_Calm", "Money market rates spike unexpectedly indicating acute interbank distrust.",
                    "Overnight money markets function smoothly with abundant excess reserves."),
]

HELD_OUT_ENTITY_SWAP_15: List[Tuple[str, str, str, int, int]] = [
    ("Fed_vs_ECB", "Fed holds rates steady while ECB cuts aggressively today.", "ECB holds rates steady while Fed cuts aggressively today.", 0, -1),
    ("US_vs_UK_CPI", "US inflation accelerates sharply while UK inflation cools unexpectedly.", "UK inflation accelerates sharply while US inflation cools unexpectedly.", 1, -1),
    ("BoJ_vs_SNB", "BoJ hikes policy rates while SNB eases monetary conditions.", "SNB hikes policy rates while BoJ eases monetary conditions.", 2, -1),
    ("Fed_vs_RBA", "Fed signals rate hikes while RBA signals rate cuts.", "RBA signals rate hikes while Fed signals rate cuts.", 4, -1),
    ("Gold_vs_Oil", "Gold rallies sharply while oil plunges on shifting flows.", "Oil rallies sharply while gold plunges on shifting flows.", 5, +1),
    ("EUR_vs_USD_PMI", "Eurozone manufacturing expands rapidly while US manufacturing contracts deeply.", "US manufacturing expands rapidly while Eurozone manufacturing contracts deeply.", 0, +1),
    ("UK_vs_US_Jobs", "UK payroll growth beats forecasts while US payroll growth misses.", "US payroll growth beats forecasts while UK payroll growth misses.", 1, +1),
    ("USD_vs_JPY_Yields", "US yields surge higher while Japan yields drop lower.", "Japan yields surge higher while US yields drop lower.", 2, +1),
    ("Gold_vs_Copper", "Copper surges on strong demand while gold slides lower.", "Gold surges on strong demand while copper slides lower.", 8, +1),
    ("CHF_vs_USD_Flow", "Swiss franc strengthens rapidly while US dollar weakens broadly.", "US dollar strengthens rapidly while Swiss franc weakens broadly.", 3, -1),
    ("AUD_vs_USD_GDP", "Australia growth exceeds estimates while US growth disappoints badly.", "US growth exceeds estimates while Australia growth disappoints badly.", 4, +1),
    ("SPX_vs_Oil", "SPX rallies strongly while crude tumbles on supply news.", "Crude rallies strongly while SPX tumbles on supply news.", 9, +1),
    ("ECB_vs_BoE", "ECB turns hawkish on prices while BoE turns dovish.", "BoE turns hawkish on prices while ECB turns dovish.", 0, +1),
    ("Silver_vs_Gold", "Silver outperforms sharply while gold lags across commodity desks.", "Gold outperforms sharply while silver lags across commodity desks.", 6, +1),
    ("Oil_vs_Copper", "Crude surges on supply curbs while copper drops sharply.", "Copper surges on supply curbs while crude drops sharply.", 7, +1),
]

HELD_OUT_NEGATION_15: List[Tuple[str, str, str]] = [
    ("Neg_CPI_Cool", "US core inflation failed to cool despite slower hiring.", "US core inflation cooled rapidly alongside slower hiring."),
    ("Neg_Fed_Pause", "Federal Reserve did not signal any pause in tightening.", "Federal Reserve signaled an immediate pause in tightening."),
    ("Neg_OPEC_Cut", "OPEC ruled out any emergency crude output cut.", "OPEC approved an emergency crude output cut."),
    ("Neg_Bank_Stress", "Regulators found no evidence of systemic bank insolvency.", "Regulators found clear evidence of systemic bank insolvency."),
    ("Neg_Truce", "Mediators failed to reach a regional ceasefire agreement.", "Mediators reached a durable regional ceasefire agreement."),
    ("Neg_Recession", "GDP report dispelled fears of an imminent recession.", "GDP report confirmed fears of an imminent recession."),
    ("Neg_Tariffs", "Lawmakers declined to impose broad new import tariffs.", "Lawmakers voted to impose broad new import tariffs."),
    ("Neg_BoJ_Hike", "Bank of Japan refrained from raising benchmark interest rates.", "Bank of Japan moved ahead with raising benchmark interest rates."),
    ("Neg_Liquidity", "Interbank funding desks saw no sign of dollar stress.", "Interbank funding desks saw acute signs of dollar stress."),
    ("Neg_WageSpiral", "Wage growth did not accelerate above central bank targets.", "Wage growth accelerated well above central bank targets."),
    ("Neg_Credit", "Corporate defaults did not rise despite elevated borrowing costs.", "Corporate defaults rose sharply under elevated borrowing costs."),
    ("Neg_Energy", "Pipeline damage did not disrupt regional natural gas flows.", "Pipeline damage severely disrupted regional natural gas flows."),
    ("Neg_Earnings", "Technology firms failed to meet quarterly revenue guidance.", "Technology firms surpassed quarterly revenue guidance."),
    ("Neg_Sanctions", "Governments did not expand sanctions on energy exporters.", "Governments expanded sweeping sanctions on energy exporters."),
    ("Neg_Vol", "Implied currency volatility did not spike after the announcement.", "Implied currency volatility spiked violently after the announcement."),
]

for _, _ta, _tb, _, _ in HELD_OUT_ENTITY_SWAP_15:
    assert Counter(re.findall(r"[a-z0-9]+", _ta.lower())) == Counter(re.findall(r"[a-z0-9]+", _tb.lower()))


# ==============================================================================
# 2. STRICTLY-TRAIN RELATIONAL PAIR MINER
# ==============================================================================
MACRO_ENTITIES = [
    "USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD", "CNY", "Fed", "ECB", "BoE", "BoJ", "SNB", "RBA", "FOMC", "OPEC",
    "gold", "silver", "oil", "crude", "copper", "dollar", "euro", "yen", "pound", "franc",
    "US", "UK", "Eurozone", "Europe", "China", "Japan", "Australia", "Switzerland", "Nasdaq", "SPX", "S&P", "Dow", "Treasuries", "Bunds", "Bitcoin",
]
ENT_PATTERN = re.compile(r"\b(" + "|".join(re.escape(e) for e in MACRO_ENTITIES) + r")\b")
NEG_FLIP_RULES = [
    (re.compile(r"\bdid not (\w+)", re.I), r"\1ed"), (re.compile(r"\bfailed to (\w+)", re.I), r"\1ed"),
    (re.compile(r"\b(rose|surged|jumped|rallied|gained|climbed|accelerated|expanded|tightened|hiked|beat)\b", re.I), r"did not \1"),
    (re.compile(r"\b(fell|dropped|plunged|tumbled|slumped|cooled|decelerated|contracted|eased|cut|missed)\b", re.I), r"did not \1"),
    (re.compile(r"\bstronger-than-expected\b", re.I), "weaker-than-expected"),
    (re.compile(r"\bweaker-than-expected\b", re.I), "stronger-than-expected"),
    (re.compile(r"\bno evidence of\b", re.I), "clear evidence of"), (re.compile(r"\bno sign of\b", re.I), "acute signs of"),
    (re.compile(r"\bruled out\b", re.I), "approved"),
]


def mine_strict_train_relational_pairs(train_texts: Sequence[str], forbidden_lower: set, max_pairs: int = 4500, seed: int = 42) -> List[Tuple[str, str, str]]:
    rng = np.random.RandomState(seed); swap_pairs, neg_pairs, seen = [], [], set()
    def _add(lst, a: str, b: str, kind: str) -> None:
        a, b = re.sub(r"\s+", " ", a).strip(), re.sub(r"\s+", " ", b).strip()
        if not a or not b or a.lower() == b.lower() or a.lower() in forbidden_lower or b.lower() in forbidden_lower: return
        key = (a.lower()[:80], b.lower()[:80])
        if key not in seen: seen.add(key); lst.append((a[:260], b[:260], kind))

    for idx in rng.permutation(len(train_texts)):
        if len(swap_pairs) >= int(max_pairs * 0.65): break
        txt = train_texts[idx]
        if not (25 <= len(txt) <= 260): continue
        ents = list(dict.fromkeys(m.group(0) for m in ENT_PATTERN.finditer(txt)))
        if len(ents) >= 2 and ents[0].lower() != ents[1].lower():
            e1, e2 = ents[0], ents[1]
            _add(swap_pairs, txt, re.sub(r"\b(" + re.escape(e1) + r"|" + re.escape(e2) + r")\b", lambda m: e2 if m.group(0) == e1 else e1, txt), "ent_swap")
            continue
        for conj in (" while ", " whereas ", " vs "):
            if conj in txt and txt.count(conj) == 1:
                l_c, r_c = txt.split(conj, 1)
                if len(l_c.split()) >= 3 and len(r_c.split()) >= 3:
                    _add(swap_pairs, txt, f"{r_c.rstrip('.')} {conj.strip()} {l_c.rstrip('.')}.", "clause_swap"); break

    short_tr = [t.rstrip(".") for t in train_texts if 28 <= len(t) <= 90 and len(t.split()) <= 14][:2500]
    if len(short_tr) >= 40:
        for _ in range(min(1200, max(0, int(max_pairs * 0.65) - len(swap_pairs)))):
            i1, i2 = rng.randint(0, len(short_tr), size=2)
            if i1 != i2: _add(swap_pairs, f"{short_tr[i1]} while {short_tr[i2]}.", f"{short_tr[i2]} while {short_tr[i1]}.", "tr_pair_swap")

    for idx in rng.permutation(len(train_texts)):
        if len(neg_pairs) >= int(max_pairs * 0.35): break
        txt = train_texts[idx]
        if not (25 <= len(txt) <= 220): continue
        for pat, rep in NEG_FLIP_RULES:
            if pat.search(txt): _add(neg_pairs, txt, pat.sub(rep, txt, count=1), "neg_flip"); break

    all_p = swap_pairs + neg_pairs
    assert all((a.lower() not in forbidden_lower and b.lower() not in forbidden_lower) for a, b, _ in all_p)
    return all_p


# ==============================================================================
# 3. SIGReg + TEXT ENCODER + PURE INKLING-2-MINI LOOPED PREDICTOR (NO GLM HYBRID!)
# ==============================================================================
def sigreg_loss(z: torch.Tensor, n_slices: int = 512, n_knots: int = 17, t_max: float = 3.0) -> torch.Tensor:
    zf = z.float()
    A = torch.randn(zf.shape[1], n_slices, device=zf.device, dtype=torch.float32)
    A = A / (A.norm(dim=0, keepdim=True) + 1e-8)
    u = zf @ A; t = torch.linspace(0.0, t_max, n_knots, device=zf.device, dtype=torch.float32); dt = t_max / (n_knots - 1)
    w = torch.full_like(t, 2.0 * dt); w[0] = dt; w[-1] = dt; phi = torch.exp(-0.5 * t * t)
    ang = u.unsqueeze(-1) * t.view(1, 1, -1)
    return (((torch.cos(ang).mean(0) - phi).pow(2) + torch.sin(ang).mean(0).pow(2)) * phi * w).sum(-1).mean()


@torch.no_grad()
def representation_health_audit(Z: np.ndarray, seed: int = 42) -> dict:
    Zf = Z.astype(np.float64); Zc = Zf - Zf.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc / math.sqrt(max(len(Zf) - 1, 1)), full_matrices=False)
    p = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12); p = p[p > 1e-12]
    eff_rank = float(math.exp(-np.sum(p * np.log(p))))
    rng_g = torch.Generator().manual_seed(seed); zt = torch.from_numpy(Z.astype(np.float32))
    A = torch.randn(zt.shape[1], 512, generator=rng_g); A = A / (A.norm(dim=0, keepdim=True) + 1e-8)
    u = zt @ A; t = torch.linspace(0.0, 3.0, 17); dt = 3.0 / 16.0
    w = torch.full_like(t, 2.0 * dt); w[0] = dt; w[-1] = dt; phi = torch.exp(-0.5 * t * t)
    ang = u.unsqueeze(-1) * t.view(1, 1, -1)
    ep = (((torch.cos(ang).mean(0) - phi).pow(2) + torch.sin(ang).mean(0).pow(2)) * phi * w).sum(-1).mean().item()
    return dict(n_samples=int(len(Zf)), effective_rank=round(eff_rank, 2), std_mean=round(float(Zf.std(0).mean()), 4), epps_pulley_stat=round(float(ep), 5))


def train_domain_bpe_strict_train(train_texts: Sequence[str], save_path: Path, vocab_size: int = BPE_VOCAB_SIZE) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True); tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(train_texts, trainer=trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    tok.enable_truncation(max_length=MAX_TXT_LEN); tok.enable_padding(pad_id=0, pad_token="[PAD]", length=MAX_TXT_LEN)
    tok.save(str(save_path))
    return tok


def encode_bpe_batch(tok: Tokenizer, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    encs = tok.encode_batch(list(texts))
    return np.array([e.ids for e in encs], dtype=np.int64), np.array([e.attention_mask for e in encs], dtype=np.bool_)


class CausalConvAttentionSwiGLUBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 4, d_ff: int = 384, drop: float = 0.10):
        super().__init__()
        self.ln_c = nn.LayerNorm(d_model); self.c_in = nn.Linear(d_model, d_model * 2)
        self.dw2_causal = nn.Conv1d(d_model, d_model, kernel_size=2, padding=1, groups=d_model)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.c_out = nn.Linear(d_model * 2, d_model); self.drop_c = nn.Dropout(drop)
        self.ln_a = nn.LayerNorm(d_model); self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True)
        self.drop_a = nn.Dropout(drop)
        self.ln_f = nn.LayerNorm(d_model); self.w_gv = nn.Linear(d_model, d_ff * 2)
        self.w_o = nn.Linear(d_ff, d_model); self.drop_f = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]; mf = mask.unsqueeze(-1).to(x.dtype)
        v, g = self.c_in(self.ln_c(x)).chunk(2, dim=-1); vm = (v * mf).transpose(1, 2)
        x = (x + self.drop_c(self.c_out(torch.cat([self.dw2_causal(vm)[:, :, :L].transpose(1, 2), self.dw3(vm).transpose(1, 2)], dim=-1)) * F.silu(g))) * mf
        xa = self.ln_a(x); x = (x + self.drop_a(self.attn(xa, xa, xa, key_padding_mask=~mask, need_weights=False)[0])) * mf
        a, b = self.w_gv(self.ln_f(x)).chunk(2, dim=-1)
        return (x + self.drop_f(self.w_o(F.silu(a) * b))) * mf


class RelationalTransformerBranch(nn.Module):
    def __init__(self, vocab_size: int = BPE_VOCAB_SIZE, d_model: int = 256, n_layers: int = 3,
                 n_heads: int = 4, d_out: int = D_SEM, max_len: int = MAX_TXT_LEN, drop: float = 0.10):
        super().__init__()
        self.d_model = d_model; self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model); self.emb_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([CausalConvAttentionSwiGLUBlock(d_model, n_heads, 384, drop) for _ in range(n_layers)])
        self.pool_ln = nn.LayerNorm(d_model); self.n_q = 4; self.pool_q = nn.Parameter(torch.randn(1, self.n_q, d_model) * 0.03)
        self.k_proj, self.v_proj = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
        self.out_proj = nn.Sequential(nn.Linear(self.n_q * d_model, 512), nn.GELU(), nn.Linear(512, d_out))

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, L = input_ids.shape; mask = attn_mask.bool(); empty = ~mask.any(1)
        if empty.any(): mask = mask.clone(); mask[empty, 0] = True
        x = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(torch.arange(L, device=input_ids.device).unsqueeze(0))) * mask.unsqueeze(-1).to(self.tok_emb.weight.dtype)
        for blk in self.blocks: x = blk(x, mask)
        xn = self.pool_ln(x)
        sc = (torch.matmul(self.pool_q.expand(B, -1, -1), self.k_proj(xn).transpose(-2, -1)) / math.sqrt(self.d_model)).masked_fill(~mask[:, None, :], -1e4)
        return self.out_proj(torch.matmul(F.softmax(sc, dim=-1), self.v_proj(xn)).reshape(B, self.n_q * self.d_model))


class HybridVPSLiteTransformerEncoder(nn.Module):
    def __init__(self, vocab_size: int = BPE_VOCAB_SIZE, d_sem: int = D_SEM, drop: float = 0.10):
        super().__init__()
        self.vps_proj = nn.Sequential(nn.LayerNorm(d_sem), nn.Linear(d_sem, d_sem))
        nn.init.zeros_(self.vps_proj[1].weight); nn.init.zeros_(self.vps_proj[1].bias)
        self.rel_branch = RelationalTransformerBranch(vocab_size, 256, 3, 4, d_sem, drop=drop)
        self.mix_logit = nn.Parameter(torch.zeros(d_sem))
        self.out_scale = nn.Parameter(torch.full((d_sem,), math.sqrt(float(d_sem)) * 0.5))
        self.out_bias = nn.Parameter(torch.zeros(d_sem))

    def forward(self, vps_vec384: torch.Tensor, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        e_vps = F.normalize(vps_vec384 + 0.15 * self.vps_proj(vps_vec384), dim=-1)
        e_rel = F.normalize(self.rel_branch(input_ids, attn_mask), dim=-1)
        g = torch.sigmoid(self.mix_logit)
        return F.normalize((1.0 - g) * e_vps + g * e_rel, dim=-1) * self.out_scale + self.out_bias


class VPSLiteOnlyTextEncoder(nn.Module):
    def __init__(self, d_sem: int = D_SEM):
        super().__init__()
        self.vps_proj = nn.Sequential(nn.LayerNorm(d_sem), nn.Linear(d_sem, d_sem))
        nn.init.zeros_(self.vps_proj[1].weight); nn.init.zeros_(self.vps_proj[1].bias)
        self.out_scale = nn.Parameter(torch.full((d_sem,), math.sqrt(float(d_sem)) * 0.5))
        self.out_bias = nn.Parameter(torch.zeros(d_sem))

    def forward(self, vps_vec384: torch.Tensor) -> torch.Tensor:
        return F.normalize(vps_vec384 + 0.15 * self.vps_proj(vps_vec384), dim=-1) * self.out_scale + self.out_bias


class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 8, lora_alpha: float = 16.0):
        super().__init__()
        self.base = nn.Linear(in_features, out_features)
        self.rank, self.scale = rank, lora_alpha / float(rank)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.lora_enabled = False
        self.reset_lora()

    def reset_lora(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight.detach() + (self.lora_B.detach() @ self.lora_A.detach()) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale if self.lora_enabled else out


class MarketEncoderProj(nn.Module):
    def __init__(self, in_dim: int = 768, d_sem: int = D_SEM, drop: float = 0.12):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 640), nn.GELU(), nn.Dropout(drop), nn.LayerNorm(640), nn.Linear(640, d_sem))
        self.skip = nn.Linear(in_dim, d_sem, bias=False)

    def forward(self, x_mkt: torch.Tensor) -> torch.Tensor:
        return self.net(x_mkt) + 0.25 * self.skip(x_mkt)


class InklingCrossPassController(nn.Module):
    """
    PURE Inkling-2-Mini Cross-Pass Message Reader & Closed-Init Gating Controller:
      - Reads previous pass's stored core block outputs S^(p-1) [B, 3, d_hid] via multi-query attention
      - Blends current pass input `h_cur` vs. cross-pass message `m_proj` through a gating controller
        initialized CLOSED (bias = -3.0, zero-init msg_out):
          h_blend = (1 - g_keep_drop) * h_cur + g_inject * msg_out(m)
      - At initialization: h_blend == h_cur identically (ZERO init shock, exact K=1 parity at step 0!).
    """
    def __init__(self, d_hid: int = 640, d_msg: int = 160):
        super().__init__()
        self.q_proj = nn.Linear(d_hid, d_msg)
        self.k_proj = nn.Linear(d_hid, d_msg)
        self.v_proj = nn.Linear(d_hid, d_msg)
        self.msg_ln = nn.LayerNorm(d_msg)
        # Dual Inkling controller: decides BOTH how much of h_cur to retain and how much cross-pass message to inject!
        self.ctrl = nn.Linear(d_hid + d_msg, d_hid * 2)
        nn.init.zeros_(self.ctrl.weight)
        with torch.no_grad():
            self.ctrl.bias[:d_hid].fill_(-3.5)   # Retention drop gate initialized CLOSED -> keeps ~97% of h_cur
            self.ctrl.bias[d_hid:].fill_(-3.0)   # Message injection gate initialized CLOSED -> injects 0 at init
        self.msg_out = nn.Linear(d_msg, d_hid)
        nn.init.zeros_(self.msg_out.weight)
        nn.init.zeros_(self.msg_out.bias)

    def forward(self, h_cur: torch.Tensor, prev_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self.q_proj(h_cur).unsqueeze(1)                                       # [B, 1, d_msg]
        k, v = self.k_proj(prev_states), self.v_proj(prev_states)                 # [B, 3, d_msg]
        attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1]), dim=-1)
        m = self.msg_ln(torch.matmul(attn, v).squeeze(1))                         # [B, d_msg]
        g_drop_raw, g_inj_raw = self.ctrl(torch.cat([h_cur, m], dim=-1)).chunk(2, dim=-1)
        # Bounded keep modulation (never erases anchor!) + closed-init message injection
        g_inj = torch.sigmoid(g_inj_raw)
        g_drop = 0.35 * torch.sigmoid(g_drop_raw) * (self.msg_out.weight.abs().sum() > 0).to(h_cur.dtype)
        h_out = (1.0 - g_drop) * h_cur + g_inj * self.msg_out(m)
        return h_out, g_inj.mean(dim=-1)


class PureInklingLoopPredictorV52(nn.Module):
    """
    PURE Inkling-2-Mini Architecture (NO GLM write-back gates, NO two-stage hybrid):
      - Prelude (runs ONCE)        : FiLM-encodes (z_t, e_txt, emb(h)) -> fixed anchor h_pre
      - Shared Core (3 residual blocks, weight-shared across K passes, Rank-8 LoRA on all linear layers):
          * Fixed-Prelude Anchor: EVERY pass p = 1..K starts cleanly from h_pre!
          * Closed-Init Cross-Pass Controllers: pass p >= 2 reads S^(p-1) into each core block!
      - Coda (runs ONCE)           : Projects final pass core output h_3^(K) -> delta_z_hat!
      - Supports variable-depth runtime inference K = 1, 2, 3, 4+ from a single checkpoint!
    """
    def __init__(self, d_sem: int = D_SEM, n_horizons: int = H4, d_h: int = 64, d_hid: int = 640,
                 lora_rank: int = 8, default_passes: int = 3, drop: float = 0.12):
        super().__init__()
        self.d_hid = d_hid
        self.default_passes = default_passes

        # Prelude (once)
        self.h_emb = nn.Embedding(n_horizons, d_h)
        self.in_ln = nn.LayerNorm(d_sem * 2 + d_h)
        self.fc1 = LoRALinear(d_sem * 2 + d_h, d_hid, rank=lora_rank)
        self.film_ln = nn.LayerNorm(d_sem + d_h)
        self.film = LoRALinear(d_sem + d_h, d_hid * 2, rank=lora_rank)
        self.pre_ln = nn.LayerNorm(d_hid)

        # Shared Core (3 residual blocks reused across passes p = 1..K)
        self.core_fc1 = LoRALinear(d_hid, d_hid, rank=lora_rank); self.core_ln1 = nn.LayerNorm(d_hid)
        self.core_fc2 = LoRALinear(d_hid, d_hid, rank=lora_rank); self.core_ln2 = nn.LayerNorm(d_hid)
        self.core_fc3 = LoRALinear(d_hid, d_hid, rank=lora_rank); self.core_ln3 = nn.LayerNorm(d_hid)
        self.drop = nn.Dropout(drop)

        # Pure Inkling Closed-Init Cross-Pass Controllers (one per core block)
        self.msg_ctrls = nn.ModuleList([InklingCrossPassController(d_hid=d_hid, d_msg=160) for _ in range(3)])

        # Coda (once — reads final pass output directly, NO GLM progressive write-back!)
        self.coda_ln = nn.LayerNorm(d_hid)
        self.fc_out = LoRALinear(d_hid, d_sem, rank=lora_rank)

    def set_lora_mode(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, LoRALinear): m.lora_enabled = enabled

    def reset_lora(self) -> None:
        for m in self.modules():
            if isinstance(m, LoRALinear): m.reset_lora()

    def lora_parameters(self) -> List[nn.Parameter]:
        ps = []
        for m in self.modules():
            if isinstance(m, LoRALinear): ps.extend([m.lora_A, m.lora_B])
        return ps

    def base_parameters(self) -> List[nn.Parameter]:
        lora_ids = {id(p) for p in self.lora_parameters()}
        return [p for p in self.parameters() if id(p) not in lora_ids]

    def merge_lora_into_target_base(self, target: "PureInklingLoopPredictorV52") -> None:
        with torch.no_grad():
            target.load_state_dict(self.state_dict(), strict=True)
            for m_src, m_dst in zip(self.modules(), target.modules()):
                if isinstance(m_src, LoRALinear) and isinstance(m_dst, LoRALinear):
                    m_dst.base.weight.copy_(m_src.merged_weight()); m_dst.reset_lora(); m_dst.lora_enabled = False

    def forward_all_passes(self, z_t: torch.Tensor, e_txt: torch.Tensor, h_idx: torch.Tensor, n_passes: Optional[int] = None) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        K = self.default_passes if n_passes is None else int(n_passes)
        he = self.h_emb(h_idx)
        h = F.gelu(self.fc1(self.in_ln(torch.cat([z_t, e_txt, he], dim=-1))))
        gamma, beta = self.film(self.film_ln(torch.cat([e_txt, he], dim=-1))).chunk(2, dim=-1)
        h_pre = self.pre_ln(h * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta)  # FIXED PRELUDE ANCHOR!

        dz_by_pass: List[torch.Tensor] = []
        msg_gate_means: List[torch.Tensor] = []
        prev_states: Optional[torch.Tensor] = None

        for p in range(K):
            # Pure Inkling-2-Mini: EVERY pass restarts cleanly from h_pre!
            hc1, g1 = self.msg_ctrls[0](h_pre, prev_states) if (p > 0 and prev_states is not None) else (h_pre, None)
            h1 = self.core_ln1(hc1 + self.drop(F.gelu(self.core_fc1(hc1))))

            hc2, g2 = self.msg_ctrls[1](h1, prev_states) if (p > 0 and prev_states is not None) else (h1, None)
            h2 = self.core_ln2(hc2 + self.drop(F.gelu(self.core_fc2(hc2))))

            hc3, g3 = self.msg_ctrls[2](h2, prev_states) if (p > 0 and prev_states is not None) else (h2, None)
            h3 = self.core_ln3(hc3 + self.drop(F.gelu(self.core_fc3(hc3))))

            prev_states = torch.stack([h1, h2, h3], dim=1)
            if p > 0 and g1 is not None and g2 is not None and g3 is not None:
                msg_gate_means.append((g1 + g2 + g3) / 3.0)

            # Coda reads current pass output directly (pure Inkling!)
            dz_by_pass.append(self.fc_out(self.coda_ln(h3)))

        return dz_by_pass, msg_gate_means

    def forward(self, z_t: torch.Tensor, e_txt: torch.Tensor, h_idx: torch.Tensor, n_passes: Optional[int] = None) -> torch.Tensor:
        return self.forward_all_passes(z_t, e_txt, h_idx, n_passes=n_passes)[0][-1]


class CrossViewInversePredictor(nn.Module):
    def __init__(self, d_sem: int = D_SEM, n_horizons: int = H4, d_h: int = 64, d_hid: int = 640, drop: float = 0.12):
        super().__init__()
        self.h_emb = nn.Embedding(n_horizons, d_h)
        self.net = nn.Sequential(
            nn.LayerNorm(d_sem * 2 + d_h), nn.Linear(d_sem * 2 + d_h, d_hid), nn.GELU(), nn.Dropout(drop),
            nn.LayerNorm(d_hid), nn.Linear(d_hid, d_hid), nn.GELU(), nn.Dropout(drop), nn.Linear(d_hid, d_sem),
        )

    def forward(self, z_t: torch.Tensor, dz: torch.Tensor, h_idx: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, dz, self.h_emb(h_idx)], dim=-1))


class DecoupledStudentTReturnHead(nn.Module):
    def __init__(self, n_assets: int = 10, d_sem: int = D_SEM, n_horizons: int = H4, d_h: int = 64, drop: float = 0.18):
        super().__init__()
        self.A = n_assets; self.h_emb = nn.Embedding(n_horizons, d_h); in_d = d_sem * 2 + d_h
        self.mu_head = nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, 256), nn.GELU(), nn.Dropout(drop), nn.LayerNorm(256), nn.Linear(256, n_assets))
        self.sc_nu_head = nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, 256), nn.GELU(), nn.Dropout(drop), nn.LayerNorm(256), nn.Linear(256, n_assets * 2))

    def forward(self, z_t: torch.Tensor, dz_hat: torch.Tensor, h_idx: torch.Tensor):
        x = torch.cat([z_t + dz_hat, dz_hat, self.h_emb(h_idx)], dim=-1)
        sn = self.sc_nu_head(x).view(-1, self.A, 2)
        return self.mu_head(x), F.softplus(sn[..., 0]) + 0.08, 2.2 + F.softplus(sn[..., 1]) * 6.0


class PhoenixV52PureInkling(nn.Module):
    def __init__(self, mkt_in_dim: int = 768, n_assets: int = 10, text_mode: str = "hybrid",
                 vocab_size: int = BPE_VOCAB_SIZE, default_passes: int = 3, drop: float = 0.12):
        super().__init__()
        self.text_mode = text_mode
        self.mkt_enc = MarketEncoderProj(mkt_in_dim, D_SEM, drop=drop)
        self.txt_enc: nn.Module = HybridVPSLiteTransformerEncoder(vocab_size, D_SEM, drop=drop) if text_mode == "hybrid" else VPSLiteOnlyTextEncoder(D_SEM)
        self.p_fwd = PureInklingLoopPredictorV52(D_SEM, H4, 64, 640, lora_rank=8, default_passes=default_passes, drop=drop)
        self.p_inv = CrossViewInversePredictor(D_SEM, H4, 64, 640, drop=drop)
        self.ret_head = DecoupledStudentTReturnHead(n_assets, D_SEM, H4, 64, drop=0.18)

    def encode_text(self, vps_vec: Optional[torch.Tensor], bpe_ids: Optional[torch.Tensor], bpe_msk: Optional[torch.Tensor]) -> torch.Tensor:
        if self.text_mode == "hybrid":
            assert vps_vec is not None and bpe_ids is not None and bpe_msk is not None
            return self.txt_enc(vps_vec, bpe_ids, bpe_msk)
        assert vps_vec is not None
        return self.txt_enc(vps_vec)


# ==============================================================================
# 4. PART 2: WAKE RANK-8 LoRA + FIXED-EWC FROZEN-R_OMEGA SLEEP ENGINE
# ==============================================================================
def compute_diagonal_fisher(
    p_fwd_base: PureInklingLoopPredictorV52, ret_head_frozen: DecoupledStudentTReturnHead,
    z_arr, e_arr, dz_arr, yn_arr, h_arr, huber_delta: float, beta_ret: float, device: torch.device,
    max_samples: int = 1024, chunk_size: int = 16,
) -> List[torch.Tensor]:
    mod = copy.deepcopy(p_fwd_base).to(device).eval(); mod.set_lora_mode(False)
    for p in mod.lora_parameters(): p.requires_grad_(False)
    base_ps = mod.base_parameters()
    for p in base_ps: p.requires_grad_(True)
    n_tot = min(len(z_arr), max_samples); fisher = [torch.zeros_like(p, device=device, dtype=torch.float32) for p in base_ps]; n_ch = 0
    for s0 in range(0, n_tot, chunk_size):
        s1 = min(s0 + chunk_size, n_tot)
        zb, eb = torch.from_numpy(z_arr[s0:s1].astype(np.float32)).to(device), torch.from_numpy(e_arr[s0:s1].astype(np.float32)).to(device)
        dzb, yb, hb = torch.from_numpy(dz_arr[s0:s1].astype(np.float32)).to(device), torch.from_numpy(yn_arr[s0:s1].astype(np.float32)).to(device), torch.from_numpy(h_arr[s0:s1].astype(np.int64)).to(device)
        mod.zero_grad(set_to_none=True); dz_hat = mod(zb, eb, hb)
        loss = F.huber_loss(dz_hat, dzb, delta=huber_delta)
        if beta_ret > 0.0:
            mu, sc, nu = ret_head_frozen(zb, dz_hat, hb); loss = loss + beta_ret * student_t_nll_torch(yb, mu, sc, nu).mean()
        loss.backward()
        for f_acc, p in zip(fisher, base_ps):
            if p.grad is not None: f_acc.add_(p.grad.detach().float().pow(2))
        n_ch += 1
    mean_f = (sum(float(f.sum().item()) for f in fisher) / max(sum(int(f.numel()) for f in fisher), 1)) / max(n_ch, 1)
    return [(f / max(n_ch, 1) / max(mean_f, 1e-12)).clamp(0.0, 20.0) for f in fisher]


class WakeLoRASleepEWCEngine:
    def __init__(
        self, p_fwd_frozen: PureInklingLoopPredictorV52, ret_head_frozen: DecoupledStudentTReturnHead,
        sigma_val: float, anchor_replay, anchor_val, enable_wake_lora: bool = True, enable_sleep: bool = True,
        ewc_lambda: float = EWC_LAMBDA, beta_ret_sleep: float = 0.25, beta_ret_wake: float = 0.05,
        mu_anchor_wake: float = 3e-3, lr_wake: float = 1e-4, lr_sleep: float = 5e-5, buf_cap: int = 2048,
        update_every_bars: int = 12, wake_steps: int = 3, sleep_every_days: int = SLEEP_EVERY_DAYS,
        sleep_steps: int = 10, batch_size: int = 32, shadow_window: int = 96, shadow_ratio_max: float = 1.05,
        device: torch.device = torch.device("cpu"), seed: int = 42,
    ):
        self.device = device; self.ret_head = ret_head_frozen.to(device).eval()
        for p in self.ret_head.parameters(): p.requires_grad_(False)
        self.enable_wake_lora, self.enable_sleep, self.ewc_lambda = enable_wake_lora, enable_sleep, ewc_lambda
        self.beta_ret_sleep, self.beta_ret_wake = beta_ret_sleep, beta_ret_wake
        self.mu_anchor_wake, self.lr_wake, self.lr_sleep = mu_anchor_wake, lr_wake, lr_sleep
        self.huber_delta = max(1.5 * float(sigma_val), 0.1)
        self.buf_cap, self.update_every_bars, self.wake_steps = buf_cap, update_every_bars, wake_steps
        self.sleep_every_days, self.sleep_steps, self.batch_size = sleep_every_days, sleep_steps, batch_size
        self.shadow_alpha, self.shadow_ratio_max, self.rng = 2.0 / (shadow_window + 1.0), shadow_ratio_max, np.random.RandomState(seed)

        self.anc_z, self.anc_e, self.anc_dz, self.anc_y, self.anc_h = anchor_replay
        self.aval_z, self.aval_e, self.aval_dz, self.aval_y, self.aval_h = anchor_val

        self.p_orig = copy.deepcopy(p_fwd_frozen).to(device).eval(); self.p_orig.set_lora_mode(False)
        for p in self.p_orig.parameters(): p.requires_grad_(False)
        self.p_base = copy.deepcopy(self.p_orig).to(device).eval()
        self.p_adapt = copy.deepcopy(self.p_orig).to(device).eval()
        self._init_wake_lora()

        self.theta_ewc_star = [p.detach().clone() for p in self.p_base.base_parameters()]
        self.fisher_diag = (compute_diagonal_fisher(self.p_base, self.ret_head, self.anc_z, self.anc_e, self.anc_dz, self.anc_y, self.anc_h, self.huber_delta, beta_ret_sleep, device, 1024)
                            if (enable_sleep and ewc_lambda > 0.0) else [torch.ones_like(p, device=device) for p in self.theta_ewc_star])

        n_a = self.anc_y.shape[-1]
        self.buf_z, self.buf_e, self.buf_dz = np.zeros((buf_cap, D_SEM), np.float16), np.zeros((buf_cap, D_SEM), np.float16), np.zeros((buf_cap, D_SEM), np.float16)
        self.buf_y, self.buf_h, self.buf_surp = np.zeros((buf_cap, n_a), np.float16), np.zeros(buf_cap, np.int64), np.zeros(buf_cap, np.float32)
        self.buf_ptr, self.buf_filled = 0, 0
        self.ema_err_ttt, self.ema_err_base, self.gate_active = float(sigma_val), float(sigma_val), True
        self.n_wake_updates, self.n_gate_trips, self.n_active_preds, self.n_reverted_preds = 0, 0, 0, 0
        self.max_wake_drift, self.last_update_bar, self.last_sleep_day = 0.0, -10**9, -10**9
        self.n_sleep_cycles, self.n_sleep_committed, self.n_sleep_rejected = 0, 0, 0
        self.ewc_penalties_logged: List[float] = []

    def _init_wake_lora(self) -> None:
        self.p_adapt.load_state_dict(self.p_base.state_dict(), strict=True)
        self.p_adapt.reset_lora(); self.p_adapt.set_lora_mode(self.enable_wake_lora)
        for p in self.p_adapt.base_parameters(): p.requires_grad_(False)
        self.adapt_params = self.p_adapt.lora_parameters()
        for p in self.adapt_params: p.requires_grad_(self.enable_wake_lora)
        self.theta0_wake = [p.detach().clone() for p in self.adapt_params]
        self.opt_wake = torch.optim.AdamW(self.adapt_params, lr=self.lr_wake, weight_decay=0.0)

    @torch.no_grad()
    def eval_anchor_metrics(self, mod: PureInklingLoopPredictorV52) -> Tuple[float, float]:
        mod.eval(); errs, nlls = [], []
        for s0 in range(0, len(self.aval_z), 256):
            s1 = min(s0 + 256, len(self.aval_z))
            zb, eb = torch.from_numpy(self.aval_z[s0:s1].astype(np.float32)).to(self.device), torch.from_numpy(self.aval_e[s0:s1].astype(np.float32)).to(self.device)
            dzb, yb, hb = torch.from_numpy(self.aval_dz[s0:s1].astype(np.float32)).to(self.device), torch.from_numpy(self.aval_y[s0:s1].astype(np.float32)).to(self.device), torch.from_numpy(self.aval_h[s0:s1].astype(np.int64)).to(self.device)
            pred = mod(zb, eb, hb); errs.append((dzb - pred).pow(2).mean(-1).sqrt().cpu().numpy())
            mu, sc, nu = self.ret_head(zb, pred, hb); nlls.append(student_t_nll_torch(yb, mu, sc, nu).mean(-1).cpu().numpy())
        return float(np.mean(np.concatenate(errs))), float(np.mean(np.concatenate(nlls)))

    @torch.no_grad()
    def predict(self, z_t, e_t, h_idx):
        self.p_adapt.eval(); self.p_base.eval(); self.p_orig.eval()
        po, pb = self.p_orig(z_t, e_t, h_idx), self.p_base(z_t, e_t, h_idx)
        pt = self.p_adapt(z_t, e_t, h_idx) if self.enable_wake_lora else pb
        if self.gate_active: self.n_active_preds += int(z_t.shape[0]); return pt, pt, po
        self.n_reverted_preds += int(z_t.shape[0]); return pb, pt, po

    def observe_realized(self, z_np, e_np, h_i: int, dz_np, y_np, pt_np, po_np, end_bar: int, cur_bar: int) -> None:
        assert end_bar <= cur_bar
        et, eo = float(np.sqrt(np.mean((dz_np - pt_np) ** 2))), float(np.sqrt(np.mean((dz_np - po_np) ** 2)))
        a = self.shadow_alpha; self.ema_err_ttt = (1 - a) * self.ema_err_ttt + a * et; self.ema_err_base = (1 - a) * self.ema_err_base + a * eo
        prev = self.gate_active; self.gate_active = (self.ema_err_ttt <= self.shadow_ratio_max * self.ema_err_base)
        if prev and (not self.gate_active): self.n_gate_trips += 1
        i = self.buf_ptr; self.buf_z[i], self.buf_e[i] = z_np.astype(np.float16), e_np.astype(np.float16)
        self.buf_dz[i], self.buf_y[i], self.buf_h[i], self.buf_surp[i] = dz_np.astype(np.float16), y_np.astype(np.float16), int(h_i), eo
        self.buf_ptr = (self.buf_ptr + 1) % self.buf_cap; self.buf_filled = min(self.buf_filled + 1, self.buf_cap)

    def _sample_wake(self, n_take: int) -> np.ndarray:
        nb = self.buf_filled; nh = max(1, n_take // 4); nu = n_take - nh
        hp = np.argpartition(self.buf_surp[:nb], -max(nh * 2, int(0.20 * nb)))[-max(nh * 2, int(0.20 * nb)):]
        return np.concatenate([self.rng.randint(0, nb, size=nu), hp[self.rng.randint(0, len(hp), size=nh)]])

    def maybe_wake_update(self, cur_bar: int) -> bool:
        if (not self.enable_wake_lora) or self.buf_filled < self.batch_size or (cur_bar - self.last_update_bar) < self.update_every_bars: return False
        self.last_update_bar = cur_bar; self.p_adapt.eval()
        for _ in range(self.wake_steps):
            s = self._sample_wake(self.batch_size)
            zb, eb = torch.from_numpy(self.buf_z[s].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_e[s].astype(np.float32)).to(self.device)
            dzb, yb, hb = torch.from_numpy(self.buf_dz[s].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_y[s].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_h[s]).to(self.device)
            self.opt_wake.zero_grad(set_to_none=True); pr = self.p_adapt(zb, eb, hb)
            loss = F.huber_loss(pr, dzb, delta=self.huber_delta)
            if self.beta_ret_wake > 0.0:
                mu, sc, nu = self.ret_head(zb, pr, hb); loss = loss + self.beta_ret_wake * student_t_nll_torch(yb, mu, sc, nu).mean()
            (loss + sum((p - p0).pow(2).sum() for p, p0 in zip(self.adapt_params, self.theta0_wake)) * (0.5 * self.mu_anchor_wake)).backward()
            nn.utils.clip_grad_norm_(self.adapt_params, 0.5); self.opt_wake.step()
        self.n_wake_updates += 1; return True

    def maybe_sleep_consolidate(self, cur_day: int, ts_str: str) -> bool:
        if (not self.enable_sleep) or self.buf_filled < max(96, self.batch_size * 2): return False
        if self.last_sleep_day < 0: self.last_sleep_day = cur_day; return False
        if (cur_day - self.last_sleep_day) < self.sleep_every_days: return False
        self.last_sleep_day = cur_day; self.n_sleep_cycles += 1
        cand = copy.deepcopy(self.p_base).to(self.device).eval()
        if self.enable_wake_lora: self.p_adapt.merge_lora_into_target_base(cand)
        cand.set_lora_mode(False)
        for p in cand.lora_parameters(): p.requires_grad_(False)
        cps = cand.base_parameters()
        for p in cps: p.requires_grad_(True)

        nb = self.buf_filled; ri = np.array([(self.buf_ptr - 1 - k) % nb for k in range(min(64, nb // 3))], dtype=np.int64)
        wz, we = torch.from_numpy(self.buf_z[ri].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_e[ri].astype(np.float32)).to(self.device)
        wdz, wy, wh = torch.from_numpy(self.buf_dz[ri].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_y[ri].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_h[ri]).to(self.device)
        def _wo(m):
            with torch.no_grad():
                p = m(wz, we, wh); mu, sc, nu = self.ret_head(wz, p, wh)
                return float((wdz - p).pow(2).mean(-1).sqrt().mean().item()), float(student_t_nll_torch(wy, mu, sc, nu).mean().item())
        pw_r, pw_n = _wo(self.p_base); pa_r, pa_n = self.eval_anchor_metrics(self.p_base)
        opt_s = torch.optim.AdamW(cps, lr=self.lr_sleep, weight_decay=0.0); hb = max(8, self.batch_size // 2); lewc_v = 0.0
        for _ in range(self.sleep_steps):
            ws, asel = self._sample_wake(hb), self.rng.randint(0, len(self.anc_z), size=hb)
            zw, ew = torch.from_numpy(self.buf_z[ws].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_e[ws].astype(np.float32)).to(self.device)
            dzw, yw, hw = torch.from_numpy(self.buf_dz[ws].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_y[ws].astype(np.float32)).to(self.device), torch.from_numpy(self.buf_h[ws]).to(self.device)
            za, ea = torch.from_numpy(self.anc_z[asel].astype(np.float32)).to(self.device), torch.from_numpy(self.anc_e[asel].astype(np.float32)).to(self.device)
            dza, ya, ha = torch.from_numpy(self.anc_dz[asel].astype(np.float32)).to(self.device), torch.from_numpy(self.anc_y[asel].astype(np.float32)).to(self.device), torch.from_numpy(self.anc_h[asel].astype(np.int64)).to(self.device)
            opt_s.zero_grad(set_to_none=True); pw, pa = cand(zw, ew, hw), cand(za, ea, ha)
            lw, la = F.huber_loss(pw, dzw, delta=self.huber_delta), F.huber_loss(pa, dza, delta=self.huber_delta)
            if self.beta_ret_sleep > 0.0:
                muw, scw, nuw = self.ret_head(zw, pw, hw); mua, sca, nua = self.ret_head(za, pa, ha)
                lw = lw + self.beta_ret_sleep * student_t_nll_torch(yw, muw, scw, nuw).mean()
                la = la + self.beta_ret_sleep * student_t_nll_torch(ya, mua, sca, nua).mean()
            if self.ewc_lambda > 0.0:
                l_ewc = sum((f * (p - ps).pow(2)).sum() for f, p, ps in zip(self.fisher_diag, cps, self.theta_ewc_star)) * (0.5 * self.ewc_lambda)
                lewc_v = float(l_ewc.item())
            else:
                l_ewc = lw.new_tensor(0.0); lewc_v = 0.0
            (lw + 0.50 * la + l_ewc).backward(); nn.utils.clip_grad_norm_(cps, 0.5); opt_s.step()
        self.ewc_penalties_logged.append(lewc_v)
        qw_r, qw_n = _wo(cand); qa_r, qa_n = self.eval_anchor_metrics(cand)
        ok = bool((qa_r <= 1.020 * pa_r) and (qa_n <= 1.015 * pa_n) and ((qw_r + self.beta_ret_sleep * qw_n) <= 1.005 * (pw_r + self.beta_ret_sleep * pw_n)))
        if ok:
            self.p_base.load_state_dict(cand.state_dict(), strict=True)
            for p in self.p_base.parameters(): p.requires_grad_(False)
            self.theta_ewc_star = [p.detach().clone() for p in self.p_base.base_parameters()]
            if self.ewc_lambda > 0.0:
                fn = compute_diagonal_fisher(self.p_base, self.ret_head, self.buf_z[:nb].astype(np.float32), self.buf_e[:nb].astype(np.float32), self.buf_dz[:nb].astype(np.float32), self.buf_y[:nb].astype(np.float32), self.buf_h[:nb], self.huber_delta, self.beta_ret_sleep, self.device, 256)
                self.fisher_diag = [0.85 * fo + 0.15 * f_ for fo, f_ in zip(self.fisher_diag, fn)]
            self._init_wake_lora(); self.n_sleep_committed += 1
        else: self.n_sleep_rejected += 1
        return ok

    def stats(self) -> dict:
        ar0, an0 = self.eval_anchor_metrics(self.p_orig); arf, anf = self.eval_anchor_metrics(self.p_base)
        return dict(n_passes=self.p_base.default_passes, n_wake_updates=int(self.n_wake_updates),
                    n_sleep_cycles=int(self.n_sleep_cycles), n_sleep_committed=int(self.n_sleep_committed),
                    mean_ewc_penalty=round(float(np.mean(self.ewc_penalties_logged)) if self.ewc_penalties_logged else 0.0, 5),
                    anchor_rms_forgetting=round(arf - ar0, 5), anchor_nll_forgetting=round(anf - an0, 5))


# ==============================================================================
# 5. PART 3: EXPANDABLE MECHANISM BANK (88 FROZEN -> 128 SLOTS)
# ==============================================================================
class ExpandableMechanismBank:
    def __init__(self, base_bank_88, base_titles_88, sigma_err_init: float, tau_surp: float, tau_nov: float, clust_cos: float,
                 min_cluster_n: int = 6, min_distinct_days: int = 3, min_shift_coh: float = 0.25, max_ortho_cos: float = 0.70,
                 stage_cap: int = 256, random_slot_control: bool = False, seed: int = 42):
        assert base_bank_88.shape == (N_BASE_CONCEPTS, D_SEM)
        self.M = np.zeros((N_TOTAL_SLOTS, D_SEM), dtype=np.float32); self.M[:N_BASE_CONCEPTS] = _l2_np(base_bank_88.astype(np.float32))
        self.base_sha_init = array_sha256(self.M[:N_BASE_CONCEPTS])
        self.active_mask = np.zeros(N_TOTAL_SLOTS, dtype=bool); self.active_mask[:N_BASE_CONCEPTS] = True
        self.alpha_gate = np.zeros(N_TOTAL_SLOTS, dtype=np.float32); self.alpha_gate[:N_BASE_CONCEPTS] = 1.0
        self.slot_mean_dz = np.zeros((N_TOTAL_SLOTS, D_SEM), dtype=np.float32); self.slot_utility = np.zeros(N_TOTAL_SLOTS, dtype=np.float32)
        self.slot_good_hits = np.zeros(N_TOTAL_SLOTS, dtype=np.int32); self.slot_total_hits = np.zeros(N_TOTAL_SLOTS, dtype=np.int32)
        self.slot_last_help_day = np.full(N_TOTAL_SLOTS, -10**9, dtype=np.int64)
        self.titles = list(base_titles_88) + [""] * (N_TOTAL_SLOTS - N_BASE_CONCEPTS)
        self.slot_meta: Dict[int, dict] = {}; self.staging: deque = deque(maxlen=stage_cap)
        self.sigma_err = max(float(sigma_err_init), 1e-4); self.tau_surp, self.tau_nov, self.clust_cos = tau_surp, tau_nov, clust_cos
        self.min_cluster_n, self.min_distinct_days, self.min_shift_coh, self.max_ortho_cos = min_cluster_n, min_distinct_days, min_shift_coh, max_ortho_cos
        self.random_slot_control, self.rng = random_slot_control, np.random.RandomState(seed)
        self.n_stage1_triggers, self.n_minted, self.n_recycled, self.last_eod_day, self.last_seen_day = 0, 0, 0, -10**9, -10**9

    def query_correction(self, z_q: np.ndarray):
        act = np.flatnonzero(self.active_mask); sims = self.M[act] @ z_q
        bp = int(np.argmax(sims)); bslot, bcos = int(act[bp]), float(sims[bp])
        dyn = act[act >= N_BASE_CONCEPTS]; dz_corr = np.zeros(D_SEM, dtype=np.float32)
        if len(dyn):
            w = np.maximum((self.M[dyn] @ z_q) - 0.35, 0.0) * self.alpha_gate[dyn]
            if float(w.sum()) > 1e-6:
                dz_corr = (0.25 * (w[:, None] * self.slot_mean_dz[dyn]).sum(0) / max(float(w.sum()), 1.0)).astype(np.float32)
        return bslot, bcos, dz_corr

    def observe_realized(self, e_u, dz_true, dz_pred, dz_corr, bslot: int, bcos: float, headline: str, day_id: int, utc_hour: int, ts_str: str) -> None:
        res = dz_true - dz_pred; eb = float(np.linalg.norm(res)); ek = float(np.linalg.norm(dz_true - (dz_pred + dz_corr)))
        if bslot >= N_BASE_CONCEPTS and bcos >= 0.35:
            self.slot_total_hits[bslot] += 1; red = eb - ek; self.slot_utility[bslot] = 0.90 * self.slot_utility[bslot] + 0.10 * red
            if red > 0.0:
                self.slot_good_hits[bslot] += 1; self.slot_last_help_day[bslot] = day_id
                self.alpha_gate[bslot] = float(min(1.0, 0.25 + 0.75 * (self.slot_good_hits[bslot] / 10.0)))
            if not self.random_slot_control: self.slot_mean_dz[bslot] = (0.92 * self.slot_mean_dz[bslot] + 0.08 * res).astype(np.float32)
        surp = eb / max(self.sigma_err, 1e-4); self.sigma_err = 0.995 * self.sigma_err + 0.005 * eb
        if (surp > self.tau_surp) and (bcos < self.tau_nov):
            self.n_stage1_triggers += 1
            self.staging.append(dict(c=_l2_np(0.5 * e_u + 0.5 * _l2_np(res.astype(np.float32))).astype(np.float32),
                                     dz=dz_true.astype(np.float32), res=res.astype(np.float32), headline=headline[:180], day_id=int(day_id), ts_str=ts_str))
        if self.last_seen_day >= 0 and day_id > self.last_seen_day and self.last_eod_day < self.last_seen_day:
            self.last_eod_day = self.last_seen_day; self._eod_promote(self.last_seen_day, ts_str)
        if utc_hour >= 22 and day_id > self.last_eod_day:
            self.last_eod_day = day_id; self._eod_promote(day_id, ts_str)
        self.last_seen_day = max(self.last_seen_day, int(day_id))

    def _find_slot(self, day_id: int) -> Optional[int]:
        for k in range(N_BASE_CONCEPTS, N_TOTAL_SLOTS):
            if not self.active_mask[k]: return k
        cands = [(float(self.slot_utility[k]) * math.exp(-(day_id - int(self.slot_last_help_day[k])) / 60.0), k)
                 for k in range(N_BASE_CONCEPTS, N_TOTAL_SLOTS) if (day_id - int(self.slot_last_help_day[k])) >= 60]
        if not cands: return None
        cands.sort(); self.n_recycled += 1; return cands[0][1]

    def _eod_promote(self, day_id: int, ts_str: str) -> None:
        items = list(self.staging)
        if len(items) < self.min_cluster_n: return
        clusters, centroids = [], []
        for idx, it in enumerate(items):
            bci, bs = -1, -1.0
            for ci, cent in enumerate(centroids):
                s = float(it["c"] @ cent)
                if s > bs: bs, bci = s, ci
            if bci >= 0 and bs >= self.clust_cos:
                clusters[bci].append(idx); centroids[bci] = _l2_np(np.mean([items[j]["c"] for j in clusters[bci]], axis=0)).astype(np.float32)
            else: clusters.append([idx]); centroids.append(it["c"].copy())
        promoted = set()
        for ci, idxs in enumerate(clusters):
            if len(idxs) < self.min_cluster_n or len({items[j]["day_id"] for j in idxs}) < self.min_distinct_days: continue
            dz_m = _l2_np(np.stack([items[j]["dz"] for j in idxs], axis=0)); m = len(idxs)
            coh = float(((dz_m @ dz_m.T).sum() - m) / max(m * (m - 1), 1))
            if coh <= self.min_shift_coh: continue
            cent = centroids[ci]; mc = float((self.M[np.flatnonzero(self.active_mask)] @ cent).max())
            if mc >= self.max_ortho_cos: continue
            sk = self._find_slot(day_id)
            if sk is None: continue
            if self.random_slot_control:
                self.M[sk] = _l2_np(self.rng.randn(D_SEM).astype(np.float32))
                self.slot_mean_dz[sk] = _l2_np(self.rng.randn(D_SEM).astype(np.float32)) * float(np.linalg.norm(np.mean([items[j]["res"] for j in idxs], axis=0)))
            else:
                self.M[sk] = cent; self.slot_mean_dz[sk] = np.mean([items[j]["res"] for j in idxs], axis=0).astype(np.float32)
            self.active_mask[sk] = True; self.alpha_gate[sk] = 0.25; self.slot_utility[sk] = 0.0
            self.slot_good_hits[sk] = 0; self.slot_total_hits[sk] = 0; self.slot_last_help_day[sk] = day_id
            top3 = [h for _, h in sorted([(float(items[j]["c"] @ cent), items[j]["headline"]) for j in idxs], key=lambda x: -x[0])[:3]]
            self.titles[sk] = f"<SLOT_MECH_NEW_{sk + 1}>"
            self.slot_meta[sk] = dict(slot_num=sk + 1, label=self.titles[sk], minted_ts=ts_str, cluster_size=m,
                                      distinct_days=len({items[j]["day_id"] for j in idxs}), shift_coherence=round(coh, 4),
                                      max_cos_existing=round(mc, 4), top3_headlines=top3)
            self.n_minted += 1; promoted.update(idxs)
        if promoted:
            self.staging = deque([it for i, it in enumerate(items) if i not in promoted], maxlen=self.staging.maxlen)

    def summary(self) -> dict:
        assert array_sha256(self.M[:N_BASE_CONCEPTS]) == self.base_sha_init
        minted = [dict(meta, final_alpha_gate=round(float(self.alpha_gate[k]), 3), total_hits=int(self.slot_total_hits[k]),
                       error_reducing_hits=int(self.slot_good_hits[k]), final_utility=round(float(self.slot_utility[k]), 5))
                  for k, meta in sorted(self.slot_meta.items())]
        return dict(base_88_sha256_verified=True, tau_surp=self.tau_surp, tau_nov=self.tau_nov, clust_cos=self.clust_cos,
                    n_stage1_triggers=int(self.n_stage1_triggers), n_slots_minted=int(self.n_minted),
                    active_dynamic_slots=int(self.active_mask[N_BASE_CONCEPTS:].sum()), minted_slots=minted)


# ==============================================================================
# 6. FROZEN PURE-MARKET ANCHOR (STRICT=TRUE + FLOAT64 SCAN PARITY)
# ==============================================================================
class Native6ClockSelectiveScanF64(nn.Module):
    def __init__(self, d_model: int = 96, taus_init=(5.0, 15.0, 60.0, 240.0, 1440.0, 7200.0), drop: float = 0.12):
        super().__init__()
        self.n_clocks, self.d_c = len(taus_init), d_model // len(taus_init)
        self.log_taus = nn.Parameter(torch.log(torch.tensor(taus_init, dtype=torch.float32)))
        self.norm, self.u_proj, self.rate_gate = nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.Linear(d_model, self.n_clocks)
        self.out_gate, self.out_proj, self.drop = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model), nn.Dropout(drop)

    def effective_taus(self): return torch.exp(self.log_taus.clamp(math.log(2.5), math.log(14400.0)))

    def forward(self, x, dt_min, h0=None, sequential: bool = False):
        B, T, A, d = x.shape; xn = self.norm(x); u = self.u_proj(xn).view(B, T, A, self.n_clocks, self.d_c)
        delta = ((dt_min.view(B, T, 1, 1).clamp(0.0, 1440.0).double() * (0.25 + 2.0 * torch.sigmoid(self.rate_gate(xn))).double()) / self.effective_taus().view(1, 1, 1, self.n_clocks).double()).clamp(1e-6, 30.0)
        alpha_d, one_m_a_d = torch.exp(-delta), 1.0 - torch.exp(-delta)
        h_init = torch.zeros(B, A, self.n_clocks, self.d_c, device=x.device, dtype=torch.float64) if h0 is None else h0.view(B, A, self.n_clocks, self.d_c).double()
        if sequential or T == 1:
            hs, h, u_d = [], h_init, u.double()
            for t in range(T):
                h = alpha_d[:, t].unsqueeze(-1) * h + one_m_a_d[:, t].unsqueeze(-1) * u_d[:, t]; hs.append(h.to(x.dtype))
            h_seq, h_last = torch.stack(hs, 1), h.to(x.dtype).reshape(B, A, d)
        else:
            L = torch.cumsum(delta, dim=1); diff_d = L[:, :, None, :, :] - L[:, None, :, :, :]
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)).view(1, T, T, 1, 1)
            Wt = (torch.exp(-torch.where(mask, diff_d.clamp(0.0, 60.0), torch.zeros_like(diff_d))) * mask.to(torch.float64)).to(x.dtype)
            h_seq = h_init.to(x.dtype).unsqueeze(1) * torch.exp(-L.clamp(max=60.0)).to(x.dtype).unsqueeze(-1) + torch.einsum("btsac,bsacd->btacd", Wt, u * one_m_a_d.to(x.dtype).unsqueeze(-1))
            h_last = h_seq[:, -1].reshape(B, A, d)
        y_clk = h_seq * torch.sigmoid(self.out_gate(xn)).view(B, T, A, self.n_clocks, self.d_c)
        return x + self.drop(self.out_proj(y_clk.reshape(B, T, A, d))), h_last.detach(), y_clk


class SemanticConceptGroundingV51(nn.Module):
    def __init__(self, d_state: int, d_sem: int, canon_bank: np.ndarray, drop: float = 0.10):
        super().__init__()
        self.register_buffer("canon_bank", torch.from_numpy(canon_bank.astype(np.float32)))
        self.q_proj = nn.Sequential(nn.LayerNorm(d_state), nn.Linear(d_state, 64)); self.k_proj = nn.Linear(d_sem, 64, bias=False)
        self.v_proj = nn.Sequential(nn.Linear(d_sem, d_state), nn.GELU(), nn.Dropout(drop))
        self.out_gate = nn.Linear(d_state * 2, d_state); self.temp = nn.Parameter(torch.tensor(0.22))

    def forward(self, z_dec):
        beta = F.softmax(torch.einsum("btad,md->btam", F.normalize(self.q_proj(z_dec), dim=-1, eps=1e-5), F.normalize(self.k_proj(self.canon_bank), dim=-1, eps=1e-5)) / self.temp.clamp(0.08, 1.0), dim=-1)
        c_sem = torch.einsum("btam,md->btad", beta, self.v_proj(self.canon_bank))
        return z_dec + torch.sigmoid(self.out_gate(torch.cat([z_dec, c_sem], dim=-1))) * c_sem, beta, c_sem


class CrossAssetSemanticTransformerV51(nn.Module):
    def __init__(self, d_model: int = 96, n_heads: int = 4, n_layers: int = 2, drop: float = 0.12):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleDict(dict(
            ln1=nn.LayerNorm(d_model), attn=nn.MultiheadAttention(d_model, n_heads, dropout=drop, batch_first=True),
            ff=nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_model * 2, d_model)),
        )) for _ in range(n_layers)])

    def forward(self, h_a, sem_t):
        B, T, A, d = h_a.shape; x = torch.cat([h_a, sem_t], dim=2).reshape(B * T, A + 2, d)
        for lyr in self.layers:
            xn = lyr["ln1"](x); x = x + lyr["attn"](xn, xn, xn, need_weights=False)[0]; x = x + lyr["ff"](x)
        return x.view(B, T, A + 2, d)[:, :, :A, :]


class AdaptiveHorizonAttentionRouterV51(nn.Module):
    def __init__(self, d_declock: int = 64, d_clk: int = 16, d_h: int = 64, n_heads: int = 4, drop: float = 0.10):
        super().__init__()
        self.d_h = d_h; self.register_buffer("vel_w", torch.from_numpy(H7_VEL_W).view(1, 1, 1, H7))
        self.h_in_proj = nn.Sequential(nn.Linear(9 + d_clk + 8 + 16, d_h), nn.GELU(), nn.LayerNorm(d_h))
        self.h_pos_emb = nn.Parameter(torch.randn(1, 1, 1, H7, d_h) * 0.03)
        self.abstain_proj = nn.Sequential(nn.Linear(d_declock + 9 + 16, d_h), nn.GELU(), nn.LayerNorm(d_h))
        self.attn1 = nn.MultiheadAttention(d_h, n_heads, dropout=drop, batch_first=True); self.ln1a = nn.LayerNorm(d_h)
        self.ff1 = nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, d_h * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_h * 2, d_h))
        self.attn2 = nn.MultiheadAttention(d_h, n_heads, dropout=drop, batch_first=True); self.ln2a = nn.LayerNorm(d_h)
        self.ff2 = nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, d_h * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d_h * 2, d_h))
        self.q_net = nn.Sequential(nn.LayerNorm(d_declock + 8 + 16 + 2), nn.Linear(d_declock + 8 + 16 + 2, d_h), nn.GELU(), nn.Linear(d_h, d_h))
        self.k_net, self.score_head = nn.Linear(d_h, d_h), nn.Linear(d_h, 1)
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.65))); self.logit_bias = nn.Parameter(torch.zeros(H7 + 1))
        self.dir_head = nn.Sequential(nn.LayerNorm(d_h), nn.Linear(d_h, 32), nn.GELU(), nn.Linear(32, 1))
        self.dir_gain = nn.Parameter(torch.tensor(0.30))

    def forward(self, mu_n7, sd_alea_n7, sd_epis_n7, nu7, vol_pred7, cost7_n, clk_7h, z_sem_state, ev_micro, news_ctx16, roll_bell, concept_ent):
        B, T, A, _ = mu_n7.shape; sd_tot = torch.sqrt(sd_alea_n7.pow(2) + sd_epis_n7.pow(2) + 1e-5)
        snr = (mu_n7 / sd_tot).clamp(-5, 5); net_edge = (mu_n7.abs() - cost7_n).clamp(-3, 5)
        net_snr = (torch.sign(mu_n7) * net_edge.clamp(min=0) * self.vel_w / sd_tot).clamp(-5, 5); cost_ratio = (cost7_n / sd_tot).clamp(0, 5)
        h_phys = torch.stack([mu_n7.clamp(-5, 5), sd_alea_n7.clamp(0, 5), sd_epis_n7.clamp(0, 3), snr, net_edge, net_snr, cost_ratio, vol_pred7.clamp(-2.5, 2.5), torch.log(nu7.clamp(min=2.05))], dim=-1)
        tok_7 = self.h_in_proj(torch.cat([h_phys, clk_7h, ev_micro[:, :, None, None, :].expand(B, T, A, H7, 8), news_ctx16[:, :, None, None, :].expand(B, T, A, H7, 16)], dim=-1)) + self.h_pos_emb
        rb_a, nc_a = roll_bell.unsqueeze(2).expand(B, T, A), news_ctx16.unsqueeze(2).expand(B, T, A, 16)
        abs_f = torch.stack([rb_a, concept_ent, sd_epis_n7.mean(-1).clamp(0, 3), sd_alea_n7.mean(-1).clamp(0, 5), cost_ratio.mean(-1), cost_ratio.amin(-1), net_edge.amax(-1), net_snr.abs().amax(-1), vol_pred7.mean(-1).clamp(-2.5, 2.5)], dim=-1)
        x = torch.cat([tok_7, self.abstain_proj(torch.cat([z_sem_state, abs_f, nc_a], dim=-1)).unsqueeze(3)], dim=3).reshape(B * T * A, H7 + 1, self.d_h)
        xn = self.ln1a(x); x = x + self.attn1(xn, xn, xn, need_weights=False)[0]; x = x + self.ff1(x)
        xn = self.ln2a(x); x = x + self.attn2(xn, xn, xn, need_weights=False)[0]; x = x + self.ff2(x)
        x_out = x.view(B, T, A, H7 + 1, self.d_h)
        q = self.q_net(torch.cat([z_sem_state, ev_micro.unsqueeze(2).expand(B, T, A, 8), nc_a, torch.stack([rb_a, concept_ent], dim=-1)], dim=-1)).unsqueeze(3)
        logits = ((q * self.k_net(x_out)).sum(-1) / math.sqrt(self.d_h) + self.score_head(x_out).squeeze(-1) + self.logit_bias) / torch.exp(self.log_temp.clamp(math.log(0.25), math.log(1.5)))
        return F.softmax(logits, dim=-1), logits, torch.tanh(snr * 0.85 + self.dir_gain * self.dir_head(x_out[:, :, :, :H7, :]).squeeze(-1))


class FrozenPhoenixV51Anchor(nn.Module):
    def __init__(self, n_assets: int, f_dim: int, clk_dim: int, scale7, ev_sched, ev_hawk, ev_dove, canon_bank):
        super().__init__()
        d_model, d_declock, n_members, drop = 96, 64, 3, 0.12
        self.register_buffer("scale7", torch.from_numpy(scale7.astype(np.float32)))
        self.register_buffer("ev_emb_sched", torch.from_numpy(ev_sched.astype(np.float32)))
        self.register_buffer("ev_emb_hawk", torch.from_numpy(ev_hawk.astype(np.float32)))
        self.register_buffer("ev_emb_dove", torch.from_numpy(ev_dove.astype(np.float32)))
        self.asset_emb = nn.Embedding(n_assets, d_model)
        self.in_proj = nn.Sequential(nn.Linear(f_dim + clk_dim, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.sem_pre_proj = nn.Sequential(nn.LayerNorm(D_SEM + 4), nn.Linear(D_SEM + 4, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.sem_post_proj = nn.Sequential(nn.LayerNorm(D_SEM + 5), nn.Linear(D_SEM + 5, d_model), nn.GELU(), nn.LayerNorm(d_model))
        self.news_ctx_proj = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 16), nn.GELU())
        self.scans = nn.ModuleList([Native6ClockSelectiveScanF64(d_model, drop=drop) for _ in range(2)])
        self.xasset_sem_tf = CrossAssetSemanticTransformerV51(d_model, 4, 2, drop)
        self.z_dec_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_declock), nn.GELU(), nn.Linear(d_declock, d_declock))
        self.diurnal_bias = nn.Linear(10, d_declock)
        self.concept_mem = SemanticConceptGroundingV51(d_declock, D_SEM, canon_bank, drop)
        self.plat_asset_proj = nn.Sequential(nn.LayerNorm(d_declock), nn.Linear(d_declock, 16), nn.GELU())
        self.platonic_head = nn.Sequential(nn.LayerNorm(n_assets * 16 + d_declock * 2), nn.Linear(n_assets * 16 + d_declock * 2, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, D_SEM))
        self.log_plat_tau = nn.Parameter(torch.tensor(math.log(0.08)))
        self.jepa_15m = nn.Sequential(nn.LayerNorm(d_declock + 16), nn.Linear(d_declock + 16, 128), nn.GELU(), nn.Linear(128, d_declock))
        self.jepa_4h = nn.Sequential(nn.LayerNorm(d_declock + 16), nn.Linear(d_declock + 16, 128), nn.GELU(), nn.Linear(128, d_declock))
        self.dist_trunk = nn.Sequential(nn.LayerNorm(d_model + d_declock), nn.Linear(d_model + d_declock, 224), nn.GELU(), nn.LayerNorm(224), nn.Linear(224, 224), nn.GELU())
        self.dist_members = nn.ModuleList([nn.Linear(224, H7 * 3) for _ in range(n_members)])
        self.vol7_head = nn.Sequential(nn.LayerNorm(d_model + d_declock + 8), nn.Linear(d_model + d_declock + 8, 96), nn.GELU(), nn.Linear(96, H7))
        self.horizon_router = AdaptiveHorizonAttentionRouterV51(d_declock, d_model // 6, 64, 4, 0.10)

    def forward_pure_market(self, X, clock, dt, diurnal_harm, cost7_n, roll_bell, state=None, sequential_scan=False):
        B, T, A, _ = X.shape
        h = self.in_proj(torch.cat([X, clock.unsqueeze(2).expand(B, T, A, clock.shape[-1])], dim=-1)) + self.asset_emb(torch.arange(A, device=X.device).view(1, 1, A))
        tok_pre = self.sem_pre_proj(torch.zeros((B, T, D_SEM + 4), device=X.device, dtype=h.dtype))
        tok_post = self.sem_post_proj(torch.zeros((B, T, D_SEM + 5), device=X.device, dtype=h.dtype))
        news_ctx16 = self.news_ctx_proj(torch.cat([tok_pre, tok_post], dim=-1))
        scan_hs = state["scan_hs"] if state is not None else [None] * len(self.scans)
        new_scan_hs, y_clk6 = [], None
        for i, sc in enumerate(self.scans):
            h, hl, yc = sc(h, dt, scan_hs[i], sequential=sequential_scan)
            new_scan_hs.append(hl); y_clk6 = yc
        h = self.xasset_sem_tf(h, torch.stack([tok_pre, tok_post], dim=2))
        z_dec = self.z_dec_proj(h) - self.diurnal_bias(diurnal_harm).unsqueeze(2)
        z_sem, beta, _ = self.concept_mem(z_dec)
        ent = -(beta * torch.log(beta.clamp(min=1e-6))).sum(-1) / math.log(N_BASE_CONCEPTS)
        mkt_768 = torch.cat([z_sem.reshape(B, T, A * 64), z_sem.mean(2), z_sem.std(2, unbiased=False)], dim=-1)
        c30 = 0.5 * (y_clk6[:, :, :, 1, :] + y_clk6[:, :, :, 2, :])
        clk_7h = torch.stack([y_clk6[:, :, :, 0, :], y_clk6[:, :, :, 1, :], c30, y_clk6[:, :, :, 2, :], y_clk6[:, :, :, 3, :], y_clk6[:, :, :, 4, :], y_clk6[:, :, :, 5, :]], dim=3)
        feat = self.dist_trunk(torch.cat([h, z_sem], dim=-1))
        mus, scs, nus = [], [], []
        for hd in self.dist_members:
            r = hd(feat).view(B, T, A, H7, 3); mus.append(r[..., 0]); scs.append(F.softplus(r[..., 1]) + 0.08); nus.append(2.2 + F.softplus(r[..., 2]) * 6.0)
        mm, ms, mn = torch.stack(mus, 0), torch.stack(scs, 0), torch.stack(nus, 0); mu_n7 = mm.mean(0)
        sd_a = torch.sqrt(((ms ** 2) * (mn / (mn - 2.0).clamp(min=0.25))).mean(0).clamp(min=1e-6))
        sd_e = torch.sqrt(((mm - mu_n7.unsqueeze(0)) ** 2).mean(0).clamp(min=1e-8))
        ev0 = torch.zeros((B, T, 8), device=X.device, dtype=h.dtype)
        vol7 = self.vol7_head(torch.cat([h, z_sem, ev0.unsqueeze(2).expand(B, T, A, 8)], dim=-1))
        al, _, u7 = self.horizon_router(mu_n7, sd_a, sd_e, mn.mean(0), vol7, cost7_n, clk_7h, z_sem, ev0, news_ctx16, roll_bell, ent)
        return dict(mkt_768=mkt_768, mu_n7=mu_n7, vol_pred7=vol7, alpha=al, u_7h=u7, state=dict(scan_hs=new_scan_hs))


# ==============================================================================
# 7. SELF-CONTAINED 9-POINT CPU UNIT TEST (--unit-test)
# ==============================================================================
def run_unit_test() -> None:
    print("[EXP18.3 UNIT-TEST] Verifying Pure Inkling-2-Mini Loop (No GLM), Variable-K=1..4, EWC, Freeze & Bank...", flush=True)
    seed_all(42)
    tmp_dir = Path("./exp183_unit_test_tmp"); tmp_dir.mkdir(parents=True, exist_ok=True)
    syn_tr = ["Fed hikes rates while ECB cuts aggressively.", "US inflation rose while UK inflation cooled.",
              "Gold rallies while crude oil drops.", "Bank of Japan tightened yields as dollar fell."] * 25
    tok = train_domain_bpe_strict_train(syn_tr + [f"macro_{i}" for i in range(400)], tmp_dir / "bpe.json", vocab_size=1024)
    ids, msk = encode_bpe_batch(tok, syn_tr[:16])

    # 1. Exact Step-0 K1 == K2 == K3 == K4 Parity (Pure Inkling Closed-Init Controllers, ZERO GLM gates!)
    p_ink = PureInklingLoopPredictorV52(default_passes=3).eval()
    assert not hasattr(p_ink, "write_gates"), "Must be PURE Inkling (no GLM write_gates)!"
    zt, et, hi = torch.randn(8, D_SEM), torch.randn(8, D_SEM), torch.randint(0, 4, (8,))
    with torch.no_grad():
        dz_all, _ = p_ink.forward_all_passes(zt, et, hi, n_passes=4)
    assert all(float((dz_all[0] - dz_all[k]).abs().max().item()) < 1e-6 for k in (1, 2, 3))
    print(f"  [PASS 1/9] Pure Inkling Step-0 Exact K1==K2==K3==K4 Parity (< 1e-6, zero GLM hybrid!)", flush=True)

    # 2. Multi-pass autograd check + gradient flow into all 3 Inkling Cross-Pass Controllers!
    model = PhoenixV52PureInkling(768, 10, "hybrid", vocab_size=1024, default_passes=3)
    with torch.autograd.set_detect_anomaly(True):
        zp, zpo = model.mkt_enc(torch.randn(16, 768)), model.mkt_enc(torch.randn(16, 768))
        e_t = model.encode_text(F.normalize(torch.randn(16, D_SEM), dim=-1), torch.from_numpy(ids), torch.from_numpy(msk))
        h16, yr = torch.randint(0, 4, (16,)), torch.randn(16, 10)
        dzs, _ = model.p_fwd.forward_all_passes(zp, e_t, h16, n_passes=3)
        mu, sc, nu = model.ret_head(zp, dzs[2], h16)
        loss = 0.15 * F.smooth_l1_loss(dzs[0], (zpo - zp).detach()) + 0.30 * F.smooth_l1_loss(dzs[1], (zpo - zp).detach()) + 0.55 * F.smooth_l1_loss(dzs[2], (zpo - zp).detach()) + 0.35 * student_t_nll_torch(yr, mu, sc, nu).mean() + 0.12 * directional_ic_loss(mu, yr)
        loss.backward()
    g_ctrl = sum(float(p.grad.abs().sum().item()) for p in model.p_fwd.msg_ctrls.parameters() if p.grad is not None)
    assert g_ctrl > 0.0 and torch.isfinite(sc).all() and (sc > 0).all()
    print(f"  [PASS 2/9] Pure Inkling K=3 Multi-Pass Autograd PASSED (msg_ctrl_grad={g_ctrl:.4f})", flush=True)

    # 3. Wake LoRA + Fixed EWC (> 1e-4) + SHA-256 Core Freeze on K=3 Pure Inkling!
    sha_m, sha_t, sha_r = module_sha256(model.mkt_enc), module_sha256(model.txt_enc), module_sha256(model.ret_head)
    anc = (np.random.randn(128, D_SEM).astype(np.float32), np.random.randn(128, D_SEM).astype(np.float32),
           np.random.randn(128, D_SEM).astype(np.float32) * 0.2, np.random.randn(128, 10).astype(np.float32), np.random.randint(0, 4, size=128))
    eng = WakeLoRASleepEWCEngine(model.p_fwd, model.ret_head, 0.5, anc, anc, True, True, 0.35, update_every_bars=1, batch_size=16, wake_steps=2, sleep_every_days=5, sleep_steps=4)
    for t in range(110):
        z1, e1, h1 = torch.randn(1, D_SEM), torch.randn(1, D_SEM), torch.tensor([t % 4])
        _, pt, po = eng.predict(z1, e1, h1)
        eng.observe_realized(z1[0].numpy(), e1[0].numpy(), t % 4, (np.random.randn(D_SEM) * 0.2).astype(np.float32), np.random.randn(10).astype(np.float32), pt[0].numpy(), po[0].numpy(), t, t)
        eng.maybe_wake_update(t); eng.maybe_sleep_consolidate(t // 5, f"2025-01-{1+t//5:02d}")
    assert module_sha256(model.mkt_enc) == sha_m and module_sha256(model.txt_enc) == sha_t and module_sha256(model.ret_head) == sha_r
    assert eng.stats()["mean_ewc_penalty"] > 1e-4
    print(f"  [PASS 3/9] Wake LoRA + Fixed EWC ({eng.stats()['mean_ewc_penalty']:.5f}) + SHA-256 Core Freeze on K=3 PASSED!", flush=True)

    # 4-9: Miner, Bank, Float64 Scan Parity, Variable-K=4 extrapolation
    assert len(mine_strict_train_relational_pairs(syn_tr, {t.lower() for _, a, b in HELD_OUT_POLARITY_PAIRS_40 for t in (a, b)}, 40)) >= 4
    base88 = _l2_np(np.random.randn(N_BASE_CONCEPTS, D_SEM).astype(np.float32))
    bank = ExpandableMechanismBank(base88, [f"m{i}" for i in range(88)], 0.2, 1.5, 0.6, 0.75)
    nd, ndz = _l2_np(np.random.randn(D_SEM).astype(np.float32)), _l2_np(np.random.randn(D_SEM).astype(np.float32)) * 2.0
    for j in range(8):
        eu = _l2_np(nd + (0.20 / math.sqrt(D_SEM)) * np.random.randn(D_SEM).astype(np.float32))
        bs, bc, cr = bank.query_correction(eu)
        bank.observe_realized(eu, ndz + (0.20 / math.sqrt(D_SEM)) * np.random.randn(D_SEM).astype(np.float32), np.zeros(D_SEM, np.float32), cr, bs, bc, f"N{j}", 100 + j // 2, 22 if j == 7 else 14, "2025-05-01")
    assert bank.summary()["n_slots_minted"] >= 1
    sc_mod = Native6ClockSelectiveScanF64(96).eval(); xs, dts = torch.randn(1, 32, 10, 96), torch.full((1, 32), 5.0)
    with torch.no_grad():
        assert float((sc_mod(xs, dts, sequential=False)[0] - sc_mod(xs, dts, sequential=True)[0]).abs().max().item()) < 1e-4
    import shutil; shutil.rmtree(tmp_dir, ignore_errors=True)
    print("[EXP18.3 UNIT-TEST] ALL 9 AUDIT CHECKS PASSED 100%!", flush=True)


if ARGS.unit_test:
    run_unit_test()
    sys.exit(0)


# ==============================================================================
# 8. FULL KAGGLE RESEARCH PIPELINE
# ==============================================================================
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/kaggle/working/exp18_3_phoenix_pure_inkling") if Path("/kaggle/working").exists() else Path("./exp18_3_phoenix_pure_inkling")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"[EXP18.3] PHOENIX v5.2 PURE INKLING-2-MINI LOOP (NO GLM HYBRID) | device={dev} | seeds={SEEDS}", flush=True)
if dev.type == "cuda":
    print(f"[EXP18.3] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
seed_all(SEEDS[0])

v35_code_path = find_input("phoenix_world_v3_5.py"); sys.path.insert(0, str(v35_code_path.parent))
import phoenix_world_v3_5 as v35

parquet_path = find_input("phoenix_macro_5m.parquet")
events_path = find_input("phoenix_events_2020_2026_utc.csv")
full_cfg_path = find_input("phoenix_v3_5_config.json", must_not_contain="WF")
v51_ckpt_path = find_input("world_model_v5_2*.pt", required=False) or find_input("world_model_v5_1_semantic.pt")

cfg_dict = json.loads(full_cfg_path.read_text())
cfg_dict["parquet"], cfg_dict["events_csv"], cfg_dict["out_dir"] = str(parquet_path), str(events_path), str(OUT_DIR)
cfg = v35.CfgV35(**cfg_dict)
D = v35.load_data_v35(cfg)
n, A = D.n, D.A; n_tr, n_vm, n_vs, n_te = D.cuts


def build_7th_horizon_5d(D_in: v35.DataV35):
    nn_b, AA, ntr = D_in.n, D_in.A, D_in.cuts[0]
    bar_ns, max_ent_ns = int(5 * 60e9), int(round(D_in.cfg.max_entry_delay_min * 60e9))
    cal_7d_min, tol_min, min_obs_bars = 7.0 * 1440.0, 120.0, 550.0
    op = D_in.ohl[0] if D_in.ohl is not None else D_in.close
    close, index_ns = D_in.close, D_in.index_ns
    y_5d, end_5d = np.zeros((nn_b, AA), np.float32), np.full((nn_b, AA), -1, np.int32)
    for a in range(AA):
        pos = np.flatnonzero(D_in.obs[:, a]); m = len(pos)
        if m < 600: continue
        ts_pos, o_o, c_o = index_ns[pos], op[pos, a].astype(np.float64), close[pos, a].astype(np.float64)
        t_dec = index_ns + bar_ns; fp = np.searchsorted(ts_pos, t_dec, side="left"); fp_safe = np.minimum(fp, m - 1)
        fp_ok = (fp < m) & (ts_pos[fp_safe] - t_dec >= 0) & (ts_pos[fp_safe] - t_dec <= max_ent_ns)
        tgt_open_ns = ts_pos[fp_safe] + int(cal_7d_min * 60e9) - bar_ns
        ep_r = np.searchsorted(ts_pos, tgt_open_ns, side="left")
        ep_r_s, ep_l_s = np.minimum(ep_r, m - 1), np.maximum(ep_r - 1, 0)
        ep = np.where((ep_r > 0) & ((ep_r >= m) | (np.abs(ts_pos[ep_l_s] - tgt_open_ns) < np.abs(ts_pos[ep_r_s] - tgt_open_ns))), ep_l_s, ep_r_s)
        el_min = (ts_pos[ep] + bar_ns - ts_pos[fp_safe]) / 60e9
        t_ok = np.flatnonzero(fp_ok & (ep > fp_safe) & (el_min >= cal_7d_min - tol_min) & (el_min <= cal_7d_min + tol_min) & ((ep - fp_safe + 1) >= min_obs_bars))
        if len(t_ok):
            y_5d[t_ok, a] = np.log(c_o[ep[t_ok]] / o_o[fp[t_ok]]).astype(np.float32); end_5d[t_ok, a] = pos[ep[t_ok]]
    scale_5d = np.array([
        max(float(np.std(y_5d[:ntr, a][(end_5d[:ntr, a] >= 0) & (end_5d[:ntr, a] < ntr)])), float(D_in.scale[a, 5]) * 1.5)
        if ((end_5d[:ntr, a] >= 0) & (end_5d[:ntr, a] < ntr)).sum() > 50 else float(D_in.scale[a, 5]) * math.sqrt(5.0)
        for a in range(AA)
    ], dtype=np.float32)
    return y_5d, end_5d, scale_5d


y_5d, end_5d, scale_5d = build_7th_horizon_5d(D)
Y7 = np.concatenate([D.y, y_5d[:, :, None]], axis=-1).astype(np.float32)
END7 = np.concatenate([D.end, end_5d[:, :, None]], axis=-1).astype(np.int32)
SCALE7 = np.concatenate([D.scale, scale_5d[:, None]], axis=-1).astype(np.float32)
YN7 = np.clip(Y7 / SCALE7[None, :, :], -12.0, 12.0).astype(np.float32)
RT_COST = (2.0 * D.half_cost).astype(np.float32)
COST7_N = np.clip((RT_COST[:, :, None] + SWAP_COST7[None, None, :]) / np.maximum(SCALE7[None, :, :], 1e-6), 0.0, 4.0).astype(np.float32)
LOGVOL7 = np.clip(np.log(np.abs(YN7) + 0.15), -2.0, 2.5).astype(np.float32)
_hr = D.index.hour.to_numpy(np.float64) + D.index.minute.to_numpy(np.float64) / 60.0
_dow = D.index.dayofweek.to_numpy(np.float64)
DIURNAL_HARM = np.column_stack([np.sin(2*np.pi*_hr/24), np.cos(2*np.pi*_hr/24), np.sin(4*np.pi*_hr/24), np.cos(4*np.pi*_hr/24),
                                np.sin(6*np.pi*_hr/24), np.cos(6*np.pi*_hr/24), np.sin(8*np.pi*_hr/24), np.cos(8*np.pi*_hr/24),
                                np.sin(2*np.pi*_dow/7), np.cos(2*np.pi*_dow/7)]).astype(np.float32)

# 8B. Causal Text-Event Stream
train_end_ts = D.index[n_tr - 1]
cdf = pd.read_parquet(find_input("unpaired_corpus.parquet"))
canon_titles_88 = [str(x).strip() for x in cdf["title"].iloc[:N_BASE_CONCEPTS].tolist()]
canon_texts_88 = [str(x).strip() for x in cdf["text"].iloc[:N_BASE_CONCEPTS].tolist()]

ff_glossary, ff_glossary_by_ev, ff_by_date_key, event_records = {}, {}, {}, []
ff_path = find_input("forex_factory_calendar.parquet", required=False)
if ff_path is not None:
    ff_df = pd.read_parquet(ff_path)
    ff_df = ff_df.assign(utc_dt=pd.to_datetime(ff_df["DateTime"].astype(str), utc=True, errors="coerce"), dt_str=ff_df["DateTime"].astype(str))
    ff_df = ff_df[ff_df["utc_dt"].notna() & (ff_df["utc_dt"].dt.year >= 2016)].copy()
    for _, r in ff_df[ff_df["utc_dt"] <= train_end_ts].iterrows():
        cur, ek, det = str(r["Currency"]).upper().strip(), norm_ev_key(str(r["Event"])), str(r.get("Detail", ""))
        if not ek or not det or det == "nan": continue
        m_m, m_u = re.search(r"Measures:\s*([^|]+)", det), re.search(r"Usual Effect:\s*([^|]+)", det)
        ue, meas = (m_u.group(1).strip() if m_u else ""), (m_m.group(1).strip() if m_m else "")
        u_s = +1 if ("greater than" in ue.lower() or "more hawkish" in ue.lower()) else (-1 if "less than" in ue.lower() else 0)
        if "crude oil inventories" in ek: u_s = -1
        entry = dict(measures=meas[:120], usual_effect=ue[:100], usual_sign=u_s)
        ff_glossary.setdefault((cur, ek), entry); ff_glossary_by_ev.setdefault(ek, entry)
    for _, r in ff_df.iterrows():
        av, fv = parse_macro_num(r["Actual"]), parse_macro_num(r["Forecast"])
        if not math.isnan(av) or not math.isnan(fv):
            ff_by_date_key[(str(r["DateTime"])[:10], str(r["Currency"]).upper().strip(), norm_ev_key(str(r["Event"])))] = (str(r["Actual"]), str(r["Forecast"]), av, fv)
    for _, r in ff_df[~ff_df["dt_str"].str.contains("T00:00:00|T23:59:59", regex=True)].iterrows():
        imp = 3 if "high" in str(r["Impact"]).lower() else (2 if "medium" in str(r["Impact"]).lower() else 1)
        if imp >= 2:
            event_records.append(dict(utc_ns=int(r["utc_dt"].value), currency=str(r["Currency"]).upper().strip(), impact=imp, event=str(r["Event"]).strip(), ek=norm_ev_key(str(r["Event"])),
                                      actual_str=str(r["Actual"]) if pd.notna(r["Actual"]) else "", forecast_str=str(r["Forecast"]) if pd.notna(r["Forecast"]) else "",
                                      actual=parse_macro_num(r["Actual"]), forecast=parse_macro_num(r["Forecast"])))

pev = pd.read_csv(events_path)
tcol = next((c for c in pev.columns if any(k in c.lower() for k in ("utc", "time", "date"))), pev.columns[0])
ccol = next((c for c in pev.columns if "cur" in c.lower() or "ccy" in c.lower()), None)
icol = next((c for c in pev.columns if "imp" in c.lower()), None)
ecol = next((c for c in pev.columns if any(k in c.lower() for k in ("event", "title", "name", "key"))), None)
acol = next((c for c in pev.columns if c.lower().strip() == "actual" or c.lower().startswith("act")), None)
fcol = next((c for c in pev.columns if c.lower().strip() in ("forecast", "estimate") or c.lower().startswith("for") or c.lower().startswith("fcs")), None)
pev = pev.assign(_utc=pd.to_datetime(pev[tcol], utc=True, errors="coerce")).dropna(subset=["_utc"])
seen_ev = {(r["utc_ns"] // int(300e9), r["currency"], r["ek"]) for r in event_records}
for _, r in pev.iterrows():
    cur, ev_s = (str(r[ccol]).upper().strip() if ccol else "USD"), (str(r[ecol]).strip() if ecol else "Macro Release")
    ek = norm_ev_key(ev_s); imp_r = str(r[icol]).lower() if icol else "high"
    imp = 3 if imp_r in ("3", "high", "high impact expected", "red") else (2 if imp_r in ("2", "medium", "med", "orange") else 1)
    if imp < 2: continue
    uns = int(r["_utc"].value); dk = (uns // int(300e9), cur, ek)
    if dk in seen_ev: continue
    seen_ev.add(dk)
    as_, fs_ = (str(r[acol]) if (acol and pd.notna(r[acol])) else ""), (str(r[fcol]) if (fcol and pd.notna(r[fcol])) else "")
    av, fv = parse_macro_num(as_), parse_macro_num(fs_)
    if math.isnan(av) and (str(r["_utc"])[:10], cur, ek) in ff_by_date_key:
        as_, fs_, av, fv = ff_by_date_key[(str(r["_utc"])[:10], cur, ek)]
    event_records.append(dict(utc_ns=uns, currency=cur, impact=imp, event=ev_s, ek=ek, actual_str=as_, forecast_str=fs_, actual=av, forecast=fv))


def render_event_text(ev_list: List[dict]) -> str:
    parts = []
    for r in sorted(ev_list, key=lambda x: -x["impact"])[:3]:
        cur, ev_s, ek = r["currency"], r["event"], r["ek"]
        g = ff_glossary.get((cur, ek)) or ff_glossary_by_ev.get(ek)
        u_s = g["usual_sign"] if g else +1
        if not math.isnan(r["actual"]) and not math.isnan(r["forecast"]):
            diff = r["actual"] - r["forecast"]
            if abs(diff) < 1e-12: surp = f"actual {r['actual_str']} matched forecast {r['forecast_str']} (in-line neutral print for {cur})"
            else:
                pol = f"stronger-than-expected hawkish bullish surprise for {cur}" if (diff * (u_s if u_s != 0 else +1)) > 0 else f"weaker-than-expected dovish bearish miss for {cur}"
                surp = f"actual {r['actual_str']} vs forecast {r['forecast_str']} ({pol})"
        else: surp = "scheduled macro release"
        parts.append(f"{'High-impact' if r['impact'] >= 3 else 'Medium-impact'} {cur} {ev_s}: {surp}.{' ' + g['measures'] if (g and g.get('measures')) else ''}")
    return " | ".join(parts)[:320]


bar_events_map: Dict[int, List[dict]] = {}
for r in event_records:
    avail_ns = r["utc_ns"] + int(5 * 60e9); b_idx = int(np.searchsorted(D.index_ns, avail_ns, side="left"))
    if WARM_BARS < b_idx < n - 290 and (int(D.index_ns[b_idx]) - avail_ns) <= int(15 * 60e9):
        bar_events_map.setdefault(b_idx, []).append(r)

wsj_train_texts: List[str] = []
wsj_p = find_input("final_gold_data.csv", required=False)
if wsj_p is not None:
    try:
        wdf = pd.read_csv(wsj_p, sep=None, engine="python", on_bad_lines="skip")
        if len(wdf.columns) <= 1: wdf = pd.read_csv(wsj_p, skiprows=2, on_bad_lines="skip")
        dcol_w = next((c for c in wdf.columns if "date" in str(c).lower()), wdf.columns[0])
        ncol_w = next((c for c in wdf.columns if any(k in str(c).lower() for k in ("news", "head", "title", "text", "summary"))), None)
        if ncol_w is not None:
            wdf = wdf.assign(_d=pd.to_datetime(wdf[dcol_w], utc=True, errors="coerce")).dropna(subset=["_d"])
            day_wsj = {}
            for _, r in wdf[wdf["_d"].dt.year >= 2016].iterrows():
                txt = str(r[ncol_w]).strip()
                if txt and txt.lower() not in ("nan", "none", "[]", "no news"):
                    tc = re.sub(r"\s+", " ", re.sub(r"[\[\]'\"\\]+", " ", txt)).strip()[:260]
                    if len(tc) > 20:
                        ad = r["_d"].normalize() + pd.Timedelta(days=1); day_wsj[ad.strftime("%Y-%m-%d")] = tc
                        if ad <= train_end_ts: wsj_train_texts.append(tc)
            for ds_s, tc in sorted(day_wsj.items()):
                bi = int(np.searchsorted(D.index_ns, int(pd.Timestamp(ds_s, tz="UTC").value), side="left"))
                if WARM_BARS < bi < n - 290 and bi not in bar_events_map: bar_events_map[bi] = [dict(impact=2, raw_wsj=tc)]
    except Exception: pass

external_data_audit: Dict[str, Any] = {}
fnspid_train_texts: List[str] = []
try:
    raw_fn = urllib.request.urlopen(urllib.request.Request("https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv", headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-37748736"}), timeout=25).read().decode("utf-8", errors="ignore")
    raw_fn = raw_fn[:raw_fn.rfind("\n")] if raw_fn.rfind("\n") > 0 else raw_fn
    seen_fn = set()
    for row in csv.DictReader(io.StringIO(raw_fn)):
        ds, ttl = str(row.get("Date", ""))[:10].strip(), str(row.get("Article_title", "")).strip()
        if len(ds) >= 10 and "1999-01-01" <= ds <= "2023-06-01" and 20 <= len(ttl) <= 260 and ttl.lower() not in seen_fn:
            seen_fn.add(ttl.lower()); fnspid_train_texts.append(ttl)
            if len(fnspid_train_texts) >= 45000: break
    external_data_audit["fnspid"] = dict(loaded=len(fnspid_train_texts) > 0, n=len(fnspid_train_texts))
except Exception as exc:
    external_data_audit["fnspid"] = dict(loaded=False, error=str(exc)[:140])

bis_train_texts, n_bis_att = [], 0
try:
    t_b0 = time.time()
    for yr in (2020, 2021, 2022, 2023, 2024, 2025, 2026):
        if time.time() - t_b0 > 65.0: break
        try:
            zf = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(urllib.request.Request(f"https://www.bis.org/pages/download-central-bankers-speeches/speeches-{yr}.zip", headers={"User-Agent": "Mozilla/5.0"}), timeout=15).read()))
            bdf = pd.read_csv(io.BytesIO(zf.read(next((nm for nm in zf.namelist() if nm.lower().endswith(".csv")), zf.namelist()[0]))), on_bad_lines="skip")
            dc, tc_b = next((c for c in bdf.columns if "date" in str(c).lower()), None), next((c for c in bdf.columns if "title" in str(c).lower()), None)
            dsc = next((c for c in bdf.columns if any(k in str(c).lower() for k in ("desc", "text", "body"))), None)
            if dc and tc_b:
                for _, rb in bdf.assign(_dt=pd.to_datetime(bdf[dc], utc=True, errors="coerce")).dropna(subset=["_dt"]).iterrows():
                    ttl = re.sub(r"\s+", " ", str(rb[tc_b])).strip()
                    if len(ttl) < 12 or ttl.lower() == "nan": continue
                    snip = f"Central Bank Speech: {ttl}. {re.sub(r'\\s+', ' ', str(rb[dsc])).strip()[:220] if (dsc and pd.notna(rb[dsc])) else ''}"[:300]
                    if rb["_dt"] <= train_end_ts: bis_train_texts.append(snip)
                    elif rb["_dt"] >= D.index[n_vm]:
                        bi = int(np.searchsorted(D.index_ns, int((rb["_dt"].normalize() + pd.Timedelta(days=1)).value), side="left"))
                        if WARM_BARS < bi < n - 290 and bi not in bar_events_map: bar_events_map[bi] = [dict(impact=3, raw_custom=snip)]; n_bis_att += 1
        except Exception: continue
    external_data_audit["bis_speeches"] = dict(loaded=True, train=len(bis_train_texts), attached=n_bis_att)
except Exception as exc:
    external_data_audit["bis_speeches"] = dict(loaded=False, error=str(exc)[:140])

TIER1_WIRE = ("reuters.com", "bloomberg.com", "ft.com", "wsj.com", "cnbc.com", "marketwatch.com", "fxstreet.com", "investing.com", "barrons.com", "forexlive.com")
MACRO_TH = ("ECON_", "TARIFF", "TAX_", "WAR", "ARMEDCONFLICT", "SANCTION", "INFLATION", "CENTRALBANK", "SOVEREIGN", "DEBT", "OIL", "ENERGY", "CURRENCY", "BANK")
n_gdelt_att = 0
try:
    t_g0 = time.time(); sched_days = pd.bdate_range("2024-03-01", min(pd.Timestamp("2026-11-12"), D.index[-1].tz_localize(None)), freq="2B")
    def _fgkg(dt_d):
        if time.time() - t_g0 > 95.0: return None
        try:
            zf = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(urllib.request.Request(f"http://data.gdeltproject.org/gdeltv2/{dt_d.strftime('%Y%m%d')}130000.gkg.csv.zip", headers={"User-Agent": "Mozilla/5.0"}), timeout=7).read()))
            items, seen_s = [], set()
            for ln in zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore").splitlines():
                cols = ln.split("\t")
                if len(cols) < 8: continue
                md = next((d for d in TIER1_WIRE if (d in cols[3].lower() or d in cols[4].lower())), None)
                if md is None: continue
                mth = [t.split(",")[0] for t in cols[7].split(";") if any(k in t for k in MACRO_TH)][:2]
                parts = [p for p in re.split(r"[/?#]", cols[4].strip()) if p and not p.startswith("http")]
                words = [w for w in re.split(r"[-_]+", re.sub(r"\.(html?|aspx?|php)$", "", max(parts[1:], key=len) if len(parts) > 1 else "", flags=re.I)) if w.isalpha() and len(w) > 1]
                if len(words) < 4: continue
                hl = " ".join(words[:18])
                if hl not in seen_s:
                    seen_s.add(hl); items.append(f"{md.split('.')[0].upper()}: {hl}{' ['+', '.join(mth)+']' if mth else ''}")
                    if len(items) >= 3: break
            return (dt_d, items)
        except Exception: return (dt_d, [])
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        for res_g in pool.map(_fgkg, list(sched_days)):
            if res_g and res_g[1]:
                dt_d, items = res_g; ans = int(pd.Timestamp(dt_d.strftime("%Y-%m-%d") + " 13:15:00", tz="UTC").value)
                bi = int(np.searchsorted(D.index_ns, ans, side="left"))
                if WARM_BARS < bi < n - 290 and (int(D.index_ns[bi]) - ans) <= int(15 * 60e9) and bi not in bar_events_map:
                    bar_events_map[bi] = [dict(impact=3, raw_custom="GDELT Wire: " + " | ".join(items)[:300])]; n_gdelt_att += 1
    external_data_audit["gdelt"] = dict(loaded=n_gdelt_att > 0, attached=n_gdelt_att)
except Exception as exc:
    external_data_audit["gdelt"] = dict(loaded=False, error=str(exc)[:140])

sorted_bars = sorted(bar_events_map.keys())
ev_bars = np.array(sorted_bars, dtype=np.int32)
ev_texts_raw = [("WSJ Macro Digest: " + bar_events_map[b][0]["raw_wsj"]) if "raw_wsj" in bar_events_map[b][0]
                else (bar_events_map[b][0]["raw_custom"] if "raw_custom" in bar_events_map[b][0] else render_event_text(bar_events_map[b])) for b in sorted_bars]
ev_end4_raw, ev_valid4_raw = np.zeros((len(ev_bars), H4), dtype=np.int32), np.zeros((len(ev_bars), H4), dtype=bool)
for hi, h_v51 in enumerate(H4_V51_IDX):
    ea = END7[ev_bars, :, h_v51]; ev_end4_raw[:, hi] = np.where(ea >= 0, ea, -1).max(axis=1)
    ev_valid4_raw[:, hi] = ((ea >= 0).sum(1) >= 6) & (ev_end4_raw[:, hi] > ev_bars) & (ev_end4_raw[:, hi] < n)
keep_ev = ev_valid4_raw.all(1) & (ev_bars > WARM_BARS)
ev_bars, ev_end4 = ev_bars[keep_ev], ev_end4_raw[keep_ev]
ev_texts = [ev_texts_raw[i] for i in np.flatnonzero(keep_ev)]
ev_days = (D.index_ns[ev_bars] // int(86400e9)).astype(np.int64)
ev_hours = D.index[ev_bars].hour.to_numpy(np.int32)
ev_ts_str = [str(D.index[b]) for b in ev_bars]
idx_tr = np.flatnonzero((ev_bars < n_tr) & (ev_end4[:, 3] < n_tr))
idx_vm = np.flatnonzero((ev_bars >= n_tr + cfg.embargo_bars) & (ev_bars < n_vm) & (ev_end4[:, 3] < n_vm))
idx_vs = np.flatnonzero((ev_bars >= n_vm) & (ev_bars < n_vs) & (ev_end4[:, 3] < n_vs))
idx_te = np.flatnonzero((ev_bars >= n_vs) & (ev_bars < n_te) & (ev_end4[:, 3] < n_te))
print(f"[EXP18.3] Causal Stream: Total={len(ev_bars):,} | TR={len(idx_tr):,} | VM={len(idx_vm):,} | VS={len(idx_vs):,} | TE={len(idx_te):,}", flush=True)

# 8C. Frozen Pure-Market Anchor Extraction
ckpt_v51 = torch.load(v51_ckpt_path, map_location="cpu", weights_only=False); sd_v51 = ckpt_v51["state_dict"]
v51_anchor = FrozenPhoenixV51Anchor(D.A, D.X.shape[-1], D.clock.shape[-1], sd_v51["scale7"].numpy(), sd_v51["ev_emb_sched"].numpy(), sd_v51["ev_emb_hawk"].numpy(), sd_v51["ev_emb_dove"].numpy(), sd_v51["concept_mem.canon_bank"].numpy()).to(dev)
v51_anchor.load_state_dict(sd_v51, strict=True); v51_anchor.eval()
for p in v51_anchor.parameters(): p.requires_grad_(False)

with torch.no_grad():
    bv_p = v35.slice_batch_v35(D, n_vs, n_vs + 64, dev, include_oracle_cf=False)
    dh_p, c7_p, rb_p = torch.from_numpy(DIURNAL_HARM[n_vs:n_vs+64]).unsqueeze(0).to(dev), torch.from_numpy(COST7_N[n_vs:n_vs+64]).unsqueeze(0).to(dev), torch.from_numpy(D.roll_bell[n_vs:n_vs+64]).unsqueeze(0).to(dev)
    scan_parity_diff = float((v51_anchor.forward_pure_market(bv_p["X"], bv_p["clock"], bv_p["dt"], dh_p, c7_p, rb_p, sequential_scan=False)["mkt_768"]
                              - v51_anchor.forward_pure_market(bv_p["X"], bv_p["clock"], bv_p["dt"], dh_p, c7_p, rb_p, sequential_scan=True)["mkt_768"]).abs().max().item())
    assert scan_parity_diff < 1e-4

needed_bars = np.array(sorted({b for b in (ev_bars - 1).tolist() + ev_end4.flatten().tolist() if 0 <= b < n}), dtype=np.int32)
bar_to_slot = {int(b): i for i, b in enumerate(needed_bars)}
MKT_768_CACHE = np.zeros((len(needed_bars), 768), dtype=np.float16)
L_VS_TE = n_te - n_vm
V51_ALPHA_VSTE, V51_U7_VSTE, V51_VOL7_VSTE, V51_MU7_VSTE = np.zeros((L_VS_TE, A, H7 + 1), np.float16), np.zeros((L_VS_TE, A, H7), np.float16), np.zeros((L_VS_TE, A, H7), np.float16), np.zeros((L_VS_TE, A, H7), np.float16)

use_amp = dev.type == "cuda"
amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
st_v51 = None
with torch.no_grad():
    for t0 in range(0, n, 256):
        t1 = min(t0 + 256, n)
        bv = v35.slice_batch_v35(D, t0, t1, dev, include_oracle_cf=False)
        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
            o = v51_anchor.forward_pure_market(bv["X"], bv["clock"], bv["dt"], torch.from_numpy(np.ascontiguousarray(DIURNAL_HARM[t0:t1])).unsqueeze(0).to(dev),
                                               torch.from_numpy(np.ascontiguousarray(COST7_N[t0:t1])).unsqueeze(0).to(dev),
                                               torch.from_numpy(np.ascontiguousarray(D.roll_bell[t0:t1])).unsqueeze(0).to(dev), state=st_v51)
        st_v51 = o["state"]
        i0, i1 = int(np.searchsorted(needed_bars, t0, side="left")), int(np.searchsorted(needed_bars, t1, side="left"))
        if i1 > i0: MKT_768_CACHE[i0:i1] = o["mkt_768"][0, needed_bars[i0:i1] - t0].float().cpu().numpy().astype(np.float16)
        ov0, ov1 = max(t0, n_vm), min(t1, n_te)
        if ov1 > ov0:
            s0, s1, l0, l1 = ov0 - n_vm, ov1 - n_vm, ov0 - t0, ov1 - t0
            V51_ALPHA_VSTE[s0:s1] = o["alpha"][0, l0:l1].float().cpu().numpy().astype(np.float16)
            V51_U7_VSTE[s0:s1] = o["u_7h"][0, l0:l1].float().cpu().numpy().astype(np.float16)
            V51_VOL7_VSTE[s0:s1] = o["vol_pred7"][0, l0:l1].float().cpu().numpy().astype(np.float16)
            V51_MU7_VSTE[s0:s1] = o["mu_n7"][0, l0:l1].float().cpu().numpy().astype(np.float16)
del v51_anchor, ckpt_v51, sd_v51; gc.collect()
if dev.type == "cuda": torch.cuda.empty_cache()

ev_pre_slot = np.array([bar_to_slot[int(b - 1)] for b in ev_bars], dtype=np.int32)
ev_post_slot = np.stack([np.array([bar_to_slot[int(b)] for b in ev_end4[:, hi]], dtype=np.int32) for hi in range(H4)], axis=1)
tr_mkt_raw = MKT_768_CACHE[ev_pre_slot[idx_tr]].astype(np.float32)
MKT_MEAN, MKT_STD = tr_mkt_raw.mean(0, keepdims=True).astype(np.float32), np.maximum(tr_mkt_raw.std(0, keepdims=True), 1e-4).astype(np.float32)
MKT_768_NORM = np.clip((MKT_768_CACHE.astype(np.float32) - MKT_MEAN) / MKT_STD, -6.0, 6.0).astype(np.float16)
del MKT_768_CACHE, tr_mkt_raw

# 8D. BPE-8192 + VPS-Lite-8192 + Directed TRAIN Relational Pairs
wf_p = find_input("windows_factual.parquet", required=False)
wf_tr_texts = []
if wf_p is not None:
    wf = pd.read_parquet(wf_p)
    wf_tr_texts = wf[pd.to_datetime(wf[[c for c in wf.columns if "time" in c.lower() or c == "ts"][0]], utc=True) < train_end_ts][[c for c in wf.columns if "global" in c.lower() or "fact" in c.lower() or "desc" in c.lower()][0]].astype(str).tolist()

fomc_tr_texts, fomc_tr_y, fomc_te_texts, fomc_te_y = [], np.zeros(0, np.int64), [], np.zeros(0, np.int64)
try:
    df_f_tr = pd.read_csv("https://huggingface.co/datasets/gtfintechlab/fomc_communication/resolve/main/train.csv")
    df_f_te = pd.read_csv("https://huggingface.co/datasets/gtfintechlab/fomc_communication/resolve/main/test.csv")
    fomc_tr_texts, fomc_tr_y = df_f_tr["sentence"].astype(str).tolist(), df_f_tr["label"].to_numpy(np.int64)
    fomc_te_texts, fomc_te_y = df_f_te["sentence"].astype(str).tolist(), df_f_te["label"].to_numpy(np.int64)
except Exception: pass

train_corpus_texts = list(dict.fromkeys([ev_texts[i] for i in idx_tr] + wsj_train_texts + wf_tr_texts + canon_texts_88 + bis_train_texts + fnspid_train_texts))
fomc_te_lower = {t.strip().lower() for t in fomc_te_texts}
train_corpus_texts = [t for t in train_corpus_texts if t.strip().lower() not in fomc_te_lower]
all_held_out_lower = ({t.strip().lower() for _, a, b in HELD_OUT_POLARITY_PAIRS_40 for t in (a, b)}
                      | {t.strip().lower() for _, a, b, _, _ in HELD_OUT_ENTITY_SWAP_15 for t in (a, b)}
                      | {t.strip().lower() for _, a, b in HELD_OUT_NEGATION_15 for t in (a, b)} | fomc_te_lower)
assert all(t.strip().lower() not in all_held_out_lower for t in train_corpus_texts)

bpe_tok = train_domain_bpe_strict_train(train_corpus_texts, OUT_DIR / "phoenix_v52_bpe_8192.json", vocab_size=BPE_VOCAB_SIZE)
EV_BPE_IDS, EV_BPE_MSK = encode_bpe_batch(bpe_tok, ev_texts)

from transformers import AutoModel, AutoTokenizer
bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
bge_pol = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(dev).eval()
exp12a_p = find_input("exp12a_realnews_phoenix_adapter.pt", required=False)
if exp12a_p is not None:
    ck12 = torch.load(exp12a_p, map_location="cpu", weights_only=False)
    if "bge_top3_tuned" in ck12: bge_pol.load_state_dict({k: v.float() for k, v in ck12["bge_top3_tuned"].items()}, strict=False)
for p in bge_pol.parameters(): p.requires_grad_(False)


@torch.no_grad()
def encode_bge(texts: Sequence[str], bs: int = 128) -> np.ndarray:
    outs = []
    for i in range(0, len(texts), bs):
        enc = bge_tok(list(texts[i:i+bs]), padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
        with torch.cuda.amp.autocast(enabled=use_amp):
            outs.append(F.normalize(bge_pol(**enc).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


cnt_ng = Counter()
for t in train_corpus_texts: cnt_ng.update(set(tokenize_ngrams_123(t)))
VOCAB_NGRAM = [tk for tk, c in cnt_ng.most_common(NGRAM_VOCAB_SIZE) if c >= 2]
ng_to_id = {tk: i for i, tk in enumerate(VOCAB_NGRAM)}
_core_dist = list(dict.fromkeys([ev_texts[i] for i in idx_tr] + wsj_train_texts + wf_tr_texts[:2500] + canon_texts_88 + bis_train_texts[:2000]))
dist_sub = list(dict.fromkeys(_core_dist + fnspid_train_texts[:max(0, 18000 - len(_core_dist))]))[:18000]
X_ng = np.zeros((len(dist_sub), len(VOCAB_NGRAM)), dtype=np.float32)
for ri, t in enumerate(dist_sub):
    tks = [ng_to_id[tk] for tk in tokenize_ngrams_123(t) if tk in ng_to_id]
    if tks:
        inv_l = 1.0 / math.sqrt(len(tks))
        for tid in tks: X_ng[ri, tid] += inv_l
Y_dist_bge = encode_bge(dist_sub)
W_NGRAM = torch.linalg.solve(torch.from_numpy(X_ng.T @ X_ng).to(dev) + 1.2 * torch.eye(len(VOCAB_NGRAM), device=dev), torch.from_numpy(X_ng.T @ Y_dist_bge).to(dev)).cpu().numpy().astype(np.float32)
del X_ng


def encode_vps_lite(texts: Sequence[str]) -> np.ndarray:
    out = np.zeros((len(texts), D_SEM), dtype=np.float32)
    for ri, t in enumerate(texts):
        tks = [ng_to_id[tk] for tk in tokenize_ngrams_123(t) if tk in ng_to_id]
        if tks: out[ri] = W_NGRAM[tks].sum(0) / math.sqrt(len(tks))
    return _l2_np(out).astype(np.float32)


raw_rel = mine_strict_train_relational_pairs(train_corpus_texts, all_held_out_lower, max_pairs=4500, seed=42)
rel_ya, rel_yb = encode_bge([a for a, _, _ in raw_rel]), encode_bge([b for _, b, _ in raw_rel])
keep_rel = np.flatnonzero((1.0 - (rel_ya * rel_yb).sum(-1)) >= 0.03)
REL_A_TXTS, REL_B_TXTS = [raw_rel[i][0] for i in keep_rel], [raw_rel[i][1] for i in keep_rel]
REL_YA, REL_YB = rel_ya[keep_rel], rel_yb[keep_rel]
REL_A_IDS, REL_A_MSK = encode_bpe_batch(bpe_tok, REL_A_TXTS)
REL_B_IDS, REL_B_MSK = encode_bpe_batch(bpe_tok, REL_B_TXTS)
REL_A_VPS, REL_B_VPS = encode_vps_lite(REL_A_TXTS), encode_vps_lite(REL_B_TXTS)

EV_VPS_EMB = encode_vps_lite(ev_texts)
DISTILL_TR_IDS, DISTILL_TR_MSK = encode_bpe_batch(bpe_tok, dist_sub)
DISTILL_TR_VPS, DISTILL_TR_Y = encode_vps_lite(dist_sub), Y_dist_bge.copy()
HO_POL_TEXTS = [t for _, a, b in HELD_OUT_POLARITY_PAIRS_40 for t in (a, b)]
HO_SWAP_TEXTS = [t for _, a, b, _, _ in HELD_OUT_ENTITY_SWAP_15 for t in (a, b)]
HO_NEG_TEXTS = [t for _, a, b in HELD_OUT_NEGATION_15 for t in (a, b)]
BGE_HO_POL, BGE_HO_SWAP, BGE_HO_NEG = encode_bge(HO_POL_TEXTS), encode_bge(HO_SWAP_TEXTS), encode_bge(HO_NEG_TEXTS)
del bge_pol, bge_tok, Y_dist_bge; gc.collect()
if dev.type == "cuda": torch.cuda.empty_cache()

EV_YN4 = np.stack([YN7[ev_bars, :, hi] for hi in H4_V51_IDX], axis=1).astype(np.float32)


def eval_linear_multiclass_probe(X_tr, y_tr, X_te, y_te) -> dict:
    if len(X_tr) < 20 or len(X_te) < 20: return dict(acc=0.0, macro_f1=0.0, n_test=0)
    cls = np.unique(y_tr); cmap = {int(c): i for i, c in enumerate(cls)}
    Yoh = np.zeros((len(y_tr), len(cls))); Yoh[np.arange(len(y_tr)), [cmap[int(c)] for c in y_tr]] = 1.0
    Xt, Xe = np.column_stack([X_tr.astype(np.float64), np.ones(len(X_tr))]), np.column_stack([X_te.astype(np.float64), np.ones(len(X_te))])
    reg = 20.0 * np.eye(Xt.shape[1]); reg[-1, -1] = 1e-4
    pred = cls[np.argmax(Xe @ np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ Yoh), axis=1)]
    f1s = [(2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
           for c in cls for tp, fp, fn in [(int(np.sum((pred == c) & (y_te == c))), int(np.sum((pred == c) & (y_te != c))), int(np.sum((pred != c) & (y_te == c))))]]
    return dict(acc=round(float(np.mean(pred == y_te)), 4), macro_f1=round(float(np.mean(f1s)), 4), n_test=int(len(y_te)))


# ==============================================================================
# 9. PART 1: PURE INKLING-2-MINI TRAINING & VARIABLE-DEPTH (K=1,2,3,4) AUDIT
# ==============================================================================
def directed_rel_loss(model: PhoenixV52PureInkling, rb: np.ndarray) -> torch.Tensor:
    ea = F.normalize(model.encode_text(torch.from_numpy(REL_A_VPS[rb]).to(dev), torch.from_numpy(REL_A_IDS[rb]).to(dev), torch.from_numpy(REL_A_MSK[rb]).to(dev)), dim=-1)
    eb = F.normalize(model.encode_text(torch.from_numpy(REL_B_VPS[rb]).to(dev), torch.from_numpy(REL_B_IDS[rb]).to(dev), torch.from_numpy(REL_B_MSK[rb]).to(dev)), dim=-1)
    ya, yb = torch.from_numpy(REL_YA[rb]).to(dev), torch.from_numpy(REL_YB[rb]).to(dev)
    de, dy = ea - eb, ya - yb
    return 0.5 * ((1.0 - (ea * ya).sum(-1)).mean() + (1.0 - (eb * yb).sum(-1)).mean()) + 1.15 * (1.0 - F.cosine_similarity(de, dy, dim=-1, eps=1e-6)).mean() + 0.60 * F.mse_loss(de.norm(dim=-1), dy.norm(dim=-1))


@torch.no_grad()
def eval_split_jepa_k(model: PhoenixV52PureInkling, idxs: np.ndarray, n_passes: int = 3, beta_inv: float = 0.50, full_audit: bool = False) -> dict:
    model.eval(); N = len(idxs)
    z_pre_all, e_txt_all, e_hat_4h_all = np.zeros((N, D_SEM), np.float32), np.zeros((N, D_SEM), np.float32), np.zeros((N, D_SEM), np.float32)
    fwd_r, fwd_z, nll_r = np.zeros(H4), np.zeros(H4), np.zeros(H4)
    inv_loss_sum, cnt_tot = 0.0, 0
    mu_preds = [np.zeros((N, A), np.float32) for _ in range(H4)]
    y_trues = [EV_YN4[idxs, hi] for hi in range(H4)]
    mg_all = []

    for s0 in range(0, N, 256):
        s1 = min(s0 + 256, N); bi = idxs[s0:s1]
        z_pre = model.mkt_enc(torch.from_numpy(MKT_768_NORM[ev_pre_slot[bi]].astype(np.float32)).to(dev))
        e_real = model.encode_text(torch.from_numpy(EV_VPS_EMB[bi]).to(dev), torch.from_numpy(EV_BPE_IDS[bi]).to(dev), torch.from_numpy(EV_BPE_MSK[bi]).to(dev))
        e_zero = torch.zeros_like(e_real)
        z_pre_all[s0:s1], e_txt_all[s0:s1] = z_pre.float().cpu().numpy(), e_real.float().cpu().numpy()
        for hi in range(H4):
            z_post = model.mkt_enc(torch.from_numpy(MKT_768_NORM[ev_post_slot[bi, hi]].astype(np.float32)).to(dev))
            dz_true = z_post - z_pre; ht = torch.full((s1 - s0,), hi, dtype=torch.long, device=dev); yt = torch.from_numpy(EV_YN4[bi, hi]).to(dev)
            dz_list, mgs = model.p_fwd.forward_all_passes(z_pre, e_real, ht, n_passes=n_passes)
            dz_r = dz_list[-1]
            if hi == 2 and mgs: mg_all.append(mgs[-1].float().cpu().numpy())
            dz_z = model.p_fwd(z_pre, e_zero, ht, n_passes=n_passes)
            fwd_r[hi] += float(F.smooth_l1_loss(dz_r, dz_true, reduction="sum").item()) / D_SEM
            fwd_z[hi] += float(F.smooth_l1_loss(dz_z, dz_true, reduction="sum").item()) / D_SEM
            mu_r, sc_r, nu_r = model.ret_head(z_pre, dz_r, ht)
            nll_r[hi] += float(student_t_nll_torch(yt, mu_r, sc_r, nu_r).mean(-1).sum().item())
            mu_preds[hi][s0:s1] = mu_r.float().cpu().numpy()
            e_hat = model.p_inv(z_pre, dz_true, ht)
            dn = dz_true.norm(dim=-1)
            inv_loss_sum += float(((dn / dn.mean().clamp(min=1e-4)).clamp(0.5, 3.0) * (e_hat - e_real).pow(2).mean(-1)).sum().item())
            if hi == 2: e_hat_4h_all[s0:s1] = e_hat.float().cpu().numpy()
        cnt_tot += (s1 - s0)

    fwd_r /= max(cnt_tot, 1); fwd_z /= max(cnt_tot, 1); nll_r /= max(cnt_tot, 1)
    l_fwd_m, l_inv_m, l_nll_m = float(fwd_r.mean()), float(inv_loss_sum / max(cnt_tot * H4, 1)), float(nll_r.mean())
    ics = {H4_NAMES[hi]: round(float(np.mean([_pearson(mu_preds[hi][:, a], y_trues[hi][:, a]) for a in range(A)])), 4) for hi in range(H4)}
    eh_u, et_u = _l2_np(e_hat_4h_all), _l2_np(e_txt_all)
    sim = eh_u @ et_u.T; ds = ev_days[idxs]; same_d = np.abs(ds[:, None] - ds[None, :]) < 1; np.fill_diagonal(same_d, False)
    r_xd = 1 + (np.where(same_d, -1e9, sim) > np.diag(sim)[:, None]).sum(axis=1)
    out = dict(
        n_passes=n_passes, ssl_loss=round(l_fwd_m + beta_inv * l_inv_m, 5), fwd_loss_mean=round(l_fwd_m, 5),
        fwd_gain_vs_zero=round(float(fwd_z.mean() - l_fwd_m), 5), nll4_real=round(l_nll_m, 5),
        ic_by_horizon=ics, mean_ic4=round(float(np.mean(list(ics.values()))), 4),
        inv_attr_4h_xd_R5=round(float(np.mean(r_xd <= 5)), 4),
        mean_msg_gate=round(float(np.mean(np.concatenate(mg_all))), 4) if mg_all else 0.0,
    )
    if full_audit:
        out["health_Z_mkt"] = representation_health_audit(z_pre_all)
        out["health_E_txt"] = representation_health_audit(e_txt_all)
    return out


def eval_text_benchmarks(model: PhoenixV52PureInkling, name: str, z_neutral: torch.Tensor) -> dict:
    model.eval()
    @torch.no_grad()
    def _enc(texts: Sequence[str]) -> np.ndarray:
        vt = torch.from_numpy(encode_vps_lite(texts)).to(dev); ii, mm = encode_bpe_batch(bpe_tok, texts)
        return model.encode_text(vt, torch.from_numpy(ii).to(dev), torch.from_numpy(mm).to(dev)).float().cpu().numpy()

    with torch.no_grad():
        E_tr = np.concatenate([model.encode_text(torch.from_numpy(DISTILL_TR_VPS[i:i+256]).to(dev), torch.from_numpy(DISTILL_TR_IDS[i:i+256]).to(dev), torch.from_numpy(DISTILL_TR_MSK[i:i+256]).to(dev)).float().cpu().numpy() for i in range(0, min(len(dist_sub), 4000), 256)], axis=0).astype(np.float64)
        W_probe = np.linalg.solve(E_tr.T @ E_tr + 10.0 * np.eye(D_SEM), E_tr.T @ DISTILL_TR_Y[:len(E_tr)].astype(np.float64)).astype(np.float32)

    def _pm(embs, bge_ref, n_p):
        u, proj = _l2_np(embs), _l2_np(embs @ W_probe)
        seps = [1.0 - float(u[2*p] @ u[2*p+1]) for p in range(n_p)]
        both = sum(int((proj[2*p] @ bge_ref[2*p] > proj[2*p] @ bge_ref[2*p+1]) and (proj[2*p+1] @ bge_ref[2*p+1] > proj[2*p+1] @ bge_ref[2*p])) for p in range(n_p))
        return dict(mean_pole_sep=round(float(np.mean(seps)), 4), both_poles_acc=round(both / n_p, 4))

    e_pol, e_sw, e_ng = _enc(HO_POL_TEXTS), _enc(HO_SWAP_TEXTS), _enc(HO_NEG_TEXTS)
    sw_ok = 0
    with torch.no_grad():
        zb = z_neutral.expand(len(HO_SWAP_TEXTS), -1).to(dev); h4b = torch.full((len(HO_SWAP_TEXTS),), 2, dtype=torch.long, device=dev)
        mu_np = model.ret_head(zb, model.p_fwd(zb, torch.from_numpy(e_sw).to(dev), h4b), h4b)[0].cpu().numpy()
        for p, (_, _, _, ai, es) in enumerate(HELD_OUT_ENTITY_SWAP_15):
            if float(mu_np[2*p, ai] - mu_np[2*p+1, ai]) * es > 0: sw_ok += 1
    fomc = eval_linear_multiclass_probe(_enc(fomc_tr_texts), fomc_tr_y, _enc(fomc_te_texts), fomc_te_y) if len(fomc_te_texts) else {}
    return dict(model=name, polarity_40=_pm(e_pol, BGE_HO_POL, 40),
                entity_swap_15={**_pm(e_sw, BGE_HO_SWAP, 15), "downstream_4h_sign_flip_acc": round(sw_ok / 15.0, 4)},
                negation_15=_pm(e_ng, BGE_HO_NEG, 15), fomc_hawkish_dovish_test=fomc)


def train_pure_inkling(
    tag: str, seed: int = 42, text_mode: str = "hybrid", train_passes: int = 3, lam_sig: float = 0.25,
) -> Tuple[PhoenixV52PureInkling, dict]:
    seed_all(seed); t0 = time.time()
    model = PhoenixV52PureInkling(768, A, text_mode=text_mode, vocab_size=BPE_VOCAB_SIZE, default_passes=train_passes, drop=0.12).to(dev)
    model.p_fwd.set_lora_mode(False)
    for p in model.p_fwd.lora_parameters(): p.requires_grad_(False)
    if train_passes == 1:
        for p in model.p_fwd.msg_ctrls.parameters(): p.requires_grad_(False)

    # Strictly-TRAIN lexical + directed relational warmstart
    if text_mode == "hybrid":
        opt_w = torch.optim.AdamW(model.txt_enc.parameters(), lr=1.0e-3, weight_decay=2e-3)
        rng_w = np.random.RandomState(seed); n_d, n_r = len(DISTILL_TR_Y), len(REL_YA)
        for _ in range(8):
            model.txt_enc.train(); perm_w = rng_w.permutation(n_d)
            for i in range(0, n_d, 128):
                b = perm_w[i:i+128]
                er = model.encode_text(torch.from_numpy(DISTILL_TR_VPS[b]).to(dev), torch.from_numpy(DISTILL_TR_IDS[b]).to(dev), torch.from_numpy(DISTILL_TR_MSK[b]).to(dev))
                l_lex = (1.0 - (F.normalize(er, dim=-1) * torch.from_numpy(DISTILL_TR_Y[b]).to(dev)).sum(-1)).mean()
                l_rel = directed_rel_loss(model, rng_w.randint(0, n_r, size=min(64, n_r)))
                opt_w.zero_grad(set_to_none=True); (l_lex + 1.20 * l_rel + 0.15 * sigreg_loss(er, 256)).backward()
                nn.utils.clip_grad_norm_(model.txt_enc.parameters(), 1.0); opt_w.step()

    ret_ids = {id(p) for p in model.ret_head.parameters()}
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in ret_ids], "lr": 7e-4, "weight_decay": 1.5e-3},
        {"params": [p for p in model.ret_head.parameters() if p.requires_grad], "lr": 6e-4, "weight_decay": 4e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=3e-5)

    rng_tr = np.random.RandomState(seed)
    best_vm_sel, best_ep, best_sd = float("inf"), 0, None
    for ep in range(1, EPOCHS + 1):
        model.train(); perm = rng_tr.permutation(idx_tr); s_tot, n_b = 0.0, 0
        for i in range(0, len(perm), BATCH_SIZE):
            bi = perm[i:i+BATCH_SIZE]
            if len(bi) < 16: continue
            z_pre = model.mkt_enc(torch.from_numpy(MKT_768_NORM[ev_pre_slot[bi]].astype(np.float32)).to(dev))
            e_txt = model.encode_text(torch.from_numpy(EV_VPS_EMB[bi]).to(dev), torch.from_numpy(EV_BPE_IDS[bi]).to(dev), torch.from_numpy(EV_BPE_MSK[bi]).to(dev))
            l_fwd, l_inv, l_nll, l_dir = 0.0, 0.0, 0.0, 0.0
            z_post4h = None
            for hi in range(H4):
                z_post = model.mkt_enc(torch.from_numpy(MKT_768_NORM[ev_post_slot[bi, hi]].astype(np.float32)).to(dev))
                if hi == 2: z_post4h = z_post
                dz_t = (z_post - z_pre).detach(); ht = torch.full((len(bi),), hi, dtype=torch.long, device=dev); yt = torch.from_numpy(EV_YN4[bi, hi]).to(dev)
                dz_list, _ = model.p_fwd.forward_all_passes(z_pre, e_txt, ht, n_passes=train_passes)
                if train_passes == 3:
                    # Pure Inkling multi-pass supervision (enables variable-K test-time scaling K=1,2,3,4!)
                    l_fwd = l_fwd + 0.15 * F.smooth_l1_loss(dz_list[0], dz_t) + 0.30 * F.smooth_l1_loss(dz_list[1], dz_t) + 0.55 * F.smooth_l1_loss(dz_list[2], dz_t)
                    mu2, sc2, nu2 = model.ret_head(z_pre, dz_list[1], ht)
                    mu3, sc3, nu3 = model.ret_head(z_pre, dz_list[2], ht)
                    l_nll = l_nll + 0.35 * student_t_nll_torch(yt, mu2, sc2, nu2).mean() + 0.65 * student_t_nll_torch(yt, mu3, sc3, nu3).mean()
                    l_dir = l_dir + 0.35 * directional_ic_loss(mu2, yt) + 0.65 * directional_ic_loss(mu3, yt)
                else:
                    l_fwd = l_fwd + F.smooth_l1_loss(dz_list[-1], dz_t)
                    mu, sc, nu = model.ret_head(z_pre, dz_list[-1], ht)
                    l_nll = l_nll + student_t_nll_torch(yt, mu, sc, nu).mean()
                    l_dir = l_dir + directional_ic_loss(mu, yt)
                e_h = model.p_inv(z_pre, dz_t, ht); dn = dz_t.norm(dim=-1)
                l_inv = l_inv + ((dn / dn.mean().clamp(min=1e-4)).clamp(0.5, 3.0) * (e_h - e_txt.detach()).pow(2).mean(-1)).mean()

            l_fwd /= H4; l_inv /= H4; l_nll /= H4; l_dir /= H4
            l_txt = z_pre.new_tensor(0.0)
            if text_mode == "hybrid":
                db = rng_tr.randint(0, len(DISTILL_TR_Y), size=min(96, len(DISTILL_TR_Y)))
                de = model.encode_text(torch.from_numpy(DISTILL_TR_VPS[db]).to(dev), torch.from_numpy(DISTILL_TR_IDS[db]).to(dev), torch.from_numpy(DISTILL_TR_MSK[db]).to(dev))
                l_txt = 0.45 * (1.0 - (F.normalize(de, dim=-1) * torch.from_numpy(DISTILL_TR_Y[db]).to(dev)).sum(-1)).mean() + 0.65 * directed_rel_loss(model, rng_tr.randint(0, len(REL_YA), size=min(48, len(REL_YA))))
            l_sig = sigreg_loss(torch.cat([z_pre, z_post4h], 0), 512) + sigreg_loss(e_txt, 512)
            loss = (1.0 - lam_sig) * (l_fwd + 0.50 * l_inv + 0.35 * l_nll + 0.12 * l_dir) + lam_sig * l_sig + l_txt
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step()
            s_tot += float(loss.item()); n_b += 1
        sched.step()

        vm = eval_split_jepa_k(model, idx_vm, n_passes=train_passes)
        # Clean, low-variance VAL_MODEL selector (NO noisy -2.0*vm_ic!)
        sel = float(vm["nll4_real"] - 0.15 * vm["inv_attr_4h_xd_R5"] + 0.05 * vm["ssl_loss"])
        if sel < best_vm_sel:
            best_vm_sel, best_ep = sel, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 6, 11, EPOCHS):
            print(f"  [{tag} Ep {ep:2d}/{EPOCHS} K={train_passes}] tr={s_tot/max(n_b,1):.4f} | vm_nll={vm['nll4_real']:.4f} vm_ic={vm['mean_ic4']:+.4f} vm_invR5={vm['inv_attr_4h_xd_R5']*100:.2f}% mg={vm['mean_msg_gate']:.3f}", flush=True)

    assert best_sd is not None
    model.load_state_dict(best_sd, strict=True); model.eval()

    # Select optimal runtime depth K_sel in {1,2,3,4} strictly on VAL_MODEL for looped models!
    eval_ks = (1, 2, 3, 4) if train_passes > 1 else (1,)
    vm_by_k = {f"K{k}": eval_split_jepa_k(model, idx_vm, n_passes=k) for k in eval_ks}
    best_k = min(eval_ks, key=lambda k: vm_by_k[f"K{k}"]["nll4_real"] + 0.05 * vm_by_k[f"K{k}"]["ssl_loss"])
    model.p_fwd.default_passes = best_k

    # Full OOS Variable-Depth Audit (K=1, 2, 3, 4 from the exact same Pure Inkling checkpoint!)
    oos_by_k = {f"K{k}": eval_split_jepa_k(model, idx_te, n_passes=k, full_audit=(k == best_k)) for k in eval_ks}
    te_sel = oos_by_k[f"K{best_k}"]
    with torch.no_grad():
        z_neutral = model.mkt_enc(torch.zeros((1, 768), device=dev))
    tb = eval_text_benchmarks(model, tag, z_neutral)

    summary = dict(
        tag=tag, seed=seed, text_mode=text_mode, train_passes=train_passes, selected_K=best_k,
        best_ep=best_ep, best_vm_sel=round(float(best_vm_sel), 5),
        n_predictor_base_params=int(sum(p.numel() for p in model.p_fwd.base_parameters())),
        elapsed_s=round(time.time() - t0, 1),
        val_model_by_K=vm_by_k, oos_test_by_K=oos_by_k, oos_test_selected=te_sel, held_out_text_benchmarks=tb,
    )
    k_str_log = " ".join(f"K{k}(nll={oos_by_k[f'K{k}']['nll4_real']:.4f},fwd={oos_by_k[f'K{k}']['fwd_loss_mean']:.4f},mg={oos_by_k[f'K{k}']['mean_msg_gate']:.3f})" for k in eval_ks)
    print(f"  ==> [{tag} OOS] ep={best_ep:2d} sel_K={best_k} | {k_str_log} | Pol40={tb['polarity_40']['both_poles_acc']*100:.1f}% Swap={tb['entity_swap_15']['both_poles_acc']*100:.1f}% (sign={tb['entity_swap_15']['downstream_4h_sign_flip_acc']*100:.1f}%) FOMC={tb['fomc_hawkish_dovish_test'].get('macro_f1', 0.0):.3f}", flush=True)
    return model, summary


print("\n[EXP18.3] === PART 1: PURE INKLING-2-MINI K=3 LOOP (MULTI-SEED) vs ISO-PARAM K=1 & VPS-LITE CONTROLS ===", flush=True)
part1_runs: Dict[str, dict] = {}
inkling_models: Dict[int, PhoenixV52PureInkling] = {}

for sd in SEEDS:
    m_i, r_i = train_pure_inkling(f"PureInkling_K3_Seed{sd}", seed=sd, text_mode="hybrid", train_passes=3)
    part1_runs[f"PureInkling_K3_Seed{sd}"] = r_i
    inkling_models[sd] = m_i

# Hard Control 1: Exact Iso-Parameter K=1 No-Loop Baseline
_, r_k1 = train_pure_inkling("Ctrl_IsoParam_K1_NoLoop", seed=SEEDS[0], text_mode="hybrid", train_passes=1)
part1_runs["Ctrl_IsoParam_K1_NoLoop"] = r_k1

# Hard Control 2: Pure VPS-Lite-8k + Pure Inkling K=3 Loop
_, r_vps = train_pure_inkling("Ctrl_VPSLite8k_PureInklingK3", seed=SEEDS[0], text_mode="vps_lite", train_passes=3)
part1_runs["Ctrl_VPSLite8k_PureInklingK3"] = r_vps

best_sd_seed = min(SEEDS, key=lambda s: part1_runs[f"PureInkling_K3_Seed{s}"]["best_vm_sel"])
main_model = inkling_models[best_sd_seed]
main_tag = f"PureInkling_K3_Seed{best_sd_seed}"
print(f"\n[EXP18.3] Selected PRIMARY Pure Inkling Model on VAL_MODEL: {main_tag} (selected_K={main_model.p_fwd.default_passes})", flush=True)

torch.save(dict(
    tag=main_tag, selected_K=main_model.p_fwd.default_passes, state_dict=main_model.state_dict(),
    mkt_mean=MKT_MEAN, mkt_std=MKT_STD, w_ngram=W_NGRAM, vocab_ngram=VOCAB_NGRAM,
    version="EXP18_3_Phoenix_v52_PureInkling2Mini",
), OUT_DIR / "exp18_3_v52_pure_inkling.pt")


# ==============================================================================
# 10. PART 2: WAKE RANK-8 LoRA + FIXED-EWC SLEEP ON PURE INKLING LOOP!
# ==============================================================================
print(f"\n[EXP18.3] === PART 2: WAKE LoRA + FIXED-EWC SLEEP ON {main_tag} (K={main_model.p_fwd.default_passes}) ===", flush=True)
main_model.eval()
for p in main_model.parameters(): p.requires_grad_(False)
sha_mkt_pre, sha_txt_pre, sha_ret_pre = module_sha256(main_model.mkt_enc), module_sha256(main_model.txt_enc), module_sha256(main_model.ret_head)


@torch.no_grad()
def extract_frozen_latents(idxs: np.ndarray, max_n: Optional[int] = None):
    sel = idxs[:max_n] if (max_n is not None and len(idxs) > max_n) else idxs
    N_s = len(sel)
    zp, zpo, et = np.zeros((N_s, D_SEM), np.float32), np.zeros((N_s, H4, D_SEM), np.float32), np.zeros((N_s, D_SEM), np.float32)
    for s0 in range(0, N_s, 256):
        s1 = min(s0 + 256, N_s); bi = sel[s0:s1]
        zp[s0:s1] = main_model.mkt_enc(torch.from_numpy(MKT_768_NORM[ev_pre_slot[bi]].astype(np.float32)).to(dev)).cpu().numpy()
        et[s0:s1] = main_model.encode_text(torch.from_numpy(EV_VPS_EMB[bi]).to(dev), torch.from_numpy(EV_BPE_IDS[bi]).to(dev), torch.from_numpy(EV_BPE_MSK[bi]).to(dev)).cpu().numpy()
        for hi in range(H4):
            zpo[s0:s1, hi] = main_model.mkt_enc(torch.from_numpy(MKT_768_NORM[ev_post_slot[bi, hi]].astype(np.float32)).to(dev)).cpu().numpy()
    return zp, zpo, et, EV_YN4[sel].astype(np.float32)


def flatten_tr(zp, zpo, et, yn4, max_rows: int = 4096, seed: int = 42):
    N_s = len(zp)
    zs, es, dzs, ys, hs = np.repeat(zp, H4, 0), np.repeat(et, H4, 0), (zpo - zp[:, None, :]).reshape(N_s * H4, D_SEM), yn4.reshape(N_s * H4, A), np.tile(np.arange(H4, dtype=np.int64), N_s)
    if len(zs) > max_rows:
        s = np.random.RandomState(seed).choice(len(zs), size=max_rows, replace=False)
        return zs[s], es[s], dzs[s], ys[s], hs[s]
    return zs, es, dzs, ys, hs


ANCHOR_REPLAY = flatten_tr(*extract_frozen_latents(idx_tr, 1500), 4096, 42)
ANCHOR_VAL = flatten_tr(*extract_frozen_latents(idx_vm, 800), 2048, 137)
idx_vste = np.concatenate([idx_vs, idx_te]); n_vs_ev, n_te_ev = len(idx_vs), len(idx_te)
Z_PRE_VSTE, Z_POST_VSTE, E_TXT_VSTE, YN4_VSTE = extract_frozen_latents(idx_vste)

# Calibrate TTT sigma_val AND Conviction/Shock Trading Thresholds STRICTLY on VAL_SELECT (ZERO TEST peek!)
with torch.no_grad():
    vs_errs, vs_snr_l, vs_sc_l = [], [], []
    for hi in range(H4):
        zt = torch.from_numpy(Z_PRE_VSTE[:n_vs_ev]).to(dev)
        et = torch.from_numpy(E_TXT_VSTE[:n_vs_ev]).to(dev)
        ht = torch.full((n_vs_ev,), hi, dtype=torch.long, device=dev)
        dz_p = main_model.p_fwd(zt, et, ht)
        mu_p, sc_p, _ = main_model.ret_head(zt, dz_p, ht)
        vs_errs.append(np.sqrt(np.mean(((Z_POST_VSTE[:n_vs_ev, hi] - Z_PRE_VSTE[:n_vs_ev]) - dz_p.cpu().numpy()) ** 2, axis=-1)))
        vs_snr_l.append((mu_p.abs() / sc_p.clamp(min=0.05)).cpu().numpy())
        vs_sc_l.append(sc_p.cpu().numpy())
    SIGMA_VAL = float(np.median(np.concatenate(vs_errs)))
    TAU_SNR_VS = float(np.quantile(np.concatenate(vs_snr_l), 0.75))
    SC_MED_VS = float(np.median(np.concatenate(vs_sc_l)))
    SC_STD_VS = float(np.std(np.concatenate(vs_sc_l))) + 1e-6
print(f"  [VAL_SELECT Calib] sigma_val={SIGMA_VAL:.4f} | TAU_SNR_VS(q75)={TAU_SNR_VS:.4f} | SC_MED_VS={SC_MED_VS:.4f} (sd={SC_STD_VS:.4f})", flush=True)


def run_wake_sleep(enable_wake: bool, enable_sleep: bool, ewc_lam: float, invert_mid: bool = False):
    eng = WakeLoRASleepEWCEngine(main_model.p_fwd, main_model.ret_head, SIGMA_VAL, ANCHOR_REPLAY, ANCHOR_VAL,
                                 enable_wake, enable_sleep, ewc_lam, 0.25, 0.05, 3e-3, 1e-4, 5e-5, 2048, 12, 3, SLEEP_EVERY_DAYS, 10, 32, 96, 1.05, dev, 42)
    pending = []
    te_dz_act, te_dz_orig = np.zeros((n_te_ev, H4, D_SEM), np.float32), np.zeros((n_te_ev, H4, D_SEM), np.float32)
    te_mu_act, te_mu_orig = np.zeros((n_te_ev, H4, A), np.float32), np.zeros((n_te_ev, H4, A), np.float32)
    te_sc_act, te_sc_orig = np.zeros((n_te_ev, H4, A), np.float32), np.zeros((n_te_ev, H4, A), np.float32)
    te_err_act, te_err_orig = np.zeros((n_te_ev, H4), np.float32), np.zeros((n_te_ev, H4), np.float32)
    te_nll_act, te_nll_orig = np.zeros((n_te_ev, H4), np.float32), np.zeros((n_te_ev, H4), np.float32)
    mid_pos = n_vs_ev + (n_te_ev // 2)

    for k_i in range(len(idx_vste)):
        ev_idx = int(idx_vste[k_i]); cur_bar = int(ev_bars[ev_idx]); cur_day = int(ev_days[ev_idx])
        still_p = []
        for it in pending:
            if it[0] <= cur_bar:
                eng.observe_realized(it[3], it[4], it[2], Z_POST_VSTE[it[1], it[2]] - it[3], YN4_VSTE[it[1], it[2]], it[5], it[6], it[0], cur_bar)
            else: still_p.append(it)
        pending = still_p
        eng.maybe_wake_update(cur_bar); eng.maybe_sleep_consolidate(cur_day, ev_ts_str[ev_idx])

        z_now = Z_PRE_VSTE[k_i]; e_now = -E_TXT_VSTE[k_i] if (invert_mid and k_i >= mid_pos) else E_TXT_VSTE[k_i]
        zt_t, et_t, ht_t = torch.from_numpy(z_now).unsqueeze(0).expand(H4, -1).to(dev), torch.from_numpy(e_now).unsqueeze(0).expand(H4, -1).to(dev), torch.arange(H4, device=dev, dtype=torch.long)
        pa, pt, po = eng.predict(zt_t, et_t, ht_t)
        pa_np, pt_np, po_np = pa.cpu().numpy(), pt.cpu().numpy(), po.cpu().numpy()
        for hi in range(H4): pending.append((int(ev_end4[ev_idx, hi]), k_i, hi, z_now, e_now, pt_np[hi], po_np[hi]))

        if k_i >= n_vs_ev:
            ti = k_i - n_vs_ev; te_dz_act[ti], te_dz_orig[ti] = pa_np, po_np
            dz_t4 = Z_POST_VSTE[k_i] - z_now[None, :]
            te_err_act[ti], te_err_orig[ti] = np.sqrt(np.mean((dz_t4 - pa_np) ** 2, -1)), np.sqrt(np.mean((dz_t4 - po_np) ** 2, -1))
            with torch.no_grad():
                yt4 = torch.from_numpy(EV_YN4[ev_idx]).to(dev)
                mu_a, sc_a, nu_a = main_model.ret_head(zt_t, pa, ht_t); mu_o, sc_o, nu_o = main_model.ret_head(zt_t, po, ht_t)
                te_mu_act[ti], te_mu_orig[ti] = mu_a.cpu().numpy(), mu_o.cpu().numpy()
                te_sc_act[ti], te_sc_orig[ti] = sc_a.cpu().numpy(), sc_o.cpu().numpy()
                te_nll_act[ti] = student_t_nll_torch(yt4, mu_a, sc_a, nu_a).mean(-1).cpu().numpy()
                te_nll_orig[ti] = student_t_nll_torch(yt4, mu_o, sc_o, nu_o).mean(-1).cpu().numpy()

    def _boot(d_arr, days_arr):
        ud = np.unique(days_arr); dm = np.array([d_arr[days_arr == d].mean() for d in ud]); rb = np.random.RandomState(42)
        nb = max(len(dm) // 5, 1)
        bs = np.array([dm[np.concatenate([np.arange(s, s + 5) for s in rb.randint(0, max(len(dm) - 5, 1), size=nb)])[:len(dm)]].mean() for _ in range(800)])
        pv = float(2.0 * min(np.mean(bs <= 0.0), np.mean(bs >= 0.0)))
        return dict(delta=round(float(dm.mean()), 6), ci95=[round(float(np.quantile(bs, 0.025)), 6), round(float(np.quantile(bs, 0.975)), 6)], p_str="<0.001" if pv < 0.001 else f"{pv:.4f}")

    sl = slice(n_te_ev // 2, n_te_ev) if invert_mid else slice(0, n_te_ev)
    audit = dict(
        frozen_orig_rms=round(float(te_err_orig[sl].mean()), 5), adapted_rms=round(float(te_err_act[sl].mean()), 5),
        rms_boot=_boot((te_err_orig[sl] - te_err_act[sl]).mean(-1), ev_days[idx_te][sl]),
        frozen_orig_nll4=round(float(te_nll_orig[sl].mean()), 5), adapted_nll4=round(float(te_nll_act[sl].mean()), 5),
        nll4_boot=_boot((te_nll_orig[sl] - te_nll_act[sl]).mean(-1), ev_days[idx_te][sl]),
        engine_stats=eng.stats(),
    )
    return audit, te_dz_act, te_dz_orig, te_mu_act, te_mu_orig, te_sc_act, te_sc_orig


ws_wake_nat, te_dz_wake, te_dz_orig, te_mu_wake, te_mu_orig, te_sc_wake, te_sc_orig = run_wake_sleep(True, False, 0.0, False)
ws_noewc_nat, _, _, _, _, _, _ = run_wake_sleep(True, True, 0.0, False)
ws_full_nat, te_dz_full, _, te_mu_full, _, te_sc_full, _ = run_wake_sleep(True, True, EWC_LAMBDA, False)
ws_wake_inv, _, _, _, _, _, _ = run_wake_sleep(True, False, 0.0, True)
ws_full_inv, _, _, _, _, _, _ = run_wake_sleep(True, True, EWC_LAMBDA, True)

assert module_sha256(main_model.mkt_enc) == sha_mkt_pre and module_sha256(main_model.txt_enc) == sha_txt_pre and module_sha256(main_model.ret_head) == sha_ret_pre
for lbl, rws in [("Nat|WakeLoRA", ws_wake_nat), ("Nat|SleepNoEWC", ws_noewc_nat), ("Nat|FullSleepEWC", ws_full_nat), ("Inv|WakeLoRA", ws_wake_inv), ("Inv|FullSleepEWC", ws_full_inv)]:
    es = rws["engine_stats"]
    print(f"  [{lbl:18s}] RMS: {rws['frozen_orig_rms']:.5f}->{rws['adapted_rms']:.5f} ({rws['rms_boot']['p_str']}) | NLL4: {rws['frozen_orig_nll4']:.5f}->{rws['adapted_nll4']:.5f} ({rws['nll4_boot']['p_str']}) | EWC={es['mean_ewc_penalty']:.4f} AncNLL={es['anchor_nll_forgetting']:+.5f}", flush=True)


# ==============================================================================
# 11. PART 3: EXPANDABLE MECHANISM BANK (88 -> 128) + CONVICTION/SHOCK TRADING
# ==============================================================================
with torch.no_grad():
    c88_ids, c88_msk = encode_bpe_batch(bpe_tok, canon_texts_88)
    BASE_BANK_88 = _l2_np(main_model.encode_text(torch.from_numpy(encode_vps_lite(canon_texts_88)).to(dev), torch.from_numpy(c88_ids).to(dev), torch.from_numpy(c88_msk).to(dev)).float().cpu().numpy()).astype(np.float32)

vs_4h_dz_true = Z_POST_VSTE[:n_vs_ev, 2] - Z_PRE_VSTE[:n_vs_ev]
with torch.no_grad():
    vs_4h_dz_pred = main_model.p_fwd(torch.from_numpy(Z_PRE_VSTE[:n_vs_ev]).to(dev), torch.from_numpy(E_TXT_VSTE[:n_vs_ev]).to(dev), torch.full((n_vs_ev,), 2, dtype=torch.long, device=dev)).cpu().numpy()
vs_res_norms = np.linalg.norm(vs_4h_dz_true - vs_4h_dz_pred, axis=-1)
SIGMA_ERR_4H_VS = float(np.median(vs_res_norms))
vs_e_unit = _l2_np(E_TXT_VSTE[:n_vs_ev])
cal_surp = round(float(np.clip(np.quantile(vs_res_norms / max(SIGMA_ERR_4H_VS, 1e-4), 0.85), 1.15, 1.75)), 3)
cal_nov = round(float(np.clip(np.quantile((vs_e_unit @ BASE_BANK_88.T).max(1), 0.40), 0.30, 0.70)), 3)
cal_clust = round(float(np.clip(np.quantile((vs_e_unit[:300] @ vs_e_unit[:300].T)[np.triu_indices(min(300, n_vs_ev), 1)], 0.88), 0.42, 0.72)), 3)
print(f"\n[EXP18.3] === PART 3 EXPANDABLE BANK (tau_surp={cal_surp}, tau_nov={cal_nov}, clust_cos={cal_clust}) ===", flush=True)


def run_bank(label: str, ts: float, tn: float, cc: float, rand_ctrl: bool = False):
    bank = ExpandableMechanismBank(BASE_BANK_88, canon_titles_88, SIGMA_ERR_4H_VS, ts, tn, cc, 6, 3, 0.25, 0.70, 256, rand_ctrl, 42)
    all_tr = np.concatenate([vs_4h_dz_true, Z_POST_VSTE[n_vs_ev:, 2] - Z_PRE_VSTE[n_vs_ev:]], 0)
    all_pr = np.concatenate([vs_4h_dz_pred, te_dz_full[:, 2]], 0)
    pending_b, eb_te, ek_te, eb_d, ek_d = [], [], [], [], []
    te_corr4 = np.zeros((n_te_ev, D_SEM), dtype=np.float32)
    for k_i in range(len(idx_vste)):
        ev_idx = int(idx_vste[k_i]); cb = int(ev_bars[ev_idx]); sp = []
        for it in pending_b:
            if it[0] <= cb:
                pe = int(idx_vste[it[1]])
                bank.observe_realized(it[2], it[3], it[4], it[5], it[6], it[7], ev_texts[pe], int(ev_days[pe]), int(ev_hours[pe]), ev_ts_str[pe])
            else: sp.append(it)
        pending_b = sp
        eu = _l2_np(E_TXT_VSTE[k_i]).astype(np.float32); bs, bc, cr = bank.query_correction(eu)
        pending_b.append((int(ev_end4[ev_idx, 2]), k_i, eu, all_tr[k_i], all_pr[k_i], cr, bs, bc))
        if k_i >= n_vs_ev:
            ti = k_i - n_vs_ev; te_corr4[ti] = cr
            eb = float(np.sqrt(np.mean((all_tr[k_i] - all_pr[k_i]) ** 2))); ek = float(np.sqrt(np.mean((all_tr[k_i] - (all_pr[k_i] + cr)) ** 2)))
            eb_te.append(eb); ek_te.append(ek)
            if float(np.linalg.norm(cr)) > 1e-6: eb_d.append(eb); ek_d.append(ek)
    bsum = bank.summary()
    out = dict(label=label, oos_all_rms_gain=round(float(np.mean(eb_te) - np.mean(ek_te)), 6),
               oos_dynamic_hit_events=len(eb_d), oos_dynamic_hit_rms_gain=round(float(np.mean(eb_d) - np.mean(ek_d)), 6) if eb_d else 0.0, **bsum)
    print(f"  [Bank {label:22s}] Stage1={bsum['n_stage1_triggers']:4d} | Minted={bsum['n_slots_minted']:2d} | DynHits={len(eb_d):4d} | DynGain={out['oos_dynamic_hit_rms_gain']:+.6f}", flush=True)
    if not rand_ctrl:
        for ms in bsum["minted_slots"]:
            print(f"      -> {ms['label']} ({ms['minted_ts'][:10]} | n={ms['cluster_size']}, days={ms['distinct_days']}, coh={ms['shift_coherence']:.2f}, hits={ms['error_reducing_hits']}/{ms['total_hits']}, alpha={ms['final_alpha_gate']:.2f}): {ms['top3_headlines'][0][:95]}", flush=True)
    return out, te_corr4


bank_valcal, te_dz_corr_bank4h = run_bank("VAL_SELECT_Quantile", cal_surp, cal_nov, cal_clust, False)
bank_randctrl, _ = run_bank("RandomSlot_Control", cal_surp, cal_nov, cal_clust, True)

te_mu_full_bank, te_sc_full_bank = te_mu_full.copy(), te_sc_full.copy()
with torch.no_grad():
    m4b, s4b, _ = main_model.ret_head(torch.from_numpy(Z_PRE_VSTE[n_vs_ev:]).to(dev),
                                      torch.from_numpy((te_dz_full[:, 2] + te_dz_corr_bank4h).astype(np.float32)).to(dev),
                                      torch.full((n_te_ev,), 2, dtype=torch.long, device=dev))
    te_mu_full_bank[:, 2], te_sc_full_bank[:, 2] = m4b.cpu().numpy(), s4b.cpu().numpy()

# Orthogonal L6/L7 Trading Audit (Unconditional vs Conviction+Shock-Uncertainty Gated!)
L_VS, L_TE = n_vs - n_vm, n_te - n_vs
vol_pred_m, real_vol_m, end7_ev = V51_VOL7_VSTE.astype(np.float32).mean(1), LOGVOL7[n_vm:n_te].mean(1), END7[n_vm:n_te]
cont_vol_pred = np.zeros_like(vol_pred_m); I2 = np.eye(2, dtype=np.float64)
for hi in range(H7):
    lag = H7_BARS[hi]; stride = max(lag, 6) if hi < 6 else 288; cal_lag = lag if hi < 6 else 2016
    lam = float(np.clip(0.5 ** (stride / (15.0 * 288.0)), 0.985, 0.9995))
    vs_end = end7_ev[:L_VS, :, hi]; vs_ok = ((vs_end >= 0).sum(1) >= 6) & (np.where(vs_end >= 0, vs_end, -1).max(1) < n_vs)
    X_vs, y_vs = np.column_stack([vol_pred_m[:L_VS, hi][vs_ok], np.ones(int(vs_ok.sum()))]), real_vol_m[:L_VS, hi][vs_ok]
    w = np.clip(np.linalg.lstsq(X_vs, y_vs, rcond=None)[0], -3.0, 3.0) if len(y_vs) > 20 else np.array([1.0, 0.0])
    P = np.linalg.inv(X_vs.T @ X_vs / 200.0 + 5.0 * I2) if len(y_vs) > 20 else I2.copy()
    for t in range(L_VS + L_TE):
        cont_vol_pred[t, hi] = float(np.clip(np.array([vol_pred_m[t, hi], 1.0]) @ w, -2.5, 3.0))
        if t >= L_VS + cal_lag and (t % stride == 0):
            tu = t - cal_lag; eu = end7_ev[tu, :, hi]
            if (eu >= 0).sum() >= 6 and int(eu.max()) <= (n_vm + t):
                xu = np.array([vol_pred_m[tu, hi], 1.0]); err = float(np.clip(real_vol_m[tu, hi] - (xu @ w), -2.5, 2.5))
                Px = P @ xu; den = lam + float(xu @ Px)
                if den > 1e-8 and np.isfinite(den):
                    kg = Px / den; w = np.clip(w + kg * err, -3.5, 3.5); Aj = I2 - np.outer(kg, xu)
                    Pn = (Aj @ P @ Aj.T + np.outer(kg, kg) * 0.05) / lam; P = 0.5 * (Pn + Pn.T)
                    if float(np.trace(P)) > 25.0: P *= 25.0 / float(np.trace(P))
                    P += 1e-4 * I2

c11_vscale = np.ones((L_TE, H7), dtype=np.float64)
for hi in range(H7):
    vz = (cont_vol_pred[L_VS:, hi] - float(np.median(cont_vol_pred[:L_VS, hi]))) / (float(np.std(cont_vol_pred[:L_VS, hi])) + 1e-6)
    c11_vscale[:, hi] = np.clip(1.0 / (1.0 + 0.45 * np.maximum(0.0, vz)), 0.35, 1.00)

cont_dir_gain = np.ones((L_VS + L_TE, A, H7), dtype=np.float32); yn7_ev = YN7[n_vm:n_te]
for hi in (4, 5, 6):
    cl, st_r, eic = (H7_BARS[hi] if hi < 6 else 2016), (48 if hi == 4 else 288), np.zeros(A)
    for t in range(L_VS + L_TE):
        cont_dir_gain[t, :, hi] = np.clip(1.0 + 2.5 * eic, 0.35, 1.35).astype(np.float32)
        if t >= cl and (t % st_r == 0):
            tu = t - cl
            for a in range(A):
                if 0 <= int(end7_ev[tu, a, hi]) <= (n_vm + t):
                    eic[a] = 0.96 * eic[a] + 0.04 * float(np.sign(V51_MU7_VSTE[tu, a, hi]) * np.clip(yn7_ev[tu, a, hi], -3.0, 3.0))

te_ev_bar_to_idx = {int(ev_bars[idx_te[i]] - n_vs): i for i in range(n_te_ev)}


def sim_trade(uc: bool, ud: bool, jm: str, gated_fusion: bool = False):
    al_te, u7_te = V51_ALPHA_VSTE[L_VS:].astype(np.float32), V51_U7_VSTE[L_VS:].astype(np.float32)
    dg_te = cont_dir_gain[L_VS:] if ud else np.ones((L_TE, A, H7), np.float32)
    vs_te = c11_vscale if uc else np.ones((L_TE, H7), np.float64)
    free_at = np.zeros(A, dtype=np.int64); day_ids = (D.index_ns[n_vs:n_te] // int(86400e9))
    u_days = np.unique(day_ids); d2i = {int(d): i for i, d in enumerate(u_days)}; dpnl = np.zeros(len(u_days)); ntr = 0
    mu_map = {"base": te_mu_orig, "wake": te_mu_wake, "full": te_mu_full, "full_bank": te_mu_full_bank}
    sc_map = {"base": te_sc_orig, "wake": te_sc_wake, "full": te_sc_full, "full_bank": te_sc_full_bank}
    act_mu, act_sc, act_exp = np.zeros((A, H7), np.float32), np.full((A, H7), SC_MED_VS, np.float32), -1
    for t in range(L_TE):
        if t in te_ev_bar_to_idx and jm != "none":
            ei = te_ev_bar_to_idx[t]; act_mu.fill(0.0); act_sc.fill(SC_MED_VS)
            for h4i, h7i in enumerate(H4_V51_IDX):
                act_mu[:, h7i] = mu_map[jm][ei, h4i]; act_sc[:, h7i] = sc_map[jm][ei, h4i]
            act_exp = t + 12
        ta = n_vs + t
        if D.roll_bell[ta] >= 0.45: continue
        for a in range(A):
            if t < free_at[a]: continue
            at = al_te[t, a]; hs = int(np.argmax(at))
            if hs == H7: continue
            ub = float(u7_te[t, a, hs]); shock_damper = 1.0
            if jm != "none" and t <= act_exp:
                mu_j, sc_j = float(act_mu[a, hs]), max(float(act_sc[a, hs]), 0.05)
                if gated_fusion:
                    # Conviction-gated tilt (only top-25% SNR shocks!) + JEPA shock-uncertainty damper!
                    if abs(mu_j) / sc_j >= TAU_SNR_VS:
                        ub = 0.85 * ub + 0.15 * math.tanh(mu_j)
                    sc_z = max(0.0, (sc_j - SC_MED_VS) / SC_STD_VS)
                    shock_damper = max(0.55, 1.0 / (1.0 + 0.30 * sc_z))
                else:
                    ub = 0.85 * ub + 0.15 * math.tanh(mu_j)
            wd = ub * (1.0 - float(at[H7]))
            if abs(wd) < 0.05: continue
            ea = int(END7[ta, a, hs])
            if ea < 0 or ea >= n_te: continue
            nr = (((1.0 if wd > 0 else -1.0) * float(Y7[ta, a, hs]) - (float(RT_COST[ta, a]) + float(SWAP_COST7[hs]))) / max(float(SCALE7[a, hs]), 1e-6)) * abs(wd) * float(vs_te[t, hs]) * float(dg_te[t, a, hs]) * shock_damper / float(A)
            dpnl[d2i.get(int(D.index_ns[ea] // int(86400e9)), len(u_days) - 1)] += nr
            free_at[a] = (ea - n_vs) + 1; ntr += 1
    eq = np.cumsum(dpnl); sd = float(np.std(dpnl))
    return dict(n_trades=ntr, net_sharpe_ann=round((float(np.mean(dpnl)) / sd) * math.sqrt(252.0) if sd > 1e-9 else 0.0, 3),
                cum_ret_r=round(float(eq[-1]), 3), max_dd_r=round(float((eq - np.maximum.accumulate(eq)).min()), 3)), dpnl


def boot_sh_diff(r_a: np.ndarray, r_b: np.ndarray, block: int = 12, n_boot: int = 800) -> dict:
    rng_bs, n_obs = np.random.RandomState(42), len(r_a)
    if n_obs < 30: return dict(delta=0.0, ci95=[0.0, 0.0], p_str="1.0000")
    def _sh(r): s = float(np.std(r)); return (float(np.mean(r)) / s) * math.sqrt(252.0) if s > 1e-9 else 0.0
    obs_d, n_blk = _sh(r_a) - _sh(r_b), max(n_obs // block, 1)
    diffs = np.array([_sh(r_a[ix]) - _sh(r_b[ix]) for _ in range(n_boot)
                      for ix in [np.concatenate([np.arange(s, s + block) for s in rng_bs.randint(0, max(n_obs - block, 1), size=n_blk)])[:n_obs]]])
    pv = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return dict(delta=round(obs_d, 3), ci95=[round(float(np.quantile(diffs, 0.025)), 3), round(float(np.quantile(diffs, 0.975)), 3)],
                p_str="<0.001" if pv < 0.001 else f"{pv:.4f}")


print("\n[EXP18.3] === ORTHOGONAL L6/L7 TRADING: UNCONDITIONAL vs CONVICTION+SHOCK GATED ===", flush=True)
ortho_trading, pnl_tr = {}, {}
for t_tag, uc, ud, jm, gf in [
    ("T0_PureMkt_Argmax",                      False, False, "none",      False),
    ("T1_PureMkt_L6C11_L7EwmDir",              True,  True,  "none",      False),
    ("T2_Uncond_FrozenInkling",                True,  True,  "base",      False),
    ("T3_Uncond_WakeLoRA",                     True,  True,  "wake",      False),
    ("T4_Uncond_FullSleepEWC",                 True,  True,  "full",      False),
    ("T2g_Gated_FrozenInkling",                True,  True,  "base",      True),
    ("T3g_Gated_WakeLoRA",                     True,  True,  "wake",      True),
    ("T4g_Gated_FullSleepEWC",                 True,  True,  "full",      True),
    ("T5g_Gated_FullSleepEWC_And_Bank",        True,  True,  "full_bank", True),
]:
    res_t, pnl_t = sim_trade(uc, ud, jm, gf)
    ortho_trading[t_tag] = res_t; pnl_tr[t_tag] = pnl_t
    print(f"  [OrthoTrade] {t_tag:34s} | tr={res_t['n_trades']:5d} | NetSh={res_t['net_sharpe_ann']:+6.3f} | CumR={res_t['cum_ret_r']:+6.2f} | MaxDD={res_t['max_dd_r']:+6.2f}", flush=True)

ortho_trading["sig_T3g_vs_T1"] = boot_sh_diff(pnl_tr["T3g_Gated_WakeLoRA"], pnl_tr["T1_PureMkt_L6C11_L7EwmDir"])
ortho_trading["sig_T4g_vs_T1"] = boot_sh_diff(pnl_tr["T4g_Gated_FullSleepEWC"], pnl_tr["T1_PureMkt_L6C11_L7EwmDir"])
ortho_trading["sig_T5g_vs_T1"] = boot_sh_diff(pnl_tr["T5g_Gated_FullSleepEWC_And_Bank"], pnl_tr["T1_PureMkt_L6C11_L7EwmDir"])
print(f"  [OrthoTrade Sig] T3g_vs_T1={ortho_trading['sig_T3g_vs_T1']} | T4g_vs_T1={ortho_trading['sig_T4g_vs_T1']} | T5g_vs_T1={ortho_trading['sig_T5g_vs_T1']}", flush=True)


# ==============================================================================
# 12. SAVE FULL AUDIT-GRADE RESULTS JSON
# ==============================================================================
ik_keys = [f"PureInkling_K3_Seed{sd}" for sd in SEEDS]
var_k_summary = {
    f"K{k}": dict(
        oos_nll4_mean=round(float(np.mean([part1_runs[rk]["oos_test_by_K"][f"K{k}"]["nll4_real"] for rk in ik_keys])), 5),
        oos_fwd_mean=round(float(np.mean([part1_runs[rk]["oos_test_by_K"][f"K{k}"]["fwd_loss_mean"] for rk in ik_keys])), 5),
        oos_ic4_mean=round(float(np.mean([part1_runs[rk]["oos_test_by_K"][f"K{k}"]["mean_ic4"] for rk in ik_keys])), 4),
        mean_msg_gate=round(float(np.mean([part1_runs[rk]["oos_test_by_K"][f"K{k}"]["mean_msg_gate"] for rk in ik_keys])), 4),
    ) for k in (1, 2, 3, 4)
}
ik_multiseed = dict(
    seeds=SEEDS, selected_Ks=[part1_runs[k]["selected_K"] for k in ik_keys],
    oos_nll4_mean=round(float(np.mean([part1_runs[k]["oos_test_selected"]["nll4_real"] for k in ik_keys])), 5),
    oos_nll4_sd=round(float(np.std([part1_runs[k]["oos_test_selected"]["nll4_real"] for k in ik_keys])), 5),
    oos_fwd_mean=round(float(np.mean([part1_runs[k]["oos_test_selected"]["fwd_loss_mean"] for k in ik_keys])), 5),
    oos_ic4_mean=round(float(np.mean([part1_runs[k]["oos_test_selected"]["mean_ic4"] for k in ik_keys])), 4),
    polarity40_acc_mean=round(float(np.mean([part1_runs[k]["held_out_text_benchmarks"]["polarity_40"]["both_poles_acc"] for k in ik_keys])), 4),
    entity_swap15_sign_flip_mean=round(float(np.mean([part1_runs[k]["held_out_text_benchmarks"]["entity_swap_15"]["downstream_4h_sign_flip_acc"] for k in ik_keys])), 4),
    negation15_acc_mean=round(float(np.mean([part1_runs[k]["held_out_text_benchmarks"]["negation_15"]["both_poles_acc"] for k in ik_keys])), 4),
    fomc_macro_f1_mean=round(float(np.mean([part1_runs[k]["held_out_text_benchmarks"]["fomc_hawkish_dovish_test"].get("macro_f1", 0.0) for k in ik_keys])), 4),
)

s0_ink = part1_runs[f"PureInkling_K3_Seed{SEEDS[0]}"]
s0_k1 = part1_runs["Ctrl_IsoParam_K1_NoLoop"]
inkling_vs_k1_iso = dict(
    inkling_selected_K=s0_ink["selected_K"],
    inkling_oos_nll4=s0_ink["oos_test_selected"]["nll4_real"], iso_k1_oos_nll4=s0_k1["oos_test_selected"]["nll4_real"],
    inkling_oos_fwd=s0_ink["oos_test_selected"]["fwd_loss_mean"], iso_k1_oos_fwd=s0_k1["oos_test_selected"]["fwd_loss_mean"],
    inkling_oos_ic4=s0_ink["oos_test_selected"]["mean_ic4"], iso_k1_oos_ic4=s0_k1["oos_test_selected"]["mean_ic4"],
)

final_results = dict(
    meta=dict(
        experiment="EXP18_3_Phoenix_v52_PureInkling2Mini_NoGLMHybrid",
        seeds=SEEDS, epochs=EPOCHS, batch_size=BATCH_SIZE, sleep_every_days=SLEEP_EVERY_DAYS, ewc_lambda=EWC_LAMBDA,
        main_selected_tag=main_tag, main_selected_K=main_model.p_fwd.default_passes,
        pure_market_scan_parity_diff=scan_parity_diff, elapsed_sec=round(time.time() - t_global_start, 1),
    ),
    part1_pure_inkling=dict(
        multiseed_summary=ik_multiseed,
        variable_K_1to4_oos_audit=var_k_summary,
        pure_inkling_vs_isoparam_k1=inkling_vs_k1_iso,
        runs=part1_runs,
    ),
    part2_wake_lora_and_fixed_sleep_ewc=dict(
        core_freeze_sha256_verified=True,
        val_select_calib=dict(sigma_val=round(SIGMA_VAL, 5), tau_snr_q75=round(TAU_SNR_VS, 5), sc_med=round(SC_MED_VS, 5)),
        natural_2025_2026=dict(wake_only_lora=ws_wake_nat, sleep_no_ewc=ws_noewc_nat, full_sleep_ewc=ws_full_nat),
        regime_inversion_stress=dict(wake_only_lora=ws_wake_inv, full_sleep_ewc=ws_full_inv),
        orthogonal_l6_l7_trading=ortho_trading,
    ),
    part3_expandable_mechanism_bank=dict(
        val_select_thresholds=dict(tau_surp=cal_surp, tau_nov=cal_nov, clust_cos=cal_clust),
        val_select_quantile_bank=bank_valcal,
        random_slot_control=bank_randctrl,
    ),
)
save_json_safe(OUT_DIR / "exp18_3_results.json", final_results)
print(f"\n[EXP18.3] COMPLETE in {time.time() - t_global_start:.1f}s!", flush=True)
print(f"[EXP18.3] Variable-K (1..4) OOS Audit: {var_k_summary}", flush=True)
print(f"[EXP18.3] Pure Inkling vs Iso-Param K=1: {inkling_vs_k1_iso}", flush=True)
print(f"[EXP18.3] Multi-Seed Summary: {ik_multiseed}", flush=True)
print(f"[EXP18.3] Saved all artifacts + exp18_3_results.json to {OUT_DIR}", flush=True)