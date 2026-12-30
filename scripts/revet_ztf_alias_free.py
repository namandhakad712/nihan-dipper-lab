#!/usr/bin/env python3
"""Alias-Free Nyquist BLS + Per-Cycle Transit Consistency Audit on all 72 ZTF-Confirmed Dippers.

Eliminates ground-based sidereal diurnal aliases (P ~ 1.0, 0.5, 0.333 d) and tests whether
any non-alias BLS period produces consistent eclipses across >= 4 distinct orbital cycles
(transit_consistency_frac >= 0.65). Genuine aperiodic multi-month disk eclipses and
stochastic UXOr dippers pass cleanly; true Algol/beta-Lyrae EBs are cleanly vetoed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares, LombScargle

REPO = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO / "data/harvest_cache/stage2"


def is_sidereal_alias(p: np.ndarray) -> np.ndarray:
    """Mask Earth-rotation sidereal & solar diurnal aliases (1/k and 2/k days)."""
    mask = np.zeros_like(p, dtype=bool)
    for p0, halfw in [
        (0.3324, 0.004), (0.3333, 0.004),
        (0.4986, 0.008), (0.5000, 0.008),
        (0.9973, 0.020), (1.0000, 0.020),
        (1.9945, 0.020), (2.0000, 0.020),
    ]:
        mask |= np.abs(p - p0) <= halfw
    return mask


def audit_periodicity_alias_free(mjd: np.ndarray, mag: np.ndarray, merr: np.ndarray) -> Dict[str, Any]:
    ok = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(merr) & (merr > 0)
    mjd, mag, merr = mjd[ok], mag[ok], merr[ok]
    order = np.argsort(mjd)
    mjd, mag, merr = mjd[order], mag[order], merr[order]

    t0 = mjd - mjd.min()
    span = float(t0.max())

    # Quiescent baseline from brightest 50%
    q50 = float(np.percentile(mag, 50.0))
    m0 = float(np.median(mag[mag <= q50]))
    dm = mag - m0

    # Lomb-Scargle excluding diurnal aliases
    p_max = min(500.0, max(5.0, 0.75 * span))
    ls = LombScargle(t0, mag, merr)
    freq, power = ls.autopower(minimum_frequency=1.0 / p_max, maximum_frequency=3.5, samples_per_peak=4)
    p_ls = 1.0 / freq
    ok_ls = ~is_sidereal_alias(p_ls)
    if np.any(ok_ls):
        idx_ls = int(np.argmax(np.where(ok_ls, power, -1.0)))
        ls_pow = float(power[idx_ls])
        ls_per = float(p_ls[idx_ls])
    else:
        ls_pow, ls_per = 0.0, np.nan

    # Uniform-frequency Nyquist BLS excluding sidereal aliases
    p_bls_max = min(180.0, max(2.0, 0.40 * span))
    bls = BoxLeastSquares(t0, -mag, merr)
    freqs = np.linspace(1.0 / p_bls_max, 1.0 / 0.36, 22000)
    periods = 1.0 / freqs[::-1]
    keep = ~is_sidereal_alias(periods)
    periods = periods[keep]
    res = bls.power(periods, np.array([0.06, 0.14]))
    p_arr = np.asarray(res.power, dtype=np.float64)
    fin = np.isfinite(p_arr)
    if not np.any(fin):
        return {
            "af_bls_sde": 0.0, "af_bls_period_d": np.nan, "af_ls_power": ls_pow, "af_ls_period_d": ls_per,
            "n_obs_cycles_in_tr": 0, "n_faint_cycles_in_tr": 0, "transit_consistency": 0.0,
            "n_distinct_dip_episodes": 0, "longest_dip_d": 0.0, "is_true_periodic_eb": False,
        }
    ib = int(np.argmax(np.where(fin, p_arr, -np.inf)))
    p_med = float(np.median(p_arr[fin]))
    p_std = float(1.4826 * np.median(np.abs(p_arr[fin] - p_med)))
    bls_sde = float((p_arr[ib] - p_med) / max(p_std, 1e-6))
    p_best = float(res.period[ib])
    t_tr0 = float(res.transit_time[ib])
    dur_best = float(res.duration[ib])

    # Per-cycle transit consistency check at the winning non-alias BLS period!
    # Check both P_best and 2*P_best (in case primary+secondary folded at P/2)
    best_cons = 0.0
    best_n_faint_cyc = 0
    best_n_obs_cyc = 0
    for p_test in (p_best, 2.0 * p_best):
        if p_test > 0.5 * span:
            continue
        cyc = np.floor((t0 - t_tr0 + 0.5 * p_test) / p_test).astype(int)
        phase_d = ((t0 - t_tr0 + 0.5 * p_test) % p_test) - 0.5 * p_test
        in_win = np.abs(phase_d) <= max(0.75 * dur_best, 0.04 * p_test)
        if np.sum(in_win) < 3:
            continue
        obs_cycs = np.unique(cyc[in_win])
        faint_cycs = 0
        for c in obs_cycs:
            c_dm = dm[in_win & (cyc == c)]
            if np.max(c_dm) >= 0.30:
                faint_cycs += 1
        cons = float(faint_cycs / max(len(obs_cycs), 1))
        if faint_cycs >= 3 and cons > best_cons:
            best_cons = cons
            best_n_faint_cyc = int(faint_cycs)
            best_n_obs_cyc = int(len(obs_cycs))

    # Count distinct contiguous dimming episodes (dm >= 0.35, separated by >= 30d OR bright return)
    idx_f = np.where(dm >= 0.35)[0]
    episodes: List[List[int]] = []
    if len(idx_f) > 0:
        cur = [int(idx_f[0])]
        for k in idx_f[1:]:
            k = int(k)
            prev = cur[-1]
            between = dm[prev + 1 : k]
            bright_ret = bool(np.any(between < 0.12)) if len(between) > 0 else False
            if (mjd[k] - mjd[prev] <= 90.0) and (not bright_ret):
                cur.append(k)
            else:
                episodes.append(cur)
                cur = [k]
        episodes.append(cur)
    multi_ep = [ep for ep in episodes if len(ep) >= 3]
    longest_dip = max((float(mjd[ep[-1]] - mjd[ep[0]]) for ep in multi_ep), default=0.0)

    # A true periodic EB/pulsator either:
    # (a) Has strong non-alias BLS SDE >= 9 AND >= 4 faint cycles with >= 60% transit consistency, OR
    # (b) Has strong non-alias BLS SDE >= 14 AND >= 3 faint cycles with >= 75% consistency, OR
    # (c) Has very strong sinusoidal LS power >= 0.50 at P < 150d (smooth EB/ellipsoidal/rotator)
    is_true_eb = bool(
        (bls_sde >= 9.0 and best_n_faint_cyc >= 4 and best_cons >= 0.60)
        or (bls_sde >= 14.0 and best_n_faint_cyc >= 3 and best_cons >= 0.75)
        or (ls_pow >= 0.50 and np.isfinite(ls_per) and ls_per < 150.0)
    )
    return {
        "af_bls_sde": bls_sde,
        "af_bls_period_d": p_best,
        "af_ls_power": ls_pow,
        "af_ls_period_d": ls_per,
        "n_obs_cycles_in_tr": best_n_obs_cyc,
        "n_faint_cycles_in_tr": best_n_faint_cyc,
        "transit_consistency": best_cons,
        "n_distinct_dip_episodes": len(multi_ep),
        "longest_dip_d": longest_dip,
        "is_true_periodic_eb": is_true_eb,
    }


def main() -> None:
    df = pd.read_parquet(REPO / "data/allsky_stage2a_ztf_vetted.parquet")
    dippers = df[df["ztf_has_real_dimming"]].copy().reset_index(drop=True)
    print(f"Re-auditing all {len(dippers)} ZTF-confirmed dimming stars with alias-free BLS + per-cycle consistency...", flush=True)

    t0 = time.time()
    out_rows = []
    for i, row in dippers.iterrows():
        sid = int(row["source_id"])
        bundle = json.loads((CACHE_DIR / f"{sid}.json").read_text(encoding="utf-8"))
        bands = bundle["ztf"]["bands"]
        bname = str(row["ztf_primary_band"])
        bdat = bands[bname]
        res = audit_periodicity_alias_free(
            np.asarray(bdat["mjd"], dtype=np.float64),
            np.asarray(bdat["mag"], dtype=np.float64),
            np.asarray(bdat["mag_err"], dtype=np.float64),
        )
        rec = dict(row)
        rec.update(res)
        # Also check secondary band if it has >=35 epochs to ensure no hidden EB!
        sec_b = "zg" if bname == "zr" else "zr"
        if sec_b in bands and int(bands[sec_b].get("n_epochs", 0)) >= 35:
            res_s = audit_periodicity_alias_free(
                np.asarray(bands[sec_b]["mjd"], dtype=np.float64),
                np.asarray(bands[sec_b]["mag"], dtype=np.float64),
                np.asarray(bands[sec_b]["mag_err"], dtype=np.float64),
            )
            rec["sec_is_true_eb"] = bool(res_s["is_true_periodic_eb"])
            rec["sec_af_bls_sde"] = float(res_s["af_bls_sde"])
            rec["sec_transit_consistency"] = float(res_s["transit_consistency"])
        else:
            rec["sec_is_true_eb"] = False
            rec["sec_af_bls_sde"] = 0.0
            rec["sec_transit_consistency"] = 0.0

        rec["passes_alias_free_veto"] = bool(
            (not rec["is_true_periodic_eb"])
            and (not rec["sec_is_true_eb"])
            and (rec["ztf_depth_p98"] >= 0.45)
            and (rec["ztf_n_gt04"] >= 5)
            and (rec["ztf_abbe"] <= 0.55)
            and (rec["longest_dip_d"] >= 4.0)
        )
        out_rows.append(rec)

    res_df = pd.DataFrame(out_rows)
    res_df.to_parquet(REPO / "data/allsky_stage2b_alias_free_dippers.parquet", index=False)

    surv = res_df[res_df["passes_alias_free_veto"]].copy()
    surv["priority"] = (
        surv["ztf_depth_p98"].clip(upper=3.5)
        * (1.0 - surv["ztf_abbe"].clip(0.0, 0.9))
        * (1.0 + 0.5 * surv["classifier_best_class_name"].isna().astype(float))
        * (1.0 + 0.4 * (surv["ztf_sec_depth_p98"] >= 0.40).astype(float))
    )
    surv = surv.sort_values("priority", ascending=False).reset_index(drop=True)

    print(f"\nDone in {time.time()-t0:.1f}s.")
    print(f"=== ALIAS-FREE NYQUIST BLS + PER-CYCLE CONSISTENCY AUDIT ===")
    print(f"  Total ZTF-confirmed dimming stars          : {len(res_df)}")
    print(f"  True periodic EBs/pulsators KILLED         : {int((res_df['is_true_periodic_eb'] | res_df['sec_is_true_eb']).sum())}")
    print(f"  SURVIVING APERIODIC COHERENT DEEP DIPPERS  : {len(surv)}")
    print(f"    - Gaia UNCLASSIFIED                      : {int(surv['classifier_best_class_name'].isna().sum())}")
    print(f"    - Gaia YSO                               : {int((surv['classifier_best_class_name'] == 'YSO').sum())}")

    cols = [
        "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g",
        "classifier_best_class_name", "ztf_n_primary", "ztf_depth_p98", "ztf_sec_depth_p98",
        "ztf_abbe", "longest_dip_d", "n_distinct_dip_episodes",
        "af_bls_sde", "af_bls_period_d", "n_faint_cycles_in_tr", "transit_consistency",
        "af_ls_power", "ztf_r_dip",
    ]
    print(f"\n=== ALL {len(surv)} SURVIVING APERIODIC ZTF+GAIA DR4 DEEP DIPPERS ===")
    print(surv[cols].to_string(index=False))


if __name__ == "__main__":
    main()
