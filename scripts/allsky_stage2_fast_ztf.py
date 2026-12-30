#!/usr/bin/env python3
"""Stage 2A Ultra-Fast SNAD ZTF DR23 Blind Confirmation & Nyquist BLS Funnel.

1. Reuses cached ZTF light curves in data/harvest_cache/stage2/ and fetches SNAD ZTF DR23
   (fast ~0.4s API) for all dec > -31 candidates in data/allsky_gaia_dr4_dipper_pool.parquet.
2. Runs BOTH strict rare-dip segmentation AND bright-50% baseline segmentation (so long
   multi-month circumstellar dust eclipses occupying >30% of the baseline are never self-masked).
3. Runs 22,000-point Nyquist uniform-frequency BLS + Lomb-Scargle ONLY on stars with
   confirmed multi-epoch ZTF dimming (>= 0.40 mag, >= 3 faint epochs).
4. Saves full Stage 2A table to data/allsky_stage2a_ztf_vetted.parquet and prints all
   non-periodic ZTF-confirmed dippers plus a diagnostic breakdown of BLS-killed EBs.
"""
from __future__ import annotations

import concurrent.futures
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(25)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.lightcurve_client import fetch_snad_ztf_lightcurve
from nihan_dipper_lab.physics_dipper import (
    compute_chromatic_reddening_slope,
    compute_periodicity_metrics,
    segment_rare_deep_dip,
)

CACHE_DIR = REPO / "data/harvest_cache/stage2"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return None if (not np.isfinite(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_safe(x) for x in obj]
    return obj


def fetch_ztf_cached(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    sid = int(row_dict["source_id"])
    ra = float(row_dict["ra"])
    dec = float(row_dict["dec"])
    cfile = CACHE_DIR / f"{sid}.json"
    if cfile.exists():
        try:
            bundle = json.loads(cfile.read_text(encoding="utf-8"))
            if "ztf" in bundle and bundle["ztf"].get("status") in ("ok", "outside_footprint"):
                return {"source_id": sid, "ztf": bundle["ztf"]}
        except Exception:
            pass
    ztf = fetch_snad_ztf_lightcurve(ra, dec, radius_arcsec=2.5, timeout=18, max_retries=2)
    bundle = {"source_id": sid, "ra": ra, "dec": dec, "ztf": _to_json_safe(ztf)}
    if cfile.exists():
        try:
            old = json.loads(cfile.read_text(encoding="utf-8"))
            old["ztf"] = bundle["ztf"]
            bundle = old
        except Exception:
            pass
    try:
        cfile.write_text(json.dumps(bundle), encoding="utf-8")
    except Exception:
        pass
    return {"source_id": sid, "ztf": bundle["ztf"]}


def long_dip_metrics(mjd: np.ndarray, mag: np.ndarray) -> Dict[str, float]:
    """Bright-half baseline dip stats immune to self-masking on long multi-month eclipses."""
    ok = np.isfinite(mjd) & np.isfinite(mag)
    mjd, mag = mjd[ok], mag[ok]
    if len(mjd) < 15:
        return {"b50_m0": np.nan, "b50_mad": np.nan, "b50_depth_p98": 0.0, "b50_depth_max": 0.0, "b50_n_gt04": 0, "b50_n_gt07": 0, "b50_abbe": np.nan, "b50_span_faint_d": 0.0}
    order = np.argsort(mjd)
    mjd, mag = mjd[order], mag[order]
    q50 = float(np.percentile(mag, 50.0))
    bright = mag <= q50
    m0 = float(np.median(mag[bright]))
    mad = float(1.4826 * np.median(np.abs(mag[bright] - m0)))
    dm = mag - m0
    p98 = float(np.percentile(dm, 98.0))
    dmax = float(np.max(dm))
    faint = dm >= 0.40
    n_04 = int(np.sum(faint))
    n_07 = int(np.sum(dm >= 0.70))
    # Contiguous longest dip cluster duration (gap <= 90d, no bright return)
    idx = np.where(faint)[0]
    best_span = 0.0
    if len(idx) >= 3:
        cur = [int(idx[0])]
        clusters = []
        for k in idx[1:]:
            k = int(k)
            prev = cur[-1]
            between = dm[prev + 1 : k]
            bright_ret = bool(np.any(between < 0.15)) if len(between) > 0 else False
            if (mjd[k] - mjd[prev] <= 90.0) and (not bright_ret):
                cur.append(k)
            else:
                clusters.append(cur)
                cur = [k]
        clusters.append(cur)
        best_cl = max(clusters, key=lambda c: len(c))
        if len(best_cl) >= 3:
            best_span = float(mjd[best_cl[-1]] - mjd[best_cl[0]])
    var_m = float(np.var(mag))
    abbe = float(0.5 * np.mean(np.diff(mag) ** 2) / var_m) if var_m > 1e-10 else 1.0
    return {
        "b50_m0": m0,
        "b50_mad": mad,
        "b50_depth_p98": p98,
        "b50_depth_max": dmax,
        "b50_n_gt04": n_04,
        "b50_n_gt07": n_07,
        "b50_abbe": abbe,
        "b50_span_faint_d": best_span,
    }


def main() -> None:
    pool = pd.read_parquet(REPO / "data/allsky_gaia_dr4_dipper_pool.parquet")
    ztf_pool = pool[pool["dec"] > -31.0].copy().reset_index(drop=True)
    print(f"Stage 2A: Harvesting SNAD ZTF DR23 for {len(ztf_pool)} candidates (dec > -31)...", flush=True)

    t0 = time.time()
    ztf_map: Dict[int, Dict[str, Any]] = {}
    rows = ztf_pool.to_dict(orient="records")
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for i, res in enumerate(ex.map(fetch_ztf_cached, rows), 1):
            ztf_map[res["source_id"]] = res["ztf"]
            if i % 40 == 0 or i == len(rows):
                print(f"  ZTF fetch [{i}/{len(rows)}] elapsed={time.time()-t0:.1f}s", flush=True)

    print(f"ZTF fetch complete in {time.time()-t0:.1f}s. Running dip segmentation + Nyquist BLS on dippers...", flush=True)
    t1 = time.time()
    out_rows: List[Dict[str, Any]] = []
    n_bls_run = 0

    for row in rows:
        sid = int(row["source_id"])
        ztf = ztf_map[sid]
        rec = dict(row)
        bands = ztf.get("bands", {}) or {}
        rec["ztf_status"] = ztf.get("status", "none")
        rec["ztf_n_total"] = int(ztf.get("n_epochs_total", 0))
        rec["ztf_n_zg"] = int(bands.get("zg", {}).get("n_epochs", 0))
        rec["ztf_n_zr"] = int(bands.get("zr", {}).get("n_epochs", 0))

        best_band = "zr" if rec["ztf_n_zr"] >= 25 else ("zg" if rec["ztf_n_zg"] >= 25 else ("zr" if rec["ztf_n_zr"] >= rec["ztf_n_zg"] else "zg"))
        best_n = int(bands.get(best_band, {}).get("n_epochs", 0)) if best_band in bands else 0
        rec["ztf_primary_band"] = best_band if best_n > 0 else "none"
        rec["ztf_n_primary"] = best_n

        if best_n >= 20:
            bdat = bands[best_band]
            mjd = np.asarray(bdat["mjd"], dtype=np.float64)
            mag = np.asarray(bdat["mag"], dtype=np.float64)
            merr = np.asarray(bdat["mag_err"], dtype=np.float64)

            seg = segment_rare_deep_dip(mjd, mag, merr, min_depth_mag=0.35, sigma_mult=5.0, max_gap_days=60.0)
            ld = long_dip_metrics(mjd, mag)

            # Secondary band confirmation
            sec_band = "zg" if best_band == "zr" else "zr"
            sec_p98 = 0.0
            sec_n04 = 0
            if sec_band in bands and int(bands[sec_band].get("n_epochs", 0)) >= 15:
                ld_s = long_dip_metrics(
                    np.asarray(bands[sec_band]["mjd"], dtype=np.float64),
                    np.asarray(bands[sec_band]["mag"], dtype=np.float64),
                )
                sec_p98 = float(ld_s["b50_depth_p98"])
                sec_n04 = int(ld_s["b50_n_gt04"])

            # Chromatic slope
            if rec["ztf_n_zg"] >= 15 and rec["ztf_n_zr"] >= 15:
                chrom = compute_chromatic_reddening_slope(
                    np.asarray(bands["zg"]["mjd"], dtype=np.float64),
                    np.asarray(bands["zg"]["mag"], dtype=np.float64),
                    np.asarray(bands["zr"]["mjd"], dtype=np.float64),
                    np.asarray(bands["zr"]["mag"], dtype=np.float64),
                    max_dt_days=1.5,
                )
            else:
                chrom = {"r_dip": np.nan, "r_dip_err": np.nan, "n_matched": 0, "n_matched_deep": 0}

            has_real_ztf_dimming = bool(
                (seg["has_dip"]) or (ld["b50_depth_p98"] >= 0.40 and ld["b50_n_gt04"] >= 4)
            )

            # Run 22,000-pt Nyquist BLS + Lomb-Scargle ONLY on confirmed dipping stars!
            if has_real_ztf_dimming:
                n_bls_run += 1
                per = compute_periodicity_metrics(mjd, mag, merr)
            else:
                per = {"ls_power": 0.0, "ls_period_d": np.nan, "bls_sde": 0.0, "bls_period_d": np.nan, "n_cycles_bls": 0.0}

            rec.update(
                {
                    "ztf_has_dip_strict": bool(seg["has_dip"]),
                    "ztf_has_real_dimming": has_real_ztf_dimming,
                    "ztf_depth_seg": float(seg["depth_mag"]),
                    "ztf_tau_seg_d": float(seg["tau_dip_d"]),
                    "ztf_n_in_dip": int(seg["n_in_dip"]),
                    "ztf_quiescent_frac": float(seg["quiescent_frac"]),
                    "ztf_dip_center_mjd": float(seg["dip_center_mjd"]),
                    "ztf_depth_p98": float(ld["b50_depth_p98"]),
                    "ztf_depth_max": float(ld["b50_depth_max"]),
                    "ztf_n_gt04": int(ld["b50_n_gt04"]),
                    "ztf_n_gt07": int(ld["b50_n_gt07"]),
                    "ztf_span_faint_d": float(ld["b50_span_faint_d"]),
                    "ztf_abbe": float(ld["b50_abbe"]),
                    "ztf_mad": float(ld["b50_mad"]),
                    "ztf_sec_depth_p98": float(sec_p98),
                    "ztf_sec_n_gt04": int(sec_n04),
                    "ztf_ls_power": float(per["ls_power"]),
                    "ztf_ls_period_d": float(per["ls_period_d"]),
                    "ztf_bls_sde": float(per["bls_sde"]),
                    "ztf_bls_period_d": float(per["bls_period_d"]),
                    "ztf_n_cycles_bls": float(per["n_cycles_bls"]),
                    "ztf_r_dip": float(chrom["r_dip"]),
                    "ztf_r_dip_err": float(chrom["r_dip_err"]),
                    "ztf_n_matched_deep": int(chrom["n_matched_deep"]),
                }
            )
        else:
            rec.update(
                {
                    "ztf_has_dip_strict": False,
                    "ztf_has_real_dimming": False,
                    "ztf_depth_seg": 0.0,
                    "ztf_tau_seg_d": 0.0,
                    "ztf_n_in_dip": 0,
                    "ztf_quiescent_frac": 0.0,
                    "ztf_dip_center_mjd": np.nan,
                    "ztf_depth_p98": 0.0,
                    "ztf_depth_max": 0.0,
                    "ztf_n_gt04": 0,
                    "ztf_n_gt07": 0,
                    "ztf_span_faint_d": 0.0,
                    "ztf_abbe": np.nan,
                    "ztf_mad": np.nan,
                    "ztf_sec_depth_p98": 0.0,
                    "ztf_sec_n_gt04": 0,
                    "ztf_ls_power": 0.0,
                    "ztf_ls_period_d": np.nan,
                    "ztf_bls_sde": 0.0,
                    "ztf_bls_period_d": np.nan,
                    "ztf_n_cycles_bls": 0.0,
                    "ztf_r_dip": np.nan,
                    "ztf_r_dip_err": np.nan,
                    "ztf_n_matched_deep": 0,
                }
            )

        # Strict periodic veto: periodic if BLS SDE >= 9.0 with >=3 cycles OR LS power >= 0.42 (and period < 250d)
        is_eb_or_per = bool(
            (rec["ztf_bls_sde"] >= 9.0 and rec["ztf_n_cycles_bls"] >= 3.0)
            or (rec["ztf_ls_power"] >= 0.42 and np.isfinite(rec["ztf_ls_period_d"]) and rec["ztf_ls_period_d"] < 250.0)
        )
        rec["is_periodic_veto"] = is_eb_or_per
        # Confirmed non-periodic multi-band dipper!
        rec["survives_stage2a"] = bool(
            rec["ztf_has_real_dimming"]
            and (not is_eb_or_per)
            and (rec["ztf_depth_p98"] >= 0.45 or rec["ztf_depth_seg"] >= 0.45)
            and (rec["ztf_n_gt04"] >= 5)
            and (rec["ztf_abbe"] <= 0.72)
        )
        out_rows.append(rec)

    df = pd.DataFrame(out_rows)
    out_path = REPO / "data/allsky_stage2a_ztf_vetted.parquet"
    df.to_parquet(out_path, index=False)

    print(f"Analysis + {n_bls_run} Nyquist BLS runs finished in {time.time()-t1:.1f}s.", flush=True)
    print("\n=== STAGE 2A ZTF DR23 BLIND CONFIRMATION FUNNEL ===")
    print(f"  Candidates in ZTF footprint (dec > -31)     : {len(df)}")
    print(f"  With ZTF light curve (N_primary >= 20)      : {int((df['ztf_n_primary'] >= 20).sum())}")
    print(f"  Confirmed ZTF dimming (>=0.40 mag, >=4 pts) : {int(df['ztf_has_real_dimming'].sum())}")
    print(f"  KILLED by Nyquist BLS/LS (periodic EB/rot)  : {int((df['ztf_has_real_dimming'] & df['is_periodic_veto']).sum())}")
    print(f"  SURVIVING NON-PERIODIC ZTF DEEP DIPPERS     : {int(df['survives_stage2a'].sum())}")

    surv = df[df["survives_stage2a"]].copy()
    surv["sort_metric"] = (
        surv["ztf_depth_p98"].clip(upper=3.5)
        * (1.0 - surv["ztf_abbe"].clip(0.0, 0.95))
        * (1.0 + 0.5 * surv["classifier_best_class_name"].isna().astype(float))
        * (1.0 + 0.4 * (surv["ztf_sec_depth_p98"] >= 0.35).astype(float))
    )
    surv = surv.sort_values("sort_metric", ascending=False).reset_index(drop=True)

    cols = [
        "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g",
        "range_mag_g_fov", "abbe_mag_g_fov", "classifier_best_class_name",
        "ztf_n_primary", "ztf_depth_p98", "ztf_sec_depth_p98", "ztf_n_gt04",
        "ztf_span_faint_d", "ztf_abbe", "ztf_mad", "ztf_bls_sde", "ztf_bls_period_d",
        "ztf_ls_power", "ztf_r_dip",
    ]
    print(f"\n=== ALL {len(surv)} SURVIVING NON-PERIODIC ZTF-CONFIRMED DEEP DIPPERS ===")
    print(surv[cols].head(50).to_string(index=False))

    # Also show sample of killed periodic stars for verification
    killed = df[df["ztf_has_real_dimming"] & df["is_periodic_veto"]].sort_values("ztf_bls_sde", ascending=False)
    print(f"\nSample of 15 KILLED Periodic EBs/Pulsators (out of {len(killed)}):")
    print(killed[["source_id", "phot_g_mean_mag", "classifier_best_class_name", "ztf_depth_p98", "ztf_abbe", "ztf_bls_sde", "ztf_bls_period_d", "ztf_ls_power"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
