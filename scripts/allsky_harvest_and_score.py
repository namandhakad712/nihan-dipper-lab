#!/usr/bin/env python3
"""Stage 2 All-Sky Multi-Archive Blind Confirmation & Nyquist Periodicity Vetting.

Harvests SNAD ZTF DR23 (zg/zr/zi), IRSA NEOWISE-R (W1/W2 time series), and 2MASS/AllWISE
photometry for all 288 clean non-periodic Gaia DR4 FGKM dippers from Stage 1, with per-star
disk caching under data/harvest_cache/stage2/.

For every target:
  - Runs blind dip segmentation in ZTF (zr, zg, and joint normalized zg+zr)
  - Runs 22,000-point Nyquist uniform-frequency BLS + Lomb-Scargle (from physics_dipper.py)
    to eliminate periodic Algol EBs and rotational variables
  - Computes chromatic dust reddening slope d(g-r)/dr on near-simultaneous epochs
  - Computes NEOWISE-R per-visit W1/W2 variability & AllWISE W1-W2 / Ks-W2 dust excess
  - Outputs data/allsky_stage2_multiarchive_scored.parquet and prints ranked finalists.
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

socket.setdefaulttimeout(45)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.lightcurve_client import fetch_neowise_lightcurve, fetch_snad_ztf_lightcurve
from nihan_dipper_lab.physics_dipper import (
    compute_chromatic_reddening_slope,
    compute_periodicity_metrics,
    segment_rare_deep_dip,
)
from nihan_dipper_lab.spherex_client import fetch_2mass_allwise_irsa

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


def summarize_neowise_visits(nw: Dict[str, Any]) -> Dict[str, Any]:
    """Bin NEOWISE-R single exposures into ~180d sky-pass visits to detect real IR dips/excess."""
    if nw.get("status") != "ok" or int(nw.get("n_epochs", 0)) < 10:
        return {
            "nw_status": nw.get("status", "none"),
            "nw_n_epochs": int(nw.get("n_epochs", 0)),
            "nw_n_visits": 0,
            "nw_w1_med": np.nan,
            "nw_w2_med": np.nan,
            "nw_w1_w2_med": np.nan,
            "nw_w1_range": 0.0,
            "nw_w1_dip_depth": 0.0,
            "nw_w1_brighten": 0.0,
            "nw_w1_mad": np.nan,
            "nw_w1_dip_mjd": np.nan,
        }
    mjd = np.asarray(nw["mjd"], dtype=np.float64)
    w1 = np.asarray(nw["w1_mag"], dtype=np.float64)
    w2 = np.asarray(nw["w2_mag"], dtype=np.float64)
    ok = np.isfinite(mjd) & np.isfinite(w1) & (w1 > 3.0) & (w1 < 18.0)
    mjd, w1, w2 = mjd[ok], w1[ok], w2[ok]
    if len(mjd) < 10:
        return {
            "nw_status": "sparse",
            "nw_n_epochs": int(len(mjd)),
            "nw_n_visits": 0,
            "nw_w1_med": np.nan,
            "nw_w2_med": np.nan,
            "nw_w1_w2_med": np.nan,
            "nw_w1_range": 0.0,
            "nw_w1_dip_depth": 0.0,
            "nw_w1_brighten": 0.0,
            "nw_w1_mad": np.nan,
            "nw_w1_dip_mjd": np.nan,
        }
    order = np.argsort(mjd)
    mjd, w1, w2 = mjd[order], w1[order], w2[order]

    # Group epochs separated by > 40 days into distinct sky-pass visits
    visits_mjd, visits_w1, visits_w2 = [], [], []
    start = 0
    for i in range(1, len(mjd) + 1):
        if i == len(mjd) or (mjd[i] - mjd[i - 1]) > 40.0:
            if i - start >= 3:
                visits_mjd.append(float(np.median(mjd[start:i])))
                visits_w1.append(float(np.median(w1[start:i])))
                w2_sub = w2[start:i]
                w2_sub = w2_sub[np.isfinite(w2_sub)]
                visits_w2.append(float(np.median(w2_sub)) if len(w2_sub) >= 2 else np.nan)
            start = i

    if len(visits_w1) < 3:
        return {
            "nw_status": "few_visits",
            "nw_n_epochs": int(len(mjd)),
            "nw_n_visits": len(visits_w1),
            "nw_w1_med": float(np.median(w1)),
            "nw_w2_med": float(np.nanmedian(w2)) if np.any(np.isfinite(w2)) else np.nan,
            "nw_w1_w2_med": float(np.nanmedian(w1 - w2)) if np.any(np.isfinite(w2)) else np.nan,
            "nw_w1_range": 0.0,
            "nw_w1_dip_depth": 0.0,
            "nw_w1_brighten": 0.0,
            "nw_w1_mad": float(1.4826 * np.median(np.abs(w1 - np.median(w1)))),
            "nw_w1_dip_mjd": np.nan,
        }

    vm = np.asarray(visits_mjd)
    vw1 = np.asarray(visits_w1)
    vw2 = np.asarray(visits_w2)
    q70 = float(np.percentile(vw1, 70.0))
    w1_base = float(np.median(vw1[vw1 <= q70]))
    w1_mad = float(1.4826 * np.median(np.abs(vw1[vw1 <= q70] - w1_base)))
    idx_max = int(np.argmax(vw1))
    dip_depth = float(vw1[idx_max] - w1_base)
    brighten = float(w1_base - np.min(vw1))
    w1_w2 = vw1 - vw2
    w1_w2_med = float(np.nanmedian(w1_w2)) if np.any(np.isfinite(w1_w2)) else np.nan
    return {
        "nw_status": "ok",
        "nw_n_epochs": int(len(mjd)),
        "nw_n_visits": int(len(vw1)),
        "nw_w1_med": float(np.median(vw1)),
        "nw_w2_med": float(np.nanmedian(vw2)) if np.any(np.isfinite(vw2)) else np.nan,
        "nw_w1_w2_med": w1_w2_med,
        "nw_w1_range": float(np.max(vw1) - np.min(vw1)),
        "nw_w1_dip_depth": dip_depth,
        "nw_w1_brighten": brighten,
        "nw_w1_mad": w1_mad,
        "nw_w1_dip_mjd": float(vm[idx_max]),
    }


def analyze_one_star(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    sid = int(row_dict["source_id"])
    ra = float(row_dict["ra"])
    dec = float(row_dict["dec"])
    cache_file = CACHE_DIR / f"{sid}.json"

    raw_bundle = None
    if cache_file.exists():
        try:
            raw_bundle = json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            raw_bundle = None

    if raw_bundle is None:
        ztf = fetch_snad_ztf_lightcurve(ra, dec, radius_arcsec=2.5, timeout=20, max_retries=2)
        nw = fetch_neowise_lightcurve(ra, dec, radius_arcsec=4.0, timeout=28)
        ir = fetch_2mass_allwise_irsa(ra, dec, radius_arcsec=4.0, timeout=20)
        raw_bundle = {
            "source_id": sid,
            "ra": ra,
            "dec": dec,
            "ztf": _to_json_safe(ztf),
            "neowise": _to_json_safe(nw),
            "ir_phot": _to_json_safe(ir),
        }
        try:
            cache_file.write_text(json.dumps(raw_bundle), encoding="utf-8")
        except Exception:
            pass

    ztf = raw_bundle["ztf"]
    nw = raw_bundle["neowise"]
    ir = raw_bundle["ir_phot"]

    out: Dict[str, Any] = dict(row_dict)
    out["ztf_status"] = ztf.get("status", "none")
    out["ztf_n_total"] = int(ztf.get("n_epochs_total", 0))

    bands = ztf.get("bands", {}) or {}
    # Pick primary band (zr if >=30, else zg if >=30, else whichever is largest)
    best_band = None
    best_n = 0
    for b in ("zr", "zg", "zi"):
        n_b = int(bands.get(b, {}).get("n_epochs", 0))
        if b == "zr" and n_b >= 30:
            best_band = "zr"
            best_n = n_b
            break
        if n_b > best_n:
            best_band = b
            best_n = n_b

    out["ztf_primary_band"] = best_band or "none"
    out["ztf_n_primary"] = best_n
    out["ztf_n_zg"] = int(bands.get("zg", {}).get("n_epochs", 0))
    out["ztf_n_zr"] = int(bands.get("zr", {}).get("n_epochs", 0))

    if best_band and best_n >= 20:
        bdat = bands[best_band]
        mjd = np.asarray(bdat["mjd"], dtype=np.float64)
        mag = np.asarray(bdat["mag"], dtype=np.float64)
        merr = np.asarray(bdat["mag_err"], dtype=np.float64)

        # Clip extreme 1-epoch cosmic-ray/bad-seeing points only when computing periodicities? No, keep raw for honest audit!
        seg = segment_rare_deep_dip(mjd, mag, merr, min_depth_mag=0.35, sigma_mult=6.0, max_gap_days=45.0)
        per = compute_periodicity_metrics(mjd, mag, merr)

        # Also check secondary band if present to verify multi-band ZTF dimming
        sec_band = "zg" if best_band == "zr" else "zr"
        sec_depth = 0.0
        sec_has_dip = False
        if sec_band in bands and int(bands[sec_band].get("n_epochs", 0)) >= 15:
            sdat = bands[sec_band]
            seg_s = segment_rare_deep_dip(
                np.asarray(sdat["mjd"], dtype=np.float64),
                np.asarray(sdat["mag"], dtype=np.float64),
                np.asarray(sdat["mag_err"], dtype=np.float64),
                min_depth_mag=0.30,
                sigma_mult=5.0,
                max_gap_days=45.0,
            )
            sec_depth = float(seg_s["depth_mag"])
            sec_has_dip = bool(seg_s["has_dip"])

        # Chromatic slope zg - zr vs zr
        if "zg" in bands and "zr" in bands:
            chrom = compute_chromatic_reddening_slope(
                np.asarray(bands["zg"]["mjd"], dtype=np.float64),
                np.asarray(bands["zg"]["mag"], dtype=np.float64),
                np.asarray(bands["zr"]["mjd"], dtype=np.float64),
                np.asarray(bands["zr"]["mag"], dtype=np.float64),
                max_dt_days=1.5,
            )
        else:
            chrom = {"r_dip": np.nan, "r_dip_err": np.nan, "n_matched": 0, "n_matched_deep": 0}

        # Check joint zg+zr baseline-subtracted dip segmentation (catches dips sampled across both filters!)
        if "zg" in bands and "zr" in bands and out["ztf_n_zg"] >= 15 and out["ztf_n_zr"] >= 15:
            t_g, m_g, e_g = np.asarray(bands["zg"]["mjd"]), np.asarray(bands["zg"]["mag"]), np.asarray(bands["zg"]["mag_err"])
            t_r, m_r, e_r = np.asarray(bands["zr"]["mjd"]), np.asarray(bands["zr"]["mag"]), np.asarray(bands["zr"]["mag_err"])
            b_g = float(np.median(m_g[m_g <= np.percentile(m_g, 70.0)]))
            b_r = float(np.median(m_r[m_r <= np.percentile(m_r, 70.0)]))
            t_j = np.concatenate([t_g, t_r])
            m_j = np.concatenate([m_g - b_g, m_r - b_r])
            e_j = np.concatenate([e_g, e_r])
            seg_j = segment_rare_deep_dip(t_j, m_j, e_j, min_depth_mag=0.35, sigma_mult=6.0, max_gap_days=45.0)
        else:
            seg_j = seg

        # Secondary band periodicity check (catches EBs missed in sparser primary band)
        sec_bls_sde = 0.0
        sec_ls_pow = 0.0
        if sec_band in bands and int(bands[sec_band].get("n_epochs", 0)) >= 30:
            per_s = compute_periodicity_metrics(
                np.asarray(bands[sec_band]["mjd"], dtype=np.float64),
                np.asarray(bands[sec_band]["mag"], dtype=np.float64),
                np.asarray(bands[sec_band]["mag_err"], dtype=np.float64),
            )
            sec_bls_sde = float(per_s["bls_sde"])
            sec_ls_pow = float(per_s["ls_power"])

        out.update(
            {
                "ztf_has_dip": bool(seg["has_dip"] or seg_j["has_dip"]),
                "ztf_depth_mag": float(max(seg["depth_mag"], seg_j["depth_mag"])),
                "ztf_sec_depth_mag": float(sec_depth),
                "ztf_sec_has_dip": bool(sec_has_dip),
                "ztf_tau_dip_d": float(seg_j["tau_dip_d"] if seg_j["has_dip"] else seg["tau_dip_d"]),
                "ztf_n_in_dip": int(max(seg["n_in_dip"], seg_j["n_in_dip"])),
                "ztf_quiescent_frac": float(seg["quiescent_frac"]),
                "ztf_sigma0": float(seg["sigma0"]),
                "ztf_abbe": float(seg["abbe"]),
                "ztf_skewness": float(seg["skewness"]),
                "ztf_n_events": int(seg_j["n_events"] if seg_j["has_dip"] else seg["n_events"]),
                "ztf_dip_center_mjd": float(seg_j["dip_center_mjd"] if np.isfinite(seg_j["dip_center_mjd"]) else seg["dip_center_mjd"]),
                "ztf_ls_power": float(max(per["ls_power"], sec_ls_pow)),
                "ztf_ls_period_d": float(per["ls_period_d"]),
                "ztf_bls_sde": float(max(per["bls_sde"], sec_bls_sde)),
                "ztf_bls_period_d": float(per["bls_period_d"]),
                "ztf_n_cycles_bls": float(per["n_cycles_bls"]),
                "ztf_r_dip": float(chrom["r_dip"]),
                "ztf_r_dip_err": float(chrom["r_dip_err"]),
                "ztf_n_matched_deep": int(chrom["n_matched_deep"]),
            }
        )
    else:
        out.update(
            {
                "ztf_has_dip": False,
                "ztf_depth_mag": 0.0,
                "ztf_sec_depth_mag": 0.0,
                "ztf_sec_has_dip": False,
                "ztf_tau_dip_d": 0.0,
                "ztf_n_in_dip": 0,
                "ztf_quiescent_frac": 0.0,
                "ztf_sigma0": np.nan,
                "ztf_abbe": np.nan,
                "ztf_skewness": 0.0,
                "ztf_n_events": 0,
                "ztf_dip_center_mjd": np.nan,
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

    # NEOWISE-R summary
    nw_sum = summarize_neowise_visits(nw)
    out.update(nw_sum)

    # 2MASS / AllWISE colors
    for b in ("J", "H", "Ks", "W1", "W2", "W3", "W4"):
        out[f"{b}_mag"] = ir.get(f"{b}_mag", np.nan)
    j_m, k_m, w1_m, w2_m, w3_m = (out["J_mag"], out["Ks_mag"], out["W1_mag"], out["W2_mag"], out["W3_mag"])
    out["w1_w2"] = float(w1_m - w2_m) if (np.isfinite(w1_m) and np.isfinite(w2_m)) else np.nan
    out["w2_w3"] = float(w2_m - w3_m) if (np.isfinite(w2_m) and np.isfinite(w3_m)) else np.nan
    out["ks_w2"] = float(k_m - w2_m) if (np.isfinite(k_m) and np.isfinite(w2_m)) else np.nan
    out["j_ks"] = float(j_m - k_m) if (np.isfinite(j_m) and np.isfinite(k_m)) else np.nan

    # Classification flags (first-principles physical vetting)
    is_periodic_ztf = (
        ((out["ztf_bls_sde"] >= 8.5) and (out["ztf_n_cycles_bls"] >= 3.0))
        or (out["ztf_ls_power"] >= 0.40)
    )
    ztf_confirmed_dip = (
        out["ztf_has_dip"]
        and (out["ztf_depth_mag"] >= 0.45)
        and (out["ztf_tau_dip_d"] >= 5.0)
        and (out["ztf_n_in_dip"] >= 4)
        and (not is_periodic_ztf)
    )
    nw_confirmed_dip = (
        (out["nw_n_visits"] >= 6)
        and (out["nw_w1_dip_depth"] >= 0.35)
        and (out["nw_w1_dip_depth"] >= 5.0 * max(out["nw_w1_mad"] if np.isfinite(out["nw_w1_mad"]) else 0.05, 0.03))
    )
    has_ir_excess = bool(
        (np.isfinite(out["w1_w2"]) and out["w1_w2"] >= 0.25)
        or (np.isfinite(out["ks_w2"]) and out["ks_w2"] >= 0.55)
    )

    out["is_periodic_ztf"] = bool(is_periodic_ztf)
    out["ztf_confirmed_dip"] = bool(ztf_confirmed_dip)
    out["nw_confirmed_dip"] = bool(nw_confirmed_dip)
    out["has_ir_excess"] = bool(has_ir_excess)

    # Composite discovery rank for Stage 3 7-Gate Adversarial Critic promotion
    # Rewards: multi-archive confirmation (ZTF + NEOWISE), deep dip, ultra-flat baseline,
    # non-periodic BLS/LS, unclassified novelty, and IR excess / high-b isolation.
    rank_score = 0.0
    if ztf_confirmed_dip:
        rank_score += 50.0 + 15.0 * min(out["ztf_depth_mag"], 3.0) + 10.0 * min(out["ztf_quiescent_frac"], 1.0)
        if out["ztf_sec_depth_mag"] >= 0.35:
            rank_score += 15.0  # Confirmed in BOTH ZTF g and r!
        if nw_confirmed_dip:
            rank_score += 25.0  # Triple-archive optical + mid-IR dip confirmation!
    elif nw_confirmed_dip and out["ztf_n_total"] < 20:
        # Southern sky candidate confirmed in Gaia DR4 + NEOWISE-R!
        rank_score += 45.0 + 18.0 * min(out["nw_w1_dip_depth"], 2.5)
    if has_ir_excess:
        rank_score += 15.0
    if pd.isna(out.get("classifier_best_class_name")):
        rank_score += 10.0  # Unclassified by Gaia DR4!
    if abs(float(out.get("b", 0.0))) > 10.0:
        rank_score += 8.0   # Off-Galactic-plane isolated dipper!
    out["stage2_rank_score"] = float(rank_score)
    return out


def main() -> None:
    pool = pd.read_parquet(REPO / "data/allsky_gaia_dr4_dipper_pool.parquet")
    print(f"Loaded Stage 1 clean non-periodic FGKM pool: N={len(pool)}", flush=True)
    rows = pool.to_dict(orient="records")

    t0 = time.time()
    results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, res in enumerate(ex.map(analyze_one_star, rows), 1):
            results.append(res)
            if i % 25 == 0 or i == len(rows):
                n_ztf = sum(1 for r in results if r["ztf_confirmed_dip"])
                n_per = sum(1 for r in results if r["is_periodic_ztf"])
                n_nw = sum(1 for r in results if r["nw_confirmed_dip"])
                print(
                    f"  [{i}/{len(rows)}] elapsed={time.time()-t0:.1f}s | ZTF_nonper_dip={n_ztf} | ZTF_periodic_killed={n_per} | NEOWISE_dip={n_nw}",
                    flush=True,
                )

    df = pd.DataFrame(results).sort_values("stage2_rank_score", ascending=False).reset_index(drop=True)
    out_path = REPO / "data/allsky_stage2_multiarchive_scored.parquet"
    df.to_parquet(out_path, index=False)

    n_ztf_cov = int((df["ztf_n_primary"] >= 20).sum())
    n_nw_cov = int((df["nw_n_visits"] >= 6).sum())
    n_per = int(df["is_periodic_ztf"].sum())
    n_ztf_ok = int(df["ztf_confirmed_dip"].sum())
    n_nw_ok = int(df["nw_confirmed_dip"].sum())
    n_both = int((df["ztf_confirmed_dip"] & df["nw_confirmed_dip"]).sum())
    n_south_nw = int(((~df["ztf_confirmed_dip"]) & (df["ztf_n_total"] < 20) & df["nw_confirmed_dip"]).sum())

    print("\n=== STAGE 2 MULTI-ARCHIVE BLIND CONFIRMATION SUMMARY ===", flush=True)
    print(f"  Total Stage 1 clean FGKM dippers audited : {len(df)}")
    print(f"  With SNAD ZTF DR23 coverage (N>=20)      : {n_ztf_cov}")
    print(f"  With NEOWISE-R coverage (>=6 visits)     : {n_nw_cov}")
    print(f"  KILLED by Nyquist BLS/LS (periodic EB)   : {n_per}")
    print(f"  SURVIVING ZTF non-periodic deep dippers  : {n_ztf_ok}")
    print(f"  SURVIVING ZTF + NEOWISE-R triple confirm : {n_both}")
    print(f"  SURVIVING Southern NEOWISE-R dippers     : {n_south_nw}")

    finalists = df[(df["ztf_confirmed_dip"]) | ((df["ztf_n_total"] < 20) & df["nw_confirmed_dip"])].copy()
    print(f"\nTOTAL PROMOTED TO STAGE 3 (7-GATE ADVERSARIAL CRITIC): {len(finalists)}", flush=True)
    cols = [
        "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g",
        "range_mag_g_fov", "abbe_mag_g_fov", "classifier_best_class_name",
        "ztf_depth_mag", "ztf_sec_depth_mag", "ztf_tau_dip_d", "ztf_n_in_dip",
        "ztf_bls_sde", "ztf_ls_power", "ztf_r_dip", "nw_w1_dip_depth", "w1_w2", "ks_w2",
        "stage2_rank_score",
    ]
    print("\nTop 40 Promoted Multi-Archive Finalists:")
    print(finalists[cols].head(40).to_string(index=False))


if __name__ == "__main__":
    main()
