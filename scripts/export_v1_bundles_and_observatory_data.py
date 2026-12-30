#!/usr/bin/env python3
"""Export compact verified JSON datasets for Skydex finding bundles and GitHub Pages observatory."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
S2_DIR = REPO / "data/harvest_cache/stage2"
S3_DIR = REPO / "data/harvest_cache/stage3b"
PROOFS_DIR = REPO / "docs/assets/proofs"
FIND_ASSETS = REPO / "findings/assets"
FIND_DATA = REPO / "findings/data"
DOCS_DATA = REPO / "docs/data"

for d in (FIND_ASSETS, FIND_DATA, DOCS_DATA):
    d.mkdir(parents=True, exist_ok=True)


def _r(x: Any, nd: int = 4) -> Any:
    if x is None:
        return None
    try:
        v = float(x)
        return round(v, nd) if math.isfinite(v) else None
    except Exception:
        return x


def bin_neowise(nw: Dict[str, Any], gap_d: float = 30.0) -> List[Dict[str, Any]]:
    mjd = np.asarray(nw.get("mjd", []), dtype=float)
    w1 = np.asarray(nw.get("w1_mag", []), dtype=float)
    w2 = np.asarray(nw.get("w2_mag", []), dtype=float)
    ok = np.isfinite(mjd) & np.isfinite(w1) & (w1 > 0)
    if np.sum(ok) < 3:
        return []
    mjd, w1, w2 = mjd[ok], w1[ok], w2[ok]
    order = np.argsort(mjd)
    mjd, w1, w2 = mjd[order], w1[order], w2[order]
    splits = np.where(np.diff(mjd) > gap_d)[0] + 1
    groups = np.split(np.arange(len(mjd)), splits)
    w1_all_med = float(np.median(w1))
    out = []
    for g in groups:
        if len(g) == 0:
            continue
        ok2 = np.isfinite(w2[g]) & (w2[g] > 0)
        w1_med = float(np.median(w1[g]))
        out.append({
            "mjd": round(float(np.median(mjd[g])), 2),
            "n_exp": int(len(g)),
            "w1_mag": round(w1_med, 4),
            "w1_dm": round(w1_med - w1_all_med, 4),
            "w1_w2": round(float(np.median(w1[g][ok2] - w2[g][ok2])), 4) if np.any(ok2) else None,
        })
    return out


def extract_star_record(sid: int, tier: str, headline: str, df3a: pd.DataFrame, df3b: pd.DataFrame, include_series: bool = True) -> Dict[str, Any]:
    s3 = json.loads((S3_DIR / f"{sid}_7gate.json").read_text(encoding="utf-8"))
    s2 = json.loads((S2_DIR / f"{sid}.json").read_text(encoding="utf-8"))
    r3a = df3a[df3a["source_id"] == sid].iloc[0].to_dict()
    r3b = df3b[df3b["source_id"] == sid].iloc[0].to_dict()
    gm = s3["gaia_meta"]
    ep = s3["gate1_gaia_epoch"]
    sed_all = s3["gate4_sed_all"]
    ctrl = s3["gate5_controls"]
    nbs = s3["gate6_true_neighbors"]
    vsx = s3["gate7_vsx"]

    plx = float(gm["parallax"])
    dist_pc = 1000.0 / plx if plx > 0 else np.nan

    # Gaia epochs
    g_mjd = np.asarray(ep.get("g_mjd", []), dtype=float)
    g_mag = np.asarray(ep.get("g_mag", []), dtype=float)
    ok_g = np.isfinite(g_mjd) & np.isfinite(g_mag)
    g_mjd, g_mag = g_mjd[ok_g], g_mag[ok_g]
    g_m0 = float(np.median(g_mag[g_mag <= np.percentile(g_mag, 50.0)])) if len(g_mag) else np.nan
    g_dm = g_mag - g_m0 if len(g_mag) else np.array([])

    # ZTF primary & secondary
    bands_out = {}
    for bk in ("zr", "zg"):
        b = s2.get("ztf", {}).get("bands", {}).get(bk)
        if b and b.get("mjd"):
            t = np.asarray(b["mjd"], dtype=float)
            m = np.asarray(b["mag"], dtype=float)
            ok = np.isfinite(t) & np.isfinite(m)
            t, m = t[ok], m[ok]
            order = np.argsort(t)
            t, m = t[order], m[order]
            m0 = float(np.median(m[m <= np.percentile(m, 50.0)]))
            dm = m - m0
            # Keep compact series (if > 450 pts, keep all dip pts dm > 0.20 + uniform subsample of quiescent)
            if len(t) > 450:
                dip_idx = np.where(dm > 0.20)[0]
                qui_idx = np.where(dm <= 0.20)[0]
                step = max(1, len(qui_idx) // max(1, 400 - len(dip_idx)))
                keep = np.sort(np.unique(np.concatenate([dip_idx, qui_idx[::step]])))
                t_s, dm_s = t[keep], dm[keep]
            else:
                t_s, dm_s = t, dm
            bands_out[bk] = {
                "n_epochs": int(len(t)),
                "m0": round(m0, 4),
                "max_dm": round(float(np.max(dm)), 4),
                "p98_dm": round(float(np.percentile(dm, 98)), 4),
                "peak_mjd": round(float(t[int(np.argmax(dm))]), 2),
                "mjd": [round(float(x), 2) for x in t_s] if include_series else [],
                "dm": [round(float(x), 3) for x in dm_s] if include_series else [],
            }

    # SPHEREx valid channels
    spx_pts = [
        p for p in s3["gate4_spherex_dense"].get("points", [])
        if p.get("valid", 0) == 1 and p.get("flux_mjy") is not None and np.isfinite(p["flux_mjy"]) and p["flux_mjy"] > 0
    ]

    vsx_match = vsx.get("matches")[0] if vsx.get("matches") else None

    rec = {
        "source_id": str(sid),
        "tier": tier,
        "headline": headline,
        "ra_deg": _r(gm["ra"], 6),
        "dec_deg": _r(gm["dec"], 6),
        "l_deg": _r(r3a.get("l"), 4),
        "b_deg": _r(r3a.get("b"), 4),
        "parallax_mas": _r(plx, 4),
        "parallax_err_mas": _r(gm["parallax_error"], 4),
        "distance_pc": _r(dist_pc, 1),
        "g_mag": _r(gm["phot_g_mean_mag"], 3),
        "abs_mag_g": _r(r3a.get("abs_mag_g"), 3),
        "bp_rp": _r(gm["bp_rp"], 3),
        "ruwe": _r(gm.get("ruwe"), 4),
        "teff_gaia_k": _r(gm.get("teff"), 1),
        "gaia_class": str(r3b["gaia_cls"]),
        "vsx_name": vsx_match["Name"] if vsx_match else None,
        "vsx_type": vsx_match["Type"] if vsx_match else "NONE",
        "vsx_period_d": _r(vsx_match["Period"], 4) if (vsx_match and vsx_match.get("Period")) else None,
        "galex_hit": bool(r3b["galex_hit"]),
        "simbad_status": str(r3a.get("simbad_status", "unavailable")),
        "skydex_hits": 0,
        "arxiv_hits": 0,
        "zenodo_hits": 0,
        "gaia_ep": {
            "n_epochs_g": int(len(g_mjd)),
            "m0": _r(g_m0, 4),
            "max_dm": _r(float(np.max(g_dm)) if len(g_dm) else np.nan, 4),
            "peak_mjd": _r(float(g_mjd[int(np.argmax(g_dm))]) if len(g_dm) else np.nan, 2),
            "mjd": [round(float(x), 2) for x in g_mjd] if include_series else [],
            "dm": [round(float(x), 3) for x in g_dm] if include_series else [],
        },
        "ztf": {
            "primary_band": str(r3a.get("ztf_primary_band")),
            "n_total": int(r3a.get("ztf_n_total", 0)),
            "depth_p98_mag": _r(r3b["ztf_depth_p98"], 4),
            "depth_max_mag": _r(r3a.get("ztf_depth_max"), 4),
            "deep_nights_gt04": int(r3b["ztf_deep_nights"]),
            "longest_dip_d": _r(r3b["ztf_longest_dip_d"], 2),
            "abbe": _r(r3b["ztf_abbe"], 4),
            "r_dip": _r(r3b["ztf_r_dip"], 4),
            "r_dip_err": _r(r3a.get("ztf_r_dip_err"), 4),
            "max_brighten_mag": _r(r3b["max_brighten"], 4),
            "af_bls_sde": _r(r3a.get("af_bls_sde"), 2),
            "af_bls_period_d": _r(r3a.get("af_bls_period_d"), 4),
            "transit_consistency": _r(r3a.get("transit_consistency"), 4),
            "af_ls_power": _r(r3a.get("af_ls_power"), 4),
            "bands": bands_out,
        },
        "neowise": {
            "n_visits": int(r3b["nw_n_visits"]),
            "w1_dip_mag": _r(r3b["nw_w1_dip"], 4),
            "w1_bright_mag": _r(r3b["nw_w1_bright"], 4),
            "visits": bin_neowise(s3["gate2_neowise"]) if include_series else [],
        },
        "spherex": {
            "n_dense_ch": int(r3b["spx_n_dense"]),
            "delta_bic_dust": _r(r3b["dBIC_dust_dense"], 2),
            "t_dust_k": _r(r3b["T_dust_K"], 1),
            "teff_sed_fit_k": _r(sed_all.get("teff_fit_k"), 1),
            "f_dust_3p5_ratio": _r(sed_all.get("f_dust_3p5_ratio"), 3),
            "tau_305": _r(r3b["tau_305"], 4),
            "z_305": _r(r3b["z_305"], 2),
            "z_pah_329": _r(r3b["z_pah_329"], 2),
            "tau_427": _r(r3b["tau_427"], 4),
            "z_427": _r(r3b["z_427"], 2),
            "lam_um": [round(float(p["lambda_um"]), 4) for p in spx_pts] if include_series else [],
            "flux_mjy": [round(float(p["flux_mjy"]), 4) for p in spx_pts] if include_series else [],
            "flux_err_mjy": [round(float(max(p.get("flux_err_mjy") or 0.0, 0.06 * p["flux_mjy"])), 4) for p in spx_pts] if include_series else [],
        },
        "broadband_ir": {
            "J_mag": _r(r3a.get("J_mag"), 3),
            "Ks_mag": _r(r3a.get("Ks_mag"), 3),
            "W1_mag": _r(r3a.get("W1_mag"), 3),
            "W2_mag": _r(r3a.get("W2_mag"), 3),
            "W3_mag": _r(r3a.get("W3_mag"), 3),
            "w1_w2": _r(r3a.get("w1_w2"), 3),
            "ks_w2": _r(r3a.get("ks_w2"), 3),
        },
        "controls_and_blends": {
            "n_controls_ztf": int(ctrl["n_controls_with_ztf"]),
            "n_controls_coinc_dip": int(ctrl["n_controls_dipping_simultaneously"]),
            "ctrl_median_p98_dm": _r(ctrl["ctrl_median_p98_dm"], 4),
            "n_neighbors_15arcsec": int(len(nbs)),
            "n_bright_blend_6p5": int(r3b["true_blend_6p5"]),
            "nearest_neighbor_arcsec": _r(r3b["nearest_nb_arcsec"], 2),
            "cutout_survey": str(r3b["cutout_survey"]),
        },
    }
    return rec


def main() -> None:
    df3a = pd.read_parquet(REPO / "data/allsky_stage3a_spherex_novelty.parquet")
    df3b = pd.read_parquet(REPO / "data/allsky_stage3b_7gate_finalists.parquet")
    sh = json.loads((REPO / "cd_work/sealed_holdout_evaluation.json").read_text(encoding="utf-8"))

    # Copy <150 KB JPEG proof plates into findings/assets/
    for fn in [
        "proof_01_2536139400439072384_triple_archive.jpg",
        "proof_02_2061363785601201280_dual_70d_warm_disk.jpg",
        "proof_03_3340997133336271232_isolated_735K_disk.jpg",
        "proof_04_vsx_sr_refutation_trio.jpg",
    ]:
        shutil.copy2(PROOFS_DIR / fn, FIND_ASSETS / fn)

    novel_specs = [
        (2536139400439072384, "GOLD_NOVEL", "90.6 pc South Galactic Pole M-dwarf with triple-archive MJD-locked eclipses (2.66 mag ZTF + 0.56 mag NEOWISE W1) and cold-disk SPHEREx SED"),
        (2061363785601201280, "GOLD_NOVEL", "Unclassified razor-flat F/G dwarf with dual ~70-day dust-reddened eclipses 5.57 yr apart (2017 Gaia + 2022 ZTF, R_dip=+0.460) and 969 K SPHEREx warm dust disk (dBIC=+149.5)"),
        (3340997133336271232, "GOLD_NOVEL", "Bright (G=14.32) 396 pc off-plane completely isolated K-dwarf (0 neighbors in 15\") with multi-epoch dips and 735 K SPHEREx warm dust disk (dBIC=+151.7)"),
    ]
    refute_specs = [
        (446000815749652608, "GOLD_VSX_REFUTATION", "Refutes VSX SR (P=271 d): FGK dwarf (M_G=4.73) with aperiodic dips, NEOWISE-R variability, and 1499 K SPHEREx hot dust disk (dBIC=+610.4)"),
        (2058938331676835328, "GOLD_VSX_REFUTATION", "Refutes VSX SR (P=132 d): FGK dwarf (M_G=4.62) with MJD-locked Gaia+ZTF dips (up to 2.36 mag) and 1500 K SPHEREx hot dust disk (dBIC=+384.5)"),
        (1836886632662855680, "GOLD_VSX_REFUTATION", "Refutes VSX SR (P=88 d): FGK dwarf (M_G=4.53) with MJD-locked Gaia+ZTF dips (1.67 mag) and 1315 K SPHEREx hot dust disk (dBIC=+933.7)"),
    ]
    bench_specs = [
        (2067758820083073280, "REFERENCE_YSO", "Known Gaia21cet YSO benchmark: 0 neighbors in 15\", 189 d triple-archive eclipse (2.74 mag ZTF + 0.74 mag W1), 1346 K SPHEREx dust (dBIC=+2022.7)"),
        (2061031389476860928, "REFERENCE_YSO", "Known MGAB-V2735 YSO benchmark: dense 72-ch SPHEREx confirms 1356 K dust (dBIC=+1928.1) while refuting sparse 3.05 um ice hint (Z=+0.62)"),
        (3019964958073539840, "WATCHLIST_SILVER", "Held as Silver watchlist (1/15 ZTF field controls dipped simultaneously; 0 neighbors in 15\")"),
    ]

    novel_records = [extract_star_record(s, t, h, df3a, df3b, include_series=True) for s, t, h in novel_specs]
    refute_records = [extract_star_record(s, t, h, df3a, df3b, include_series=True) for s, t, h in refute_specs]
    bench_records = [extract_star_record(s, t, h, df3a, df3b, include_series=True) for s, t, h in bench_specs]

    # Save Bundle 1 & Bundle 2 compact verified JSONs (<= 500 KB)
    b1_path = FIND_DATA / "novel_dippers_7gate_summary.json"
    b2_path = FIND_DATA / "vsx_sr_refutation_7gate_summary.json"
    b1_path.write_text(json.dumps({"bundle": "novel_dippers_v1", "date": "2026-12-30", "stars": novel_records}, indent=2), encoding="utf-8")
    b2_path.write_text(json.dumps({"bundle": "vsx_sr_refutation_v1", "date": "2026-12-30", "stars": refute_records}, indent=2), encoding="utf-8")

    # Save Observatory complete JSON
    obs = {
        "project": "Project Eclipse-Ice (nihan-dipper-lab v1.0)",
        "date": "2026-12-30",
        "funnel": [
            {"stage": "Gaia DR4 Deep-Skew Scan (7 HEALPix octants)", "count": 10535},
            {"stage": "FGKM Parallax Filter (M_G>3.5, G<=16.5)", "count": 1651},
            {"stage": "Clean Spurious Signal Filter", "count": 1399},
            {"stage": "Non-Periodic Dipper Pool (UNCL + YSO)", "count": 288},
            {"stage": "ZTF DR23 Footprint Audited", "count": 175},
            {"stage": "ZTF Confirmed Dimming >= 0.40 mag", "count": 72},
            {"stage": "Alias-Free Nyquist BLS Aperiodic Survivors", "count": 30},
            {"stage": "7-Gate Adversarial Critic Finalists", "count": 9},
            {"stage": "Undefeated GOLD Discoveries", "count": 6},
        ],
        "cd_benchmark": {
            "experiment_id": "8370713963654021121",
            "url": "https://labs.google.com/science/computational-discovery/run/8370713963654021121",
            "starter_opt": sh["starter_baseline_c1"]["opt"],
            "starter_holdout": sh["starter_baseline_c1"]["holdout"],
            "champion_opt": sh["champion_c674"]["opt"],
            "champion_holdout": sh["champion_c674"]["holdout"],
        },
        "stars": novel_records + refute_records + bench_records,
    }
    obs_path = DOCS_DATA / "eclipse_ice_v1.json"
    obs_path.write_text(json.dumps(obs, separators=(",", ":")), encoding="utf-8")

    for p in (b1_path, b2_path, obs_path):
        print(f"Wrote {p.relative_to(REPO)}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
