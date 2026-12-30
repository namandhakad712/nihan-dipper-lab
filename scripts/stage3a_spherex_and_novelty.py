#!/usr/bin/env python3
"""Stage 3A: SPHEREx DR1 0.75-5.0 um Spectrophotometry + Gate 6 Blend Cone + Gate 7 Novelty Audit
across all 30 surviving aperiodic ZTF + Gaia DR4 deep dippers.
"""
from __future__ import annotations

import concurrent.futures
import json
import socket
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(30)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.archive_vetting import (
    fetch_skydex_recursive_index,
    query_arxiv_and_zenodo,
    query_simbad_cone,
    query_vsx_cone,
)
from nihan_dipper_lab.gaia_client import query_gaia_cone
from nihan_dipper_lab.physics_dipper import analyze_spherex_dust_ice_pah, BAND_LAM_UM, mag_to_mjy
from nihan_dipper_lab.spherex_client import fetch_2mass_allwise_irsa, fetch_spherex_spectrum

CACHE_3A = REPO / "data/harvest_cache/stage3a"
CACHE_3A.mkdir(parents=True, exist_ok=True)


def query_vsx_cds_fallback(ra_deg: float, dec_deg: float, radius_arcsec: float = 8.0) -> Dict[str, Any]:
    """Query AAVSO VSX via CfA first, then CDS VizieR mirror if CfA fails."""
    res = query_vsx_cone(ra_deg, dec_deg, radius_arcsec=radius_arcsec)
    if res.get("status") == "ok":
        return res
    params = urllib.parse.urlencode(
        {
            "-source": "B/vsx/vsx",
            "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out.max": "5",
            "-out.form": "Tab-Separated-Values",
        }
    )
    try:
        req = urllib.request.Request(
            f"https://vizier.cds.unistra.fr/viz-bin/asu-tsv?{params}",
            headers={"User-Agent": "nihan-dipper-lab/0.2"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
        if len(lines) >= 3:
            headers = [h.strip() for h in lines[0].split("\t")]
            rows = [dict(zip(headers, [c.strip() for c in ln.split("\t")])) for ln in lines[2:] if len(ln.split("\t")) == len(headers)]
            return {"status": "ok_cds", "hit": len(rows) > 0, "matches": rows}
        return {"status": "ok_cds", "hit": False, "matches": []}
    except Exception as exc:
        return {"status": "unavailable", "hit": None, "matches": [], "error": str(exc)}


def audit_one_finalist(row: Dict[str, Any], skydex_paths: List[str]) -> Dict[str, Any]:
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])
    teff = float(row["teff"]) if np.isfinite(pd.to_numeric(row.get("teff"), errors="coerce")) else 4200.0
    cfile = CACHE_3A / f"{sid}.json"

    data = None
    if cfile.exists():
        try:
            data = json.loads(cfile.read_text(encoding="utf-8"))
        except Exception:
            data = None

    if data is None:
        # 1. 2MASS + AllWISE
        ir = fetch_2mass_allwise_irsa(ra, dec, radius_arcsec=4.0, timeout=20)
        # 2. SPHEREx DR1 spectrophotometry (up to ~38-48 frames across D1-D6, oversampling D4/D5 ice/PAH!)
        try:
            spx_df = fetch_spherex_spectrum(ra, dec, max_per_detector=5, dense_ice_pah=True, cutout_arcsec=30, timeout=25)
            spx_records = spx_df.to_dict(orient="records") if not spx_df.empty else []
            spx_status = "ok"
        except Exception as exc:
            spx_records = []
            spx_status = f"error:{exc}"
        # 3. Gate 6: Gaia 15" blend cone
        try:
            cone = query_gaia_cone(ra, dec, radius_arcsec=15.0, timeout=25)
            neighbors = []
            if not cone.empty:
                for _, nr in cone.iterrows():
                    nsid = int(nr["source_id"])
                    if nsid == sid:
                        continue
                    neighbors.append(
                        {
                            "source_id": nsid,
                            "sep_arcsec": float(nr["sep_arcsec"]),
                            "phot_g_mean_mag": float(nr["phot_g_mean_mag"]) if pd.notna(nr["phot_g_mean_mag"]) else None,
                        }
                    )
            cone_status = "ok"
        except Exception as exc:
            neighbors = []
            cone_status = f"error:{exc}"
        # 4. Gate 7: SIMBAD, VSX, arXiv/Zenodo
        simbad = query_simbad_cone(ra, dec, radius_arcsec=8.0)
        vsx = query_vsx_cds_fallback(ra, dec, radius_arcsec=8.0)
        lit = query_arxiv_and_zenodo(sid)

        data = {
            "source_id": sid,
            "ra": ra,
            "dec": dec,
            "ir": ir,
            "spherex_status": spx_status,
            "spherex": spx_records,
            "cone_status": cone_status,
            "neighbors_15arcsec": neighbors,
            "simbad": simbad,
            "vsx": vsx,
            "lit": lit,
        }
        try:
            cfile.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except Exception:
            pass

    # Compute SPHEREx + 2MASS/AllWISE/Gaia SED dust/ice/PAH fit
    lams, flxs, ferrs = [], [], []
    # Add Gaia G, BP, RP + 2MASS J, H, Ks + AllWISE W1, W2, W3 as anchor continuum
    g_mag = pd.to_numeric(row.get("phot_g_mean_mag"), errors="coerce")
    if np.isfinite(g_mag):
        f, fe = mag_to_mjy("G", float(g_mag), 0.03)
        lams.append(BAND_LAM_UM["G"]); flxs.append(f); ferrs.append(fe)
    bp_mag = pd.to_numeric(row.get("median_mag_bp"), errors="coerce")
    if np.isfinite(bp_mag):
        f, fe = mag_to_mjy("BP", float(bp_mag), 0.04)
        lams.append(BAND_LAM_UM["BP"]); flxs.append(f); ferrs.append(fe)
    rp_mag = pd.to_numeric(row.get("median_mag_rp"), errors="coerce")
    if np.isfinite(rp_mag):
        f, fe = mag_to_mjy("RP", float(rp_mag), 0.04)
        lams.append(BAND_LAM_UM["RP"]); flxs.append(f); ferrs.append(fe)

    ir = data.get("ir") or {}
    for b in ("J", "H", "Ks", "W1", "W2"):
        mv = ir.get(f"{b}_mag")
        ev = ir.get(f"{b}_err", 0.05)
        if mv is not None and np.isfinite(mv):
            f, fe = mag_to_mjy(b, float(mv), float(ev))
            lams.append(BAND_LAM_UM[b]); flxs.append(f); ferrs.append(fe)

    spx_pts = data.get("spherex") or []
    spx_valid = [p for p in spx_pts if p.get("flux_mjy") is not None and p["flux_mjy"] > 0 and p.get("flux_err_mjy", 0) > 0]
    for p in spx_valid:
        lams.append(float(p["lambda_um"]))
        flxs.append(float(p["flux_mjy"]))
        ferrs.append(float(p["flux_err_mjy"]))

    # Also evaluate SPHEREx-ONLY ice/PAH features (so 2MASS/WISE doesn't distort narrow features)
    sed_all = analyze_spherex_dust_ice_pah(
        np.asarray(lams), np.asarray(flxs), np.asarray(ferrs), teff_init_k=teff, xcal_frac_floor=0.08
    )
    if len(spx_valid) >= 8:
        sed_spx = analyze_spherex_dust_ice_pah(
            np.asarray([p["lambda_um"] for p in spx_valid]),
            np.asarray([p["flux_mjy"] for p in spx_valid]),
            np.asarray([p["flux_err_mjy"] for p in spx_valid]),
            teff_init_k=teff,
            xcal_frac_floor=0.06,
        )
    else:
        sed_spx = sed_all

    # Check blend contamination within 5" and 12" (SPHEREx PSF is ~6.2" FWHM)
    neighbors = data.get("neighbors_15arcsec") or []
    g_self = float(g_mag) if np.isfinite(g_mag) else 16.0
    bright_within_6 = [n for n in neighbors if n["sep_arcsec"] <= 6.5 and (n["phot_g_mean_mag"] or 99.0) <= g_self + 1.5]
    bright_within_12 = [n for n in neighbors if n["sep_arcsec"] <= 12.0 and (n["phot_g_mean_mag"] or 99.0) <= g_self + 0.5]
    nearest_sep = min((n["sep_arcsec"] for n in neighbors), default=99.0)

    # Skydex check
    sid_str = str(sid)
    skydex_hit = any(sid_str in p for p in skydex_paths)

    simbad = data.get("simbad") or {}
    vsx = data.get("vsx") or {}
    lit = data.get("lit") or {}
    vsx_type = ""
    vsx_name = ""
    if vsx.get("hit") and vsx.get("matches"):
        m0 = vsx["matches"][0]
        vsx_name = str(m0.get("Name", ""))
        vsx_type = str(m0.get("Type", ""))

    # IR colors
    j_m = ir.get("J_mag", np.nan)
    k_m = ir.get("Ks_mag", np.nan)
    w1_m = ir.get("W1_mag", np.nan)
    w2_m = ir.get("W2_mag", np.nan)
    w3_m = ir.get("W3_mag", np.nan)

    out = dict(row)
    out.update(
        {
            "J_mag": j_m,
            "Ks_mag": k_m,
            "W1_mag": w1_m,
            "W2_mag": w2_m,
            "W3_mag": w3_m,
            "w1_w2": float(w1_m - w2_m) if (np.isfinite(w1_m) and np.isfinite(w2_m)) else np.nan,
            "ks_w2": float(k_m - w2_m) if (np.isfinite(k_m) and np.isfinite(w2_m)) else np.nan,
            "w2_w3": float(w2_m - w3_m) if (np.isfinite(w2_m) and np.isfinite(w3_m)) else np.nan,
            "n_spx_pts": int(len(spx_valid)),
            "spx_max_edge_ratio": float(max((p.get("edge_excess_ratio", 0.0) for p in spx_valid), default=0.0)),
            "delta_bic_dust": float(sed_all["delta_bic_dust"]),
            "t_dust_k": float(sed_all["t_dust_k"]),
            "f_dust_3p5_ratio": float(sed_all["f_dust_3p5_ratio"]),
            "tau_305": float(sed_spx["tau_305"]),
            "z_305": float(sed_spx["z_305"]),
            "z_pah_329": float(sed_spx["z_pah_329"]),
            "tau_427": float(sed_spx["tau_427"]),
            "z_427": float(sed_spx["z_427"]),
            "teff_sed_k": float(sed_all["teff_fit_k"]),
            "n_neighbors_15": len(neighbors),
            "n_bright_blend_6p5": len(bright_within_6),
            "n_bright_blend_12": len(bright_within_12),
            "nearest_neighbor_arcsec": float(nearest_sep),
            "skydex_hit": bool(skydex_hit),
            "simbad_status": simbad.get("status", ""),
            "simbad_hit": simbad.get("hit"),
            "simbad_id": simbad.get("main_id", ""),
            "simbad_otype": simbad.get("otype", ""),
            "vsx_status": vsx.get("status", ""),
            "vsx_hit": vsx.get("hit"),
            "vsx_name": vsx_name,
            "vsx_type": vsx_type,
            "arxiv_hits": lit.get("arxiv", {}).get("n_hits"),
            "zenodo_hits": lit.get("zenodo", {}).get("n_hits"),
        }
    )
    return out


def main() -> None:
    df = pd.read_parquet(REPO / "data/allsky_stage2b_alias_free_dippers.parquet")
    surv = df[df["passes_alias_free_veto"]].copy().reset_index(drop=True)
    print(f"Stage 3A: Auditing all {len(surv)} surviving aperiodic ZTF+Gaia DR4 dippers...", flush=True)

    skydex = fetch_skydex_recursive_index(cache_path=CACHE_3A / "skydex_tree.json")
    print(f"Skydex recursive index: status={skydex['status']}, n_files={skydex['n_files']}", flush=True)
    skydex_paths = skydex.get("paths", [])

    rows = surv.to_dict(orient="records")
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(audit_one_finalist, r, skydex_paths) for r in rows]
        for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
            r = f.result()
            results.append(r)
            if i % 5 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] elapsed={time.time()-t0:.1f}s | last={r['source_id']} spx={r['n_spx_pts']} dBIC={r['delta_bic_dust']:.1f} z305={r['z_305']:.2f} zPAH={r['z_pah_329']:.2f} SIMBAD={r['simbad_otype'] or '-'} VSX={r['vsx_type'] or '-'}", flush=True)

    out_df = pd.DataFrame(results)
    # Sort by physical interest: non-CV/non-EB, SPHEREx dust/ice/PAH excess, clean blend, novelty
    out_df["is_cv_or_known_eb"] = (
        out_df["simbad_otype"].fillna("").str.contains("CV|Nova|EB|EB\\*|Ecl|Mira|LPV|RRLyr|AGN|QSO", case=False, regex=True)
        | out_df["vsx_type"].fillna("").str.contains("EA|EB|EW|NL|UG|AM|CV|M|SR|RCB|CW|RR", case=False, regex=True)
    )
    out_df["is_clean_isolated"] = (out_df["n_bright_blend_6p5"] == 0)
    out_df = out_df.sort_values(
        ["is_cv_or_known_eb", "is_clean_isolated", "delta_bic_dust", "ztf_depth_p98"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)

    out_path = REPO / "data/allsky_stage3a_spherex_novelty.parquet"
    out_df.to_parquet(out_path, index=False)

    cols = [
        "source_id", "b", "phot_g_mean_mag", "bp_rp", "abs_mag_g", "classifier_best_class_name",
        "ztf_depth_p98", "ztf_abbe", "longest_dip_d", "ztf_r_dip",
        "w1_w2", "ks_w2", "n_spx_pts", "delta_bic_dust", "t_dust_k",
        "tau_305", "z_305", "z_pah_329", "z_427",
        "n_bright_blend_6p5", "simbad_otype", "simbad_id", "vsx_type", "arxiv_hits", "skydex_hit",
    ]
    print(f"\n=== STAGE 3A COMPLETE ({len(out_df)} STARS) in {time.time()-t0:.1f}s ===")
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 260)
    print(out_df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
