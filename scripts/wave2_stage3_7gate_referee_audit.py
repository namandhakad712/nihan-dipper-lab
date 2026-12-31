#!/usr/bin/env python3
"""Wave 2 Stage 3: Full v1.1/v1.2 Referee-Hardened 7-Gate Audit on the 10 Clean Wave 2 Finalists.

Targets (8 Southern Sky dec < -30 + 2 uncatalogued Northern vari_unsupervised latent k-NN):
  1. 5540986034983495040 (SOUTH, SIMBAD empty, SkyMapper d2=1.36 + NEOWISE W1/W2 dmax=0.36/0.50)
  2. 5875610269978669952 (SOUTH, UNCLASS, bare '*', SM+NEOWISE+TESS quadruple-archive!)
  3. 6731268601100885888 (SOUTH, b=-17.4 CrA, SM+NEOWISE+TESS dmax=0.33 quadruple-archive!)
  4. 5534852134489437952 (SOUTH, SIMBAD LP? dwarf refutation + BRAN 103 RNe, M_G=6.39, W1-W2=+0.48)
  5. 5373130432359325696 (SOUTH, b=+10.7, UNCLASS, SIMBAD empty, SM+NEOWISE, dust-free W1-W2=-0.02)
  6. 5525357782860223232 (SOUTH, G=14.59, SM+NEOWISE W1/W2 dmax=0.25/0.27, W1-W2=+0.40)
  7. 5314246117188980224 (SOUTH, SIMBAD empty, abbe=0.112, SM d2=0.39 + NEOWISE, RUWE=2.53)
  8. 5543419872695742208 (SOUTH, M_G=8.51, RUWE=0.995, SM+NEOWISE W1-W2=+0.50)
  9. 245617089332320000  (LATENT k-NN, dec=+46.4, skew=+0.173, UNCLASS, SIMBAD empty, ZTF d2=0.28)
 10. 182290854565820928  (LATENT k-NN, dec=+34.7, skew=+1.244, SIMBAD empty, ZTF d2=0.25)
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import socket
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

socket.setdefaulttimeout(40)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from nihan_dipper_lab.gaia_client import tap_query
from nihan_dipper_lab.lightcurve_client import fetch_optical_cutout_jpeg, fetch_snad_ztf_lightcurve
from nihan_dipper_lab.physics_dipper import (
    BAND_LAM_UM,
    analyze_spherex_dust_ice_pah,
    audit_periodicity_alias_free,
    compute_chromatic_reddening_slope,
    mag_to_mjy,
)
from nihan_dipper_lab.spherex_client import (
    extract_forced_photometry_from_fits,
    fetch_2mass_allwise_irsa,
    query_spherex_sia,
    select_representative_frames,
)
from wave2_stage2b_deep_vetting import (
    ang_sep_arcsec,
    audit_20arcsec_blends,
    fetch_neowise_gator,
    sanitize_json,
)

OUT_DIR = REPO / "data_wave2" / "stage3"
PER_STAR = OUT_DIR / "per_star"
CUTOUTS = OUT_DIR / "cutouts"
for d in (OUT_DIR, PER_STAR, CUTOUTS):
    d.mkdir(parents=True, exist_ok=True)

STAGE3_IDS = [
    5540986034983495040,
    5875610269978669952,
    6731268601100885888,
    5534852134489437952,
    5373130432359325696,
    5525357782860223232,
    5314246117188980224,
    5543419872695742208,
    245617089332320000,
    182290854565820928,
]


def query_skymapper_control(ra: float, dec: float, radius_arcsec: float = 2.5) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT p.filter, i.date AS mjd, p.mag_psf, p.e_mag_psf, p.flags "
        "FROM dr4.photometry AS p JOIN dr4.images AS i ON p.image_id = i.image_id "
        f"WHERE 1=CONTAINS(POINT('ICRS', p.ra_img, p.decl_img), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f})) "
        "AND p.flags = 0 AND p.mag_psf IS NOT NULL"
    )
    url = "https://api.skymapper.nci.org.au/public/tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
        with urllib.request.urlopen(req, timeout=18) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(txt))
        if df.empty:
            return {"n": 0, "bands": {}}
        bands = {}
        for flt, g in df.groupby("filter"):
            mjd = pd.to_numeric(g["mjd"], errors="coerce").to_numpy(float)
            mag = pd.to_numeric(g["mag_psf"], errors="coerce").to_numpy(float)
            ok = np.isfinite(mjd) & np.isfinite(mag)
            if np.sum(ok) >= 3:
                bands[str(flt)] = {"mjd": mjd[ok].tolist(), "mag": mag[ok].tolist()}
        return {"n": int(len(df)), "bands": bands}
    except Exception:
        return {"n": 0, "bands": {}}


def measure_spherex_wcs_centroid(fits_bytes: bytes, ra_deg: float, dec_deg: float) -> Dict[str, Any]:
    """Measure peak & intensity-weighted centroid offset on SPHEREx D4 cutout to prove target alignment."""
    try:
        with fits.open(io.BytesIO(fits_bytes), memmap=False) as hdul:
            img = np.asarray(hdul["IMAGE"].data, dtype=np.float64)
            w = WCS(hdul["IMAGE"].header)
            px_t, py_t = [float(v) for v in w.world_to_pixel_values(ra_deg, dec_deg)]
            ny, nx = img.shape
            icx, icy = int(round(px_t)), int(round(py_t))
            # Inspect 3x3 box around target pixel (SPHEREx pixels are 6.15 arcsec)
            y0, y1 = max(0, icy - 1), min(ny, icy + 2)
            x0, x1 = max(0, icx - 1), min(nx, icx + 2)
            sub = np.copy(img[y0:y1, x0:x1])
            bkg = float(np.nanmedian(img))
            sub = np.where(np.isfinite(sub), np.maximum(sub - bkg, 0.0), 0.0)
            s = float(np.sum(sub))
            if s <= 0:
                return {"status": "no_positive_flux", "offset_arcsec": None}
            yy, xx = np.mgrid[y0:y1, x0:x1]
            cx = float(np.sum(xx * sub) / s)
            cy = float(np.sum(yy * sub) / s)
            ra_c, dec_c = [float(v) for v in w.pixel_to_world_values(cx, cy)]
            sep_c = ang_sep_arcsec(ra_deg, dec_deg, ra_c, dec_c)
            # Also check global brightest pixel in entire 30" cutout
            img_clean = np.where(np.isfinite(img), img - bkg, -1e9)
            py_max, px_max = np.unravel_index(int(np.argmax(img_clean)), img_clean.shape)
            ra_pk, dec_pk = [float(v) for v in w.pixel_to_world_values(float(px_max), float(py_max))]
            sep_pk = ang_sep_arcsec(ra_deg, dec_deg, ra_pk, dec_pk)
            center_to_max_ratio = float((img[icy, icx] - bkg) / max(float(img_clean[py_max, px_max]), 1e-9)) if (0 <= icy < ny and 0 <= icx < nx) else 0.0
            return {
                "status": "ok",
                "target_px": [round(px_t, 2), round(py_t, 2)],
                "centroid_px": [round(cx, 2), round(cy, 2)],
                "centroid_offset_arcsec": round(sep_c, 2),
                "brightest_pixel_offset_arcsec": round(sep_pk, 2),
                "center_to_brightest_ratio": round(center_to_max_ratio, 3),
                "peak_on_target": bool(sep_pk <= 5.0 or center_to_max_ratio >= 0.85),
            }
    except Exception as exc:
        return {"status": f"err:{exc}", "offset_arcsec": None}


def fetch_dense_spherex_with_wcs(sid: int, ra: float, dec: float) -> Dict[str, Any]:
    """Fetch dense SPHEREx DR1 (D1-D6, oversampled D4/D5) + save D4 FITS + WCS centroid audit."""
    try:
        sia = query_spherex_sia(ra, dec, timeout=25)
    except Exception as exc:
        return {"status": f"sia_err:{exc}", "n_exposures_total": 0, "points": [], "wcs_centroid": {}}
    if sia.empty:
        return {"status": "empty", "n_exposures_total": 0, "points": [], "wcs_centroid": {}}

    sel = select_representative_frames(sia, max_per_detector=10, dense_ice_pah=True)
    tasks = [
        (str(r["access_url"]), str(r.get("energy_bandpassname", r.get("instrument_name", ""))), ra, dec)
        for _, r in sel.iterrows()
    ]
    d4_bytes_holder: List[bytes] = []

    def _one(arg):
        url, bname, r_d, d_d = arg
        curl = f"{url}?center={r_d:.6f},{d_d:.6f}&size=30arcsec"
        for att in range(2):
            try:
                req = urllib.request.Request(curl, headers={"User-Agent": "nihan-dipper-lab/0.2"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    fb = resp.read()
                rec = extract_forced_photometry_from_fits(fb, r_d, d_d)
                if rec.get("valid"):
                    rec["band_name"] = bname
                    if (not d4_bytes_holder) and (2.8 <= rec["lambda_um"] <= 3.5):
                        d4_bytes_holder.append(fb)
                    return rec
                return None
            except Exception:
                time.sleep(0.8 * (att + 1))
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        pts = [x for x in ex.map(_one, tasks) if x is not None]
    pts.sort(key=lambda x: x["lambda_um"])
    wcs_check = {}
    if d4_bytes_holder:
        (CUTOUTS / f"{sid}_spherex_D4.fits").write_bytes(d4_bytes_holder[0])
        wcs_check = measure_spherex_wcs_centroid(d4_bytes_holder[0], ra, dec)
    return {
        "status": "ok",
        "n_exposures_total": int(len(sia)),
        "n_valid_pts": len(pts),
        "points": pts,
        "wcs_centroid": wcs_check,
    }


def fetch_15_matched_controls(
    sid: int, ra: float, dec: float, g_mag: float, bp_rp: float, is_south: bool, dip_mjds: List[float], need_spx_ism: bool
) -> Dict[str, Any]:
    """Gate 5: 15 matched Gaia DR4 nearby field stars (optical simultaneous-dip veto + SPHEREx ISM ice/PAH control)."""
    adql = (
        "SELECT TOP 25 source_id, ra, dec, phot_g_mean_mag, bp_rp, ruwe, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 60.0 AS sep_arcmin "
        "FROM gaiadr4.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, 0.35)) = 1 "
        f"AND source_id != {int(sid)} "
        f"AND phot_g_mean_mag BETWEEN {g_mag - 1.2:.2f} AND {g_mag + 1.2:.2f} "
        f"AND bp_rp BETWEEN {bp_rp - 0.9:.2f} AND {bp_rp + 0.9:.2f} "
        "AND ruwe < 1.35 "
        "ORDER BY sep_arcmin ASC"
    )
    try:
        cdf = tap_query(adql, timeout=30, max_retries=2)
    except Exception as exc:
        return {"status": f"gaia_err:{exc}", "n_controls": 0, "controls": []}
    if cdf.empty:
        return {"status": "empty", "n_controls": 0, "controls": []}
    cdf = cdf[pd.to_numeric(cdf["sep_arcmin"], errors="coerce") > 0.25].head(15).reset_index(drop=True)

    def _chk(row_d):
        c_sid = int(row_d["source_id"])
        c_ra, c_dec = float(row_d["ra"]), float(row_d["dec"])
        sep_am = float(row_d["sep_arcmin"])
        if is_south:
            sm = query_skymapper_control(c_ra, c_dec, radius_arcsec=2.5)
            # Pick band with max epochs
            best_b, best_n = None, 0
            for b, bd in sm["bands"].items():
                if len(bd["mjd"]) > best_n:
                    best_b, best_n = b, len(bd["mjd"])
            if best_b is None or best_n < 4:
                return {"source_id": c_sid, "ra": c_ra, "dec": c_dec, "sep_arcmin": sep_am, "n_ep": best_n, "p98_dm": None, "max_dm_in_dipwin": None}
            mjd = np.asarray(sm["bands"][best_b]["mjd"], dtype=float)
            mag = np.asarray(sm["bands"][best_b]["mag"], dtype=float)
        else:
            ztf = fetch_snad_ztf_lightcurve(c_ra, c_dec, radius_arcsec=2.5, timeout=15, max_retries=1)
            bands = ztf.get("bands", {}) or {}
            best_b = "zr" if int(bands.get("zr", {}).get("n_epochs", 0)) >= 20 else ("zg" if int(bands.get("zg", {}).get("n_epochs", 0)) >= 20 else None)
            if best_b is None:
                return {"source_id": c_sid, "ra": c_ra, "dec": c_dec, "sep_arcmin": sep_am, "n_ep": 0, "p98_dm": None, "max_dm_in_dipwin": None}
            mjd = np.asarray(bands[best_b]["mjd"], dtype=float)
            mag = np.asarray(bands[best_b]["mag"], dtype=float)

        m0 = float(np.median(mag))
        dm = mag - m0
        p98 = float(np.percentile(dm, 98.0))
        mad = float(1.4826 * np.median(np.abs(dm)))
        max_win = None
        if dip_mjds:
            near = np.min(np.abs(mjd[:, None] - np.asarray(dip_mjds)[None, :]), axis=1) <= 15.0
            if np.any(near):
                max_win = float(np.max(dm[near]))
        return {
            "source_id": c_sid, "ra": c_ra, "dec": c_dec, "sep_arcmin": round(sep_am, 3),
            "n_ep": int(len(mjd)), "mad": round(mad, 4), "p98_dm": round(p98, 4),
            "max_dm_in_dipwin": round(max_win, 4) if max_win is not None else None,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        ctrls = list(ex.map(_chk, cdf.to_dict(orient="records")))

    valid_c = [c for c in ctrls if c["n_ep"] >= (4 if is_south else 20)]
    win_c = [c for c in valid_c if c["max_dm_in_dipwin"] is not None]
    n_coinc = sum(1 for c in win_c if c["max_dm_in_dipwin"] >= 0.25)
    med_p98 = float(np.median([c["p98_dm"] for c in valid_c])) if valid_c else None
    med_win = float(np.median([c["max_dm_in_dipwin"] for c in win_c])) if win_c else None

    # SPHEREx foreground ISM ice/PAH control on 3 closest matched field stars
    spx_ism_ctrls = []
    if need_spx_ism and len(ctrls) >= 1:
        for cc in ctrls[:3]:
            try:
                sia_c = query_spherex_sia(cc["ra"], cc["dec"], timeout=20)
                sel_c = select_representative_frames(sia_c, max_per_detector=4, dense_ice_pah=True)
                if not sel_c.empty and "energy_bandpassname" in sel_c.columns:
                    d45 = sel_c[sel_c["energy_bandpassname"].str.contains("D4|D5", case=False, na=False)]
                    if not d45.empty:
                        sel_c = d45
                pts_c = []
                for _, sr in sel_c.head(14).iterrows():
                    curl = f"{sr['access_url']}?center={cc['ra']:.6f},{cc['dec']:.6f}&size=30arcsec"
                    try:
                        with urllib.request.urlopen(urllib.request.Request(curl, headers={"User-Agent": "nihan-dipper-lab/0.2"}), timeout=20) as rr:
                            rec = extract_forced_photometry_from_fits(rr.read(), cc["ra"], cc["dec"])
                        if rec.get("valid") and rec["flux_mjy"] > 0:
                            pts_c.append(rec)
                    except Exception:
                        pass
                if len(pts_c) >= 6:
                    sed_c = analyze_spherex_dust_ice_pah(
                        np.asarray([p["lambda_um"] for p in pts_c]),
                        np.asarray([p["flux_mjy"] for p in pts_c]),
                        np.asarray([p["flux_err_mjy"] for p in pts_c]),
                        teff_init_k=4500.0,
                        xcal_frac_floor=0.06,
                    )
                    spx_ism_ctrls.append({
                        "source_id": cc["source_id"],
                        "sep_arcmin": cc["sep_arcmin"],
                        "n_pts": len(pts_c),
                        "z_305": round(float(sed_c["z_305"]), 2),
                        "tau_305": round(float(sed_c["tau_305"]), 4),
                        "z_pah_329": round(float(sed_c["z_pah_329"]), 2),
                        "z_427": round(float(sed_c["z_427"]), 2),
                    })
            except Exception:
                pass

    return {
        "status": "ok",
        "archive": "SkyMapper_DR4" if is_south else "ZTF_DR23",
        "n_queried": len(ctrls),
        "n_valid_lc": len(valid_c),
        "n_with_dip_overlap": len(win_c),
        "n_coincident_dips": int(n_coinc),
        "median_control_p98_dm": round(med_p98, 4) if med_p98 is not None else None,
        "median_control_dipwin_dm": round(med_win, 4) if med_win is not None else None,
        "controls": ctrls,
        "spherex_ism_controls": spx_ism_ctrls,
    }


def simbad_10arcsec(ra: float, dec: float) -> List[Any]:
    adql = (
        f"SELECT main_id, otype, ra, dec, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600 AS sep "
        f"FROM basic WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {10.0/3600.0:.6f})) = 1 "
        f"ORDER BY sep ASC"
    )
    url = "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
        with urllib.request.urlopen(req, timeout=15) as r:
            j = json.loads(r.read().decode("utf-8"))
        return j.get("data", [])
    except Exception:
        return []


def run_one_finalist(sid: int, df1_row: Dict[str, Any], df2_row: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.time()
    pfile = PER_STAR / f"{sid}.json"
    if pfile.exists():
        cached = json.loads(pfile.read_text(encoding="utf-8"))
        # Backfill controls_15 if Gaia TAP timed out earlier
        if cached.get("controls_15", {}).get("status") != "ok":
            ra, dec = float(cached["ra"]), float(cached["dec"])
            gmag, bp_rp = float(cached["phot_g_mean_mag"]), float(cached["bp_rp"])
            is_south = dec < -25.0
            sed = cached.get("spherex", {}).get("sed_ccm89", {})
            need_ism = bool(abs(sed.get("z_305", 0) or 0) >= 1.8 or abs(sed.get("z_pah_329", 0) or 0) >= 1.8 or abs(sed.get("z_427", 0) or 0) >= 1.8)
            cached["controls_15"] = fetch_15_matched_controls(sid, ra, dec, gmag, bp_rp, is_south, cached.get("dip_mjds", []), need_ism)
            pfile.write_text(json.dumps(sanitize_json(cached), indent=2, allow_nan=False), encoding="utf-8")
            print(f"  [{sid}] (backfilled controls in {time.time()-t0:.1f}s) CTRL={cached['controls_15'].get('n_coincident_dips')}/{cached['controls_15'].get('n_with_dip_overlap')} (valid={cached['controls_15'].get('n_valid_lc')}) ISM={len(cached['controls_15'].get('spherex_ism_controls',[]))}", flush=True)
        else:
            print(f"  [{sid}] (cached OK)", flush=True)
        return cached
    ra = float(df1_row["ra"])
    dec = float(df1_row["dec"])
    gmag = float(df1_row["phot_g_mean_mag"])
    bp_rp = float(df1_row["bp_rp"]) if pd.notna(df1_row["bp_rp"]) else 1.5
    teff_gaia = float(df1_row["teff"]) if pd.notna(df1_row.get("teff")) else None
    is_south = dec < -25.0

    # Load or build Stage 2B cache (for the 2 newly promoted latent-space candidates)
    c2b_path = REPO / "data_wave2" / "cache_stage2b" / f"{sid}.json"
    if c2b_path.exists():
        c2b = json.loads(c2b_path.read_text(encoding="utf-8"))
    else:
        nw = fetch_neowise_gator(ra, dec, radius_arcsec=4.0)
        blends = audit_20arcsec_blends(sid, ra, dec, gmag)
        c2b = {
            "source_id": sid, "ra": ra, "dec": dec,
            "neowise_gator": nw,
            "blends_20arcsec": blends,
            "tess_mast": {"status": "north_ztf_covered", "n_epochs": 0},
            "gaia_ep": {"status": "global_esa_timeout", "n_epochs_g": 0},
        }
        c2b_path.write_text(json.dumps(sanitize_json(c2b), allow_nan=False), encoding="utf-8")

    lc_cache = json.loads((REPO / "data_wave2" / "cache_lc" / f"{sid}.json").read_text(encoding="utf-8"))

    # Find deepest optical dip MJDs (for simultaneous-dip control check + chromatic slope)
    dip_mjds: List[float] = []
    chrom_red: Dict[str, Any] = {}
    opt_per: Dict[str, Any] = {}

    if is_south:
        sm = lc_cache.get("skymapper", {})
        bands = sm.get("bands", {}) or {}
        # Pick best band (most epochs) or deepest dip band
        best_b = str(df2_row.get("best_band", ""))
        if best_b not in bands and bands:
            best_b = max(bands.keys(), key=lambda k: len(bands[k].get("mjd", [])))
        if best_b in bands:
            mjd = np.asarray(bands[best_b]["mjd"], dtype=float)
            mag = np.asarray(bands[best_b]["mag"], dtype=float)
            m0 = float(np.median(mag[mag <= np.percentile(mag, 70)])) if len(mag) >= 4 else float(np.median(mag))
            dm = mag - m0
            order = np.argsort(dm)[::-1]
            dip_mjds = [float(mjd[i]) for i in order[:3] if dm[i] >= 0.20]
        # Chromatic reddening between SkyMapper g & i (or r & i) if simultaneous epochs exist
        for b1, b2 in (("g", "i"), ("g", "z"), ("r", "i"), ("r", "z")):
            if b1 in bands and b2 in bands and len(bands[b1]["mjd"]) >= 3 and len(bands[b2]["mjd"]) >= 3:
                try:
                    cr = compute_chromatic_reddening_slope(
                        np.asarray(bands[b1]["mjd"], dtype=float), np.asarray(bands[b1]["mag"], dtype=float),
                        np.asarray(bands[b2]["mjd"], dtype=float), np.asarray(bands[b2]["mag"], dtype=float),
                        max_dt_days=0.5,
                    )
                    if cr.get("n_matched", 0) >= 3 and np.isfinite(cr.get("slope_a_over_b", np.nan)):
                        cr["pair"] = f"SM_{b1}_vs_{b2}"
                        chrom_red = cr
                        break
                except Exception:
                    pass
    else:
        ztf = lc_cache.get("ztf", {})
        bands = ztf.get("bands", {}) or {}
        if "zr" in bands and len(bands["zr"]["mjd"]) >= 25:
            mjd = np.asarray(bands["zr"]["mjd"], dtype=float)
            mag = np.asarray(bands["zr"]["mag"], dtype=float)
            err = np.asarray(bands["zr"]["mag_err"], dtype=float)
            m0 = float(np.median(mag[mag <= np.percentile(mag, 70)]))
            dm = mag - m0
            order = np.argsort(dm)[::-1]
            dip_mjds = [float(mjd[i]) for i in order[:3] if dm[i] >= 0.20]
            opt_per = audit_periodicity_alias_free(mjd, mag, err, n_freq=20000)
        if "zg" in bands and "zr" in bands:
            try:
                cr = compute_chromatic_reddening_slope(
                    np.asarray(bands["zg"]["mjd"], dtype=float), np.asarray(bands["zg"]["mag"], dtype=float),
                    np.asarray(bands["zr"]["mjd"], dtype=float), np.asarray(bands["zr"]["mag"], dtype=float),
                    max_dt_days=0.5,
                )
                cr["pair"] = "ZTF_zg_vs_zr"
                chrom_red = cr
            except Exception:
                pass

    # NEOWISE-R periodicity & long-period check
    nw = c2b.get("neowise_gator", {})
    nw_per = {}
    if nw.get("status") == "ok" and len(nw.get("w1", {}).get("mjd", [])) >= 12:
        try:
            nw_per = audit_periodicity_alias_free(
                np.asarray(nw["w1"]["mjd"], dtype=float),
                np.asarray(nw["w1"]["mag"], dtype=float),
                np.asarray(nw["w1"]["err"], dtype=float),
                n_freq=8000,
            )
        except Exception:
            pass

    # Gate 4: Dense SPHEREx DR1 + AllWISE W3/W4 + CCM89 A_V + Gaia T_eff prior SED fit
    spx = fetch_dense_spherex_with_wcs(sid, ra, dec)
    irsa_cat = fetch_2mass_allwise_irsa(ra, dec, radius_arcsec=4.0, timeout=20)

    # Assemble combined SED: SPHEREx DR1 (0.75-5.0 um) + 2MASS (J,H,Ks) + AllWISE (W1,W2)
    # Note: Keep W3/W4 as separate long-wavelength anchors for warm/cool dust diagnosis,
    # and run SPHEREx-only + SPHEREx+2MASS+W1/W2 fits with CCM89 A_V and Gaia T_eff prior!
    lam_list, flx_list, err_list = [], [], []
    for p in spx.get("points", []):
        if p.get("flux_mjy", 0) > 0 and p.get("flux_err_mjy", 0) > 0:
            lam_list.append(float(p["lambda_um"]))
            flx_list.append(float(p["flux_mjy"]))
            err_list.append(float(p["flux_err_mjy"]))
    n_spx_pos = len(lam_list)

    # Add Gaia G (0.623 um) + 2MASS J, H, Ks + AllWISE W1, W2 (all converted via mag_to_mjy)
    # Wait: include 2MASS J/H/Ks + AllWISE W1/W2 alongside SPHEREx for continuum anchor, matching Wave 1 v1.1!
    for bname in ("J", "H", "Ks", "W1", "W2"):
        mk = f"{bname}_mag"
        ek = f"{bname}_err"
        if mk in irsa_cat and np.isfinite(irsa_cat[mk]):
            f_m, f_e = mag_to_mjy(bname, irsa_cat[mk], irsa_cat.get(ek, 0.05))
            if f_m > 0 and np.isfinite(f_m):
                lam_list.append(BAND_LAM_UM[bname])
                flx_list.append(f_m)
                err_list.append(f_e)

    teff_init = float(teff_gaia) if (teff_gaia is not None and 2800 <= teff_gaia <= 9000) else 4500.0
    # Primary v1.1/v1.2 fit: CCM89 A_V in [0, 8.0] + Gaia T_eff prior (if available)
    sed_ccm89 = analyze_spherex_dust_ice_pah(
        np.asarray(lam_list, dtype=float),
        np.asarray(flx_list, dtype=float),
        np.asarray(err_list, dtype=float),
        teff_init_k=teff_init,
        xcal_frac_floor=0.06,
        av_max=8.0,
        teff_prior_k=teff_gaia,
        teff_prior_sigma_k=400.0,
        t_dust_max_k=1800.0,
    )
    # Unreddened comparison baseline (av_max = 0)
    sed_noav = analyze_spherex_dust_ice_pah(
        np.asarray(lam_list, dtype=float),
        np.asarray(flx_list, dtype=float),
        np.asarray(err_list, dtype=float),
        teff_init_k=teff_init,
        xcal_frac_floor=0.06,
        av_max=0.0,
        teff_prior_k=teff_gaia,
        teff_prior_sigma_k=400.0,
        t_dust_max_k=1800.0,
    )

    # Check if SPHEREx ISM foreground control is triggered (any ice/PAH/CO2 |Z| >= 1.8)
    need_ism = bool(
        abs(sed_ccm89.get("z_305", 0.0)) >= 1.8
        or abs(sed_ccm89.get("z_pah_329", 0.0)) >= 1.8
        or abs(sed_ccm89.get("z_427", 0.0)) >= 1.8
    )

    # Gate 5: 15 matched field-star controls (+ SPHEREx ISM controls if triggered)
    controls = fetch_15_matched_controls(sid, ra, dec, gmag, bp_rp, is_south, dip_mjds, need_ism)

    # Gate 6: Optical 36" cutout (DESI Legacy DR10 / DSS2 Red)
    opt_cut = fetch_optical_cutout_jpeg(ra, dec, size_arcsec=36.0, timeout=25)
    cutout_saved = None
    if opt_cut.get("status") == "ok" and opt_cut.get("jpeg_bytes"):
        cpath = CUTOUTS / f"{sid}_opt.jpg"
        cpath.write_bytes(opt_cut["jpeg_bytes"])
        cutout_saved = {"file": cpath.name, "survey": opt_cut.get("survey"), "bytes": len(opt_cut["jpeg_bytes"])}

    # Gate 7: SIMBAD 10" + AllWISE W3/W4 excess
    sim10 = simbad_10arcsec(ra, dec)
    w1_w3 = (irsa_cat["W1_mag"] - irsa_cat["W3_mag"]) if ("W1_mag" in irsa_cat and "W3_mag" in irsa_cat) else None
    w1_w4 = (irsa_cat["W1_mag"] - irsa_cat["W4_mag"]) if ("W1_mag" in irsa_cat and "W4_mag" in irsa_cat) else None

    result = {
        "source_id": sid,
        "ra": ra,
        "dec": dec,
        "l": float(df1_row["l"]),
        "b": float(df1_row["b"]),
        "phot_g_mean_mag": gmag,
        "abs_mag_g": float(df1_row["abs_mag_g"]),
        "bp_rp": bp_rp,
        "parallax": float(df1_row["parallax"]),
        "parallax_over_error": float(df1_row["parallax_over_error"]),
        "ruwe": float(df1_row["ruwe"]) if pd.notna(df1_row["ruwe"]) else None,
        "teff_gaia": teff_gaia,
        "range_mag_g_fov": float(df1_row["range_mag_g_fov"]),
        "skewness_mag_g_fov": float(df1_row["skewness_mag_g_fov"]),
        "abbe_mag_g_fov": float(df1_row["abbe_mag_g_fov"]),
        "gaia_cls": str(df1_row.get("classifier_best_class_name")),
        "discovery_channel": str(df1_row.get("discovery_channel")),
        "latent_knn": bool(df2_row.get("latent_knn")),
        "latent_anchor": str(df1_row.get("latent_nearest_anchor")),
        "latent_d18_euclid": float(df1_row["latent_d18_euclid"]) if pd.notna(df1_row.get("latent_d18_euclid")) else None,
        "prior_art_hit_full": bool(df1_row.get("prior_art_hit_full")),
        "simbad_10arcsec": sim10,
        "dip_mjds": dip_mjds,
        "chromatic_reddening": chrom_red,
        "optical_periodicity": opt_per,
        "neowise_periodicity": nw_per,
        "neowise_summary": {k: v for k, v in nw.items() if k not in ("w1", "w2")},
        "tess_summary": {k: v for k, v in c2b.get("tess_mast", {}).items() if k not in ("mjd", "dmag")},
        "blends_20arcsec_summary": {
            k: v for k, v in c2b.get("blends_20arcsec", {}).items()
            if k not in ("gaia_neighbors", "tmass_20arcsec", "catwise_20arcsec")
        },
        "irsa_2mass_allwise": irsa_cat,
        "allwise_w1_w3": round(w1_w3, 3) if w1_w3 is not None else None,
        "allwise_w1_w4": round(w1_w4, 3) if w1_w4 is not None else None,
        "spherex": {
            "status": spx.get("status"),
            "n_exposures_total": spx.get("n_exposures_total"),
            "n_valid_pts": n_spx_pos,
            "wcs_centroid": spx.get("wcs_centroid"),
            "sed_ccm89": sed_ccm89,
            "sed_noav": sed_noav,
            "points": spx.get("points", []),
        },
        "controls_15": controls,
        "optical_cutout": cutout_saved,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (PER_STAR / f"{sid}.json").write_text(json.dumps(sanitize_json(result), indent=2, allow_nan=False), encoding="utf-8")
    print(
        f"  [{sid}] ({result['elapsed_s']}s) SPX={n_spx_pos}pts "
        f"dBIC_ccm89={sed_ccm89['delta_bic_dust']:+.1f}(Td={sed_ccm89['t_dust_k']:.0f}K,Av={sed_ccm89['av_fit_h1']:.2f}) "
        f"Z305={sed_ccm89['z_305']:+.2f} Zpah={sed_ccm89['z_pah_329']:+.2f} Z427={sed_ccm89['z_427']:+.2f} "
        f"WCS_off={spx.get('wcs_centroid',{}).get('centroid_offset_arcsec')}\" pk_ok={spx.get('wcs_centroid',{}).get('peak_on_target')} "
        f"W1-W3={result['allwise_w1_w3']} IR_contam={c2b['blends_20arcsec']['is_ir_contaminated_15arcsec']} "
        f"CTRL={controls.get('n_coincident_dips')}/{controls.get('n_with_dip_overlap')} (valid={controls.get('n_valid_lc')}) "
        f"ISM_ctrl={len(controls.get('spherex_ism_controls',[]))}",
        flush=True,
    )
    return result


def main() -> None:
    print("=== WAVE 2 STAGE 3: FULL v1.1/v1.2 7-GATE REFEREE AUDIT ON 10 CLEAN FINALISTS ===", flush=True)
    df1 = pd.read_parquet(REPO / "data_wave2" / "wave2_stage1_pool_deduped.parquet")
    df2 = pd.read_parquet(REPO / "data_wave2" / "wave2_stage2_optical_all80.parquet")

    # Run 2 finalists concurrently so IRSA SPHEREx + Gaia + SkyMapper stay fast and reliable
    def _task(sid: int) -> Dict[str, Any]:
        r1 = df1[df1["source_id"] == sid].iloc[0].to_dict()
        r2 = df2[df2["source_id"] == sid].iloc[0].to_dict()
        return run_one_finalist(sid, r1, r2)

    t_all = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_task, sid) for sid in STAGE3_IDS]
        for fut in futs:
            results.append(fut.result())

    # Write compact master audit summary (without huge point arrays) + full JSON
    (OUT_DIR / "wave2_stage3_7gate_audit_full.json").write_text(
        json.dumps(sanitize_json(results), indent=2, allow_nan=False), encoding="utf-8"
    )
    compact = []
    for r in results:
        c = dict(r)
        c["spherex"] = {k: v for k, v in r["spherex"].items() if k != "points"}
        compact.append(c)
    (OUT_DIR / "wave2_stage3_7gate_audit_summary.json").write_text(
        json.dumps(sanitize_json(compact), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\n=== WAVE 2 STAGE 3 COMPLETE ({time.time()-t_all:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
