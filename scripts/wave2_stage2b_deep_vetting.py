#!/usr/bin/env python3
"""Wave 2 Stage 2B: Deep Multi-Archive Confirmation & 20" Optical/IR Blend Pre-Gate
on the 21 Shortlisted Wave 2 Finalists (16 Southern + 5 Neural Latent-Space k-NN).

Performs:
  1. IRSA Gator NEOWISE-R W1/W2 (10-yr mid-IR light curves, visit-binned)
  2. MAST TESS QLP/SPOC light-curve retrieval & dip verification (Southern bright stars)
  3. 15" Gaia DR4 optical blend cone + 20" 2MASS + 20" CatWISE2020 PSF deblending audit
     (immediately flags/kills any 9" red-giant IR blend before SPHEREx!)
  4. Detailed multi-band ZTF (zg/zr/zi) & SkyMapper DR4 reddening + alias-free BLS +
     long-period recurrence analysis (180-2500 d)
  5. Gentle ESA Gaia DR4 DataLink check (skips cleanly if DataLink has global timeout).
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from astropy.io import fits

socket.setdefaulttimeout(35)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.gaia_client import fetch_epoch_photometry, query_gaia_cone
from nihan_dipper_lab.physics_dipper import (
    audit_periodicity_alias_free,
    compute_chromatic_reddening_slope,
    segment_rare_deep_dip,
)

OUT_DIR = REPO / "data_wave2"
CACHE_LC = OUT_DIR / "cache_lc"
CACHE_2B = OUT_DIR / "cache_stage2b"
CACHE_2B.mkdir(parents=True, exist_ok=True)

SHORTLIST_IDS = [
    # Channel A: Southern Sky (dec < -30) optically confirmed in SkyMapper DR4
    5540986034983495040,  # dec=-38.38, M_G=5.59, abbe=0.098, SM d2=1.36/1.38 (5 faint)
    6731268601100885888,  # dec=-36.62, b=-17.38, G=13.00, M_G=7.04, SM d2=0.59/0.64
    5875610269978669952,  # dec=-61.03, G=13.50, M_G=3.78, UNCLASS, SM d2=0.38/0.45 (3 faint)
    5314246117188980224,  # dec=-48.25, M_G=6.05, abbe=0.112, SM d2=0.39/0.42
    5875037802335744768,  # dec=-62.66, M_G=7.39, SM d2=0.33/0.55
    5290282162482108928,  # dec=-60.22, b=-13.44, G=14.81, M_G=4.75, UNCLASS, SM d2=0.29/0.32
    5373130432359325696,  # dec=-49.75, b=+10.73, M_G=4.03, UNCLASS, SM d2=0.31/0.38
    5534852134489437952,  # dec=-39.17, M_G=6.39, SIMBAD LP? dwarf refutation, SM d2=0.28/0.34
    5905416930633454848,  # dec=-49.19, b=+10.04, M_G=4.12, UNCLASS, SM d2=0.26/0.33
    5966505659232941952,  # dec=-41.91, range=3.61 mag, SM dmax=1.54
    5543419872695742208,  # dec=-34.90, M_G=8.51, SM dmax=0.85
    5192146214216050560,  # dec=-83.38, b=-21.82, UNCLASS, SM dmax=0.47
    4056935402389532672,  # dec=-30.28, M_G=4.01, Gaia LPV dwarf refutation, SM dmax=1.66
    5525357782860223232,  # dec=-41.57, G=14.59, M_G=4.58, SM n=15 d2=0.28/0.37
    # High-priority Southern stars (TESS/NEOWISE confirmation check)
    6503812733737658112,  # dec=-58.05, b=-52.64 HALO!, skew=+10.05, UNCLASS
    6060739543795226624,  # dec=-58.57, G=13.04 bright!, M_G=4.78, skew=+5.63, UNCLASS
    # Channel B: Gaia DR4 18-D neural latent-space k-NN (missed by skewness cuts, ZTF confirmed)
    156162674425653248,   # G=13.11, M_G=7.12, skew=-0.043!, ZTF 824 ep, d2=1.31 (85 faint)
    3326686572888883072,  # G=14.31, M_G=4.95, ZTF 926 ep, d2=1.08/1.18 (173 faint)
    120953327097736064,   # G=12.78, M_G=5.71, skew=0.667, ZTF 1050 ep, d2=0.61/0.78 (43 faint)
    152226491513195648,   # G=12.39, M_G=6.81, skew=0.154, ZTF 490 ep, d2=0.77/0.82
    121406738205233152,   # G=14.51, M_G=7.17, skew=1.077, ZTF 71 ep, d2=0.55/1.12
]


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if (not np.isfinite(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return obj


def ang_sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = np.deg2rad([ra1, dec1, ra2, dec2])
    a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return float(np.rad2deg(2 * np.arcsin(min(1.0, np.sqrt(a)))) * 3600.0)


def fetch_neowise_gator(ra: float, dec: float, radius_arcsec: float = 4.0) -> Dict[str, Any]:
    """Fast IRSA Gator cone search on neowiser_p1bs_psd (spatial index, IPAC ASCII)."""
    params = urllib.parse.urlencode(
        {
            "catalog": "neowiser_p1bs_psd",
            "spatial": "cone",
            "objstr": f"{ra:.6f} {dec:+.6f}",
            "radius": f"{radius_arcsec:.1f}",
            "radunits": "arcsec",
            "outfmt": "1",
            "selcols": "mjd,w1mpro,w1sigmpro,w2mpro,w2sigmpro,qual_frame,qi_fact,saa_sep,moon_masked",
        }
    )
    url = f"https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query?{params}"
    for att in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            data_lines = []
            cols = None
            for ln in txt.splitlines():
                s = ln.strip()
                if not s or s.startswith("\\"):
                    continue
                if s.startswith("|"):
                    if cols is None:
                        cols = [c.strip() for c in s.strip("|").split("|")]
                    continue
                data_lines.append(s)
            if not cols or not data_lines:
                return {"status": "ok", "n_raw": 0, "n_w1_visits": 0, "w1_w2_med": None, "w1": {}, "w2": {}}
            rows = []
            for ln in data_lines:
                parts = ln.split()
                if len(parts) >= len(cols):
                    rows.append(parts[: len(cols)])
            df = pd.DataFrame(rows, columns=cols)
            for c in ("mjd", "w1mpro", "w1sigmpro", "w2mpro", "w2sigmpro", "qual_frame", "qi_fact", "saa_sep"):
                if c in df.columns:
                    df[c] = pd.to_numeric(df[c], errors="coerce")
            good = (
                df["mjd"].notna()
                & (df["qual_frame"].fillna(0) > 0)
                & (df["qi_fact"].fillna(0) > 0)
                & (df["saa_sep"].fillna(0) >= 5)
            )
            if "moon_masked" in df.columns:
                good = good & (~df["moon_masked"].astype(str).str.contains("1"))
            df = df[good].sort_values("mjd")

            def _bin_vis(mjd_a: np.ndarray, mag_a: np.ndarray) -> Dict[str, Any]:
                ok = np.isfinite(mjd_a) & np.isfinite(mag_a) & (mag_a > 4.0) & (mag_a < 18.5)
                mjd_a, mag_a = mjd_a[ok], mag_a[ok]
                if len(mjd_a) == 0:
                    return {"mjd": [], "mag": [], "err": [], "n_raw": 0}
                order = np.argsort(mjd_a)
                mjd_a, mag_a = mjd_a[order], mag_a[order]
                vm, vg, ve = [], [], []
                cur = [0]
                for i in range(1, len(mjd_a)):
                    if mjd_a[i] - mjd_a[cur[-1]] <= 35.0:
                        cur.append(i)
                    else:
                        if len(cur) >= 3:
                            med = float(np.median(mag_a[cur]))
                            mad = 1.4826 * float(np.median(np.abs(mag_a[cur] - med)))
                            vm.append(float(np.median(mjd_a[cur])))
                            vg.append(med)
                            ve.append(float(max(0.015, mad / np.sqrt(len(cur)))))
                        cur = [i]
                if len(cur) >= 3:
                    med = float(np.median(mag_a[cur]))
                    mad = 1.4826 * float(np.median(np.abs(mag_a[cur] - med)))
                    vm.append(float(np.median(mjd_a[cur])))
                    vg.append(med)
                    ve.append(float(max(0.015, mad / np.sqrt(len(cur)))))
                return {"mjd": vm, "mag": vg, "err": ve, "n_raw": int(len(mjd_a))}

            w1 = _bin_vis(df["mjd"].to_numpy(float), df["w1mpro"].to_numpy(float))
            w2 = _bin_vis(df["mjd"].to_numpy(float), df["w2mpro"].to_numpy(float))
            ok12 = df["w1mpro"].notna() & df["w2mpro"].notna()
            w1w2 = float(np.median(df.loc[ok12, "w1mpro"] - df.loc[ok12, "w2mpro"])) if ok12.any() else None
            w1_med = float(np.median(w1["mag"])) if w1["mag"] else None
            w2_med = float(np.median(w2["mag"])) if w2["mag"] else None

            def _dim_stats(d: Dict[str, Any]) -> Tuple[float, float, float]:
                if len(d["mag"]) < 5:
                    return 0.0, 0.0, 0.0
                m = np.asarray(d["mag"], dtype=float)
                m0 = float(np.median(m[m <= np.percentile(m, 70)]))
                dm = np.sort(m - m0)
                return float(dm[-1]), float(dm[-2]), float(np.max(m0 - m))

            w1_dmax, w1_d2, w1_br = _dim_stats(w1)
            w2_dmax, w2_d2, w2_br = _dim_stats(w2)
            return {
                "status": "ok",
                "n_raw": int(len(df)),
                "n_w1_visits": len(w1["mjd"]),
                "n_w2_visits": len(w2["mjd"]),
                "w1_med": w1_med,
                "w2_med": w2_med,
                "w1_w2_med": w1w2,
                "w1_dmax": w1_dmax,
                "w1_d2": w1_d2,
                "w1_max_bright": w1_br,
                "w2_dmax": w2_dmax,
                "w2_d2": w2_d2,
                "w1": w1,
                "w2": w2,
            }
        except Exception:
            time.sleep(1.5 * (att + 1))
    return {"status": "unavailable", "n_raw": 0, "n_w1_visits": 0, "w1_w2_med": None, "w1": {}, "w2": {}}


def fetch_irsa_cone(table: str, cols: str, ra: float, dec: float, radius_arcsec: float = 20.0) -> List[Dict[str, Any]]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        f"SELECT {cols} FROM {table} "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f})) = 1"
    )
    q = urllib.parse.urlencode({"QUERY": adql, "FORMAT": "csv"})
    url = f"https://irsa.ipac.caltech.edu/TAP/sync?{q}"
    for att in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=25) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            df = pd.read_csv(io.StringIO(txt))
            if df.empty:
                return []
            out = []
            for _, rw in df.iterrows():
                d = {k: (None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.number)) else str(v))) for k, v in rw.items()}
                if d.get("ra") is not None and d.get("dec") is not None:
                    d["sep_arcsec"] = round(ang_sep_arcsec(ra, dec, float(d["ra"]), float(d["dec"])), 3)
                out.append(d)
            out.sort(key=lambda x: x.get("sep_arcsec", 999.0))
            return out
        except Exception:
            time.sleep(1.0 * (att + 1))
    return []


def fetch_tess_lc_mast(ra: float, dec: float, max_sectors: int = 3) -> Dict[str, Any]:
    """Query MAST CAOM for TESS QLP/SPOC light-curve FITS and download up to max_sectors."""
    try:
        payload = {
            "service": "Mast.Caom.Filtered.Position",
            "format": "json",
            "params": {
                "columns": "obs_collection,obs_id,dataproduct_type,provenance_name,dataURL,t_min,t_max,distance",
                "filters": [
                    {"paramName": "obs_collection", "values": ["TESS", "HLSP"]},
                    {"paramName": "dataproduct_type", "values": ["timeseries"]},
                    {"paramName": "provenance_name", "values": ["SPOC", "QLP", "TESS-SPOC"]},
                ],
                "position": f"{ra:.6f}, {dec:.6f}, 0.004",
            },
        }
        data = urllib.parse.urlencode({"request": json.dumps(payload)}).encode("utf-8")
        req = urllib.request.Request("https://mast.stsci.edu/api/v0/invoke", data=data, headers={"User-Agent": "nihan-dipper-lab/0.2"})
        with urllib.request.urlopen(req, timeout=20) as r:
            j = json.loads(r.read().decode("utf-8"))
        rows = j.get("data", [])
        if not rows:
            return {"status": "ok", "n_products": 0, "n_sectors_loaded": 0, "n_epochs": 0}
        # Prefer SPOC / QLP FITS light curves closest to target
        rows.sort(key=lambda x: (0 if x.get("provenance_name") == "SPOC" else 1, float(x.get("distance", 99.0))))
        mjd_all, mag_all = [], []
        loaded = 0
        provs = []
        for rw in rows:
            if loaded >= max_sectors:
                break
            durl = str(rw.get("dataURL", ""))
            if not durl or not durl.lower().endswith(".fits"):
                continue
            dl = f"https://mast.stsci.edu/api/v0.1/Download/file?uri={urllib.parse.quote(durl, safe='')}"
            try:
                dreq = urllib.request.Request(dl, headers={"User-Agent": "nihan-dipper-lab/0.2"})
                with urllib.request.urlopen(dreq, timeout=25) as dr:
                    fb = dr.read()
                with fits.open(io.BytesIO(fb)) as hdul:
                    if len(hdul) < 2 or hdul[1].data is None:
                        continue
                    tab = hdul[1].data
                    cnames = [c.upper() for c in tab.columns.names]
                    tcol = "TIME" if "TIME" in cnames else None
                    fcol = None
                    for cand in ("PDCSAP_FLUX", "KSPSAP_FLUX", "SAP_FLUX"):
                        if cand in cnames:
                            fcol = cand
                            break
                    if not tcol or not fcol:
                        continue
                    t = np.asarray(tab[tcol], dtype=float)
                    f = np.asarray(tab[fcol], dtype=float)
                    q = np.asarray(tab["QUALITY"], dtype=int) if "QUALITY" in cnames else np.zeros(len(t), dtype=int)
                    ok = np.isfinite(t) & np.isfinite(f) & (f > 0) & (q == 0)
                    if np.sum(ok) < 20:
                        continue
                    t = t[ok] + 57000.0  # BTJD -> MJD
                    f = f[ok]
                    med = float(np.median(f))
                    # Bin to 0.25-day cadence to keep compact JSON & clean noise
                    bins = np.floor(t / 0.25) * 0.25
                    for bval in np.unique(bins):
                        mb = bins == bval
                        if np.sum(mb) >= 2:
                            fr = float(np.median(f[mb]) / med)
                            if fr > 0.05:
                                mjd_all.append(float(np.median(t[mb])))
                                mag_all.append(float(-2.5 * np.log10(fr)))  # relative delta_mag (>0 = dimming)
                    loaded += 1
                    provs.append(str(rw.get("provenance_name")))
            except Exception:
                continue

        if len(mjd_all) < 10:
            return {"status": "ok", "n_products": len(rows), "n_sectors_loaded": loaded, "n_epochs": len(mjd_all)}

        arr_t = np.asarray(mjd_all, dtype=float)
        arr_dm = np.asarray(mag_all, dtype=float)
        order = np.argsort(arr_t)
        arr_t, arr_dm = arr_t[order], arr_dm[order]
        s_dm = np.sort(arr_dm)
        return {
            "status": "ok",
            "n_products": len(rows),
            "n_sectors_loaded": loaded,
            "provenances": provs,
            "n_epochs": int(len(arr_t)),
            "max_dim_mag": float(s_dm[-1]),
            "second_dim_mag": float(s_dm[-2]),
            "max_bright_mag": float(np.max(-arr_dm)),
            "mjd": arr_t.tolist(),
            "dmag": arr_dm.tolist(),
        }
    except Exception as exc:
        return {"status": f"err:{exc}", "n_products": 0, "n_sectors_loaded": 0, "n_epochs": 0}


def audit_20arcsec_blends(sid: int, ra: float, dec: float, target_g: float) -> Dict[str, Any]:
    """Run Gaia DR4 15" + 2MASS 20" + CatWISE2020 20" PSF deblending audit (v1.1/v1.2 Gate 6)."""
    gaia_neighbors = []
    try:
        gdf = query_gaia_cone(ra, dec, radius_arcsec=15.0, timeout=25)
        for _, rw in gdf.iterrows():
            nsid = int(rw["source_id"])
            sep_v = round(float(rw["sep_arcsec"]), 3)
            if nsid == sid or sep_v < 0.25:
                continue
            gaia_neighbors.append(
                {
                    "source_id": nsid,
                    "sep_arcsec": sep_v,
                    "phot_g_mean_mag": float(rw["phot_g_mean_mag"]) if pd.notna(rw["phot_g_mean_mag"]) else None,
                    "bp_rp": float(rw["bp_rp"]) if pd.notna(rw["bp_rp"]) else None,
                }
            )
    except Exception:
        pass

    tmass = fetch_irsa_cone("fp_psc", "designation,ra,dec,j_m,h_m,k_m", ra, dec, 20.0)
    catwise = fetch_irsa_cone("catwise_2020", "source_id,ra,dec,w1mpro,w2mpro", ra, dec, 20.0)

    # Identify target match (<2.5") and off-target neighbors (2.5"-15") in 2MASS & CatWISE!
    t_2m = [x for x in tmass if x.get("sep_arcsec", 99) <= 2.5]
    n_2m = [x for x in tmass if 2.5 < x.get("sep_arcsec", 99) <= 15.0]
    t_cw = [x for x in catwise if x.get("sep_arcsec", 99) <= 3.0]
    n_cw = [x for x in catwise if 3.0 < x.get("sep_arcsec", 99) <= 15.0]

    target_k = float(t_2m[0]["k_m"]) if (t_2m and t_2m[0].get("k_m") is not None) else None
    target_w1 = float(t_cw[0]["w1mpro"]) if (t_cw and t_cw[0].get("w1mpro") is not None) else None
    target_w2 = float(t_cw[0]["w2mpro"]) if (t_cw and t_cw[0].get("w2mpro") is not None) else None

    # Critical v1.1/v1.2 blend check: is there an off-target neighbor within 15" brighter than or within 1.5 mag of target in K or W1?
    bright_ir_contaminants = []
    for x in n_2m:
        km = x.get("k_m")
        if km is not None and (target_k is None or float(km) <= target_k + 1.5):
            bright_ir_contaminants.append(f"2MASS@{x['sep_arcsec']:.1f}\"(K={km:.2f})")
    for x in n_cw:
        w1 = x.get("w1mpro")
        if w1 is not None and (target_w1 is None or float(w1) <= target_w1 + 1.5):
            bright_ir_contaminants.append(f"CatWISE@{x['sep_arcsec']:.1f}\"(W1={w1:.2f})")

    bright_gaia_close = [
        x for x in gaia_neighbors if x["sep_arcsec"] <= 6.0 and x.get("phot_g_mean_mag") is not None and x["phot_g_mean_mag"] <= target_g + 2.0
    ]
    is_ir_contaminated = len(bright_ir_contaminants) > 0
    is_opt_blended = len(bright_gaia_close) > 0

    return {
        "n_gaia_15arcsec": len(gaia_neighbors),
        "n_gaia_6arcsec_bright": len(bright_gaia_close),
        "closest_gaia_sep": gaia_neighbors[0]["sep_arcsec"] if gaia_neighbors else None,
        "target_2mass": t_2m[0] if t_2m else None,
        "target_catwise": t_cw[0] if t_cw else None,
        "target_k": target_k,
        "target_w1": target_w1,
        "target_w2": target_w2,
        "target_w1_w2": round(target_w1 - target_w2, 3) if (target_w1 is not None and target_w2 is not None) else None,
        "n_2mass_neighbors_15": len(n_2m),
        "n_catwise_neighbors_15": len(n_cw),
        "bright_ir_contaminants": bright_ir_contaminants,
        "is_ir_contaminated_15arcsec": is_ir_contaminated,
        "is_opt_blended_6arcsec": is_opt_blended,
        "gaia_neighbors": gaia_neighbors[:10],
        "tmass_20arcsec": tmass[:10],
        "catwise_20arcsec": catwise[:10],
    }


def main() -> None:
    print("=== WAVE 2 STAGE 2B: DEEP MULTI-ARCHIVE + 20\" PSF DEBLENDING ON 21 FINALISTS ===", flush=True)
    all80 = pd.read_parquet(OUT_DIR / "wave2_stage2_optical_all80.parquet")
    sub = all80[all80["source_id"].isin(SHORTLIST_IDS)].copy()
    # Preserve shortlist order
    order_map = {sid: i for i, sid in enumerate(SHORTLIST_IDS)}
    sub["ord"] = sub["source_id"].map(order_map)
    sub = sub.sort_values("ord").reset_index(drop=True)
    print(f"Loaded {len(sub)} shortlist candidates.", flush=True)

    gaia_dl_alive = False  # ESA DataLink verified globally timing out; rely on non-Gaia multi-archive LCs

    def process_one(row: Dict[str, Any]) -> Dict[str, Any]:
        sid = int(row["source_id"])
        ra, dec, gmag = float(row["ra"]), float(row["dec"]), float(row["G"])
        cf = CACHE_2B / f"{sid}.json"
        if cf.exists():
            rec = json.loads(cf.read_text(encoding="utf-8"))
            dirty = False
            # Clean self-match bug (<0.25") from cached gaia_neighbors
            bl_old = rec.get("blends_20arcsec", {})
            gn_clean = [x for x in bl_old.get("gaia_neighbors", []) if float(x.get("sep_arcsec", 99.0)) >= 0.25]
            if len(gn_clean) != len(bl_old.get("gaia_neighbors", [])):
                br_clean = [
                    x for x in gn_clean
                    if float(x["sep_arcsec"]) <= 6.0 and x.get("phot_g_mean_mag") is not None and float(x["phot_g_mean_mag"]) <= gmag + 2.0
                ]
                bl_old["gaia_neighbors"] = gn_clean
                bl_old["n_gaia_15arcsec"] = len(gn_clean)
                bl_old["n_gaia_6arcsec_bright"] = len(br_clean)
                bl_old["closest_gaia_sep"] = gn_clean[0]["sep_arcsec"] if gn_clean else None
                bl_old["is_opt_blended_6arcsec"] = len(br_clean) > 0
                rec["blends_20arcsec"] = bl_old
                dirty = True
            if rec.get("neowise_gator", {}).get("status") != "ok":
                rec["neowise_gator"] = fetch_neowise_gator(ra, dec, radius_arcsec=4.0)
                dirty = True
            if dec < -25.0 and str(rec.get("tess_mast", {}).get("status", "")).startswith("err:"):
                rec["tess_mast"] = fetch_tess_lc_mast(ra, dec, max_sectors=2)
                dirty = True
            if dirty:
                cf.write_text(json.dumps(sanitize_json(rec), allow_nan=False), encoding="utf-8")
        else:
            nw = fetch_neowise_gator(ra, dec, radius_arcsec=4.0)
            blends = audit_20arcsec_blends(sid, ra, dec, gmag)
            tess = fetch_tess_lc_mast(ra, dec, max_sectors=2) if dec < -25.0 else {"status": "north_ztf_covered", "n_epochs": 0}
            gaia_ep = sanitize_json(fetch_epoch_photometry(sid, timeout=25, max_retries=1)) if gaia_dl_alive else {"status": "global_esa_timeout", "n_epochs_g": 0}
            rec = {
                "source_id": sid, "ra": ra, "dec": dec,
                "neowise_gator": nw,
                "blends_20arcsec": blends,
                "tess_mast": tess,
                "gaia_ep": gaia_ep,
            }
            cf.write_text(json.dumps(sanitize_json(rec), allow_nan=False), encoding="utf-8")

        # Also inspect detailed ZTF / SkyMapper physics from Stage 2 cache
        lc_bundle = json.loads((CACHE_LC / f"{sid}.json").read_text(encoding="utf-8"))
        ztf = lc_bundle.get("ztf", {})
        ztf_reddening = None
        ztf_bls_p, ztf_bls_sde, ztf_ls_p, ztf_ls_pow, ztf_tc = np.nan, 0.0, np.nan, 0.0, 0.0
        ztf_seg_depth, ztf_seg_tau, ztf_lp_rec, ztf_lp_p = 0.0, 0.0, False, np.nan
        if ztf.get("status") == "ok" and "zg" in ztf.get("bands", {}) and "zr" in ztf.get("bands", {}):
            zg = ztf["bands"]["zg"]
            zr = ztf["bands"]["zr"]
            if len(zr["mjd"]) >= 25:
                per = audit_periodicity_alias_free(np.asarray(zr["mjd"]), np.asarray(zr["mag"]), np.asarray(zr["mag_err"]), n_freq=18000)
                ztf_bls_p = float(per["af_bls_period_d"]) if np.isfinite(per["af_bls_period_d"]) else np.nan
                ztf_bls_sde = float(per["af_bls_sde"])
                ztf_ls_p = float(per["af_ls_period_d"]) if np.isfinite(per["af_ls_period_d"]) else np.nan
                ztf_ls_pow = float(per["af_ls_power"])
                ztf_tc = float(per["transit_consistency"])
                ztf_lp_rec = bool(per["lp_is_recurring_long_period"])
                ztf_lp_p = float(per["lp_best_period_d"]) if np.isfinite(per["lp_best_period_d"]) else np.nan
                seg = segment_rare_deep_dip(np.asarray(zr["mjd"]), np.asarray(zr["mag"]), np.asarray(zr["mag_err"]))
                ztf_seg_depth = float(seg["depth_mag"])
                ztf_seg_tau = float(seg["tau_dip_d"])
            # Chromatic reddening slope zg vs zr
            try:
                red = compute_chromatic_reddening_slope(
                    np.asarray(zg["mjd"]), np.asarray(zg["mag"]),
                    np.asarray(zr["mjd"]), np.asarray(zr["mag"]),
                )
                ztf_reddening = red
            except Exception:
                pass

        nw = rec["neowise_gator"]
        bl = rec["blends_20arcsec"]
        ts = rec["tess_mast"]

        # Count independent confirming archives (Gaia DR4 + optical + NEOWISE + TESS)
        n_indep_non_gaia = 0
        conf_list = []
        if row["n_conf_bands"] >= 1:
            n_indep_non_gaia += 1
            conf_list.append(f"{row['best_arch']}(d2={row['opt_d2']:.2f},max={row['opt_dmax']:.2f})")
        if nw.get("status") == "ok" and ((nw.get("w1_d2", 0) or 0) >= 0.12 or ((nw.get("w1_dmax", 0) or 0) >= 0.20 and (nw.get("w2_dmax", 0) or 0) >= 0.15)):
            n_indep_non_gaia += 1
            conf_list.append(f"NEOWISE(W1_dmax={nw.get('w1_dmax',0):.2f},W2_dmax={nw.get('w2_dmax',0):.2f})")
        if ts.get("n_epochs", 0) >= 20 and (ts.get("second_dim_mag", 0) or 0) >= 0.08:
            n_indep_non_gaia += 1
            conf_list.append(f"TESS(n={ts['n_epochs']},d2={ts['second_dim_mag']:.2f},max={ts['max_dim_mag']:.2f})")

        return {
            "source_id": sid, "ra": ra, "dec": dec, "b": float(row["b"]),
            "G": gmag, "M_G": float(row["M_G"]), "bp_rp": float(row["bp_rp"]),
            "range_g": float(row["range_g"]), "skew_g": float(row["skew_g"]), "abbe_g": float(row["abbe_g"]),
            "gaia_cls": str(row["gaia_cls"]), "latent_knn": bool(row["latent_knn"]),
            "best_arch": str(row["best_arch"]), "opt_d2": float(row["opt_d2"]), "opt_dmax": float(row["opt_dmax"]),
            "nw_visits": int(nw.get("n_w1_visits", 0) or 0),
            "nw_w1_dmax": float(nw.get("w1_dmax", 0) or 0),
            "nw_w2_dmax": float(nw.get("w2_dmax", 0) or 0),
            "nw_w1_w2": nw.get("w1_w2_med"),
            "cw_w1_w2": bl.get("target_w1_w2"),
            "tess_sec": int(ts.get("n_sectors_loaded", 0) or 0),
            "tess_ep": int(ts.get("n_epochs", 0) or 0),
            "tess_dmax": float(ts.get("max_dim_mag", 0) or 0),
            "tess_d2": float(ts.get("second_dim_mag", 0) or 0),
            "n_gaia_15": bl["n_gaia_15arcsec"],
            "n_gaia_6br": bl["n_gaia_6arcsec_bright"],
            "ir_contam": bool(bl["is_ir_contaminated_15arcsec"]),
            "ir_contam_list": "; ".join(bl["bright_ir_contaminants"][:3]),
            "ztf_bls_p": ztf_bls_p, "ztf_bls_sde": ztf_bls_sde,
            "ztf_ls_p": ztf_ls_p, "ztf_ls_pow": ztf_ls_pow, "ztf_tc": ztf_tc,
            "ztf_seg_depth": ztf_seg_depth, "ztf_seg_tau": ztf_seg_tau,
            "ztf_lp_rec": ztf_lp_rec, "ztf_lp_p": ztf_lp_p,
            "ztf_red_slope": ztf_reddening.get("slope_a_over_b") if isinstance(ztf_reddening, dict) else None,
            "n_indep_non_gaia": n_indep_non_gaia,
            "confirm_summary": " + ".join(conf_list),
            "simbad_otype": str(row["simbad_otype"]),
        }

    t1 = time.time()
    # Gentle 3-worker pool so IRSA Gator + TAP + MAST stay fast and happy
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        rows = list(ex.map(process_one, sub.to_dict(orient="records")))

    out_df = pd.DataFrame(rows)
    out_df.to_parquet(OUT_DIR / "wave2_stage2b_shortlist.parquet", index=False)
    (OUT_DIR / "wave2_stage2b_summary.json").write_text(
        json.dumps(sanitize_json(rows), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\n=== WAVE 2 STAGE 2B COMPLETE ({time.time()-t1:.1f}s) ===", flush=True)
    cols = [
        "source_id", "dec", "b", "G", "M_G", "latent_knn",
        "opt_d2", "nw_visits", "nw_w1_dmax", "cw_w1_w2", "tess_sec", "tess_dmax",
        "n_gaia_6br", "ir_contam", "n_indep_non_gaia", "ztf_bls_p", "ztf_ls_p", "ztf_ls_pow"
    ]
    print(out_df[cols].to_string(index=False))
    print("\nConfirmations & IR Contaminants Detail:")
    for r in rows:
        print(
            f"  {r['source_id']} ({'LATENT' if r['latent_knn'] else 'SOUTH'} dec={r['dec']:+6.1f} G={r['G']:.2f} MG={r['M_G']:.2f} "
            f"W1-W2={r['cw_w1_w2']}) -> [{r['n_indep_non_gaia']} indep] {r['confirm_summary']} | "
            f"IR_CONTAM={r['ir_contam']} ({r['ir_contam_list']}) | SIMBAD={r['simbad_otype']}"
        )


if __name__ == "__main__":
    main()
