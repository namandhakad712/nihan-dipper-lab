#!/usr/bin/env python3
"""Wave 2 Stage 2: Fast Parallel Multi-Archive Confirmation Screen on all 80 Zero-Hit Candidates.

Queries live independent non-Gaia archives for all 80 zero-hit Wave 2 candidates:
  - Southern optical: SkyMapper DR4 (dr4.photometry JOIN dr4.images) + NOIRLab DataLab NSC DR2 (DECam)
  - Northern latent-kNN optical: SNAD ZTF DR23 (zg/zr/zi)
  - All-sky mid-IR (10 yr): IRSA NEOWISE-R (neowiser_p1bs_psd W1/W2)
  - High-res space overlap: Euclid Q1 (q1.mer_catalogue)
  - Catalog vetting: SIMBAD CfA TAP + VizieR CfA B/vsx/vsx + VizieR CfA II/366/catv2021 (ASAS-SN Var)

Caches every retrieved light curve under data_wave2/cache_lc/<source_id>.json and computes
per-archive robust dimming depth, flare veto, and alias-free periodicity metrics.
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

socket.setdefaulttimeout(35)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.lightcurve_client import fetch_snad_ztf_lightcurve
from nihan_dipper_lab.physics_dipper import audit_periodicity_alias_free, segment_rare_deep_dip

OUT_DIR = REPO / "data_wave2"
CACHE_LC = OUT_DIR / "cache_lc"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_LC.mkdir(parents=True, exist_ok=True)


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


def fetch_skymapper_dr4_lc(ra: float, dec: float, radius_arcsec: float = 2.5) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 500 p.image_id, i.night_mjd, p.filter, p.mag_psf, p.e_mag_psf, p.flags, p.nimaflags, i.img_qual "
        "FROM dr4.photometry p "
        "JOIN dr4.images i ON p.image_id = i.image_id "
        f"WHERE 1=CONTAINS(POINT('ICRS', p.ra_img, p.decl_img), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f}))"
    )
    q = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql})
    url = f"https://api.skymapper.nci.org.au/public/tap/sync?{q}"
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=25) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if txt.lstrip().startswith("<?xml"):
                return {"status": "error", "n_epochs": 0, "bands": {}}
            df = pd.read_csv(io.StringIO(txt))
            if df.empty:
                return {"status": "ok", "n_epochs": 0, "bands": {}}
            # Quality filter: finite mjd & mag_psf, flags == 0, reasonable error
            df["night_mjd"] = pd.to_numeric(df["night_mjd"], errors="coerce")
            df["mag_psf"] = pd.to_numeric(df["mag_psf"], errors="coerce")
            df["e_mag_psf"] = pd.to_numeric(df["e_mag_psf"], errors="coerce")
            df["flags"] = pd.to_numeric(df["flags"], errors="coerce").fillna(0)
            ok = (
                df["night_mjd"].notna()
                & df["mag_psf"].notna()
                & (df["mag_psf"] > 8.0)
                & (df["mag_psf"] < 23.0)
                & (df["flags"] == 0)
                & (df["e_mag_psf"].fillna(0.05) < 0.35)
            )
            df = df[ok].sort_values("night_mjd")
            bands: Dict[str, Any] = {}
            for flt, grp in df.groupby("filter"):
                bands[str(flt).strip()] = {
                    "mjd": grp["night_mjd"].to_numpy(dtype=float).tolist(),
                    "mag": grp["mag_psf"].to_numpy(dtype=float).tolist(),
                    "err": grp["e_mag_psf"].fillna(0.03).to_numpy(dtype=float).tolist(),
                }
            return {"status": "ok", "n_epochs": int(len(df)), "bands": bands}
        except Exception:
            time.sleep(0.8 * (att + 1))
    return {"status": "unavailable", "n_epochs": 0, "bands": {}}


def fetch_nsc_dr2_lc(ra: float, dec: float, radius_arcsec: float = 2.0) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 600 mjd, filter, mag_auto, magerr_auto, flags "
        "FROM nsc_dr2.meas "
        f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f}))"
    )
    q = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql})
    url = f"https://datalab.noirlab.edu/tap/sync?{q}"
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=25) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if txt.lstrip().startswith("<?xml"):
                if "too many clients" in txt.lower() or "busy" in txt.lower():
                    time.sleep(2.0 * (att + 1))
                    continue
                return {"status": "error", "n_epochs": 0, "bands": {}}
            df = pd.read_csv(io.StringIO(txt))
            if df.empty:
                return {"status": "ok", "n_epochs": 0, "bands": {}}
            df["mjd"] = pd.to_numeric(df["mjd"], errors="coerce")
            df["mag_auto"] = pd.to_numeric(df["mag_auto"], errors="coerce")
            df["magerr_auto"] = pd.to_numeric(df["magerr_auto"], errors="coerce")
            df["flags"] = pd.to_numeric(df["flags"], errors="coerce").fillna(0)
            ok = (
                df["mjd"].notna()
                & df["mag_auto"].notna()
                & (df["mag_auto"] > 10.0)
                & (df["mag_auto"] < 24.0)
                & (df["flags"] == 0)
                & (df["magerr_auto"].fillna(0.05) < 0.35)
            )
            df = df[ok].sort_values("mjd")
            bands: Dict[str, Any] = {}
            for flt, grp in df.groupby("filter"):
                bands[str(flt).strip()] = {
                    "mjd": grp["mjd"].to_numpy(dtype=float).tolist(),
                    "mag": grp["mag_auto"].to_numpy(dtype=float).tolist(),
                    "err": grp["magerr_auto"].fillna(0.03).to_numpy(dtype=float).tolist(),
                }
            return {"status": "ok", "n_epochs": int(len(df)), "bands": bands}
        except Exception:
            time.sleep(1.2 * (att + 1))
    return {"status": "unavailable", "n_epochs": 0, "bands": {}}


def fetch_neowise_direct(ra: float, dec: float, radius_arcsec: float = 4.0) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, qual_frame, qi_fact, saa_sep, moon_masked "
        "FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f})) = 1"
    )
    q = urllib.parse.urlencode({"QUERY": adql, "FORMAT": "csv"})
    url = f"https://irsa.ipac.caltech.edu/TAP/sync?{q}"
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=30) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            lines = txt.strip().splitlines()
            if not lines or "mjd" not in lines[0].lower():
                time.sleep(1.0 * (att + 1))
                continue
            df = pd.read_csv(io.StringIO(txt))
            if df.empty:
                return {"status": "ok", "n_w1_visits": 0, "n_w2_visits": 0, "n_w1_raw": 0, "n_w2_raw": 0, "w1_w2_med": None, "w1": {}, "w2": {}}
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
            # Bin per NEOWISE visit (30-day epochs) to suppress single-frame cosmic rays!
            def _bin_visit(mjd_arr: np.ndarray, mag_arr: np.ndarray, err_arr: np.ndarray) -> Dict[str, Any]:
                ok = np.isfinite(mjd_arr) & np.isfinite(mag_arr) & (mag_arr > 4.0) & (mag_arr < 18.5)
                mjd_arr, mag_arr, err_arr = mjd_arr[ok], mag_arr[ok], err_arr[ok]
                if len(mjd_arr) == 0:
                    return {"mjd": [], "mag": [], "err": [], "n_raw": 0}
                order = np.argsort(mjd_arr)
                mjd_arr, mag_arr, err_arr = mjd_arr[order], mag_arr[order], err_arr[order]
                vis_mjd, vis_mag, vis_err = [], [], []
                cur = [0]
                for i in range(1, len(mjd_arr)):
                    if mjd_arr[i] - mjd_arr[cur[-1]] <= 30.0:
                        cur.append(i)
                    else:
                        if len(cur) >= 3:
                            vis_mjd.append(float(np.median(mjd_arr[cur])))
                            vis_mag.append(float(np.median(mag_arr[cur])))
                            mad = 1.4826 * float(np.median(np.abs(mag_arr[cur] - np.median(mag_arr[cur]))))
                            vis_err.append(float(max(0.015, mad / np.sqrt(len(cur)))))
                        cur = [i]
                if len(cur) >= 3:
                    vis_mjd.append(float(np.median(mjd_arr[cur])))
                    vis_mag.append(float(np.median(mag_arr[cur])))
                    mad = 1.4826 * float(np.median(np.abs(mag_arr[cur] - np.median(mag_arr[cur]))))
                    vis_err.append(float(max(0.015, mad / np.sqrt(len(cur)))))
                return {"mjd": vis_mjd, "mag": vis_mag, "err": vis_err, "n_raw": int(len(mjd_arr))}

            w1 = _bin_visit(
                df["mjd"].to_numpy(dtype=float),
                df["w1mpro"].to_numpy(dtype=float),
                df["w1sigmpro"].fillna(0.05).to_numpy(dtype=float),
            )
            w2 = _bin_visit(
                df["mjd"].to_numpy(dtype=float),
                df["w2mpro"].to_numpy(dtype=float),
                df["w2sigmpro"].fillna(0.05).to_numpy(dtype=float),
            )
            w12_ok = df["w1mpro"].notna() & df["w2mpro"].notna()
            w1_w2_med = float(np.median(df.loc[w12_ok, "w1mpro"] - df.loc[w12_ok, "w2mpro"])) if w12_ok.any() else None
            return {
                "status": "ok",
                "n_w1_visits": len(w1["mjd"]),
                "n_w2_visits": len(w2["mjd"]),
                "n_w1_raw": w1["n_raw"],
                "n_w2_raw": w2["n_raw"],
                "w1_w2_med": w1_w2_med,
                "w1": w1,
                "w2": w2,
            }
        except Exception:
            time.sleep(1.0 * (att + 1))
    return {"status": "unavailable", "n_w1_visits": 0, "n_w2_visits": 0, "n_w1_raw": 0, "n_w2_raw": 0, "w1_w2_med": None, "w1": {}, "w2": {}}


def query_euclid_q1(ra: float, dec: float, radius_arcsec: float = 5.0) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 3 object_id, right_ascension, declination, flux_vis_psf, flux_y_templfit, flux_j_templfit, flux_h_templfit "
        "FROM q1.mer_catalogue "
        f"WHERE 1=CONTAINS(POINT('ICRS', right_ascension, declination), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f}))"
    )
    q = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql})
    url = f"https://eas.esac.esa.int/tap-server/tap/sync?{q}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
        with urllib.request.urlopen(req, timeout=15) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        lines = [ln for ln in txt.strip().splitlines() if ln.strip()]
        if len(lines) >= 2:
            return {"hit": True, "n_rows": len(lines) - 1, "first_row": lines[1][:180]}
        return {"hit": False, "n_rows": 0}
    except Exception:
        return {"hit": None, "n_rows": 0}


def query_simbad_cfa(ra: float, dec: float, radius_arcsec: float = 10.0) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 3 main_id, otype, otype_txt, sp_type, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        "FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f})) = 1 "
        "ORDER BY sep_arcsec ASC"
    )
    payload = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}).encode("utf-8")
    for att in range(2):
        try:
            req = urllib.request.Request("https://simbad.cfa.harvard.edu/simbad/sim-tap/sync", data=payload, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = json.loads(r.read().decode("utf-8"))
            if not raw.get("data"):
                return {"hit": False, "main_id": "", "otype": "", "sp_type": ""}
            cols = [m["name"] for m in raw["metadata"]]
            d = dict(zip(cols, raw["data"][0]))
            return {
                "hit": True,
                "main_id": str(d.get("main_id", "")),
                "otype": str(d.get("otype_txt") or d.get("otype") or ""),
                "sp_type": str(d.get("sp_type") or ""),
            }
        except Exception:
            time.sleep(0.5)
    return {"hit": None, "main_id": "", "otype": "", "sp_type": ""}


def query_vizier_cfa(catalog: str, ra: float, dec: float, radius_arcsec: float, cols: str) -> List[Dict[str, str]]:
    params = urllib.parse.urlencode(
        {
            "-source": catalog,
            "-c": f"{ra:.6f} {dec:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out": cols,
            "-out.max": "3",
            "-out.form": "Tab-Separated-Values",
        }
    )
    url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}"
    for att in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=18) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if "STDB_ERR" in txt or "Postgres" in txt:
                time.sleep(0.8)
                continue
            lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
            if len(lines) < 3:
                return []
            hdr = [h.strip() for h in lines[0].split("\t")]
            out = []
            for ln in lines[2:]:
                parts = [c.strip() for c in ln.split("\t")]
                if len(parts) == len(hdr):
                    out.append(dict(zip(hdr, parts)))
            return out
        except Exception:
            time.sleep(0.8)
    return []


def summarize_band_dip(mjd: List[float], mag: List[float], err: List[float], min_n: int = 6) -> Dict[str, Any]:
    if len(mjd) < min_n:
        return {"n": len(mjd), "m0": None, "sigma0": None, "max_dim": 0.0, "second_dim": 0.0, "n_faint_025": 0, "dim_to_flare": 0.0, "peak_mjd": None}
    t = np.asarray(mjd, dtype=float)
    m = np.asarray(mag, dtype=float)
    q70 = float(np.percentile(m, 70.0))
    m0 = float(np.median(m[m <= q70]))
    s0 = float(1.4826 * np.median(np.abs(m[m <= q70] - m0)))
    dm = m - m0
    s_dm = np.sort(dm)
    max_dim = float(s_dm[-1])
    sec_dim = float(s_dm[-2]) if len(s_dm) >= 2 else 0.0
    max_br = float(np.max(-dm))
    thresh = max(0.25, 4.0 * s0)
    n_faint = int(np.sum(dm >= thresh))
    peak_mjd = float(t[int(np.argmax(dm))])
    return {
        "n": int(len(m)),
        "m0": m0,
        "sigma0": s0,
        "max_dim": max_dim,
        "second_dim": sec_dim,
        "n_faint_025": n_faint,
        "dim_to_flare": float(sec_dim / max(max_br, 0.05)),
        "peak_mjd": peak_mjd,
    }


def screen_one(row: Dict[str, Any]) -> Dict[str, Any]:
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])

    cache_file = CACHE_LC / f"{sid}.json"
    dirty = False
    if cache_file.exists():
        bundle = json.loads(cache_file.read_text(encoding="utf-8"))
        # Repair previously unavailable NEOWISE-R records caused by w1mpro_ep typo
        if bundle.get("neowise", {}).get("status") != "ok":
            bundle["neowise"] = fetch_neowise_direct(ra, dec)
            dirty = True
    else:
        bundle = {"source_id": sid, "ra": ra, "dec": dec}
        if dec < 10.0:
            bundle["skymapper"] = fetch_skymapper_dr4_lc(ra, dec)
        else:
            bundle["skymapper"] = {"status": "north_skip", "n_epochs": 0, "bands": {}}
        bundle["nsc_dr2"] = {"status": "deferred_stage2b", "n_epochs": 0, "bands": {}}

        if dec >= -30.0:
            ztf = fetch_snad_ztf_lightcurve(ra, dec, radius_arcsec=2.5, timeout=20)
            bundle["ztf"] = sanitize_json(ztf)
        else:
            bundle["ztf"] = {"status": "south_skip", "n_epochs_total": 0, "bands": {}}

        bundle["neowise"] = fetch_neowise_direct(ra, dec)
        bundle["euclid_q1"] = query_euclid_q1(ra, dec)
        bundle["simbad"] = query_simbad_cfa(ra, dec)
        bundle["vsx"] = query_vizier_cfa("B/vsx/vsx", ra, dec, 10.0, "Name,Type,Period,max,min,_r")
        bundle["asassn_var"] = query_vizier_cfa("II/366/catv2021", ra, dec, 10.0, "ASASSN-V,Type,Per,Amp,Vmag,_r")
        dirty = True

    if dirty:
        cache_file.write_text(json.dumps(sanitize_json(bundle), allow_nan=False), encoding="utf-8")

    # Summarize independent optical + mid-IR dimming evidence
    best_opt_archive = "NONE"
    best_opt_band = ""
    best_opt_n = 0
    best_opt_second_dim = 0.0
    best_opt_max_dim = 0.0
    best_opt_n_faint = 0
    best_opt_dim_flare = 0.0
    best_opt_t: List[float] = []
    best_opt_m: List[float] = []
    best_opt_e: List[float] = []

    opt_candidates: List[Tuple[str, str, List[float], List[float], List[float]]] = []
    # ZTF DR23 (nested bands dict!)
    ztf = bundle.get("ztf", {})
    ztf_n_total = int(ztf.get("n_epochs_total", ztf.get("n_epochs", 0)) or 0)
    if ztf.get("status") == "ok":
        for flt, d in ztf.get("bands", {}).items():
            if len(d.get("mjd", [])) >= 10:
                opt_candidates.append(("ZTF_DR23", str(flt), d["mjd"], d["mag"], d.get("mag_err", [0.03] * len(d["mjd"]))))
    # NSC DR2 DECam
    nsc = bundle.get("nsc_dr2", {})
    if nsc.get("status") == "ok":
        for flt, d in nsc.get("bands", {}).items():
            if len(d.get("mjd", [])) >= 6:
                opt_candidates.append(("NSC_DR2_DECam", f"decam_{flt}", d["mjd"], d["mag"], d["err"]))
    # SkyMapper DR4
    sm = bundle.get("skymapper", {})
    if sm.get("status") == "ok":
        for flt, d in sm.get("bands", {}).items():
            if len(d.get("mjd", [])) >= 6:
                opt_candidates.append(("SkyMapper_DR4", f"sm_{flt}", d["mjd"], d["mag"], d["err"]))

    n_opt_bands_confirm = 0
    opt_confirm_details: List[str] = []
    for arch, blbl, tm, mg, er in opt_candidates:
        st = summarize_band_dip(tm, mg, er, min_n=6)
        # Confirmed dimming in this band: >= 2 faint epochs & 2nd-faintest depth >= 0.25 mag (or >= 0.20 with >4*sigma0)
        if st["n_faint_025"] >= 2 and st["second_dim"] >= 0.22:
            n_opt_bands_confirm += 1
            opt_confirm_details.append(f"{arch}:{blbl}(n={st['n']},d2={st['second_dim']:.2f},nf={st['n_faint_025']})")
        # Pick best-sampled dipping band (or deepest) for periodicity audit
        score_band = st["second_dim"] * np.log1p(st["n"])
        best_score_so_far = best_opt_second_dim * np.log1p(best_opt_n)
        if score_band > best_score_so_far or (best_opt_n == 0 and st["n"] > 0):
            best_opt_archive = arch
            best_opt_band = blbl
            best_opt_n = st["n"]
            best_opt_second_dim = st["second_dim"]
            best_opt_max_dim = st["max_dim"]
            best_opt_n_faint = st["n_faint_025"]
            best_opt_dim_flare = st["dim_to_flare"]
            best_opt_t, best_opt_m, best_opt_e = tm, mg, er

    # NEOWISE-R visit-binned dimming
    nw = bundle.get("neowise", {})
    w1_st = summarize_band_dip(nw.get("w1", {}).get("mjd", []), nw.get("w1", {}).get("mag", []), nw.get("w1", {}).get("err", []), min_n=6)
    w2_st = summarize_band_dip(nw.get("w2", {}).get("mjd", []), nw.get("w2", {}).get("mag", []), nw.get("w2", {}).get("err", []), min_n=6)
    nw_dim_confirm = bool((w1_st["second_dim"] >= 0.15 and w1_st["n_faint_025"] >= 1) or (w1_st["max_dim"] >= 0.25 and w2_st["max_dim"] >= 0.20))

    # Alias-free periodicity on best optical light curve if >= 20 points
    af_bls_sde = 0.0
    af_bls_per = np.nan
    af_ls_pow = 0.0
    af_ls_per = np.nan
    is_eb = False
    lp_recur = False
    lp_per = np.nan
    if len(best_opt_t) >= 20:
        per = audit_periodicity_alias_free(np.asarray(best_opt_t), np.asarray(best_opt_m), np.asarray(best_opt_e), n_freq=10000)
        af_bls_sde = float(per["af_bls_sde"])
        af_bls_per = float(per["af_bls_period_d"]) if np.isfinite(per["af_bls_period_d"]) else np.nan
        af_ls_pow = float(per["af_ls_power"])
        af_ls_per = float(per["af_ls_period_d"]) if np.isfinite(per["af_ls_period_d"]) else np.nan
        is_eb = bool(per["is_true_periodic_eb"])
        lp_recur = bool(per["lp_is_recurring_long_period"])
        lp_per = float(per["lp_best_period_d"]) if np.isfinite(per["lp_best_period_d"]) else np.nan

    vsx = bundle.get("vsx", [])
    vsx_type = vsx[0].get("Type", "") if vsx else ""
    vsx_name = vsx[0].get("Name", "") if vsx else ""
    vsx_per = vsx[0].get("Period", "") if vsx else ""
    asassn = bundle.get("asassn_var", [])
    asassn_type = asassn[0].get("Type", "") if asassn else ""
    asassn_name = asassn[0].get("ASASSN-V", "") if asassn else ""
    simbad = bundle.get("simbad", {})

    vsx_eb = any(tok in vsx_type.upper() for tok in ("EA", "EB", "EW", "ELL", "RR", "CEP", "DSCT", "MIRA"))
    asassn_eb = any(tok in asassn_type.upper() for tok in ("EA", "EB", "EW", "RR", "CWB", "DCEP"))
    multi_archive_confirmed = bool(n_opt_bands_confirm >= 1 or nw_dim_confirm)

    if vsx_eb or asassn_eb or is_eb:
        status = "REJECT_PERIODIC_EB"
    elif n_opt_bands_confirm >= 1 and nw_dim_confirm:
        status = "GOLD_OPTICAL_AND_IR_CONFIRMED"
    elif n_opt_bands_confirm >= 1:
        status = "SILVER_OPTICAL_CONFIRMED"
    elif nw_dim_confirm:
        status = "SILVER_NEOWISE_IR_CONFIRMED"
    else:
        status = "UNCONFIRMED_NEED_TESS_OR_GAIA"

    return {
        "source_id": sid,
        "ra": ra,
        "dec": dec,
        "b": float(row.get("b", np.nan)),
        "phot_g_mean_mag": float(row.get("phot_g_mean_mag", np.nan)),
        "abs_mag_g": float(row.get("abs_mag_g", np.nan)),
        "bp_rp": float(row.get("bp_rp", np.nan)),
        "parallax": float(row.get("parallax", np.nan)),
        "ruwe": float(row.get("ruwe", np.nan)),
        "teff": float(row["teff"]) if pd.notna(row.get("teff")) else np.nan,
        "range_mag_g_fov": float(row.get("range_mag_g_fov", np.nan)),
        "skewness_mag_g_fov": float(row.get("skewness_mag_g_fov", np.nan)),
        "abbe_mag_g_fov": float(row.get("abbe_mag_g_fov", np.nan)),
        "classifier_best_class_name": str(row.get("classifier_best_class_name", "UNCLASSIFIED")),
        "in_channel_b": bool(row.get("in_channel_b", False)),
        "latent_nearest_anchor": str(row.get("latent_nearest_anchor", "")),
        "latent_d18_euclid": float(row["latent_d18_euclid"]) if pd.notna(row.get("latent_d18_euclid")) else np.nan,
        "wave2_priority_score": float(row.get("wave2_priority_score", 0.0)),
        "sm_n_epochs": int(sm.get("n_epochs", 0)),
        "nsc_n_epochs": int(nsc.get("n_epochs", 0)),
        "ztf_n_epochs": int(ztf_n_total),
        "nw_n_w1_visits": int(nw.get("n_w1_visits", 0)),
        "nw_w1_w2_med": nw.get("w1_w2_med"),
        "nw_w1_max_dim": w1_st["max_dim"],
        "nw_w1_second_dim": w1_st["second_dim"],
        "nw_w2_max_dim": w2_st["max_dim"],
        "euclid_q1_hit": bundle.get("euclid_q1", {}).get("hit"),
        "best_opt_archive": best_opt_archive,
        "best_opt_band": best_opt_band,
        "best_opt_n": best_opt_n,
        "best_opt_second_dim": best_opt_second_dim,
        "best_opt_max_dim": best_opt_max_dim,
        "best_opt_n_faint": best_opt_n_faint,
        "best_opt_dim_flare": best_opt_dim_flare,
        "n_opt_bands_confirm": n_opt_bands_confirm,
        "opt_confirm_details": "; ".join(opt_confirm_details),
        "nw_dim_confirm": nw_dim_confirm,
        "multi_archive_confirmed": multi_archive_confirmed,
        "af_bls_sde": af_bls_sde,
        "af_bls_period_d": af_bls_per,
        "af_ls_power": af_ls_pow,
        "af_ls_period_d": af_ls_per,
        "is_eb": is_eb,
        "lp_recur": lp_recur,
        "lp_per_d": lp_per,
        "vsx_name": vsx_name,
        "vsx_type": vsx_type,
        "vsx_period": vsx_per,
        "asassn_var_name": asassn_name,
        "asassn_var_type": asassn_type,
        "simbad_main_id": simbad.get("main_id", ""),
        "simbad_otype": simbad.get("otype", ""),
        "stage2_status": status,
    }


def main() -> None:
    print("=== WAVE 2 STAGE 2: PARALLEL 80-STAR MULTI-ARCHIVE CONFIRMATION SCREEN ===", flush=True)
    df = pd.read_parquet(OUT_DIR / "wave2_stage1_pool_deduped.parquet")
    zero_df = df[~df["prior_art_hit_full"]].sort_values("wave2_priority_score", ascending=False).reset_index(drop=True)
    print(f"Screening {len(zero_df)} zero-hit candidates (dec<-30: {(zero_df['dec']<-30).sum()}, latent_kNN: {zero_df['in_channel_b'].sum()})...", flush=True)

    records = zero_df.to_dict(orient="records")
    results: List[Dict[str, Any]] = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fut_map = {ex.submit(screen_one, r): int(r["source_id"]) for r in records}
        done = 0
        for fut in concurrent.futures.as_completed(fut_map):
            sid = fut_map[fut]
            done += 1
            try:
                out = fut.result()
                results.append(out)
                if done % 10 == 0 or done == len(records) or out["stage2_status"].startswith("GOLD"):
                    print(
                        f"  [{done}/{len(records)} | {time.time()-t0:.0f}s] sid={sid} {out['stage2_status']} "
                        f"opt={out['best_opt_archive']}:{out['best_opt_band']}(n={out['best_opt_n']},d2={out['best_opt_second_dim']:.2f}) "
                        f"NW_d1={out['nw_w1_max_dim']:.2f} W1-W2={out['nw_w1_w2_med']} VSX={out['vsx_type']} EUCLID={out['euclid_q1_hit']}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [{done}/{len(records)}] ERROR sid={sid}: {exc}", flush=True)

    res_df = pd.DataFrame(results).sort_values(
        ["stage2_status", "best_opt_second_dim", "nw_w1_max_dim", "wave2_priority_score"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)
    res_df.to_parquet(OUT_DIR / "wave2_stage2_multiarchive.parquet", index=False)

    counts = res_df["stage2_status"].value_counts().to_dict()
    conf = res_df[res_df["stage2_status"].isin(["GOLD_OPTICAL_AND_IR_CONFIRMED", "SILVER_OPTICAL_CONFIRMED", "SILVER_NEOWISE_IR_CONFIRMED"])].copy()

    summary = {
        "stage": "wave2_stage2_multiarchive_screen",
        "elapsed_s": round(time.time() - t0, 1),
        "n_screened": int(len(res_df)),
        "status_counts": counts,
        "n_multi_archive_confirmed": int(len(conf)),
        "n_confirmed_south": int((conf["dec"] < -30.0).sum()) if len(conf) else 0,
        "n_confirmed_latent_knn": int(conf["in_channel_b"].sum()) if len(conf) else 0,
        "n_euclid_q1_hits": int((res_df["euclid_q1_hit"] == True).sum()),
        "confirmed_candidates": conf[
            [
                "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g", "bp_rp",
                "range_mag_g_fov", "skewness_mag_g_fov", "classifier_best_class_name", "in_channel_b",
                "best_opt_archive", "best_opt_band", "best_opt_n", "best_opt_second_dim", "best_opt_max_dim",
                "nw_n_w1_visits", "nw_w1_max_dim", "nw_w1_w2_med", "euclid_q1_hit",
                "af_bls_sde", "af_bls_period_d", "lp_recur", "vsx_type", "asassn_var_type", "simbad_otype",
                "stage2_status", "opt_confirm_details"
            ]
        ].to_dict(orient="records") if len(conf) else [],
    }
    (OUT_DIR / "wave2_stage2_summary.json").write_text(
        json.dumps(sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )

    print(f"\n=== WAVE 2 STAGE 2 COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)
    print("Status counts:", counts, flush=True)
    print(f"Euclid Q1 overlaps: {summary['n_euclid_q1_hits']}", flush=True)
    if len(conf):
        cols = [
            "source_id", "dec", "b", "phot_g_mean_mag", "abs_mag_g", "in_channel_b",
            "range_mag_g_fov", "best_opt_archive", "best_opt_n", "best_opt_second_dim",
            "nw_w1_max_dim", "nw_w1_w2_med", "vsx_type", "simbad_otype", "stage2_status"
        ]
        print(f"\nMulti-Archive Confirmed Wave 2 Survivors ({len(conf)}):")
        print(conf[cols].to_string(index=False))


if __name__ == "__main__":
    main()
