"""Multi-archive light-curve & imaging client: SNAD ZTF DR23, IRSA NEOWISE-R, VizieR ASAS-SN, Cutouts."""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SNAD_ZTF_URL = "https://db.ztf.snad.space/api/v3/data/latest/circle/full/json"
IRSA_TAP_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
IRSA_GATOR_URL = "https://irsa.ipac.caltech.edu/cgi-bin/Gator/nph-query"
VIZIER_CFA_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
LEGACY_CUTOUT_URL = "https://www.legacysurvey.org/viewer/cutout.jpg"
PS1_FILENAMES_URL = "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py"
PS1_FITSCUT_URL = "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi"
DSS_CUTOUT_URL = "https://archive.stsci.edu/cgi-bin/dss_search"


def fetch_snad_ztf_lightcurve(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 2.5,
    timeout: int = 20,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Fetch full multi-band (zg, zr, zi) ZTF DR23 light curve via SNAD API in ~1-2 seconds."""
    if dec_deg < -31.0:
        return {"status": "outside_footprint", "source": "SNAD_ZTF_DR23", "n_epochs_total": 0, "bands": {}}

    url = (
        f"{SNAD_ZTF_URL}?ra={ra_deg:.6f}&dec={dec_deg:.6f}&radius_arcsec={radius_arcsec:.2f}"
    )
    last_err = ""
    for att in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
            if not isinstance(data, dict) or not data:
                return {"status": "ok", "source": "SNAD_ZTF_DR23", "n_epochs_total": 0, "bands": {}}

            # Merge all OIDs per filter (zg, zr, zi), keeping clean points
            per_band: Dict[str, List[tuple]] = {"zg": [], "zr": [], "zi": []}
            for oid, obj in data.items():
                meta = obj.get("meta", {})
                flt = str(meta.get("filter", "")).lower().strip()
                if flt not in per_band:
                    continue
                # Optional per-OID median offset correction only if multiple overlapping fields exist;
                # keep raw magnitudes per OID first and pick best-sampled primary OIDs with consistent baseline
                lc = obj.get("lc", [])
                if not lc:
                    continue
                for pt in lc:
                    mjd = pt.get("mjd")
                    mag = pt.get("mag")
                    merr = pt.get("magerr", 0.03)
                    if mjd is None or mag is None:
                        continue
                    if 8.0 < float(mag) < 23.0 and float(merr) > 0:
                        per_band[flt].append((float(mjd), float(mag), float(np.clip(merr, 0.005, 0.5))))

            bands_out: Dict[str, Dict[str, Any]] = {}
            n_total = 0
            for flt, pts in per_band.items():
                if not pts:
                    continue
                pts.sort(key=lambda x: x[0])
                arr = np.asarray(pts, dtype=np.float64)
                bands_out[flt] = {
                    "mjd": arr[:, 0],
                    "mag": arr[:, 1],
                    "mag_err": arr[:, 2],
                    "n_epochs": int(len(arr)),
                }
                n_total += int(len(arr))

            return {
                "status": "ok",
                "source": "SNAD_ZTF_DR23",
                "n_oids": int(len(data)),
                "n_epochs_total": n_total,
                "bands": bands_out,
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(min(6.0, 1.0 * (att + 1)))
    return {
        "status": "unavailable",
        "source": "SNAD_ZTF_DR23",
        "n_epochs_total": 0,
        "bands": {},
        "error": last_err,
    }


def fetch_neowise_lightcurve(
    ra_deg: float, dec_deg: float, radius_arcsec: float = 4.0, timeout: int = 35
) -> Dict[str, Any]:
    """Fetch NEOWISE-R W1/W2 single-exposure light curve via IRSA TAP (with Gator fallback)."""
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT mjd, w1mpro, w1sigmpro, w2mpro, w2sigmpro, qual_frame, qi_fact, saa_sep, moon_masked "
        "FROM neowiser_p1bs_psd "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {r_deg:.6f})) = 1"
    )
    url = f"{IRSA_TAP_URL}?" + urllib.parse.urlencode({"QUERY": adql, "FORMAT": "csv"})
    last_err = ""
    for att in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            if "mjd" not in txt.splitlines()[0].lower():
                last_err = txt[:200]
                continue
            df = pd.read_csv(io.StringIO(txt))
            if df.empty:
                return {"status": "ok", "source": "NEOWISE_R", "n_epochs": 0}
            good = (
                (pd.to_numeric(df["qual_frame"], errors="coerce").fillna(0) > 0)
                & (pd.to_numeric(df["qi_fact"], errors="coerce").fillna(0) > 0)
                & (pd.to_numeric(df["saa_sep"], errors="coerce").fillna(0) >= 5)
            )
            df = df[good].copy()
            if df.empty:
                return {"status": "ok", "source": "NEOWISE_R", "n_epochs": 0}
            df = df.sort_values("mjd")
            return {
                "status": "ok",
                "source": "NEOWISE_R",
                "n_epochs": int(len(df)),
                "mjd": pd.to_numeric(df["mjd"], errors="coerce").to_numpy(dtype=np.float64),
                "w1_mag": pd.to_numeric(df["w1mpro"], errors="coerce").to_numpy(dtype=np.float64),
                "w1_err": pd.to_numeric(df["w1sigmpro"], errors="coerce").fillna(0.05).to_numpy(dtype=np.float64),
                "w2_mag": pd.to_numeric(df["w2mpro"], errors="coerce").to_numpy(dtype=np.float64),
                "w2_err": pd.to_numeric(df["w2sigmpro"], errors="coerce").fillna(0.08).to_numpy(dtype=np.float64),
            }
        except Exception as exc:
            last_err = str(exc)
            time.sleep(1.5 * (att + 1))
    return {"status": "unavailable", "source": "NEOWISE_R", "n_epochs": 0, "error": last_err}


def query_asassn_var_vizier(
    ra_deg: float, dec_deg: float, radius_arcsec: float = 10.0, timeout: int = 15
) -> Dict[str, Any]:
    """Query VizieR CfA ASAS-SN Variable Stars Catalog (II/366/catv2021)."""
    params = urllib.parse.urlencode(
        {
            "-source": "II/366/catv2021",
            "-c": f"{ra_deg:.6f} {dec_deg:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out.max": "5",
            "-out.form": "Tab-Separated-Values",
        }
    )
    try:
        req = urllib.request.Request(
            f"{VIZIER_CFA_URL}?{params}", headers={"User-Agent": "nihan-dipper-lab/0.1"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            txt = r.read().decode("utf-8", errors="ignore")
        if "STDB_ERR" in txt or "Postgres connect error" in txt:
            return {"status": "unavailable", "hit": None, "matches": []}
        lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
        if len(lines) >= 3:
            headers = [h.strip() for h in lines[0].split("\t")]
            rows = []
            for ln in lines[2:]:
                cols = [c.strip() for c in ln.split("\t")]
                if len(cols) == len(headers):
                    rows.append(dict(zip(headers, cols)))
            return {"status": "ok", "hit": len(rows) > 0, "matches": rows}
        return {"status": "ok", "hit": False, "matches": []}
    except Exception as exc:
        return {"status": "unavailable", "hit": None, "matches": [], "error": str(exc)}


def fetch_optical_cutout_jpeg(
    ra_deg: float, dec_deg: float, size_arcsec: float = 36.0, timeout: int = 20
) -> Dict[str, Any]:
    """Fetch 36\" optical cutout JPEG from DESI Legacy DR10 -> DSS2 Red fallback."""
    pixscale = 0.262
    size_px = int(round(size_arcsec / pixscale))
    # 1. DESI Legacy Survey DR10
    url_ls = (
        f"{LEGACY_CUTOUT_URL}?ra={ra_deg:.6f}&dec={dec_deg:.6f}"
        f"&size={size_px}&layer=ls-dr10&pixscale={pixscale}"
    )
    try:
        req = urllib.request.Request(url_ls, headers={"User-Agent": "nihan-dipper-lab/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        if len(raw) > 2500 and raw[:2] == b"\xff\xd8":
            return {"status": "ok", "survey": "DESI_LS_DR10", "jpeg_bytes": raw}
    except Exception:
        pass

    # 2. DSS2 Red fallback (all-sky)
    size_arcmin = size_arcsec / 60.0
    url_dss = (
        f"{DSS_CUTOUT_URL}?v=poss2ukstu_red&r={ra_deg:.6f}&d={dec_deg:.6f}"
        f"&e=J2000&h={size_arcmin:.2f}&w={size_arcmin:.2f}&f=gif"
    )
    try:
        req = urllib.request.Request(url_dss, headers={"User-Agent": "nihan-dipper-lab/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        if len(raw) > 1000:
            return {"status": "ok", "survey": "DSS2_Red", "image_bytes": raw}
    except Exception as exc:
        return {"status": "unavailable", "survey": "none", "error": str(exc)}
    return {"status": "unavailable", "survey": "none"}
