"""ESA Gaia DR4 TAP & DataLink Epoch Photometry client with resilient exponential backoff."""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ESA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
ESA_DATALINK_URL = "https://gea.esac.esa.int/data-server/data"
GAIA_TCB_MJD0 = 55197.0  # Gaia BJD/TCB - 2455197.5 -> MJD approx + 55197.0


def tap_query(adql: str, timeout: int = 60, max_retries: int = 8) -> pd.DataFrame:
    """Execute a synchronous ADQL query against ESA Gaia DR4 TAP with exponential backoff."""
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    ).encode("utf-8")
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                ESA_TAP_URL, data=payload, headers={"User-Agent": "nihan-dipper-lab/0.1"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            cols = [m["name"] for m in raw["metadata"]]
            return pd.DataFrame(raw["data"], columns=cols)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 400:
                body = exc.read().decode("utf-8", errors="ignore")[:500]
                raise ValueError(f"Gaia TAP ADQL 400 error: {body}") from exc
            wait_s = min(40.0, 3.0 * (1.8**attempt))
            time.sleep(wait_s)
        except Exception as exc:
            last_err = exc
            time.sleep(min(30.0, 2.5 * (1.8**attempt)))
    raise RuntimeError(f"Gaia TAP query failed after {max_retries} attempts: {last_err}")


def query_table_batch(
    table_name: str,
    source_ids: List[int],
    columns: str = "*",
    chunk_size: int = 350,
    timeout: int = 60,
    sleep_between: float = 2.0,
) -> pd.DataFrame:
    """Batch-query any Gaia DR4 TAP table by source_id IN (...)."""
    if not source_ids:
        return pd.DataFrame()
    uniq = sorted({int(s) for s in source_ids})
    dfs: List[pd.DataFrame] = []
    for i in range(0, len(uniq), chunk_size):
        if i > 0 and sleep_between > 0:
            time.sleep(sleep_between)
        chunk = [str(s) for s in uniq[i : i + chunk_size]]
        adql = f"SELECT {columns} FROM {table_name} WHERE source_id IN ({','.join(chunk)})"
        df = tap_query(adql, timeout=timeout, max_retries=8)
        if not df.empty:
            dfs.append(df)
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def parse_epoch_photometry_votable(xml_bytes: bytes) -> Dict[str, Any]:
    """Parse Gaia DR4 DataLink EPOCH_PHOTOMETRY VOTable into clean 3-band light-curve arrays."""
    from astropy.io.votable import parse_single_table

    try:
        tbl = parse_single_table(io.BytesIO(xml_bytes)).to_table()
    except Exception as exc:
        return {"status": "parse_error", "n_epochs_g": 0, "error": str(exc)}

    if len(tbl) == 0:
        return {"status": "ok", "n_epochs_g": 0}

    def _col_float(name: str) -> np.ndarray:
        if name not in tbl.colnames:
            return np.full(len(tbl), np.nan, dtype=np.float64)
        arr = np.ma.asarray(tbl[name])
        if np.ma.isMaskedArray(arr):
            return arr.astype(np.float64).filled(np.nan)
        return np.asarray(arr, dtype=np.float64)

    def _col_int(name: str) -> np.ndarray:
        if name not in tbl.colnames:
            return np.zeros(len(tbl), dtype=np.int64)
        arr = np.ma.asarray(tbl[name])
        if np.ma.isMaskedArray(arr):
            return arr.filled(0).astype(np.int64)
        return np.asarray(arr, dtype=np.int64)

    g_t = _col_float("g_obs_time")
    g_mag = _col_float("g_mag")
    g_flux = _col_float("g_flux")
    g_ferr = _col_float("g_flux_error")
    bp_t = _col_float("bp_obs_time")
    bp_mag = _col_float("bp_mag")
    bp_flux = _col_float("bp_flux")
    bp_ferr = _col_float("bp_flux_error")
    rp_t = _col_float("rp_obs_time")
    rp_mag = _col_float("rp_mag")
    rp_flux = _col_float("rp_flux")
    rp_ferr = _col_float("rp_flux_error")

    proc_flags = _col_int("transit_proc_flags")
    acq_flags = _col_int("transit_acq_flags")

    def _flux_to_merr(flux: np.ndarray, ferr: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            me = 1.0857362 * np.abs(ferr / np.where(flux > 0, flux, np.nan))
        return np.where(np.isfinite(me) & (me > 0), np.clip(me, 0.001, 0.5), 0.015)

    g_merr = _flux_to_merr(g_flux, g_ferr)
    bp_merr = _flux_to_merr(bp_flux, bp_ferr)
    rp_merr = _flux_to_merr(rp_flux, rp_ferr)

    good_g = np.isfinite(g_t) & np.isfinite(g_mag) & (g_mag > 2.0) & (g_mag < 23.0)
    good_bp = np.isfinite(bp_t) & np.isfinite(bp_mag) & (bp_mag > 2.0) & (bp_mag < 24.0)
    good_rp = np.isfinite(rp_t) & np.isfinite(rp_mag) & (rp_mag > 2.0) & (rp_mag < 24.0)

    return {
        "status": "ok",
        "source": "Gaia_DR4_EPOCH_PHOTOMETRY",
        "n_epochs_g": int(np.sum(good_g)),
        "n_epochs_bp": int(np.sum(good_bp)),
        "n_epochs_rp": int(np.sum(good_rp)),
        "g_mjd": g_t[good_g] + GAIA_TCB_MJD0,
        "g_mag": g_mag[good_g],
        "g_mag_err": g_merr[good_g],
        "g_proc_flags": proc_flags[good_g],
        "g_acq_flags": acq_flags[good_g],
        "bp_mjd": bp_t[good_bp] + GAIA_TCB_MJD0,
        "bp_mag": bp_mag[good_bp],
        "bp_mag_err": bp_merr[good_bp],
        "rp_mjd": rp_t[good_rp] + GAIA_TCB_MJD0,
        "rp_mag": rp_mag[good_rp],
        "rp_mag_err": rp_merr[good_rp],
    }


def fetch_epoch_photometry(
    source_id: int, timeout: int = 45, max_retries: int = 3
) -> Dict[str, Any]:
    """Fetch Gaia DR4 EPOCH_PHOTOMETRY via DataLink with honest outage reporting."""
    url = (
        f"{ESA_DATALINK_URL}?ID=Gaia+DR4+{int(source_id)}"
        f"&RETRIEVAL_TYPE=EPOCH_PHOTOMETRY&FORMAT=votable"
    )
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                xml_bytes = resp.read()
            parsed = parse_epoch_photometry_votable(xml_bytes)
            parsed["source_id"] = int(source_id)
            return parsed
        except Exception as exc:
            last_err = exc
            time.sleep(min(12.0, 1.5 * (2**attempt)))
    return {
        "status": "unavailable",
        "source": "Gaia_DR4_EPOCH_PHOTOMETRY",
        "source_id": int(source_id),
        "n_epochs_g": 0,
        "error": str(last_err),
    }


def query_gaia_cone(
    ra_deg: float, dec_deg: float, radius_arcsec: float = 15.0, timeout: int = 30
) -> pd.DataFrame:
    """Fetch all Gaia DR4 sources within radius_arcsec for Gate 6 optical-blend auditing."""
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp, parallax, ruwe, "
        "ipd_frac_multi_peak, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f})) * 3600.0 AS sep_arcsec "
        "FROM gaiadr4.gaia_source "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {r_deg:.6f})) = 1"
    )
    df = tap_query(adql, timeout=timeout, max_retries=4)
    if not df.empty and "sep_arcsec" in df.columns:
        df = df.sort_values("sep_arcsec").reset_index(drop=True)
    return df
