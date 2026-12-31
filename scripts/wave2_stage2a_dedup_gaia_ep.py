#!/usr/bin/env python3
"""Wave 2 Stage 2A: Complete Dec 2026 Prior-Art Deduplication + Gaia DR4 Epoch Photometry,
VSX, SIMBAD, and Alias-Free Physics Dipper Vetting.

1. Completes full Dec 2026 Zenodo prior-art ingestion (Frostbyrne 24943347, Xu 25037381,
   Pinho/Lindh 25106902, Mathur 25104247) + macrogrants/skydex tree + Wave 1 findings,
   with exact source_id AND 10" ICRS cone deduplication.
2. Fetches live Gaia DR4 EPOCH_PHOTOMETRY (G, BP, RP) + VizieR CfA B/vsx/vsx +
   VizieR CfA II/366/catv2021 (ASAS-SN Var) + SIMBAD CfA TAP for all zero-hit candidates.
3. Runs v1.1/v1.2 alias-free Nyquist BLS + long-period recurrence + dip segmentation +
   3-band BP/RP dimming coherence + flare/glitch vetoes.
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import math
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

socket.setdefaulttimeout(45)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.gaia_client import fetch_epoch_photometry
from nihan_dipper_lab.physics_dipper import (
    audit_periodicity_alias_free,
    segment_rare_deep_dip,
)

OUT_DIR = REPO / "data_wave2"
CACHE_EP = OUT_DIR / "cache_ep"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_EP.mkdir(parents=True, exist_ok=True)

GAIA_ID_RE = re.compile(r"\b(\d{17,19})\b")
ZENODO_RECORDS = {
    "Frostbyrne_2026_24943347": 24943347,
    "Xu_2026_25037381": 25037381,
    "Pinho_Lindh_2026_25106902": 25106902,
    "Mathur_2026_25104247": 25104247,
}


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


def _extract_coords_from_df(df: pd.DataFrame) -> List[Tuple[float, float]]:
    coords: List[Tuple[float, float]] = []
    cols_lower = {c.lower().strip(): c for c in df.columns}
    ra_col = None
    dec_col = None
    for cand in ("ra", "ra_deg", "ra_icrs", "raj2000", "ra_j2000", "ra_ep2000"):
        if cand in cols_lower:
            ra_col = cols_lower[cand]
            break
    for cand in ("dec", "dec_deg", "de_icrs", "dej2000", "dec_j2000", "de_ep2000"):
        if cand in cols_lower:
            dec_col = cols_lower[cand]
            break
    if ra_col and dec_col:
        ra_v = pd.to_numeric(df[ra_col], errors="coerce")
        dec_v = pd.to_numeric(df[dec_col], errors="coerce")
        ok = ra_v.notna() & dec_v.notna() & (ra_v >= 0) & (ra_v <= 360) & (dec_v >= -90) & (dec_v <= 90)
        for r, d in zip(ra_v[ok].to_numpy(), dec_v[ok].to_numpy()):
            coords.append((float(r), float(d)))
    return coords


def _extract_ids_and_coords_from_bytes(name: str, raw: bytes) -> Tuple[Set[int], List[Tuple[float, float]]]:
    ids: Set[int] = set()
    coords: List[Tuple[float, float]] = []
    low = name.lower()

    if low.endswith(".pdf"):
        txt = ""
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(io.BytesIO(raw))
            txt = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            try:
                with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
                    tf.write(raw)
                    tf.flush()
                    out = subprocess.check_output(["pdftotext", tf.name, "-"], timeout=30)
                    txt = out.decode("utf-8", errors="ignore")
            except Exception:
                txt = ""
        for m in GAIA_ID_RE.findall(txt):
            ids.add(int(m))
        # Also extract decimal coordinate pairs like "123.456, -45.678"
        for m in re.finditer(r"(\d{1,3}\.\d{3,7})\s*[,;\s]\s*([+-]?\d{1,2}\.\d{3,7})", txt):
            r, d = float(m.group(1)), float(m.group(2))
            if 0.0 <= r <= 360.0 and -90.0 <= d <= 90.0:
                coords.append((r, d))
        return ids, coords

    if low.endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                for info in zf.infolist():
                    if info.is_dir() or info.file_size > 25_000_000:
                        continue
                    sub = info.filename.lower()
                    if any(sub.endswith(ext) for ext in (".csv", ".tsv", ".txt", ".md", ".json", ".parquet", ".pdf")):
                        try:
                            b = zf.read(info)
                            s_ids, s_coords = _extract_ids_and_coords_from_bytes(info.filename, b)
                            ids.update(s_ids)
                            coords.extend(s_coords)
                        except Exception:
                            continue
        except Exception:
            pass
        return ids, coords

    if low.endswith(".parquet"):
        try:
            df = pd.read_parquet(io.BytesIO(raw))
            for col in df.columns:
                if "source" in col.lower() or "gaia" in col.lower() or "id" == col.lower():
                    vals = pd.to_numeric(df[col], errors="coerce").dropna()
                    for v in vals:
                        iv = int(v)
                        if iv >= 10**16:
                            ids.add(iv)
            coords.extend(_extract_coords_from_df(df))
        except Exception:
            pass
        return ids, coords

    # Text / CSV / TSV / JSON / MD
    txt = raw.decode("utf-8", errors="ignore")
    for m in GAIA_ID_RE.findall(txt):
        ids.add(int(m))
    if low.endswith(".csv") or low.endswith(".tsv"):
        sep = "\t" if low.endswith(".tsv") else ","
        try:
            df = pd.read_csv(io.StringIO(txt), sep=sep, low_memory=False)
            coords.extend(_extract_coords_from_df(df))
        except Exception:
            pass
    elif low.endswith(".json"):
        try:
            j = json.loads(txt)
            stack = [j]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    if "ra" in cur and "dec" in cur:
                        try:
                            r, d = float(cur["ra"]), float(cur["dec"])
                            if 0.0 <= r <= 360.0 and -90.0 <= d <= 90.0:
                                coords.append((r, d))
                        except Exception:
                            pass
                    for v in cur.values():
                        if isinstance(v, (dict, list)):
                            stack.append(v)
                elif isinstance(cur, list):
                    for v in cur:
                        if isinstance(v, (dict, list)):
                            stack.append(v)
        except Exception:
            pass
    return ids, coords


def build_complete_prior_art() -> Dict[str, Any]:
    cache_path = OUT_DIR / "zenodo_prior_art_cache.json"
    cache: Dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    for label, rec_id in ZENODO_RECORDS.items():
        rec_entry = cache.get(label, {})
        # Re-fetch if missing or previously skipped (0 ids and 0 coords)
        need_fetch = (
            (not rec_entry)
            or (len(rec_entry.get("ids", [])) == 0 and len(rec_entry.get("coords", [])) == 0)
            or (rec_entry.get("parsed_files_count", 0) == 0)
        )
        if not need_fetch:
            print(
                f"  [prior-art cache] {label}: {len(rec_entry.get('ids', []))} IDs, "
                f"{len(rec_entry.get('coords', []))} coords",
                flush=True,
            )
            continue

        print(f"  [prior-art fetch] {label} (zenodo.{rec_id}) ...", flush=True)
        ids: Set[int] = set()
        coords: List[Tuple[float, float]] = []
        parsed_files: List[str] = []
        try:
            req = urllib.request.Request(
                f"https://zenodo.org/api/records/{rec_id}",
                headers={"User-Agent": "nihan-dipper-lab/0.2"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
            files = meta.get("files", [])
            for f in files:
                fname = str(f.get("key", ""))
                fsize = int(f.get("size", 0))
                furl = str(f.get("links", {}).get("self", ""))
                if not furl or fsize > 35_000_000:
                    print(f"    skipping oversized {fname} ({fsize} B)", flush=True)
                    continue
                print(f"    downloading {fname} ({fsize / 1e6:.2f} MB) ...", flush=True)
                freq = urllib.request.Request(furl, headers={"User-Agent": "nihan-dipper-lab/0.2"})
                with urllib.request.urlopen(freq, timeout=60) as fresp:
                    raw = fresp.read()
                f_ids, f_coords = _extract_ids_and_coords_from_bytes(fname, raw)
                ids.update(f_ids)
                coords.extend(f_coords)
                parsed_files.append(f"{fname} ({fsize}B -> {len(f_ids)} ids, {len(f_coords)} coords)")
        except Exception as exc:
            print(f"    WARNING: failed {label}: {exc}", flush=True)

        # Deduplicate coords to 5 decimals
        uniq_coords = list({(round(r, 5), round(d, 5)) for r, d in coords})
        cache[label] = {
            "record_id": rec_id,
            "parsed_files_count": len(parsed_files),
            "parsed_files": parsed_files,
            "ids": sorted(ids),
            "coords": uniq_coords,
        }
        print(f"    -> {label}: {len(ids)} unique IDs, {len(uniq_coords)} unique coords", flush=True)

    cache_path.write_text(json.dumps(sanitize_json(cache), allow_nan=False), encoding="utf-8")

    # Add Wave 1 findings IDs + Skydex tree paths
    wave1_ids: Set[int] = set()
    w1_dir = REPO / "findings"
    if w1_dir.exists():
        for p in w1_dir.glob("*.md"):
            for m in GAIA_ID_RE.findall(p.read_text(encoding="utf-8", errors="ignore")):
                wave1_ids.add(int(m))

    skydex_ids: Set[int] = set()
    skydex_path_map: Dict[int, str] = {}
    stree = REPO / "data/harvest_cache/stage3a/skydex_tree.json"
    if stree.exists():
        try:
            paths = json.loads(stree.read_text(encoding="utf-8"))
            if isinstance(paths, dict):
                paths = paths.get("paths", [])
            for p in paths:
                for m in GAIA_ID_RE.findall(str(p)):
                    iv = int(m)
                    skydex_ids.add(iv)
                    skydex_path_map.setdefault(iv, str(p))
        except Exception:
            pass

    return {
        "zenodo": cache,
        "wave1_ids": wave1_ids,
        "skydex_ids": skydex_ids,
        "skydex_path_map": skydex_path_map,
    }


def angular_sep_arcsec_vec(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1 = np.deg2rad(ra1), np.deg2rad(dec1)
    r2, d2 = np.deg2rad(ra2), np.deg2rad(dec2)
    dra = r2 - r1
    ddec = d2 - d1
    a = np.sin(ddec / 2.0) ** 2 + np.cos(d1) * np.cos(d2) * np.sin(dra / 2.0) ** 2
    return np.rad2deg(2.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))) * 3600.0


def apply_prior_art_dedup(df: pd.DataFrame, prior: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    # Prepare fast lookup sets and coordinate arrays per source
    source_id_sets: Dict[str, Set[int]] = {
        "Wave1_findings": prior["wave1_ids"],
        "Skydex_tree": prior["skydex_ids"],
    }
    source_coord_arrs: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for label, entry in prior["zenodo"].items():
        if label not in ZENODO_RECORDS or not isinstance(entry, dict):
            continue
        source_id_sets[label] = set(int(x) for x in entry.get("ids", []))
        c = entry.get("coords", [])
        if c:
            arr = np.asarray(c, dtype=np.float64)
            source_coord_arrs[label] = (arr[:, 0], arr[:, 1])

    hits: List[bool] = []
    reasons: List[str] = []
    counts_by_src: Dict[str, int] = {k: 0 for k in source_id_sets}

    for _, row in df.iterrows():
        sid = int(row["source_id"])
        ra = float(row["ra"])
        dec = float(row["dec"])
        matched: List[str] = []

        for label, sset in source_id_sets.items():
            if sid in sset:
                extra = ""
                if label == "Skydex_tree" and sid in prior["skydex_path_map"]:
                    extra = f"({prior['skydex_path_map'][sid]})"
                matched.append(f"{label}:id{extra}")
                counts_by_src[label] += 1

        for label, (ra_arr, dec_arr) in source_coord_arrs.items():
            if any(m.startswith(label + ":") for m in matched):
                continue
            # Quick dec prefilter
            m_dec = np.abs(dec_arr - dec) <= 0.01
            if np.any(m_dec):
                seps = angular_sep_arcsec_vec(ra, dec, ra_arr[m_dec], dec_arr[m_dec])
                min_sep = float(np.min(seps))
                if min_sep <= 10.0:
                    matched.append(f"{label}:cone({min_sep:.2f}\")")
                    counts_by_src[label] += 1

        hits.append(len(matched) > 0)
        reasons.append("; ".join(matched) if matched else "ZERO_HIT")

    df = df.copy()
    df["prior_art_hit_full"] = hits
    df["prior_art_reason_full"] = reasons

    stats = {
        "n_stage1_total": int(len(df)),
        "n_prior_art_excluded": int(sum(hits)),
        "n_zero_hit_surviving": int(len(df) - sum(hits)),
        "counts_by_source": counts_by_src,
        "zenodo_index_sizes": {
            k: {
                "n_ids": len(v.get("ids", [])),
                "n_coords": len(v.get("coords", [])),
                "parsed_files": v.get("parsed_files", []),
            }
            for k, v in prior["zenodo"].items()
            if k in ZENODO_RECORDS and isinstance(v, dict)
        },
    }
    return df, stats


def query_vizier_cfa_cone(catalog: str, ra: float, dec: float, radius_arcsec: float, out_cols: str) -> List[Dict[str, str]]:
    params = urllib.parse.urlencode(
        {
            "-source": catalog,
            "-c": f"{ra:.6f} {dec:+.6f}",
            "-c.rs": f"{radius_arcsec:.1f}",
            "-out": out_cols,
            "-out.max": "5",
            "-out.form": "Tab-Separated-Values",
        }
    )
    url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{params}"
    for att in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nihan-dipper-lab/0.2"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                txt = resp.read().decode("utf-8", errors="ignore")
            if "STDB_ERR" in txt or "Postgres" in txt:
                time.sleep(1.0 * (att + 1))
                continue
            lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
            if len(lines) < 3:
                return []
            hdr = [h.strip() for h in lines[0].split("\t")]
            rows = []
            for ln in lines[2:]:
                cols = [c.strip() for c in ln.split("\t")]
                if len(cols) == len(hdr):
                    rows.append(dict(zip(hdr, cols)))
            return rows
        except Exception:
            time.sleep(1.0 * (att + 1))
    return []


def query_simbad_cfa_cone(ra: float, dec: float, radius_arcsec: float = 10.0) -> Dict[str, Any]:
    r_deg = radius_arcsec / 3600.0
    adql = (
        "SELECT TOP 3 main_id, otype, otype_txt, sp_type, ra, dec, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f})) * 3600.0 AS sep_arcsec "
        "FROM basic "
        f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {r_deg:.6f})) = 1 "
        "ORDER BY sep_arcsec ASC"
    )
    payload = urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql}
    ).encode("utf-8")
    for att in range(3):
        try:
            req = urllib.request.Request(
                "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
                data=payload,
                headers={"User-Agent": "nihan-dipper-lab/0.2"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            cols = [m["name"] for m in raw["metadata"]]
            if not raw["data"]:
                return {"hit": False, "main_id": "", "otype": "", "sp_type": "", "sep_arcsec": None}
            row = dict(zip(cols, raw["data"][0]))
            return {
                "hit": True,
                "main_id": str(row.get("main_id", "")),
                "otype": str(row.get("otype_txt") or row.get("otype") or ""),
                "sp_type": str(row.get("sp_type") or ""),
                "sep_arcsec": float(row["sep_arcsec"]) if row.get("sep_arcsec") is not None else None,
            }
        except Exception:
            time.sleep(0.8 * (att + 1))
    return {"hit": None, "main_id": "", "otype": "", "sp_type": "", "sep_arcsec": None}


def analyze_single_candidate(row: Dict[str, Any]) -> Dict[str, Any]:
    sid = int(row["source_id"])
    ra = float(row["ra"])
    dec = float(row["dec"])

    # 1. Fetch or load cached Gaia DR4 EPOCH_PHOTOMETRY
    ep_file = CACHE_EP / f"{sid}.json"
    ep: Dict[str, Any]
    if ep_file.exists():
        ep = json.loads(ep_file.read_text(encoding="utf-8"))
    else:
        raw_ep = fetch_epoch_photometry(sid, timeout=45, max_retries=4)
        ep = sanitize_json(raw_ep)
        if ep.get("status") == "ok":
            ep_file.write_text(json.dumps(ep, allow_nan=False), encoding="utf-8")

    # 2. Query VizieR CfA VSX, ASAS-SN Var, and SIMBAD CfA
    vsx_rows = query_vizier_cfa_cone("B/vsx/vsx", ra, dec, 10.0, "Name,Type,Period,max,min,_r")
    asassn_rows = query_vizier_cfa_cone("II/366/catv2021", ra, dec, 10.0, "ASASSN-V,Type,Per,Amp,Vmag,_r")
    simbad = query_simbad_cfa_cone(ra, dec, 10.0)

    vsx_hit = len(vsx_rows) > 0
    vsx_name = vsx_rows[0].get("Name", "") if vsx_hit else ""
    vsx_type = vsx_rows[0].get("Type", "") if vsx_hit else ""
    vsx_per = vsx_rows[0].get("Period", "") if vsx_hit else ""
    vsx_sep = vsx_rows[0].get("_r", "") if vsx_hit else ""

    asassn_hit = len(asassn_rows) > 0
    asassn_name = asassn_rows[0].get("ASASSN-V", "") if asassn_hit else ""
    asassn_type = asassn_rows[0].get("Type", "") if asassn_hit else ""
    asassn_per = asassn_rows[0].get("Per", "") if asassn_hit else ""

    res: Dict[str, Any] = {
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
        "classifier_best_class_name": str(row.get("classifier_best_class_name", "UNCLASSIFIED")),
        "in_channel_a": bool(row.get("in_channel_a", False)),
        "in_channel_b": bool(row.get("in_channel_b", False)),
        "latent_nearest_anchor": str(row.get("latent_nearest_anchor", "")),
        "latent_d18_euclid": float(row["latent_d18_euclid"]) if pd.notna(row.get("latent_d18_euclid")) else np.nan,
        "wave2_priority_score": float(row.get("wave2_priority_score", 0.0)),
        "ep_status": ep.get("status", "missing"),
        "n_epochs_g": int(ep.get("n_epochs_g", 0)),
        "n_epochs_bp": int(ep.get("n_epochs_bp", 0)),
        "n_epochs_rp": int(ep.get("n_epochs_rp", 0)),
        "vsx_hit": vsx_hit,
        "vsx_name": vsx_name,
        "vsx_type": vsx_type,
        "vsx_period": vsx_per,
        "vsx_sep_arcsec": vsx_sep,
        "asassn_var_hit": asassn_hit,
        "asassn_var_name": asassn_name,
        "asassn_var_type": asassn_type,
        "asassn_var_per": asassn_per,
        "simbad_hit": simbad.get("hit"),
        "simbad_main_id": simbad.get("main_id", ""),
        "simbad_otype": simbad.get("otype", ""),
        "simbad_sp_type": simbad.get("sp_type", ""),
    }

    if ep.get("status") != "ok" or int(ep.get("n_epochs_g", 0)) < 15:
        res["stage2a_verdict"] = "REJECT_NO_EP"
        return res

    g_mjd = np.asarray(ep["g_mjd"], dtype=np.float64)
    g_mag = np.asarray(ep["g_mag"], dtype=np.float64)
    g_err = np.asarray(ep["g_mag_err"], dtype=np.float64)
    g_pflag = np.asarray(ep.get("g_proc_flags", np.zeros_like(g_mjd)), dtype=np.int64)
    bp_mjd = np.asarray(ep.get("bp_mjd", []), dtype=np.float64)
    bp_mag = np.asarray(ep.get("bp_mag", []), dtype=np.float64)
    rp_mjd = np.asarray(ep.get("rp_mjd", []), dtype=np.float64)
    rp_mag = np.asarray(ep.get("rp_mag", []), dtype=np.float64)

    # Dip segmentation on G
    seg = segment_rare_deep_dip(g_mjd, g_mag, g_err, min_depth_mag=0.30, sigma_mult=5.0, max_gap_days=60.0)
    m0 = float(seg["m0"]) if np.isfinite(seg["m0"]) else float(np.median(g_mag))
    sigma0 = float(seg["sigma0"]) if np.isfinite(seg["sigma0"]) else 0.02

    # Flare vs dimming asymmetry
    dm = g_mag - m0
    max_dim = float(np.max(dm))
    # Robust 2nd-faintest epoch depth (kills single-point glitches!)
    second_dim = float(np.sort(dm)[-2]) if len(dm) >= 2 else 0.0
    third_dim = float(np.sort(dm)[-3]) if len(dm) >= 3 else 0.0
    max_bright = float(np.max(-dm))
    dim_to_flare = float(second_dim / max(max_bright, 0.05))

    # Flag-clean depth check (proc_flags == 0)
    clean_mask = g_pflag == 0
    n_clean = int(np.sum(clean_mask))
    if n_clean >= 10:
        clean_dm = g_mag[clean_mask] - float(np.median(g_mag[clean_mask][g_mag[clean_mask] <= np.percentile(g_mag[clean_mask], 70)]))
        clean_second_dim = float(np.sort(clean_dm)[-2]) if len(clean_dm) >= 2 else 0.0
    else:
        clean_second_dim = second_dim

    # Simultaneous BP & RP dimming coherence at top-faint G epochs
    faint_thresh = max(0.25, 4.0 * sigma0)
    faint_g_mjd = g_mjd[dm >= faint_thresh]
    bp_m0 = float(np.median(bp_mag[bp_mag <= np.percentile(bp_mag, 70)])) if len(bp_mag) >= 10 else np.nan
    rp_m0 = float(np.median(rp_mag[rp_mag <= np.percentile(rp_mag, 70)])) if len(rp_mag) >= 10 else np.nan

    bp_in_dip_vals, rp_in_dip_vals = [], []
    if len(faint_g_mjd) > 0 and len(bp_mjd) > 0 and np.isfinite(bp_m0):
        for t in faint_g_mjd:
            idx = int(np.argmin(np.abs(bp_mjd - t)))
            if abs(bp_mjd[idx] - t) <= 0.15:
                bp_in_dip_vals.append(float(bp_mag[idx] - bp_m0))
    if len(faint_g_mjd) > 0 and len(rp_mjd) > 0 and np.isfinite(rp_m0):
        for t in faint_g_mjd:
            idx = int(np.argmin(np.abs(rp_mjd - t)))
            if abs(rp_mjd[idx] - t) <= 0.15:
                rp_in_dip_vals.append(float(rp_mag[idx] - rp_m0))

    bp_dip_med = float(np.median(bp_in_dip_vals)) if bp_in_dip_vals else np.nan
    rp_dip_med = float(np.median(rp_in_dip_vals)) if rp_in_dip_vals else np.nan
    bp_dip_max = float(np.max(bp_in_dip_vals)) if bp_in_dip_vals else np.nan
    rp_dip_max = float(np.max(rp_in_dip_vals)) if rp_in_dip_vals else np.nan
    delta_bprp_in_dip = float(bp_dip_med - rp_dip_med) if (np.isfinite(bp_dip_med) and np.isfinite(rp_dip_med)) else np.nan

    # Count distinct multi-day faint episodes (separated by > 60 d)
    if len(faint_g_mjd) >= 2:
        ts = np.sort(faint_g_mjd)
        n_faint_ep = int(len(ts))
        gaps = np.diff(ts)
        n_episodes = int(1 + np.sum(gaps > 60.0))
        dip_span_d = float(ts[-1] - ts[0])
    else:
        n_faint_ep = int(len(faint_g_mjd))
        n_episodes = int(n_faint_ep > 0)
        dip_span_d = 0.0

    # Alias-free periodicity & long-period recurrence audit
    per = audit_periodicity_alias_free(g_mjd, g_mag, g_err, n_freq=18000)

    # 3-band coherence: both BP and RP must show real dimming (or at least max >= 0.18 mag in both)
    bprp_coherent = bool(
        np.isfinite(bp_dip_max)
        and np.isfinite(rp_dip_max)
        and (bp_dip_max >= 0.18)
        and (rp_dip_max >= 0.15)
        and (bp_dip_med >= 0.12 or rp_dip_med >= 0.12)
    )

    # Check if strictly a short-period periodic EB/pulsator/rotator
    vsx_eb = any(tok in vsx_type.upper() for tok in ("EA", "EB", "EW", "ELL", "CEP", "RR", "DSCT", "MIRA"))
    asassn_eb = any(tok in asassn_type.upper() for tok in ("EA", "EB", "EW", "RR", "CWB", "DCEP"))
    is_short_periodic = bool(
        per["is_true_periodic_eb"]
        or (
            np.isfinite(per["af_ls_period_d"])
            and per["af_ls_period_d"] < 120.0
            and per["af_ls_power"] >= 0.50
        )
        or (
            np.isfinite(per["af_bls_period_d"])
            and per["af_bls_period_d"] < 100.0
            and per["af_bls_sde"] >= 9.0
            and per["transit_consistency"] >= 0.60
        )
    )

    # Refutation tag: VSX calls it SR/LPV/M or Gaia calls it LPV, yet it's an FGKM dwarf with real dips
    is_vsx_lpv_refutation = bool(
        (any(tok in vsx_type.upper() for tok in ("SR", "LPV", "L", "M", "VAR")) or str(row.get("classifier_best_class_name", "")) == "LPV")
        and (not vsx_eb)
        and float(row.get("abs_mag_g", 0.0)) > 4.5
    )

    if second_dim < 0.28 or n_faint_ep < 2:
        verdict = "REJECT_SINGLE_POINT_OR_SHALLOW"
    elif not bprp_coherent:
        verdict = "REJECT_BPRP_INCOHERENT"
    elif dim_to_flare < 1.35:
        verdict = "REJECT_FLARE_OR_SYMMETRIC"
    elif is_short_periodic or vsx_eb or asassn_eb:
        verdict = "REJECT_SHORT_PERIOD_EB"
    elif is_vsx_lpv_refutation:
        verdict = "PASS_VSX_LPV_REFUTATION"
    else:
        verdict = "PASS_DIPPER_CANDIDATE"

    res.update(
        {
            "g_m0": m0,
            "g_sigma0": sigma0,
            "g_max_dim": max_dim,
            "g_second_dim": second_dim,
            "g_third_dim": third_dim,
            "g_clean_second_dim": clean_second_dim,
            "g_max_bright": max_bright,
            "dim_to_flare_ratio": dim_to_flare,
            "n_faint_epochs": n_faint_ep,
            "n_faint_episodes": n_episodes,
            "dip_span_d": dip_span_d,
            "seg_has_dip": bool(seg["has_dip"]),
            "seg_depth_mag": float(seg["depth_mag"]),
            "seg_tau_dip_d": float(seg["tau_dip_d"]),
            "seg_n_in_dip": int(seg["n_in_dip"]),
            "seg_quiescent_frac": float(seg["quiescent_frac"]),
            "seg_dip_center_mjd": float(seg["dip_center_mjd"]) if np.isfinite(seg["dip_center_mjd"]) else np.nan,
            "seg_abbe": float(seg["abbe"]) if np.isfinite(seg["abbe"]) else np.nan,
            "bp_dip_med": bp_dip_med,
            "rp_dip_med": rp_dip_med,
            "bp_dip_max": bp_dip_max,
            "rp_dip_max": rp_dip_max,
            "delta_bprp_in_dip": delta_bprp_in_dip,
            "bprp_coherent": bprp_coherent,
            "af_bls_sde": float(per["af_bls_sde"]),
            "af_bls_period_d": float(per["af_bls_period_d"]) if np.isfinite(per["af_bls_period_d"]) else np.nan,
            "af_ls_power": float(per["af_ls_power"]),
            "af_ls_period_d": float(per["af_ls_period_d"]) if np.isfinite(per["af_ls_period_d"]) else np.nan,
            "transit_consistency": float(per["transit_consistency"]),
            "is_true_periodic_eb": bool(per["is_true_periodic_eb"]),
            "lp_n_episodes": int(per["lp_n_episodes"]),
            "lp_best_period_d": float(per["lp_best_period_d"]) if np.isfinite(per["lp_best_period_d"]) else np.nan,
            "lp_rayleigh_r": float(per["lp_rayleigh_r"]),
            "lp_is_recurring_long_period": bool(per["lp_is_recurring_long_period"]),
            "stage2a_verdict": verdict,
        }
    )
    return res


def main() -> None:
    print("=== WAVE 2 STAGE 2A: COMPLETE DEC 2026 PRIOR-ART DEDUP + GAIA DR4 EP VETTING ===", flush=True)
    pool_path = OUT_DIR / "wave2_stage1_pool.parquet"
    df = pd.read_parquet(pool_path)
    print(f"Loaded Stage 1 pool: {len(df)} rows", flush=True)

    prior = build_complete_prior_art()
    df_dedup, dedup_stats = apply_prior_art_dedup(df, prior)
    df_dedup.to_parquet(OUT_DIR / "wave2_stage1_pool_deduped.parquet", index=False)
    (OUT_DIR / "prior_art_master_summary.json").write_text(
        json.dumps(sanitize_json(dedup_stats), indent=2, allow_nan=False), encoding="utf-8"
    )
    print("\nPrior-Art Deduplication Summary:", flush=True)
    print(f"  Stage 1 total:        {dedup_stats['n_stage1_total']}", flush=True)
    print(f"  Prior-art excluded:   {dedup_stats['n_prior_art_excluded']}", flush=True)
    print(f"  Zero-hit surviving:   {dedup_stats['n_zero_hit_surviving']}", flush=True)
    print(f"  Hits by source:       {dedup_stats['counts_by_source']}", flush=True)

    zero_df = df_dedup[~df_dedup["prior_art_hit_full"]].copy().reset_index(drop=True)
    print(
        f"\nFetching Gaia DR4 EPOCH_PHOTOMETRY + VSX + ASAS-SN + SIMBAD for {len(zero_df)} zero-hit candidates...",
        flush=True,
    )

    records = zero_df.to_dict(orient="records")
    results: List[Dict[str, Any]] = []
    # Gentle 2-worker execution so ESA DataLink & VizieR CfA stay reliable
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_map = {ex.submit(analyze_single_candidate, r): int(r["source_id"]) for r in records}
        done = 0
        for fut in concurrent.futures.as_completed(fut_map):
            sid = fut_map[fut]
            done += 1
            try:
                out = fut.result()
                results.append(out)
                if done % 10 == 0 or done == len(records):
                    print(
                        f"  [{done}/{len(records)}] sid={sid} verdict={out['stage2a_verdict']} "
                        f"2nd_dim={out.get('g_second_dim', 0):.2f} BP={out.get('bp_dip_med', np.nan):.2f} "
                        f"RP={out.get('rp_dip_med', np.nan):.2f} VSX={out.get('vsx_type', '')}",
                        flush=True,
                    )
            except Exception as exc:
                print(f"  [{done}/{len(records)}] ERROR sid={sid}: {exc}", flush=True)

    vet_df = pd.DataFrame(results).sort_values(
        ["stage2a_verdict", "g_second_dim", "wave2_priority_score"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    vet_df.to_parquet(OUT_DIR / "wave2_stage2a_gaia_vetted.parquet", index=False)

    verdict_counts = vet_df["stage2a_verdict"].value_counts().to_dict()
    survivors = vet_df[vet_df["stage2a_verdict"].str.startswith("PASS_")].copy()

    summary = {
        "stage": "wave2_stage2a_dedup_gaia_ep",
        "dedup": dedup_stats,
        "n_vetted": int(len(vet_df)),
        "verdict_counts": verdict_counts,
        "n_survivors": int(len(survivors)),
        "n_survivors_south": int((survivors["dec"] < -30.0).sum()) if len(survivors) else 0,
        "n_survivors_latent_knn": int(survivors["in_channel_b"].sum()) if len(survivors) else 0,
        "survivors_table": survivors[
            [
                "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g", "bp_rp",
                "classifier_best_class_name", "in_channel_b", "latent_nearest_anchor",
                "n_epochs_g", "g_second_dim", "g_max_dim", "n_faint_epochs", "n_faint_episodes",
                "seg_tau_dip_d", "bp_dip_med", "rp_dip_med", "delta_bprp_in_dip",
                "af_bls_period_d", "af_bls_sde", "lp_is_recurring_long_period",
                "vsx_type", "asassn_var_type", "simbad_otype", "stage2a_verdict",
            ]
        ].to_dict(orient="records") if len(survivors) else [],
    }
    (OUT_DIR / "wave2_stage2a_summary.json").write_text(
        json.dumps(sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )

    print("\n=== STAGE 2A COMPLETE ===", flush=True)
    print("Verdict counts:", verdict_counts, flush=True)
    if len(survivors):
        cols = [
            "source_id", "dec", "b", "phot_g_mean_mag", "abs_mag_g", "in_channel_b",
            "n_epochs_g", "g_second_dim", "n_faint_epochs", "bp_dip_med", "rp_dip_med",
            "af_bls_sde", "vsx_type", "simbad_otype", "stage2a_verdict"
        ]
        print(f"\nSurviving Stage 2A Candidates ({len(survivors)}):")
        print(survivors[cols].to_string(index=False))


if __name__ == "__main__":
    main()
