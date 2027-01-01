"""Resilient, disk-cached real-star Gaia DR4 benchmark manifest builder.

Caches every TAP query to a temporary cache directory (dipper_bench_cache) and uses
lean candidate pools (~700 IDs -> only 2 chunks per enrichment table) with polite spacing
so ESA Gaia DR4 TAP never rate-limits.
"""
from __future__ import annotations

import socket
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from nihan_dipper_lab.gaia_client import query_table_batch, tap_query

socket.setdefaulttimeout(25)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(tempfile.gettempdir()) / "dipper_bench_cache"
OUT_MANIFEST = ROOT / "data" / "benchmark_manifest_raw.parquet"
VIZIER_CFA_URL = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def cached_tap(name: str, adql: str, timeout: int = 50, sleep_after: float = 2.5) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = tap_query(adql, timeout=timeout, max_retries=8)
    df.to_parquet(p, index=False)
    time.sleep(sleep_after)
    return df


def cached_batch(name: str, table: str, sids: List[int], cols: str) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = query_table_batch(table, sids, cols, chunk_size=380, timeout=60, sleep_between=2.5)
    df.to_parquet(p, index=False)
    time.sleep(2.5)
    return df


def fetch_vsx_confirmed_dippers() -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = CACHE_DIR / "vsx_dippers.parquet"
    if p.exists():
        return pd.read_parquet(p)

    rows: List[Dict] = [
        {"source_id": 420785642573832576, "cohort_role": "real_dipper", "label_note": "gaia-blackout-420"}
    ]
    coords: List[tuple[str, float, float]] = []
    for vtype in ("UXOR", "DIP"):
        params = urllib.parse.urlencode(
            {
                "-source": "B/vsx/vsx",
                "Type": vtype,
                "DEJ2000": ">-25",
                "max": "9..16.5",
                "-out": "Name,Type,RAJ2000,DEJ2000,max,min",
                "-out.max": "30",
                "-out.form": "Tab-Separated-Values",
            }
        )
        try:
            req = urllib.request.Request(
                f"{VIZIER_CFA_URL}?{params}", headers={"User-Agent": "nihan-dipper-lab/0.1"}
            )
            with urllib.request.urlopen(req, timeout=20) as r:
                txt = r.read().decode("utf-8", errors="ignore")
            lines = [ln for ln in txt.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("-")]
            if len(lines) >= 3:
                hdr = [h.strip() for h in lines[0].split("\t")]
                for ln in lines[2:]:
                    cols = [c.strip() for c in ln.split("\t")]
                    if len(cols) == len(hdr):
                        rec = dict(zip(hdr, cols))
                        try:
                            coords.append((f"VSX_{vtype}:{rec['Name']}", float(rec["RAJ2000"]), float(rec["DEJ2000"])))
                        except Exception:
                            pass
        except Exception as exc:
            print(f"  [warn] VizieR VSX {vtype} query failed: {exc}")

    coords = coords[:35]
    if coords:
        or_clauses = [
            f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.5f}, {dec:.5f}, 0.0014)) = 1"
            for _, ra, dec in coords
        ]
        adql = (
            "SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source "
            "WHERE (" + " OR ".join(or_clauses) + ") AND phot_g_mean_mag BETWEEN 8.5 AND 18.0"
        )
        df_m = tap_query(adql, timeout=45, max_retries=8)
        time.sleep(2.5)
        seen = {420785642573832576}
        for name, ra, dec in coords:
            if df_m.empty:
                break
            d2 = ((df_m["ra"] - ra) * np.cos(np.deg2rad(dec))) ** 2 + (df_m["dec"] - dec) ** 2
            ib = int(np.argmin(d2))
            if float(np.sqrt(d2.iloc[ib]) * 3600.0) <= 4.0:
                sid = int(df_m.iloc[ib]["source_id"])
                if sid not in seen:
                    seen.add(sid)
                    rows.append({"source_id": sid, "cohort_role": "real_dipper", "label_note": name})

    out = pd.DataFrame(rows)
    out.to_parquet(p, index=False)
    return out


def main() -> None:
    t0 = time.time()
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    seed_parts: List[pd.DataFrame] = []

    print("[1/5] Fetching VSX UXOR/DIP stars + Gaia DR4 420785642573832576...")
    df_fam = fetch_vsx_confirmed_dippers()
    print(f"      {len(df_fam)} confirmed dippers ({time.time() - t0:.1f}s)")
    seed_parts.append(df_fam)

    print("[2/5] Fetching Gaia DR4 pools (YSO, quiet, EB, LPV, ROT, AGN, FLARE, SPURIOUS)...")
    pool_queries = [
        ("yso_pool", "SELECT TOP 150 source_id FROM gaiadr4.vari_yso"),
        (
            "quiet_pool",
            "SELECT TOP 180 source_id FROM gaiadr4.vari_summary "
            "WHERE median_mag_g_fov BETWEEN 12.2 AND 15.8 "
            "AND range_mag_g_fov BETWEEN 0.025 AND 0.11 "
            "AND mad_mag_g_fov <= 0.015 "
            "AND num_selected_g_fov >= 55 "
            "AND time_duration_g_fov >= 1650",
        ),
        ("impostor_eb", "SELECT TOP 80 source_id FROM gaiadr4.vari_eclipsing_binary"),
        ("impostor_lpv", "SELECT TOP 70 source_id FROM gaiadr4.vari_long_period_variable"),
        ("impostor_rot", "SELECT TOP 70 source_id FROM gaiadr4.vari_rotation_modulation"),
        ("impostor_agn", "SELECT TOP 70 source_id FROM gaiadr4.vari_agn"),
        (
            "impostor_flare",
            "SELECT TOP 60 source_id FROM gaiadr4.vari_summary "
            "WHERE median_mag_g_fov BETWEEN 12.0 AND 16.5 "
            "AND range_mag_g_fov >= 0.45 "
            "AND skewness_mag_g_fov <= -2.2 "
            "AND num_selected_g_fov >= 50",
        ),
        (
            "impostor_spurious",
            "SELECT TOP 75 source_id FROM gaiadr4.spurious_signal "
            "WHERE phot_g_corr_ipd > 0.70 OR phot_g_corr_exf > 0.70",
        ),
    ]
    for role, q in pool_queries:
        dq = cached_tap(f"pool_{role}", q, timeout=50, sleep_after=2.5)
        print(f"      {role}: {len(dq)} IDs")
        seed_parts.append(
            pd.DataFrame(
                {
                    "source_id": dq["source_id"].astype(int),
                    "cohort_role": role,
                    "label_note": role,
                }
            )
        )

    df_seed = pd.concat(seed_parts, ignore_index=True).drop_duplicates(subset=["source_id"], keep="first").reset_index(drop=True)
    all_sids = df_seed["source_id"].astype(int).tolist()
    print(f"[3/5] Batch-enriching {len(all_sids)} unique Gaia DR4 stars across 4 Gaia tables...")

    gs_cols = (
        "source_id, ra, dec, parallax, parallax_error, parallax_over_error, pmra, pmdec, "
        "phot_g_mean_mag, bp_rp, ruwe, ipd_frac_multi_peak, ipd_gof_harmonic_amplitude, "
        "teff, distance_gspphot, ebpminrp, phot_variable_flag, phot_variable_score, phot_variable_best_class"
    )
    vs_cols = (
        "source_id, num_selected_g_fov, time_duration_g_fov, min_mag_g_fov, max_mag_g_fov, "
        "median_mag_g_fov, range_mag_g_fov, trimmed_range_mag_g_fov, std_dev_mag_g_fov, "
        "mad_mag_g_fov, skewness_mag_g_fov, kurtosis_mag_g_fov, abbe_mag_g_fov, iqr_mag_g_fov, "
        "stetson_mag_g_fov, median_mag_bp, range_mag_bp, median_mag_rp, range_mag_rp"
    )
    sp_cols = (
        "source_id, phot_g_corr_ipd, phot_g_corr_exf, phot_g_scanangle_sig24, "
        "phot_g_scanangle_ampl24_over_error, phot_g_freq_sde"
    )
    vc_cols = "source_id, classifier_best_class_name, classifier_best_class_prob"

    df_gs = cached_batch("enrich_gs", "gaiadr4.gaia_source", all_sids, gs_cols)
    df_vs = cached_batch("enrich_vs", "gaiadr4.vari_summary", all_sids, vs_cols)
    df_sp = cached_batch("enrich_sp", "gaiadr4.spurious_signal", all_sids, sp_cols)
    df_vc = cached_batch("enrich_vc", "gaiadr4.vari_classifier_result", all_sids, vc_cols)
    print(f"      Enriched: gs={len(df_gs)}, vs={len(df_vs)}, sp={len(df_sp)}, vc={len(df_vc)}")

    df = df_seed.merge(df_gs, on="source_id", how="inner")
    df = df.merge(df_vs, on="source_id", how="left")
    df = df.merge(df_sp, on="source_id", how="left")
    df = df.merge(df_vc, on="source_id", how="left")

    sc = SkyCoord(ra=df["ra"].to_numpy(dtype=float) * u.deg, dec=df["dec"].to_numpy(dtype=float) * u.deg, frame="icrs")
    df["l"] = sc.galactic.l.deg
    df["b"] = sc.galactic.b.deg
    plx = pd.to_numeric(df["parallax"], errors="coerce")
    gmag = pd.to_numeric(df["phot_g_mean_mag"], errors="coerce")
    df["abs_mag_g"] = np.where(plx > 0.05, gmag + 5.0 * np.log10(np.maximum(plx, 1e-4)) - 10.0, np.nan)

    df = df[df["dec"] > -27.5].copy().reset_index(drop=True)

    print("[4/5] Selecting balanced benchmark cohort in ZTF footprint...")
    selected_parts = []

    d_fam = df[(df["cohort_role"] == "real_dipper") & (df["phot_g_mean_mag"].between(8.5, 18.8))].copy()
    selected_parts.append(d_fam)

    d_yso = df[
        (df["cohort_role"] == "yso_pool")
        & (df["dec"] > -25.0)
        & (df["phot_g_mean_mag"].between(10.5, 17.5))
        & (df["range_mag_g_fov"].fillna(0) >= 0.45)
        & (df["skewness_mag_g_fov"].fillna(-9) >= 0.6)
        & (df["parallax"].fillna(0) > 0.2)
        & (df["parallax_over_error"].fillna(0) > 5.0)
        & (df["phot_g_corr_ipd"].fillna(0).abs() < 0.45)
        & (df["phot_g_corr_exf"].fillna(0).abs() < 0.45)
    ].sort_values("range_mag_g_fov", ascending=False).head(18).copy()
    d_yso["cohort_role"] = "real_dipper"
    selected_parts.append(d_yso)

    d_q = df[
        (df["cohort_role"] == "quiet_pool")
        & (df["dec"] > -25.0)
        & (df["abs_mag_g"] > 3.5)
        & (df["parallax"].fillna(0) > 0.5)
        & (df["parallax_over_error"].fillna(0) > 10.0)
        & (df["ruwe"].fillna(9) < 1.35)
        & (df["ipd_frac_multi_peak"].fillna(0) <= 2)
        & (df["phot_g_corr_ipd"].fillna(0).abs() < 0.35)
        & (df["phot_g_corr_exf"].fillna(0).abs() < 0.35)
    ].copy()
    d_q = d_q.sample(n=min(82, len(d_q)), random_state=42).reset_index(drop=True)
    n_inj = min(64, max(0, len(d_q) - 16))
    d_q.loc[: n_inj - 1, "cohort_role"] = "injected_dipper"
    d_q.loc[n_inj:, "cohort_role"] = "impostor_quiet"
    selected_parts.append(d_q)

    impostor_specs = [
        ("impostor_eb", 26, (df["phot_g_mean_mag"].between(10.5, 17.5)) & (df["range_mag_g_fov"].fillna(0) >= 0.30)),
        ("impostor_lpv", 20, (df["phot_g_mean_mag"].between(10.0, 17.0)) & (df["range_mag_g_fov"].fillna(0) >= 0.45)),
        ("impostor_rot", 18, (df["phot_g_mean_mag"].between(11.0, 17.2)) & (df["range_mag_g_fov"].fillna(0) >= 0.10)),
        ("impostor_agn", 18, (df["phot_g_mean_mag"].between(13.0, 19.0)) & (df["range_mag_g_fov"].fillna(0) >= 0.20)),
        ("impostor_flare", 14, (df["phot_g_mean_mag"].between(11.0, 18.0)) & (df["range_mag_g_fov"].fillna(0) >= 0.30)),
        ("impostor_spurious", 20, (df["phot_g_mean_mag"].between(11.0, 17.5)) & (df["range_mag_g_fov"].fillna(0) >= 0.15)),
    ]
    for role, cap, cond in impostor_specs:
        sub = df[(df["cohort_role"] == role) & (df["dec"] > -25.0) & cond].copy()
        if len(sub) < cap // 2:
            sub = df[(df["cohort_role"] == role) & (df["dec"] > -25.0) & (df["phot_g_mean_mag"].between(10.0, 19.0))].copy()
        sub = sub.sort_values("range_mag_g_fov", ascending=False, na_position="last").head(cap)
        selected_parts.append(sub)

    manifest = pd.concat(selected_parts, ignore_index=True).drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    manifest.to_parquet(OUT_MANIFEST, index=False)
    print(f"[5/5] DONE in {time.time() - t0:.1f}s -> Saved {len(manifest)} benchmark stars to {OUT_MANIFEST}")
    print(manifest["cohort_role"].value_counts().to_string())


if __name__ == "__main__":
    main()
