#!/usr/bin/env python3
"""Stage 1 All-Sky Gaia DR4 Extreme Dipper Sweep (Full-Sky HEALPix Slices + Low-Abbe Physics).

Queries gaiadr4.vari_summary uniformly across all 7 full-sky HEALPix source_id slices
(0 to 7e18) in two complementary physical regimes:
  - Coherent multi-transit / long-duration occultations (abbe <= 0.48, skew >= 1.2, range >= 0.45)
  - Ultra-flat sharp single-eclipse / ringed-planet dippers (mad <= 0.035, skew >= 2.5, range >= 0.55)
Then batch-enriches via primary-key indexes across gaiadr4.gaia_source, gaiadr4.spurious_signal,
and gaiadr4.vari_classifier_result, filtering to unscanned Galactic FGKM stars (M_G > 3.5,
G <= 16.5, parallax > 0.2, parallax_over_error > 5, clean spurious_signal, non-periodic classes).
"""
from __future__ import annotations

import concurrent.futures
import socket
import sys
import time
from pathlib import Path
from typing import List, Tuple

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

socket.setdefaulttimeout(60)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from nihan_dipper_lab.gaia_client import tap_query

VARI_COLS = (
    "source_id, num_selected_g_fov, time_duration_g_fov, min_mag_g_fov, max_mag_g_fov, "
    "median_mag_g_fov, range_mag_g_fov, trimmed_range_mag_g_fov, std_dev_mag_g_fov, "
    "mad_mag_g_fov, skewness_mag_g_fov, kurtosis_mag_g_fov, abbe_mag_g_fov, "
    "iqr_mag_g_fov, stetson_mag_g_fov, median_mag_bp, range_mag_bp, "
    "median_mag_rp, range_mag_rp"
)

GAIA_COLS = (
    "source_id, ra, dec, parallax, parallax_error, parallax_over_error, "
    "pmra, pmdec, phot_g_mean_mag, bp_rp, ruwe, ipd_frac_multi_peak, "
    "ipd_gof_harmonic_amplitude, teff, distance_gspphot, ebpminrp, "
    "phot_variable_flag, phot_variable_score, phot_variable_best_class"
)

SPUR_COLS = (
    "source_id, phot_g_corr_ipd, phot_g_corr_exf, phot_g_scanangle_sig24, "
    "phot_g_scanangle_ampl24_over_error, phot_g_freq_sde"
)

CLS_COLS = "source_id, classifier_best_class_name, classifier_best_class_prob"


def batch_query_parallel(
    table_name: str,
    source_ids: List[int],
    columns: str,
    chunk_size: int = 500,
    max_workers: int = 3,
    timeout: int = 60,
) -> pd.DataFrame:
    """Primary-key IN(...) batch query with gentle concurrency."""
    uniq = sorted({int(s) for s in source_ids})
    if not uniq:
        return pd.DataFrame()
    chunks = [uniq[i : i + chunk_size] for i in range(0, len(uniq), chunk_size)]

    def _run_chunk(idx_chunk: Tuple[int, List[int]]) -> pd.DataFrame:
        idx, ch = idx_chunk
        time.sleep(0.15 * (idx % max_workers))
        adql = f"SELECT {columns} FROM {table_name} WHERE source_id IN ({','.join(str(x) for x in ch)})"
        return tap_query(adql, timeout=timeout, max_retries=6)

    dfs: List[pd.DataFrame] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        for i, df in enumerate(ex.map(_run_chunk, enumerate(chunks)), 1):
            if not df.empty:
                dfs.append(df)
            if i % 10 == 0 or i == len(chunks):
                print(f"  [{table_name}] {i}/{len(chunks)} chunks done", flush=True)
    if not dfs:
        return pd.DataFrame()
    out = pd.concat(dfs, ignore_index=True)
    out["source_id"] = out["source_id"].astype(np.int64)
    return out.drop_duplicates(subset=["source_id"]).reset_index(drop=True)


def main() -> None:
    bench = pd.read_parquet(REPO / "harness/benchmark_catalog.parquet")
    bench_ids = set(bench["source_id"].astype(np.int64).tolist())
    print(f"Loaded {len(bench_ids)} benchmark source_ids to exclude.", flush=True)

    # 7 full-sky HEALPix slices (Gaia DR4 source_id spans 0 to ~6.92e18)
    slices = [(k * 10**18, (k + 1) * 10**18) for k in range(7)]
    queries: List[Tuple[str, str]] = []
    for k, (lo, hi) in enumerate(slices):
        # Coherent low-Abbe multi-band dippers (strongly suppresses random-phase short EBs!)
        queries.append((
            f"CoherentDip_H{k}",
            f"""
            SELECT TOP 2200 {VARI_COLS}
            FROM gaiadr4.vari_summary
            WHERE source_id >= {lo} AND source_id < {hi}
              AND median_mag_g_fov <= 16.5
              AND num_selected_g_fov >= 35
              AND time_duration_g_fov >= 1400
              AND range_mag_g_fov >= 0.45
              AND skewness_mag_g_fov >= 1.2
              AND mad_mag_g_fov <= 0.085
              AND abbe_mag_g_fov <= 0.48
              AND range_mag_bp >= 0.25
              AND range_mag_rp >= 0.20
            """,
        ))
        # Ultra-flat sharp single-eclipse / ringed-planet dippers
        queries.append((
            f"SharpFlatDip_H{k}",
            f"""
            SELECT TOP 1200 {VARI_COLS}
            FROM gaiadr4.vari_summary
            WHERE source_id >= {lo} AND source_id < {hi}
              AND median_mag_g_fov <= 16.5
              AND num_selected_g_fov >= 35
              AND time_duration_g_fov >= 1400
              AND range_mag_g_fov >= 0.55
              AND skewness_mag_g_fov >= 2.5
              AND mad_mag_g_fov <= 0.035
              AND abbe_mag_g_fov <= 0.72
              AND range_mag_bp >= 0.25
              AND range_mag_rp >= 0.20
            """,
        ))

    dfs: List[pd.DataFrame] = []
    for label, adql in queries:
        t0 = time.time()
        try:
            d = tap_query(adql, timeout=60, max_retries=4)
            print(f"[{label}] {len(d)} rows in {time.time() - t0:.1f}s", flush=True)
            if not d.empty:
                d["stratum"] = label
                dfs.append(d)
        except Exception as exc:
            print(f"[{label}] FAILED: {exc}", flush=True)
        time.sleep(0.6)

    if not dfs:
        raise RuntimeError("All Gaia DR4 HEALPix vari_summary queries failed!")

    vdf = pd.concat(dfs, ignore_index=True)
    vdf["source_id"] = vdf["source_id"].astype(np.int64)
    vdf = vdf.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    vdf = vdf[~vdf["source_id"].isin(bench_ids)].reset_index(drop=True)
    print(f"\nCombined unique unscanned all-sky vari_summary candidates: {len(vdf)}", flush=True)

    sids = vdf["source_id"].tolist()
    print(f"Batch-enriching gaiadr4.gaia_source for {len(sids)} IDs...", flush=True)
    gdf = batch_query_parallel("gaiadr4.gaia_source", sids, columns=GAIA_COLS, chunk_size=500, max_workers=3)
    for col in ["ra", "dec", "parallax", "parallax_error", "parallax_over_error", "phot_g_mean_mag", "bp_rp", "ruwe", "teff"]:
        gdf[col] = pd.to_numeric(gdf[col], errors="coerce")
    gdf["abs_mag_g"] = gdf["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(gdf["parallax"], 1e-4)) - 10.0

    # Keep Galactic FGKM stars (M_G > 3.5, well-measured parallax > 0.2, SNR > 5, G <= 16.5)
    gdf_fgkm = gdf[
        (gdf["parallax"] > 0.2)
        & (gdf["parallax_over_error"] > 5.0)
        & (gdf["abs_mag_g"] > 3.5)
        & (gdf["phot_g_mean_mag"] <= 16.5)
    ].copy().reset_index(drop=True)
    print(f"All-sky FGKM parallax-filtered candidates (M_G > 3.5, plx > 0.2, SNR > 5): {len(gdf_fgkm)}", flush=True)

    fgkm_ids = gdf_fgkm["source_id"].tolist()
    print(f"Batch-enriching gaiadr4.spurious_signal for {len(fgkm_ids)} IDs...", flush=True)
    sdf = batch_query_parallel("gaiadr4.spurious_signal", fgkm_ids, columns=SPUR_COLS, chunk_size=500, max_workers=3)

    print(f"Batch-enriching gaiadr4.vari_classifier_result for {len(fgkm_ids)} IDs...", flush=True)
    cdf = batch_query_parallel("gaiadr4.vari_classifier_result", fgkm_ids, columns=CLS_COLS, chunk_size=500, max_workers=3)

    df = gdf_fgkm.merge(vdf, on="source_id", how="inner")
    if not sdf.empty:
        df = df.merge(sdf, on="source_id", how="left")
    else:
        for c in ["phot_g_corr_ipd", "phot_g_corr_exf", "phot_g_scanangle_sig24", "phot_g_scanangle_ampl24_over_error", "phot_g_freq_sde"]:
            df[c] = np.nan
    if not cdf.empty:
        df = df.merge(cdf, on="source_id", how="left")
    else:
        df["classifier_best_class_name"] = None
        df["classifier_best_class_prob"] = np.nan

    df = df.drop_duplicates(subset=["source_id"]).reset_index(drop=True)

    for col in [
        "range_mag_g_fov", "trimmed_range_mag_g_fov", "mad_mag_g_fov",
        "skewness_mag_g_fov", "abbe_mag_g_fov", "range_mag_bp", "range_mag_rp",
        "phot_g_corr_ipd", "phot_g_corr_exf", "phot_g_scanangle_sig24",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ipd_ok = df["phot_g_corr_ipd"].isna() | (df["phot_g_corr_ipd"].abs() < 0.45)
    exf_ok = df["phot_g_corr_exf"].isna() | (df["phot_g_corr_exf"].abs() < 0.45)
    sig24_ok = df["phot_g_scanangle_sig24"].isna() | (df["phot_g_scanangle_sig24"] < 4.0)
    n_pre_spur = len(df)
    df = df[ipd_ok & exf_ok & sig24_ok].copy().reset_index(drop=True)
    print(f"After spurious_signal hygiene: {len(df)} / {n_pre_spur} FGKM candidates kept.", flush=True)

    print("Class breakdown inside clean unscanned FGKM pool:")
    print(df["classifier_best_class_name"].fillna("UNCLASSIFIED").value_counts().head(25).to_string())

    exclude_cls = {
        "ECL", "LPV", "RR", "CEP", "DSCT_GDOR_SXPHE", "CV", "SN", "AGN",
        "EP", "WD", "RS", "SOLAR_LIKE", "S", "ACYG", "SPB", "BCEP", "ELL", "RCB",
    }
    df_clean = df[~df["classifier_best_class_name"].fillna("UNCLASSIFIED").isin(exclude_cls)].copy().reset_index(drop=True)

    sc = SkyCoord(ra=df_clean["ra"].to_numpy() * u.deg, dec=df_clean["dec"].to_numpy() * u.deg, frame="icrs")
    df_clean["l"] = sc.galactic.l.deg
    df_clean["b"] = sc.galactic.b.deg

    df_clean["dip_priority_score"] = (
        df_clean["range_mag_g_fov"].clip(upper=4.0)
        * df_clean["skewness_mag_g_fov"].clip(lower=0.5, upper=8.0)
        / (df_clean["mad_mag_g_fov"].clip(lower=0.008) + 0.015)
        * (1.0 - df_clean["abbe_mag_g_fov"].clip(0.0, 0.98))
    )
    df_clean["ztf_footprint"] = (df_clean["dec"] > -28.0).astype(int)
    df_clean = df_clean.sort_values(["dip_priority_score"], ascending=False).reset_index(drop=True)

    out_dir = REPO / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "allsky_gaia_dr4_fgkm_allclasses.parquet", index=False)
    df_clean.to_parquet(out_dir / "allsky_gaia_dr4_dipper_pool.parquet", index=False)

    n_north = int((df_clean["dec"] > -28.0).sum())
    n_south = int((df_clean["dec"] <= -28.0).sum())
    n_unclass = int(df_clean["classifier_best_class_name"].isna().sum())
    n_yso = int((df_clean["classifier_best_class_name"] == "YSO").sum())
    print(f"\n=== FULL-SKY CLEAN NON-PERIODIC FGKM POOL SAVED: N={len(df_clean)} ===", flush=True)
    print(f"  ZTF North/Eq (dec > -28): {n_north} | South (dec <= -28): {n_south} | UNCLASSIFIED: {n_unclass} | YSO: {n_yso}", flush=True)
    print("  Galactic |b| > 10 deg (isolated/off-plane):", int((df_clean["b"].abs() > 10.0).sum()), flush=True)
    print("Clean class breakdown:")
    print(df_clean["classifier_best_class_name"].fillna("UNCLASSIFIED").value_counts().to_string())

    cols_show = [
        "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g",
        "range_mag_g_fov", "trimmed_range_mag_g_fov", "mad_mag_g_fov",
        "skewness_mag_g_fov", "abbe_mag_g_fov", "range_mag_bp", "range_mag_rp",
        "classifier_best_class_name", "dip_priority_score",
    ]
    print("\nTop 35 Full-Sky Clean Dipper Candidates:")
    print(df_clean[cols_show].head(35).to_string(index=False))


if __name__ == "__main__":
    main()
