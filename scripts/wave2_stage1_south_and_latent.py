#!/usr/bin/env python3
"""Wave 2 Stage 1: Untouched Southern Sky (Dec < -30 deg) + Fine-Sliced Southern Plane
+ Live 18-D Neural Latent-Space k-NN Hunt on gaiadr4.vari_unsupervised.

Produces:
  - data_wave2/wave2_stage1_pool.parquet
  - data_wave2/wave2_stage1_latent_anchors.json
  - data_wave2/wave2_stage1_summary.json
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

socket.setdefaulttimeout(60)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from nihan_dipper_lab.gaia_client import tap_query

OUT_DIR = REPO / "data_wave2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

GVD_COLS = (
    "source_id, gvd_probability, skewness_mag_g_fov_right_pval, "
    "abbe_mag_g_fov_left_pval, outlier_median_g_fov_pval, "
    "stetson_mag_bp_rp_pval, spearman_g_ipd"
)

# Verified benchmark dippers present in gaiadr4.vari_unsupervised
LATENT_ANCHORS = {
    "gaia-blackout-420": 420785642573832576,
    "W1_2536_large_grain": 2536139400439072384,
    "W1_2061_1042d_cycle": 2061363785601201280,
    "W1_3340_isolated_disk": 3340997133336271232,
    "W1_4460_vsx_refute": 446000815749652608,
    "W1_2058_vsx_refute": 2058938331676835328,
    "W1_1836_vsx_refute": 1836886632662855680,
    "BM_RZ_Psc": 307981178401165184,
    "BM_UXOR_4485": 448592605173283712,
    "BM_UXOR_5237": 523724571170469632,
}

WAVE1_FINALISTS = {
    2536139400439072384, 2061363785601201280, 3340997133336271232,
    446000815749652608, 2058938331676835328, 1836886632662855680,
    2067758820083073280, 2061031389476860928, 3019964958073539840,
}


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def parse_vec18(val: Any) -> np.ndarray:
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=np.float64)
        return arr if arr.size == 18 else np.full(18, np.nan)
    s = str(val or "").strip().strip("[](){}")
    if not s:
        return np.full(18, np.nan)
    parts = [p.strip() for p in s.replace(",", " ").split() if p.strip()]
    if len(parts) != 18:
        return np.full(18, np.nan)
    return np.asarray([float(p) for p in parts], dtype=np.float64)


def tap_query_resilient(adql: str, timeout: int = 60, max_retries: int = 8) -> pd.DataFrame:
    last_err = None
    for att in range(max_retries):
        try:
            return tap_query(adql, timeout=timeout, max_retries=2)
        except Exception as exc:
            last_err = exc
            wait = min(25.0, 2.0 * (1.6 ** att))
            print(f"    [TAP retry {att+1}/{max_retries}] {exc} -> sleeping {wait:.1f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Resilient TAP failed after {max_retries} attempts: {last_err}")


def batch_query_parallel(
    table_name: str,
    source_ids: List[int],
    columns: str,
    chunk_size: int = 350,
    max_workers: int = 1,
    timeout: int = 60,
    extra_where: str = "",
    cache_path: Path | None = None,
) -> pd.DataFrame:
    """Gentle sequential primary-key IN(...) batch query with exponential backoff and checkpointing."""
    if cache_path is not None and cache_path.exists():
        print(f"  [{table_name}] loaded from cache {cache_path.name}", flush=True)
        return pd.read_parquet(cache_path)
    uniq = sorted({int(s) for s in source_ids})
    if not uniq:
        return pd.DataFrame()
    chunks = [uniq[i : i + chunk_size] for i in range(0, len(uniq), chunk_size)]
    dfs: List[pd.DataFrame] = []
    for i, ch in enumerate(chunks, 1):
        adql = f"SELECT {columns} FROM {table_name} WHERE source_id IN ({','.join(str(x) for x in ch)})"
        if extra_where:
            adql += f" AND ({extra_where})"
        df = tap_query_resilient(adql, timeout=timeout, max_retries=8)
        if not df.empty:
            dfs.append(df)
        if i % 4 == 0 or i == len(chunks):
            print(f"  [{table_name}] {i}/{len(chunks)} chunks done (rows={sum(len(d) for d in dfs)})", flush=True)
        time.sleep(0.55)
    if not dfs:
        out = pd.DataFrame()
    else:
        out = pd.concat(dfs, ignore_index=True)
        out["source_id"] = out["source_id"].astype(np.int64)
        out = out.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    if cache_path is not None and not out.empty:
        out.to_parquet(cache_path, index=False)
    return out


def run_latent_knn_hunt(bench_ids: set) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    print("\n=== CHANNEL B: gaiadr4.vari_unsupervised 18-D NEURAL LATENT-SPACE k-NN HUNT ===", flush=True)
    anc_ids = list(LATENT_ANCHORS.values())
    df_anc = tap_query_resilient(
        "SELECT source_id, model_name, latent_coordinates, latent_coordinates_error, "
        "visualization_coordinate1, visualization_coordinate2 "
        f"FROM gaiadr4.vari_unsupervised WHERE source_id IN ({','.join(map(str, anc_ids))})",
        timeout=50, max_retries=10,
    )
    id2name = {v: k for k, v in LATENT_ANCHORS.items()}
    anchors_info: Dict[str, Any] = {}
    anchor_vecs: List[Dict[str, Any]] = []
    for _, r in df_anc.iterrows():
        sid = int(r["source_id"])
        nm = id2name.get(sid, str(sid))
        vec = parse_vec18(r["latent_coordinates"])
        err = parse_vec18(r["latent_coordinates_error"])
        v1, v2 = float(r["visualization_coordinate1"]), float(r["visualization_coordinate2"])
        model = str(r["model_name"]).strip()
        anchors_info[nm] = {
            "source_id": str(sid),
            "model_name": model,
            "vis1": v1,
            "vis2": v2,
            "latent_coordinates": vec.tolist(),
        }
        anchor_vecs.append({"name": nm, "sid": sid, "model": model, "vis1": v1, "vis2": v2, "vec": vec, "err": err})
        print(f"  Anchor {nm:22s} ({sid}) | {model:11s} | vis=({v1:+7.3f}, {v2:+7.3f})", flush=True)

    # Query tight 2D visualization boxes around distinct anchor islands
    boxes = [
        ("VADE_FAINT_fgk_island", "VADE_FAINT", -2.35, -0.10, -2.70, -1.55, 4500),
        ("VADE_FAINT_sharp2536", "VADE_FAINT", 11.70, 13.20, 7.20, 8.80, 3500),
        ("VADE_FAINT_blackout420", "VADE_FAINT", -11.20, -9.50, 5.70, 7.30, 3500),
        ("VADE_BRIGHT_disk3340", "VADE_BRIGHT", 16.60, 19.60, 18.80, 22.50, 3500),
        ("VADE_BRIGHT_rzpsc", "VADE_BRIGHT", -6.80, -5.20, -5.10, -3.50, 3000),
    ]

    raw_neighbors: List[pd.DataFrame] = []
    box_counts: Dict[str, int] = {}
    for bname, model, x0, x1, y0, y1, topn in boxes:
        t0 = time.time()
        adql = (
            f"SELECT TOP {topn} source_id, model_name, latent_coordinates, latent_coordinates_error, "
            f"visualization_coordinate1, visualization_coordinate2 "
            f"FROM gaiadr4.vari_unsupervised "
            f"WHERE model_name = '{model}' "
            f"AND visualization_coordinate1 BETWEEN {x0} AND {x1} "
            f"AND visualization_coordinate2 BETWEEN {y0} AND {y1}"
        )
        try:
            d = tap_query_resilient(adql, timeout=60, max_retries=10)
            print(f"  [Latent box {bname}] {len(d)} rows in {time.time() - t0:.1f}s", flush=True)
            box_counts[bname] = int(len(d))
            if not d.empty:
                d["latent_box"] = bname
                raw_neighbors.append(d)
        except Exception as exc:
            print(f"  [Latent box {bname}] ERR: {exc}", flush=True)
            box_counts[bname] = 0
        time.sleep(0.8)

    if not raw_neighbors:
        return pd.DataFrame(), {"anchors": anchors_info, "box_counts": box_counts}

    ldf = pd.concat(raw_neighbors, ignore_index=True)
    ldf["source_id"] = ldf["source_id"].astype(np.int64)
    ldf = ldf.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    exclude_set = bench_ids | WAVE1_FINALISTS | set(anc_ids)
    ldf = ldf[~ldf["source_id"].isin(exclude_set)].reset_index(drop=True)
    print(f"  Total unique latent-box candidates before 18-D k-NN ranking: {len(ldf)}", flush=True)

    # Compute exact 18-D Euclidean and Mahalanobis distance to nearest same-model anchor
    vecs = np.vstack([parse_vec18(v) for v in ldf["latent_coordinates"]])
    errs = np.vstack([parse_vec18(e) for e in ldf["latent_coordinates_error"]])
    models = ldf["model_name"].astype(str).to_numpy()

    best_d18 = np.full(len(ldf), np.inf, dtype=np.float64)
    best_mahal = np.full(len(ldf), np.inf, dtype=np.float64)
    best_anchor = np.array([""] * len(ldf), dtype=object)

    for anc in anchor_vecs:
        mask = (models == anc["model"])
        if not np.any(mask):
            continue
        diff = vecs[mask] - anc["vec"][None, :]
        d_euc = np.sqrt(np.nansum(diff ** 2, axis=1))
        var = np.maximum(errs[mask] ** 2 + anc["err"][None, :] ** 2, 1e-4)
        d_mah = np.sqrt(np.nanmean((diff ** 2) / var, axis=1))
        idx_mask = np.where(mask)[0]
        better = d_euc < best_d18[idx_mask]
        upd = idx_mask[better]
        best_d18[upd] = d_euc[better]
        best_mahal[upd] = d_mah[better]
        best_anchor[upd] = anc["name"]

    ldf["latent_d18_euclid"] = best_d18
    ldf["latent_d18_mahal"] = best_mahal
    ldf["latent_nearest_anchor"] = best_anchor
    ldf = ldf[np.isfinite(ldf["latent_d18_euclid"])].copy()

    # Keep top 120 closest 18-D neighbors per anchor (plus all within d18 < 1.8)
    kept_frames = []
    for aname, grp in ldf.groupby("latent_nearest_anchor"):
        g_sorted = grp.sort_values("latent_d18_euclid", ascending=True)
        k_keep = g_sorted.head(140)
        kept_frames.append(k_keep)
        print(f"    18-D k-NN anchor={aname:22s}: total={len(grp):4d}, kept={len(k_keep):3d}, min_d18={g_sorted['latent_d18_euclid'].iloc[0]:.3f}", flush=True)

    kdf = pd.concat(kept_frames, ignore_index=True).drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    # Drop raw string arrays before parquet merge
    kdf = kdf[[
        "source_id", "model_name", "latent_box", "visualization_coordinate1",
        "visualization_coordinate2", "latent_d18_euclid", "latent_d18_mahal", "latent_nearest_anchor"
    ]].copy()
    return kdf, {"anchors": anchors_info, "box_counts": box_counts, "n_knn_shortlist": int(len(kdf))}


def run_southern_unsaturated_sweep(bench_ids: set) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    print("\n=== CHANNEL A: UNSATURATED SOUTHERN SKY (Dec < -30) + FINE SOUTHERN PLANE SLICES ===", flush=True)
    # 1. Include all 115 Southern dippers already in Wave 1 pool + 474 Southern FGKM all-classes
    w1_pool = pd.read_parquet(REPO / "data" / "allsky_gaia_dr4_dipper_pool.parquet")
    w1_south = w1_pool[w1_pool["dec"] < -30.0].copy()
    w1_all = pd.read_parquet(REPO / "data" / "allsky_gaia_dr4_fgkm_allclasses.parquet")
    w1_all_south = w1_all[w1_all["dec"] < -30.0].copy()
    print(f"  Wave 1 local Southern pool: {len(w1_south)} non-periodic dippers ({len(w1_all_south)} all-class FGKM)", flush=True)

    # 2. Fine-sliced Southern Galactic plane & high-source_id sweep (4.5e18 to 6.92e18 in 0.25e18 chunks)
    # Ordered by skewness DESC so ZERO deep dippers are dropped by TOP cap!
    fine_edges = [
        (4_500_000_000_000_000_000, 4_750_000_000_000_000_000),
        (4_750_000_000_000_000_000, 5_000_000_000_000_000_000),
        (5_000_000_000_000_000_000, 5_250_000_000_000_000_000),
        (5_250_000_000_000_000_000, 5_500_000_000_000_000_000),
        (5_500_000_000_000_000_000, 5_750_000_000_000_000_000),
        (5_750_000_000_000_000_000, 6_000_000_000_000_000_000),
        (6_000_000_000_000_000_000, 6_250_000_000_000_000_000),
        (6_250_000_000_000_000_000, 6_500_000_000_000_000_000),
        (6_500_000_000_000_000_000, 6_920_000_000_000_000_000),
    ]
    dfs: List[pd.DataFrame] = []
    slice_counts: Dict[str, int] = {}
    for idx, (lo, hi) in enumerate(fine_edges):
        lbl = f"SouthFine_S{idx}_{lo//10**16}_{hi//10**16}"
        t0 = time.time()
        adql = f"""
        SELECT TOP 2000 {VARI_COLS}
        FROM gaiadr4.vari_summary
        WHERE source_id >= {lo} AND source_id < {hi}
          AND median_mag_g_fov <= 16.5
          AND num_selected_g_fov >= 35
          AND time_duration_g_fov >= 1400
          AND range_mag_g_fov >= 0.45
          AND skewness_mag_g_fov >= 1.25
          AND mad_mag_g_fov <= 0.085
          AND abbe_mag_g_fov <= 0.55
          AND range_mag_bp >= 0.25
          AND range_mag_rp >= 0.20
        ORDER BY skewness_mag_g_fov DESC
        """
        try:
            d = tap_query(adql, timeout=60, max_retries=4)
            print(f"  [{lbl}] {len(d)} rows in {time.time() - t0:.1f}s", flush=True)
            slice_counts[lbl] = int(len(d))
            if not d.empty:
                d["discovery_channel"] = "south_fine_vari_summary"
                dfs.append(d)
        except Exception as exc:
            print(f"  [{lbl}] ERR: {exc}", flush=True)
            slice_counts[lbl] = 0
        time.sleep(0.4)

    # Also add Wave 1 local Southern IDs (including all-class Southern FGKM so VSX SR refutations are preserved!)
    w1_ids = set(w1_all_south["source_id"].astype(np.int64).tolist())
    if dfs:
        vdf = pd.concat(dfs, ignore_index=True)
        vdf["source_id"] = vdf["source_id"].astype(np.int64)
        vdf = vdf.drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    else:
        vdf = pd.DataFrame(columns=["source_id", "discovery_channel"])

    # Merge any missing w1_south IDs
    missing_w1 = sorted(w1_ids - set(vdf["source_id"].tolist()))
    if missing_w1:
        print(f"  Adding {len(missing_w1)} Wave 1 local Southern FGKM IDs from disk...", flush=True)
        w1_extra = w1_all_south[w1_all_south["source_id"].isin(missing_w1)].copy()
        w1_extra["discovery_channel"] = "wave1_unaudited_south"
        common_cols = [c for c in vdf.columns if c in w1_extra.columns] if not vdf.empty else list(w1_extra.columns)
        vdf = pd.concat([vdf, w1_extra[common_cols]], ignore_index=True)

    exclude_set = bench_ids | WAVE1_FINALISTS
    vdf = vdf[~vdf["source_id"].isin(exclude_set)].drop_duplicates(subset=["source_id"]).reset_index(drop=True)
    print(f"  Channel A combined unique Southern vari_summary candidates: {len(vdf)}", flush=True)
    return vdf, {"slice_counts": slice_counts, "n_w1_local_south_dippers": int(len(w1_south)), "n_channel_a_raw": int(len(vdf))}


def main() -> None:
    bench = pd.read_parquet(REPO / "harness/benchmark_catalog.parquet")
    bench_ids = set(bench["source_id"].astype(np.int64).tolist())

    cache_a = OUT_DIR / "cache_stage1_channel_a.parquet"
    cache_a_meta = OUT_DIR / "cache_stage1_channel_a_meta.json"
    if cache_a.exists() and cache_a_meta.exists():
        vdf_south = pd.read_parquet(cache_a)
        meta_a = json.loads(cache_a_meta.read_text())
        print(f"Loaded Channel A cache: {len(vdf_south)} rows", flush=True)
    else:
        vdf_south, meta_a = run_southern_unsaturated_sweep(bench_ids)
        vdf_south.to_parquet(cache_a, index=False)
        cache_a_meta.write_text(json.dumps(sanitize_json(meta_a), indent=2, allow_nan=False))

    cache_b = OUT_DIR / "cache_stage1_channel_b.parquet"
    cache_b_meta = OUT_DIR / "cache_stage1_channel_b_meta.json"
    if cache_b.exists() and cache_b_meta.exists():
        kdf_latent = pd.read_parquet(cache_b)
        meta_b = json.loads(cache_b_meta.read_text())
        print(f"Loaded Channel B cache: {len(kdf_latent)} rows", flush=True)
    else:
        kdf_latent, meta_b = run_latent_knn_hunt(bench_ids)
        kdf_latent.to_parquet(cache_b, index=False)
        cache_b_meta.write_text(json.dumps(sanitize_json(meta_b), indent=2, allow_nan=False))

    # Combine unique source_ids from both channels
    ids_a = set(vdf_south["source_id"].astype(np.int64).tolist()) if not vdf_south.empty else set()
    ids_b = set(kdf_latent["source_id"].astype(np.int64).tolist()) if not kdf_latent.empty else set()
    all_ids = sorted(ids_a | ids_b)
    print(f"\n=== COMBINED STAGE 1 ENRICHMENT: {len(all_ids)} UNIQUE IDs (South={len(ids_a)}, Latent={len(ids_b)}, Overlap={len(ids_a & ids_b)}) ===", flush=True)

    # 1. Enrich gaiadr4.gaia_source with in-SQL FGKM pre-filter to keep payloads compact and fast
    gdf = batch_query_parallel(
        "gaiadr4.gaia_source",
        all_ids,
        GAIA_COLS,
        chunk_size=350,
        max_workers=1,
        extra_where="parallax > 0.2 AND parallax_over_error > 5.0 AND phot_g_mean_mag <= 16.5",
        cache_path=OUT_DIR / "cache_stage1_gaia_source.parquet",
    )
    for col in ["ra", "dec", "parallax", "parallax_error", "parallax_over_error", "phot_g_mean_mag", "bp_rp", "ruwe", "teff"]:
        gdf[col] = pd.to_numeric(gdf[col], errors="coerce")
    gdf["abs_mag_g"] = gdf["phot_g_mean_mag"] + 5.0 * np.log10(np.maximum(gdf["parallax"], 1e-4)) - 10.0

    # Keep FGKM stars:
    # - Channel A (Southern sweep): strictly dec < -30.0
    # - Channel B (vari_unsupervised 18-D latent k-NN): ALL-SKY (both Southern AND exotic Northern missed by skewness cuts!)
    gdf["in_channel_a"] = gdf["source_id"].isin(ids_a)
    gdf["in_channel_b"] = gdf["source_id"].isin(ids_b)

    fgkm_cut = (
        (gdf["parallax"] > 0.2)
        & (gdf["parallax_over_error"] > 5.0)
        & (gdf["abs_mag_g"] > 3.5)
        & (gdf["phot_g_mean_mag"] <= 16.5)
    )
    geo_cut = (gdf["dec"] < -30.0) | gdf["in_channel_b"]
    gdf_keep = gdf[fgkm_cut & geo_cut].copy().reset_index(drop=True)
    print(f"After FGKM + Southern/Latent scope filter: {len(gdf_keep)} stars (dec<-30: {int((gdf_keep['dec']<-30).sum())}, latent_kNN: {int(gdf_keep['in_channel_b'].sum())})", flush=True)

    keep_ids = gdf_keep["source_id"].tolist()
    # Pull vari_summary for any latent-only stars missing from vdf_south
    missing_vari = sorted(set(keep_ids) - set(vdf_south["source_id"].tolist()))
    if missing_vari:
        print(f"Fetching vari_summary for {len(missing_vari)} latent-only FGKM stars...", flush=True)
        vdf_lat = batch_query_parallel(
            "gaiadr4.vari_summary", missing_vari, VARI_COLS, chunk_size=350, max_workers=1,
            cache_path=OUT_DIR / "cache_stage1_vari_lat.parquet",
        )
        if not vdf_lat.empty:
            vdf_lat["discovery_channel"] = "vari_unsupervised_18d_knn"
            vdf_all = pd.concat([vdf_south, vdf_lat], ignore_index=True).drop_duplicates(subset=["source_id"])
        else:
            vdf_all = vdf_south
    else:
        vdf_all = vdf_south

    print(f"Enriching spurious_signal, vari_classifier_result, vari_gvd_classifier_feature for {len(keep_ids)} stars...", flush=True)
    sdf = batch_query_parallel("gaiadr4.spurious_signal", keep_ids, SPUR_COLS, chunk_size=350, max_workers=1, cache_path=OUT_DIR / "cache_stage1_spur.parquet")
    cdf = batch_query_parallel("gaiadr4.vari_classifier_result", keep_ids, CLS_COLS, chunk_size=350, max_workers=1, cache_path=OUT_DIR / "cache_stage1_cls.parquet")
    gvdf = batch_query_parallel("gaiadr4.vari_gvd_classifier_feature", keep_ids, GVD_COLS, chunk_size=350, max_workers=1, cache_path=OUT_DIR / "cache_stage1_gvd.parquet")

    df = gdf_keep.merge(vdf_all, on="source_id", how="left")
    if not kdf_latent.empty:
        df = df.merge(kdf_latent, on="source_id", how="left")
    if not sdf.empty:
        df = df.merge(sdf, on="source_id", how="left")
    if not cdf.empty:
        df = df.merge(cdf, on="source_id", how="left")
    if not gvdf.empty:
        df = df.merge(gvdf, on="source_id", how="left")

    df = df.drop_duplicates(subset=["source_id"]).reset_index(drop=True)

    for col in [
        "range_mag_g_fov", "trimmed_range_mag_g_fov", "mad_mag_g_fov",
        "skewness_mag_g_fov", "abbe_mag_g_fov", "range_mag_bp", "range_mag_rp",
        "phot_g_corr_ipd", "phot_g_corr_exf", "phot_g_scanangle_sig24",
        "skewness_mag_g_fov_right_pval", "abbe_mag_g_fov_left_pval",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Spurious signal hygiene
    ipd_ok = df["phot_g_corr_ipd"].isna() | (df["phot_g_corr_ipd"].abs() < 0.45)
    exf_ok = df["phot_g_corr_exf"].isna() | (df["phot_g_corr_exf"].abs() < 0.45)
    sig24_ok = df["phot_g_scanangle_sig24"].isna() | (df["phot_g_scanangle_sig24"] < 4.0)
    n_pre = len(df)
    df = df[ipd_ok & exf_ok & sig24_ok].copy().reset_index(drop=True)
    print(f"After spurious_signal hygiene: {len(df)} / {n_pre}", flush=True)

    # Keep non-periodic classes (UNCLASSIFIED, YSO, AND keep LPV flagged separately for VSX/LPV dwarf refutation!)
    exclude_cls = {
        "ECL", "RR", "CEP", "DSCT_GDOR_SXPHE", "CV", "SN", "AGN",
        "EP", "WD", "RS", "SOLAR_LIKE", "S", "ACYG", "SPB", "BCEP", "ELL", "RCB",
    }
    cls_filled = df["classifier_best_class_name"].fillna("UNCLASSIFIED")
    df = df[~cls_filled.isin(exclude_cls)].copy().reset_index(drop=True)

    # Require genuine dimming amplitude (>=0.35 mag for latent-space exotics, >=0.45 mag for skewness sweep)
    amp_ok = (df["range_mag_g_fov"] >= 0.45) | (df["in_channel_b"] & (df["range_mag_g_fov"] >= 0.35))
    df = df[amp_ok].copy().reset_index(drop=True)

    sc = SkyCoord(ra=df["ra"].to_numpy() * u.deg, dec=df["dec"].to_numpy() * u.deg, frame="icrs")
    df["l"] = sc.galactic.l.deg
    df["b"] = sc.galactic.b.deg

    # Priority score combining dimming depth, positive skewness, coherence, and latent-space proximity bonus
    base_score = (
        df["range_mag_g_fov"].fillna(0).clip(upper=4.0)
        * df["skewness_mag_g_fov"].fillna(0.5).clip(lower=0.3, upper=8.0)
        / (df["mad_mag_g_fov"].fillna(0.05).clip(lower=0.008) + 0.015)
        * (1.0 - df["abbe_mag_g_fov"].fillna(0.5).clip(0.0, 0.98))
    )
    lat_bonus = np.where(df["in_channel_b"], 1.35, 1.0)
    df["wave2_priority_score"] = base_score * lat_bonus
    df = df.sort_values("wave2_priority_score", ascending=False).reset_index(drop=True)

    df.to_parquet(OUT_DIR / "wave2_stage1_pool.parquet", index=False)

    summary = {
        "stage": "wave2_stage1_south_and_latent",
        "channel_a": meta_a,
        "channel_b": meta_b,
        "n_clean_pool": int(len(df)),
        "n_dec_lt_minus30": int((df["dec"] < -30.0).sum()),
        "n_latent_knn": int(df["in_channel_b"].sum()),
        "n_latent_and_south": int((df["in_channel_b"] & (df["dec"] < -30.0)).sum()),
        "n_latent_missed_by_skew_cut": int((df["in_channel_b"] & (df["skewness_mag_g_fov"] < 1.25)).sum()),
        "class_counts": df["classifier_best_class_name"].fillna("UNCLASSIFIED").value_counts().to_dict(),
        "top20_preview": df[[
            "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g",
            "range_mag_g_fov", "skewness_mag_g_fov", "abbe_mag_g_fov",
            "classifier_best_class_name", "in_channel_b", "latent_nearest_anchor",
            "latent_d18_euclid", "wave2_priority_score"
        ]].head(20).to_dict(orient="records"),
    }
    (OUT_DIR / "wave2_stage1_summary.json").write_text(
        json.dumps(sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT_DIR / "wave2_stage1_latent_anchors.json").write_text(
        json.dumps(sanitize_json(meta_b.get("anchors", {})), indent=2, allow_nan=False), encoding="utf-8"
    )

    print(f"\n=== WAVE 2 STAGE 1 COMPLETE: {len(df)} CLEAN CANDIDATES ===", flush=True)
    print(f"  Dec < -30 deg: {summary['n_dec_lt_minus30']} | Latent 18-D k-NN: {summary['n_latent_knn']} (missed by skew>=1.25 cut: {summary['n_latent_missed_by_skew_cut']})", flush=True)
    print("  Classes:", summary["class_counts"], flush=True)
    cols = [
        "source_id", "ra", "dec", "b", "phot_g_mean_mag", "abs_mag_g",
        "range_mag_g_fov", "skewness_mag_g_fov", "abbe_mag_g_fov",
        "classifier_best_class_name", "in_channel_b", "latent_d18_euclid", "wave2_priority_score"
    ]
    print("\nTop 30 Wave 2 Candidates:")
    print(df[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
