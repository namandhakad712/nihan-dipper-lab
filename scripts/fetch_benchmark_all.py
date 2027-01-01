"""Multi-threaded, per-star checkpointed harvester for the 197-star Project Eclipse-Ice benchmark.

Fetches real SNAD ZTF DR23 (zg/zr/zi), 2MASS/AllWISE (IRSA TAP), and NASA SPHEREx DR1
EPSF spectrophotometry (D1-D6, dense D4/D5 for H2O ice / PAH / CO2) for all 197 stars,
writing unified shard output compatible with scripts/finalize_harness.py.
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

socket.setdefaulttimeout(25)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nihan_dipper_lab.lightcurve_client import fetch_snad_ztf_lightcurve
from nihan_dipper_lab.spherex_client import fetch_2mass_allwise_irsa, fetch_spherex_spectrum

MANIFEST_PATH = ROOT / "data" / "benchmark_manifest_raw.parquet"
STAR_CACHE = Path(tempfile.gettempdir()) / "bench_stars_v1"
SHARD_OUT = Path(tempfile.gettempdir()) / "bench_shards_v1" / "000"


def fetch_one_star(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    sid = int(row_dict["source_id"])
    ra = float(row_dict["ra"])
    dec = float(row_dict["dec"])
    role = str(row_dict["cohort_role"])

    meta_p = STAR_CACHE / f"{sid}_meta.json"
    lc_p = STAR_CACHE / f"{sid}_lc.npz"
    sed_p = STAR_CACHE / f"{sid}_sed.parquet"

    if meta_p.exists() and lc_p.exists() and sed_p.exists():
        return json.loads(meta_p.read_text())

    # 1. SNAD ZTF DR23
    ztf = fetch_snad_ztf_lightcurve(ra, dec, radius_arcsec=2.5, timeout=20, max_retries=3)
    n_ztf = int(ztf.get("n_epochs_total", 0))
    lc_dict: Dict[str, np.ndarray] = {}
    if n_ztf > 0:
        for band, bdata in ztf["bands"].items():
            lc_dict[f"{sid}__{band}__mjd"] = np.asarray(bdata["mjd"], dtype=np.float64)
            lc_dict[f"{sid}__{band}__mag"] = np.asarray(bdata["mag"], dtype=np.float64)
            lc_dict[f"{sid}__{band}__err"] = np.asarray(bdata["mag_err"], dtype=np.float64)

    # 2. IRSA 2MASS + AllWISE
    ir = fetch_2mass_allwise_irsa(ra, dec, radius_arcsec=4.0, timeout=18)

    # 3. NASA SPHEREx DR1 EPSF spectrum (3 frames/det, dense D4/D5)
    sed_rows: List[Dict[str, Any]] = []
    n_spx = 0
    try:
        spx_df = fetch_spherex_spectrum(
            ra, dec, max_per_detector=3, dense_ice_pah=True, cutout_arcsec=30, timeout=22
        )
        if not spx_df.empty:
            n_spx = int(len(spx_df))
            for _, sr in spx_df.iterrows():
                sed_rows.append(
                    {
                        "source_id": sid,
                        "origin": "SPHEREx_DR1",
                        "band": str(sr.get("band_name", f"D{sr.get('detector', 0)}")),
                        "lambda_um": float(sr["lambda_um"]),
                        "flux_mjy": float(sr["flux_mjy"]),
                        "flux_err_mjy": float(sr["flux_err_mjy"]),
                        "edge_excess_ratio": float(sr.get("edge_excess_ratio", 0.0)),
                    }
                )
    except Exception:
        pass

    rec = {
        "source_id": sid,
        "cohort_role": role,
        "ztf_status": ztf.get("status", "unknown"),
        "n_ztf_epochs": n_ztf,
        "n_spherex_pts": n_spx,
    }
    rec.update(ir)

    np.savez_compressed(lc_p, **lc_dict)
    pd.DataFrame(
        sed_rows,
        columns=["source_id", "origin", "band", "lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio"],
    ).to_parquet(sed_p, index=False)
    meta_p.write_text(json.dumps(rec))
    return rec


def main() -> None:
    t0 = time.time()
    STAR_CACHE.mkdir(parents=True, exist_ok=True)
    SHARD_OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(MANIFEST_PATH)
    rows = df[["source_id", "ra", "dec", "cohort_role"]].to_dict("records")
    print(f"Harvesting SNAD ZTF DR23 + 2MASS/AllWISE + SPHEREx DR1 for {len(rows)} benchmark stars (8 workers)...")

    status_rows: List[Dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(fetch_one_star, r) for r in rows]
        for f in as_completed(futs):
            rec = f.result()
            status_rows.append(rec)
            done += 1
            if done % 20 == 0 or done == len(rows):
                n_ztf_ok = sum(1 for x in status_rows if x["n_ztf_epochs"] >= 25)
                n_spx_ok = sum(1 for x in status_rows if x["n_spherex_pts"] >= 6)
                print(
                    f"  [{done:3d}/{len(rows)}] {time.time() - t0:6.1f}s | "
                    f"ZTF>=25: {n_ztf_ok} | SPHEREx>=6: {n_spx_ok}"
                )

    # Combine per-star caches into unified shard directory for finalize_harness.py
    lc_all: Dict[str, np.ndarray] = {}
    sed_parts: List[pd.DataFrame] = []
    for rec in status_rows:
        sid = int(rec["source_id"])
        with np.load(STAR_CACHE / f"{sid}_lc.npz") as z:
            for k in z.files:
                lc_all[k] = z[k]
        sd = pd.read_parquet(STAR_CACHE / f"{sid}_sed.parquet")
        if not sd.empty:
            sed_parts.append(sd)

    np.savez_compressed(SHARD_OUT / "lightcurves.npz", **lc_all)
    pd.concat(sed_parts, ignore_index=True).to_parquet(SHARD_OUT / "seds.parquet", index=False)
    pd.DataFrame(status_rows).to_parquet(SHARD_OUT / "status.parquet", index=False)
    print(f"Unified shard saved in {time.time() - t0:.1f}s -> {SHARD_OUT}")


if __name__ == "__main__":
    main()
