"""Parallel worker (run_parallel_command) to fetch real SNAD ZTF DR23 + NASA SPHEREx DR1 + 2MASS/AllWISE
data for a shard of the Project Eclipse-Ice benchmark manifest."""
from __future__ import annotations

import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd

socket.setdefaulttimeout(25)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nihan_dipper_lab.lightcurve_client import fetch_snad_ztf_lightcurve
from nihan_dipper_lab.spherex_client import fetch_2mass_allwise_irsa, fetch_spherex_spectrum

MANIFEST_PATH = ROOT / "data" / "benchmark_manifest_raw.parquet"


def main() -> None:
    idx = int(os.environ.get("VMPARALLEL_INSTANCE_INDEX", "0"))
    total = int(os.environ.get("VMPARALLEL_TOTAL_INSTANCES", "1"))
    out_dir = Path(os.environ.get("VMPARALLEL_INSTANCE_DIR", str(ROOT / "data" / "bench_shards" / f"{idx:03d}")))
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(MANIFEST_PATH)
    shard = df.iloc[idx::total].copy().reset_index(drop=True)
    print(f"[worker {idx:02d}/{total:02d}] Processing {len(shard)} benchmark stars -> {out_dir}")

    lc_dict = {}
    sed_rows = []
    status_rows = []

    for i, row in shard.iterrows():
        sid = int(row["source_id"])
        ra = float(row["ra"])
        dec = float(row["dec"])
        role = str(row["cohort_role"])

        # 1. Fetch real SNAD ZTF DR23 multi-band light curve
        ztf = fetch_snad_ztf_lightcurve(ra, dec, radius_arcsec=2.5, timeout=20, max_retries=3)
        n_ztf = int(ztf.get("n_epochs_total", 0))
        if n_ztf > 0:
            for band, bdata in ztf["bands"].items():
                lc_dict[f"{sid}__{band}__mjd"] = np.asarray(bdata["mjd"], dtype=np.float64)
                lc_dict[f"{sid}__{band}__mag"] = np.asarray(bdata["mag"], dtype=np.float64)
                lc_dict[f"{sid}__{band}__err"] = np.asarray(bdata["mag_err"], dtype=np.float64)

        # 2. Fetch real 2MASS + AllWISE photometry
        ir = fetch_2mass_allwise_irsa(ra, dec, radius_arcsec=4.0, timeout=18)

        # 3. Fetch real NASA SPHEREx DR1 spectrophotometry (3 frames/det, oversampling D4/D5 for H2O/PAH/CO2)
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
        except Exception as exc:
            print(f"  [worker {idx:02d}] SPHEREx err on {sid}: {exc}")

        rec = {
            "source_id": sid,
            "cohort_role": role,
            "ztf_status": ztf.get("status", "unknown"),
            "n_ztf_epochs": n_ztf,
            "n_spherex_pts": n_spx,
        }
        rec.update(ir)
        status_rows.append(rec)

    np.savez_compressed(out_dir / "lightcurves.npz", **lc_dict)
    pd.DataFrame(sed_rows).to_parquet(out_dir / "seds.parquet", index=False)
    pd.DataFrame(status_rows).to_parquet(out_dir / "status.parquet", index=False)

    n_good_ztf = sum(1 for r in status_rows if r["n_ztf_epochs"] >= 20)
    n_good_spx = sum(1 for r in status_rows if r["n_spherex_pts"] >= 6)
    print(
        f"[worker {idx:02d}/{total:02d}] DONE: {len(status_rows)} stars | "
        f"ZTF>=20: {n_good_ztf} | SPHEREx>=6: {n_good_spx}"
    )


if __name__ == "__main__":
    main()
