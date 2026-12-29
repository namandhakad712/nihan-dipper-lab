"""Reduce parallel worker shards into the cryptographically locked 60/40 Project Eclipse-Ice benchmark harness.

Outputs:
  - harness/benchmark_catalog.parquet   (full 100% metadata + ground truth + split='opt'|'holdout')
  - harness/benchmark_lightcurves.npz   (real + injected multi-band light curves)
  - harness/benchmark_seds.parquet      (real + injected SPHEREx DR1 + 2MASS/WISE/Gaia SEDs)
  - harness/harness_lock.sha256         (SHA-256 checksums for all 5 locked harness files)
  - cd_work/dipper_opt_meta.parquet     (STRICT 60% opt split ONLY, zero truth columns)
  - cd_work/dipper_opt_lightcurves.npz  (STRICT 60% opt split ONLY)
  - cd_work/dipper_opt_seds.parquet     (STRICT 60% opt split ONLY)
  - cd_work/dipper_opt_labels.parquet   (STRICT 60% opt split ground truth for hidden scorer cell)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from harness.injection_suite import (
    inject_dip_into_lightcurve,
    inject_dust_ice_pah_into_sed,
    synthesize_gaia_vari_for_injected_dip,
)
from nihan_dipper_lab.physics_dipper import (
    BAND_LAM_UM,
    analyze_spherex_dust_ice_pah,
    mag_to_mjy,
    segment_rare_deep_dip,
)

MANIFEST_PATH = ROOT / "data" / "benchmark_manifest_raw.parquet"
HARNESS_DIR = ROOT / "harness"
CD_DIR = ROOT / "cd_work"

# Exact metadata feature columns exposed to solvers (STRICTLY NO ground-truth or role columns)
SOLVER_META_COLS = [
    "source_id",
    "ra",
    "dec",
    "l",
    "b",
    "parallax",
    "parallax_error",
    "parallax_over_error",
    "pmra",
    "pmdec",
    "phot_g_mean_mag",
    "bp_rp",
    "abs_mag_g",
    "ruwe",
    "ipd_frac_multi_peak",
    "ipd_gof_harmonic_amplitude",
    "teff",
    "distance_gspphot",
    "ebpminrp",
    "num_selected_g_fov",
    "time_duration_g_fov",
    "min_mag_g_fov",
    "max_mag_g_fov",
    "median_mag_g_fov",
    "range_mag_g_fov",
    "trimmed_range_mag_g_fov",
    "std_dev_mag_g_fov",
    "mad_mag_g_fov",
    "skewness_mag_g_fov",
    "kurtosis_mag_g_fov",
    "abbe_mag_g_fov",
    "iqr_mag_g_fov",
    "stetson_mag_g_fov",
    "median_mag_bp",
    "range_mag_bp",
    "median_mag_rp",
    "range_mag_rp",
    "phot_g_corr_ipd",
    "phot_g_corr_exf",
    "phot_g_scanangle_sig24",
    "phot_g_scanangle_ampl24_over_error",
    "phot_g_freq_sde",
    "J_mag",
    "J_err",
    "H_mag",
    "H_err",
    "Ks_mag",
    "Ks_err",
    "W1_mag",
    "W1_err",
    "W2_mag",
    "W2_err",
    "W3_mag",
    "W3_err",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards-dir", required=True, help="Directory containing 000..015 worker shard folders")
    args = ap.parse_args()

    shards_root = Path(args.shards_dir)
    manifest = pd.read_parquet(MANIFEST_PATH)

    status_parts = []
    sed_parts = []
    raw_lcs: Dict[str, np.ndarray] = {}

    for shard_dir in sorted(shards_root.iterdir()):
        if not shard_dir.is_dir():
            continue
        st_p = shard_dir / "status.parquet"
        sd_p = shard_dir / "seds.parquet"
        lc_p = shard_dir / "lightcurves.npz"
        if st_p.exists():
            status_parts.append(pd.read_parquet(st_p))
        if sd_p.exists():
            sd = pd.read_parquet(sd_p)
            if not sd.empty:
                sed_parts.append(sd)
        if lc_p.exists():
            with np.load(lc_p) as z:
                for k in z.files:
                    raw_lcs[k] = z[k]

    df_status = pd.concat(status_parts, ignore_index=True).drop_duplicates(subset=["source_id"])
    df_seds_raw = pd.concat(sed_parts, ignore_index=True) if sed_parts else pd.DataFrame(
        columns=["source_id", "origin", "band", "lambda_um", "flux_mjy", "flux_err_mjy", "edge_excess_ratio"]
    )
    df = manifest.merge(df_status.drop(columns=["cohort_role"]), on="source_id", how="inner")

    # Require every benchmark star to have real ZTF DR23 photometry (>= 25 epochs)
    # Keep famous anchor 420785642573832576 unconditionally
    keep_mask = (df["n_ztf_epochs"] >= 25) | (df["source_id"] == 420785642573832576)
    # Also filter out real_dippers whose ZTF light curve actually shows no dip at all (< 0.35 mag range)
    df = df[keep_mask].copy().reset_index(drop=True)

    # Group raw light curves by source_id -> band
    lc_by_sid: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    for key, arr in raw_lcs.items():
        sid_s, band, field = key.split("__")
        sid = int(sid_s)
        lc_by_sid.setdefault(sid, {}).setdefault(band, {})[
            "mag_err" if field == "err" else field
        ] = arr

    final_rows: List[Dict] = []
    final_lcs: Dict[str, np.ndarray] = {}
    final_sed_parts: List[pd.DataFrame] = []

    rng_flag = np.random.default_rng(202612)

    for _, r in df.iterrows():
        sid = int(r["source_id"])
        role = str(r["cohort_role"])
        bands = lc_by_sid.get(sid, {})
        if not bands:
            continue

        # Build combined SED for this star: real SPHEREx DR1 + 2MASS/AllWISE + Gaia G/BP/RP
        s_spx = df_seds_raw[df_seds_raw["source_id"] == sid].copy()
        extra_sed = []
        for bname, mcol, ecol in [
            ("J", "J_mag", "J_err"),
            ("H", "H_mag", "H_err"),
            ("Ks", "Ks_mag", "Ks_err"),
            ("W1", "W1_mag", "W1_err"),
            ("W2", "W2_mag", "W2_err"),
            ("W3", "W3_mag", "W3_err"),
        ]:
            mv = pd.to_numeric(r.get(mcol), errors="coerce")
            ev = pd.to_numeric(r.get(ecol), errors="coerce")
            if np.isfinite(mv):
                fm, fe = mag_to_mjy(bname, float(mv), float(ev) if np.isfinite(ev) else 0.04)
                extra_sed.append(
                    {
                        "source_id": sid,
                        "origin": "2MASS_AllWISE",
                        "band": bname,
                        "lambda_um": BAND_LAM_UM[bname],
                        "flux_mjy": fm,
                        "flux_err_mjy": fe,
                        "edge_excess_ratio": 0.0,
                    }
                )
        g_mv = pd.to_numeric(r.get("phot_g_mean_mag"), errors="coerce")
        if np.isfinite(g_mv):
            fm, fe = mag_to_mjy("G", float(g_mv), 0.03)
            extra_sed.append(
                {
                    "source_id": sid,
                    "origin": "Gaia_DR4",
                    "band": "G",
                    "lambda_um": BAND_LAM_UM["G"],
                    "flux_mjy": fm,
                    "flux_err_mjy": fe,
                    "edge_excess_ratio": 0.0,
                }
            )
        if extra_sed:
            s_comb = pd.concat([s_spx, pd.DataFrame(extra_sed)], ignore_index=True)
        else:
            s_comb = s_spx
        s_comb = s_comb.sort_values("lambda_um").reset_index(drop=True)

        teff_est = float(r["teff"]) if np.isfinite(pd.to_numeric(r.get("teff"), errors="coerce")) else 4500.0
        row_out = dict(r)

        if role == "injected_dipper":
            inj_seed = int(sid % 2_000_000_000)
            bands_inj, inj_truth = inject_dip_into_lightcurve(bands, seed=inj_seed)
            has_di = bool(rng_flag.random() < 0.72)
            s_inj, sed_truth = inject_dust_ice_pah_into_sed(s_comb, teff_est, seed=inj_seed, has_dust_ice_signature=has_di)
            row_out = synthesize_gaia_vari_for_injected_dip(row_out, inj_truth, seed=inj_seed)
            row_out["is_true_dipper"] = 1
            row_out["true_depth_mag"] = inj_truth["true_depth_mag"]
            row_out["true_tau_dip_d"] = inj_truth["true_tau_dip_d"]
            row_out["true_dust_ice_flag"] = sed_truth["true_dust_ice_flag"]
            row_out["true_r_dip"] = inj_truth["true_r_dip"]
            bands_use = bands_inj
            sed_use = s_inj
        elif role == "real_dipper":
            # Measure reference dip depth & duration on primary ZTF band; exclude stars that had zero dip in ZTF
            pband = "zr" if "zr" in bands and len(bands["zr"]["mjd"]) >= 20 else max(bands, key=lambda k: len(bands[k]["mjd"]))
            seg = segment_rare_deep_dip(bands[pband]["mjd"], bands[pband]["mag"], bands[pband]["mag_err"])
            if (sid != 420785642573832576) and (seg["depth_mag"] < 0.40):
                # Star was quiescent throughout ZTF DR23 -> skip so benchmark positives are genuinely observable
                continue
            sed_ana = analyze_spherex_dust_ice_pah(
                s_comb["lambda_um"].to_numpy(),
                s_comb["flux_mjy"].to_numpy(),
                s_comb["flux_err_mjy"].to_numpy(),
                teff_init_k=teff_est,
            )
            di_flag = int(
                (sed_ana["delta_bic_dust"] >= 12.0)
                or (sed_ana["z_305"] >= 3.0)
                or (sed_ana["z_pah_329"] >= 3.0)
                or (sed_ana["z_427"] >= 3.0)
            )
            row_out["is_true_dipper"] = 1
            row_out["true_depth_mag"] = float(seg["depth_mag"])
            row_out["true_tau_dip_d"] = float(seg["tau_dip_d"]) if seg["tau_dip_d"] > 0 else np.nan
            row_out["true_dust_ice_flag"] = di_flag
            row_out["true_r_dip"] = np.nan
            bands_use = bands
            sed_use = s_comb
        else:
            # Impostor (EB, LPV, rotator, AGN, flare, spurious, quiet)
            row_out["is_true_dipper"] = 0
            row_out["true_depth_mag"] = np.nan
            row_out["true_tau_dip_d"] = np.nan
            row_out["true_dust_ice_flag"] = 0
            row_out["true_r_dip"] = np.nan
            bands_use = bands
            sed_use = s_comb

        for b, arrs in bands_use.items():
            final_lcs[f"{sid}__{b}__mjd"] = arrs["mjd"]
            final_lcs[f"{sid}__{b}__mag"] = arrs["mag"]
            final_lcs[f"{sid}__{b}__err"] = arrs["mag_err"]
        if not sed_use.empty:
            final_sed_parts.append(sed_use)
        final_rows.append(row_out)

    cat = pd.DataFrame(final_rows).reset_index(drop=True)
    # Stratified 60% opt / 40% sealed holdout split by cohort_role (deterministic seed 42)
    # Force anchor 420785642573832576 into opt so solver development can inspect its recovery directly
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=42)
    strat_key = cat["cohort_role"].astype(str)
    # Guard against any role with < 2 members
    vc = strat_key.value_counts()
    strat_key = strat_key.where(strat_key.map(vc) >= 2, "other")
    opt_idx, hold_idx = next(splitter.split(cat, strat_key))
    cat["split"] = "holdout"
    cat.loc[opt_idx, "split"] = "opt"

    # Guarantee famous anchor 420785642573832576 is in opt (swap with another real_dipper if needed)
    anc_mask = cat["source_id"] == 420785642573832576
    if anc_mask.any() and cat.loc[anc_mask, "split"].iloc[0] == "holdout":
        swap_cands = cat[(cat["cohort_role"] == "real_dipper") & (cat["split"] == "opt") & (~anc_mask)]
        if not swap_cands.empty:
            cat.loc[anc_mask, "split"] = "opt"
            cat.loc[swap_cands.index[0], "split"] = "holdout"

    # Ensure all SOLVER_META_COLS exist
    for c in SOLVER_META_COLS:
        if c not in cat.columns:
            cat[c] = np.nan

    seds_all = pd.concat(final_sed_parts, ignore_index=True)

    HARNESS_DIR.mkdir(parents=True, exist_ok=True)
    CD_DIR.mkdir(parents=True, exist_ok=True)

    cat.to_parquet(HARNESS_DIR / "benchmark_catalog.parquet", index=False)
    np.savez_compressed(HARNESS_DIR / "benchmark_lightcurves.npz", **final_lcs)
    seds_all.to_parquet(HARNESS_DIR / "benchmark_seds.parquet", index=False)

    # Export STRICT 60% optimization split ONLY for Computational Discovery storage
    opt_cat = cat[cat["split"] == "opt"].copy().reset_index(drop=True)
    opt_sids = set(opt_cat["source_id"].astype(int).tolist())
    opt_meta = opt_cat[SOLVER_META_COLS].copy()
    opt_labels = opt_cat[
        ["source_id", "is_true_dipper", "true_depth_mag", "true_tau_dip_d", "true_dust_ice_flag"]
    ].copy()
    opt_seds = seds_all[seds_all["source_id"].isin(opt_sids)].copy().reset_index(drop=True)
    opt_lcs = {k: v for k, v in final_lcs.items() if int(k.split("__")[0]) in opt_sids}

    opt_meta.to_parquet(CD_DIR / "dipper_opt_meta.parquet", index=False)
    opt_labels.to_parquet(CD_DIR / "dipper_opt_labels.parquet", index=False)
    opt_seds.to_parquet(CD_DIR / "dipper_opt_seds.parquet", index=False)
    np.savez_compressed(CD_DIR / "dipper_opt_lightcurves.npz", **opt_lcs)

    # Verify ZERO holdout leakage into CD optimization files
    hold_sids = set(cat[cat["split"] == "holdout"]["source_id"].astype(int).tolist())
    assert len(opt_sids & hold_sids) == 0, "LEAKAGE: opt/holdout overlap!"
    assert set(opt_meta["source_id"].astype(int)) == opt_sids
    assert set(opt_seds["source_id"].astype(int)).issubset(opt_sids)
    assert all(int(k.split("__")[0]) in opt_sids for k in opt_lcs)
    for forbidden in ("is_true_dipper", "cohort_role", "split", "true_depth_mag", "label_note"):
        assert forbidden not in opt_meta.columns, f"LEAKAGE: {forbidden} in opt_meta!"

    # Write cryptographic lock file harness/harness_lock.sha256 (5/5 files)
    lock_files = [
        "benchmark_catalog.parquet",
        "benchmark_lightcurves.npz",
        "benchmark_seds.parquet",
        "injection_suite.py",
        "evaluate.py",
    ]
    lock_lines = []
    for fname in lock_files:
        digest = sha256_file(HARNESS_DIR / fname)
        lock_lines.append(f"{digest}  {fname}")
    (HARNESS_DIR / "harness_lock.sha256").write_text("\n".join(lock_lines) + "\n")

    summary = {
        "n_total": int(len(cat)),
        "n_opt": int(len(opt_cat)),
        "n_holdout": int(len(hold_sids)),
        "n_pos_total": int(cat["is_true_dipper"].sum()),
        "n_neg_total": int((cat["is_true_dipper"] == 0).sum()),
        "n_pos_opt": int(opt_cat["is_true_dipper"].sum()),
        "n_neg_opt": int((opt_cat["is_true_dipper"] == 0).sum()),
        "n_pos_holdout": int(cat[cat["split"] == "holdout"]["is_true_dipper"].sum()),
        "n_neg_holdout": int((cat[cat["split"] == "holdout"]["is_true_dipper"] == 0).sum()),
        "role_counts_by_split": pd.crosstab(cat["cohort_role"], cat["split"]).to_dict(),
        "n_sed_rows_total": int(len(seds_all)),
        "n_lc_arrays_total": int(len(final_lcs)),
        "anchor_420785642573832576_split": (
            str(cat.loc[cat["source_id"] == 420785642573832576, "split"].iloc[0])
            if (cat["source_id"] == 420785642573832576).any()
            else "missing"
        ),
    }
    (HARNESS_DIR / "harness_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== HARNESS FINALIZED & CRYPTOGRAPHICALLY LOCKED (5/5) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
