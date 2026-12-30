"""Unit tests for Project Eclipse-Ice (nihan-dipper-lab) core physics, scoring, and harness integrity."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nihan_dipper_lab.physics_dipper import (
    analyze_spherex_dust_ice_pah,
    audit_periodicity_alias_free,
    compute_chromatic_reddening_slope,
    compute_periodicity_metrics,
    is_sidereal_alias,
    planck_nu_shape,
    segment_rare_deep_dip,
)
from nihan_dipper_lab.scoring import compute_benchmark_score

ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = ROOT / "harness"
CD_DIR = ROOT / "cd_work"


def test_segment_rare_deep_dip_recovers_injected_event() -> None:
    rng = np.random.default_rng(7)
    mjd = np.sort(rng.uniform(58300.0, 60300.0, 260))
    mag = 15.0 + rng.normal(0.0, 0.015, len(mjd))
    # Inject a 1.8 mag, ~40 day dip centered at MJD 59200
    dip = 1.8 * np.exp(-0.5 * ((mjd - 59200.0) / 18.0) ** 2)
    mag += dip
    res = segment_rare_deep_dip(mjd, mag, np.full_like(mag, 0.015))
    assert res["has_dip"] is True
    assert 1.55 <= res["depth_mag"] <= 2.05
    assert 20.0 <= res["tau_dip_d"] <= 110.0
    assert res["quiescent_frac"] > 0.70
    assert res["skewness"] > 2.0


def test_segment_rare_deep_dip_rejects_flat_and_flare() -> None:
    rng = np.random.default_rng(11)
    mjd = np.sort(rng.uniform(58300.0, 60300.0, 200))
    mag_flat = 14.5 + rng.normal(0.0, 0.012, len(mjd))
    assert segment_rare_deep_dip(mjd, mag_flat)["has_dip"] is False

    # Brightening flare (negative mag excursion) must NOT trigger a dip
    mag_flare = mag_flat - 1.5 * np.exp(-0.5 * ((mjd - 59100.0) / 8.0) ** 2)
    res_f = segment_rare_deep_dip(mjd, mag_flare)
    assert res_f["has_dip"] is False
    assert res_f["skewness"] < -1.0


def test_periodicity_detects_eclipsing_binary() -> None:
    rng = np.random.default_rng(19)
    mjd = np.sort(rng.uniform(58300.0, 60200.0, 320))
    period = 4.25
    phase = ((mjd - 58300.0) % period) / period
    mag = 14.2 + rng.normal(0.0, 0.015, len(mjd)) + 0.9 * np.exp(-0.5 * ((phase - 0.5) / 0.03) ** 2)
    per = compute_periodicity_metrics(mjd, mag, np.full_like(mag, 0.015))
    assert per["bls_sde"] > 6.0


def test_alias_free_bls_distinguishes_aperiodic_dipper_from_eb() -> None:
    assert bool(is_sidereal_alias(np.array([0.9973, 0.5000, 1.0000])).all())
    assert not bool(is_sidereal_alias(np.array([4.25, 13.7])).any())

    rng = np.random.default_rng(42)
    # Ground-based nightly cadence (integer days + small nocturnal jitter) -> strong 1 d alias!
    nights = np.sort(rng.choice(np.arange(0, 1800), size=420, replace=False)).astype(float)
    mjd = 58300.0 + nights + rng.uniform(-0.08, 0.08, size=len(nights))
    err = np.full_like(mjd, 0.015)

    # 1. Single 70-day dusty disk eclipse on nightly cadence must NOT be vetoed as periodic EB
    mag_dip = 16.0 + rng.normal(0.0, 0.015, len(mjd)) + 1.2 * np.exp(-0.5 * ((mjd - 59200.0) / 22.0) ** 2)
    res_dip = audit_periodicity_alias_free(mjd, mag_dip, err, n_freq=8000)
    assert res_dip["is_true_periodic_eb"] is False
    assert res_dip["longest_dip_d"] >= 25.0

    # 2. True periodic EB (P = 4.25 d) MUST be vetoed with high per-cycle consistency
    phase = ((mjd - 58300.0) % 4.25) / 4.25
    mag_eb = 16.0 + rng.normal(0.0, 0.015, len(mjd)) + 1.0 * np.exp(-0.5 * ((phase - 0.5) / 0.025) ** 2)
    res_eb = audit_periodicity_alias_free(mjd, mag_eb, err, n_freq=8000)
    assert res_eb["is_true_periodic_eb"] is True
    assert res_eb["transit_consistency"] >= 0.60


def test_chromatic_reddening_slope_recovery() -> None:
    rng = np.random.default_rng(23)
    mjd = np.sort(rng.uniform(58300.0, 60100.0, 180))
    dip = 1.6 * np.exp(-0.5 * ((mjd - 59000.0) / 25.0) ** 2)
    mr = 15.0 + dip + rng.normal(0.0, 0.015, len(mjd))
    # True R_dip = d(g-r)/dr = 0.40
    mg = 15.8 + 1.40 * dip + rng.normal(0.0, 0.018, len(mjd))
    res = compute_chromatic_reddening_slope(mjd + 0.05, mg, mjd, mr, max_dt_days=1.0)
    assert np.isfinite(res["r_dip"])
    assert 0.30 <= res["r_dip"] <= 0.50


def test_spherex_dust_and_water_ice_detection() -> None:
    lam = np.concatenate([np.array([0.62, 1.235, 1.662, 2.159]), np.linspace(0.85, 4.90, 26)])
    f_star = 12.0 * planck_nu_shape(lam, 4500.0)
    # Pure photosphere -> low delta_bic_dust and low |z_305|
    res0 = analyze_spherex_dust_ice_pah(lam, f_star, 0.03 * f_star, teff_init_k=4500.0)
    assert res0["delta_bic_dust"] < 5.0
    assert abs(res0["z_305"]) < 1.5

    # Warm dust (600 K) + 3.05 um water ice (tau = 0.65)
    f_dust = 1.5 * f_star[np.argmin(np.abs(lam - 3.5))] * (
        planck_nu_shape(lam, 600.0) / planck_nu_shape(np.array([3.5]), 600.0)[0]
    )
    f_tot = (f_star + f_dust) * np.exp(-0.65 * np.exp(-0.5 * ((lam - 3.05) / 0.11) ** 2))
    res1 = analyze_spherex_dust_ice_pah(lam, f_tot, 0.03 * f_tot, teff_init_k=4500.0)
    assert res1["delta_bic_dust"] > 20.0
    assert res1["tau_305"] > 0.30
    assert res1["z_305"] > 3.0


def test_scoring_metric_exact_and_penalizes_fp() -> None:
    labels = pd.DataFrame(
        {
            "source_id": [1, 2, 3, 4],
            "is_true_dipper": [1, 1, 0, 0],
            "true_depth_mag": [1.5, 2.0, np.nan, np.nan],
            "true_tau_dip_d": [40.0, 120.0, np.nan, np.nan],
            "true_dust_ice_flag": [1, 0, 0, 0],
        }
    )
    perfect = pd.DataFrame(
        {
            "source_id": [1, 2, 3, 4],
            "prob_dipper": [0.99, 0.95, 0.02, 0.01],
            "pred_depth_mag": [1.5, 2.0, 0.0, 0.0],
            "pred_tau_dip_d": [40.0, 120.0, 0.0, 0.0],
            "pred_dust_ice_flag": [1, 0, 0, 0],
        }
    )
    m_perf = compute_benchmark_score(perfect, labels)
    assert pytest.approx(m_perf["score_S"], abs=1e-6) == 1.0
    assert m_perf["fpr_impostor"] == 0.0

    # Flip one negative to false positive -> strong penalty
    bad = perfect.copy()
    bad.loc[2, "prob_dipper"] = 0.85
    m_bad = compute_benchmark_score(bad, labels)
    assert m_bad["fpr_impostor"] == 0.5
    assert m_bad["score_S"] < m_perf["score_S"] - 0.30


def test_harness_lock_and_zero_holdout_leakage() -> None:
    lock_file = HARNESS_DIR / "harness_lock.sha256"
    assert lock_file.exists(), "harness_lock.sha256 missing"
    lines = [ln.strip() for ln in lock_file.read_text().splitlines() if ln.strip()]
    assert len(lines) == 5
    for ln in lines:
        expected_hex, fname = ln.split()
        h = hashlib.sha256((HARNESS_DIR / fname).read_bytes()).hexdigest()
        assert h == expected_hex, f"SHA-256 mismatch on {fname}"

    cat = pd.read_parquet(HARNESS_DIR / "benchmark_catalog.parquet")
    opt_meta = pd.read_parquet(CD_DIR / "dipper_opt_meta.parquet")
    opt_labels = pd.read_parquet(CD_DIR / "dipper_opt_labels.parquet")

    opt_sids = set(cat[cat["split"] == "opt"]["source_id"].astype(int))
    hold_sids = set(cat[cat["split"] == "holdout"]["source_id"].astype(int))
    assert len(opt_sids & hold_sids) == 0
    assert set(opt_meta["source_id"].astype(int)) == opt_sids
    assert set(opt_labels["source_id"].astype(int)) == opt_sids
    for forbidden in ("is_true_dipper", "cohort_role", "split", "true_depth_mag", "label_note"):
        assert forbidden not in opt_meta.columns
