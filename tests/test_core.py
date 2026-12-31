"""Unit tests for Project Eclipse-Ice (nihan-dipper-lab) core physics, scoring, and harness integrity."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nihan_dipper_lab.physics_dipper import (
    analyze_spherex_dust_ice_pah,
    audit_long_period_recurrence,
    audit_periodicity_alias_free,
    ccm89_a_lambda_over_av,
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


def test_long_period_recurrence_detects_1040d_cycle() -> None:
    rng = np.random.default_rng(104)
    mjd = np.sort(rng.uniform(57000.0, 61000.0, 650))
    dm = rng.normal(0.0, 0.02, len(mjd))
    for t_c in (57780.0, 58820.0, 59860.0, 60900.0):
        dm += 0.9 * np.exp(-0.5 * ((mjd - t_c) / 28.0) ** 2)
    lp = audit_long_period_recurrence(mjd, dm, p_min_d=180.0, p_max_d=2500.0)
    assert lp["lp_n_episodes"] == 4
    assert lp["lp_is_recurring_long_period"] is True
    assert 990.0 <= lp["lp_linear_ephemeris_p_d"] <= 1090.0
    assert lp["lp_rayleigh_r"] >= 0.90

    # Single isolated eclipse must NOT trigger recurring long-period flag
    dm_one = rng.normal(0.0, 0.02, len(mjd)) + 1.1 * np.exp(-0.5 * ((mjd - 59200.0) / 30.0) ** 2)
    lp_one = audit_long_period_recurrence(mjd, dm_one, p_min_d=180.0, p_max_d=2500.0)
    assert lp_one["lp_is_recurring_long_period"] is False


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


def test_spherex_ccm89_extinction_prevents_false_dust_and_recovers_av() -> None:
    # Check CCM89 normalization at V (0.55 um) and IR bands
    kv = float(ccm89_a_lambda_over_av(np.array([0.55]))[0])
    kj = float(ccm89_a_lambda_over_av(np.array([1.235]))[0])
    kw1 = float(ccm89_a_lambda_over_av(np.array([3.353]))[0])
    assert abs(kv - 1.0) < 0.02
    assert 0.25 <= kj <= 0.32
    assert 0.04 <= kw1 <= 0.08

    lam = np.concatenate([np.array([0.504, 0.622, 0.762, 1.235, 1.662, 2.159, 3.353, 4.603]), np.linspace(0.80, 4.90, 40)])
    k_lam = ccm89_a_lambda_over_av(lam)

    # 1. Pure 6700 K F-star with heavy A_V = 3.0 mag foreground extinction (ZERO warm dust)
    f_reddened = 15.0 * planck_nu_shape(lam, 6700.0) * (10.0 ** (-0.4 * 3.0 * k_lam))
    res_pure = analyze_spherex_dust_ice_pah(
        lam, f_reddened, 0.03 * f_reddened, teff_init_k=6700.0, av_max=5.0, teff_prior_k=6700.0, teff_prior_sigma_k=300.0
    )
    assert res_pure["delta_bic_dust"] < 5.0
    assert 2.6 <= res_pure["av_fit_h0"] <= 3.4
    assert 6200.0 <= res_pure["teff_h0_k"] <= 7200.0

    # 2. Same reddened 6700 K star (A_V = 2.5 mag) PLUS genuine 900 K warm dust disk
    f_star_i = 15.0 * planck_nu_shape(lam, 6700.0)
    f_dust_i = 2.2 * f_star_i[np.argmin(np.abs(lam - 3.5))] * (
        planck_nu_shape(lam, 900.0) / planck_nu_shape(np.array([3.5]), 900.0)[0]
    )
    f_disk = (f_star_i + f_dust_i) * (10.0 ** (-0.4 * 2.5 * k_lam))
    res_disk = analyze_spherex_dust_ice_pah(
        lam, f_disk, 0.03 * f_disk, teff_init_k=6700.0, av_max=5.0, teff_prior_k=6700.0, teff_prior_sigma_k=300.0
    )
    assert res_disk["delta_bic_dust"] > 20.0
    assert 2.0 <= res_disk["av_fit_h1"] <= 3.0
    assert 700.0 <= res_disk["t_dust_k"] <= 1150.0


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


def test_strict_rfc8259_json_no_nan() -> None:
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]

    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"Illegal non-RFC-8259 JSON constant: {token}")

    checked = 0
    for rel_dir in ("docs", "data", "findings", "findings_wave2"):
        root = repo_root / rel_dir
        if not root.exists():
            continue
        for json_path in sorted(root.rglob("*.json")):
            text = json_path.read_text(encoding="utf-8")
            json.loads(text, parse_constant=_reject_non_finite)
            checked += 1

    assert checked >= 8, f"Expected at least 8 JSON files checked, got {checked}"

