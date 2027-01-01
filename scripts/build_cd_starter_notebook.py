"""Build the validated three-section nbformat 4.5 CD starter notebook for Project Eclipse-Ice.

Writes cd_work/eclipse_ice_cd_starter.ipynb using nbformat.v4 with unique cell IDs,
DATA_DIR via os.environ.get("CD_DATA_DIR", "/data/input"), abstract DipperDetector contract,
and strict # [exclude_from_prompt] scoring cell isolation.
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT_NB = ROOT / "cd_work" / "eclipse_ice_cd_starter.ipynb"

BRIEF_MD = r"""# Project Eclipse-Ice: Multi-Archive Circumstellar Dusty-Disk & Cold-Ice Dipper Discovery

## Scientific Objective
Design a generalizable, physically grounded astrophysical detector that identifies **deep, rare, aperiodic circumstellar dusty-disk occultations and ringed-exoplanet eclipses** in multi-archive optical time-domain photometry and infrared spectrophotometry while rejecting astrophysical and instrumental impostors with near-zero false-positive rate.

Every example in the optimization cohort (`112` stars) is a **real ESA Gaia DR4 star** paired with real **SNAD ZTF DR23** multi-band optical light curves (`zg`, `zr`, `zi`), **2MASS/AllWISE** broadband photometry, and **NASA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\mathrm{m}$) EPSF-weighted spectrophotometry:
- **Positive targets (`48` stars)**: `11` real confirmed disk-occultation dippers (including the proof-of-concept benchmark Gaia DR4 `420785642573832576` / `gaia-blackout-420`, AAVSO VSX UXor/DIP stars, and Gaia DR4 YSO dippers) plus `37` physically realistic chromatic dusty-disk + warm-dust/ice/PAH occultations injected onto real quiet main-sequence FGKM stars (preserving exact real ZTF cadences, seasonal gaps, and SPHEREx wavelength grids). Roughly 70% of true dippers carry warm dust or $3.05\,\mu\mathrm{m}$ $\mathrm{H_2O}$ ice / $3.29\,\mu\mathrm{m}$ PAH / $4.27\,\mu\mathrm{m}$ $\mathrm{CO_2}$ ice signatures (`true_dust_ice_flag = 1`), while ~30% are cold grey optically thick rings without IR spectral excess (`true_dust_ice_flag = 0`).
- **Negative impostors (`64` stars across seven hard classes)**:
  1. **Eclipsing Binaries (`14` stars)**: deep, positively skewed eclipses with flat baselines, distinguishable by strict periodicity under Box Least Squares (BLS) / phase-folding / Lomb-Scargle searches.
  2. **Gaia Spurious-Signal Artifacts (`11` stars)**: large Gaia DR4 variability ranges caused by scan-angle, crowding, or Image Parameter Determination (`phot_g_corr_ipd`, `phot_g_corr_exf`, `phot_g_scanangle_sig24`), while independent ZTF photometry stays flat or discordant.
  3. **Spotted Rotators (`10` stars)**: quasi-sinusoidal lower-amplitude modulation without rare deep dimming excursions.
  4. **Quiet FGKM Field Stars (`10` stars)**: flat baselines with noise-only scatter.
  5. **Flaring Stars (`8` stars)**: large optical excursions with **negative** magnitude skewness (brief brightenings rather than dips).
  6. **Active Galactic Nuclei / Quasars (`6` stars)**: aperiodic variability + red infrared continuum, but extragalactic (low/insignificant Gaia parallax) and continuously stochastic.
  7. **Dusty Long-Period Variables / AGB Miras (`5` stars)**: deep dimming AND real circumstellar warm-dust infrared excess, but luminous giants ($M_G \lesssim 2$), continuously variable, and quasi-periodic on 100–600 d timescales.

## Staged Data & Runtime Environment
Execution runs on CPU (`8` vCPUs, `32 GB` RAM) with no internet access. All input files are staged read-only under `DATA_DIR`:
1. `DATA_DIR / "dipper_opt_meta.parquet"` (`112` rows, `52` columns):
   - Astrometry & photometry: `source_id`, `ra`, `dec`, `l`, `b`, `parallax`, `parallax_error`, `parallax_over_error`, `pmra`, `pmdec`, `phot_g_mean_mag`, `bp_rp`, `abs_mag_g`, `ruwe`, `ipd_frac_multi_peak`, `ipd_gof_harmonic_amplitude`, `teff`, `distance_gspphot`, `ebpminrp`
   - Gaia DR4 66-month `vari_summary`: `num_selected_g_fov`, `time_duration_g_fov`, `min_mag_g_fov`, `max_mag_g_fov`, `median_mag_g_fov`, `range_mag_g_fov`, `trimmed_range_mag_g_fov`, `std_dev_mag_g_fov`, `mad_mag_g_fov`, `skewness_mag_g_fov`, `kurtosis_mag_g_fov`, `abbe_mag_g_fov`, `iqr_mag_g_fov`, `stetson_mag_g_fov`, `median_mag_bp`, `range_mag_bp`, `median_mag_rp`, `range_mag_rp`
   - Gaia DR4 `spurious_signal`: `phot_g_corr_ipd`, `phot_g_corr_exf`, `phot_g_scanangle_sig24`, `phot_g_scanangle_ampl24_over_error`, `phot_g_freq_sde`
   - 2MASS & AllWISE magnitudes/errors: `J_mag`, `J_err`, `H_mag`, `H_err`, `Ks_mag`, `Ks_err`, `W1_mag`, `W1_err`, `W2_mag`, `W2_err`, `W3_mag`, `W3_err`
2. `DATA_DIR / "dipper_opt_lightcurves.npz"`:
   - Keyed by `"{source_id}__{band}__{field}"` (`band` in `{"zg", "zr", "zi"}`, `field` in `{"mjd", "mag", "err"}`), pre-loaded into `LC_DICT[source_id][band]`.
3. `DATA_DIR / "dipper_opt_seds.parquet"`:
   - Columns: `source_id`, `origin` (`SPHEREx_DR1`, `2MASS_AllWISE`, `Gaia_DR4`), `band`, `lambda_um`, `flux_mjy`, `flux_err_mjy`, `edge_excess_ratio`, pre-grouped into `SED_BY_SID[source_id]`.
   - Note: Real SPHEREx DR1 vs. 2MASS/WISE cross-calibration can differ by ~8–12%; include a systematic flux floor when testing for warm dust excess.

## Interface Contract & Evaluation Metric
Implement a subclass `MyDipperDetector(DipperDetector)` whose `predict(meta_df, lc_dict, sed_by_sid)` returns a `pd.DataFrame` with one row per `source_id` in `meta_df` and exact columns:
- `source_id` (`int64`)
- `prob_dipper` (`float` in `[0.0, 1.0]`, threshold `0.50`)
- `pred_depth_mag` (`float >= 0.0`, estimated peak dimming depth $\Delta m$ in mag)
- `pred_tau_dip_d` (`float >= 0.0`, estimated primary dip duration $\tau_{\mathrm{dip}}$ in days)
- `pred_dust_ice_flag` (`int` in `{0, 1}`: `1` if the SED exhibits warm circumstellar dust excess, $3.05\,\mu\mathrm{m}$ $\mathrm{H_2O}$ ice absorption, $3.29\,\mu\mathrm{m}$ PAH emission, or $4.27\,\mu\mathrm{m}$ $\mathrm{CO_2}$ ice absorption; `0` otherwise)

The single maximized objective is:
$$\mathcal{S} = 0.50\,\mathrm{PR\text{-}AUC} + 0.35\,F_{0.5} + 0.15\,\mathrm{ParamRecovery}_{(\Delta m, \tau_{\mathrm{dip}}, \mathrm{dust/ice})} - 0.50\,\mathrm{FPR}_{\mathrm{impostor}}$$
A trivial constant predictor (`prob_dipper = 0.0` or `0.5`) scores $\mathcal{S} \approx 0.10\text{--}0.22$.

## Promising Scientific Directions
- **Multi-band flat-baseline dip segmentation & shape fitting**: jointly analyze `zr`, `zg`, and `zi` to recover peak depth $\Delta m$, FWHM/ingress-egress duration $\tau_{\mathrm{dip}}$ (accounting for cadence gaps), quiescent baseline flatness, and cross-band simultaneous dimming confirmation.
- **High-resolution periodicity veto**: dense phase-folded Box Least Squares (BLS) over `0.25–120 d`, Lomb-Scargle, phase-dispersion minimization (PDM), and harmonic/eclipse-repetition tests to eliminate detached Algol EBs and Miras without hurting single-event aperiodic dippers.
- **Multi-archive Gaia-ZTF consistency & chromatic dust slope**: verify Gaia `vari_summary` vs. ZTF dip consistency (eliminating Gaia `spurious_signal` IPD/EXF artifacts) and measure chromatic reddening $R_{\mathrm{dip}} = \mathrm{d}(g-r)/\mathrm{d}r$ during dimming epochs.
- **Physical SPHEREx DR1 + 2MASS/WISE continuum & ice/PAH inference**: compare single-star Planck photosphere vs. Star + Warm Dust blackbody ($\Delta\mathrm{BIC}_{\mathrm{dust}}$ with cross-calibration floor) plus local anchor continuum modeling around $3.05\,\mu\mathrm{m}$ ($\mathrm{H_2O}$ ice), $3.29\,\mu\mathrm{m}$ (PAH), and $4.27\,\mu\mathrm{m}$ ($\mathrm{CO_2}$ ice).
- **Strict physical generalization**: never hardcode `source_id` or sky-coordinate rules; the winning detector will be audited by a physicist and evaluated once on a sealed 40% holdout split and an unseen all-sky Gaia DR4 sweep.
"""

SETUP_MD = "## Setup"

SETUP_CODE = """%pip install -q numpy pandas scipy scikit-learn pyarrow

import os
import pathlib
import tempfile
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd

DATA_DIR = pathlib.Path(os.environ.get("CD_DATA_DIR", "/data/input"))
OUTPUT_DIR = pathlib.Path(os.environ.get("CD_OUTPUT_DIR") or (pathlib.Path(tempfile.gettempdir()) / "cd_output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

META_DF = pd.read_parquet(DATA_DIR / "dipper_opt_meta.parquet")
SEDS_DF = pd.read_parquet(DATA_DIR / "dipper_opt_seds.parquet")

LC_DICT = {}
with np.load(DATA_DIR / "dipper_opt_lightcurves.npz") as z:
    for key in z.files:
        sid_s, band, field = key.split("__")
        LC_DICT.setdefault(int(sid_s), {}).setdefault(band, {})[field] = z[key]

SED_BY_SID = {
    int(sid): grp.sort_values("lambda_um").reset_index(drop=True)
    for sid, grp in SEDS_DF.groupby("source_id")
}


class DipperDetector(ABC):
    @abstractmethod
    def predict(
        self,
        meta_df: pd.DataFrame,
        lc_dict: dict,
        sed_by_sid: dict,
    ) -> pd.DataFrame:
        \"\"\"Return DataFrame with source_id, prob_dipper, pred_depth_mag, pred_tau_dip_d, pred_dust_ice_flag.\"\"\"


print(
    f"Loaded {len(META_DF)} stars, {len(LC_DICT)} light-curve bundles, "
    f"{len(SEDS_DF)} SED points from {DATA_DIR}"
)
"""

MUTABLE_CODE = """import numpy as np
import pandas as pd
from scipy.signal import lombscargle


def _planck_shape(lam_um: np.ndarray, teff_k: float) -> np.ndarray:
    c2 = 14387.76877
    x = np.clip(c2 / np.maximum(lam_um * teff_k, 1e-3), 1e-4, 500.0)
    b = (1.0 / np.maximum(lam_um, 1e-3) ** 3) / np.expm1(x)
    x0 = np.clip(c2 / (1.65 * teff_k), 1e-4, 500.0)
    b0 = (1.0 / (1.65 ** 3)) / np.expm1(x0)
    return b / max(float(b0), 1e-30)


def _segment_dip_simple(mjd: np.ndarray, mag: np.ndarray, err: np.ndarray) -> dict:
    ok = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(err)
    mjd, mag, err = mjd[ok], mag[ok], err[ok]
    if len(mjd) < 12:
        return {"depth": 0.0, "tau": 0.0, "qfrac": 0.0, "n_dip": 0, "skew": 0.0, "abbe": 1.0, "ls_norm": 0.0}
    order = np.argsort(mjd)
    mjd, mag, err = mjd[order], mag[order], err[order]

    q70 = float(np.percentile(mag, 70.0))
    bright = mag <= q70
    m0 = float(np.median(mag[bright]))
    sig0 = max(float(1.4826 * np.median(np.abs(mag[bright] - m0))), 0.008)
    thresh = max(0.35, 5.5 * sig0)
    in_dip = (mag - m0) > thresh
    qfrac = float(np.mean(~in_dip))
    std_m = float(np.std(mag))
    skew = float(np.mean(((mag - np.mean(mag)) / std_m) ** 3)) if std_m > 1e-6 else 0.0
    var_m = float(np.var(mag))
    abbe = float(0.5 * np.mean(np.diff(mag) ** 2) / var_m) if var_m > 1e-9 else 1.0

    idx = np.where(in_dip)[0]
    best_ev = []
    if len(idx) >= 2:
        events = []
        cur = [int(idx[0])]
        for k in idx[1:]:
            k = int(k)
            prev = cur[-1]
            between = mag[prev + 1 : k]
            ret = bool(np.any((between - m0) < 0.4 * thresh)) if len(between) > 0 else False
            if (mjd[k] - mjd[prev] <= 45.0) and (not ret):
                cur.append(k)
            else:
                events.append(cur)
                cur = [k]
        events.append(cur)
        valid = [e for e in events if len(e) >= 3]
        if valid:
            best_ev = max(valid, key=lambda e: float(np.max(mag[e] - m0)) * np.sqrt(len(e)))

    if best_ev:
        depth = float(np.max(mag[best_ev] - m0))
        tau = max(float(mjd[best_ev[-1]] - mjd[best_ev[0]]), 5.0)
        n_dip = len(best_ev)
    else:
        depth = float(max(0.0, np.percentile(mag, 98.0) - m0))
        tau = 0.0
        n_dip = int(np.sum(in_dip))

    # Baseline Lomb-Scargle check (TODO: add high-resolution BLS & PDM to kill detached Algol EBs)
    t0 = mjd - mjd[0]
    span = float(t0[-1])
    ls_norm = 0.0
    if span > 15.0 and std_m > 1e-4:
        freqs = np.geomspace(1.0 / min(400.0, 0.7 * span), 1.0 / 0.3, 1200)
        y = (mag - np.mean(mag)) / std_m
        pgram = lombscargle(t0, y, 2.0 * np.pi * freqs, precenter=True, normalize=True)
        ls_norm = float(np.nanmax(pgram)) if len(pgram) > 0 else 0.0

    return {
        "depth": depth,
        "tau": tau,
        "qfrac": qfrac,
        "n_dip": n_dip,
        "skew": skew,
        "abbe": abbe,
        "ls_norm": ls_norm,
    }


def _simple_sed_dust_ice_flag(sed_df: pd.DataFrame, teff_k: float) -> int:
    if sed_df is None or len(sed_df) < 6:
        return 0
    lam = sed_df["lambda_um"].to_numpy(dtype=float)
    flx = sed_df["flux_mjy"].to_numpy(dtype=float)
    ferr = sed_df["flux_err_mjy"].to_numpy(dtype=float)
    ok = np.isfinite(lam) & np.isfinite(flx) & np.isfinite(ferr) & (lam > 0.3) & (flx > 0) & (ferr > 0)
    lam, flx, ferr = lam[ok], flx[ok], ferr[ok]
    if len(lam) < 6:
        return 0

    sig = np.sqrt(ferr ** 2 + (0.09 * flx) ** 2)
    teff = float(np.clip(teff_k if np.isfinite(teff_k) else 4500.0, 2600.0, 9500.0))
    m_short = lam <= 2.3
    if np.sum(m_short) < 2:
        return 0
    b_star = _planck_shape(lam, teff)
    scale = float(np.median(flx[m_short] / np.maximum(b_star[m_short], 1e-30)))
    mod_star = scale * b_star

    m_long = (lam >= 3.2) & (lam <= 4.9)
    dust_sig = float(np.median((flx[m_long] - mod_star[m_long]) / sig[m_long])) if np.sum(m_long) >= 2 else 0.0

    anc = ((lam >= 2.45) & (lam <= 2.75)) | ((lam >= 3.65) & (lam <= 3.95))
    ice_z, pah_z = 0.0, 0.0
    if np.sum(anc) >= 3:
        coef = np.polyfit(np.log(lam[anc]), np.log(np.maximum(flx[anc], 1e-9)), 1)
        loc = np.exp(np.polyval(coef, np.log(lam)))
        m_ice = (lam >= 2.92) & (lam <= 3.16)
        if np.sum(m_ice) >= 1:
            ice_z = float(np.mean((loc[m_ice] - flx[m_ice]) / np.hypot(ferr[m_ice], 0.06 * loc[m_ice])))
        m_pah = (lam >= 3.22) & (lam <= 3.36)
        if np.sum(m_pah) >= 1:
            pah_z = float(np.mean((flx[m_pah] - loc[m_pah]) / np.hypot(ferr[m_pah], 0.06 * loc[m_pah])))

    return int((dust_sig >= 2.5) or (ice_z >= 2.8) or (pah_z >= 2.8))


class MyDipperDetector(DipperDetector):
    \"\"\"Simple physical baseline detector (starting point for evolutionary optimization).\"\"\"

    def predict(self, meta_df: pd.DataFrame, lc_dict: dict, sed_by_sid: dict) -> pd.DataFrame:
        rows = []
        for _, r in meta_df.iterrows():
            sid = int(r["source_id"])
            bands = lc_dict.get(sid, {})
            if "zr" in bands and len(bands["zr"]["mjd"]) >= 20:
                buse = bands["zr"]
            elif bands:
                buse = max(bands.values(), key=lambda d: len(d["mjd"]))
            else:
                buse = None

            if buse is not None:
                seg = _segment_dip_simple(buse["mjd"], buse["mag"], buse["err"])
            else:
                seg = {"depth": 0.0, "tau": 0.0, "qfrac": 0.0, "n_dip": 0, "skew": 0.0, "abbe": 1.0, "ls_norm": 0.0}

            plx = float(r["parallax"]) if np.isfinite(r["parallax"]) else 0.0
            plx_snr = float(r["parallax_over_error"]) if np.isfinite(r["parallax_over_error"]) else 0.0
            abs_mg = float(r["abs_mag_g"]) if np.isfinite(r["abs_mag_g"]) else 5.0
            ipd = abs(float(r["phot_g_corr_ipd"])) if np.isfinite(r["phot_g_corr_ipd"]) else 0.0
            exf = abs(float(r["phot_g_corr_exf"])) if np.isfinite(r["phot_g_corr_exf"]) else 0.0
            teff = float(r["teff"]) if np.isfinite(r["teff"]) else 4500.0

            logit = -2.2
            if seg["depth"] >= 0.45 and seg["n_dip"] >= 3:
                logit += 2.2 * min(seg["depth"], 2.0)
            if seg["skew"] > 1.2:
                logit += 1.0
            elif seg["skew"] < -0.5:
                logit -= 2.5
            if seg["qfrac"] >= 0.65:
                logit += 0.8
            else:
                logit -= 1.2
            if seg["abbe"] < 0.55:
                logit += 0.6
            if seg["ls_norm"] > 0.35:
                logit -= 3.0 * (seg["ls_norm"] - 0.25)
            if plx <= 0.15 or plx_snr < 4.0:
                logit -= 3.5
            if abs_mg < 2.2:
                logit -= 2.2
            if ipd > 0.55 or exf > 0.55:
                logit -= 2.5

            prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0))))
            di_flag = _simple_sed_dust_ice_flag(sed_by_sid.get(sid), teff)

            rows.append(
                {
                    "source_id": sid,
                    "prob_dipper": prob,
                    "pred_depth_mag": float(max(0.0, seg["depth"])),
                    "pred_tau_dip_d": float(max(0.0, seg["tau"])),
                    "pred_dust_ice_flag": int(di_flag),
                }
            )
        return pd.DataFrame(rows)


DETECTOR = MyDipperDetector()
"""

SCORING_MD = "## Evaluation and Scoring"

SCORING_CODE = """# [exclude_from_prompt]
import json
import os
import pathlib
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score

_EVAL_DATA_DIR = pathlib.Path(os.environ.get("CD_DATA_DIR", "/data/input"))
import tempfile as _tempfile
_EVAL_OUT_DIR = pathlib.Path(os.environ.get("CD_OUTPUT_DIR") or (pathlib.Path(_tempfile.gettempdir()) / "cd_output"))
_EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

# Re-load inputs cleanly before calling DETECTOR.predict so mutable cells cannot tamper with inputs
_meta_eval = pd.read_parquet(_EVAL_DATA_DIR / "dipper_opt_meta.parquet")
_seds_eval = pd.read_parquet(_EVAL_DATA_DIR / "dipper_opt_seds.parquet")
_lc_eval = {}
with np.load(_EVAL_DATA_DIR / "dipper_opt_lightcurves.npz") as _z:
    for _k in _z.files:
        _s, _b, _f = _k.split("__")
        _lc_eval.setdefault(int(_s), {}).setdefault(_b, {})[_f] = _z[_k]
_sed_map_eval = {
    int(_sid): _grp.sort_values("lambda_um").reset_index(drop=True)
    for _sid, _grp in _seds_eval.groupby("source_id")
}

_preds = DETECTOR.predict(_meta_eval.copy(), _lc_eval, _sed_map_eval)

# Load ground-truth labels ONLY after predictions have been computed
_labels = pd.read_parquet(_EVAL_DATA_DIR / "dipper_opt_labels.parquet")

_req = ["source_id", "prob_dipper", "pred_depth_mag", "pred_tau_dip_d", "pred_dust_ice_flag"]
if not isinstance(_preds, pd.DataFrame):
    raise ValueError("DETECTOR.predict must return a pandas DataFrame")
_missing = [c for c in _req if c not in _preds.columns]
if _missing:
    raise ValueError(f"Missing required columns in predictions: {_missing}")
if len(_preds) != len(_labels):
    raise ValueError(f"Expected {len(_labels)} prediction rows, got {len(_preds)}")

_df = _labels.merge(_preds[_req], on="source_id", how="inner", validate="one_to_one")
if len(_df) != len(_labels):
    raise ValueError("source_id mismatch between predictions and evaluation set")

_y_true = _df["is_true_dipper"].astype(int).to_numpy()
_y_prob = _df["prob_dipper"].astype(float).to_numpy()
if not np.all(np.isfinite(_y_prob)) or np.any((_y_prob < 0.0) | (_y_prob > 1.0)):
    raise ValueError("prob_dipper must contain finite probabilities in [0, 1]")

_p_dep_all = _df["pred_depth_mag"].astype(float).to_numpy()
_p_tau_all = _df["pred_tau_dip_d"].astype(float).to_numpy()
_p_di_all = _df["pred_dust_ice_flag"].to_numpy()
if not (np.all(np.isfinite(_p_dep_all)) and np.all(_p_dep_all >= 0.0)):
    raise ValueError("pred_depth_mag must be finite and >= 0")
if not (np.all(np.isfinite(_p_tau_all)) and np.all(_p_tau_all >= 0.0)):
    raise ValueError("pred_tau_dip_d must be finite and >= 0")
if not np.all(np.isin(_p_di_all.astype(int), [0, 1])):
    raise ValueError("pred_dust_ice_flag must be binary in {0, 1}")

_y_pred = (_y_prob >= 0.5).astype(int)
_pr_auc = float(average_precision_score(_y_true, _y_prob))
_f05 = float(fbeta_score(_y_true, _y_pred, beta=0.5, zero_division=0))

_neg = _y_true == 0
_pos = _y_true == 1
_fpr = float(np.mean(_y_pred[_neg] == 1)) if np.any(_neg) else 0.0
_recall = float(np.mean(_y_pred[_pos] == 1)) if np.any(_pos) else 0.0
_precision = float(np.sum((_y_pred == 1) & _pos) / max(int(np.sum(_y_pred == 1)), 1))

_tp = _pos & np.isfinite(_df["true_depth_mag"].to_numpy(dtype=float))
if np.any(_tp):
    _td = _df.loc[_tp, "true_depth_mag"].to_numpy(dtype=float)
    _pd = np.clip(_df.loc[_tp, "pred_depth_mag"].to_numpy(dtype=float), 0.0, 20.0)
    _dep_score = float(np.mean(np.clip(1.0 - (np.abs(_pd - _td) / np.maximum(_td, 0.35)) / 0.50, 0.0, 1.0)))

    _tt = _df.loc[_tp, "true_tau_dip_d"].to_numpy(dtype=float)
    _pt = np.maximum(_df.loc[_tp, "pred_tau_dip_d"].to_numpy(dtype=float), 1.0)
    _ht = np.isfinite(_tt) & (_tt > 0)
    if np.any(_ht):
        _tau_score = float(np.mean(np.clip(1.0 - np.abs(np.log10(_pt[_ht]) - np.log10(_tt[_ht])) / 0.45, 0.0, 1.0)))
    else:
        _tau_score = 0.0

    _di_score = float(np.mean(_df.loc[_tp, "true_dust_ice_flag"].astype(int).to_numpy() == _df.loc[_tp, "pred_dust_ice_flag"].astype(int).to_numpy()))
    _param_rec = float(0.40 * _dep_score + 0.35 * _tau_score + 0.25 * _di_score)
else:
    _dep_score = _tau_score = _di_score = _param_rec = 0.0

_score = float(0.50 * _pr_auc + 0.35 * _f05 + 0.15 * _param_rec - 0.50 * _fpr)

_preds.to_parquet(_EVAL_OUT_DIR / "opt_predictions.parquet", index=False)

_summary = {
    "primary_metric": round(_score, 6),
    "pr_auc": round(_pr_auc, 4),
    "f05": round(_f05, 4),
    "param_recovery": round(_param_rec, 4),
    "depth_recovery": round(_dep_score, 4),
    "tau_recovery": round(_tau_score, 4),
    "dust_ice_acc": round(_di_score, 4),
    "fpr_impostor": round(_fpr, 4),
    "recall": round(_recall, 4),
    "precision": round(_precision, 4),
    "n_fp": int(np.sum((_y_pred == 1) & _neg)),
    "n_tp": int(np.sum((_y_pred == 1) & _pos)),
}
print(f"Candidate metric to be maximized: {_score:.6f}")
print(json.dumps(_summary))
"""


def main() -> None:
    nb = new_notebook(
        cells=[
            new_markdown_cell(BRIEF_MD.strip()),
            new_markdown_cell(SETUP_MD),
            new_code_cell(SETUP_CODE.strip()),
            new_markdown_cell("# Begin mutable cells"),
            new_code_cell(MUTABLE_CODE.strip()),
            new_markdown_cell("# End mutable cells"),
            new_markdown_cell(SCORING_MD),
            new_code_cell(SCORING_CODE.strip()),
        ]
    )
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nbformat.validate(nb)
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(OUT_NB))
    print(f"Validated nbformat 4.5 starter notebook -> {OUT_NB} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
