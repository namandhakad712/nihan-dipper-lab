"""Core dipper segmentation, periodicity rejection, chromatic dust slope, and SPHEREx ice/PAH physics."""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from astropy.timeseries import BoxLeastSquares, LombScargle
from scipy.optimize import minimize

# Standard Vega zero-point fluxes in mJy and effective wavelengths (um)
BAND_LAM_UM = {
    "G": 0.622,
    "BP": 0.504,
    "RP": 0.762,
    "zg": 0.472,
    "zr": 0.634,
    "zi": 0.783,
    "J": 1.235,
    "H": 1.662,
    "Ks": 2.159,
    "W1": 3.353,
    "W2": 4.603,
    "W3": 11.56,
}
BAND_ZP_MJY = {
    "G": 3.229e6,
    "BP": 3.552e6,
    "RP": 2.555e6,
    "J": 1.594e6,
    "H": 1.024e6,
    "Ks": 6.667e5,
    "W1": 3.0954e5,
    "W2": 1.71787e5,
    "W3": 3.1674e4,
}


def mag_to_mjy(band: str, mag: float, mag_err: float = 0.03) -> Tuple[float, float]:
    """Convert Vega magnitude in standard Gaia/2MASS/WISE band to mJy."""
    zp = BAND_ZP_MJY[band]
    f = float(zp * 10.0 ** (-0.4 * float(mag)))
    fe = float(f * (np.log(10.0) / 2.5) * max(float(mag_err), 0.01))
    return f, fe


def planck_nu_shape(lam_um: np.ndarray, teff_k: float) -> np.ndarray:
    """Relative B_nu(lambda, T) shape normalized at lambda = 1.65 um (H-band)."""
    lam_um = np.asarray(lam_um, dtype=np.float64)
    c2_um_k = 14387.76877  # h c / k_B in um * K
    x = np.clip(c2_um_k / np.maximum(lam_um * teff_k, 1e-3), 1e-4, 500.0)
    b_nu = (1.0 / np.maximum(lam_um, 1e-3) ** 3) / np.expm1(x)
    x0 = np.clip(c2_um_k / (1.65 * teff_k), 1e-4, 500.0)
    b0 = (1.0 / (1.65**3)) / np.expm1(x0)
    return b_nu / max(float(b0), 1e-30)


def segment_rare_deep_dip(
    mjd: np.ndarray,
    mag: np.ndarray,
    mag_err: Optional[np.ndarray] = None,
    min_depth_mag: float = 0.35,
    sigma_mult: float = 6.0,
    max_gap_days: float = 45.0,
) -> Dict[str, Any]:
    """
    Compute the Rare Deep Flat-Baseline Dipper statistic (Section 3.1):
      - Quiescent baseline m0 = median(top 70% brightest epochs)
      - Quiescent scatter sigma0 = 1.4826 * MAD(top 70% brightest epochs)
      - Contiguous faint excursions with m - m0 > max(min_depth_mag, sigma_mult * sigma0)
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    if mag_err is None:
        mag_err = np.full_like(mag, 0.02)
    else:
        mag_err = np.asarray(mag_err, dtype=np.float64)

    ok = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(mag_err)
    mjd, mag, mag_err = mjd[ok], mag[ok], mag_err[ok]
    if len(mjd) < 12:
        return {
            "has_dip": False,
            "n_epochs": int(len(mjd)),
            "m0": np.nan,
            "sigma0": np.nan,
            "depth_mag": 0.0,
            "tau_dip_d": 0.0,
            "n_in_dip": 0,
            "quiescent_frac": 0.0,
            "dip_start_mjd": np.nan,
            "dip_end_mjd": np.nan,
            "dip_center_mjd": np.nan,
            "n_events": 0,
            "abbe": np.nan,
            "skewness": 0.0,
        }

    order = np.argsort(mjd)
    mjd, mag, mag_err = mjd[order], mag[order], mag_err[order]

    # Top 70% brightest = smallest 70% magnitudes
    q70 = float(np.percentile(mag, 70.0))
    bright = mag <= q70
    m0 = float(np.median(mag[bright]))
    sigma0 = float(1.4826 * np.median(np.abs(mag[bright] - m0)))
    sigma0 = max(sigma0, 0.005)

    thresh = max(min_depth_mag, sigma_mult * sigma0)
    in_dip = (mag - m0) > thresh
    quiescent_frac = float(np.mean(~in_dip))

    # Abbe von Neumann coherence statistic
    dm = np.diff(mag)
    var_m = float(np.var(mag))
    abbe = float(0.5 * np.mean(dm**2) / var_m) if var_m > 1e-10 else 1.0

    # Skewness
    std_m = float(np.std(mag))
    skew = float(np.mean(((mag - np.mean(mag)) / std_m) ** 3)) if std_m > 1e-8 else 0.0

    # Group contiguous dip epochs allowing seasonal/cadence gaps up to max_gap_days
    # while requiring no quiescent bright return between consecutive dip points.
    events = []
    idx_dip = np.where(in_dip)[0]
    if len(idx_dip) > 0:
        cur = [int(idx_dip[0])]
        for idx in idx_dip[1:]:
            idx = int(idx)
            prev = cur[-1]
            # Check if there is any bright return (< m0 + 0.5*thresh) strictly between prev and idx
            between = mag[prev + 1 : idx]
            bright_return = bool(np.any((between - m0) < 0.4 * thresh)) if len(between) > 0 else False
            if (mjd[idx] - mjd[prev] <= max_gap_days) and (not bright_return):
                cur.append(idx)
            else:
                events.append(cur)
                cur = [idx]
        events.append(cur)

    # Select deepest / strongest multi-epoch event (n >= 3)
    valid_events = [ev for ev in events if len(ev) >= 3]
    if not valid_events:
        return {
            "has_dip": False,
            "n_epochs": int(len(mjd)),
            "m0": m0,
            "sigma0": sigma0,
            "depth_mag": float(np.max(mag) - m0),
            "tau_dip_d": 0.0,
            "n_in_dip": int(np.sum(in_dip)),
            "quiescent_frac": quiescent_frac,
            "dip_start_mjd": np.nan,
            "dip_end_mjd": np.nan,
            "dip_center_mjd": np.nan,
            "n_events": len(events),
            "abbe": abbe,
            "skewness": skew,
        }

    # Pick event maximizing integrated dimming (sum of depth * sqrt(n))
    best_ev = max(valid_events, key=lambda ev: float(np.max(mag[ev] - m0)) * np.sqrt(len(ev)))
    ev_mjd = mjd[best_ev]
    ev_mag = mag[best_ev]
    # Expand FWHM-like duration using points > 0.25 * peak depth adjacent to event
    peak_depth = float(np.max(ev_mag - m0))
    tau_core = float(ev_mjd[-1] - ev_mjd[0])
    # Include nearest quiescent bracket midpoint if tightly sampled
    t_start = float(ev_mjd[0])
    t_end = float(ev_mjd[-1])
    if best_ev[0] > 0 and (t_start - mjd[best_ev[0] - 1]) < 20.0:
        t_start = 0.5 * (t_start + float(mjd[best_ev[0] - 1]))
    if best_ev[-1] < len(mjd) - 1 and (mjd[best_ev[-1] + 1] - t_end) < 20.0:
        t_end = 0.5 * (t_end + float(mjd[best_ev[-1] + 1]))
    tau_dip = max(tau_core, float(t_end - t_start))

    # Weighted center MJD
    w_d = np.maximum(ev_mag - m0, 0.01)
    t_center = float(np.sum(ev_mjd * w_d) / np.sum(w_d))

    has_dip = bool(peak_depth >= 0.45 and tau_dip >= 5.0 and len(best_ev) >= 3)
    return {
        "has_dip": has_dip,
        "n_epochs": int(len(mjd)),
        "m0": m0,
        "sigma0": sigma0,
        "depth_mag": peak_depth,
        "tau_dip_d": tau_dip,
        "n_in_dip": int(len(best_ev)),
        "quiescent_frac": quiescent_frac,
        "dip_start_mjd": float(ev_mjd[0]),
        "dip_end_mjd": float(ev_mjd[-1]),
        "dip_center_mjd": t_center,
        "n_events": int(len(valid_events)),
        "abbe": abbe,
        "skewness": skew,
    }


def compute_periodicity_metrics(
    mjd: np.ndarray, mag: np.ndarray, mag_err: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Evaluate Lomb-Scargle and BLS periodicity to reject EA/EB/EW eclipsing binaries & Miras/LPVs."""
    mjd = np.asarray(mjd, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    if mag_err is None:
        mag_err = np.full_like(mag, 0.02)
    else:
        mag_err = np.asarray(mag_err, dtype=np.float64)

    ok = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(mag_err) & (mag_err > 0)
    mjd, mag, mag_err = mjd[ok], mag[ok], mag_err[ok]
    if len(mjd) < 20 or (mjd.max() - mjd.min()) < 10.0:
        return {"ls_power": 0.0, "ls_period_d": np.nan, "bls_sde": 0.0, "bls_period_d": np.nan, "n_cycles_bls": 0.0}

    t0 = mjd - mjd.min()
    span = float(t0.max())

    # Lomb-Scargle across P in [0.25, min(600, 0.75*span)] d
    p_max = min(600.0, max(5.0, 0.75 * span))
    ls = LombScargle(t0, mag, mag_err)
    freq, power = ls.autopower(minimum_frequency=1.0 / p_max, maximum_frequency=4.0, samples_per_peak=4)
    if len(power) > 0:
        ip = int(np.argmax(power))
        ls_pow = float(power[ip])
        ls_per = float(1.0 / freq[ip])
    else:
        ls_pow, ls_per = 0.0, np.nan

    # Fast uniform-frequency BLS over P in [0.35, min(120, 0.35*span)] d (~0.25s/star)
    bls_sde, bls_per, n_cyc = 0.0, np.nan, 0.0
    p_bls_max = min(120.0, max(2.0, 0.35 * span))
    if p_bls_max > 0.5:
        try:
            bls = BoxLeastSquares(t0, -mag, mag_err)
            f_min = 1.0 / p_bls_max
            f_max = 1.0 / 0.35
            freqs_bls = np.linspace(f_min, f_max, 22000)
            # Also inject exact Lomb-Scargle peak and its 0.5x / 2x / 3x harmonics
            extra_f = []
            if np.isfinite(ls_per) and ls_per > 0:
                for mult in (0.5, 1.0, 2.0, 3.0):
                    p_cand = ls_per * mult
                    if 0.35 <= p_cand <= p_bls_max:
                        extra_f.append(1.0 / p_cand)
            if extra_f:
                freqs_bls = np.sort(np.concatenate([freqs_bls, np.asarray(extra_f)]))
            periods = 1.0 / freqs_bls[::-1]
            durations = np.array([0.08, 0.16])
            res = bls.power(periods, durations)
            p_arr = np.asarray(res.power, dtype=np.float64)
            finite = np.isfinite(p_arr)
            if np.any(finite):
                ib = int(np.argmax(np.where(finite, p_arr, -np.inf)))
                p_med = float(np.median(p_arr[finite]))
                p_std = float(1.4826 * np.median(np.abs(p_arr[finite] - p_med)))
                bls_sde = float((p_arr[ib] - p_med) / max(p_std, 1e-6))
                bls_per = float(res.period[ib])
                n_cyc = float(span / max(bls_per, 1e-3))
        except Exception:
            pass

    return {
        "ls_power": ls_pow,
        "ls_period_d": ls_per,
        "bls_sde": bls_sde,
        "bls_period_d": bls_per,
        "n_cycles_bls": n_cyc,
    }


def compute_chromatic_reddening_slope(
    mjd_blue: np.ndarray,
    mag_blue: np.ndarray,
    mjd_red: np.ndarray,
    mag_red: np.ndarray,
    max_dt_days: float = 1.5,
) -> Dict[str, float]:
    """
    Compute chromatic extinction slope R_dip = d(blue - red) / d(red) (or d(BP-RP)/dG)
    using matched near-simultaneous epochs (dt <= max_dt_days).
    """
    tb, mb = np.asarray(mjd_blue, dtype=np.float64), np.asarray(mag_blue, dtype=np.float64)
    tr, mr = np.asarray(mjd_red, dtype=np.float64), np.asarray(mag_red, dtype=np.float64)
    okb = np.isfinite(tb) & np.isfinite(mb)
    okr = np.isfinite(tr) & np.isfinite(mr)
    tb, mb = tb[okb], mb[okb]
    tr, mr = tr[okr], mr[okr]
    if len(tb) < 6 or len(tr) < 6:
        return {"r_dip": np.nan, "r_dip_err": np.nan, "n_matched": 0, "n_matched_deep": 0}

    order_r = np.argsort(tr)
    tr, mr = tr[order_r], mr[order_r]

    idx = np.searchsorted(tr, tb)
    matched_color = []
    matched_red = []
    for i, t in enumerate(tb):
        best_j = -1
        best_dt = max_dt_days + 1.0
        for cand in (idx[i] - 1, idx[i]):
            if 0 <= cand < len(tr):
                dt = abs(tr[cand] - t)
                if dt < best_dt:
                    best_dt = dt
                    best_j = cand
        if best_j >= 0 and best_dt <= max_dt_days:
            matched_color.append(mb[i] - mr[best_j])
            matched_red.append(mr[best_j])

    if len(matched_red) < 6:
        return {"r_dip": np.nan, "r_dip_err": np.nan, "n_matched": len(matched_red), "n_matched_deep": 0}

    x = np.asarray(matched_red, dtype=np.float64)
    y = np.asarray(matched_color, dtype=np.float64)
    x0 = float(np.median(x[x <= np.percentile(x, 70.0)]))
    dx = x - x0
    dy = y - float(np.median(y[x <= np.percentile(x, 70.0)]))
    n_deep = int(np.sum(dx > 0.25))
    if np.ptp(dx) < 0.20 or n_deep < 2:
        return {"r_dip": np.nan, "r_dip_err": np.nan, "n_matched": len(x), "n_matched_deep": n_deep}

    # Robust IRLS / Huber-like linear fit through quiescent origin (dx, dy)
    slope = float(np.sum(dx * dy) / max(np.sum(dx**2), 1e-8))
    for _ in range(5):
        resid = dy - slope * dx
        mad = max(float(1.4826 * np.median(np.abs(resid))), 0.02)
        w = 1.0 / np.maximum(1.0, np.abs(resid) / (2.0 * mad))
        slope = float(np.sum(w * dx * dy) / max(np.sum(w * dx**2), 1e-8))
    resid = dy - slope * dx
    s2 = float(np.sum(resid**2) / max(len(x) - 1, 1))
    slope_err = float(np.sqrt(s2 / max(np.sum(dx**2), 1e-8)))
    return {
        "r_dip": slope,
        "r_dip_err": slope_err,
        "n_matched": int(len(x)),
        "n_matched_deep": n_deep,
    }


def analyze_spherex_dust_ice_pah(
    lam_um: np.ndarray,
    flux_mjy: np.ndarray,
    flux_err_mjy: np.ndarray,
    teff_init_k: float = 4200.0,
    xcal_frac_floor: float = 0.08,
) -> Dict[str, float]:
    """
    SPHEREx DR1 (0.75-5.0 um) + 2MASS/optical continuum & spectral-feature audit (Section 3.3):
      1. Star-only photosphere H0 vs. Star + Warm Dust Blackbody (250-1400 K) H1 -> delta_bic_dust, t_dust_k
      2. 3.05 um H2O water-ice absorption optical depth tau_305 & Z_305
      3. 3.29 um PAH emission excess ew_329 & Z_pah
      4. 4.27 um CO2 ice absorption optical depth tau_427 & Z_427
    """
    lam = np.asarray(lam_um, dtype=np.float64)
    flx = np.asarray(flux_mjy, dtype=np.float64)
    ferr = np.asarray(flux_err_mjy, dtype=np.float64)

    ok = np.isfinite(lam) & np.isfinite(flx) & np.isfinite(ferr) & (lam > 0.3) & (flx > 0) & (ferr > 0)
    lam, flx, ferr = lam[ok], flx[ok], ferr[ok]
    if len(lam) < 6:
        return {
            "n_sed_pts": int(len(lam)),
            "delta_bic_dust": 0.0,
            "t_dust_k": np.nan,
            "f_dust_3p5_ratio": 0.0,
            "tau_305": 0.0,
            "z_305": 0.0,
            "z_pah_329": 0.0,
            "tau_427": 0.0,
            "z_427": 0.0,
            "teff_fit_k": np.nan,
        }

    # Include cross-calibration error floor so ~8% SPHEREx/2MASS offsets never trigger false dust
    sig = np.sqrt(ferr**2 + (xcal_frac_floor * flx) ** 2)

    # Mask the narrow ice/PAH windows when fitting the smooth continuum
    cont_mask = ~(
        ((lam >= 2.88) & (lam <= 3.18))
        | ((lam >= 3.22) & (lam <= 3.38))
        | ((lam >= 4.18) & (lam <= 4.38))
    )
    if np.sum(cont_mask) < 5:
        cont_mask = np.ones_like(lam, dtype=bool)

    lc, fc, sc = lam[cont_mask], flx[cont_mask], sig[cont_mask]
    n_c = int(len(lc))

    # H0: Single-star Planck photosphere (A_star, T_eff)
    def chi2_h0(params):
        log_a, teff = params
        if not (2200.0 <= teff <= 12000.0):
            return 1e12
        mod = np.exp(log_a) * planck_nu_shape(lc, teff)
        return float(np.sum(((fc - mod) / sc) ** 2))

    res0 = minimize(
        chi2_h0,
        x0=[np.log(max(float(np.median(fc)), 1e-4)), float(np.clip(teff_init_k, 2600.0, 9500.0))],
        method="Nelder-Mead",
        options={"maxiter": 400},
    )
    chi2_0 = float(res0.fun)
    a0_best, t0_best = float(np.exp(res0.x[0])), float(res0.x[1])
    bic_0 = chi2_0 + 2.0 * np.log(max(n_c, 2))

    # H1: Star + Warm Circumstellar Dust Blackbody (T_dust in [250, 1400] K)
    best_chi2_1 = chi2_0
    best_td = np.nan
    best_ad = 0.0
    best_a1 = a0_best
    best_t1 = t0_best
    for td_grid in (300.0, 450.0, 650.0, 900.0, 1200.0):
        # Conditional linear/NNLS-like quick grid + Nelder-Mead refinement
        b_star = planck_nu_shape(lc, t0_best)
        b_dust = planck_nu_shape(lc, td_grid)
        # Solve non-negative weights (a_s, a_d)
        W = np.column_stack([b_star / sc, b_dust / sc])
        y_w = fc / sc
        try:
            coef, *_ = np.linalg.lstsq(W, y_w, rcond=None)
            a_s = max(float(coef[0]), 1e-9)
            a_d = max(float(coef[1]), 0.0)
        except Exception:
            a_s, a_d = a0_best, 0.0

        def chi2_h1(params):
            log_as, ts, log_ad, td = params
            if not (2200.0 <= ts <= 12000.0 and 220.0 <= td <= 1500.0):
                return 1e12
            mod = np.exp(log_as) * planck_nu_shape(lc, ts) + np.exp(log_ad) * planck_nu_shape(lc, td)
            return float(np.sum(((fc - mod) / sc) ** 2))

        if a_d > 1e-9:
            r1 = minimize(
                chi2_h1,
                x0=[np.log(a_s), t0_best, np.log(a_d), td_grid],
                method="Nelder-Mead",
                options={"maxiter": 400},
            )
            if float(r1.fun) < best_chi2_1:
                best_chi2_1 = float(r1.fun)
                best_a1 = float(np.exp(r1.x[0]))
                best_t1 = float(r1.x[1])
                best_ad = float(np.exp(r1.x[2]))
                best_td = float(r1.x[3])

    bic_1 = best_chi2_1 + 4.0 * np.log(max(n_c, 2))
    delta_bic_dust = float(bic_0 - bic_1)

    # Full-grid smooth continuum model for narrow feature extraction
    if delta_bic_dust > 6.0 and np.isfinite(best_td):
        cont_full = best_a1 * planck_nu_shape(lam, best_t1) + best_ad * planck_nu_shape(lam, best_td)
        f_star_35 = float(best_a1 * planck_nu_shape(np.array([3.5]), best_t1)[0])
        f_dust_35 = float(best_ad * planck_nu_shape(np.array([3.5]), best_td)[0])
        f_dust_ratio = f_dust_35 / max(f_star_35, 1e-9)
    else:
        cont_full = a0_best * planck_nu_shape(lam, t0_best)
        f_dust_ratio = 0.0

    # Local log-linear anchor continuum around 2.5-2.7 um and 3.65-3.95 um for 3.05 H2O ice & 3.29 PAH
    anc = ((lam >= 2.45) & (lam <= 2.75)) | ((lam >= 3.65) & (lam <= 3.95))
    if np.sum(anc) >= 3:
        # Fit log(F) vs log(lam) locally for ultra-clean feature baseline
        coef_loc = np.polyfit(np.log(lam[anc]), np.log(np.maximum(flx[anc], 1e-9)), 1)
        loc_cont = np.exp(np.polyval(coef_loc, np.log(lam)))
    else:
        loc_cont = cont_full

    # Feature 1: 3.05 um H2O water-ice absorption (2.92 - 3.16 um)
    m_ice = (lam >= 2.92) & (lam <= 3.16)
    tau_305, z_305 = 0.0, 0.0
    if np.sum(m_ice) >= 1:
        w = 1.0 / np.maximum(ferr[m_ice] ** 2, 1e-12)
        f_obs = float(np.sum(w * flx[m_ice]) / np.sum(w))
        f_err = float(1.0 / np.sqrt(np.sum(w)))
        f_con = float(np.sum(w * loc_cont[m_ice]) / np.sum(w))
        # Include 5% continuum uncertainty
        tot_err = float(np.hypot(f_err, 0.05 * f_con))
        if f_obs > 0 and f_con > 0:
            tau_305 = float(-np.log(np.clip(f_obs / f_con, 0.05, 5.0)))
            z_305 = float((f_con - f_obs) / max(tot_err, 1e-9))

    # Feature 2: 3.29 um PAH emission (3.22 - 3.36 um)
    m_pah = (lam >= 3.22) & (lam <= 3.36)
    z_pah = 0.0
    if np.sum(m_pah) >= 1:
        w = 1.0 / np.maximum(ferr[m_pah] ** 2, 1e-12)
        f_obs = float(np.sum(w * flx[m_pah]) / np.sum(w))
        f_err = float(1.0 / np.sqrt(np.sum(w)))
        f_con = float(np.sum(w * loc_cont[m_pah]) / np.sum(w))
        tot_err = float(np.hypot(f_err, 0.05 * f_con))
        z_pah = float((f_obs - f_con) / max(tot_err, 1e-9))

    # Feature 3: 4.27 um CO2 ice absorption (4.18 - 4.36 um)
    m_co2 = (lam >= 4.18) & (lam <= 4.36)
    tau_427, z_427 = 0.0, 0.0
    if np.sum(m_co2) >= 1:
        w = 1.0 / np.maximum(ferr[m_co2] ** 2, 1e-12)
        f_obs = float(np.sum(w * flx[m_co2]) / np.sum(w))
        f_err = float(1.0 / np.sqrt(np.sum(w)))
        f_con = float(np.sum(w * cont_full[m_co2]) / np.sum(w))
        tot_err = float(np.hypot(f_err, 0.06 * f_con))
        if f_obs > 0 and f_con > 0:
            tau_427 = float(-np.log(np.clip(f_obs / f_con, 0.05, 5.0)))
            z_427 = float((f_con - f_obs) / max(tot_err, 1e-9))

    return {
        "n_sed_pts": int(len(lam)),
        "delta_bic_dust": delta_bic_dust,
        "t_dust_k": float(best_td) if np.isfinite(best_td) else np.nan,
        "f_dust_3p5_ratio": float(f_dust_ratio),
        "tau_305": float(tau_305),
        "z_305": float(z_305),
        "z_pah_329": float(z_pah),
        "tau_427": float(tau_427),
        "z_427": float(z_427),
        "teff_fit_k": float(t0_best),
    }


def is_sidereal_alias(periods_d: np.ndarray) -> np.ndarray:
    """Return boolean mask of periods within Earth-rotation sidereal/solar diurnal alias windows."""
    p = np.asarray(periods_d, dtype=np.float64)
    mask = np.zeros_like(p, dtype=bool)
    for p0, halfw in (
        (0.3324, 0.004),
        (0.3333, 0.004),
        (0.4986, 0.008),
        (0.5000, 0.008),
        (0.9973, 0.020),
        (1.0000, 0.020),
        (1.9945, 0.020),
        (2.0000, 0.020),
    ):
        mask |= np.abs(p - p0) <= halfw
    return mask


def audit_periodicity_alias_free(
    mjd: np.ndarray,
    mag: np.ndarray,
    mag_err: Optional[np.ndarray] = None,
    n_freq: int = 22000,
) -> Dict[str, Any]:
    """Run sidereal-alias-masked Nyquist BLS + per-cycle transit consistency audit.

    Prevents ground-based ~1.0 d / 0.5 d cadence aliases from falsely vetoing multi-week
    aperiodic disk eclipses while reliably rejecting true periodic eclipsing binaries.
    """
    mjd = np.asarray(mjd, dtype=np.float64)
    mag = np.asarray(mag, dtype=np.float64)
    if mag_err is None:
        mag_err = np.full_like(mag, 0.02)
    else:
        mag_err = np.asarray(mag_err, dtype=np.float64)

    ok = np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(mag_err) & (mag_err > 0)
    mjd, mag, mag_err = mjd[ok], mag[ok], mag_err[ok]
    if len(mjd) < 20 or (mjd.max() - mjd.min()) < 10.0:
        return {
            "af_bls_sde": 0.0,
            "af_bls_period_d": np.nan,
            "af_ls_power": 0.0,
            "af_ls_period_d": np.nan,
            "n_obs_cycles_in_tr": 0,
            "n_faint_cycles_in_tr": 0,
            "transit_consistency": 0.0,
            "n_distinct_dip_episodes": 0,
            "longest_dip_d": 0.0,
            "is_true_periodic_eb": False,
        }

    order = np.argsort(mjd)
    mjd, mag, mag_err = mjd[order], mag[order], mag_err[order]
    t0 = mjd - mjd.min()
    span = float(t0.max())

    q50 = float(np.percentile(mag, 50.0))
    m0 = float(np.median(mag[mag <= q50]))
    dm = mag - m0

    # Alias-masked Lomb-Scargle
    p_max = min(500.0, max(5.0, 0.75 * span))
    ls = LombScargle(t0, mag, mag_err)
    freq, power = ls.autopower(minimum_frequency=1.0 / p_max, maximum_frequency=3.5, samples_per_peak=4)
    p_ls = 1.0 / freq
    ok_ls = ~is_sidereal_alias(p_ls)
    if np.any(ok_ls):
        idx_ls = int(np.argmax(np.where(ok_ls, power, -1.0)))
        ls_pow = float(power[idx_ls])
        ls_per = float(p_ls[idx_ls])
    else:
        ls_pow, ls_per = 0.0, np.nan

    # Alias-masked Nyquist uniform-frequency BLS
    p_bls_max = min(180.0, max(2.0, 0.40 * span))
    bls = BoxLeastSquares(t0, -mag, mag_err)
    freqs = np.linspace(1.0 / p_bls_max, 1.0 / 0.36, int(n_freq))
    periods = 1.0 / freqs[::-1]
    periods = periods[~is_sidereal_alias(periods)]
    res = bls.power(periods, np.array([0.06, 0.14]))
    p_arr = np.asarray(res.power, dtype=np.float64)
    fin = np.isfinite(p_arr)
    if not np.any(fin):
        return {
            "af_bls_sde": 0.0,
            "af_bls_period_d": np.nan,
            "af_ls_power": ls_pow,
            "af_ls_period_d": ls_per,
            "n_obs_cycles_in_tr": 0,
            "n_faint_cycles_in_tr": 0,
            "transit_consistency": 0.0,
            "n_distinct_dip_episodes": 0,
            "longest_dip_d": 0.0,
            "is_true_periodic_eb": False,
        }

    ib = int(np.argmax(np.where(fin, p_arr, -np.inf)))
    p_med = float(np.median(p_arr[fin]))
    p_std = float(1.4826 * np.median(np.abs(p_arr[fin] - p_med)))
    bls_sde = float((p_arr[ib] - p_med) / max(p_std, 1e-6))
    p_best = float(res.period[ib])
    t_tr0 = float(res.transit_time[ib])
    dur_best = float(res.duration[ib])

    best_cons = 0.0
    best_n_faint_cyc = 0
    best_n_obs_cyc = 0
    for p_test in (p_best, 2.0 * p_best):
        if p_test > 0.5 * span:
            continue
        cyc = np.floor((t0 - t_tr0 + 0.5 * p_test) / p_test).astype(int)
        phase_d = ((t0 - t_tr0 + 0.5 * p_test) % p_test) - 0.5 * p_test
        in_win = np.abs(phase_d) <= max(0.75 * dur_best, 0.04 * p_test)
        if np.sum(in_win) < 3:
            continue
        obs_cycs = np.unique(cyc[in_win])
        faint_cycs = sum(1 for c in obs_cycs if float(np.max(dm[in_win & (cyc == c)])) >= 0.30)
        cons = float(faint_cycs / max(len(obs_cycs), 1))
        if faint_cycs >= 3 and cons > best_cons:
            best_cons = cons
            best_n_faint_cyc = int(faint_cycs)
            best_n_obs_cyc = int(len(obs_cycs))

    # Count distinct dimming episodes
    idx_f = np.where(dm >= 0.35)[0]
    episodes = []
    if len(idx_f) > 0:
        cur = [int(idx_f[0])]
        for k in idx_f[1:]:
            k = int(k)
            prev = cur[-1]
            between = dm[prev + 1 : k]
            bright_ret = bool(np.any(between < 0.12)) if len(between) > 0 else False
            if (mjd[k] - mjd[prev] <= 90.0) and (not bright_ret):
                cur.append(k)
            else:
                episodes.append(cur)
                cur = [k]
        episodes.append(cur)
    multi_ep = [ep for ep in episodes if len(ep) >= 3]
    longest_dip = max((float(mjd[ep[-1]] - mjd[ep[0]]) for ep in multi_ep), default=0.0)

    is_true_eb = bool(
        (bls_sde >= 9.0 and best_n_faint_cyc >= 4 and best_cons >= 0.60)
        or (bls_sde >= 14.0 and best_n_faint_cyc >= 3 and best_cons >= 0.75)
        or (ls_pow >= 0.50 and np.isfinite(ls_per) and ls_per < 150.0)
    )
    return {
        "af_bls_sde": bls_sde,
        "af_bls_period_d": p_best,
        "af_ls_power": ls_pow,
        "af_ls_period_d": ls_per,
        "n_obs_cycles_in_tr": best_n_obs_cyc,
        "n_faint_cycles_in_tr": best_n_faint_cyc,
        "transit_consistency": best_cons,
        "n_distinct_dip_episodes": len(multi_ep),
        "longest_dip_d": longest_dip,
        "is_true_periodic_eb": is_true_eb,
    }

