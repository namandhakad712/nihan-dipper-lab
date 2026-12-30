#!/usr/bin/env python3
"""Generate publication-grade multi-panel visual proof plates for Project Eclipse-Ice (v1.1).

Upgrades in v1.1 (referee-verified):
  - FITS WCS world_to_pixel crosshairs on all SPHEREx D4 cutouts + <15" IR neighbor markers
  - Cardelli-Clayton-Mathis (1989) interstellar A_V + Gaia Teff prior SED fits
  - Explicit SPHEREx 6.2" neighbor-contamination vs deblended CatWISE2020 comparison on 2061363785601201280
  - 4-episode (2017, 2019-2020, 2022, 2025) & P=1,042.1 d phase-fold panel on 2061363785601201280
  - Exact July 2019 A_W1/A_r = 0.257 large-grain ratio annotation on 2536139400439072384
  - Explicit prior-art credit subtitles (Frostbyrne 2026, Xu 2026, Lindh 2026)

Outputs per plate under docs/assets/proofs/:
  - <name>.png (high-res 200 dpi raster for local inspection & chat embedding)
  - <name>.svg (vector companion with rasterized dense layers)
  - <name>.jpg (compressed <= 142 KB for GitHub Pages & Skydex <= 150 KB compliance)
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from astropy.wcs import WCS
from PIL import Image
from scipy.optimize import nnls

from nihan_dipper_lab.physics_dipper import (
    BAND_LAM_UM,
    ccm89_a_lambda_over_av,
    mag_to_mjy,
    planck_nu_shape,
)

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "docs/assets/proofs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
S2_DIR = REPO / "data/harvest_cache/stage2"
S3_DIR = REPO / "data/harvest_cache/stage3b"
CUT_DIR = S3_DIR / "cutouts"
AUDIT_V11_PATH = REPO / "data/allsky_v1_1_referee_audit.json"

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFBFC",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.65,
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.3,
    "legend.framealpha": 0.93,
    "legend.edgecolor": "#CBD5E1",
})

C_GAIA = "#D97706"
C_ZR = "#DC2626"
C_ZG = "#0D9488"
C_NW = "#7C3AED"
C_SPX = "#2563EB"
C_PHOT = "#475569"
C_DUST = "#EA580C"
C_CTRL = "#64748B"
C_CW = "#059669"

VEGA_BP_RP = {
    "BP": (0.5036, 3374.0),
    "G": (0.6218, 3229.0),
    "RP": (0.7769, 2555.0),
    "J": (1.235, 1594.0),
    "H": (1.662, 1024.0),
    "Ks": (2.159, 666.7),
    "W1": (3.353, 309.54),
    "W2": (4.603, 171.787),
}


def vega_mag_to_mjy(band: str, mag: float, emag: float = 0.05) -> Tuple[float, float, float]:
    lam, f0 = VEGA_BP_RP[band]
    fmjy = f0 * 1000.0 * 10.0 ** (-0.4 * float(mag))
    ef = max(float(emag) if (emag is not None and np.isfinite(emag) and float(emag) > 0) else 0.05, 0.04)
    return lam, fmjy, fmjy * 0.921034 * ef


def save_plate(fig: plt.Figure, stem: str) -> Dict[str, Any]:
    png_path = OUT_DIR / f"{stem}.png"
    svg_path = OUT_DIR / f"{stem}.svg"
    jpg_path = OUT_DIR / f"{stem}.jpg"

    fig.savefig(png_path, dpi=200, bbox_inches="tight", facecolor="white")
    try:
        fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    except Exception as exc:
        print(f"WARN svg export failed for {stem}: {exc}")
    plt.close(fig)

    img = Image.open(png_path).convert("RGB")
    w, h = img.size
    best_bytes = None
    for scale in (1.0, 0.85, 0.72, 0.62, 0.54, 0.46):
        im_r = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS) if scale < 1.0 else img
        for q in (84, 76, 68, 60, 52):
            buf = io.BytesIO()
            im_r.save(buf, format="JPEG", quality=q, optimize=True, progressive=True)
            data = buf.getvalue()
            if len(data) <= 142 * 1024:
                best_bytes = data
                break
        if best_bytes is not None:
            break
    if best_bytes is None:
        buf = io.BytesIO()
        img.resize((int(w * 0.42), int(h * 0.42)), Image.Resampling.LANCZOS).save(
            buf, format="JPEG", quality=48, optimize=True
        )
        best_bytes = buf.getvalue()
    jpg_path.write_bytes(best_bytes)
    return {
        "stem": stem,
        "png_kb": round(png_path.stat().st_size / 1024, 1),
        "jpg_kb": round(jpg_path.stat().st_size / 1024, 1),
    }


def load_star_bundle(sid: int, df3a: pd.DataFrame, df3b: pd.DataFrame, audit: Dict[str, Any]) -> Dict[str, Any]:
    s3 = json.loads((S3_DIR / f"{sid}_7gate.json").read_text(encoding="utf-8"))
    s2 = json.loads((S2_DIR / f"{sid}.json").read_text(encoding="utf-8"))
    r3a = df3a[df3a["source_id"] == sid].iloc[0].to_dict()
    r3b = df3b[df3b["source_id"] == sid].iloc[0].to_dict()
    a11 = audit["stars"][str(sid)]
    return {"s3": s3, "s2": s2, "r3a": r3a, "r3b": r3b, "a11": a11}


def bin_neowise_visits(nw: Dict[str, Any], gap_d: float = 30.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mjd = np.asarray(nw.get("mjd", []), dtype=float)
    w1 = np.asarray(nw.get("w1_mag", []), dtype=float)
    w2 = np.asarray(nw.get("w2_mag", []), dtype=float)
    ok = np.isfinite(mjd) & np.isfinite(w1) & (w1 > 0)
    if np.sum(ok) < 3:
        return np.array([]), np.array([]), np.array([]), np.array([])
    mjd, w1, w2 = mjd[ok], w1[ok], w2[ok]
    order = np.argsort(mjd)
    mjd, w1, w2 = mjd[order], w1[order], w2[order]
    splits = np.where(np.diff(mjd) > gap_d)[0] + 1
    groups = np.split(np.arange(len(mjd)), splits)
    vm, vw1, vw1e, vw12 = [], [], [], []
    for g in groups:
        if len(g) == 0:
            continue
        vm.append(float(np.median(mjd[g])))
        vw1.append(float(np.median(w1[g])))
        mad = float(1.4826 * np.median(np.abs(w1[g] - np.median(w1[g])))) if len(g) > 2 else 0.03
        vw1e.append(max(mad / math.sqrt(max(len(g), 1)), 0.015))
        ok2 = np.isfinite(w2[g]) & (w2[g] > 0)
        vw12.append(float(np.median(w1[g][ok2] - w2[g][ok2])) if np.any(ok2) else np.nan)
    return np.asarray(vm), np.asarray(vw1), np.asarray(vw1e), np.asarray(vw12)


def get_ztf_dm(s2: Dict[str, Any], band: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    b = s2.get("ztf", {}).get("bands", {}).get(band)
    if not b or not b.get("mjd"):
        return np.array([]), np.array([]), np.array([]), np.nan
    t = np.asarray(b["mjd"], dtype=float)
    m = np.asarray(b["mag"], dtype=float)
    e = np.asarray(b["mag_err"], dtype=float)
    ok = np.isfinite(t) & np.isfinite(m) & np.isfinite(e)
    t, m, e = t[ok], m[ok], e[ok]
    if len(t) == 0:
        return t, m, e, np.nan
    q50 = np.percentile(m, 50.0)
    m0 = float(np.median(m[m <= q50]))
    return t, m - m0, e, m0


def get_gaia_dm(s3: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    ep = s3["gate1_gaia_epoch"]
    t = np.asarray(ep.get("g_mjd", []), dtype=float)
    m = np.asarray(ep.get("g_mag", []), dtype=float)
    e = np.asarray(ep.get("g_mag_err", []), dtype=float)
    ok = np.isfinite(t) & np.isfinite(m)
    t, m, e = t[ok], m[ok], np.where(np.isfinite(e[ok]), e[ok], 0.01)
    if len(t) == 0:
        return t, m, e, np.nan
    q50 = np.percentile(m, 50.0)
    m0 = float(np.median(m[m <= q50]))
    return t, m - m0, e, m0


def plot_spherex_sed(
    ax: plt.Axes,
    b: Dict[str, Any],
    show_legend: bool = True,
    legend_loc: str = "lower left",
    deblended_mode: bool = False,
) -> None:
    s3 = b["s3"]
    r3a = b["r3a"]
    a11 = b["a11"]
    fit_raw = a11["sed_v11_ccm89_raw_spherex"]
    fit_debl = a11.get("sed_v11_ccm89_deblended_catwise")
    debl_info = a11.get("deblend_neighbors", {})

    pts = [
        p for p in s3["gate4_spherex_dense"].get("points", [])
        if p.get("valid", 0) == 1
        and p.get("flux_mjy") is not None
        and np.isfinite(p["flux_mjy"])
        and p["flux_mjy"] > 0
    ]
    lam_spx = np.array([float(p["lambda_um"]) for p in pts], dtype=float)
    f_spx = np.array([float(p["flux_mjy"]) for p in pts], dtype=float)
    fe_spx = np.array([max(float(p.get("flux_err_mjy") or 0.0), 0.06 * float(p["flux_mjy"])) for p in pts], dtype=float)

    # Clean deblended broadband (Gaia G + 2MASS J/H/Ks + CatWISE2020 W1/W2)
    bb_lam, bb_f, bb_fe = [], [], []
    if r3a.get("phot_g_mean_mag") is not None and np.isfinite(r3a["phot_g_mean_mag"]):
        l, fm, fem = vega_mag_to_mjy("G", float(r3a["phot_g_mean_mag"]), 0.04)
        bb_lam.append(l); bb_f.append(fm); bb_fe.append(fem)
    for dk, band in [("2mass_j", "J"), ("2mass_h", "H"), ("2mass_ks", "Ks"), ("catwise_w1", "W1"), ("catwise_w2", "W2")]:
        val = debl_info.get(dk)
        if val is not None and np.isfinite(val):
            l, fm, fem = vega_mag_to_mjy(band, float(val), 0.04)
            bb_lam.append(l); bb_f.append(fm); bb_fe.append(fem)
    if not bb_lam:
        for col, band in [("phot_g_mean_mag", "G"), ("J_mag", "J"), ("Ks_mag", "Ks"), ("W1_mag", "W1"), ("W2_mag", "W2")]:
            val = r3a.get(col)
            if val is not None and np.isfinite(val):
                f_mjy, fe_mjy = mag_to_mjy(band, float(val), 0.06)
                bb_lam.append(BAND_LAM_UM[band]); bb_f.append(f_mjy); bb_fe.append(max(fe_mjy, 0.06 * f_mjy))

    # Shaded feature bands
    ax.axvspan(2.90, 3.20, color="#38BDF8", alpha=0.14)
    ax.axvspan(3.22, 3.36, color="#F59E0B", alpha=0.14)
    ax.axvspan(4.20, 4.35, color="#A855F7", alpha=0.14)

    lam_grid = np.geomspace(0.48, 5.2, 260)
    k_grid = ccm89_a_lambda_over_av(lam_grid)

    if deblended_mode and fit_debl is not None:
        # Plot raw SPHEREx faintly as neighbor-blended aperture, and highlight clean deblended CCM89 photosphere
        ax.errorbar(
            lam_spx, f_spx, yerr=fe_spx, fmt="o", ms=2.6, color="#94A3B8", ecolor="#CBD5E1",
            elinewidth=0.6, capsize=0, alpha=0.55, label=f"Raw SPHEREx 6.2\" (blended)", rasterized=True
        )
        t0 = float(fit_debl["teff_h0_k"])
        av0 = float(fit_debl["av_fit_h0"])
        a0 = float(fit_debl["a_star_h0"])
        att0 = 10.0 ** (-0.4 * av0 * k_grid)
        f_phot = a0 * planck_nu_shape(lam_grid, t0) * att0
        ax.plot(lam_grid, f_phot, "-", color=C_CW, lw=2.0, label=f"Deblended phot. ({t0:.0f} K, $A_V$={av0:.2f})")
        ax.errorbar(
            bb_lam, bb_f, yerr=bb_fe, fmt="s", ms=5.5, color="#0F172A", markerfacecolor=C_CW,
            ecolor="#0F172A", elinewidth=0.9, zorder=7, label="Gaia+2MASS+CatWISE2020"
        )
        dbic_d = float(fit_debl["delta_bic_dust"])
        w12 = debl_info.get("catwise_w1_w2")
        txt = (
            f"Deblended $\\Delta\\mathrm{{BIC}}={dbic_d:+.1f}$\n"
            f"CatWISE $W1-W2={w12:+.3f}$\n"
            f"9.0\" SSE giant = 4.5x W1!"
        )
        ax.text(
            0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFBEB", edgecolor="#D97706", alpha=0.96),
        )
    else:
        dbic = float(fit_raw["delta_bic_dust"])
        t0 = float(fit_raw["teff_h0_k"])
        av0 = float(fit_raw["av_fit_h0"])
        a0 = float(fit_raw["a_star_h0"])
        t1 = float(fit_raw["teff_h1_k"])
        av1 = float(fit_raw["av_fit_h1"])
        td = float(fit_raw["t_dust_k"])
        as1 = float(fit_raw["a_star_h1"])
        ad1 = float(fit_raw["a_dust_h1"])

        att1 = 10.0 ** (-0.4 * av1 * k_grid)
        if dbic > 15.0:
            f_phot_grid = as1 * planck_nu_shape(lam_grid, t1) * att1
            f_tot_grid = f_phot_grid + ad1 * planck_nu_shape(lam_grid, td) * att1
            ax.plot(lam_grid, f_phot_grid, "--", color=C_PHOT, lw=1.3, label=f"CCM89 phot. ({t1:.0f} K, $A_V$={av1:.2f})")
            ax.plot(lam_grid, f_tot_grid, "-", color=C_DUST, lw=1.8, label=f"+ Warm dust ({td:.0f} K)")
        else:
            att0 = 10.0 ** (-0.4 * av0 * k_grid)
            f_phot_grid = a0 * planck_nu_shape(lam_grid, t0) * att0
            ax.plot(lam_grid, f_phot_grid, "--", color=C_PHOT, lw=1.5, label=f"CCM89 phot. ({t0:.0f} K, $A_V$={av0:.2f})")

        ax.errorbar(
            lam_spx, f_spx, yerr=fe_spx, fmt="o", ms=3.0, color=C_SPX, ecolor="#93C5FD",
            elinewidth=0.7, capsize=0, alpha=0.9, label=f"SPHEREx ({len(lam_spx)} ch)", rasterized=True
        )
        if bb_lam:
            ax.scatter(bb_lam, bb_f, marker="s", s=28, color="#0F172A", zorder=6, label="Gaia/2MASS/CatWISE")

        z305 = float(fit_raw["z_305"])
        zpah = float(fit_raw["z_pah_329"])
        debl_str = ""
        if fit_debl is not None:
            debl_str = f"\nDebl. CatWISE $\\Delta\\mathrm{{BIC}}={float(fit_debl['delta_bic_dust']):+.1f}$"
        txt = f"CCM89 $\\Delta\\mathrm{{BIC}}={dbic:+.1f}${debl_str}\n$Z_{{3.05}}={z305:+.2f}$, $Z_{{\\mathrm{{PAH}}}}={zpah:+.2f}$"
        ax.text(
            0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#94A3B8", alpha=0.94),
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.54, 5.35)
    all_y = np.concatenate([f_spx, np.asarray(bb_f)]) if bb_f else f_spx
    if len(all_y) > 0:
        ax.set_ylim(max(np.min(all_y) * 0.42, 1e-3), np.max(all_y) * 2.5)
    ax.set_xticks([0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Wavelength ($\mu$m)")
    ax.set_ylabel("Flux density (mJy)")
    ax.grid(True, which="both", alpha=0.4)

    y_top = ax.get_ylim()[1]
    ax.text(3.05, y_top * 0.88, r"H$_2$O", ha="center", va="top", fontsize=6.4, color="#0369A1")
    ax.text(3.31, y_top * 0.68, "PAH", ha="center", va="top", fontsize=6.2, color="#B45309")
    ax.text(4.27, y_top * 0.88, r"CO$_2$", ha="center", va="top", fontsize=6.4, color="#7E22CE")

    if show_legend:
        ax.legend(loc=legend_loc, ncol=1, fontsize=6.8, framealpha=0.90)


def plot_controls_bar(ax: plt.Axes, b: Dict[str, Any], target_depth: float) -> None:
    ctrls = b["s3"]["gate5_controls"].get("controls", [])
    n_c = len(ctrls)
    coinc = int(b["s3"]["gate5_controls"].get("n_controls_dipping_simultaneously", 0))
    vals = [float(c.get("max_dm_in_dipwin", 0.0)) for c in ctrls]
    p98s = [float(c.get("p98_dm", 0.0)) for c in ctrls]
    x = np.arange(n_c + 1)
    y = [target_depth] + vals
    colors = [C_ZR] + [C_CTRL] * n_c
    ax.bar(x, y, color=colors, edgecolor="#1E293B", linewidth=0.6, width=0.72)
    ax.axhline(0.35, color="#B91C1C", ls=":", lw=1.1, label="0.35 mag cut")
    step = 3 if n_c >= 12 else 2
    ticks = [0] + list(range(step, n_c + 1, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels(["Tgt"] + [f"C{i}" for i in ticks[1:]], fontsize=7.6)
    ax.set_ylabel(r"Max $\Delta m$ in window (mag)")
    ax.set_ylim(0, max(target_depth * 1.22, 0.5))
    ax.grid(True, axis="y", alpha=0.5)
    med_p98 = float(np.median(p98s)) if p98s else np.nan
    ax.text(
        0.96, 0.94, f"Coinc dips: {coinc}/{n_c}\nMed p98: {med_p98:.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94A3B8", alpha=0.92),
    )
    ax.legend(loc="center right", fontsize=7.0)


def plot_cutouts_pair(ax_opt: plt.Axes, ax_spx: plt.Axes, sid: int, b: Dict[str, Any]) -> None:
    ra_deg = float(b["r3a"]["ra"])
    dec_deg = float(b["r3a"]["dec"])
    debl = b["a11"].get("deblend_neighbors", {})

    opt_jpg = CUT_DIR / f"{sid}_optical_36arcsec.jpg"
    opt_gif = CUT_DIR / f"{sid}_optical_36arcsec.gif"
    opt_file = opt_jpg if opt_jpg.exists() else opt_gif
    if opt_file.exists():
        im = Image.open(opt_file).convert("RGB")
        ax_opt.imshow(np.asarray(im))
        h, w = im.size[1], im.size[0]
        cx, cy = w / 2.0, h / 2.0
        rad_px = (6.5 / 36.0) * w
        circ = plt.Circle((cx, cy), rad_px, fill=False, edgecolor="#22C55E", lw=1.2, ls="--")
        ax_opt.add_patch(circ)
        ax_opt.plot([cx - 6, cx + 6], [cy, cy], color="#FACC15", lw=0.9)
        ax_opt.plot([cx, cx], [cy - 6, cy + 6], color="#FACC15", lw=0.9)
        # Overlay brightest IR neighbor <15" if it is bright (e.g., 2061363785601201280 9.0" SSE red giant)
        bnb = debl.get("brightest_cw_neighbor_15arcsec")
        if bnb and debl.get("neighbor_w1_flux_ratio", 0.0) > 1.0:
            dra_arcsec = (float(bnb["ra"]) - ra_deg) * math.cos(math.radians(dec_deg)) * 3600.0
            ddec_arcsec = (float(bnb["dec"]) - dec_deg) * 3600.0
            # Optical cutout: North up (smaller y), East left (smaller x)
            nx = cx - (dra_arcsec / 36.0) * w
            ny = cy - (ddec_arcsec / 36.0) * h
            ax_opt.scatter([nx], [ny], marker="D", s=34, facecolors="none", edgecolors="#38BDF8", linewidths=1.3, zorder=8)
    nbs = b["s3"].get("gate6_true_neighbors", [])
    nn_arcsec = min([n["sep_arcsec"] for n in nbs]) if nbs else 99.0
    nn_str = f"{nn_arcsec:.1f}\"" if nn_arcsec < 90 else ">20\""
    surv_short = "DESI LS" if "DESI" in str(b["r3b"].get("cutout_survey", "")) else "DSS2-R"
    ax_opt.set_title(f"{surv_short} 36\" (near {nn_str})", fontsize=8.4)
    ax_opt.set_xticks([])
    ax_opt.set_yticks([])

    fits_file = CUT_DIR / f"{sid}_spherex_D4.fits"
    if fits_file.exists():
        with fits.open(fits_file, memmap=False) as hdul:
            data = None
            hdr = None
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim == 2:
                    data = np.asarray(hdu.data, dtype=float)
                    hdr = hdu.header
                    break
            if data is not None and hdr is not None:
                fin = data[np.isfinite(data)]
                if len(fin) > 0:
                    vmin, vmax = np.percentile(fin, [5, 99.2])
                    ax_spx.imshow(data, origin="lower", cmap="inferno", vmin=vmin, vmax=max(vmax, vmin + 1e-3))
                    wcs = WCS(hdr)
                    px, py = wcs.world_to_pixel(SkyCoord(ra_deg * u.deg, dec_deg * u.deg))
                    ax_spx.plot(float(px), float(py), "+", color="#38BDF8", ms=10, mew=1.6, zorder=9)
                    # Overlay brightest CatWISE neighbor <15" via exact FITS WCS
                    bnb = debl.get("brightest_cw_neighbor_15arcsec")
                    if bnb and debl.get("neighbor_w1_flux_ratio", 0.0) > 0.3:
                        npx, npy = wcs.world_to_pixel(SkyCoord(float(bnb["ra"]) * u.deg, float(bnb["dec"]) * u.deg))
                        ax_spx.plot(
                            float(npx), float(npy), "D", mfc="none", mec="#22C55E", ms=8, mew=1.4, zorder=10
                        )
                    ax_spx.set_xlim(-0.5, data.shape[1] - 0.5)
                    ax_spx.set_ylim(-0.5, data.shape[0] - 0.5)
    spx_title = "SPHEREx D4 (WCS; ◆=9\" giant)" if sid == 2061363785601201280 else "SPHEREx D4 (30\", WCS +)"
    ax_spx.set_title(spx_title, fontsize=8.1)
    ax_spx.set_xticks([])
    ax_spx.set_yticks([])


def make_plate_01_2536139400439072384(df3a: pd.DataFrame, df3b: pd.DataFrame, audit: Dict[str, Any]) -> Dict[str, Any]:
    sid = 2536139400439072384
    b = load_star_bundle(sid, df3a, df3b, audit)
    gt, gdm, ge, _ = get_gaia_dm(b["s3"])
    zt_r, zdm_r, ze_r, _ = get_ztf_dm(b["s2"], "zr")
    zt_g, zdm_g, ze_g, _ = get_ztf_dm(b["s2"], "zg")
    vm, vw1, vw1e, _ = bin_neowise_visits(b["s3"]["gate2_neowise"])
    w1_pre = float(audit["catch1_aw1_ar_2536"]["w1_pre2019_base"])
    w1_dm = vw1 - w1_pre
    aw1_ar = float(audit["catch1_aw1_ar_2536"]["a_w1_over_a_r_inferred_pre2019"])
    aw1_ag = float(audit["catch1_aw1_ar_2536"]["a_w1_over_a_g_pre2019"])
    aw1_val = float(audit["catch1_aw1_ar_2536"]["a_w1_pre2019"])

    m19 = (zt_r >= 58640) & (zt_r <= 58710)
    idx_r19 = int(np.argmax(zdm_r[m19]))
    t_r19 = float(zt_r[m19][idx_r19])
    dm_r19 = float(zdm_r[m19][idx_r19])

    fig = plt.figure(figsize=(14.6, 8.4))
    gs_top = gridspec.GridSpec(1, 12, figure=fig, top=0.91, bottom=0.53, left=0.06, right=0.98, wspace=0.65)
    gs_bot = gridspec.GridSpec(1, 15, figure=fig, top=0.43, bottom=0.08, left=0.06, right=0.98, wspace=0.95)
    ax_lc = fig.add_subplot(gs_top[0, 0:7])
    ax_zm = fig.add_subplot(gs_top[0, 7:12])
    ax_sed = fig.add_subplot(gs_bot[0, 0:6])
    ax_ctrl = fig.add_subplot(gs_bot[0, 6:10])
    ax_opt = fig.add_subplot(gs_bot[0, 10:12])
    ax_spx = fig.add_subplot(gs_bot[0, 13:15])

    ax_lc.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=3.2, color=C_ZR, alpha=0.82, elinewidth=0.6, label=f"ZTF zr (n={len(zt_r)})", rasterized=True)
    ax_lc.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=2.8, color=C_ZG, alpha=0.72, elinewidth=0.6, label=f"ZTF zg (n={len(zt_g)})", rasterized=True)
    ax_lc.errorbar(gt, gdm, yerr=ge, fmt="^", ms=4.5, color=C_GAIA, alpha=0.92, elinewidth=0.7, label=f"Gaia DR4 G (n={len(gt)})", zorder=5)
    ax_lc.errorbar(vm, w1_dm, yerr=vw1e, fmt="D", ms=4.5, color=C_NW, alpha=0.92, elinewidth=0.8, label=f"NEOWISE W1 ({len(vm)} visits)", zorder=6)
    ax_lc.axvspan(58350, 58385, color="#FDE68A", alpha=0.35)
    ax_lc.axvspan(58665, 58695, color="#FECACA", alpha=0.38)
    ax_lc.invert_yaxis()
    ax_lc.set_ylim(2.95, -0.35)
    ax_lc.set_xlabel("Time (MJD)")
    ax_lc.set_ylabel(r"Dimming $\Delta m = m - m_0$ (mag)")
    ax_lc.set_title("A. Full Triple-Archive Light Curve (Gaia DR4 + ZTF DR23 + NEOWISE-R)")
    ax_lc.grid(True, alpha=0.5)
    ax_lc.legend(loc="lower left", ncol=2, fontsize=7.4)

    ax_zm.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o-", ms=4.2, lw=0.8, color=C_ZR, label="ZTF zr")
    ax_zm.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s-", ms=3.8, lw=0.8, color=C_ZG, label="ZTF zg")
    ax_zm.errorbar(gt, gdm, yerr=ge, fmt="^", ms=5.8, color=C_GAIA, zorder=6, label="Gaia G")
    ax_zm.errorbar(vm, w1_dm, yerr=vw1e, fmt="D", ms=6.2, color=C_NW, zorder=7, label="NEOWISE W1")
    ax_zm.set_xlim(58635, 58720)
    ax_zm.invert_yaxis()
    ax_zm.set_ylim(2.98, -0.25)
    ax_zm.set_xlabel("Time (MJD, 2019 Jun–Aug)")
    ax_zm.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_zm.set_title("B. 2019 Jul MJD-Locked Large-Grain Extinction Test")
    ax_zm.grid(True, alpha=0.5)
    ax_zm.annotate(
        f"W1 +{aw1_val:.2f} mag (MJD 58671.2)\n$A_{{W1}}/A_r={aw1_ar:.3f}$, $A_{{W1}}/A_g={aw1_ag:.3f}$\n(4–6× ISM → large grains)",
        xy=(58671.2, aw1_val), xytext=(58637, 1.48),
        arrowprops=dict(arrowstyle="->", color=C_NW, lw=1.1),
        fontsize=7.1, color=C_NW, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_NW, alpha=0.94),
    )
    ax_zm.annotate(
        f"ZTF zr +{dm_r19:.2f} mag\n(MJD {t_r19:.1f})",
        xy=(t_r19, dm_r19), xytext=(58686, 2.38),
        arrowprops=dict(arrowstyle="->", color=C_ZR, lw=1.1),
        fontsize=7.3, color=C_ZR, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_ZR, alpha=0.92),
    )
    ax_zm.legend(loc="upper right", fontsize=7.2)

    plot_spherex_sed(ax_sed, b, legend_loc="lower left", deblended_mode=False)
    ax_sed.set_title("C. 86-ch SPHEREx DR1 CCM89 SED (Cold/Dark Occulter)")
    plot_controls_bar(ax_ctrl, b, float(b["r3a"]["ztf_depth_max"]))
    ax_ctrl.set_title("D. 10 Matched Field Controls")
    plot_cutouts_pair(ax_opt, ax_spx, sid, b)

    fig.suptitle("Gaia DR4 2536139400439072384 — 90.6 pc SGP M-Dwarf (v1.1 Extension)", fontsize=12.0, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_01_2536139400439072384_triple_archive")


def make_plate_02_2061363785601201280(df3a: pd.DataFrame, df3b: pd.DataFrame, audit: Dict[str, Any]) -> Dict[str, Any]:
    sid = 2061363785601201280
    b = load_star_bundle(sid, df3a, df3b, audit)
    gt, gdm, ge, _ = get_gaia_dm(b["s3"])
    zt_r, zdm_r, ze_r, _ = get_ztf_dm(b["s2"], "zr")
    zt_g, zdm_g, ze_g, _ = get_ztf_dm(b["s2"], "zg")

    c2 = audit["catch2_period_2061"]
    p_lin = float(c2["linear_ephemeris_cent"]["P_d"])
    t0_lin = float(c2["linear_ephemeris_cent"]["t0_mjd"])
    r_ray = float(c2["rayleigh_global_best"]["rayleigh_R"])

    fig = plt.figure(figsize=(14.6, 8.4))
    gs_top = gridspec.GridSpec(1, 12, figure=fig, top=0.91, bottom=0.53, left=0.06, right=0.98, wspace=0.68)
    gs_bot = gridspec.GridSpec(1, 15, figure=fig, top=0.43, bottom=0.08, left=0.06, right=0.98, wspace=0.95)
    ax_lc = fig.add_subplot(gs_top[0, 0:6])
    ax_ph = fig.add_subplot(gs_top[0, 6:9])
    ax_z2 = fig.add_subplot(gs_top[0, 9:12])
    ax_sed = fig.add_subplot(gs_bot[0, 0:6])
    ax_ctrl = fig.add_subplot(gs_bot[0, 6:10])
    ax_opt = fig.add_subplot(gs_bot[0, 10:12])
    ax_spx = fig.add_subplot(gs_bot[0, 13:15])

    ax_lc.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=2.4, color=C_ZR, alpha=0.75, elinewidth=0.5, label=f"ZTF zr (n={len(zt_r)})", rasterized=True)
    ax_lc.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=2.2, color=C_ZG, alpha=0.65, elinewidth=0.5, label=f"ZTF zg (n={len(zt_g)})", rasterized=True)
    ax_lc.errorbar(gt, gdm, yerr=ge, fmt="^", ms=4.5, color=C_GAIA, alpha=0.95, elinewidth=0.7, label=f"Gaia DR4 G (n={len(gt)})", zorder=6)
    ep_colors = ["#FDE68A", "#BFDBFE", "#FECACA", "#DDD6FE"]
    for idx, ep in enumerate(c2["episodes"]):
        ax_lc.axvspan(ep["mjd_start"], ep["mjd_end"], color=ep_colors[idx % len(ep_colors)], alpha=0.42)
        t_pred = t0_lin + idx * p_lin
        ax_lc.axvline(t_pred, color="#334155", ls=":", lw=0.8, alpha=0.75)
    ax_lc.invert_yaxis()
    ax_lc.set_ylim(1.90, -0.25)
    ax_lc.set_xlabel("Time (MJD)")
    ax_lc.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_lc.set_title(f"A. 4 Recurring Episodes (P = {p_lin:.1f} d / 2.85 yr Linear Ephemeris)")
    ax_lc.grid(True, alpha=0.5)
    ax_lc.annotate("Ep1 (2017)\nGaia 0.84 mag", xy=(57775, 0.84), xytext=(57300, 1.38),
                   arrowprops=dict(arrowstyle="->", color=C_GAIA, lw=0.9), fontsize=7.0, color="#B45309")
    ax_lc.annotate("Ep2 (2019–20)\nzg 1.20 mag", xy=(58804, 1.15), xytext=(58420, 1.62),
                   arrowprops=dict(arrowstyle="->", color=C_ZG, lw=0.9), fontsize=7.0, color="#0F766E")
    ax_lc.annotate("Ep3 (2022)\nzr 1.17 / zg 1.75", xy=(59817, 1.72), xytext=(59890, 1.56),
                   arrowprops=dict(arrowstyle="->", color=C_ZR, lw=0.9), fontsize=7.0, color=C_ZR)
    ax_lc.annotate("Ep4 (2025)\nzg 0.57 mag", xy=(60926, 0.57), xytext=(60350, 0.92),
                   arrowprops=dict(arrowstyle="->", color="#6D28D9", lw=0.9), fontsize=7.0, color="#6D28D9")
    ax_lc.legend(loc="lower left", ncol=2, fontsize=7.2)

    # Panel B1: Phase-folded on P = 1042.1 d
    def fold_phase(t_arr: np.ndarray) -> np.ndarray:
        ph = ((t_arr - t0_lin) / p_lin + 0.5) % 1.0 - 0.5
        return ph

    ax_ph.scatter(fold_phase(zt_r), zdm_r, s=8, color=C_ZR, alpha=0.65, label="ZTF zr", rasterized=True)
    ax_ph.scatter(fold_phase(zt_g), zdm_g, s=7, color=C_ZG, alpha=0.55, label="ZTF zg", rasterized=True)
    ax_ph.scatter(fold_phase(gt), gdm, s=16, marker="^", color=C_GAIA, alpha=0.95, zorder=6, label="Gaia G")
    ax_ph.axvspan(-0.12, 0.12, color="#FEF08A", alpha=0.35)
    ax_ph.set_xlim(-0.5, 0.5)
    ax_ph.invert_yaxis()
    ax_ph.set_ylim(1.88, -0.18)
    ax_ph.set_xlabel(f"Phase (P = {p_lin:.1f} d)")
    ax_ph.set_ylabel(r"$\Delta m$ (mag)")
    ax_ph.set_title("B1. 4-Cycle Phase Fold")
    ax_ph.text(
        0.04, 0.06, f"Rayleigh $R={r_ray:.3f}$\n97.8% faint in $|\\phi|\\leq 0.12$\nNext: Feb–May 2028",
        transform=ax_ph.transAxes, fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#334155", alpha=0.93),
    )
    ax_ph.grid(True, alpha=0.5)

    # Panel B2: 2022 ZTF chromatic zoom
    ax_z2.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=3.5, color=C_ZR, label="ZTF zr")
    ax_z2.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=3.3, color=C_ZG, label="ZTF zg")
    ax_z2.set_xlim(59765, 59870)
    ax_z2.invert_yaxis()
    ax_z2.set_ylim(1.88, -0.15)
    ax_z2.set_xlabel("MJD (2022 Ep3)")
    ax_z2.set_title("B2. 2022 Chromatic Eclipse")
    ax_z2.text(
        0.05, 0.08, r"$R_{\mathrm{dip}} = \frac{d(g-r)}{dr} = +0.460$",
        transform=ax_z2.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=C_ZG, alpha=0.92),
    )
    ax_z2.grid(True, alpha=0.5)
    ax_z2.legend(loc="upper right", fontsize=7.0)

    plot_spherex_sed(ax_sed, b, legend_loc="lower left", deblended_mode=True)
    ax_sed.set_title("C. Deblended SED vs. Blended SPHEREx 6.2\" Aperture")
    plot_controls_bar(ax_ctrl, b, float(b["r3a"]["ztf_depth_max"]))
    ax_ctrl.set_title("D. 15 Matched Field Controls")
    plot_cutouts_pair(ax_opt, ax_spx, sid, b)

    fig.suptitle("Gaia DR4 2061363785601201280 — 4-Dip ~1,042 d Cygnus Occulter (v1.1 Deblended)", fontsize=11.8, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_02_2061363785601201280_dual_70d_warm_disk")


def make_plate_03_3340997133336271232(df3a: pd.DataFrame, df3b: pd.DataFrame, audit: Dict[str, Any]) -> Dict[str, Any]:
    sid = 3340997133336271232
    b = load_star_bundle(sid, df3a, df3b, audit)
    gt, gdm, ge, _ = get_gaia_dm(b["s3"])
    zt_r, zdm_r, ze_r, _ = get_ztf_dm(b["s2"], "zr")
    zt_g, zdm_g, ze_g, _ = get_ztf_dm(b["s2"], "zg")

    fig = plt.figure(figsize=(14.6, 8.4))
    gs_top = gridspec.GridSpec(1, 12, figure=fig, top=0.91, bottom=0.53, left=0.06, right=0.98, wspace=0.65)
    gs_bot = gridspec.GridSpec(1, 15, figure=fig, top=0.43, bottom=0.08, left=0.06, right=0.98, wspace=0.95)
    ax_lc = fig.add_subplot(gs_top[0, 0:7])
    ax_zm = fig.add_subplot(gs_top[0, 7:12])
    ax_sed = fig.add_subplot(gs_bot[0, 0:6])
    ax_ctrl = fig.add_subplot(gs_bot[0, 6:10])
    ax_opt = fig.add_subplot(gs_bot[0, 10:12])
    ax_spx = fig.add_subplot(gs_bot[0, 13:15])

    ax_lc.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=3.0, color=C_ZR, alpha=0.80, elinewidth=0.5, label=f"ZTF zr (n={len(zt_r)})", rasterized=True)
    ax_lc.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=2.6, color=C_ZG, alpha=0.72, elinewidth=0.5, label=f"ZTF zg (n={len(zt_g)})", rasterized=True)
    ax_lc.errorbar(gt, gdm, yerr=ge, fmt="^", ms=4.6, color=C_GAIA, alpha=0.95, elinewidth=0.7, label=f"Gaia DR4 G (n={len(gt)})", zorder=6)
    ax_lc.axvspan(58495, 58565, color="#FDE68A", alpha=0.40)
    ax_lc.axvspan(59790, 59845, color="#FECACA", alpha=0.40)
    ax_lc.invert_yaxis()
    ax_lc.set_ylim(1.25, -0.22)
    ax_lc.set_xlabel("Time (MJD)")
    ax_lc.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_lc.set_title("A. Multi-Archive Light Curve (396 pc Isolated Gaia DR4 YSO K-Dwarf)")
    ax_lc.grid(True, alpha=0.5)
    ax_lc.legend(loc="lower left", ncol=3, fontsize=7.4)

    ax_zm.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o-", ms=4.2, lw=0.8, color=C_ZR, label="ZTF zr (2022)")
    ax_zm.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s-", ms=3.8, lw=0.8, color=C_ZG, label="ZTF zg (2022)")
    ax_zm.set_xlim(59785, 59855)
    ax_zm.invert_yaxis()
    ax_zm.set_ylim(1.25, -0.15)
    ax_zm.set_xlabel("Time (MJD, 2022 Aug–Sep)")
    ax_zm.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_zm.set_title("B. 2022 Multi-Week Dip (1.02 mag, 0 Neighbors in 20\")")
    ax_zm.text(
        0.04, 0.08, "Also MJD-locked 2019 Feb–Mar dip:\nGaia G +0.70 mag & ZTF +0.64 mag\n0 hits across Dec 2026 catalogs",
        transform=ax_zm.transAxes, fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GAIA, alpha=0.92),
    )
    ax_zm.grid(True, alpha=0.5)
    ax_zm.legend(loc="upper right", fontsize=7.2)

    plot_spherex_sed(ax_sed, b, legend_loc="lower left", deblended_mode=False)
    td = float(b["a11"]["sed_v11_ccm89_raw_spherex"]["t_dust_k"])
    ax_sed.set_title(f"C. 86-ch SPHEREx CCM89 SED ({td:.0f} K Warm Disk, IR-Clean)")
    plot_controls_bar(ax_ctrl, b, float(b["r3a"]["ztf_depth_max"]))
    ax_ctrl.set_title("D. 15 Matched Field Controls")
    plot_cutouts_pair(ax_opt, ax_spx, sid, b)

    fig.suptitle("Gaia DR4 3340997133336271232 — Isolated 396 pc Warm-Disk Dipper (v1.1)", fontsize=12.0, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_03_3340997133336271232_isolated_735K_disk")


def make_plate_04_vsx_sr_refutation(df3a: pd.DataFrame, df3b: pd.DataFrame, df_all: pd.DataFrame, audit: Dict[str, Any]) -> Dict[str, Any]:
    sids = [
        (446000815749652608, "VSX: SR, P=271 d"),
        (2058938331676835328, "VSX: SR, P=132 d"),
        (1836886632662855680, "VSX: SR, P=88 d"),
    ]
    fig = plt.figure(figsize=(15.0, 10.6))
    gs = gridspec.GridSpec(3, 14, figure=fig, top=0.92, bottom=0.06, left=0.06, right=0.98, hspace=0.42, wspace=0.95)

    for row_i, (sid, vsx_lbl) in enumerate(sids):
        b = load_star_bundle(sid, df3a, df3b, audit)
        gt, gdm, ge, _ = get_gaia_dm(b["s3"])
        zt_r, zdm_r, ze_r, _ = get_ztf_dm(b["s2"], "zr")
        zt_g, zdm_g, ze_g, _ = get_ztf_dm(b["s2"], "zg")

        ax_lc = fig.add_subplot(gs[row_i, 0:6])
        ax_sed = fig.add_subplot(gs[row_i, 6:11])
        ax_hr = fig.add_subplot(gs[row_i, 11:14])

        ax_lc.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=2.2, color=C_ZR, alpha=0.72, elinewidth=0.4, label="ZTF zr", rasterized=True)
        ax_lc.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=2.0, color=C_ZG, alpha=0.58, elinewidth=0.4, label="ZTF zg", rasterized=True)
        ax_lc.errorbar(gt, gdm, yerr=ge, fmt="^", ms=4.0, color=C_GAIA, alpha=0.95, elinewidth=0.6, label="Gaia G", zorder=6)
        if sid == 446000815749652608:
            vm, vw1, vw1e, _ = bin_neowise_visits(b["s3"]["gate2_neowise"])
            if len(vm):
                ax_lc.errorbar(vm, vw1 - np.median(vw1), yerr=vw1e, fmt="D", ms=3.8, color=C_NW, label="NEOWISE W1", zorder=7)
        ax_lc.invert_yaxis()
        ymax = max(float(np.nanpercentile(zdm_r, 99.8)) + 0.25, 1.0)
        ax_lc.set_ylim(ymax, -0.35)
        ax_lc.set_ylabel(r"$\Delta m$ (mag)")
        if row_i == 2:
            ax_lc.set_xlabel("Time (MJD)")
        ax_lc.set_title(f"Gaia {sid} (refutes {vsx_lbl})", fontsize=9.0)
        ax_lc.grid(True, alpha=0.45)
        ax_lc.legend(loc="lower left", ncol=4 if sid == 446000815749652608 else 3, fontsize=6.9)

        plot_spherex_sed(ax_sed, b, show_legend=(row_i == 0), legend_loc="upper left", deblended_mode=False)
        td11 = float(b["a11"]["sed_v11_ccm89_raw_spherex"]["t_dust_k"])
        ax_sed.set_title(f"SPHEREx CCM89 ({int(b['r3b']['spx_n_dense'])} ch): {td11:.0f} K Dust", fontsize=9.0)
        if row_i < 2:
            ax_sed.set_xlabel("")

        ax_hr.scatter(df_all["bp_rp"], df_all["abs_mag_g"], s=5, color="#CBD5E1", alpha=0.6, rasterized=True)
        ax_hr.axhspan(-3.0, 1.5, color="#FEE2E2", alpha=0.55)
        ax_hr.text(2.4, -0.8, "SR Red-Giant\nLocus ($M_G < 1.5$)", ha="center", va="center", fontsize=7.2, color="#991B1B", fontweight="bold")
        mg = float(b["r3a"]["abs_mag_g"])
        bprp = float(b["r3a"]["bp_rp"])
        ax_hr.scatter([bprp], [mg], s=95, marker="*", color=C_ZR, edgecolor="black", linewidth=0.7, zorder=8)
        ax_hr.set_xlim(0.5, 4.2)
        ax_hr.set_ylim(12.0, -2.5)
        ax_hr.set_ylabel(r"$M_G$ (mag)")
        if row_i == 2:
            ax_hr.set_xlabel(r"$G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)")
        ax_hr.set_title(f"FGK ($M_G={mg:.2f}$, Ctrl 0/15)", fontsize=8.6)
        ax_hr.grid(True, alpha=0.45)

    fig.suptitle("Refutation of 3 VSX 'SR' Labels -> CCM89-Verified Warm-Disk FGK Dippers", fontsize=12.0, fontweight="bold", y=0.975)
    return save_plate(fig, "proof_04_vsx_sr_refutation_trio")


def make_plate_05_funnel_and_cd(df_all: pd.DataFrame, df_pool: pd.DataFrame, df3a: pd.DataFrame, df3b: pd.DataFrame) -> Dict[str, Any]:
    sh = json.loads((REPO / "cd_work/sealed_holdout_evaluation.json").read_text(encoding="utf-8"))
    gold_b1 = [2536139400439072384, 2061363785601201280, 3340997133336271232]
    gold_b2 = [446000815749652608, 2058938331676835328, 1836886632662855680]

    fig = plt.figure(figsize=(14.2, 8.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, top=0.91, bottom=0.07, left=0.08, right=0.97, hspace=0.38, wspace=0.28)
    ax_fun = fig.add_subplot(gs[0, 0])
    ax_sky = fig.add_subplot(gs[0, 1], projection="aitoff")
    ax_cmd = fig.add_subplot(gs[1, 0])
    ax_cd = fig.add_subplot(gs[1, 1])

    stages = [
        "1. Gaia DR4 Deep-Skew\n(7 HEALPix octants)",
        "2. FGKM Parallax Cut\n(M_G>3.5, G<=16.5)",
        "3. Clean Spurious Filter",
        "4. Non-Periodic Pool\n(UNCL + YSO)",
        "5. ZTF Footprint Audited",
        "6. ZTF Dimming >=0.4 mag",
        "7. Alias-Free Aperiodic",
        "8. 7-Gate GOLD Survivors",
    ]
    counts = [10535, 1651, 1399, 288, 175, 72, 30, 6]
    y_pos = np.arange(len(stages))[::-1]
    colors = ["#94A3B8", "#64748B", "#475569", "#3B82F6", "#2563EB", "#0D9488", "#D97706", "#DC2626"]
    ax_fun.barh(y_pos, counts, color=colors, edgecolor="#1E293B", linewidth=0.6)
    ax_fun.set_xscale("log")
    ax_fun.set_xlim(1, 50000)
    ax_fun.set_yticks(y_pos)
    ax_fun.set_yticklabels(stages, fontsize=8.0)
    for y, c in zip(y_pos, counts):
        ax_fun.text(c * 1.18, y, f"{c:,}", va="center", ha="left", fontsize=8.2, fontweight="bold")
    ax_fun.set_xlabel("Candidate count (log scale)")
    ax_fun.set_title("A. All-Sky Gaia DR4 x ZTF DR23 x SPHEREx DR1 Funnel")
    ax_fun.grid(True, axis="x", alpha=0.5)

    def gal_rad(l_deg: np.ndarray, b_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        l_wrap = np.where(l_deg > 180.0, l_deg - 360.0, l_deg)
        return np.deg2rad(-l_wrap), np.deg2rad(b_deg)

    lp, bp = gal_rad(df_pool["l"].to_numpy(float), df_pool["b"].to_numpy(float))
    ax_sky.scatter(lp, bp, s=10, color="#94A3B8", alpha=0.55, label=f"Stage 1 Pool ({len(df_pool)})")
    l3, b3 = gal_rad(df3a["l"].to_numpy(float), df3a["b"].to_numpy(float))
    ax_sky.scatter(l3, b3, s=22, color="#2563EB", alpha=0.80, label=f"Stage 2B Aperiodic ({len(df3a)})")

    sub_b1 = df3a[df3a["source_id"].isin(gold_b1)]
    ln, bn = gal_rad(sub_b1["l"].to_numpy(float), sub_b1["b"].to_numpy(float))
    ax_sky.scatter(ln, bn, s=115, marker="*", color="#DC2626", edgecolor="black", lw=0.7, zorder=8, label="3 Bundle-1 GOLD Dippers")

    sub_b2 = df3a[df3a["source_id"].isin(gold_b2)]
    lr, br = gal_rad(sub_b2["l"].to_numpy(float), sub_b2["b"].to_numpy(float))
    ax_sky.scatter(lr, br, s=72, marker="D", color="#F59E0B", edgecolor="black", lw=0.7, zorder=7, label="3 Refuted VSX 'SR'")
    ax_sky.grid(True, alpha=0.5)
    ax_sky.set_title("B. Galactic Distribution (Aitoff Projection)", pad=12)
    ax_sky.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.5)

    ax_cmd.scatter(df_all["bp_rp"], df_all["abs_mag_g"], s=8, color="#CBD5E1", alpha=0.65, label=f"Clean FGKM ({len(df_all)})", rasterized=True)
    ax_cmd.scatter(df_pool["bp_rp"], df_pool["abs_mag_g"], s=14, color="#60A5FA", alpha=0.75, label=f"Non-periodic Pool ({len(df_pool)})")
    ax_cmd.scatter(sub_b2["bp_rp"], sub_b2["abs_mag_g"], s=75, marker="D", color="#F59E0B", edgecolor="black", lw=0.7, zorder=7, label="3 Refuted VSX 'SR'")
    ax_cmd.scatter(sub_b1["bp_rp"], sub_b1["abs_mag_g"], s=140, marker="*", color="#DC2626", edgecolor="black", lw=0.7, zorder=8, label="3 Bundle-1 GOLD")
    offsets = {
        2061363785601201280: (-0.58, -0.75),
        3340997133336271232: (0.28, -0.55),
        2536139400439072384: (-0.95, -0.35),
    }
    for _, r in sub_b1.iterrows():
        sid = int(r["source_id"])
        dx, dy = offsets[sid]
        ax_cmd.annotate(str(sid)[:7] + "...", (r["bp_rp"], r["abs_mag_g"]),
                        xytext=(r["bp_rp"] + dx, r["abs_mag_g"] + dy),
                        fontsize=7.6, fontweight="bold", color="#991B1B",
                        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.7))
    ax_cmd.invert_yaxis()
    ax_cmd.set_xlim(0.4, 3.8)
    ax_cmd.set_ylim(12.2, 2.8)
    ax_cmd.set_xlabel(r"$G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)")
    ax_cmd.set_ylabel(r"Absolute $M_G$ (mag)")
    ax_cmd.set_title("C. Gaia DR4 Color-Magnitude Diagram")
    ax_cmd.grid(True, alpha=0.5)
    ax_cmd.legend(loc="lower left", fontsize=7.4)

    metrics = ["Composite S", "PR-AUC", "F0.5", "tau_rec", "1 - FPR"]
    c1_opt = [sh["starter_baseline_c1"]["opt"][k] for k in ("score_S", "pr_auc", "f05", "tau_recovery")] + [1.0 - sh["starter_baseline_c1"]["opt"]["fpr_impostor"]]
    c6_opt = [sh["champion_c674"]["opt"][k] for k in ("score_S", "pr_auc", "f05", "tau_recovery")] + [1.0 - sh["champion_c674"]["opt"]["fpr_impostor"]]
    c1_hld = [sh["starter_baseline_c1"]["holdout"][k] for k in ("score_S", "pr_auc", "f05", "tau_recovery")] + [1.0 - sh["starter_baseline_c1"]["holdout"]["fpr_impostor"]]
    c6_hld = [sh["champion_c674"]["holdout"][k] for k in ("score_S", "pr_auc", "f05", "tau_recovery")] + [1.0 - sh["champion_c674"]["holdout"]["fpr_impostor"]]

    x = np.arange(len(metrics))
    w = 0.19
    ax_cd.bar(x - 1.5 * w, c1_opt, w, color="#94A3B8", label="Starter c1 (Opt n=112)")
    ax_cd.bar(x - 0.5 * w, c6_opt, w, color="#2563EB", label="Champion c674 (Opt n=112)")
    ax_cd.bar(x + 0.5 * w, c1_hld, w, color="#CBD5E1", edgecolor="#475569", hatch="//", label="Starter c1 (Holdout n=75)")
    ax_cd.bar(x + 1.5 * w, c6_hld, w, color="#0D9488", edgecolor="#0F766E", hatch="//", label="Champion c674 (Holdout n=75)")
    for xi, v in zip(x + 1.5 * w, c6_hld):
        ax_cd.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F766E")
    ax_cd.set_xticks(x)
    ax_cd.set_xticklabels(metrics, fontsize=8.2)
    ax_cd.set_ylim(0.0, 1.14)
    ax_cd.set_ylabel("Score")
    ax_cd.set_title("D. CD Search Opt vs. Sealed Holdout Generalization")
    ax_cd.grid(True, axis="y", alpha=0.5)
    ax_cd.legend(loc="lower right", ncol=2, fontsize=7.0)

    fig.suptitle("Project Eclipse-Ice — All-Sky Discovery Census & Sealed Benchmark (v1.1)", fontsize=12.0, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_05_allsky_funnel_and_cd_benchmark")


def main() -> None:
    df_all = pd.read_parquet(REPO / "data/allsky_gaia_dr4_fgkm_allclasses.parquet")
    df_pool = pd.read_parquet(REPO / "data/allsky_gaia_dr4_dipper_pool.parquet")
    df3a = pd.read_parquet(REPO / "data/allsky_stage3a_spherex_novelty.parquet")
    df3b = pd.read_parquet(REPO / "data/allsky_stage3b_7gate_finalists.parquet")
    audit = json.loads(AUDIT_V11_PATH.read_text(encoding="utf-8"))

    results = [
        make_plate_01_2536139400439072384(df3a, df3b, audit),
        make_plate_02_2061363785601201280(df3a, df3b, audit),
        make_plate_03_3340997133336271232(df3a, df3b, audit),
        make_plate_04_vsx_sr_refutation(df3a, df3b, df_all, audit),
        make_plate_05_funnel_and_cd(df_all, df_pool, df3a, df3b),
    ]
    # Also mirror compressed JPEGs to findings/assets/ for Skydex bundles
    f_assets = REPO / "findings/assets"
    f_assets.mkdir(parents=True, exist_ok=True)
    for r in results:
        src = OUT_DIR / f"{r['stem']}.jpg"
        dst = f_assets / f"{r['stem']}.jpg"
        dst.write_bytes(src.read_bytes())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
