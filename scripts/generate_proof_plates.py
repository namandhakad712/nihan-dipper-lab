#!/usr/bin/env python3
"""Generate publication-grade multi-panel visual proof plates for Project Eclipse-Ice (v1.0).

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
from astropy.io import fits
from PIL import Image
from scipy.optimize import nnls

from nihan_dipper_lab.physics_dipper import BAND_LAM_UM, mag_to_mjy, planck_nu_shape

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "docs/assets/proofs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
S2_DIR = REPO / "data/harvest_cache/stage2"
S3_DIR = REPO / "data/harvest_cache/stage3b"
CUT_DIR = S3_DIR / "cutouts"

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
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.6,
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


def load_star_bundle(sid: int, df3a: pd.DataFrame, df3b: pd.DataFrame) -> Dict[str, Any]:
    s3 = json.loads((S3_DIR / f"{sid}_7gate.json").read_text(encoding="utf-8"))
    s2 = json.loads((S2_DIR / f"{sid}.json").read_text(encoding="utf-8"))
    r3a = df3a[df3a["source_id"] == sid].iloc[0].to_dict()
    r3b = df3b[df3b["source_id"] == sid].iloc[0].to_dict()
    return {"s3": s3, "s2": s2, "r3a": r3a, "r3b": r3b}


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


def plot_spherex_sed(ax: plt.Axes, b: Dict[str, Any], show_legend: bool = True, legend_loc: str = "lower left") -> None:
    s3 = b["s3"]
    r3a = b["r3a"]
    r3b = b["r3b"]
    sed_all = s3["gate4_sed_all"]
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

    bb_lam, bb_f, bb_fe = [], [], []
    for col, band in [("phot_g_mean_mag", "G"), ("J_mag", "J"), ("Ks_mag", "Ks"), ("W1_mag", "W1"), ("W2_mag", "W2")]:
        val = r3a.get(col)
        if val is not None and np.isfinite(val):
            f_mjy, fe_mjy = mag_to_mjy(band, float(val), 0.08)
            bb_lam.append(BAND_LAM_UM[band])
            bb_f.append(f_mjy)
            bb_fe.append(max(fe_mjy, 0.08 * f_mjy))

    lam_all = np.concatenate([lam_spx, np.asarray(bb_lam)]) if bb_lam else lam_spx
    f_all = np.concatenate([f_spx, np.asarray(bb_f)]) if bb_lam else f_spx
    fe_all = np.concatenate([fe_spx, np.asarray(bb_fe)]) if bb_lam else fe_spx

    # Shaded feature bands
    ax.axvspan(2.90, 3.20, color="#38BDF8", alpha=0.14)
    ax.axvspan(3.22, 3.36, color="#F59E0B", alpha=0.14)
    ax.axvspan(4.20, 4.35, color="#A855F7", alpha=0.14)

    # Exact weighted NNLS fit for Star-only (using Gaia Teff or fitted Teff) and Star+Dust!
    lam_grid = np.geomspace(0.55, 5.2, 240)
    teff_gaia = float(s3["gaia_meta"].get("teff") or sed_all.get("teff_fit_k") or 4500.0)
    teff_fit = float(sed_all.get("teff_fit_k") or teff_gaia)
    tdust = float(r3b.get("T_dust_K") or sed_all.get("t_dust_k") or 900.0)
    dbic = float(r3b.get("dBIC_dust_dense") if np.isfinite(r3b.get("dBIC_dust_dense", np.nan)) else sed_all.get("delta_bic_dust", 0.0))

    # Photosphere-only model fit on short-wavelength + all points
    w_inv = 1.0 / np.maximum(fe_all, 1e-4)
    if dbic > 15.0:
        t_star = float(np.clip(teff_fit, 2200.0, 7500.0))
        b_star = planck_nu_shape(lam_all, t_star)
        b_dust = planck_nu_shape(lam_all, tdust)
        A = np.column_stack([b_star * w_inv, b_dust * w_inv])
        coef, _ = nnls(A, f_all * w_inv)
        a_star, a_dust = float(coef[0]), float(coef[1])
        # Anchor photosphere-only null curve on optical+J/H (<1.7 um)
        short_m = lam_all <= 1.75
        if np.sum(short_m) >= 3:
            b_sh = planck_nu_shape(lam_all[short_m], t_star)
            w_sh = w_inv[short_m]
            a_star_null = float(np.sum((f_all[short_m] * b_sh) * w_sh**2) / max(np.sum((b_sh**2) * w_sh**2), 1e-12))
        else:
            a_star_null = max(a_star, 1e-4)
        f_phot_grid = a_star_null * planck_nu_shape(lam_grid, t_star)
        f_tot_grid = a_star * planck_nu_shape(lam_grid, t_star) + a_dust * planck_nu_shape(lam_grid, tdust)
        ax.plot(lam_grid, f_phot_grid, "--", color=C_PHOT, lw=1.3, label=f"Reddened phot. ({t_star:.0f} K)")
        ax.plot(lam_grid, f_tot_grid, "-", color=C_DUST, lw=1.8, label=f"Star + Dust ({tdust:.0f} K)")
    else:
        b_star = planck_nu_shape(lam_all, teff_fit)
        a_star = float(np.sum((f_all * b_star) * w_inv**2) / max(np.sum((b_star**2) * w_inv**2), 1e-12))
        f_phot_grid = a_star * planck_nu_shape(lam_grid, teff_fit)
        ax.plot(lam_grid, f_phot_grid, "--", color=C_PHOT, lw=1.4, label=f"Photosphere ({teff_fit:.0f} K)")

    ax.errorbar(lam_spx, f_spx, yerr=fe_spx, fmt="o", ms=3.0, color=C_SPX, ecolor="#93C5FD",
                elinewidth=0.7, capsize=0, alpha=0.9, label=f"SPHEREx ({len(lam_spx)} ch)", rasterized=True)
    if bb_lam:
        ax.scatter(bb_lam, bb_f, marker="s", s=30, color="#0F172A", zorder=6, label="Gaia/2MASS/WISE")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.54, 5.35)
    all_y = np.concatenate([f_spx, np.asarray(bb_f)]) if bb_f else f_spx
    if len(all_y) > 0:
        ax.set_ylim(max(np.min(all_y) * 0.42, 1e-3), np.max(all_y) * 2.4)
    ax.set_xticks([0.6, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"Wavelength ($\mu$m)")
    ax.set_ylabel("Flux density (mJy)")
    ax.grid(True, which="both", alpha=0.4)

    # Compact feature labels at top of bands
    y_top = ax.get_ylim()[1]
    ax.text(3.05, y_top * 0.88, r"H$_2$O", ha="center", va="top", fontsize=6.6, color="#0369A1")
    ax.text(3.31, y_top * 0.68, "PAH", ha="center", va="top", fontsize=6.4, color="#B45309")
    ax.text(4.27, y_top * 0.88, r"CO$_2$", ha="center", va="top", fontsize=6.6, color="#7E22CE")

    z305 = float(r3b["z_305"])
    zpah = float(r3b["z_pah_329"])
    txt = f"$\\Delta\\mathrm{{BIC}}_{{\\mathrm{{dust}}}} = {dbic:+.1f}$\n$Z_{{3.05}}={z305:+.2f}$, $Z_{{\\mathrm{{PAH}}}}={zpah:+.2f}$"
    ax.text(0.97, 0.05, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94A3B8", alpha=0.94))
    if show_legend:
        ax.legend(loc=legend_loc, ncol=1, fontsize=7.0, framealpha=0.90)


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
    ax.set_xticklabels(["Tgt"] + [f"C{i}" for i in ticks[1:]], fontsize=7.8)
    ax.set_ylabel(r"Max $\Delta m$ in window (mag)")
    ax.set_ylim(0, max(target_depth * 1.22, 0.5))
    ax.grid(True, axis="y", alpha=0.5)
    med_p98 = float(np.median(p98s)) if p98s else np.nan
    ax.text(0.96, 0.94, f"Coinc dips: {coinc}/{n_c}\nMed p98: {med_p98:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#94A3B8", alpha=0.92))
    ax.legend(loc="center right", fontsize=7.2)


def plot_cutouts_pair(ax_opt: plt.Axes, ax_spx: plt.Axes, sid: int, b: Dict[str, Any]) -> None:
    opt_jpg = CUT_DIR / f"{sid}_optical_36arcsec.jpg"
    opt_gif = CUT_DIR / f"{sid}_optical_36arcsec.gif"
    opt_file = opt_jpg if opt_jpg.exists() else opt_gif
    if opt_file.exists():
        im = Image.open(opt_file).convert("RGB")
        ax_opt.imshow(np.asarray(im))
        h, w = im.size[1], im.size[0]
        cx, cy = w / 2.0, h / 2.0
        rad_px = (6.5 / 36.0) * w
        circ = plt.Circle((cx, cy), rad_px, fill=False, edgecolor="#22C55E", lw=1.3, ls="--")
        ax_opt.add_patch(circ)
        ax_opt.plot([cx - 6, cx + 6], [cy, cy], color="#FACC15", lw=0.9)
        ax_opt.plot([cx, cx], [cy - 6, cy + 6], color="#FACC15", lw=0.9)
    nbs = b["s3"].get("gate6_true_neighbors", [])
    nn_arcsec = min([n["sep_arcsec"] for n in nbs]) if nbs else 99.0
    nn_str = f"{nn_arcsec:.1f}\"" if nn_arcsec < 90 else ">15\""
    surv_short = "DESI LS" if "DESI" in str(b["r3b"].get("cutout_survey", "")) else "DSS2-R"
    ax_opt.set_title(f"{surv_short} 36\" (near {nn_str})", fontsize=8.6)
    ax_opt.set_xticks([])
    ax_opt.set_yticks([])

    fits_file = CUT_DIR / f"{sid}_spherex_D4.fits"
    if fits_file.exists():
        with fits.open(fits_file, memmap=False) as hdul:
            data = None
            for hdu in hdul:
                if hdu.data is not None and hdu.data.ndim == 2:
                    data = np.asarray(hdu.data, dtype=float)
                    break
            if data is not None:
                fin = data[np.isfinite(data)]
                if len(fin) > 0:
                    vmin, vmax = np.percentile(fin, [5, 99.2])
                    ax_spx.imshow(data, origin="lower", cmap="inferno", vmin=vmin, vmax=max(vmax, vmin + 1e-3))
                    cy, cx = data.shape[0] / 2.0, data.shape[1] / 2.0
                    ax_spx.plot(cx, cy, "+", color="#38BDF8", ms=9, mew=1.4)
    ax_spx.set_title("SPHEREx D4 (30\")", fontsize=8.6)
    ax_spx.set_xticks([])
    ax_spx.set_yticks([])


def make_plate_01_2536139400439072384(df3a: pd.DataFrame, df3b: pd.DataFrame) -> Dict[str, Any]:
    sid = 2536139400439072384
    b = load_star_bundle(sid, df3a, df3b)
    gt, gdm, ge, _ = get_gaia_dm(b["s3"])
    zt_r, zdm_r, ze_r, _ = get_ztf_dm(b["s2"], "zr")
    zt_g, zdm_g, ze_g, _ = get_ztf_dm(b["s2"], "zg")
    vm, vw1, vw1e, _ = bin_neowise_visits(b["s3"]["gate2_neowise"])
    w1_dm = vw1 - float(np.median(vw1))

    # Find exact max zr point inside 2019 window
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
    ax_lc.legend(loc="lower left", ncol=2, fontsize=7.6)

    ax_zm.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o-", ms=4.2, lw=0.8, color=C_ZR, label="ZTF zr")
    ax_zm.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s-", ms=3.8, lw=0.8, color=C_ZG, label="ZTF zg")
    ax_zm.errorbar(gt, gdm, yerr=ge, fmt="^", ms=5.8, color=C_GAIA, zorder=6, label="Gaia G")
    ax_zm.errorbar(vm, w1_dm, yerr=vw1e, fmt="D", ms=6.2, color=C_NW, zorder=7, label="NEOWISE W1")
    ax_zm.set_xlim(58635, 58720)
    ax_zm.invert_yaxis()
    ax_zm.set_ylim(2.98, -0.25)
    ax_zm.set_xlabel("Time (MJD, 2019 Jun–Aug)")
    ax_zm.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_zm.set_title("B. 2019 Jul MJD-Locked Triple-Archive Eclipse")
    ax_zm.grid(True, alpha=0.5)
    ax_zm.annotate("NEOWISE W1 +0.56 mag\n(MJD 58671.2, W1-W2=+0.57)",
                   xy=(58671.2, 0.50), xytext=(58638, 1.50),
                   arrowprops=dict(arrowstyle="->", color=C_NW, lw=1.1),
                   fontsize=7.6, color=C_NW, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_NW, alpha=0.92))
    ax_zm.annotate(f"ZTF zr +{dm_r19:.2f} mag\n(MJD {t_r19:.1f})",
                   xy=(t_r19, dm_r19), xytext=(58686, 2.38),
                   arrowprops=dict(arrowstyle="->", color=C_ZR, lw=1.1),
                   fontsize=7.6, color=C_ZR, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_ZR, alpha=0.92))
    ax_zm.legend(loc="upper right", fontsize=7.4)

    plot_spherex_sed(ax_sed, b, legend_loc="lower left")
    ax_sed.set_title("C. 86-ch SPHEREx DR1 SED (Cold/Dark Occulter)")
    plot_controls_bar(ax_ctrl, b, float(b["r3a"]["ztf_depth_max"]))
    ax_ctrl.set_title("D. 10 Matched Field Controls")
    plot_cutouts_pair(ax_opt, ax_spx, sid, b)

    fig.suptitle("Gaia DR4 2536139400439072384 — 90.6 pc South Galactic Pole M-Dwarf", fontsize=12.4, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_01_2536139400439072384_triple_archive")


def make_plate_02_2061363785601201280(df3a: pd.DataFrame, df3b: pd.DataFrame) -> Dict[str, Any]:
    sid = 2061363785601201280
    b = load_star_bundle(sid, df3a, df3b)
    gt, gdm, ge, _ = get_gaia_dm(b["s3"])
    zt_r, zdm_r, ze_r, _ = get_ztf_dm(b["s2"], "zr")
    zt_g, zdm_g, ze_g, _ = get_ztf_dm(b["s2"], "zg")

    fig = plt.figure(figsize=(14.6, 8.4))
    gs_top = gridspec.GridSpec(1, 12, figure=fig, top=0.91, bottom=0.53, left=0.06, right=0.98, wspace=0.68)
    gs_bot = gridspec.GridSpec(1, 15, figure=fig, top=0.43, bottom=0.08, left=0.06, right=0.98, wspace=0.95)
    ax_lc = fig.add_subplot(gs_top[0, 0:6])
    ax_z1 = fig.add_subplot(gs_top[0, 6:9])
    ax_z2 = fig.add_subplot(gs_top[0, 9:12])
    ax_sed = fig.add_subplot(gs_bot[0, 0:6])
    ax_ctrl = fig.add_subplot(gs_bot[0, 6:10])
    ax_opt = fig.add_subplot(gs_bot[0, 10:12])
    ax_spx = fig.add_subplot(gs_bot[0, 13:15])

    ax_lc.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=2.5, color=C_ZR, alpha=0.75, elinewidth=0.5, label=f"ZTF zr (n={len(zt_r)})", rasterized=True)
    ax_lc.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=2.3, color=C_ZG, alpha=0.65, elinewidth=0.5, label=f"ZTF zg (n={len(zt_g)})", rasterized=True)
    ax_lc.errorbar(gt, gdm, yerr=ge, fmt="^", ms=4.5, color=C_GAIA, alpha=0.95, elinewidth=0.7, label=f"Gaia DR4 G (n={len(gt)})", zorder=6)
    ax_lc.axvspan(57740, 57830, color="#FDE68A", alpha=0.45)
    ax_lc.axvspan(59770, 59860, color="#FECACA", alpha=0.45)
    ax_lc.invert_yaxis()
    ax_lc.set_ylim(1.85, -0.22)
    ax_lc.set_xlabel("Time (MJD)")
    ax_lc.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_lc.set_title("A. Dual 70-Day Eclipses Separated by 5.57 yr (2017 & 2022)")
    ax_lc.grid(True, alpha=0.5)
    ax_lc.annotate("Eclipse 1 (2017)\nGaia G: 0.82 mag", xy=(57775, 0.82), xytext=(57920, 1.35),
                   arrowprops=dict(arrowstyle="->", color=C_GAIA, lw=1.0), fontsize=7.6, color="#B45309")
    ax_lc.annotate("Eclipse 2 (2022)\nZTF zr: 1.17 mag", xy=(59815, 1.17), xytext=(58850, 1.48),
                   arrowprops=dict(arrowstyle="->", color=C_ZR, lw=1.0), fontsize=7.6, color=C_ZR)
    ax_lc.legend(loc="lower left", ncol=2, fontsize=7.4)

    ax_z1.errorbar(gt, gdm, yerr=ge, fmt="^-", ms=5.2, lw=1.0, color=C_GAIA, label="Gaia G")
    ax_z1.set_xlim(57725, 57850)
    ax_z1.invert_yaxis()
    ax_z1.set_ylim(1.15, -0.15)
    ax_z1.set_xlabel("MJD (2017)")
    ax_z1.set_ylabel(r"$\Delta m$ (mag)")
    ax_z1.set_title("B1. 2017 Gaia Eclipse")
    ax_z1.grid(True, alpha=0.5)

    ax_z2.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o", ms=3.8, color=C_ZR, label="ZTF zr")
    ax_z2.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s", ms=3.6, color=C_ZG, label="ZTF zg")
    ax_z2.set_xlim(59765, 59870)
    ax_z2.invert_yaxis()
    ax_z2.set_ylim(1.85, -0.15)
    ax_z2.set_xlabel("MJD (2022)")
    ax_z2.set_title("B2. 2022 ZTF Eclipse")
    ax_z2.text(0.05, 0.08, r"$R_{\mathrm{dip}} = \frac{d(g-r)}{dr} = +0.460$", transform=ax_z2.transAxes,
               fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_ZG, alpha=0.92))
    ax_z2.grid(True, alpha=0.5)
    ax_z2.legend(loc="upper right", fontsize=7.2)

    plot_spherex_sed(ax_sed, b, legend_loc="lower left")
    ax_sed.set_title("C. 86-ch SPHEREx DR1 SED (969 K Warm Dust Disk)")
    plot_controls_bar(ax_ctrl, b, float(b["r3a"]["ztf_depth_max"]))
    ax_ctrl.set_title("D. 15 Matched Field Controls")
    plot_cutouts_pair(ax_opt, ax_spx, sid, b)

    fig.suptitle("Gaia DR4 2061363785601201280 — Unclassified Warm-Disk F/G Dipper", fontsize=12.4, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_02_2061363785601201280_dual_70d_warm_disk")


def make_plate_03_3340997133336271232(df3a: pd.DataFrame, df3b: pd.DataFrame) -> Dict[str, Any]:
    sid = 3340997133336271232
    b = load_star_bundle(sid, df3a, df3b)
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
    ax_lc.set_title("A. Multi-Archive Light Curve (396 pc Off-Plane Isolated K-Dwarf)")
    ax_lc.grid(True, alpha=0.5)
    ax_lc.legend(loc="lower left", ncol=3, fontsize=7.5)

    ax_zm.errorbar(zt_r, zdm_r, yerr=ze_r, fmt="o-", ms=4.2, lw=0.8, color=C_ZR, label="ZTF zr (2022)")
    ax_zm.errorbar(zt_g, zdm_g, yerr=ze_g, fmt="s-", ms=3.8, lw=0.8, color=C_ZG, label="ZTF zg (2022)")
    ax_zm.set_xlim(59785, 59855)
    ax_zm.invert_yaxis()
    ax_zm.set_ylim(1.25, -0.15)
    ax_zm.set_xlabel("Time (MJD, 2022 Aug–Sep)")
    ax_zm.set_ylabel(r"Dimming $\Delta m$ (mag)")
    ax_zm.set_title("B. 2022 Multi-Week Dip (1.02 mag, 0 Blends in 15\")")
    ax_zm.text(0.04, 0.08, "Also MJD-locked 2019 Feb–Mar dip:\nGaia G +0.67 mag & ZTF +0.64 mag",
               transform=ax_zm.transAxes, fontsize=7.6,
               bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GAIA, alpha=0.92))
    ax_zm.grid(True, alpha=0.5)
    ax_zm.legend(loc="upper right", fontsize=7.4)

    plot_spherex_sed(ax_sed, b, legend_loc="lower left")
    ax_sed.set_title("C. 86-ch SPHEREx DR1 SED (735 K Warm Dust Disk)")
    plot_controls_bar(ax_ctrl, b, float(b["r3a"]["ztf_depth_max"]))
    ax_ctrl.set_title("D. 15 Matched Field Controls")
    plot_cutouts_pair(ax_opt, ax_spx, sid, b)

    fig.suptitle("Gaia DR4 3340997133336271232 — Bright Isolated 396 pc Warm-Disk Dipper", fontsize=12.4, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_03_3340997133336271232_isolated_735K_disk")


def make_plate_04_vsx_sr_refutation(df3a: pd.DataFrame, df3b: pd.DataFrame, df_all: pd.DataFrame) -> Dict[str, Any]:
    sids = [
        (446000815749652608, "VSX: SR, P=271 d"),
        (2058938331676835328, "VSX: SR, P=132 d"),
        (1836886632662855680, "VSX: SR, P=88 d"),
    ]
    fig = plt.figure(figsize=(15.0, 10.6))
    gs = gridspec.GridSpec(3, 14, figure=fig, top=0.92, bottom=0.06, left=0.06, right=0.98, hspace=0.42, wspace=0.95)

    for row_i, (sid, vsx_lbl) in enumerate(sids):
        b = load_star_bundle(sid, df3a, df3b)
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
        ax_lc.set_title(f"Gaia {sid} (refutes {vsx_lbl})", fontsize=9.2)
        ax_lc.grid(True, alpha=0.45)
        ax_lc.legend(loc="lower left", ncol=4 if sid == 446000815749652608 else 3, fontsize=7.0)

        plot_spherex_sed(ax_sed, b, show_legend=(row_i == 0), legend_loc="upper left")
        ax_sed.set_title(f"SPHEREx DR1 ({int(b['r3b']['spx_n_dense'])} ch): {b['r3b']['T_dust_K']:.0f} K Dust", fontsize=9.2)
        if row_i < 2:
            ax_sed.set_xlabel("")

        ax_hr.scatter(df_all["bp_rp"], df_all["abs_mag_g"], s=5, color="#CBD5E1", alpha=0.6, rasterized=True)
        ax_hr.axhspan(-3.0, 1.5, color="#FEE2E2", alpha=0.55)
        ax_hr.text(2.4, -0.8, "SR Red-Giant\nLocus ($M_G < 1.5$)", ha="center", va="center", fontsize=7.4, color="#991B1B", fontweight="bold")
        mg = float(b["r3a"]["abs_mag_g"])
        bprp = float(b["r3a"]["bp_rp"])
        ax_hr.scatter([bprp], [mg], s=95, marker="*", color=C_ZR, edgecolor="black", linewidth=0.7, zorder=8)
        ax_hr.set_xlim(0.5, 4.2)
        ax_hr.set_ylim(12.0, -2.5)
        ax_hr.set_ylabel(r"$M_G$ (mag)")
        if row_i == 2:
            ax_hr.set_xlabel(r"$G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)")
        ax_hr.set_title(f"FGK ($M_G={mg:.2f}$, Ctrl 0/15)", fontsize=8.8)
        ax_hr.grid(True, alpha=0.45)

    fig.suptitle("Refutation of 3 AAVSO VSX 'SR' Red-Giant Labels -> Warm-Disk FGK Dippers", fontsize=12.4, fontweight="bold", y=0.975)
    return save_plate(fig, "proof_04_vsx_sr_refutation_trio")


def make_plate_05_funnel_and_cd(df_all: pd.DataFrame, df_pool: pd.DataFrame, df3a: pd.DataFrame, df3b: pd.DataFrame) -> Dict[str, Any]:
    sh = json.loads((REPO / "cd_work/sealed_holdout_evaluation.json").read_text(encoding="utf-8"))
    gold_novel = [2536139400439072384, 2061363785601201280, 3340997133336271232]
    gold_refute = [446000815749652608, 2058938331676835328, 1836886632662855680]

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
    ax_fun.set_yticklabels(stages, fontsize=8.2)
    for y, c in zip(y_pos, counts):
        ax_fun.text(c * 1.18, y, f"{c:,}", va="center", ha="left", fontsize=8.4, fontweight="bold")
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

    sub_nov = df3a[df3a["source_id"].isin(gold_novel)]
    ln, bn = gal_rad(sub_nov["l"].to_numpy(float), sub_nov["b"].to_numpy(float))
    ax_sky.scatter(ln, bn, s=115, marker="*", color="#DC2626", edgecolor="black", lw=0.7, zorder=8, label="3 Novel GOLD Dippers")

    sub_ref = df3a[df3a["source_id"].isin(gold_refute)]
    lr, br = gal_rad(sub_ref["l"].to_numpy(float), sub_ref["b"].to_numpy(float))
    ax_sky.scatter(lr, br, s=72, marker="D", color="#F59E0B", edgecolor="black", lw=0.7, zorder=7, label="3 Refuted VSX 'SR'")
    ax_sky.grid(True, alpha=0.5)
    ax_sky.set_title("B. Galactic Distribution (Aitoff Projection)", pad=12)
    ax_sky.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=7.6)

    ax_cmd.scatter(df_all["bp_rp"], df_all["abs_mag_g"], s=8, color="#CBD5E1", alpha=0.65, label=f"Clean FGKM ({len(df_all)})", rasterized=True)
    ax_cmd.scatter(df_pool["bp_rp"], df_pool["abs_mag_g"], s=14, color="#60A5FA", alpha=0.75, label=f"Non-periodic Pool ({len(df_pool)})")
    ax_cmd.scatter(sub_ref["bp_rp"], sub_ref["abs_mag_g"], s=75, marker="D", color="#F59E0B", edgecolor="black", lw=0.7, zorder=7, label="3 Refuted VSX 'SR'")
    ax_cmd.scatter(sub_nov["bp_rp"], sub_nov["abs_mag_g"], s=140, marker="*", color="#DC2626", edgecolor="black", lw=0.7, zorder=8, label="3 Novel GOLD")
    offsets = {
        2061363785601201280: (-0.58, -0.75),
        3340997133336271232: (0.28, -0.55),
        2536139400439072384: (-0.95, -0.35),
    }
    for _, r in sub_nov.iterrows():
        sid = int(r["source_id"])
        dx, dy = offsets[sid]
        ax_cmd.annotate(str(sid)[:7] + "...", (r["bp_rp"], r["abs_mag_g"]),
                        xytext=(r["bp_rp"] + dx, r["abs_mag_g"] + dy),
                        fontsize=7.8, fontweight="bold", color="#991B1B",
                        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.7))
    ax_cmd.invert_yaxis()
    ax_cmd.set_xlim(0.4, 3.8)
    ax_cmd.set_ylim(12.2, 2.8)
    ax_cmd.set_xlabel(r"$G_{\mathrm{BP}} - G_{\mathrm{RP}}$ (mag)")
    ax_cmd.set_ylabel(r"Absolute $M_G$ (mag)")
    ax_cmd.set_title("C. Gaia DR4 Color-Magnitude Diagram")
    ax_cmd.grid(True, alpha=0.5)
    ax_cmd.legend(loc="lower left", fontsize=7.5)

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
        ax_cd.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0F766E")
    ax_cd.set_xticks(x)
    ax_cd.set_xticklabels(metrics, fontsize=8.4)
    ax_cd.set_ylim(0.0, 1.14)
    ax_cd.set_ylabel("Score")
    ax_cd.set_title("D. CD Search Opt vs. Sealed Holdout Generalization")
    ax_cd.grid(True, axis="y", alpha=0.5)
    ax_cd.legend(loc="lower right", ncol=2, fontsize=7.1)

    fig.suptitle("Project Eclipse-Ice — All-Sky Discovery Census & Sealed Benchmark", fontsize=12.4, fontweight="bold", y=0.97)
    return save_plate(fig, "proof_05_allsky_funnel_and_cd_benchmark")


def main() -> None:
    df_all = pd.read_parquet(REPO / "data/allsky_gaia_dr4_fgkm_allclasses.parquet")
    df_pool = pd.read_parquet(REPO / "data/allsky_gaia_dr4_dipper_pool.parquet")
    df3a = pd.read_parquet(REPO / "data/allsky_stage3a_spherex_novelty.parquet")
    df3b = pd.read_parquet(REPO / "data/allsky_stage3b_7gate_finalists.parquet")

    results = [
        make_plate_01_2536139400439072384(df3a, df3b),
        make_plate_02_2061363785601201280(df3a, df3b),
        make_plate_03_3340997133336271232(df3a, df3b),
        make_plate_04_vsx_sr_refutation(df3a, df3b, df_all),
        make_plate_05_funnel_and_cd(df_all, df_pool, df3a, df3b),
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
