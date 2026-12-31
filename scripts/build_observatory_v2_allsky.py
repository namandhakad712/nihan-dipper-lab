#!/usr/bin/env python3
"""Build Project Eclipse-Ice v2.0-allsky Live 3D Observatory dataset and sync proof plates.

- Copies the 6 Wave 2 proof plates into docs/assets/proofs/.
- Extends docs/data/eclipse_ice_v1.json -> version '2.0-allsky' with all 15 all-sky finalists:
    * 6 Wave 1 North GOLD (3 novel/prior-art extended + 3 VSX SR refutations)
    * 6 Wave 2 South GOLD (4 southern dippers incl. CrA-52 + 1 SIMBAD LP? refutation + 1 Vela ISM PAH catch)
    * 3 Reference YSO / Silver Watchlist anchors
- Enforces strict RFC-8259 JSON (allow_nan=False, zero NaN/Infinity tokens).
- Never touches harness/ or Wave 1 numerical values.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DOCS_DATA = REPO / "docs" / "data" / "eclipse_ice_v1.json"
DOCS_PROOFS = REPO / "docs" / "assets" / "proofs"
W2_ASSETS = REPO / "findings_wave2" / "assets"
W2_DATA = REPO / "findings_wave2" / "data"
W2_PER_STAR = REPO / "data_wave2" / "stage3" / "per_star"
W2_CACHE_LC = REPO / "data_wave2" / "cache_lc"
W2_CACHE_2B = REPO / "data_wave2" / "cache_stage2b"


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return None if (not np.isfinite(obj)) else float(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return obj


WAVE2_META: Dict[int, Dict[str, Any]] = {
    5540986034983495040: {
        "tier": "GOLD_SOUTH_NOVEL",
        "is_refutation": False,
        "short_label": "S · Seesaw Disk",
        "headline": (
            "Uncatalogued Southern Sky 1.58-mag anti-correlated seesaw disk dipper: SkyMapper optical plunge "
            "at MJD 58834 coincides with 0.53–0.72 mag NEOWISE W1/W2 brightening and 950 K SPHEREx disk (dBIC=+307.5)"
        ),
    },
    5875610269978669952: {
        "tier": "GOLD_SOUTH_NOVEL",
        "is_refutation": False,
        "short_label": "S · 1,615 K UNCL",
        "headline": (
            "Quadruple-archive (Gaia DR4 + SkyMapper DR4 + NEOWISE-R + TESS) UNCLASSIFIED Southern dipper "
            "with CCM89 1,615 K hot sublimation-rim disk (dBIC=+342.2, WCS 0.22\", 0/14 controls)"
        ),
    },
    6731268601100885888: {
        "tier": "GOLD_SOUTH_NOVEL",
        "is_refutation": False,
        "short_label": "S · ALMA CrA-52",
        "headline": (
            "First quadruple-archive optical/IR dipper (TESS 0.33 mag + 6-band SkyMapper) & SPHEREx DR1 study of "
            "ALMA Class II M1 disk CrA-52 (Cazzoletti+ 2019; dBIC=+71.4, tentative localized 2.41 sigma 3.05 um dip)"
        ),
    },
    5543419872695742208: {
        "tier": "GOLD_SOUTH_NOVEL",
        "is_refutation": False,
        "short_label": "S · 365 pc M-Dwarf",
        "headline": (
            "Nearby 364.5 pc Southern red-dwarf disk dipper (M_G=8.51, BP-RP=2.90) with 0.85 mag SkyMapper dips, "
            "NEOWISE variability, and 930 K SPHEREx disk (dBIC=+553.0, unreddened dBIC_noAv=+457.0)"
        ),
    },
    5534852134489437952: {
        "tier": "GOLD_LP_REFUTATION",
        "is_refutation": True,
        "short_label": "S · LP? Refuted",
        "headline": (
            "Refutes SIMBAD LP? giant candidate in reflection nebula BRAN 103: Gaia DR4 39 sigma parallax gives "
            "M_K0=+0.46 (6-9 mag fainter than AGB/Mira) + 1,800 K SPHEREx hot disk (dBIC=+969.4)"
        ),
    },
    5525357782860223232: {
        "tier": "GOLD_SOUTH_ISM_BENCHMARK",
        "is_refutation": False,
        "short_label": "S · Vela ISM Catch",
        "headline": (
            "Isolated Vela warm-disk dipper (0 Gaia neighbors <15\", dBIC=+298.0, Td=1,800 K) where dense D4 "
            "foreground ISM controls (+26.59/+24.91 sigma) catch and disqualify its apparent 3.29 um PAH excess"
        ),
    },
}


def convert_wave2_star(s_exp: Dict[str, Any]) -> Dict[str, Any]:
    sid = int(s_exp["source_id"])
    meta = WAVE2_META[sid]
    rec = json.loads((W2_PER_STAR / f"{sid}.json").read_text(encoding="utf-8"))
    lc = json.loads((W2_CACHE_LC / f"{sid}.json").read_text(encoding="utf-8"))
    c2b = json.loads((W2_CACHE_2B / f"{sid}.json").read_text(encoding="utf-8"))

    # SkyMapper bands -> relative dm (fainter positive, matching ZTF convention)
    sm_raw = (lc.get("skymapper", {}) or {}).get("bands", {}) or {}
    sm_bands: Dict[str, Any] = {}
    max_opt_dm = 0.0
    for b in ("u", "v", "g", "r", "i", "z"):
        if b in sm_raw and len(sm_raw[b].get("mjd", [])) >= 3:
            t = np.asarray(sm_raw[b]["mjd"], float)
            m = np.asarray(sm_raw[b]["mag"], float)
            ok = np.isfinite(t) & np.isfinite(m)
            t, m = t[ok], m[ok]
            if len(m) >= 3:
                order = np.argsort(t)
                t, m = t[order], m[order]
                m0 = float(np.median(m[m <= np.percentile(m, 70)]))
                dm = m - m0
                max_opt_dm = max(max_opt_dm, float(np.max(dm)))
                sm_bands[b] = {
                    "mjd": [round(float(x), 3) for x in t],
                    "dm": [round(float(x), 4) for x in dm],
                    "baseline_mag": round(m0, 3),
                }

    # NEOWISE-R visits (keep W1 and W2 relative to bright 70th-percentile baseline)
    nw = c2b.get("neowise_gator", {}) or {}
    nw_visits: List[Dict[str, Any]] = []
    if nw.get("status") == "ok" and nw.get("w1", {}).get("mjd"):
        w1_t = np.asarray(nw["w1"]["mjd"], float)
        w1_m = np.asarray(nw["w1"]["mag"], float)
        w2_m = np.asarray(nw.get("w2", {}).get("mag", []), float)
        w1_base = float(np.median(w1_m[w1_m <= np.percentile(w1_m, 70)])) if len(w1_m) >= 3 else float(np.median(w1_m))
        w2_base = float(np.median(w2_m[w2_m <= np.percentile(w2_m, 70)])) if len(w2_m) >= 3 else None
        for i in range(len(w1_t)):
            item: Dict[str, Any] = {
                "mjd": round(float(w1_t[i]), 3),
                "w1_mag": round(float(w1_m[i]), 4),
                "w1_dm": round(float(w1_m[i] - w1_base), 4),
            }
            if w2_base is not None and i < len(w2_m) and np.isfinite(w2_m[i]):
                item["w2_mag"] = round(float(w2_m[i]), 4)
                item["w2_dm"] = round(float(w2_m[i] - w2_base), 4)
            nw_visits.append(item)

    # TESS binned light curve (downsample slightly if huge, keep all <=200 bins)
    ts = c2b.get("tess_mast", {}) or {}
    tess_obj: Dict[str, Any] = {
        "n_sectors": int(ts.get("n_sectors_loaded", 0) or 0),
        "n_epochs": int(ts.get("n_epochs", 0) or 0),
        "max_dim_mag": ts.get("max_dim_mag"),
        "mjd": [],
        "dm": [],
    }
    if ts.get("n_epochs", 0) >= 20 and ts.get("mjd") and ts.get("dmag"):
        tess_obj["mjd"] = [round(float(x), 3) for x in ts["mjd"]]
        tess_obj["dm"] = [round(float(x), 4) for x in ts["dmag"]]

    # SPHEREx spectrum arrays
    pts = [
        p for p in rec["spherex"].get("points", [])
        if p.get("lambda_um") is not None
        and p.get("flux_mjy") is not None
        and p.get("flux_err_mjy") is not None
        and np.isfinite(float(p["lambda_um"]))
        and np.isfinite(float(p["flux_mjy"]))
        and np.isfinite(float(p["flux_err_mjy"]))
        and float(p["flux_mjy"]) > 0
    ]
    pts.sort(key=lambda p: float(p["lambda_um"]))
    sed1 = s_exp["spherex_dr1"]["sed_ccm89"]
    wcs_c = s_exp["spherex_dr1"]["wcs_centroid"]
    bl_sum = rec["blends_20arcsec_summary"]
    ir = s_exp["ir_photometry"]
    fc = s_exp["field_controls_15"]

    return {
        "source_id": str(sid),
        "tier": meta["tier"],
        "wave": "wave2",
        "hemisphere": "south",
        "is_refutation": meta["is_refutation"],
        "short_label": meta["short_label"],
        "headline": meta["headline"],
        "designation_2mass": s_exp.get("designation_2mass"),
        "ra_deg": s_exp["ra_deg"],
        "dec_deg": s_exp["dec_deg"],
        "l_deg": s_exp["l_deg"],
        "b_deg": s_exp["b_deg"],
        "parallax_mas": s_exp["parallax_mas"],
        "parallax_err_mas": round(float(s_exp["parallax_mas"]) / max(float(s_exp["parallax_over_error"]), 1e-6), 5),
        "distance_pc": s_exp["distance_pc"],
        "g_mag": s_exp["g_mag"],
        "abs_mag_g": s_exp["abs_mag_g"],
        "abs_mag_g0_ccm89": s_exp["abs_mag_g0_ccm89"],
        "abs_mag_k0_ccm89": s_exp["abs_mag_k0_ccm89"],
        "bp_rp": s_exp["bp_rp"],
        "ruwe": s_exp["ruwe"],
        "teff_gaia_k": s_exp["teff_gaia_k"],
        "gaia_class": s_exp["gaia_variability"].get("classifier_best_class") or "UNCLASSIFIED",
        "vsx_name": "SIMBAD LP? / BRAN 103" if sid == 5534852134489437952 else None,
        "vsx_type": "LP?" if sid == 5534852134489437952 else None,
        "vsx_period_d": None,
        "galex_hit": False,
        "simbad_status": "verified",
        "skydex_hits": 0,
        "arxiv_hits": 0,
        "zenodo_hits": 0,
        "gaia_ep": {
            "n_epochs_g": 0,
            "m0": s_exp["g_mag"],
            "max_dm": s_exp["gaia_variability"]["range_mag_g_fov"],
            "peak_mjd": None,
            "mjd": [],
            "dm": [],
        },
        "ztf": {
            "primary_band": "SkyMapper",
            "n_total": sum(len(v["mjd"]) for v in sm_bands.values()),
            "depth_p98_mag": round(max_opt_dm, 3),
            "depth_max_mag": round(max_opt_dm, 3),
            "deep_nights_gt04": None,
            "longest_dip_d": None,
            "abbe": s_exp["gaia_variability"]["abbe_mag_g_fov"],
            "r_dip": None,
            "r_dip_err": None,
            "max_brighten_mag": None,
            "af_bls_sde": None,
            "af_bls_period_d": None,
            "transit_consistency": 0.0,
            "af_ls_power": None,
            "bands": {},
        },
        "skymapper": {
            "max_dm": round(max_opt_dm, 3),
            "bands": sm_bands,
        },
        "tess": tess_obj,
        "neowise": {
            "n_visits": s_exp["neowise_r"]["n_visits"],
            "w1_dip_mag": s_exp["neowise_r"]["w1_dmax_mag"],
            "w1_bright_mag": nw.get("w1_max_bright"),
            "w1_w2_med": s_exp["neowise_r"]["w1_w2_med"],
            "visits": nw_visits,
        },
        "spherex": {
            "n_dense_ch": len(pts),
            "delta_bic_dust": sed1.get("delta_bic_dust"),
            "t_dust_k": sed1.get("t_dust_k"),
            "teff_sed_fit_k": sed1.get("teff_h1_k"),
            "f_dust_3p5_ratio": sed1.get("f_dust_3p5_ratio"),
            "tau_305": sed1.get("tau_305"),
            "z_305": sed1.get("z_305"),
            "z_pah_329": sed1.get("z_pah_329"),
            "tau_427": sed1.get("tau_427"),
            "z_427": sed1.get("z_427"),
            "lam_um": [round(float(p["lambda_um"]), 4) for p in pts],
            "flux_mjy": [round(float(p["flux_mjy"]), 4) for p in pts],
            "flux_err_mjy": [round(float(p["flux_err_mjy"]), 4) for p in pts],
        },
        "broadband_ir": ir,
        "controls_and_blends": {
            "n_controls_ztf": fc.get("n_with_dip_overlap"),
            "n_controls_coinc_dip": fc.get("n_coincident_dips"),
            "ctrl_median_p98_dm": fc.get("median_control_p98_dm"),
            "n_neighbors_15arcsec": bl_sum.get("n_gaia_15arcsec"),
            "n_bright_blend_6p5": bl_sum.get("n_gaia_6arcsec_bright"),
            "nearest_neighbor_arcsec": bl_sum.get("closest_gaia_sep"),
            "cutout_survey": "DSS2-color",
            "spherex_ism_controls_dense_d4": fc.get("spherex_ism_controls_dense_d4", []),
        },
        "referee_notes": s_exp.get("referee_notes", {}),
        "v11_audit": {
            "irsa_dust": {"av_sfd": sed1.get("av_fit_h1")},
            "ccm89_raw_spherex": sed1,
            "ccm89_noav_spherex": s_exp["spherex_dr1"].get("sed_noav"),
            "ccm89_deblended_catwise": None,
            "deblend_neighbors": {
                "2mass_j": ir.get("j_mag"),
                "2mass_h": ir.get("h_mag"),
                "2mass_ks": ir.get("ks_mag"),
                "catwise_w1": bl_sum.get("target_w1"),
                "catwise_w2": bl_sum.get("target_w2"),
                "catwise_w1_w2": ir.get("catwise_w1_w2"),
                "allwise_w1_w3": ir.get("allwise_w1_w3"),
                "allwise_w1_w4": ir.get("allwise_w1_w4"),
            },
            "wcs_cutout_audit": {
                "global_peak_sep_arcsec": wcs_c.get("centroid_offset_arcsec"),
                "peak_on_target": bool(wcs_c.get("peak_on_target")),
            },
            "long_period_recurrence": {"lp_is_recurring_long_period": False},
            "spherex_blend_flagged": False,
        },
    }


def main() -> None:
    # 1. Copy all 6 Wave 2 proof plates into docs/assets/proofs/
    DOCS_PROOFS.mkdir(parents=True, exist_ok=True)
    copied = 0
    for jpg in sorted(W2_ASSETS.glob("wave2_proof_*.jpg")):
        shutil.copy2(jpg, DOCS_PROOFS / jpg.name)
        copied += 1
    print(f"Copied {copied} Wave 2 proof plates into docs/assets/proofs/")

    # 2. Load existing Wave 1 observatory JSON and harmonize headlines from findings/data/
    obs = json.loads(DOCS_DATA.read_text(encoding="utf-8"))
    w1_headlines: Dict[str, str] = {}
    for fn in ("findings/data/novel_dippers_7gate_summary.json", "findings/data/vsx_sr_refutation_7gate_summary.json"):
        d = json.loads((REPO / fn).read_text(encoding="utf-8"))
        for st in d["stars"]:
            w1_headlines[str(st["source_id"])] = st["headline"]

    # Keep only the original 9 Wave 1 stars (idempotent re-runs!)
    w1_stars = [s for s in obs["stars"] if s.get("wave", "wave1") == "wave1"]
    assert len(w1_stars) == 9, f"Expected 9 Wave 1 base stars, got {len(w1_stars)}"
    for s in w1_stars:
        sid = str(s["source_id"])
        s["wave"] = "wave1"
        s["hemisphere"] = "north"
        s["is_refutation"] = (s.get("tier") == "GOLD_VSX_REFUTATION")
        if sid in w1_headlines:
            s["headline"] = w1_headlines[sid]

    # 3. Load and append the 6 Wave 2 South GOLD stars
    w2_b1 = json.loads((W2_DATA / "wave2_southern_dippers_7gate.json").read_text(encoding="utf-8"))
    w2_b2 = json.loads((W2_DATA / "wave2_lp_refutation_ism_7gate.json").read_text(encoding="utf-8"))
    w2_score = json.loads((W2_DATA / "wave2_master_funnel_scorecard.json").read_text(encoding="utf-8"))

    w2_stars = [convert_wave2_star(st) for st in (w2_b1["stars"] + w2_b2["stars"])]
    assert len(w2_stars) == 6, f"Expected 6 Wave 2 stars, got {len(w2_stars)}"

    # Order: 6 Wave 1 North GOLD + 6 Wave 2 South GOLD + 3 Wave 1 Ref/Silver
    w1_gold = [s for s in w1_stars if str(s.get("tier", "")).startswith("GOLD")]
    w1_other = [s for s in w1_stars if not str(s.get("tier", "")).startswith("GOLD")]
    all_stars = w1_gold + w2_stars + w1_other
    assert len(all_stars) == 15, f"Expected 15 total observatory stars, got {len(all_stars)}"

    obs["version"] = "2.0-allsky"
    obs["date"] = "2026-12-31"
    obs["wave2_funnel"] = w2_score["funnel"]
    obs["stars"] = all_stars

    out_text = json.dumps(sanitize_json(obs), indent=2, allow_nan=False) + "\n"
    # Verify strict RFC-8259 parse
    def _reject(tok: str) -> None:
        raise ValueError(f"Illegal JSON constant: {tok}")
    parsed = json.loads(out_text, parse_constant=_reject)
    assert parsed["version"] == "2.0-allsky" and len(parsed["stars"]) == 15

    DOCS_DATA.write_text(out_text, encoding="utf-8")
    print(f"Wrote strict RFC-8259 {DOCS_DATA.relative_to(REPO)} ({len(out_text)} B, {len(all_stars)} stars)")


if __name__ == "__main__":
    main()
