# Project Eclipse-Ice (`nihan-dipper-lab`)

**Multi-Archive ESA Gaia DR4 $\times$ SNAD ZTF DR23 / ASAS-SN / NEOWISE-R $\times$ NASA SPHEREx DR1 Circumstellar Dusty-Disk & Cold-Ice Dipper Discovery Engine**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Mission
Discover and rigorously verify **deep, rare, aperiodic circumstellar dusty-disk occultations, ringed-exoplanet eclipses, and cold water-ice ($3.05\,\mu\mathrm{m}$ $\mathrm{H_2O}$) / PAH ($3.29\,\mu\mathrm{m}$) / $\mathrm{CO_2}$ ($4.27\,\mu\mathrm{m}$) / warm-dust ($2.5\text{--}5.0\,\mu\mathrm{m}$) disks** by fusing:
- **ESA Gaia DR4** 66-month photometry (`vari_summary`, `spurious_signal`, `vari_classifier_result`, `gaia_source`, `EPOCH_PHOTOMETRY`),
- **SNAD ZTF DR23** (`zg/zr/zi`), **VizieR ASAS-SN**, and **IRSA NEOWISE-R** independent optical/infrared time-domain archives (strictly enforcing blind multi-archive confirmation — zero single-archive claims), and
- **NASA SPHEREx DR1** ($0.75\text{--}5.0\,\mu\mathrm{m}$, D1–D6) EPSF-weighted spectrophotometry + **2MASS / AllWISE** broadband SEDs.

## Benchmark Harness (`harness/harness_lock.sha256` — 5/5 Cryptographically Locked)
Every star in the benchmark is a real **ESA Gaia DR4** source paired with live **SNAD ZTF DR23**, **2MASS/AllWISE**, and **NASA SPHEREx DR1** observations:
- **Total cohort**: `187` stars (`81` positives, `106` adversarial impostors), stratified into a **60% Optimization Split (`112` stars: `48` positives, `64` impostors)** and a **40% Sealed Holdout Split (`75` stars: `33` positives, `42` impostors)** with zero overlap (`opt & holdout = 0`).
- **Positives (`81`)**: `19` real confirmed dippers (anchored by `Gaia DR4 420785642573832576` / `gaia-blackout-420`, AAVSO VSX UXOR/DIP stars, and Gaia DR4 YSO dippers) + `62` physically realistic chromatic dusty-disk and warm-dust/ice/PAH injections on real quiet FGKM hosts.
- **Adversarial Impostors (`106` across 7 classes)**: real Gaia DR4 eclipsing binaries (`24`), high-IPD/EXF `spurious_signal` artifacts (`19`), spotted rotators (`17`), quiet FGKM controls (`16`), negative-skewness flaring stars (`13`), extragalactic AGNs (`9`), and dusty AGB/LPV Miras (`8`).
- **Locked Objective**:
  $$\mathcal{S} = 0.50\,\mathrm{PR\text{-}AUC} + 0.35\,F_{0.5} + 0.15\,\mathrm{ParamRecovery}_{(\Delta m, \tau_{\mathrm{dip}}, \mathrm{dust/ice})} - 0.50\,\mathrm{FPR}_{\mathrm{impostor}}$$

## Current Verification Status (`v0.1` Pre-Evolutionary Milestone)
| Check | Status / Value |
| :--- | :--- |
| Core Physics & Harness Unit Tests (`pytest -v`) | `7/7 PASSED` (5.18 s) |
| Cryptographic Harness Lock (`sha256sum -c harness/harness_lock.sha256`) | `5/5 OK` |
| 60% Optimization Split Physics Baseline $\mathcal{S}$ | `0.8543` (`PR-AUC = 0.9714`, `F0.5 = 0.8902`, `ParamRec = 0.7448`, `FPR = 0.1094`) |
| 24-Hour Evolutionary Discovery Search | Launching on 60% optimization split (40% holdout strictly sealed) |

## Repository Structure
- `src/nihan_dipper_lab/` — Core clients (`gaia_client.py`, `lightcurve_client.py`, `spherex_client.py`, `archive_vetting.py`) and physics/scoring modules (`physics_dipper.py`, `scoring.py`).
- `harness/` — Cryptographically locked real-star benchmark catalog, light curves, SEDs, deterministic injection suite, evaluator, and `harness_lock.sha256`.
- `scripts/` — Reproducible manifest builder, multi-archive harvester, harness finalizer, and starter notebook generator.
- `cd_work/` — Validated 60%-split optimization starter notebook and local baseline validation report.
- `tests/` — Unit tests covering dip segmentation, Nyquist-sampled BLS periodicity rejection, chromatic dust reddening, SPHEREx dust/ice fitting, scoring, and SHA-256 lock + zero-leakage invariants.
