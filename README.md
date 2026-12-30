# Project Eclipse-Ice (`nihan-dipper-lab` v1.1 — Referee-Verified)

**Autonomous All-Sky Discovery, Multi-Physics Forensics, and 7-Gate Adversarial Verification of Circumstellar Dusty-Disk and Cold-Occulter Dippers across ESA Gaia DR4 × SNAD ZTF DR23 × NEOWISE-R × NASA SPHEREx DR1**

[![Interactive Observatory](https://img.shields.io/badge/Live%20Observatory-GitHub%20Pages-0ea5e9)](https://namandhakad712.github.io/nihan-dipper-lab/)
[![Skydex Bundles](https://img.shields.io/badge/Skydex%20Validator-2%2F2%20PASS%20(exit%200)-10b981)](findings/)
[![Harness Lock](https://img.shields.io/badge/Harness%20SHA--256-5%2F5%20LOCKED-f59e0b)](harness/harness_lock.sha256)
[![Release](https://img.shields.io/badge/Release-v1.1--referee--verified-6366f1)](https://github.com/namandhakad712/nihan-dipper-lab/releases)

---

## Executive Discovery & Referee-Audit Summary (`v1.1`)

From a full-sky ESA Gaia DR4 deep-skewness search across all 7 HEALPix octants (`10,535` initial deep-skewness stars -> `1,651` FGKM parallax-filtered -> `1,399` clean `spurious_signal` -> `288` non-periodic FGKM dippers -> `175` ZTF-audited -> `72` ZTF-confirmed dimming $\ge 0.40\text{ mag}$ -> `30` sidereal-alias-free aperiodic survivors -> `9` 7-gate adversarial finalists), we report **six 7-gate GOLD systems** audited with **full Cardelli-Clayton-Mathis (1989) interstellar extinction ($A_V$) + Gaia DR4 $T_{\mathrm{eff}}$ priors**, **FITS WCS + PSF-deblended `CatWISE2020` / `2MASS` IR neighbor audits**, **long-period recurrence phase folding**, and **zip-level + `10″` sky-cone deduplication against all December 2026 Gaia DR4 dipper releases**.

### 1. Bundle 1 — Independent 7-Gate Confirmations + Multi-Physics Extensions & Isolated Zero-Dec-2026-Hit Warm-Disk Dipper

| Gaia DR4 Source ID | Prior-Art Attribution (Dec 2026 Dedup) | $d$ (pc) / $b$ (deg) | $G$ / $M_G$ (mag) | Gaia $T_{\mathrm{eff}}$ (K) / $A_{V,\mathrm{SFD}}$ | Multi-Archive Dipping & v1.1 Extensions | CCM89 SPHEREx (`86 ch`) / Deblended `CatWISE2020` | Controls / IR Blends |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`2536139400439072384`** | **Frostbyrne (2026, Grade A)**, **R. Xu (2026)**, **O. Lindh (`@lindh`, 2026)** — *confirmed + extended* | `90.6` / `-63.31` | `15.74` / `10.95` | `3334` / `0.10` | **MJD-locked 2019 Jul 7 large-grain test:** Gaia `0.77` + ZTF `2.66` + NEOWISE `W1 +0.46` mag -> **$A_{W1}/A_r = 0.257$** (`4–6x` ISM -> micron grains) | **Cold/dark occulter:** CCM89 $\Delta\mathrm{BIC} = -4.7$; deblended `-3.2` ($W1-W2 = +0.274 \pm 0.016$) | `0/10` / IR-clean (`0.07x` at `7.37″`) |
| **`2061363785601201280`** | **Frostbyrne (2026, Grade A)**, **R. Xu (2026)** — *confirmed + extended* | `1994.5` / `+1.88` | `16.06` / `4.57` | `6722` / `7.21` | **4 recurring dips (`2017, 2019–20, 2022, 2025`):** **$P = 1,042.1\text{ d}$** (`2.853 yr`), Rayleigh $R = 0.976$, `97.8%` faint in $|\phi| \le 0.12$; next **Feb–May 2028** | **WCS blend catch:** raw SPHEREx `6.2″` blended w/ `9.06″` SSE `4.54x` red giant (`2MASS 20181827+3911018`); **deblended photosphere $\Delta\mathrm{BIC} = +0.3$** ($A_V = 2.25$, $W1-W2 = +0.146 \pm 0.044$) | `0/15` / Opt-clean, **IR-blended at `9.06″`** |
| **`3340997133336271232`** | **0 Dec 2026 catalog hits** (Gaia DR4 `vari_yso` `class=L`, `0` VSX, `0` Skydex) | `396.1` / `-11.31` | `14.32` / `6.33` | `5539` / `5.41` | MJD-locked 2019 Gaia `0.70` + ZTF `0.64` mag & 2022 ZTF `1.02` mag (`asym=0.869`, `slope=1.475`) | **Intrinsic `964 K` warm disk:** CCM89 $\Delta\mathrm{BIC} = +130.9$ ($A_V = 2.84$); **deblended $\Delta\mathrm{BIC} = +11.4$** ($W1-W2 = +0.344 \pm 0.017$, AllWISE `AAAA`) | `0/15` / **0 neighbors in `20″`** |

### 2. Bundle 2 — Novel Refutation of Three Automated AAVSO VSX `SR` Red-Giant Labels -> IR-Clean Warm-Disk FGK Dippers

All three stars have **0 curated hits** across Frostbyrne (2026) `gold_new_dimming_events.csv` / `all_candidates.csv`, R. Xu (2026), R. Pinho (2026), V. Mathur (2026), and `macrogrants/skydex` (`3,173` findings / `1,530` coordinates), and **survive both CCM89 interstellar reddening and PSF-deblended `CatWISE2020` verification**:

| Gaia DR4 Source ID | Refuted VSX Label (`SR` Period) | $d$ (pc) / $M_G$ (mag) | Gaia $T_{\mathrm{eff}}$ (K) / $A_{V,\mathrm{SFD}}$ | Multi-Archive Dipping | CCM89 SPHEREx (`71–74 ch`) | Deblended `CatWISE2020` / IR Cleanliness |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`446000815749652608`** | `ZTF J031758.03+521412.9` (`271.03 d`) | `1719.5` / `4.73` | `7238` / `2.92` | Gaia `0.59` + ZTF `0.72` mag (`abbe=0.066`, `R_dip=+0.232`) + NEOWISE `21` visits | $\Delta\mathrm{BIC} = +527.9$, $T_{\mathrm{dust}} = 1659\text{ K}$, $A_V = 2.66$ | **$\Delta\mathrm{BIC} = +62.7$**, $W1-W2 = +0.480 \pm 0.022$, AllWISE `AAAA`, `0/15` ctrl |
| **`2058938331676835328`** | `ZTF J201006.33+353612.4` (`132.39 d`) | `1886.9` / `4.62` | `5121` / `9.90` | MJD-locked Gaia `0.98` + ZTF `2.36` mag (`192` deep nights, `R_dip=+0.271`) | $\Delta\mathrm{BIC} = +292.4$, $T_{\mathrm{dust}} = 1786\text{ K}$ | **$\Delta\mathrm{BIC} = +59.1$** ($1634\text{ K}$, $A_V = 1.82$), $W1-W2 = +0.356 \pm 0.016$, `0/15` ctrl |
| **`1836886632662855680`** | `ZTF J201023.39+282213.3` (`88.42 d`) | `1305.8` / `4.53` | `6911` / `6.97` | MJD-locked Gaia `0.48` + ZTF `1.67` mag (`52` deep nights, `R_dip=+0.231`) | $\Delta\mathrm{BIC} = +696.7$, $T_{\mathrm{dust}} = 1483\text{ K}$, $A_V = 3.40$ | **$\Delta\mathrm{BIC} = +91.3$** ($1557\text{ K}$, $A_V = 3.54$), $W1-W2 = +0.557 \pm 0.014$, `0/15` ctrl |

Three additional finalists were audited in full (`Gaia21cet` / `2067758820083073280` and `MGAB-V2735` / `2061031389476860928` as known YSO SPHEREx benchmarks, retaining CCM89 $\Delta\mathrm{BIC}_{\mathrm{dust}} = +373.1$ and $+879.9$; `3019964958073539840` held back as Silver watchlist after `1/15` control stars dipped simultaneously).

---

## What Changed in `v1.1` (Referee-Fix Changelog)

1. **Full December 2026 Prior-Art Deduplication & Attribution:** Zip-level and `10″` ICRS sky-cone audits across Frostbyrne (`10.5281/zenodo.24943347`), R. Xu (`10.5281/zenodo.25037381`), R. Pinho / Olof Lindh (`10.5281/zenodo.25106902`), V. Mathur (`10.5281/zenodo.25104247`), and `macrogrants/skydex` (`3,173` findings). Both `2536139400439072384` and `2061363785601201280` are explicitly credited to prior discoverers and reframed around our new quantitative extensions.
2. **Exact July 2019 Large-Grain Extinction Test (`2536139400439072384`):** MJD-locked bracket at `MJD 58671.17` yields $A_{W1}/A_r = 0.257$ (range `0.172–0.337`) and $A_{W1}/A_g = 0.214$ (`4–6x` ISM), resolving Frostbyrne's low-SNR (`0.53 ± 0.64`) measurement.
3. **4-Episode `~1,042 d` (`2.85 yr`) Phase Fold (`2061363785601201280`):** Replaced "dual 5.57 yr eclipses" with all 4 episodes (`2017, 2019–20, 2022, 2025`), linear ephemeris $P = 1,042.1\text{ d}$ (`Rayleigh R = 0.976`), updated next-eclipse prediction to **Feb–May 2028** (`MJD 61806–61914`), added `audit_long_period_recurrence()` (`180–2,500 d`), and fixed the `0.82` vs `0.84 mag` label on `proof_02`.
4. **Cardelli-Clayton-Mathis (1989) Interstellar Extinction + Gaia $T_{\mathrm{eff}}$ Prior:** Upgraded `analyze_spherex_dust_ice_pah()` in `src/nihan_dipper_lab/physics_dipper.py` with `ccm89_a_lambda_over_av()` bounded by IRSA SFD $A_V$ and Gaia DR4 $T_{\mathrm{eff}}$ priors.
5. **FITS WCS Crosshairs & `9.06″` SSE Red-Giant Blend Catch (`2061363785601201280`):** Fixed `SPHEREx D4` cutout crosshairs from geometric center `(w/2, h/2)` to exact FITS WCS `world_to_pixel`, exposing `2MASS 20181827+3911018` / `CatWISE2020 J201818.26+391101.7` (`9.06″` SSE, `W1 = 11.598`, `4.54x` brighter than target) as the source of the apparent `969 K` SPHEREx warm-dust signal; deblended `CatWISE2020` confirms a pure reddened photosphere ($\Delta\mathrm{BIC} = +0.3$, $A_V = 2.25\text{ mag}$), while `3340997133336271232` and all 3 Bundle 2 systems remain 100% IR-clean and intrinsically dusty.

---

## Locked 60/40 Benchmark & Computational Discovery Evaluation

We constructed a real-data 60/40 benchmark (`187` stars: `112` optimization, `75` cryptographically sealed holdout under `harness/harness_lock.sha256`, `5/5 SHA-256 OK`) and ran an evolutionary Computational Discovery search ([Run `8370713963654021121`](https://labs.google.com/science/computational-discovery/run/8370713963654021121)):

| Model | Split | Composite $S$ | PR-AUC | $F_{0.5}$ | $\tau_{\mathrm{dip}}$ Recovery | Impostor FPR | Dust/Ice Acc |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starter Baseline (`c1`) | Optimization (`n=112`) | `0.8543` | `0.9714` | `0.8902` | `0.5088` | `10.94%` | `70.8%` |
| CD Champion (`c674`) | Optimization (`n=112`) | **`0.9459`** | **`0.9955`** | **`0.9746`** | **`0.6340`** | **`1.56%`** | `72.9%` |
| Starter Baseline (`c1`) | Sealed Holdout (`n=75`) | `0.8793` | `0.9703` | `0.9091` | `0.5398` | `7.14%` | `75.8%` |
| CD Champion (`c674`) | Sealed Holdout (`n=75`) | `0.8687` | `0.9625` | `0.8917` | **`0.6350`** | `7.14%` | `75.8%` |

---

## Reproduction & Verification

```bash
# 1. Run unit test suite (10 tests: physics, CCM89, long-period recurrence, alias-free BLS, SHA-256 harness lock)
PYTHONPATH=src pytest -v

# 2. Verify cryptographic harness lock directly (untouched since v1.0)
(cd harness && sha256sum -c harness_lock.sha256)

# 3. Reproduce both Skydex PR discovery bundles & run official Skydex validator
python3 findings/code/analyze_novel_dippers.py
python3 findings/code/analyze_vsx_sr_refutation.py
python3 scripts/check_finding.py \
  findings/gaia-dr4-spherex-2536139400439072384-2061363785601201280-dippers.md \
  findings/gaia-dr4-spherex-vsx-sr-refutation-warm-disk-dippers.md
```

## Proof Plate Gallery (`v1.1`)

- [`docs/assets/proofs/proof_01_2536139400439072384_triple_archive.jpg`](docs/assets/proofs/proof_01_2536139400439072384_triple_archive.jpg)
- [`docs/assets/proofs/proof_02_2061363785601201280_dual_70d_warm_disk.jpg`](docs/assets/proofs/proof_02_2061363785601201280_dual_70d_warm_disk.jpg)
- [`docs/assets/proofs/proof_03_3340997133336271232_isolated_735K_disk.jpg`](docs/assets/proofs/proof_03_3340997133336271232_isolated_735K_disk.jpg)
- [`docs/assets/proofs/proof_04_vsx_sr_refutation_trio.jpg`](docs/assets/proofs/proof_04_vsx_sr_refutation_trio.jpg)
- [`docs/assets/proofs/proof_05_allsky_funnel_and_cd_benchmark.jpg`](docs/assets/proofs/proof_05_allsky_funnel_and_cd_benchmark.jpg)
