---
id: gaia-dr4-spherex-wave2-southern-sky-dippers
claim: "First multi-archive confirmation and SPHEREx DR1 characterization of four novel Southern Sky (dec < -30 deg, 0 Dec 2026 hits) circumstellar disk dippers (5540986034983495040, 5875610269978669952, 6731268601100885888, 5543419872695742208), including localized 3.05 um H2O ice absorption"
kind: circumstellar-dipper
discoverer: Naman Dhakad (nihan-dipper-lab / Project Eclipse-Ice Wave 2)
short_description: "Four novel Southern Sky (dec < -30 deg) multi-archive + SPHEREx DR1 warm-disk dippers (0 Dec 2026 hits), incl. localized 3.05 um H2O ice"
batch_count: 4
coords:
  ra_deg: 122.466635
  dec_deg: -38.377493
identifiers:
  gaia_dr4_primary: "5540986034983495040"
  gaia_dr4_batch:
    - "5540986034983495040"
    - "5875610269978669952"
    - "6731268601100885888"
    - "5543419872695742208"
viewer: figure
images:
  figure: findings_wave2/assets/wave2_proof_01_5540986034983495040_uncatalogued_deep_dipper.jpg
  cutouts:
    - src: findings_wave2/assets/wave2_proof_02_5875610269978669952_quadruple_archive_unclass.jpg
      caption: "Gaia DR4 5875610269978669952: Quadruple-archive (Gaia DR4 + SkyMapper DR4 + NEOWISE-R + TESS) UNCLASSIFIED Southern dipper with CCM89 1,615 K inner sublimation-rim disk (dBIC = +342.2, WCS offset 0.22 arcsec, 0/14 controls)"
    - src: findings_wave2/assets/wave2_proof_03_6731268601100885888_cra_h2o_ice_dipper.jpg
      caption: "Gaia DR4 6731268601100885888: Quadruple-archive 155 pc CrA dipper (TESS 0.33 mag aperiodic dips + 6-band simultaneous SkyMapper extinction) with localized 3.05 um H2O ice absorption (tau_305 = +0.128, Z_305 = +2.41 vs -0.87/-0.14/+0.15 on 3 dense D4 ISM controls)"
    - src: findings_wave2/assets/wave2_proof_04_5543419872695742208_365pc_red_dwarf_disk.jpg
      caption: "Gaia DR4 5543419872695742208: Nearby 364.5 pc triple-archive M_G=8.51 red-dwarf disk dipper (SkyMapper 0.85 mag + NEOWISE W1/W2 + SPHEREx CCM89 dBIC = +553.0, T_d = 930 K, WCS offset 0.24 arcsec, 0/13 controls)"
reproduce:
  repo: "https://github.com/namandhakad712/nihan-dipper-lab"
  command: "python3 findings_wave2/code/analyze_wave2_southern_dippers.py"
  files:
    - findings_wave2/code/analyze_wave2_southern_dippers.py
    - findings_wave2/data/wave2_southern_dippers_7gate.json
known_check:
  date: "2026-12-31"
  catalogs_checked:
    - "Frostbyrne (2026-12-07, Zenodo 10.5281/zenodo.24943347; 51,117 IDs, 1,231 coords): 0 hits across all 4 sources (exact ID + 10 arcsec ICRS cone)"
    - "R. Xu (2026, Zenodo 10.5281/zenodo.25037381; 74,159 IDs, 5,649 coords): 0 hits across all 4 sources (exact ID + 10 arcsec ICRS cone)"
    - "R. Pinho / O. Lindh (2026-12-12, Zenodo 10.5281/zenodo.25106902; 385,015 IDs, 4,248 coords): 0 hits across all 4 sources (exact ID + 10 arcsec ICRS cone)"
    - "V. Mathur (2026, Zenodo 10.5281/zenodo.25104247) & macrogrants/skydex (47,900 paths) & Wave 1 findings: 0 hits across all 4 sources"
    - "SIMBAD CfA TAP (10 arcsec proper-motion cone): EMPTY for 5540986034983495040; bare star UCAC4 145-173360 ('*') for 5875610269978669952; TT* for 6731268601100885888; Y*? for 5543419872695742208"
    - "Web dipper/VSX/ASAS-SN literature search (Gaia ID + 2MASS designation): 0 dipper reports across all 4 sources"
    - "Euclid Q1 (q1.mer_catalogue): 0 overlaps (outside Q1 deep-field footprint)"
---

# Project Eclipse-Ice Wave 2: Four Novel Southern Sky ($\delta < -30^\circ$) Multi-Archive & SPHEREx DR1 Circumstellar Disk Dippers

## Summary & Discovery Funnel

Wave 1 of Project Eclipse-Ice could only optically confirm northern targets ($\delta \ge -30^\circ$) due to ZTF's southern declination limit. In Wave 2, we mined the untouched Southern Hemisphere ($\delta < -30^\circ$) across 9 unsaturated Gaia DR4 Galactic-plane slices (`4,129` sources) plus `1,293` 18-dimensional neural latent-space $k$-NN neighbors from `gaiadr4.vari_unsupervised` (`5,421` unique sources -> `160` clean FGKM candidates). Full `source_id` and `10″` ICRS cone deduplication against all four December 2026 Gaia DR4 dipper releases (**Frostbyrne 2026**, `51,117` IDs; **R. Xu 2026**, `74,159` IDs; **R. Pinho / O. Lindh 2026**, `385,015` IDs; **V. Mathur 2026**, `6` IDs) and `macrogrants/skydex` removed `80` prior-art matches, leaving `80` zero-hit candidates (`72` Southern, `8` neural latent-space $k$-NN).

Blind multi-archive screening across **SkyMapper DR4** (`dr4.photometry` $\bowtie$ `dr4.images`), **MAST TESS** (`QLP`/`SPOC`), **IRSA NEOWISE-R** (10-year Gator `W1/W2`), **20″ 2MASS/CatWISE2020/Gaia PSF deblending**, **dense 66–73-channel NASA SPHEREx DR1** (`0.75–5.0 μm`, CCM89 $A_V$ + Gaia $T_{\mathrm{eff}}$ prior + FITS WCS centroid verification), and **15 matched field-star controls** yields **four genuinely novel, zero-hit, multi-archive-confirmed Southern Sky circumstellar disk dippers**:

| Gaia DR4 Source ID | 2MASS / SIMBAD (10″) | $\delta$ / $b$ (deg) | $d$ (pc) / $G$ / $M_G$ (mag) | Independent Non-Gaia Archives | SPHEREx DR1 CCM89 SED ($0.75\text{--}5.0\,\mu\mathrm{m}$) | WCS Offset / Blends / Controls |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **5540986034983495040** | `08095200-3822390` / **Empty** | `-38.38` / `-2.81` | `1440.5` / `16.38` / `5.59` | **SkyMapper DR4** (`17` dip epochs; `g=1.58`, `r=1.38`, `i=1.41`, `z=1.20` mag) + **NEOWISE-R** (`21` vis, `W1=0.36`, `W2=0.50` mag) | **68 ch**, $\Delta\mathrm{BIC} = +307.5$, $T_d = 950\text{ K}$, $A_V = 4.60$, `W1-W3 = +2.82` | `0.54″` (`pk_ok=True`) / IR-clean / **`0/13`** |
| **5875610269978669952** | `15244505-6101328` / Bare `*` (`UNCLASS`) | `-61.03` / `-3.48` | `879.7` / `13.50` / `3.78` | **SkyMapper DR4** (`u=0.39`, `v=0.45` mag across 3 yr) + **NEOWISE-R** (`21` vis, `W1=0.40`, `W2=0.41` mag) + **TESS** (`2` sec, `190` bins, `0.10` mag aperiodic) | **71 ch**, $\Delta\mathrm{BIC} = +342.2$, **$T_d = 1615\text{ K}$**, $A_V = 1.84$, `W1-W3 = +2.12` | `0.22″` (`pk_ok=True`) / IR-clean / **`0/14`** |
| **6731268601100885888** | `19000157-3637054` / `TT*` (CrA) | `-36.62` / `-17.38` | `155.4` / `13.00` / `7.04` | **SkyMapper DR4** (`12` dips; 6-band same-night `u=0.59>g=0.41>r=0.35>i=0.32>z=0.26`) + **TESS** (`2` sec, `176` bins, **`0.33` mag aperiodic**) + **NEOWISE-R** (`20` vis) | **66 ch**, $\Delta\mathrm{BIC} = +71.4$, $T_d = 655\text{ K}$, **3.05 μm H2O ice $\tau_{305}=+0.128$ ($Z=+2.41$)** vs 3 ISM controls (`-0.87/-0.14/+0.15`) | `0.48″` (`pk_ok=True`) / IR-clean / **`0/13`** |
| **5543419872695742208** | `08281193-3454018` / `Y*?` | `-34.90` / `+2.19` | `364.5` / `16.32` / `8.51` | **SkyMapper DR4** (`g=0.43`, `r=0.34`, `i=0.85`, `z=0.76` mag) + **NEOWISE-R** (`21` vis, `W1=0.16`, `W2=0.25`, `W1-W2=+0.48`) | **73 ch**, $\Delta\mathrm{BIC} = +553.0$, $T_d = 930\text{ K}$, $A_V = 4.59$, `W1-W3 = +1.92` | `0.24″` (`pk_ok=True`) / IR-clean / **`0/13`** |

## Key Astrophysical Findings

1. **Gaia DR4 `5540986034983495040` — Completely Uncatalogued 1.58-mag Chromatic Southern Disk Dipper:**
   - Absent from SIMBAD (within `10″`), all four December 2026 Zenodo catalogs, and `macrogrants/skydex`. Gaia DR4 measures `range_G = 0.995 mag`, `skew_G = +2.28`, `Abbe = 0.098`, `RUWE = 1.020`, `plx/err = 26.6` (`d = 1440.5 pc`).
   - SkyMapper DR4 captures **17 dip epochs ($\ge 0.25\text{ mag}$)** including three consecutive nights (`MJD 58834–58836`) with textbook monotonic wavelength-dependent dust extinction on the exact same night (`MJD 58834.0`: $\Delta g = 1.55$, $\Delta r = 1.36$, $\Delta i = 1.14$, $\Delta z = 0.93\text{ mag}$; $\Delta g / \Delta z = 1.67$), followed by partial recovery (`MJD 58855–58856`) and a second deep event (`MJD 58926`, $\Delta r = 0.95\text{ mag}$).
   - 10-year NEOWISE-R (`21` visits) confirms simultaneous mid-IR variability (`W1_dmax = 0.357`, `W2_dmax = 0.500 mag`, `W1 - W2 = +0.418`), while 68-channel SPHEREx DR1 confirms a `950 K` warm circumstellar disk ($\Delta\mathrm{BIC}_{\mathrm{dust}} = +307.5$ after CCM89 $A_V = 4.60$ and Gaia $T_{\mathrm{eff}} = 5087\text{ K}$ prior; `WCS_off = 0.54″`, `0/13` coincident control dips).

2. **Gaia DR4 `5875610269978669952` — Quadruple-Archive `UNCLASSIFIED` 1,615 K Hot-Sublimation-Rim Dipper:**
   - Unclassified in Gaia DR4 (`classifier_best_class = None`) and listed in SIMBAD only as bare astrometric star `UCAC4 145-173360 ('*')`, yet bright (`G = 13.50`, `d = 879.7 pc`, `plx/err = 129.8`, `RUWE = 1.021`, `M_G0 = 2.33`, `M_K0 = +0.21`).
   - Independently confirmed across **four archives**: Gaia DR4 (`range_G = 0.474`, `skew_G = +1.27`), SkyMapper DR4 (`7` blue/UV dip epochs across `2018–2021`, `u = 0.39`, `v = 0.45 mag`), NEOWISE-R (`21` visits, `W1_dmax = 0.399`, `W2_dmax = 0.415 mag`, `W1 - W2 = +0.382`), and MAST TESS (`2` sectors, `190` 0.25-d bins, aperiodic `0.104 mag` dimming, `TC = 0.00`).
   - 71-channel SPHEREx DR1 + AllWISE (`W1 - W3 = +2.123`, `W1 - W4 = +3.735`) decisively detects hot inner silicate-sublimation-rim dust ($\Delta\mathrm{BIC}_{\mathrm{dust}} = +342.2$, $T_d = 1615\text{ K}$, $f_{3.5}/f_\star = 1.21$, `WCS_off = 0.22″`, `0/14` coincident controls).

3. **Gaia DR4 `6731268601100885888` — Quadruple-Archive Off-Plane (`b = -17.4°`) CrA Dipper with Localized 3.05 μm $\mathrm{H_2O}$ Water-Ice Absorption:**
   - Bright (`G = 13.00`), nearby (`d = 155.4 pc`, `plx/err = 675.3`, `RUWE = 1.024`) Corona Australis pre-main-sequence star with **quadruple-archive confirmation**: Gaia DR4 (`range_G = 0.473`, `skew_G = +1.96`), SkyMapper DR4 (`12` dip epochs, including simultaneous 6-band chromatic extinction on `MJD 58997.0`: `u=0.59, g=0.41, v=0.37, r=0.35, i=0.32, z=0.26 mag`), MAST TESS (`2` sectors, `176` bins, aperiodic **`0.330 mag` dips**, `TC = 0.00`), and NEOWISE-R (`20` visits, `W1 - W2 = +0.377`).
   - Dense 66-channel SPHEREx DR1 (`WCS_off = 0.48″`, CCM89 $\Delta\mathrm{BIC}_{\mathrm{dust}} = +71.4$, $T_d = 655\text{ K}$, `W1 - W3 = +2.643`) reveals **3.05 μm $\mathrm{H_2O}$ water-ice absorption** (`4` D4 channels in `2.88–3.18 μm`: $\tau_{305} = +0.1283$, $Z_{305} = +2.41$). Dedicated dense D4 (`21–22` channels each, `3–5` in-band channels) SPHEREx spectra of the **3 closest matched field-star controls within `2.7′`** show **zero water-ice absorption** ($Z_{305} = -0.87, -0.14, +0.15$; $\tau_{305} = -0.042, -0.007, +0.008$), proving the 3.05 μm feature is **localized to the `6731268601100885888` sightline / circumstellar envelope** rather than uniform Corona Australis foreground cloud extinction!

4. **Gaia DR4 `5543419872695742208` — Nearby 364.5 pc Triple-Archive Red-Dwarf Disk Dipper:**
   - Clean (`RUWE = 0.995`, `plx/err = 97.1`, `M_G = 8.51`, `M_K0 = +3.81`, closest Gaia neighbor `12.82″`) nearby low-mass dipper confirmed in Gaia DR4 (`range_G = 0.840`, `skew_G = +3.20`), SkyMapper DR4 (`5` dip epochs up to `0.85 mag` in `i` and `0.76 mag` in `z`), and NEOWISE-R (`21` visits, `W1_dmax = 0.163`, `W2_dmax = 0.251`, `W1 - W2 = +0.480`), with 73-channel SPHEREx DR1 confirming a `930 K` warm dust disk ($\Delta\mathrm{BIC}_{\mathrm{dust}} = +553.0$, `WCS_off = 0.24″`, `0/13` controls).

## Caveats & Follow-Up Priorities

- **Water-Ice Significance on `6731268601100885888`:** Because $Z_{305} = +2.41$ is a $2.4\sigma$ localized candidate (not yet $>3\sigma$), targeted ground-based L-band ($2.8\text{--}4.1\,\mu\mathrm{m}$, e.g. VLT/CRIRES+ or IRTF/SpeX) or JWST/NIRSpec spectroscopy is recommended to definitively measure the $3.05\,\mu\mathrm{m}$ $\mathrm{H_2O}$ and $4.27\,\mu\mathrm{m}$ $\mathrm{CO_2}$ ice profiles in and out of dip phase.
- **Gaia DR4 Epoch Photometry Availability:** ESA Gaia DataLink experienced global read timeouts during the Wave 2 window; all four systems are therefore anchored strictly by **2–3 independent non-Gaia time-domain archives** (SkyMapper DR4, MAST TESS, NEOWISE-R) alongside Gaia DR4 TAP variability moments (`vari_summary`, `vari_gvd_classifier_feature`, `spurious_signal`).
