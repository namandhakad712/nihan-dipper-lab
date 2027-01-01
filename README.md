# nihan-dipper-lab (Project Eclipse-Ice, v2.1-final)

**All-Sky Gaia DR4, Multi-Archive Time-Domain, and NASA SPHEREx DR1 (0.75–5.0 μm) Characterization of Twelve Circumstellar Disk Dippers and Giant-Variable Refutations**

- **Author:** Naman Dhakad · Independent Researcher, India · ORCID: [0009-0006-8490-6169](https://orcid.org/0009-0006-8490-6169)
- **Zenodo Archive:** [10.5281/zenodo.25839365](https://doi.org/10.5281/zenodo.25839365)
- **Interactive Observatory:** [namandhakad712.github.io/nihan-dipper-lab](https://namandhakad712.github.io/nihan-dipper-lab/)
- **Manuscript Package (RNAAS / AASTeX):** `paper/rnaas_submission/ms.pdf` and `paper/rnaas_dipper_lab_upload.tar.gz`

---

## Scientific Overview

Project Eclipse-Ice executes a two-wave, all-sky seven-gate falsification audit of optically dimming ("dipper") stars in ESA Gaia DR4 (`vari_gvd_classifier_feature`, `spurious_signal`, and the 18-dimensional neural latent space `vari_unsupervised`), combining northern ZTF DR23, southern SkyMapper DR4 and MAST TESS, 10-year NEOWISE-R (`W1/W2`), CatWISE2020, 2MASS, and 66–86-channel NASA SPHEREx DR1 (`0.75–5.0 μm`) spectrophotometry.

Twelve GOLD systems (6 North, 6 South) pass alias-free periodicity vetoes, 10–15 matched local field-star controls (`0` coincident dips), reddened Planck plus warm-dust SED modeling (verified under both Cardelli, Clayton & Mathis 1989 and Gordon et al. 2023 `R_V = 3.1` mid-IR extinction laws), `20"` Gaia/2MASS/CatWISE2020 PSF deblending, FITS WCS centroiding, and dense SPHEREx Detector 4 (D4) foreground ISM background controls.

### Unified 12-Star GOLD Census

| Gaia DR4 `source_id` | Hemisphere / Role | Dec / b (deg) | Dist (pc) / M_G (mag) | Multi-Archive Dimming | CCM89 ΔBIC / T_d (K) | Controls & Primary Finding |
|---|---|---:|---:|---|---:|---|
| `2536139400439072384` | North Extension | -0.6 / -63.3 | 90.6 / 10.95 | ZTF 2.66, G 0.77, W1 0.56 | -4.7 (deb. -3.2) / phot. | 0/10; July 2019 opacity test A_W1/A_r = 0.257 (4–6× ISM) |
| `2061363785601201280` | North Extension | +39.2 / +1.9 | 1994.5 / 4.57 | ZTF 1.17, G 0.84 | +183.0 → +0.3 deb. / phot. | 0/15; 9.06" red-giant blend caught; P = 1,042.1 d (R = 0.976) |
| `3340997133336271232` | North Disk | +12.5 / -11.3 | 396.1 / 6.33 | ZTF 1.02, G 0.70 | +130.9 (deb. +11.4) / 964 | 0/15; 0 neighbors <20"; warm silicate disk |
| `446000815749652608` | North VSX SR Ref. | +52.2 / -4.4 | 1719.5 / 4.73 | ZTF 0.72, G 0.59, W1 | +527.9 (deb. +62.7) / 1659 | 0/15; refutes VSX SR 271 d giant label (M_K0 dwarf/subgiant) |
| `2058938331676835328` | North VSX SR Ref. | +35.6 / +1.3 | 1886.9 / 4.62 | ZTF 2.36, G 0.98 | +292.4 (deb. +59.1) / 1786 | 0/15; refutes VSX SR 132 d giant label |
| `1836886632662855680` | North VSX SR Ref. | +28.4 / -2.7 | 1305.8 / 4.53 | ZTF 1.67, G 0.48 | +696.7 (deb. +91.3) / 1483 | 0/15; refutes VSX SR 88 d giant label |
| `5540986034983495040` | South Seesaw Disk | -38.4 / -2.8 | 1440.5 / 5.59 | SM 1.58, G 1.00, W1/W2 | +307.5 / 950 | 0/13; optical fading vs. W1/W2 0.53–0.72 mag brightening |
| `5875610269978669952` | South UNCL Rim | -61.0 / -3.5 | 879.7 / 3.78 | SM 0.45, G 0.47, W1, TESS | +342.2 / 1615 | 0/14; quadruple-archive dimming, hot inner rim |
| `6731268601100885888` | South CrA-52 | -36.6 / -17.4 | 155.4 / 7.04 | SM 0.64, G 0.47, T 0.33, W1 0.15 | +71.4 / 655 | 0/13; ALMA Class II disk (Cazzoletti et al. 2019); Z_305 = +2.41 |
| `5543419872695742208` | South M-Dwarf Disk | -34.9 / +2.2 | 364.5 / 8.51 | SM 0.85, G 0.84, W2 0.25 | +553.0 (no-Av +457) / 930 | 0/13; 365 pc M-dwarf disk (AllWISE W1-W4 = +4.13) |
| `5534852134489437952` | South LP? Ref. | -39.2 / -4.0 | 936.7 / 6.39 | SM 0.34, G 0.55, W1/W2 | +969.4 / 1800 | 0/15; refutes SIMBAD LP? giant label in BRAN 103 (M_K0 = +0.46) |
| `5525357782860223232` | South ISM Control | -41.6 / +1.4 | 1001.8 / 4.58 | SM 0.52, G 0.59, W2 0.27 | +298.0 / 1800 | 0/15; Vela PAH (+26.6σ D4 sky) vetoes 3.29 μm emission |

### Prior-Art Attribution and Forensic Caveats

- **Wave 1 Extensions:** `2536139400439072384` and `2061363785601201280` extend December 2026 discoveries by Frostbyrne (2026, Zenodo `10.5281/zenodo.24943347`), Xu (2026, `10.5281/zenodo.25037381`), and Pinho (2026, `10.5281/zenodo.25106902`). On `2061363785601201280`, FITS WCS deblending caught a `4.54×`-brighter red giant (`2MASS 20181827+3911018`) `9.06"` SSE inside the SPHEREx aperture, reducing `ΔBIC` from `+183.0` to `+0.3`, while four 2017–2025 dips lock onto `P = 1,042.1 d` (Rayleigh `R = 0.976`; next predicted window February–May 2028).
- **ALMA CrA-52 Attribution:** `6731268601100885888` (`2MASS J19000157-3637054`) is ALMA 1.3 mm Class II disk CrA-52 confirmed by Cazzoletti et al. (2019, A&A 626, A11); this release contributes its first quadruple-archive (Gaia DR4 + SkyMapper DR4 + MAST TESS + NEOWISE-R) optical/IR dipper characterization and SPHEREx DR1 spectrum.
- **GSP-Phot Degeneracy & Foreground ISM Controls:** On CrA-52 and `5543419872695742208`, Gaia GSP-Phot overestimates `T_eff` via `T_eff–A_V` degeneracy, while ALMA continuum and `A_V = 0` fits (`ΔBIC_noAv = +457.0`) prove both disks are intrinsic. On Vela dipper `5525357782860223232` (`b = +1.42°`), dense SPHEREx D4 sky controls (`0.52'–1.63'`, `Z_PAH = +26.59σ, +24.91σ`) veto its `+4.33σ` 3.29 μm PAH excess as diffuse foreground ISM while PSF-fitted CatWISE2020/AllWISE confirm the continuum disk.

---

## Repository Layout

- `harness/` — Frozen SHA-256-locked 60/40 dipper benchmark (`harness/harness_lock.sha256`, `5/5 OK`).
- `findings/` — Locked Wave 1 (Northern Hemisphere) bundles, strict RFC-8259 JSON summaries, and proof plates.
- `findings_wave2/` — Locked Wave 2 (Southern Hemisphere + `vari_unsupervised` k-NN) bundles, JSON summaries, and proof plates.
- `paper/` — RNAAS manuscript draft (`RNAAS_DIPPER_MANUSCRIPT_DRAFT.md`), compiled AASTeX package (`rnaas_submission/{ms.tex,refs.bib,ms.pdf}`), and flat upload tarball (`rnaas_dipper_lab_upload.tar.gz`).
- `docs/` — Interactive Editorial Monograph Observatory (`index.html`, `data/eclipse_ice_v1.json`, `assets/proofs/`).
- `tests/` — Deterministic unit tests (`11/11 PASSED`).

---

## Deterministic Verification

```bash
git clone https://github.com/namandhakad712/nihan-dipper-lab.git
cd nihan-dipper-lab
(cd harness && sha256sum -c harness_lock.sha256)
pytest -v
```

---

## License & Citation

Released under the MIT License. If you use these catalogs, proof plates, or pipeline tools, please cite:

- Dhakad, N. (2026), *Project Eclipse-Ice (`nihan-dipper-lab`): All-Sky Gaia DR4, Multi-Archive Time-Domain, and SPHEREx DR1 Characterization of Circumstellar Disk Dippers and Catalog Refutations*, Zenodo, DOI: `10.5281/zenodo.25839365`.
