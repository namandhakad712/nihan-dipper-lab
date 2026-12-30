---
id: gaia-dr4-spherex-vsx-sr-refutation-warm-disk-dippers
claim: "Refutation of three AAVSO VSX 'SR' semiregular red-giant classifications: Gaia DR4 parallaxes and SPHEREx DR1 confirm warm-disk FGK circumstellar dippers"
kind: reclassification
discoverer: Naman Dhakad (nihan-dipper-lab / Project Eclipse-Ice)
short_description: "Refutes 3 automated VSX 'SR' red-giant labels; Gaia DR4 + ZTF + SPHEREx confirm 1315-1500 K warm-disk FGK dippers"
batch_count: 3
coords:
  ra_deg: 49.491838
  dec_deg: 52.236910
identifiers:
  gaia_dr4_primary: "446000815749652608"
  gaia_dr4_batch:
    - "446000815749652608"
    - "2058938331676835328"
    - "1836886632662855680"
  vsx_refuted:
    - "ZTF J031758.03+521412.9"
    - "ZTF J201006.33+353612.4"
    - "ZTF J201023.39+282213.3"
viewer: figure
images:
  figure: findings/assets/proof_04_vsx_sr_refutation_trio.jpg
reproduce:
  repo: "https://github.com/namandhakad712/nihan-dipper-lab"
  command: "python3 findings/code/analyze_vsx_sr_refutation.py"
  files:
    - findings/code/analyze_vsx_sr_refutation.py
    - findings/data/vsx_sr_refutation_7gate_summary.json
known_check:
  date: "2026-12-30"
  catalogs_checked:
    - "AAVSO VSX (VizieR B/vsx/vsx): all 3 catalogued as ZTF automated 'SR' (semiregular red giants) — refuted here"
    - "macrogrants/skydex full repository tree (47,900 files): 0 matches"
    - "arXiv API & Zenodo API: 0 matches"
    - "Gaia DR4 vari_classifier_result: UNCLASSIFIED for all 3 sources"
    - "GALEX AIS UV archive: 0 detections across all 3 sources"
    - "CDS SIMBAD TAP/HTTP: unavailable (HTTP 404/timeout during audit; marked not retrieved)"
---

# Refutation & Reclassification of Three Automated VSX `SR` Semiregular Giants as Warm-Disk FGK Circumstellar Dippers

## Summary

Automated optical period-finding pipelines frequently misclassify multi-month, dust-reddened circumstellar disk occultations as semiregular (`SR`) pulsating red giants. Using **ESA Gaia DR4 parallaxes and epoch photometry**, **SNAD ZTF DR23**, **NEOWISE-R**, and **71–74 channel NASA SPHEREx DR1 infrared spectrophotometry**, we refute the automated AAVSO VSX `SR` classifications of three Gaia `UNCLASSIFIED` stars and reclassify all three as **warm-disk FGK circumstellar dippers**:

| Gaia DR4 Source ID | Refuted VSX Designation (`SR` Period) | $d$ (pc) | $M_G$ (mag) / RUWE | Multi-Archive Dipping (Gaia + ZTF) | SPHEREx DR1 (71–74 ch) | Controls / Blends $<6.5''$ |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **446000815749652608** | ZTF J031758.03+521412.9 (`271.03 d`) | 1719.5 | 4.73 / 0.988 | Gaia `0.59` + ZTF `0.72` mag (`abbe=0.066`, `R_dip=+0.232`) + NEOWISE `21` visits | $\Delta\mathrm{BIC}=+610.4$, $T_{\mathrm{dust}}=1499\text{ K}$, $f_{3.5}/f_\star=3.21$ | `0/15` / `0` (near `7.75″`) |
| **2058938331676835328** | ZTF J201006.33+353612.4 (`132.39 d`) | 1886.9 | 4.62 / 1.025 | MJD-locked Gaia `0.98` + ZTF `2.36` mag (`192` deep nights, `R_dip=+0.271`) | $\Delta\mathrm{BIC}=+384.5$, $T_{\mathrm{dust}}=1500\text{ K}$, $f_{3.5}/f_\star=7.27$ | `0/15` / `0` (near `9.97″`) |
| **1836886632662855680** | ZTF J201023.39+282213.3 (`88.42 d`) | 1305.8 | 4.53 / 0.977 | MJD-locked Gaia `0.48` + ZTF `1.67` mag (`52` deep nights, `R_dip=+0.231`) | $\Delta\mathrm{BIC}=+933.7$, $T_{\mathrm{dust}}=1315\text{ K}$, $f_{3.5}/f_\star=4.12$ | `0/15` / `0` (near `5.21″`) |

## Three Independent Lines of Refutation

1. **Gaia DR4 Luminosity Rules Out Evolved `SR` Giants by $>5\text{ mag}$:** High-precision Gaia DR4 parallaxes ($\varpi/\sigma_\varpi = 21.2\text{--}46.1$, $\mathrm{RUWE} = 0.977\text{--}1.025$) place all three stars squarely on the main-sequence / pre-main-sequence FGK locus ($M_G = 4.53\text{--}4.73\text{ mag}$), over $5\text{ mag}$ fainter than the asymptotic giant branch / red-giant `SR` locus ($M_G < 0$).
2. **Aperiodic Dust-Reddened Occultations Rather Than Sinusoidal Pulsations:** All three light curves exhibit flat quiescent baselines punctuated by deep, stochastic, dust-reddened dimming episodes ($R_{\mathrm{dip}} = +0.231\text{ to }+0.271$, `max_brighten` $\le 0.12\text{ mag}$). Alias-free Nyquist BLS and Lomb-Scargle periodograms show low per-cycle consistency (`0.135–0.519`) and weak sinusoidal power (`0.049–0.367`), ruling out coherent `88–271 d` `SR` pulsation. `446000815749652608` additionally shows mid-IR variability across `21` NEOWISE-R visits (`+0.48 mag` brightening / `+0.25 mag` dimming).
3. **Dense 71–74 Channel SPHEREx DR1 Confirmation of Hot Inner Dust Disks:** All three sources exhibit overwhelming near-to-mid-infrared continuum excess ($\Delta\mathrm{BIC}_{\mathrm{dust}} = +384.5\text{ to }+933.7$, $T_{\mathrm{dust}} = 1315\text{--}1500\text{ K}$, near silicate sublimation temperatures, $f_{\mathrm{dust}}(3.5\,\mu\mathrm{m})/f_\star = 3.2\text{--}7.3$), with zero bright blends inside `6.5″` (`nearest = 5.21″–9.97″`) and `0/15` simultaneous dips among matched ZTF field-star controls.

## Honest Caveats & Null Upper Limits

- **Dense SPHEREx Refutes Sparse PAH Hints:** Initial sparse 36-channel SPHEREx extractions suggested tentative $3.29\,\mu\mathrm{m}$ PAH emission on `446000815749652608` and `2058938331676835328`. Full dense 71–74 channel extractions with a 6% continuum systematic floor do **not** confirm narrow PAH or ice detections ($Z_{3.05} \in [-2.03, +1.85]$, $Z_{\mathrm{PAH}} \in [0.00, +2.16]$, $|Z_{4.27}| \le 0.56$), while strengthening the warm circumstellar dust continuum detection to $\Delta\mathrm{BIC}_{\mathrm{dust}} = +384.5\text{ to }+933.7$.
- **SIMBAD Outage:** CDS/CfA SIMBAD endpoints returned `HTTP 404`/timeout during the audit (`simbad_status = unavailable`); classification status is directly verified against AAVSO VSX (`VizieR B/vsx/vsx`), Gaia DR4, arXiv, Zenodo, and `macrogrants/skydex`.
