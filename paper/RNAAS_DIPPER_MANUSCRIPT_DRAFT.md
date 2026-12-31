# All-Sky Gaia DR4, Multi-Archive Time-Domain, and SPHEREx DR1 Characterization of Twelve Circumstellar Disk Dippers and Catalog Refutations

**Author:** Naman Dhakad (Project Eclipse-Ice / `nihan-dipper-lab`)  
**Target Venue:** *Research Notes of the AAS* (RNAAS) — Draft `v2.0-allsky` (December 2026)

---

## Abstract

We present an all-sky, seven-gate archival audit of deep, asymmetric optical fading ("dipper") stars in Gaia DR4 across both hemispheres, pairing ZTF DR23 (North), SkyMapper DR4 and MAST TESS (South), and 10-year NEOWISE-R light curves with dense $0.75\text{--}5.0\,\mu\mathrm{m}$ NASA SPHEREx DR1 spectroscopy. Twelve GOLD systems survive alias-free periodicity vetoes, matched field-star controls ($0/10$ to $0/15$ false triggers), CCM89 ($R_V=3.1$) SED fitting with Gaia $T_{\mathrm{eff}}$ priors, and FITS WCS plus 2MASS/CatWISE2020 deblending. Key results include: (i) an MJD-locked July 2019 opacity test on 90.6 pc M-dwarf `2536139400439072384` ($A_{W1}/A_r=0.257$, $4\text{--}6\times$ ISM); (ii) a four-dip $P=1{,}042.1\text{ d}$ cycle ($R=0.976$, next 2028 Feb–May) and WCS blend catch on `2061363785601201280` (removing a $9.06''$ SSE red giant collapses $\Delta\mathrm{BIC}$ from $+183.0$ to $+0.3$); (iii) uncatalogued Southern anti-correlated "seesaw" dipper `5540986034983495040` (optical $\Delta g=1.58\text{ mag}$ plunge with simultaneous NEOWISE $W1/W2$ brightening by $0.53\text{--}0.72\text{ mag}$); (iv) the first quadruple-archive dipper and SPHEREx study of ALMA Class II disk `CrA-52` (`6731268601100885888`, Cazzoletti et al. 2019); (v) refutation of three northern VSX `SR` and one southern SIMBAD `LP?` (`BRAN 103`) giant misclassifications; and (vi) Vela Galactic-plane PAH disqualification ($Z_{\mathrm{PAH}}=+26.6\sigma$) via dense SPHEREx D4 sky controls.

---

## 1. All-Sky Selection and Seven-Gate Pipeline

Dipper stars exhibit deep, asymmetric fadings caused by dusty inner-disk warps, accretion streams, or orbiting circumsecondary rings. Gaia DR4 (`vari_gvd_classifier_feature`, `vari_summary`, `spurious_signal`, and the 18-D neural latent space `vari_unsupervised`; arXiv:2612.03624) enables all-sky searches, yet raw candidate lists remain vulnerable to sidereal-alias eclipsing binaries, $T_{\mathrm{eff}}\text{--}A_V$ degeneracies, mid-IR blends, and diffuse ISM emission.

Our two-wave census applied an identical seven-gate audit (`nihan-dipper-lab`, `v2.0-allsky`):

1. **Wave 1 (North, $\delta \ge -30^\circ$):** Seven HEALPix octants yielded $10{,}535$ skewed Gaia DR4 stars, narrowing via FGKM parallax ($M_G>3.5$), spurious-signal vetting ($1{,}399$), non-periodic class filtering ($288$), ZTF DR23 overlap ($175$), $\ge 0.4\text{ mag}$ dimming ($72$), and alias-free BLS/LS screening ($30$) to $6$ GOLD systems (`3` novel/extended + `3` VSX `SR` refutations).
2. **Wave 2 (South, $\delta < -30^\circ$, plus `vari_unsupervised` $k$-NN):** Nine unsaturated southern Galactic-plane slices ($4{,}129$ sources) plus $1{,}293$ 18-D latent-space $k$-NN neighbors around confirmed dippers ($5{,}421$ unique; $160$ clean FGKM) were deduplicated via `source_id` and $10''$ ICRS cones against Frostbyrne (2026), R. Xu (2026), R. Pinho & O. Lindh (2026), V. Mathur (2026), and `macrogrants/skydex`. Removing $80$ matches left $80$ zero-hit candidates (`72` Southern, `8` latent $k$-NN; latent $k$-NN independently recovered low-skew dippers such as IP Tau and LkHA 325). Blind SkyMapper DR4, MAST TESS, and NEOWISE-R screening yielded $24$ non-Gaia-confirmed dippers, $10$ full SPHEREx audits, and $6$ Southern GOLD systems.

Every GOLD star satisfied: (1) multi-archive dimming, (2) alias-free periodicity and $P\in[180,2{,}500]\text{ d}$ recurrence checks, (3) $0$ coincident dips in $10\text{--}15$ matched field-star controls, (4) Gaia DR4 parallax/CMD verification, (5) CCM89 ($R_V=3.1$) $A_V$ + Gaia $T_{\mathrm{eff}}$ prior fits on $66\text{--}86$-channel SPHEREx DR1 spectra (`6%` floor), (6) $20''$ Gaia/2MASS/CatWISE2020 deblending and FITS WCS centroiding, and (7) on-sky dense SPHEREx D4 foreground ISM controls.

---

## 2. Unified All-Sky Sample

| Gaia DR4 Source ID | Role | $\delta$/$b$ ($^\circ$) | $d$(pc)/$M_G$ | Multi-Archive $\Delta m$ (mag) | CCM89 $\Delta\mathrm{BIC}$/$T_d$(K) | Audit / Finding |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `2536139400439072384` | N Ext. | $-0.6$/$-63.3$ | $90.6$/$10.95$ | ZTF $2.66$, G $0.77$, W1 $0.56$ | $-4.7$ (deb. $-3.2$)/phot. | $0/10$; $A_{W1}/A_r=0.257$ |
| `2061363785601201280` | N Ext. | $+39.2$/$+1.9$ | $1994.5$/$4.57$ | ZTF $1.17$, G $0.84$ | $+183.0\to +0.3$ deb. | $9.06''$ blend; $P=1042.1\text{ d}$ |
| `3340997133336271232` | N Disk | $+12.5$/$-11.3$ | $396.1$/$6.33$ | ZTF $1.02$, G $0.70$ | $+130.9$ (deb. $+11.4$)/$964$ | $0$ nb $<20''$; $0/15$ |
| `446000815749652608` | N `SR` Ref. | $+52.2$/$-4.4$ | $1719.5$/$4.73$ | ZTF $0.72$, G $0.59$, W1 | $+527.9$ (deb. $+62.7$)/$1659$ | $0/15$; refutes `SR` $271\text{ d}$ |
| `2058938331676835328` | N `SR` Ref. | $+35.6$/$+1.3$ | $1886.9$/$4.62$ | ZTF $2.36$, G $0.98$ | $+292.4$ (deb. $+59.1$)/$1786$ | $0/15$; refutes `SR` $132\text{ d}$ |
| `1836886632662855680` | N `SR` Ref. | $+28.4$/$-2.7$ | $1305.8$/$4.53$ | ZTF $1.67$, G $0.48$ | $+696.7$ (deb. $+91.3$)/$1483$ | $0/15$; refutes `SR` $88\text{ d}$ |
| `5540986034983495040` | S Seesaw | $-38.4$/$-2.8$ | $1440.5$/$5.59$ | SM $1.58$, G $1.00$, W1/W2 | $+307.5$/$950$ | $0/13$; W1/W2 $+0.53\text{--}0.72$ bright |
| `5875610269978669952` | S UNCL | $-61.0$/$-3.5$ | $879.7$/$3.78$ | SM $0.45$, G $0.47$, W1, TESS | $+342.2$/$1615$ | $0/14$; 4-archive hot rim |
| `6731268601100885888` | S `CrA-52` | $-36.6$/$-17.4$ | $155.4$/$7.04$ | SM $0.64$, G $0.47$, TESS $0.33$ | $+71.4$/$655$ | $0/13$; ALMA disk; $Z_{305}=+2.41$ |
| `5543419872695742208` | S Red Dw. | $-34.9$/$+2.2$ | $364.5$/$8.51$ | SM $0.85$, G $0.84$, W2 $0.25$ | $+553.0$ (no-$A_V$ $+457$)/$930$ | $0/13$; 365 pc M-dwarf disk |
| `5534852134489437952` | S `LP?` Ref. | $-39.2$/$-4.0$ | $936.7$/$6.39$ | SM $0.34$, G $0.55$, W1–W2 | $+969.4$/$1800$ | $0/15$; $M_{K,0}=+0.46$ `BRAN 103` |
| `5525357782860223232` | S ISM Ctrl | $-41.6$/$+1.4$ | $1001.8$/$4.58$ | SM $0.52$, G $0.59$, W2 $0.27$ | $+298.0$/$1800$ | $0/15$; Vela PAH $+26.6\sigma$ caught |

*Table 1: Unified 12-star GOLD all-sky sample (`6` Wave 1 North + `6` Wave 2 South). Fractions denote coincident dips in matched field-star controls.*

---

## 3. Physical Regimes, Refutations, and Caveats

**Wave 1 North: Large Grains and 1,042 d Recurrence.** Independently discovered by Frostbyrne (2026), R. Xu (2026), and O. Lindh (2026), the 90.6 pc M-dwarf `2536139400439072384` shows an MJD-locked July 2019 ZTF+NEOWISE eclipse (`MJD 58671.17`) giving $A_{W1}/A_r=0.257$ (range $0.172\text{--}0.337$, $4\text{--}6\times$ ISM), diagnosing $\sim 1\text{--}3\,\mu\mathrm{m}$ grains on a photospheric host ($\Delta\mathrm{BIC}=-4.7$). On `2061363785601201280` (Frostbyrne/Xu 2026), four eclipses (2017–2025) lock onto $P=1{,}042.1\text{ d}$ ($\mathrm{RMS}=35.9\text{ d}$, $R=0.976$; next 2028 Feb–May). FITS WCS overlays caught a $4.54\times$-brighter red giant (`2MASS 20181827+3911018`) $9.06''$ SSE inside the SPHEREx aperture; deblended CatWISE2020 collapses $\Delta\mathrm{BIC}$ from $+183.0$ to $+0.3$ (a reddened $A_V=2.25$ photosphere). Conversely, isolated off-plane K-dwarf `3340997133336271232` ($0$ neighbors $<20''$) retains a $964\text{ K}$ disk ($\Delta\mathrm{BIC}=+130.9$, deblended $+11.4$).

**Wave 2 South: Seesaw Wall Puffing and ALMA `CrA-52`.** Uncatalogued in SIMBAD, `5540986034983495040` undergoes chromatic SkyMapper dimming ($\Delta g=1.58,\ \Delta r=1.38,\ \Delta i=1.41,\ \Delta z=1.20\text{ mag}$ near `MJD 58834–58836`) while NEOWISE-R simultaneously brightens by $0.53\text{ mag}$ in $W1$ ($12.155\to 11.622$ at `MJD 58798.9`) and $0.72\text{ mag}$ in $W2$ ($11.795\to 11.078$ at `MJD 58956.3`)—classic anti-correlated "seesaw" inner-disk wall puffing. Unclassified star `5875610269978669952` ($0$ bright neighbors $<6''$, faint $G=20.79$ star at $1.93''$) shows four-archive dimming and a $1{,}615\text{ K}$ hot rim ($\Delta\mathrm{BIC}=+342.2$), its $0.40\text{ mag}$ mid-IR variability explaining the AllWISE–SPHEREx epoch offset. For `6731268601100885888`, we explicitly credit Cazzoletti et al. (2019, A&A 626, A11, `CrA-52`), who confirmed an ALMA 1.3 mm Class II disk ($1.95\pm0.17\text{ mJy}$, $1.43\pm0.12\,M_\oplus$) around this M1 star ($T_{\mathrm{eff}}\approx 3{,}700\text{ K}$); we report its first quadruple-archive dipper confirmation (including $0.33\text{ mag}$ aperiodic TESS dips) and SPHEREx characterization.

**Catalog Refutations and Caveats.** Gaia DR4 parallaxes refute four giant labels: three northern VSX `SR` entries (`446000815749652608`, `2058938331676835328`, `1836886632662855680`; $M_G=4.53\text{--}4.73$, deblended $\Delta\mathrm{BIC}=+59.1\text{ to }+91.3$) and southern SIMBAD `LP?` star `5534852134489437952` in reflection nebula `BRAN 103` ($M_{K,0}=+0.46$, $6\text{--}9\text{ mag}$ fainter than AGB/Mira giants; $\Delta\mathrm{BIC}=+969.4$). Two caveats apply: (1) Gaia GSP-Phot overestimates $T_{\mathrm{eff}}$ via $T_{\mathrm{eff}}\text{--}A_V$ degeneracy on `CrA-52` ($6{,}305\text{ K}$ vs. M1) and `5543419872695742208` ($6{,}705\text{ K}$ vs. $M_G=8.51, BP-RP=2.90$), though `CrA-52`'s ALMA continuum and `5543419872695742208`'s unreddened $\Delta\mathrm{BIC}_{\mathrm{noAv}}=+457.0$ confirm both disks independently of $A_V$; M1 photospheric $\mathrm{H_2O}$ steam ($2.7\text{--}3.0\,\mu\mathrm{m}$) may also contribute to `CrA-52`'s tentative $2.41\sigma$ $3.05\,\mu\mathrm{m}$ dip (driven heavily by one channel at $2.947\,\mu\mathrm{m}$), motivating L-band follow-up; and (2) on Vela dipper `5525357782860223232` ($b=+1.42^\circ$), an apparent $+4.33\sigma$ $3.29\,\mu\mathrm{m}$ PAH excess is disqualified by adjacent dense D4 sky controls ($Z_{\mathrm{PAH}}=+26.59\sigma,\ +24.91\sigma$). Code, strict RFC-8259 JSON data, and plates are archived at `github.com/namandhakad712/nihan-dipper-lab` (`v2.0-allsky`).

---

## References

- Cazzoletti, P., et al. 2019, A&A, 626, A11 (`10.1051/0004-6361/201935273`)
- Frostbyrne. 2026, Zenodo (`10.5281/zenodo.24943347`)
- Gaia Collaboration. 2026, `vari_unsupervised` (`arXiv:2612.03624`)
- Mathur, V. 2026, Zenodo (`10.5281/zenodo.25104247`)
- Pinho, R., & Lindh, O. 2026, Zenodo (`10.5281/zenodo.25106902`)
- Xu, R. 2026, Zenodo (`10.5281/zenodo.25037381`)
