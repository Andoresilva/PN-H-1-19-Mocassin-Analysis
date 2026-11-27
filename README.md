# 3D photoionization model of the planetary nebula H 1-19

Analysis code and results of the first three-dimensional photoionization model of
the compact Galactic Bulge planetary nebula **PN H 1-19**, built with the Monte Carlo
code [MOCASSIN](https://mocassin.nebulousresearch.org/) for my MSc dissertation
(Universidade Federal de Itajubá, 2026).

The Python code reads the MOCASSIN output and produces:

- maps of the physical conditions (hydrogen and electron density, electron temperature);
- emission-line maps, also saved as FITS files with a sky WCS;
- model contours over the HST Hα and [O III] images;
- the comparison between observed and modelled line intensities, with the κ quality factor;
- the spectral energy distribution (SED) against optical/IR spectra and photometry.

<p align="center">
  <img src="docs/figures/hst_halpha_contours.png" width="49%" alt="Model H-alpha contours over the HST F656N image">
  <img src="docs/figures/sed.png" width="49%" alt="Model SED compared with observations">
</p>

> **Data availability.** This repository presents the code and the results. The model
> inputs (density grid, abundances, dust and ionizing spectrum), the MOCASSIN outputs and
> the processed line list will be released together with the refereed article, which is
> in preparation. Please contact the author if you are interested in them.

## Code

```
├── plot_mocassin.py      figures and tables from a MOCASSIN run
├── mocassin_tools.py     readers for MOCASSIN files, line matching and κ factor
├── config.toml           object and observation parameters (distance, coordinates,
│                         extinction, files, contour levels...)
├── requirements.txt
└── docs/figures/         figures shown below
```

`plot_mocassin.py` is organised in steps that can be run separately and are skipped
when their input files are missing:

| Step | Input | Products |
|:---|:---|:---|
| `maps` | `grid0.out`, `grid1.out`, `plot.out` | physical-condition maps, emission-line maps, FITS maps with WCS |
| `hst` | FITS maps of the `maps` step, HST images | model contours over the HST images |
| `lines` | `lineFlux.out`, observed line list | line comparison and plasma diagnostics (CSV and Markdown) |
| `sed` | `SED.out`, spectra and photometry | SED figure |

```bash
pip install -r requirements.txt        # Python >= 3.11
python plot_mocassin.py --model-dir /path/to/mocassin/run --steps maps hst lines sed
```

The model was computed with **[MOCASSIN HM 2026](https://github.com/hektor-monteiro/mocassin_HM_2026)**,
an updated fork of MOCASSIN maintained by H. Monteiro; input files follow the
[MOCASSIN manual](https://mocassin.nebulousresearch.org/manual/).

## The model

| Component | Value |
|:---|:---|
| Ionizing source | NLTE atmosphere, solar composition, T<sub>eff</sub> = 45 000 K, log g = 5.0 |
| Luminosity | L = 3.4 × 10<sup>37</sup> erg s<sup>-1</sup> = 8882 L<sub>⊙</sub> |
| Distance | 9 kpc |
| Grid | 49 × 49 × 71 cells, half-sizes 2.1 × 10<sup>17</sup> cm (x, y) and 3.0 × 10<sup>17</sup> cm (z) |
| Gas | two pairs of ellipsoidal lobes and a central bubble, each with a dense shell; peak N(H) = 1.3 × 10<sup>4</sup> cm<sup>-3</sup> |
| Abundances (by number, relative to H) | He 0.120, C 2.9e-4, N 6.8e-4, O 4.0e-4, Ne 6.0e-5, Mg 1.0e-5, Si 1.0e-5, S 3.0e-5, Cl 2.5e-7, Ar 6.0e-6 |
| Dust | astronomical silicate 90 %, graphite 9.6 %, PAH 0.4 %; dust-to-gas mass ratio 0.03 |

## Results

### Density structure and physical conditions

<p align="center"><img src="docs/figures/density_structure.png" width="95%" alt="Central cuts of the density grid"></p>

Central cuts of the density grid of the model.

<p align="center"><img src="docs/figures/physical_conditions_projected.png" width="95%" alt="Projected hydrogen density, electron density and electron temperature"></p>

Line-of-sight means of the hydrogen density, electron density and electron temperature.

### Emission-line maps

<p align="center"><img src="docs/figures/linemaps_linear.png" width="85%" alt="Model emission-line maps"></p>

Model maps normalised to their peaks. The low- and high-ionization lines trace different
structures: [N II] and [S II] trace the shells of the lobes, while He II is confined to the
immediate surroundings of the star.

### Comparison with HST images

<p align="center">
  <img src="docs/figures/hst_halpha_contours.png" width="54%" alt="H-alpha contours">
  <img src="docs/figures/hst_oiii_contours.png" width="44%" alt="[O III] contours">
</p>

Model Hα and [O III] contours over the HST/WFPC2 F656N and F502N images. The model maps are
projected on the sky at the adopted distance.

### Spectral energy distribution

<p align="center"><img src="docs/figures/sed.png" width="85%" alt="Model SED"></p>

The model SED (blue) and the same SED reddened with A<sub>V</sub> = 3.85 and R<sub>V</sub> = 3.32
(green; Fitzpatrick 1999 law), compared with the VLT/FORS2 spectrum (corrected for slit losses),
the Spitzer/IRS spectra and the IR photometry from VizieR. Photometry below 5 µm is not shown
because it is contaminated by field stars.

### Emission-line intensities

Observed intensities (dereddened, H β = 1) against the model. The quality factor
κ = [log I(model) − log I(obs)] / log(1 + ΔO/O) (Morisset & Georgiev 2009) measures the
discrepancy in units of the adopted tolerance ΔO/O; |κ| ≤ 1 means agreement within the tolerance.

| Line | I(obs) | Error | ΔO/O | I(model) | κ |
|:---|---:|---:|---:|---:|---:|
| Hδ 4102 | 0.282 | 0.016 | 0.532 | 0.258 | -0.211 |
| Hγ 4341 | 0.469 | 0.022 | 0.320 | 0.467 | -0.012 |
| Hβ 4861 | 1.000 | 0.150 | 0.100 | 1.000 | 0.000 |
| Hα 6563 | 2.850 | 0.427 | 0.035 | 2.881 | 0.315 |
| He I 5877 | 0.194 | 0.007 | 1.291 | 0.185 | -0.055 |
| He I 4471 | 0.068 | 0.003 | 3.666 | 0.064 | -0.044 |
| He I 6678 | 0.057 | 0.004 | 4.417 | 0.052 | -0.054 |
| [N II] 5755 | 0.034 | 0.001 | 10.324 | 0.019 | -0.235 |
| [N II] 6548 | 0.666 | 0.042 | 0.225 | 0.665 | -0.009 |
| [N II] 6584 | 1.882 | 0.122 | 0.053 | 1.960 | 0.786 |
| [O II] 7321 | 0.049 | 0.003 | 7.157 | 0.008 | -0.883 |
| [O II] 7330 | 0.040 | 0.002 | 8.861 | 0.016 | -0.398 |
| [O III] 4959 | 1.936 | 0.074 | 0.052 | 1.912 | -0.249 |
| [O III] 5008 | 5.365 | 0.163 | 0.019 | 5.529 | 1.630 |
| [Ne III] 3869 | 0.331 | 0.021 | 0.756 | 0.231 | -0.636 |
| [S II] 6717 | 0.027 | 0.001 | 12.774 | 0.034 | 0.078 |
| [S II] 6731 | 0.057 | 0.003 | 4.363 | 0.056 | -0.010 |
| [S III] 6312 | 0.013 | 0.002 | 25.191 | 0.034 | 0.290 |
| [S IV] 10.51 µm | 0.127 | 0.024 | 1.969 | 3.384 | 3.017 |
| [Cl III] 5518 | 0.004 | 0.000 | 94.595 | 0.005 | 0.068 |
| [Cl III] 5538 | 0.008 | 0.000 | 41.667 | 0.011 | 0.069 |
| [Ar III] 7136 | 0.270 | 0.040 | 0.555 | 0.308 | 0.299 |
| [Ar IV] 4741 | 0.001 | 0.000 | 583.333 | 0.044 | 0.674 |
| [Ar III] 7751 | 0.052 | 0.008 | 4.798 | 0.074 | 0.198 |
| [Ar II] 6.99 µm | 0.052 | 0.009 | 4.826 | 0.022 | -0.484 |
| [Ar III] 8.99 µm | 0.255 | 0.041 | 0.588 | 0.357 | 0.729 |

Plasma-diagnostic ratios (tolerance = three times the propagated error):

| Ratio | Observed | Error | ΔO/O | Model | κ |
|:---|---:|---:|---:|---:|---:|
| [S II] 6731/6717 | 2.091 | 0.129 | 0.185 | 1.676 | -1.300 |
| [Cl III] 5538/5518 | 2.270 | 0.147 | 0.194 | 2.152 | -0.302 |
| [N II] (6548+6584)/5755 | 74.014 | 5.275 | 0.214 | 136.225 | 3.148 |

Observed lines without a measured intensity ([O III] 4363, [S III] 9531) or without a model
counterpart within the matching tolerance of 3 Å ([Ne II] 12.8 µm) are left out of the tables.
The model H β flux at 9 kpc is 9.5 × 10<sup>-12</sup> erg cm<sup>-2</sup> s<sup>-1</sup>,
against 1.2 × 10<sup>-11</sup> erg cm<sup>-2</sup> s<sup>-1</sup> observed (Acker et al. 1991, extinction corrected).

These are the results of the MSc dissertation; the refereed article may refine them.

## Observational data

The model is constrained by public data:

| Data | Description | Source |
|:---|:---|:---|
| Optical lines | VLT/FORS2 line intensities (Tan et al. 2024), dereddened with PyNeb and the Fitzpatrick (1999) law | VizieR J/MNRAS/527/6363 |
| Mid-IR lines | [Ne II], [S IV], [Ar II] and [Ar III] fluxes measured with PAHFIT (Smith et al. 2007) on the Spitzer/IRS low-resolution spectrum | this work |
| Images | HST/WFPC2 F656N and F502N, proposal 9356 (PI A. Zijlstra) | Hubble Legacy Archive |
| Optical spectrum | VLT/FORS2 1D spectrum, programme 097.D-0024(A) (PI B. Rees) | ESO Science Archive |
| IR spectra | Spitzer/IRS low and high resolution, programme 50261 (PI L. Stanghellini) | CASSIS (Lebouteiller et al. 2011) |
| Photometry | IRAS, WISE, AKARI and Spitzer/IRAC points within 5″ | VizieR SED service |

The H β flux is from Acker et al. (1991) and the extinction from the DECaPS 3D dust map
(Zucker et al. 2025), accessed with `dustmaps` (Green 2018).

The ionizing spectrum is a non-LTE model atmosphere from the grid of T. Rauch (Rauch 2003;
[astro.uni-tuebingen.de/~rauch](http://astro.uni-tuebingen.de/~rauch/)), interpolated to
45 kK by H. Monteiro.

## Credits

- **A.L. Silva**: model construction, adaptation of the analysis code to H 1-19, data preparation.
- **H. Monteiro** (advisor): original MOCASSIN analysis tools, density-grid design and the
  [MOCASSIN HM 2026](https://github.com/hektor-monteiro/mocassin_HM_2026) fork.
- **I. R. G. Aleman** (co-advisor).

MOCASSIN was developed by B. Ercolano and collaborators (Ercolano et al. 2003, 2005).

## Citation

> Silva, A.L. 2026, *Análise e Modelagem 3D por Fotoionização da Nebulosa Planetária H 1-19*,
> MSc dissertation, Universidade Federal de Itajubá, Brazil.

```bibtex
@mastersthesis{Silva2026,
  author = {Silva, A. L.},
  title  = {An{\'a}lise e Modelagem 3D por Fotoioniza{\c c}{\~a}o da Nebulosa Planet{\'a}ria H 1-19},
  school = {Universidade Federal de Itajub{\'a}},
  year   = {2026}
}
```

## References

- Acker A., Stenholm B., Tylenda R., Raytchev B., 1991, A&AS, 90, 89
- Barbary K., 2021, *extinction: Dust extinction laws*, Astrophysics Source Code Library, ascl:2102.026
- Ercolano B., Barlow M. J., Storey P. J., Liu X.-W., 2003, MNRAS, 340, 1136
- Ercolano B., Barlow M. J., Storey P. J., 2005, MNRAS, 362, 1038
- Fitzpatrick E. L., 1999, PASP, 111, 63
- Green G., 2018, JOSS, 3, 695
- Lebouteiller V. et al., 2011, ApJS, 196, 8
- Luridiana V., Morisset C., Shaw R. A., 2015, A&A, 573, A42 (PyNeb)
- Monteiro H. et al., 2025, MNRAS, 539, 1756
- Morisset C., Georgiev L., 2009, A&A, 507, 1517
- Ochsenbein F., Bauer P., Marcout J., 2000, A&AS, 143, 23 (VizieR)
- Rauch T., 2003, A&A, 403, 709
- Smith J. D. T. et al., 2007, ApJ, 656, 770 (PAHFIT)
- Stanghellini L. et al., 2012, ApJ, 753, 172
- Tan S., Parker Q. A., Zijlstra A. A., Rees B., 2024, MNRAS, 527, 6363
- Zucker C. et al., 2025, ApJ, 992, 39

Python packages: NumPy, SciPy, Matplotlib, pandas, Astropy, APLpy and extinction.

## License

To be defined.
