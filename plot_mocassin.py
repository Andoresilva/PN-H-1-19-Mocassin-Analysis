#!/usr/bin/env python3
"""
Figures and tables for the MOCASSIN 3D photoionization model of PN H 1-19.

The analysis is split into steps, all run by default:

  maps   physical conditions and emission-line maps, also saved as FITS files
         with a sky WCS (needs output/grid0.out, grid1.out and plot.out)
  hst    model contours over the HST H-alpha and [O III] images (needs the
         FITS maps written by the 'maps' step)
  lines  observed vs. model line intensities and plasma diagnostics
         (needs output/lineFlux.out)
  sed    model spectral energy distribution against spectra and photometry
         (needs output/SED.out)

A step is skipped with a message when its input files are missing. The
parameters of the object and of the observations are read from config.toml.

Usage:
    python plot_mocassin.py
    python plot_mocassin.py --steps lines sed
    python plot_mocassin.py --model-dir /path/to/mocassin/run

Authors: A.L. Silva, based on scripts by H. Monteiro.
"""

import argparse
import tomllib
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')                    # figures are only written to files
import matplotlib.pyplot as plt
import aplpy
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.constants import L_sun
from astropy.io import fits
from astropy.table import Table, unique
from astropy.utils.exceptions import AstropyWarning
from extinction import apply, fitzpatrick99
from matplotlib.colors import LogNorm
from scipy.integrate import trapezoid
from scipy.signal import wiener

import mocassin_tools as mt

# The archive FITS headers contain non-standard keywords that astropy reports.
warnings.simplefilter('ignore', AstropyWarning)

PC_CM = u.pc.to(u.cm)
HALPHA, OIII = 6563.0, 5008.0            # model maps compared with the HST images
STEPS = ('maps', 'hst', 'lines', 'sed')
REQUIRED_FILES = {                       # MOCASSIN files needed by each step
    'maps': ['input/plot.in', 'output/grid0.out', 'output/grid1.out', 'output/plot.out'],
    'lines': ['output/lineFlux.out'],
    'sed': ['input/input.in', 'output/SED.out'],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    """Read the TOML configuration, resolving paths relative to its folder."""
    path = Path(path).resolve()
    with open(path, 'rb') as f:
        cfg = tomllib.load(f)
    cfg['paths'] = {k: (path.parent / v).resolve() for k, v in cfg['paths'].items()}
    return cfg


def save_figure(fig: plt.Figure, path: Path, **kwargs) -> None:
    """Save a figure at 300 dpi and release its memory."""
    fig.savefig(path, dpi=300, **kwargs)
    plt.close(fig)
    print(f'  saved {path}')


def flux_at_earth(luminosity: float, distance_pc: float) -> float:
    """Flux (erg/s/cm2) received from an isotropic source of luminosity (erg/s)."""
    return luminosity / (4 * np.pi * (distance_pc * PC_CM)**2)


def linemap_path(mapdir: Path, wavelength: float) -> Path:
    return Path(mapdir) / f'linemap_{wavelength:.0f}.fits'


# ---------------------------------------------------------------------------
# Step 'maps': physical conditions and emission-line maps
# ---------------------------------------------------------------------------

def load_model(model_dir: Path, angles: list[float]):
    """Grid and Te, Ne, N(H) cubes rotated to the chosen orientation."""
    grid = mt.read_grid(model_dir)
    te, ne, nh = (mt.cube_rot(c, *angles) for c in mt.read_physical_conditions(model_dir, grid.shape))
    print(f'  grid {grid.shape}, peak hydrogen density {nh.max():.0f} cm-3')
    return grid, te, ne, nh


def plot_physical_conditions(te: np.ndarray, ne: np.ndarray, nh: np.ndarray, figdir: Path) -> None:
    """Line-of-sight mean and central slice of N(H), Ne and Te."""
    panels = [(nh, 'H density (cm$^{-3}$)', 500), (ne, '$N_e$ (cm$^{-3}$)', 500),
              (te, '$T_e$ (K)', 8000)]                       # last item: log-scale minimum
    i_mid = nh.shape[0] // 2
    views = [('projected', lambda c: c.mean(axis=0), lambda vmin: None),
             ('slice', lambda c: c[i_mid], lambda vmin: LogNorm(vmin=vmin))]

    for name, view, norm in views:
        fig, axes = plt.subplots(1, 3, figsize=(11, 3))
        for ax, (cube, title, vmin) in zip(axes, panels):
            im = ax.imshow(view(cube), origin='upper', norm=norm(vmin))
            fig.colorbar(im, ax=ax).ax.tick_params(labelsize=12)
            ax.set_title(title, fontsize=15)
            ax.axis('off')
        fig.tight_layout()
        save_figure(fig, figdir / f'physical_conditions_{name}.png')


def project_line_maps(model_dir: Path, grid: mt.Grid, angles: list[float]):
    """Sum the emissivity cubes of plot.out along the line of sight (x axis)."""
    wavelengths, cubes = mt.read_line_emissivities(model_dir, grid.shape)
    maps = [np.nansum(mt.cube_rot(cube, *angles), axis=0) for cube in cubes]
    print(f'  {len(maps)} line maps projected')
    return wavelengths, maps


def write_fits_maps(wavelengths, maps, grid: mt.Grid, obj: dict, mapdir: Path) -> None:
    """Save each map as a FITS image with a tangent-plane WCS.

    The pixel scale is the cell size seen at the adopted distance, computed
    separately for the rows (y axis) and the columns (z axis) of the map.
    """
    def arcsec(length_cm):
        return np.degrees(np.arctan(length_cm / (obj['distance_pc'] * PC_CM))) * 3600

    _, dy, dz = grid.cell_size
    for lam, image in zip(wavelengths, maps):
        hdu = fits.PrimaryHDU(np.flip(image, axis=0) * 1.e36)
        h = hdu.header
        h['LAMBDA'] = (str(lam), 'line wavelength (Angstrom)')
        h['CTYPE1'], h['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
        h['CUNIT1'], h['CUNIT2'] = 'deg', 'deg'
        h['CDELT1'] = -arcsec(dz) / 3600
        h['CDELT2'] = arcsec(dy) / 3600
        h['CRVAL1'], h['CRVAL2'] = obj['ra_deg'], obj['dec_deg']
        h['CRPIX1'] = (image.shape[1] + 1) / 2          # map centre = central star
        h['CRPIX2'] = (image.shape[0] + 1) / 2
        hdu.writeto(linemap_path(mapdir, lam), overwrite=True, output_verify='fix')
    print(f'  pixel scale {arcsec(dz):.4f}" x {arcsec(dy):.4f}"; FITS maps in {mapdir}')


def plot_line_maps(wavelengths, maps, linemaps: dict, figdir: Path) -> None:
    """2x3 panels of line maps normalised to their peak, in log and linear scale."""
    for scale in ('log', 'linear'):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for ax, lam, label in zip(axes.flat, linemaps['wavelengths'], linemaps['labels']):
            ax.axis('off')
            index = np.flatnonzero(wavelengths == lam)
            if index.size == 0:
                print(f'  warning: {lam} A is not listed in plot.in')
                continue
            image = maps[index[0]]
            image = (image + 1.0e-16) / image.max()
            if scale == 'log':
                ax.imshow(image, norm=LogNorm(vmin=1.e-6, vmax=0.99), origin='upper')
            else:
                ax.imshow(image, vmin=1.e-6, vmax=0.99, origin='upper')
            ax.set_title(label)
        fig.tight_layout()
        save_figure(fig, figdir / f'linemaps_{scale}.png')


def step_maps(cfg: dict, figdir: Path, mapdir: Path) -> None:
    model_dir = cfg['paths']['model_dir']
    angles = cfg['model']['inclination_deg']
    grid, te, ne, nh = load_model(model_dir, angles)
    plot_physical_conditions(te, ne, nh, figdir)
    wavelengths, maps = project_line_maps(model_dir, grid, angles)
    write_fits_maps(wavelengths, maps, grid, cfg['object'], mapdir)
    plot_line_maps(wavelengths, maps, cfg['linemaps'], figdir)


# ---------------------------------------------------------------------------
# Step 'hst': model contours over the HST images
# ---------------------------------------------------------------------------

def image_hdu(path: Path) -> fits.ImageHDU:
    """First 2D image of a FITS file (the HST files keep it in extension 1)."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return fits.ImageHDU(hdu.data, hdu.header)
    raise ValueError(f'no 2D image in {path}')


def contour_overlay(obs_file: Path, model_file: Path, levels, vmin: float, vmax: float,
                    title: str, hst: dict, outfile: Path, figsize: tuple) -> None:
    """Observed image in inverted log grey scale with the model contours."""
    gc = aplpy.FITSFigure(image_hdu(obs_file), figsize=figsize)
    gc.show_grayscale(invert=True, stretch='log', vmin=vmin, vmax=vmax)
    gc.recenter(hst['center_ra_deg'], hst['center_dec_deg'],
                width=hst['width_arcsec'] / 3600, height=hst['height_arcsec'] / 3600)
    gc.show_contour(str(model_file), alpha=0.9, levels=levels)
    gc.set_title(title, fontsize=20)
    gc.axis_labels.set_font(size=16)
    gc.tick_labels.set_font(size=14)
    gc.savefig(str(outfile), dpi=300)
    gc.close()
    print(f'  saved {outfile}')


def side_by_side(obs_file: Path, model_file: Path, outfile: Path) -> None:
    """Observed image (left) and model map (right) on their own WCS."""
    fig = plt.figure(figsize=(13, 5))
    for data, box in ((image_hdu(obs_file), [0.05, 0.1, 0.4, 0.8]),
                      (str(model_file), [0.55, 0.1, 0.4, 0.8])):
        f = aplpy.FITSFigure(data, figure=fig, subplot=box)
        f.show_colorscale()
        f.axis_labels.set_font(size=14)
        f.tick_labels.set_font(size=14)
    save_figure(fig, outfile, bbox_inches='tight', pad_inches=0.2)


def step_hst(cfg: dict, figdir: Path, mapdir: Path) -> None:
    hst, obs_dir, name = cfg['hst'], cfg['paths']['obs_dir'], cfg['object']['name']
    ha_model, oiii_model = linemap_path(mapdir, HALPHA), linemap_path(mapdir, OIII)

    contour_overlay(obs_dir / hst['halpha_file'], ha_model, hst['halpha_levels'],
                    hst['halpha_vmin'], hst['halpha_vmax'],
                    rf'{name}: HST F656N H$\alpha$ and model contours', hst,
                    figdir / 'hst_halpha_contours.png', figsize=(10, 5))
    side_by_side(obs_dir / hst['halpha_file'], ha_model, figdir / 'hst_halpha_side_by_side.png')

    # [O III] contours at fixed fractions of the model peak
    levels = np.array(hst['oiii_levels_frac']) * np.nanmax(fits.getdata(oiii_model))
    contour_overlay(obs_dir / hst['oiii_file'], oiii_model, levels,
                    hst['oiii_vmin'], hst['oiii_vmax'],
                    f'{name}: HST F502N [O III] and model contours', hst,
                    figdir / 'hst_oiii_contours.png', figsize=(7, 5))


# ---------------------------------------------------------------------------
# Step 'lines': line intensities and plasma diagnostics
# ---------------------------------------------------------------------------

def step_lines(cfg: dict, outdir: Path) -> None:
    model_dir, obs_dir = cfg['paths']['model_dir'], cfg['paths']['obs_dir']
    lines_cfg, obj = cfg['lines'], cfg['object']

    hbeta = flux_at_earth(mt.read_hbeta_luminosity(model_dir) * 1e36, obj['distance_pc'])
    print(f'  model H-beta flux at {obj["distance_pc"]:.0f} pc: {hbeta:.2e} erg/cm2/s '
          f'(observed: {obj["hbeta_obs"]:.1e})')

    table, unmatched, not_measured = mt.compare_lines(
        obs_dir / lines_cfg['obs_file'], model_dir,
        tol=lines_cfg['tolerance_A'], blends=lines_cfg['blends'])
    diags = mt.line_diagnostics(table)

    columns = ['line', 'I_obs', 'error', 'dO/O', 'I_mod', 'kappa']
    print('\n' + table[columns].to_string(index=False, float_format=lambda v: f'{v:8.3f}'))
    print('\n' + diags.to_string(index=False, float_format=lambda v: f'{v:8.3f}'))
    for A, lam in not_measured:
        print(f'  note: {mt.line_label(A, lam)} has no measured intensity (left out)')
    for A, lam in unmatched:
        print(f'  note: {mt.line_label(A, lam)} has no model line within '
              f'{lines_cfg["tolerance_A"]} A (left out)')

    table.to_csv(outdir / 'line_comparison.csv', index=False)
    diags.to_csv(outdir / 'line_diagnostics.csv', index=False)
    (outdir / 'line_comparison.md').write_text(mt.to_markdown(table[columns]))
    (outdir / 'line_diagnostics.md').write_text(mt.to_markdown(diags))
    print(f'  tables written to {outdir}')


# ---------------------------------------------------------------------------
# Step 'sed': spectral energy distribution
# ---------------------------------------------------------------------------

def central_source_sed(model_dir: Path, params: dict, distance_pc: float, scale: float):
    """Spectrum of the ionizing source at Earth (micron, Jy).

    The stellar atmosphere given by ``contShape`` (path relative to the
    MOCASSIN run directory) is normalised to the luminosity ``LStar``.
    """
    lum = float(params['LStar'][0]) * 1e36                  # erg/s
    atmosphere = Path(model_dir) / params['contShape'][0]
    print(f'  central source: Teff = {float(params["TStellar"][0]):.0f} K, '
          f'L = {lum / L_sun.cgs.value:.0f} Lsun ({atmosphere.name})')

    wave_A, flux = np.genfromtxt(atmosphere, unpack=True)
    f_lambda = flux / np.abs(trapezoid(flux, wave_A)) * flux_at_earth(lum, distance_pc)
    f_nu = (f_lambda * u.erg / u.s / u.cm**2 / u.AA).to(
        u.Jy, equivalencies=u.spectral_density(wave_A * u.AA))
    return (wave_A * u.AA).to(u.micron).value, scale * f_nu.value


def vizier_photometry(vizier: dict, obs_dir: Path, outdir: Path) -> Table:
    """Photometry from the VizieR SED service, restricted to the selected catalogues.

    The query result is cached in obs_data/; it is downloaded only if the
    cache file is missing.
    """
    cache = obs_dir / vizier['cache_file']
    if cache.exists():
        tab = Table.read(cache)
    else:
        url = (f"https://vizier.cds.unistra.fr/viz-bin/sed?-c={vizier['target']}"
               f"&-c.rs={vizier['radius_arcsec']}")
        print(f'  downloading photometry from {url}')
        tab = Table.read(url)
        tab.write(cache)

    keep = [str(cat) in vizier['catalogs'] and str(band) not in vizier['exclude_filters']
            for cat, band in zip(tab['_tabname'], tab['sed_filter'])]
    tab = tab[np.array(keep)]
    tab['wavelength_um'] = tab['sed_freq'].to(u.um, equivalencies=u.spectral())
    tab.sort('wavelength_um')
    tab = unique(tab, keys='wavelength_um')                 # drop repeated measurements
    tab.to_pandas().to_csv(outdir / 'vizier_photometry.csv', index=False)
    print(f'  {len(tab)} photometric points kept')
    return tab


def read_spitzer(path: Path) -> pd.DataFrame:
    """Spitzer/IRS spectrum from CASSIS: wavelength (micron), flux and error (Jy)."""
    return pd.read_csv(path, sep=r'\s+', header=None, usecols=[0, 1, 2],
                       names=['wavelength_um', 'flux_Jy', 'flux_err']).dropna()


def read_eso_spectrum(path: Path, rescale: float, wiener_size: int):
    """VLT/FORS2 1D spectrum (micron, Jy), smoothed and corrected for slit losses."""
    data = fits.getdata(path, ext=1)
    wave = (data['WAVE'][0] * u.AA).to(u.micron)
    flux = (data['FLUX'][0] * 1.0e-16 * u.erg / u.s / u.cm**2 / u.AA).to(
        u.Jy, equivalencies=u.spectral_density(wave))
    with np.errstate(divide='ignore', invalid='ignore'):  # flat stretches have zero variance
        smooth = wiener(flux.value, wiener_size)
    return wave.value, smooth * rescale


def step_sed(cfg: dict, figdir: Path, outdir: Path) -> None:
    model_dir, obs_dir = cfg['paths']['model_dir'], cfg['paths']['obs_dir']
    sed_cfg, dist = cfg['sed'], cfg['object']['distance_pc']

    # Model SED: wavelength (micron) and flux at 1 pc (Jy), averaged over all directions
    sed = np.genfromtxt(model_dir / 'output' / 'SED.out', skip_header=4, skip_footer=4)
    wave_um, model_flux = sed[:, 1], sed[:, 2]
    reddened = apply(fitzpatrick99((wave_um * u.micron).to(u.AA).value,
                                   sed_cfg['a_v'], sed_cfg['r_v']), model_flux)

    params = mt.read_input_parameters(model_dir)
    star_wave, star_flux = central_source_sed(model_dir, params, dist,
                                              sed_cfg['central_source_scale'])
    phot = vizier_photometry(sed_cfg['vizier'], obs_dir, outdir)
    phot = phot[phot['wavelength_um'] > sed_cfg['vizier']['min_wavelength_um']]
    eso_wave, eso_flux = read_eso_spectrum(obs_dir / sed_cfg['eso_spectrum'],
                                           sed_cfg['eso_rescale'], sed_cfg['eso_wiener_size'])
    lr = read_spitzer(obs_dir / sed_cfg['spitzer_lr'])
    hr = read_spitzer(obs_dir / sed_cfg['spitzer_hr'])

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(star_wave, star_flux, '--', color='k', zorder=0, label='Central source')
    ax.plot(wave_um, model_flux / dist**2, 'C0', lw=2, zorder=0, label='Model (all directions)')
    ax.errorbar(phot['wavelength_um'], phot['sed_flux'], yerr=phot['sed_eflux'], fmt='s',
                capsize=5, mec='k', ecolor='k', capthick=0.5, markeredgewidth=0.5, lw=0.5,
                zorder=5, color='C3', label='IR photometry (VizieR)')
    ax.plot(eso_wave, eso_flux, '-', color='C4', zorder=0, label='VLT/FORS2 spectrum')
    ax.plot(lr['wavelength_um'], lr['flux_Jy'], '-', color='black', label='Spitzer/IRS low res.')
    ax.plot(hr['wavelength_um'], hr['flux_Jy'], '-', color='red', alpha=0.5,
            label='Spitzer/IRS high res.')
    ax.plot(wave_um, reddened / dist**2, color='g', lw=2, zorder=0,
            label=f'Model reddened ($A_V$={sed_cfg["a_v"]}, $R_V$={sed_cfg["r_v"]})')

    ax.set(xscale='log', yscale='log', xlim=sed_cfg['xlim'], ylim=sed_cfg['ylim'])
    ax.set_title('Spectral Energy Distribution', fontsize=18)
    ax.set_xlabel(r'$\lambda$ ($\mu$m)', fontsize=16)
    ax.set_ylabel(r'$F_{\nu}$ (Jy)', fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, figdir / 'sed.png')


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def missing_inputs(step: str, cfg: dict, mapdir: Path) -> list[Path]:
    """Input files of ``step`` that do not exist."""
    if step == 'hst':
        files = [linemap_path(mapdir, HALPHA), linemap_path(mapdir, OIII)]
    else:
        files = [cfg['paths']['model_dir'] / f for f in REQUIRED_FILES[step]]
    return [f for f in files if not f.exists()]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Figures and tables for the MOCASSIN model of PN H 1-19.')
    parser.add_argument('--config', default=Path(__file__).with_name('config.toml'),
                        help='configuration file (default: config.toml next to this script)')
    parser.add_argument('--model-dir', help='MOCASSIN run directory (overrides the config)')
    parser.add_argument('--out-dir', help='output directory (overrides the config)')
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=list(STEPS),
                        help='steps to run (default: all)')
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.model_dir:
        cfg['paths']['model_dir'] = Path(args.model_dir).resolve()
    if args.out_dir:
        cfg['paths']['out_dir'] = Path(args.out_dir).resolve()

    outdir = cfg['paths']['out_dir']
    figdir, mapdir = outdir / 'figs', outdir / 'maps'
    figdir.mkdir(parents=True, exist_ok=True)
    mapdir.mkdir(parents=True, exist_ok=True)
    print(f'Model: {cfg["paths"]["model_dir"]}\nOutput: {outdir}')

    runners = {
        'maps': lambda: step_maps(cfg, figdir, mapdir),
        'hst': lambda: step_hst(cfg, figdir, mapdir),
        'lines': lambda: step_lines(cfg, outdir),
        'sed': lambda: step_sed(cfg, figdir, outdir),
    }
    for step in STEPS:                    # fixed order: 'hst' needs the maps
        if step not in args.steps:
            continue
        print(f'\n[{step}]')
        missing = missing_inputs(step, cfg, mapdir)
        if missing:
            print('  skipped, missing: ' + ', '.join(map(str, missing)))
            continue
        runners[step]()


if __name__ == '__main__':
    main()
