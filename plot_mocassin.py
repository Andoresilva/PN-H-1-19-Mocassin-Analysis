#!/usr/bin/env python3
"""
Figures and tables for the MOCASSIN 3D photoionization model of PN H 1-19.

Steps (all run by default; a step is skipped when its input files are missing):

  maps   physical conditions (projected and central slice), emission-line
         maps and FITS files with WCS. Needs output/grid0.out, grid1.out and
         plot.out, which are not versioned (run MOCASSIN to create them).
  hst    model contours over the HST H-alpha and [O III] images. Needs the
         FITS maps written by the 'maps' step.
  lines  observed vs. model line intensities and plasma diagnostics,
         with the kappa quality factor (output/lineFlux.out).
  sed    model spectral energy distribution against photometry and
         spectra (output/SED.out).

Usage
-----
    python plot_mocassin.py                      # all available steps
    python plot_mocassin.py --steps lines sed
    python plot_mocassin.py --model-dir /path/to/mocassin/run --show

Parameters of the object and of the observations are read from config.toml.

Authors: A.L. Silva, based on scripts by H. Monteiro.
"""

import argparse
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from astropy import units as u
from astropy.constants import L_sun
from astropy.io import fits
from astropy.modeling.models import BlackBody
from astropy.table import Table, unique
from astropy.utils.exceptions import AstropyWarning
from scipy.integrate import trapezoid
from scipy.signal import wiener

import mocassin_tools as mt

warnings.simplefilter('ignore', AstropyWarning)

PC_CM = u.pc.to(u.cm)
STEPS = ('maps', 'hst', 'lines', 'sed')
REQUIRED_FILES = {
    'maps': ['input/input.in', 'input/plot.in', 'output/grid0.out',
             'output/grid1.out', 'output/plot.out'],
    'lines': ['output/lineFlux.out'],
    'sed': ['input/input.in', 'output/SED.out'],
}
HALPHA, OIII = 6563.0, 5008.0
_SHOW = False


###############################################################################
# Configuration and small helpers
###############################################################################

def load_config(path):
    """Read the TOML configuration; paths are made relative to its folder."""
    path = Path(path).resolve()
    with open(path, 'rb') as f:
        cfg = tomllib.load(f)
    cfg['paths'] = {k: (path.parent / v).resolve() for k, v in cfg['paths'].items()}
    return cfg


def save(fig, path, **kwargs):
    fig.savefig(path, dpi=300, **kwargs)
    print(f'  saved {path}')
    if not _SHOW:
        plt.close(fig)


def flux_at_earth(luminosity, distance_pc):
    """Flux (erg/s/cm2) received from a source of luminosity (erg/s)."""
    return luminosity / (4 * np.pi * (distance_pc * PC_CM)**2)


def linemap_path(mapdir, wavelength):
    return Path(mapdir) / f'linemap_{wavelength:.0f}.fits'


###############################################################################
# Step 'maps': physical conditions and emission-line maps
###############################################################################

def load_model_cubes(model_dir, angles):
    """Read grid, Te, Ne and N(H), mirroring symmetricXYZ runs and rotating."""
    params = mt.read_input_parameters(model_dir)
    symmetric = 'symmetricXYZ' in params
    grid = mt.read_grid(model_dir)
    te, ne, nh = mt.read_physical_conditions(model_dir, grid.shape)

    def orient(cube):
        if symmetric:
            cube = mt.make_cube(cube)
        return mt.cube_rot(cube, *angles)

    print(f'  grid {grid.shape}, outer radius {grid.r_out:.3e} cm'
          f'{" (symmetricXYZ)" if symmetric else ""}')
    te, ne, nh = (orient(c) for c in (te, ne, nh))
    print(f'  peak hydrogen density: {nh.max():.0f} cm-3')
    return grid, symmetric, te, ne, nh


def plot_physical_conditions(te, ne, nh, figdir):
    panels = [(nh, 'H density (cm$^{-3}$)', 500), (ne, '$N_e$ (cm$^{-3}$)', 500),
              (te, '$T_e$ (K)', 8000)]

    # Line-of-sight mean
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, (cube, title, _) in zip(axes, panels):
        im = ax.imshow(cube.mean(axis=0), origin='upper')
        fig.colorbar(im, ax=ax).ax.tick_params(labelsize=12)
        ax.set_title(title, fontsize=15)
        ax.axis('off')
    fig.tight_layout()
    save(fig, figdir / 'physical_conditions_projected.png')

    # Central slice perpendicular to the line of sight
    i = nh.shape[0] // 2
    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, (cube, title, vmin) in zip(axes, panels):
        im = ax.imshow(cube[i], origin='upper', norm=LogNorm(vmin=vmin))
        fig.colorbar(im, ax=ax).ax.tick_params(labelsize=12)
        ax.set_title(title, fontsize=15)
        ax.axis('off')
    fig.tight_layout()
    save(fig, figdir / 'physical_conditions_slice.png')


def project_line_maps(model_dir, grid, symmetric, angles):
    """Emissivity cubes from plot.out summed along the line of sight (x axis)."""
    wavelengths, cubes = mt.read_line_emissivities(model_dir, grid.shape)
    maps = []
    for cube in cubes:
        if symmetric:
            cube = mt.make_cube(mt.correct_symmetric_borders(cube))
        maps.append(np.nansum(mt.cube_rot(cube, *angles), axis=0))
    print(f'  {len(maps)} line maps projected')
    return wavelengths, maps


def write_fits_maps(wavelengths, maps, grid, cfg, mapdir):
    """Save each map as FITS with a tangent-plane WCS centred on the object.

    The pixel scale is the cell size of the grid seen at the adopted
    distance, computed separately for the y (rows) and z (columns) axes.
    """
    obj = cfg['object']
    _, dy, dz = grid.cell_size
    arcsec = lambda cm: np.degrees(np.arctan(cm / (obj['distance_pc'] * PC_CM))) * 3600
    for lam, image in zip(wavelengths, maps):
        hdu = fits.PrimaryHDU(np.flip(image, axis=0) * 1.e36)
        h = hdu.header
        h['LAMBDA'] = (str(lam), 'line wavelength (Angstrom)')
        h['CTYPE1'], h['CTYPE2'] = 'RA---TAN', 'DEC--TAN'
        h['CUNIT1'], h['CUNIT2'] = 'deg', 'deg'
        h['CDELT1'] = -(arcsec(dz) * u.arcsec).to(u.deg).value
        h['CDELT2'] = (arcsec(dy) * u.arcsec).to(u.deg).value
        h['CRVAL1'], h['CRVAL2'] = obj['ra_deg'], obj['dec_deg']
        h['CRPIX1'] = (image.shape[1] + 1) / 2
        h['CRPIX2'] = (image.shape[0] + 1) / 2
        hdu.writeto(linemap_path(mapdir, lam), overwrite=True, output_verify='fix')
    print(f'  pixel scale {arcsec(dz):.4f}" x {arcsec(dy):.4f}" (z x y); '
          f'FITS maps written to {mapdir}')


def plot_line_maps(wavelengths, maps, cfg, figdir):
    """2x3 panels of normalised line maps, in logarithmic and linear scale."""
    selection = list(zip(cfg['linemaps']['wavelengths'], cfg['linemaps']['labels']))
    for scale in ('log', 'linear'):
        fig, axes = plt.subplots(2, 3, figsize=(10, 6))
        for ax, (lam, label) in zip(axes.flat, selection):
            ax.axis('off')
            index = np.flatnonzero(wavelengths == lam)
            if index.size == 0:
                print(f'  warning: {lam} A is not in plot.in')
                continue
            image = maps[index[0]]
            image = (image + 1.0e-16) / image.max()
            if scale == 'log':
                ax.imshow(image, norm=LogNorm(vmin=1.e-6, vmax=0.99), origin='upper')
            else:
                ax.imshow(image, vmin=1.e-6, vmax=0.99, origin='upper')
            ax.set_title(label)
        fig.tight_layout()
        save(fig, figdir / f'linemaps_{scale}.png')


def step_maps(cfg, figdir, mapdir):
    model_dir = cfg['paths']['model_dir']
    angles = cfg['model']['inclination_deg']
    grid, symmetric, te, ne, nh = load_model_cubes(model_dir, angles)
    plot_physical_conditions(te, ne, nh, figdir)
    wavelengths, maps = project_line_maps(model_dir, grid, symmetric, angles)
    write_fits_maps(wavelengths, maps, grid, cfg, mapdir)
    plot_line_maps(wavelengths, maps, cfg, figdir)


###############################################################################
# Step 'hst': model contours over HST images
###############################################################################

def image_hdu(path):
    """First HDU of a FITS file that contains a 2D image."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return fits.ImageHDU(hdu.data, hdu.header)
    raise ValueError(f'no 2D image in {path}')


def contour_overlay(obs_file, model_file, levels, vmin, vmax, title, cfg, outfile, figsize):
    import aplpy
    hst = cfg['hst']
    gc = aplpy.FITSFigure(image_hdu(obs_file), figsize=figsize)
    gc.show_grayscale(invert=True, stretch='log', vmin=vmin, vmax=vmax)
    gc.recenter(hst['center_ra_deg'], hst['center_dec_deg'],
                width=(hst['width_arcsec'] * u.arcsec).to(u.deg).value,
                height=(hst['height_arcsec'] * u.arcsec).to(u.deg).value)
    gc.show_contour(str(model_file), alpha=0.9, levels=levels)
    gc.set_title(title, fontsize=20)
    gc.axis_labels.set_font(size=16)
    gc.tick_labels.set_font(size=14)
    gc.savefig(str(outfile), dpi=300)
    print(f'  saved {outfile}')
    if not _SHOW:
        gc.close()


def side_by_side(obs_file, model_file, outfile):
    import aplpy
    fig = plt.figure(figsize=(13, 5))
    for data, box in ((image_hdu(obs_file), [0.05, 0.1, 0.4, 0.8]),
                      (str(model_file), [0.55, 0.1, 0.4, 0.8])):
        f = aplpy.FITSFigure(data, figure=fig, subplot=box)
        f.show_colorscale()
        f.axis_labels.set_font(size=14)
        f.tick_labels.set_font(size=14)
    save(fig, outfile, bbox_inches='tight', pad_inches=0.2)


def step_hst(cfg, figdir, mapdir):
    hst, obs_dir, name = cfg['hst'], cfg['paths']['obs_dir'], cfg['object']['name']
    ha_model, oiii_model = linemap_path(mapdir, HALPHA), linemap_path(mapdir, OIII)

    contour_overlay(obs_dir / hst['halpha_file'], ha_model, hst['halpha_levels'],
                    hst['halpha_vmin'], hst['halpha_vmax'],
                    rf'{name}: HST F656N H$\alpha$ and model contours', cfg,
                    figdir / 'hst_halpha_contours.png', figsize=(10, 5))
    side_by_side(obs_dir / hst['halpha_file'], ha_model,
                 figdir / 'hst_halpha_side_by_side.png')

    levels = np.array(hst['oiii_levels_frac']) * np.nanmax(fits.getdata(oiii_model))
    contour_overlay(obs_dir / hst['oiii_file'], oiii_model, levels,
                    hst['oiii_vmin'], hst['oiii_vmax'],
                    f'{name}: HST F502N [O III] and model contours', cfg,
                    figdir / 'hst_oiii_contours.png', figsize=(7, 5))


###############################################################################
# Step 'lines': line intensities and plasma diagnostics
###############################################################################

def step_lines(cfg, outdir):
    model_dir, obs_dir = cfg['paths']['model_dir'], cfg['paths']['obs_dir']
    lc, obj = cfg['lines'], cfg['object']

    hbeta = flux_at_earth(mt.read_hbeta_luminosity(model_dir) * 1e36, obj['distance_pc'])
    print(f'  model H-beta flux at {obj["distance_pc"]:.0f} pc: {hbeta:.2e} erg/cm2/s '
          f'(observed: {obj["hbeta_obs"]:.1e})')

    table, unmatched, not_measured = mt.compare_lines(
        obs_dir / lc['obs_file'], model_dir, tol=lc['tolerance_A'], blends=lc['blends'])
    diags = mt.line_diagnostics(table)

    columns = ['line', 'I_obs', 'error', 'dO/O', 'I_mod', 'kappa']
    print()
    print(table[columns].to_string(index=False, float_format=lambda v: f'{v:8.3f}'))
    print()
    print(diags.to_string(index=False, float_format=lambda v: f'{v:8.3f}'))
    for A, lam in not_measured:
        print(f'  note: {mt.line_label(A, lam)} has no measured intensity (left out)')
    for A, lam in unmatched:
        print(f'  note: {mt.line_label(A, lam)} has no model line within '
              f'{lc["tolerance_A"]} A (left out)')

    table.to_csv(outdir / 'line_comparison.csv', index=False)
    diags.to_csv(outdir / 'line_diagnostics.csv', index=False)
    (outdir / 'line_comparison.md').write_text(mt.to_markdown(table[columns]))
    (outdir / 'line_diagnostics.md').write_text(mt.to_markdown(diags))
    print(f'  tables written to {outdir}')


###############################################################################
# Step 'sed': spectral energy distribution
###############################################################################

def central_source_sed(model_dir, params, distance_pc, scale, sed_wave_um):
    """Spectrum of the ionizing source at Earth, in Jy, scaled to L*.

    Uses the stellar atmosphere given by ``contShape`` (path relative to the
    MOCASSIN run directory) or a blackbody of temperature ``TStellar``.
    """
    lum = float(params['LStar'][0]) * 1e36          # erg/s
    teff = float(params['TStellar'][0])
    shape = params['contShape'][0]
    print(f'  central source: Teff = {teff:.0f} K, L = {lum / L_sun.cgs.value:.0f} Lsun ({shape})')

    if shape == 'blackbody':
        wave = sed_wave_um * u.micron
        flux = BlackBody(teff * u.K)(wave).to(
            u.erg / u.s / u.cm**2 / u.AA / u.sr, equivalencies=u.spectral_density(wave)).value
        wave_A = wave.to(u.AA).value
    else:
        atmosphere = np.genfromtxt(Path(model_dir) / shape)
        wave_A, flux = atmosphere[:, 0], atmosphere[:, 1]

    f_lambda = flux / np.abs(trapezoid(flux, wave_A)) * flux_at_earth(lum, distance_pc)
    f_nu = (f_lambda * u.erg / u.s / u.cm**2 / u.AA).to(
        u.Jy, equivalencies=u.spectral_density(wave_A * u.AA))
    return (wave_A * u.AA).to(u.micron).value, scale * f_nu.value


def vizier_photometry(cfg, outdir):
    """Photometry from the VizieR SED service, filtered as in the dissertation."""
    vz = cfg['sed']['vizier']
    cache = cfg['paths']['obs_dir'] / vz['cache_file']
    if cache.exists():
        tab = Table.read(cache)
    else:
        url = (f"https://vizier.cds.unistra.fr/viz-bin/sed?-c={vz['target']}"
               f"&-c.rs={vz['radius_arcsec']}")
        print(f'  downloading photometry from {url}')
        tab = Table.read(url)
        tab.write(cache)

    keep = np.array([str(t) in vz['catalogs'] and str(f) not in vz['exclude_filters']
                     for t, f in zip(tab['_tabname'], tab['sed_filter'])])
    tab = tab[keep]
    tab['wavelength_um'] = tab['sed_freq'].to(u.um, equivalencies=u.spectral())
    tab.sort('wavelength_um')
    tab = unique(tab, keys='wavelength_um')
    tab.to_pandas().to_csv(outdir / 'vizier_photometry.csv', index=False)
    print(f'  {len(tab)} photometric points kept')
    return tab


def read_spitzer(path):
    return pd.read_csv(path, sep=r'\s+', header=None, usecols=[0, 1, 2],
                       names=['wavelength_um', 'flux_Jy', 'flux_err']).dropna()


def read_eso_spectrum(path, rescale, wiener_size):
    """VLT/FORS2 1D spectrum in Jy, smoothed and corrected for slit losses."""
    data = fits.getdata(path, ext=1)
    wave = (data['WAVE'][0] * u.AA).to(u.micron)
    flux = (data['FLUX'][0] * 1.0e-16 * u.erg / u.s / u.cm**2 / u.AA).to(
        u.Jy, equivalencies=u.spectral_density(wave))
    with np.errstate(divide='ignore', invalid='ignore'):   # flat stretches have zero variance
        smooth = wiener(flux.value, wiener_size)
    return wave.value, smooth * rescale


def step_sed(cfg, figdir, outdir):
    from extinction import apply, fitzpatrick99

    model_dir, obs_dir = cfg['paths']['model_dir'], cfg['paths']['obs_dir']
    sc, dist = cfg['sed'], cfg['object']['distance_pc']

    sed = np.genfromtxt(model_dir / 'output' / 'SED.out', skip_header=4, skip_footer=4)
    wave_um, model_flux = sed[:, 1], sed[:, 2]         # model flux at 1 pc (Jy)
    reddened = apply(fitzpatrick99((wave_um * u.micron).to(u.AA).value, sc['a_v'], sc['r_v']),
                     model_flux)

    params = mt.read_input_parameters(model_dir)
    star_wave, star_flux = central_source_sed(model_dir, params, dist,
                                              sc['central_source_scale'], wave_um)
    phot = vizier_photometry(cfg, outdir)
    phot = phot[phot['wavelength_um'] > cfg['sed']['vizier']['min_wavelength_um']]
    eso_wave, eso_flux = read_eso_spectrum(obs_dir / sc['eso_spectrum'],
                                           sc['eso_rescale'], sc['eso_wiener_size'])
    lr, hr = read_spitzer(obs_dir / sc['spitzer_lr']), read_spitzer(obs_dir / sc['spitzer_hr'])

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
            label=f'Model reddened ($A_V$={sc["a_v"]}, $R_V$={sc["r_v"]})')

    ax.set(xscale='log', yscale='log', xlim=sc['xlim'], ylim=sc['ylim'])
    ax.set_title('Spectral Energy Distribution', fontsize=18)
    ax.set_xlabel(r'$\lambda$ ($\mu$m)', fontsize=16)
    ax.set_ylabel(r'$F_{\nu}$ (Jy)', fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=14)
    ax.legend()
    fig.tight_layout()
    save(fig, figdir / 'sed.png')


###############################################################################
# Command line
###############################################################################

def missing_inputs(step, cfg, mapdir):
    if step == 'hst':
        files = [linemap_path(mapdir, HALPHA), linemap_path(mapdir, OIII)]
    else:
        files = [cfg['paths']['model_dir'] / f for f in REQUIRED_FILES[step]]
    return [f for f in files if not Path(f).exists()]


def main(argv=None):
    global _SHOW
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', default=Path(__file__).with_name('config.toml'),
                        help='configuration file (default: config.toml next to this script)')
    parser.add_argument('--model-dir', help='MOCASSIN run directory (overrides the config)')
    parser.add_argument('--out-dir', help='output directory (overrides the config)')
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=list(STEPS),
                        help='steps to run (default: all)')
    parser.add_argument('--show', action='store_true', help='show the figures at the end')
    args = parser.parse_args(argv)

    _SHOW = args.show
    if not _SHOW:
        matplotlib.use('Agg')

    cfg = load_config(args.config)
    for key in ('model_dir', 'out_dir'):
        if getattr(args, key):
            cfg['paths'][key] = Path(getattr(args, key)).resolve()

    outdir = cfg['paths']['out_dir']
    figdir, mapdir = outdir / 'figs', outdir / 'maps'
    for d in (figdir, mapdir):
        d.mkdir(parents=True, exist_ok=True)
    print(f'Model: {cfg["paths"]["model_dir"]}\nOutput: {outdir}')

    for step in STEPS:
        if step not in args.steps:
            continue
        print(f'\n[{step}]')
        missing = missing_inputs(step, cfg, mapdir)
        if missing:
            print('  skipped, missing: ' + ', '.join(str(m) for m in missing))
            continue
        if step == 'maps':
            step_maps(cfg, figdir, mapdir)
        elif step == 'hst':
            step_hst(cfg, figdir, mapdir)
        elif step == 'lines':
            step_lines(cfg, outdir)
        elif step == 'sed':
            step_sed(cfg, figdir, outdir)

    if _SHOW:
        plt.show()


if __name__ == '__main__':
    main()
