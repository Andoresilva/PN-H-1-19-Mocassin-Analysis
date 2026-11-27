"""
Readers for MOCASSIN input/output files and tools to compare model and
observed emission-line intensities.

The original routines were written by H. Monteiro (2023) and were adapted
and extended by A.L. Silva for the 3D photoionization model of PN H 1-19.

All paths refer to a MOCASSIN run directory, i.e. a folder that contains
``input/`` (input.in, plot.in, ...) and ``output/`` (grid*.out, lineFlux.out,
SED.out, plot.out, ...).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.recfunctions import unstructured_to_structured
from scipy.ndimage import rotate


###############################################################################
# Input parameters
###############################################################################

def read_input_parameters(model_dir):
    """Read ``input/input.in`` into a dict ``{keyword: [values, ...]}``.

    Values are kept as strings; quotes around file names are removed.
    """
    params = {}
    with open(Path(model_dir) / 'input' / 'input.in') as f:
        for line in f:
            tokens = line.split()
            if tokens:
                params[tokens[0]] = [t.strip('\'"') for t in tokens[1:]]
    return params


###############################################################################
# Grid structure and physical conditions
###############################################################################

@dataclass
class Grid:
    """Cartesian grid of a MOCASSIN run (coordinates in cm)."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    r_out: float
    converged: np.ndarray

    @property
    def shape(self):
        return (self.x.size, self.y.size, self.z.size)

    @property
    def cell_size(self):
        """Mean cell size (cm) along x, y and z."""
        return tuple(np.diff(c).mean() for c in (self.x, self.y, self.z))


def read_grid(model_dir):
    """Read ``output/grid0.out``: cell coordinates and convergence flags."""
    with open(Path(model_dir) / 'output' / 'grid0.out') as f:
        lines = f.readlines()

    header = lines[1].split()
    nx, ny, nz = (int(v) for v in header[:3])
    r_out = float(header[5])

    x = np.array(lines[2:2 + nx], dtype=float)
    y = np.array(lines[2 + nx:2 + nx + ny], dtype=float)
    z = np.array(lines[2 + nx + ny:2 + nx + ny + nz], dtype=float)

    flags = np.array([l.split() for l in lines[2 + nx + ny + nz:]], dtype=int)
    converged = flags[:, 1].reshape(nx, ny, nz)

    if nx == ny == nz or r_out == 0:
        r_out = np.abs(z).max()

    return Grid(x, y, z, r_out, converged)


def read_physical_conditions(model_dir, shape):
    """Read ``output/grid1.out``.

    Returns
    -------
    te, ne, nh : ndarray
        Electron temperature (K), electron density (cm^-3) and hydrogen
        density (cm^-3) cubes with the given ``shape``.
    """
    grid1 = np.loadtxt(Path(model_dir) / 'output' / 'grid1.out')
    return tuple(grid1[:, i].reshape(shape) for i in range(3))


def read_line_emissivities(model_dir, shape):
    """Read the line emissivity cubes requested in ``input/plot.in``.

    Returns
    -------
    wavelengths : ndarray
        Wavelengths (Angstrom) listed in ``plot.in``.
    cubes : ndarray
        Emissivity cubes, shape ``(n_lines, nx, ny, nz)``, in MOCASSIN units
        (1e36 erg/s per cell).
    """
    model_dir = Path(model_dir)
    wavelengths = np.atleast_1d(np.loadtxt(model_dir / 'input' / 'plot.in',
                                           skiprows=1, usecols=2))
    emiss = np.loadtxt(model_dir / 'output' / 'plot.out')
    # column 0 is the cell index; one column per plot.in line follows
    n = len(wavelengths)
    cubes = emiss[:, 1:1 + n].T.reshape(n, *shape)
    return wavelengths, cubes


###############################################################################
# Geometry helpers
###############################################################################

def make_cube(octant):
    """Build the full cube from the octant computed with ``symmetricXYZ``."""
    nx, ny, nz = octant.shape
    full = np.zeros((2 * nx, 2 * ny, 2 * nz))
    full[:nx, :ny, :nz] = np.flip(octant, (0, 1, 2))
    full[nx:, :ny, :nz] = np.flip(octant, (1, 2))
    full[nx:, ny:, :nz] = np.flip(octant, 2)
    full[:nx, ny:, :nz] = np.flip(octant, (0, 2))
    full[:nx, :ny, nz:] = np.flip(octant, (0, 1))
    full[nx:, :ny, nz:] = np.flip(octant, 1)
    full[nx:, ny:, nz:] = octant
    full[:nx, ny:, nz:] = np.flip(octant, 0)
    return full


def correct_symmetric_borders(octant):
    """Double the emissivity of the border cells of a ``symmetricXYZ`` octant.

    Border cells are shared with the mirrored octants, so half of their
    photons escape through the symmetry planes.
    """
    cube = octant.copy()
    for axis in range(3):
        for index in (0, -1):
            sl = [slice(None)] * 3
            sl[axis] = index
            cube[tuple(sl)] *= 2
    return cube


def cube_rot(data, xangle, yangle, zangle):
    """Rotate a cube around z, then y, then x (angles in degrees).

    Uses ``scipy.ndimage.rotate`` with cubic splines and ``prefilter=False``,
    which also applies a mild smoothing even for zero angles. The rotation
    is done in index space, so it assumes cubic cells.
    """
    cube = rotate(data, zangle, axes=(0, 1), prefilter=False)
    cube = rotate(cube, yangle, axes=(1, 2), prefilter=False)
    return rotate(cube, xangle, axes=(0, 2), prefilter=False)


###############################################################################
# Integrated line intensities (output/lineFlux.out)
###############################################################################

def read_line_file(model_dir):
    """Return the non-empty lines of ``output/lineFlux.out`` split on spaces."""
    with open(Path(model_dir) / 'output' / 'lineFlux.out') as f:
        return [line.split() for line in f if line.split()]


def read_hbeta_luminosity(model_dir):
    """Total H-beta luminosity of the model, in units of 1e36 erg/s."""
    return float(read_line_file(model_dir)[2][3])


def _first(rows, condition):
    return next(i for i, row in enumerate(rows) if condition(row))


def _read_HI_lines(rows):
    start = _first(rows, lambda v: v[0] == '1' and v[2] == '3' and v[3] == '2')
    end = _first(rows, lambda v: v[0] == '1' and v[2] == '30' and v[3] == '8')
    return np.array(rows[start:end + 1]).astype(float)[:, [0, 1, 6, 4]]


def _read_HeI_lines(rows):
    start = _first(rows, lambda v: v[0] == '2' and v[1] == '2' and v[2] == '1')
    end = _first(rows, lambda v: v[0] == '2' and v[1] == '2' and v[2] == '34')
    return np.array(rows[start:end + 1]).astype(float)[:, [0, 1, 3, 4]]


def _read_HeII_lines(rows):
    start = _first(rows, lambda v: v[0:4] == ['2', '3', '3', '2'])
    end = _first(rows, lambda v: v[0:4] == ['2', '3', '30', '16'])
    return np.array(rows[start:end + 1]).astype(float)[:, [0, 1, 6, 4]]


def _read_heavy_ion_lines(rows):
    start = _first(rows, lambda v: 'Heavy' in v) + 1
    end = _first(rows, lambda v: 'Component:' in v or 'Recombination' in v) - 1
    return np.array(rows[start:end]).astype(float)[:, [0, 1, 4, 5]]


def read_model_lines(model_dir):
    """All model line intensities (relative to H-beta = 1).

    Returns a structured array with fields ``A`` (atomic number),
    ``lowerLevel``, ``lambda`` (Angstrom) and ``intensity``.
    """
    rows = read_line_file(model_dir)
    lines = np.concatenate([_read_HI_lines(rows), _read_HeI_lines(rows),
                            _read_HeII_lines(rows), _read_heavy_ion_lines(rows)])
    dt = np.dtype([('A', '<i8'), ('lowerLevel', '<i8'),
                   ('lambda', '<f8'), ('intensity', '<f8')])
    return unstructured_to_structured(lines, dtype=dt)


###############################################################################
# Observed lines and model/observation comparison
###############################################################################

def read_obs_lines(path):
    """Read an observed line list.

    The file has a header ``A lambda intensity error deltaO``: atomic number,
    wavelength (Angstrom), intensity relative to H-beta = 1, its error and
    the tolerance used in the kappa quality factor (``nan`` = not measured).
    """
    return np.genfromtxt(path, names=True, comments='#', dtype=None)


def match_lines(obs_data, mod_data, tol=3.0, blends=()):
    """Cross-match observed and model lines.

    Each observed line is paired with the model line that minimises
    ``|lambda_obs - lambda_mod| + |A_obs - A_mod|``; the pair is kept when
    this distance is below ``tol``. For wavelengths listed in ``blends`` the
    model intensity is the sum of all model lines within ``tol`` Angstrom.

    Returns
    -------
    matched : structured ndarray
        Fields ``lambda, rest, I_obs, I_obs_er, I_obs_dO, I_mod``.
    unmatched : list of (A, lambda)
        Observed lines with no model counterpart within ``tol``.
    """
    matched, unmatched = [], []
    for i, lam in enumerate(obs_data['lambda']):
        dist = np.abs(lam - mod_data['lambda']) + np.abs(obs_data['A'][i] - mod_data['A'])
        ind = np.argmin(dist)
        if dist[ind] >= tol:
            unmatched.append((int(obs_data['A'][i]), float(lam)))
            continue
        if lam in blends:
            near = np.abs(lam - mod_data['lambda']) < tol
            rest, i_mod = np.mean(mod_data['lambda'][near]), np.sum(mod_data['intensity'][near])
        else:
            rest, i_mod = mod_data['lambda'][ind], mod_data['intensity'][ind]
        matched.append([lam, rest, obs_data['intensity'][i], obs_data['error'][i],
                        obs_data['deltaO'][i], i_mod])

    dt = np.dtype([('lambda', '<f8'), ('rest', '<f8'), ('I_obs', '<f8'),
                   ('I_obs_er', '<f8'), ('I_obs_dO', '<f8'), ('I_mod', '<f8')])
    return unstructured_to_structured(np.array(matched), dtype=dt), unmatched


def kappa(o_mod, o_obs, dO_over_O):
    """Quality factor of Morisset & Georgiev (2009), as in Monteiro et al. (2025).

    kappa = (log O_mod - log O_obs) / tau,  with  tau = log(1 + dO/O).
    """
    return (np.log10(o_mod) - np.log10(o_obs)) / np.log10(1 + dO_over_O)


ELEMENTS = {1: 'H', 2: 'He', 6: 'C', 7: 'N', 8: 'O', 10: 'Ne', 12: 'Mg',
            14: 'Si', 16: 'S', 17: 'Cl', 18: 'Ar', 26: 'Fe'}

# Ion labels for the lines used in this project, keyed by (A, wavelength).
ION_LABELS = {
    (1, 4102): 'Hδ', (1, 4341): 'Hγ', (1, 4861): 'Hβ', (1, 6563): 'Hα',
    (2, 4471): 'He I', (2, 5877): 'He I', (2, 6678): 'He I', (2, 4686): 'He II',
    (7, 5755): '[N II]', (7, 6548): '[N II]', (7, 6584): '[N II]',
    (8, 4364): '[O III]', (8, 4959): '[O III]', (8, 5008): '[O III]',
    (8, 6300): '[O I]', (8, 7321): '[O II]', (8, 7330): '[O II]',
    (10, 3869): '[Ne III]', (10, 128155): '[Ne II]',
    (16, 6312): '[S III]', (16, 6717): '[S II]', (16, 6731): '[S II]',
    (16, 9535): '[S III]', (16, 105108): '[S IV]',
    (17, 5518): '[Cl III]', (17, 5538): '[Cl III]',
    (18, 4741): '[Ar IV]', (18, 7136): '[Ar III]', (18, 7751): '[Ar III]',
    (18, 69852): '[Ar II]', (18, 89911): '[Ar III]',
}


def line_label(A, lam):
    """Human-readable label such as ``[O III] 5008`` or ``[S IV] 10.51 um``."""
    ion = ION_LABELS.get((int(A), int(round(lam))), ELEMENTS.get(int(A), f'Z={A}'))
    wave = f'{lam / 1e4:.2f} µm' if lam >= 1e4 else f'{lam:.0f}'
    return f'{ion} {wave}'


def compare_lines(obs_file, model_dir, tol=3.0, blends=()):
    """Compare observed and model line intensities.

    Returns
    -------
    table : pandas.DataFrame
        One row per observed line with a model counterpart and a measured
        intensity: ``line, lambda_obs, lambda_mod, I_obs, error, dO/O,
        I_mod, kappa``. The tolerance column of the input file (``deltaO``)
        is divided by ``I_obs`` to give ``dO/O``.
    unmatched : list of (A, lambda)
        Observed lines without a model counterpart within ``tol``.
    not_measured : list of (A, lambda)
        Observed lines with ``nan`` intensity (left out of the table).
    """
    obs = read_obs_lines(obs_file)
    model = read_model_lines(model_dir)
    matched, unmatched = match_lines(obs, model, tol=tol, blends=blends)

    A = {float(l): int(a) for a, l in zip(obs['A'], obs['lambda'])}
    table = pd.DataFrame({
        'line': [line_label(A[l], l) for l in matched['lambda']],
        'lambda_obs': matched['lambda'],
        'lambda_mod': matched['rest'],
        'I_obs': matched['I_obs'],
        'error': matched['I_obs_er'],
        'dO/O': matched['I_obs_dO'] / matched['I_obs'],
        'I_mod': matched['I_mod'],
    })
    table['kappa'] = kappa(table['I_mod'], table['I_obs'], table['dO/O'])

    measured = np.isfinite(table['I_obs'])
    not_measured = [(A[l], l) for l in table.loc[~measured, 'lambda_obs']]
    return table[measured].reset_index(drop=True), unmatched, not_measured


# Plasma diagnostics: (label, numerator terms, denominator terms), each term
# being (wavelength in Angstrom, multiplicative factor). The factors convert a
# single line into the sum of the doublet using the theoretical line ratios.
DIAGNOSTICS = [
    ('[S II] 6731/6717', [(6731, 1.0)], [(6717, 1.0)]),
    ('[Cl III] 5538/5518', [(5538, 1.0)], [(5518, 1.0)]),
    ('[O III] (4959+5007)/4363', [(5007, 4 / 3)], [(4363, 1.0)]),
    ('[N II] (6548+6584)/5755', [(6584, 4 / 3)], [(5755, 1.0)]),
    ('[S III] (9069+9531)/6312', [(9069, 3.48)], [(6312, 1.0)]),
    ('[S III] (9069+9531)/6312', [(9531, 1 + 1 / 2.48)], [(6312, 1.0)]),
]


def line_diagnostics(table, search_tol=4.0):
    """Observed and model plasma-diagnostic line ratios.

    Ratios whose lines are missing from ``table`` are skipped. The tolerance
    of each ratio is taken as three times its propagated observational error,
    and the quality factor is computed with :func:`kappa`.
    """
    def find(lam):
        d = np.abs(table['lambda_obs'] - lam)
        return table.loc[d.idxmin()] if d.min() <= search_tol else None

    rows, done = [], set()
    for label, num, den in DIAGNOSTICS:
        if label in done:
            continue
        terms = [(find(lam), fac) for lam, fac in num + den]
        if any(row is None for row, _ in terms):
            continue
        n_num = len(num)
        obs = (sum(f * r['I_obs'] for r, f in terms[:n_num])
               / sum(f * r['I_obs'] for r, f in terms[n_num:]))
        mod = (sum(f * r['I_mod'] for r, f in terms[:n_num])
               / sum(f * r['I_mod'] for r, f in terms[n_num:]))
        err = obs * np.sqrt(sum((r['error'] / r['I_obs'])**2 for r, _ in terms))
        dO_over_O = 3 * err / obs
        rows.append([label, obs, err, dO_over_O, mod, kappa(mod, obs, dO_over_O)])
        done.add(label)

    return pd.DataFrame(rows, columns=['ratio', 'obs', 'error', 'dO/O', 'model', 'kappa'])


###############################################################################
# Output helpers
###############################################################################

def to_markdown(df, floatfmt='.3f'):
    """Minimal Markdown table writer (avoids an extra dependency)."""
    def fmt(v):
        return f'{v:{floatfmt}}' if isinstance(v, (float, np.floating)) else str(v)
    lines = ['| ' + ' | '.join(df.columns) + ' |',
             '|' + '|'.join('---:' if pd.api.types.is_numeric_dtype(df[c]) else ':---'
                            for c in df.columns) + '|']
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines) + '\n'
