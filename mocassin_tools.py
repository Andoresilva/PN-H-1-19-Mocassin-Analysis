"""
Readers for MOCASSIN files and comparison of model and observed line intensities.

All functions take ``model_dir``, a MOCASSIN run directory containing
``input/`` (input.in, plot.in) and ``output/`` (grid0.out, grid1.out,
plot.out, lineFlux.out, SED.out).

Original routines by H. Monteiro; adapted and extended by A.L. Silva for the
3D photoionization model of PN H 1-19.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.recfunctions import unstructured_to_structured
from scipy.ndimage import rotate


# ---------------------------------------------------------------------------
# Input parameters and grid
# ---------------------------------------------------------------------------

def read_input_parameters(model_dir: Path) -> dict[str, list[str]]:
    """Read ``input/input.in`` as ``{keyword: [values]}`` (quotes removed)."""
    params = {}
    with open(Path(model_dir) / 'input' / 'input.in') as f:
        for line in f:
            tokens = line.split()
            if tokens:
                params[tokens[0]] = [t.strip('\'"') for t in tokens[1:]]
    return params


@dataclass
class Grid:
    """Cell-centre coordinates (cm) of the Cartesian MOCASSIN grid."""
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.x.size, self.y.size, self.z.size)

    @property
    def cell_size(self) -> tuple[float, float, float]:
        """Mean cell size (cm) along x, y and z."""
        return tuple(float(np.diff(c).mean()) for c in (self.x, self.y, self.z))


def read_grid(model_dir: Path) -> Grid:
    """Read the cell coordinates from ``output/grid0.out``.

    The second line holds the number of cells along x, y and z; the axis
    coordinates follow, one value per line.
    """
    with open(Path(model_dir) / 'output' / 'grid0.out') as f:
        lines = f.readlines()
    nx, ny, nz = (int(v) for v in lines[1].split()[:3])
    axes = np.array(lines[2:2 + nx + ny + nz], dtype=float)
    return Grid(axes[:nx], axes[nx:nx + ny], axes[nx + ny:])


def read_physical_conditions(model_dir: Path, shape: tuple) -> tuple[np.ndarray, ...]:
    """Electron temperature (K), electron density and hydrogen density (cm^-3)
    cubes from ``output/grid1.out``."""
    grid1 = np.loadtxt(Path(model_dir) / 'output' / 'grid1.out')
    return tuple(grid1[:, i].reshape(shape) for i in range(3))


def read_line_emissivities(model_dir: Path, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Emissivity cubes of the lines listed in ``input/plot.in``.

    Returns the wavelengths (Angstrom) and an array of shape
    ``(n_lines, nx, ny, nz)`` read from ``output/plot.out`` (written by
    mocassinPlot), in units of 1e36 erg/s.
    """
    model_dir = Path(model_dir)
    wavelengths = np.loadtxt(model_dir / 'input' / 'plot.in', skiprows=1, usecols=2)
    emiss = np.loadtxt(model_dir / 'output' / 'plot.out')
    # column 0 is the cell index, then one column per plot.in line
    n = len(wavelengths)
    return wavelengths, emiss[:, 1:1 + n].T.reshape(n, *shape)


def cube_rot(data: np.ndarray, xangle: float, yangle: float, zangle: float) -> np.ndarray:
    """Rotate a cube around z, then y, then x (angles in degrees).

    ``scipy.ndimage.rotate`` is used with cubic splines and
    ``prefilter=False``, which also smooths the cube slightly, even for zero
    angles. The rotation works in index space, i.e. it assumes cubic cells.
    """
    cube = rotate(data, zangle, axes=(0, 1), prefilter=False)
    cube = rotate(cube, yangle, axes=(1, 2), prefilter=False)
    return rotate(cube, xangle, axes=(0, 2), prefilter=False)


# ---------------------------------------------------------------------------
# Integrated line intensities (output/lineFlux.out)
# ---------------------------------------------------------------------------

def read_line_file(model_dir: Path) -> list[list[str]]:
    """Non-empty lines of ``output/lineFlux.out``, split on spaces."""
    with open(Path(model_dir) / 'output' / 'lineFlux.out') as f:
        return [line.split() for line in f if line.split()]


def read_hbeta_luminosity(model_dir: Path) -> float:
    """Total H-beta luminosity of the model, in units of 1e36 erg/s."""
    return float(read_line_file(model_dir)[2][3])


def _first(rows: list, condition) -> int:
    """Index of the first row satisfying ``condition``."""
    return next(i for i, row in enumerate(rows) if condition(row))


def _hi_lines(rows: list) -> np.ndarray:
    """H I recombination lines, from the 3->2 transition to 30->8."""
    start = _first(rows, lambda v: v[0] == '1' and v[2] == '3' and v[3] == '2')
    end = _first(rows, lambda v: v[0] == '1' and v[2] == '30' and v[3] == '8')
    return np.array(rows[start:end + 1]).astype(float)[:, [0, 1, 6, 4]]


def _hei_lines(rows: list) -> np.ndarray:
    """He I recombination lines."""
    start = _first(rows, lambda v: v[0] == '2' and v[1] == '2' and v[2] == '1')
    end = _first(rows, lambda v: v[0] == '2' and v[1] == '2' and v[2] == '34')
    return np.array(rows[start:end + 1]).astype(float)[:, [0, 1, 3, 4]]


def _heii_lines(rows: list) -> np.ndarray:
    """He II recombination lines."""
    start = _first(rows, lambda v: v[0:4] == ['2', '3', '3', '2'])
    end = _first(rows, lambda v: v[0:4] == ['2', '3', '30', '16'])
    return np.array(rows[start:end + 1]).astype(float)[:, [0, 1, 6, 4]]


def _heavy_ion_lines(rows: list) -> np.ndarray:
    """Collisionally excited lines of the heavy elements."""
    start = _first(rows, lambda v: 'Heavy' in v) + 1
    end = _first(rows, lambda v: 'Component:' in v or 'Recombination' in v) - 1
    return np.array(rows[start:end]).astype(float)[:, [0, 1, 4, 5]]


def read_model_lines(model_dir: Path) -> np.ndarray:
    """All model line intensities relative to H-beta = 1.

    Structured array with fields ``A`` (atomic number), ``lowerLevel``,
    ``lambda`` (Angstrom) and ``intensity``.
    """
    rows = read_line_file(model_dir)
    lines = np.concatenate([_hi_lines(rows), _hei_lines(rows),
                            _heii_lines(rows), _heavy_ion_lines(rows)])
    dt = np.dtype([('A', '<i8'), ('lowerLevel', '<i8'),
                   ('lambda', '<f8'), ('intensity', '<f8')])
    return unstructured_to_structured(lines, dtype=dt)


# ---------------------------------------------------------------------------
# Observed lines and comparison with the model
# ---------------------------------------------------------------------------

def read_obs_lines(path: Path) -> np.ndarray:
    """Read the observed line list.

    Columns: ``A`` (atomic number), ``lambda`` (Angstrom), ``intensity``
    (H-beta = 1), ``error`` and ``deltaO`` (tolerance used by the kappa
    factor); ``nan`` marks lines without a measurement.
    """
    return np.genfromtxt(path, names=True, comments='#', dtype=None)


def match_lines(obs: np.ndarray, model: np.ndarray, tol: float = 3.0,
                blends: list[float] = ()) -> tuple[np.ndarray, list]:
    """Pair each observed line with a model line.

    The model line minimising ``|lambda_obs - lambda_mod| + |A_obs - A_mod|``
    is accepted when that distance is below ``tol``. For the wavelengths in
    ``blends`` the model intensity is the sum of all model lines within
    ``tol`` Angstrom.

    Returns the matched lines (fields ``lambda, rest, I_obs, I_obs_er,
    I_obs_dO, I_mod``) and the list of unmatched ``(A, lambda)``.
    """
    matched, unmatched = [], []
    for i, lam in enumerate(obs['lambda']):
        dist = np.abs(lam - model['lambda']) + np.abs(obs['A'][i] - model['A'])
        best = np.argmin(dist)
        if dist[best] >= tol:
            unmatched.append((int(obs['A'][i]), float(lam)))
            continue
        if lam in blends:
            near = np.abs(lam - model['lambda']) < tol
            rest, i_mod = model['lambda'][near].mean(), model['intensity'][near].sum()
        else:
            rest, i_mod = model['lambda'][best], model['intensity'][best]
        matched.append([lam, rest, obs['intensity'][i], obs['error'][i], obs['deltaO'][i], i_mod])

    dt = np.dtype([('lambda', '<f8'), ('rest', '<f8'), ('I_obs', '<f8'),
                   ('I_obs_er', '<f8'), ('I_obs_dO', '<f8'), ('I_mod', '<f8')])
    return unstructured_to_structured(np.array(matched), dtype=dt), unmatched


def kappa(o_mod, o_obs, dO_over_O):
    """Quality factor kappa = (log O_mod - log O_obs) / log(1 + dO/O).

    Defined by Morisset & Georgiev (2009) and used as in Monteiro et al.
    (2025); |kappa| <= 1 means agreement within the tolerance dO/O.
    """
    return (np.log10(o_mod) - np.log10(o_obs)) / np.log10(1 + dO_over_O)


# Labels of the observed lines, keyed by (atomic number, wavelength in Angstrom)
ION_LABELS = {
    (1, 4102): 'Hδ', (1, 4341): 'Hγ', (1, 4861): 'Hβ', (1, 6563): 'Hα',
    (2, 4471): 'He I', (2, 5877): 'He I', (2, 6678): 'He I',
    (7, 5755): '[N II]', (7, 6548): '[N II]', (7, 6584): '[N II]',
    (8, 4364): '[O III]', (8, 4959): '[O III]', (8, 5008): '[O III]',
    (8, 7321): '[O II]', (8, 7330): '[O II]',
    (10, 3869): '[Ne III]', (10, 128155): '[Ne II]',
    (16, 6312): '[S III]', (16, 6717): '[S II]', (16, 6731): '[S II]',
    (16, 9535): '[S III]', (16, 105108): '[S IV]',
    (17, 5518): '[Cl III]', (17, 5538): '[Cl III]',
    (18, 4741): '[Ar IV]', (18, 7136): '[Ar III]', (18, 7751): '[Ar III]',
    (18, 69852): '[Ar II]', (18, 89911): '[Ar III]',
}


def line_label(A: int, lam: float) -> str:
    """Label such as ``[O III] 5008`` or ``[S IV] 10.51 µm``."""
    ion = ION_LABELS.get((int(A), int(round(lam))), f'Z={A}')
    wave = f'{lam / 1e4:.2f} µm' if lam >= 1e4 else f'{lam:.0f}'
    return f'{ion} {wave}'


def compare_lines(obs_file: Path, model_dir: Path, tol: float = 3.0,
                  blends: list[float] = ()) -> tuple[pd.DataFrame, list, list]:
    """Table of observed vs. model line intensities with the kappa factor.

    The tolerance of each line, ``dO/O``, is the ``deltaO`` column of the
    observed list divided by the observed intensity.

    Returns
    -------
    table : DataFrame
        ``line, lambda_obs, lambda_mod, I_obs, error, dO/O, I_mod, kappa``
        for the matched lines with a measured intensity.
    unmatched : list of (A, lambda)
        Observed lines without a model line within ``tol``.
    not_measured : list of (A, lambda)
        Observed lines with ``nan`` intensity.
    """
    obs = read_obs_lines(obs_file)
    matched, unmatched = match_lines(obs, read_model_lines(model_dir), tol, blends)

    atomic_number = {float(l): int(a) for a, l in zip(obs['A'], obs['lambda'])}
    table = pd.DataFrame({
        'line': [line_label(atomic_number[l], l) for l in matched['lambda']],
        'lambda_obs': matched['lambda'],
        'lambda_mod': matched['rest'],
        'I_obs': matched['I_obs'],
        'error': matched['I_obs_er'],
        'dO/O': matched['I_obs_dO'] / matched['I_obs'],
        'I_mod': matched['I_mod'],
    })
    table['kappa'] = kappa(table['I_mod'], table['I_obs'], table['dO/O'])

    measured = np.isfinite(table['I_obs'])
    not_measured = [(atomic_number[l], l) for l in table.loc[~measured, 'lambda_obs']]
    return table[measured].reset_index(drop=True), unmatched, not_measured


# Plasma diagnostics: (label, numerator, denominator), each term being
# (wavelength in Angstrom, factor). The factor 4/3 turns [N II] 6584 into the
# sum of the doublet, using the theoretical ratio 6584/6548 ~ 3.
DIAGNOSTICS = [
    ('[S II] 6731/6717', [(6731, 1.0)], [(6717, 1.0)]),
    ('[Cl III] 5538/5518', [(5538, 1.0)], [(5518, 1.0)]),
    ('[N II] (6548+6584)/5755', [(6584, 4 / 3)], [(5755, 1.0)]),
]


def line_diagnostics(table: pd.DataFrame, search_tol: float = 4.0) -> pd.DataFrame:
    """Observed and model diagnostic ratios with the kappa factor.

    Lines are looked up in ``table`` within ``search_tol`` Angstrom; ratios
    with a missing line are skipped. The tolerance of a ratio is three times
    its propagated observational error.
    """
    def find(lam):
        d = np.abs(table['lambda_obs'] - lam)
        return table.loc[d.idxmin()] if d.min() <= search_tol else None

    rows = []
    for label, num, den in DIAGNOSTICS:
        terms = [(find(lam), fac) for lam, fac in num + den]
        if any(row is None for row, _ in terms):
            continue
        n = len(num)
        obs = sum(f * r['I_obs'] for r, f in terms[:n]) / sum(f * r['I_obs'] for r, f in terms[n:])
        mod = sum(f * r['I_mod'] for r, f in terms[:n]) / sum(f * r['I_mod'] for r, f in terms[n:])
        err = obs * np.sqrt(sum((r['error'] / r['I_obs'])**2 for r, _ in terms))
        dO_over_O = 3 * err / obs
        rows.append([label, obs, err, dO_over_O, mod, kappa(mod, obs, dO_over_O)])

    return pd.DataFrame(rows, columns=['ratio', 'obs', 'error', 'dO/O', 'model', 'kappa'])


def to_markdown(df: pd.DataFrame, floatfmt: str = '.3f') -> str:
    """Markdown table: text columns left-aligned, numbers right-aligned."""
    def fmt(v):
        return f'{v:{floatfmt}}' if isinstance(v, (float, np.floating)) else str(v)
    header = '| ' + ' | '.join(df.columns) + ' |'
    align = '|' + '|'.join('---:' if pd.api.types.is_numeric_dtype(df[c]) else ':---'
                           for c in df.columns) + '|'
    rows = ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join([header, align, *rows]) + '\n'
