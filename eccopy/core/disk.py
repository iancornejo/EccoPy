"""
eccopy.core.disk - MATLAB-faithful disk structuring elements, generated
in pure Python for ARBITRARY radius (no MATLAB, no pre-exported .mat).

Reproduces MATLAB's ``strel('disk', r)`` (default ``n = 4`` periodic-line
approximation) and its ``getsequence()`` decomposition, bit-for-bit,
without requiring anyone to pre-export a .mat file per radius. Validated
bit-exact against the MATLAB ground truth bundled in ``core/data/``
(strel radii 3, 5, 15, 25; decomposition radii 15, 25) - see
``tests/test_disk_generator.py``.

Why this exists
---------------
``strel('disk', r)`` with the default ``n = 4`` does **not** return a
Euclidean disk. It returns an OCTAGON built by dilating a single point
with four periodic-line structuring elements (0°, 45°, 90°, 135°) plus
two unit correction lines - the radial decomposition of Rolf Adams,
*Radial Decomposition of Discs and Spheres* (CVGIP: GMIP, 1993). EccoPy
generates these in pure Python, so disk-based operations are not
restricted to any pre-exported set of radii.

The geometry below reproduces MATLAB's ``n = 4`` algorithm exactly, so
this is not a divergence: only the source of the arrays changes, from
pre-exported files to on-demand computation.

Geometry (n = 4), for r >= 3
----------------------------
The neighborhood is a ``(2r-1) x (2r-1)`` octagon with::

    A = r - 1                    half-width at the centre row
    d = floor((3r - 5) / 10)     diagonal periodic-line half-extent
    a = r - 2 - 2*d              axis periodic-line half-extent
    B = 2*d                      corner chamfer depth

and the ``getsequence`` decomposition is the ordered list::

    [ vert(a), diag_main(d), horiz(a), diag_anti(d), horiz(1), vert(1) ]

where ``line(h)`` is a periodic line of half-length ``h`` (so ``2h+1``
pixels). ``a + 2*d + 1 == A`` holds identically, so the closed-form
octagon and the decomposition-built neighborhood agree for every radius.
These four relations were recovered from, and verified against, the
exported MATLAB masks.

Small radii
-----------
Below radius 3 MATLAB's strel does not decompose the disk: it switches to
``n = 0`` and returns the Euclidean disk ``x^2 + y^2 <= r^2``. So
``r = 1`` is the 3x3 plus, ``r = 2`` the 13-pixel 5x5 disk and ``r = 0`` a
single pixel (dilating or closing with it changes nothing), with no
decomposition. This follows MATLAB's strel source; the bundled exports do
not cover r < 3 (``examples/export_disk_strels.m`` with ``RADII=1,2``
would confirm it). ``n = 0`` returns the Euclidean disk at any radius for
callers who want it, but ``n = 4`` is the default everywhere in EccoPy
because that is what ECCO's MATLAB / LROSE path uses and what the
validation cases were run against.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.ndimage import binary_dilation

# Radii with bundled MATLAB ground truth (used by the regression tests).
MATLAB_VERIFIED_STREL_RADII = (3, 5, 15, 25)
MATLAB_VERIFIED_DECOMP_RADII = (15, 25)


def _periodic_line(dy: int, dx: int, half: int) -> np.ndarray:
    """
    Minimal boolean periodic-line structuring element: the pixels
    ``t * (dy, dx)`` for ``t`` in ``[-half, half]``, packed into the
    smallest array that holds them (origin at the geometric centre).

    ``half == 0`` yields a 1x1 single-pixel element (a dilation identity).
    """
    if half == 0:
        return np.ones((1, 1), dtype=bool)
    ts = np.arange(-half, half + 1)
    ys, xs = ts * dy, ts * dx
    m = np.zeros((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1), dtype=bool)
    m[ys - ys.min(), xs - xs.min()] = True
    return m


def _disk_params(r: int):
    """(A, a, d, B) for the n=4 octagon of radius r. See module docstring."""
    d = max((3 * r - 5) // 10, 0)     # floor((3r-5)/10), clamped
    a = max(r - 2 - 2 * d, 0)
    A = r - 1
    B = 2 * d
    return A, a, d, B


def disk_decomposition(r: int, n: int = 4) -> List[np.ndarray]:
    """
    MATLAB ``getsequence(strel('disk', r, n))`` primitives.

    Parameters
    ----------
    r : int
        Disk radius (pixels).
    n : int
        Periodic-line count. Only ``4`` (MATLAB default, the EccoPy path)
        and ``0`` (no decomposition - a single Euclidean-disk element)
        are supported.

    Returns
    -------
    list of 2-D bool arrays
        The line structuring elements, in MATLAB's order
        ``[vert, diag_main, horiz, diag_anti, horiz_corr, vert_corr]``.
        Pure 1x1 identity elements (which arise only for tiny radii) are
        dropped, since they do not affect any dilation / erosion / close.
    """
    r = int(r)
    if n == 0 or (n == 4 and 0 <= r < 3):
        # MATLAB does not decompose below radius 3 (see module docstring);
        # a single-pixel element is the identity, so it is dropped.
        return [disk_neighborhood(r, n=0)] if r > 0 else []
    if n != 4:
        raise ValueError(f"disk_decomposition supports n in {{0, 4}}; got n={n}. "
                         "ECCO uses MATLAB's default n=4.")
    _, a, d, _ = _disk_params(r)
    steps = [
        _periodic_line(1,  0, a),   # vertical axis line
        _periodic_line(1,  1, d),   # main diagonal (top-left -> bottom-right)
        _periodic_line(0,  1, a),   # horizontal axis line
        _periodic_line(1, -1, d),   # anti-diagonal (top-right -> bottom-left)
        _periodic_line(0,  1, 1),   # horizontal unit correction (length 3)
        _periodic_line(1,  0, 1),   # vertical unit correction (length 3)
    ]
    return [s for s in steps if s.size > 1]


def disk_neighborhood(r: int, n: int = 4) -> np.ndarray:
    """
    MATLAB ``strel('disk', r, n).Neighborhood`` as a boolean array.

    ``n = 4`` (default) returns the periodic-line octagon, bit-exact to
    MATLAB, for r >= 3 and, as MATLAB does, the Euclidean disk below that.
    ``n = 0`` returns the true Euclidean disk (``x^2 + y^2 <= r^2``), a
    ``(2r+1)`` array, at any radius.
    """
    r = int(r)
    if r < 0:
        raise ValueError(f"disk radius must be non-negative; got {r}")
    if n not in (0, 4):
        raise ValueError(f"disk_neighborhood supports n in {{0, 4}}; got n={n}.")
    if n == 0 or r < 3:
        # MATLAB's own rule: no periodic-line approximation below radius 3.
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        return (xx * xx + yy * yy) <= r * r
    A, a, d, B = _disk_params(r)
    yy, xx = np.mgrid[-A:A + 1, -A:A + 1]
    half_width = A - np.maximum(0, np.abs(yy) - (A - B))
    return np.abs(xx) <= half_width


def neighborhood_from_decomposition(r: int, n: int = 4) -> np.ndarray:
    """
    Build the neighborhood by actually dilating a point through the
    decomposition - the way MATLAB derives ``.Neighborhood`` from
    ``getsequence``. Equal to ``disk_neighborhood(r, n)`` for all r; kept
    as an independent cross-check (see the reconstruction test).
    """
    steps = disk_decomposition(r, n=n)
    sz = 4 * int(r) + 5
    img = np.zeros((sz, sz), dtype=bool)
    img[sz // 2, sz // 2] = True
    for s in steps:
        img = binary_dilation(img, structure=s)
    ys, xs = np.where(img)
    return img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
