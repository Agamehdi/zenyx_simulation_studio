"""
ad.py - Local forward-mode automatic differentiation for finite-volume residuals.

A reservoir residual for cell i depends only on the primary unknowns of cell i
(accumulation, well terms) and of its face neighbours (fluxes).  We exploit this
structure instead of a general sparse AD:

* ``CV``  (cell variable)  : value ``v`` (n,) and derivative ``d`` (n, m) with
  respect to the m primary unknowns of the *same* cell.
* ``FV``  (face variable)  : value ``v`` (nf,) and derivatives ``dl``/``dr``
  (nf, m) with respect to the primaries of the left and right cell of a face.

All elementary operations propagate exact derivatives, so the Jacobian that is
assembled from these objects is analytic (not finite-difference).
"""
from __future__ import annotations

import numpy as np


def _val(x):
    return x.v if isinstance(x, (CV, FV)) else x


class CV:
    """Cell-local AD variable."""

    __slots__ = ("v", "d")
    __array_priority__ = 100.0

    def __init__(self, v, d):
        self.v = np.asarray(v, dtype=float)
        self.d = np.asarray(d, dtype=float)

    # ------------------------------------------------------------------ ctors
    @staticmethod
    def const(v, m):
        v = np.asarray(v, dtype=float)
        return CV(v, np.zeros((v.size, m)))

    @staticmethod
    def var(v, m, k):
        v = np.asarray(v, dtype=float)
        d = np.zeros((v.size, m))
        d[:, k] = 1.0
        return CV(v, d)

    @property
    def m(self):
        return self.d.shape[1]

    def __len__(self):
        return self.v.size

    def copy(self):
        return CV(self.v.copy(), self.d.copy())

    def __getitem__(self, idx):
        return CV(self.v[idx], self.d[idx])

    # ------------------------------------------------------------ arithmetic
    def _wrap(self, o):
        if isinstance(o, CV):
            return o
        o = np.asarray(o, dtype=float)
        return CV(np.broadcast_to(o, self.v.shape).copy(), np.zeros_like(self.d))

    def __add__(self, o):
        if isinstance(o, CV):
            return CV(self.v + o.v, self.d + o.d)
        return CV(self.v + o, self.d.copy())

    __radd__ = __add__

    def __sub__(self, o):
        if isinstance(o, CV):
            return CV(self.v - o.v, self.d - o.d)
        return CV(self.v - o, self.d.copy())

    def __rsub__(self, o):
        return CV(o - self.v, -self.d)

    def __neg__(self):
        return CV(-self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, CV):
            return CV(self.v * o.v, self.d * o.v[:, None] + o.d * self.v[:, None])
        o = np.asarray(o, dtype=float)
        return CV(self.v * o, self.d * (o[:, None] if o.ndim else o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, CV):
            inv = 1.0 / o.v
            return CV(self.v * inv,
                      (self.d - o.d * (self.v * inv)[:, None]) * inv[:, None])
        o = np.asarray(o, dtype=float)
        return CV(self.v / o, self.d / (o[:, None] if o.ndim else o))

    def __rtruediv__(self, o):
        inv = 1.0 / self.v
        o = np.asarray(o, dtype=float)
        val = o * inv
        return CV(val, -self.d * (val * inv)[:, None])

    def __pow__(self, n):
        n = float(n)
        base = self.v
        with np.errstate(divide="ignore", invalid="ignore"):
            val = np.power(base, n)
            der = n * np.power(base, n - 1.0)
        der = np.where(np.isfinite(der), der, 0.0)
        return CV(val, self.d * der[:, None])

    # ------------------------------------------------------------- functions
    def exp(self):
        e = np.exp(self.v)
        return CV(e, self.d * e[:, None])

    def log(self):
        return CV(np.log(self.v), self.d / self.v[:, None])

    def clip(self, lo, hi):
        """Clamp value; derivative is zero where the bound is active."""
        val = np.clip(self.v, lo, hi)
        active = (self.v >= lo) & (self.v <= hi)
        return CV(val, self.d * active[:, None])

    def maximum(self, lo):
        val = np.maximum(self.v, lo)
        return CV(val, self.d * (self.v > lo)[:, None])

    @staticmethod
    def where(mask, a, b):
        mask = np.asarray(mask, dtype=bool)
        return CV(np.where(mask, a.v, b.v), np.where(mask[:, None], a.d, b.d))

    @staticmethod
    def concat(items):
        return CV(np.concatenate([c.v for c in items]),
                  np.concatenate([c.d for c in items], axis=0))

    def pad(self, extra):
        """Append ``extra`` zero derivative columns (e.g. for a well BHP)."""
        return CV(self.v, np.hstack([self.d, np.zeros((self.d.shape[0], extra))]))


def interp(x, xp, fp):
    """Piecewise-linear table look-up with exact derivative (linear extrapolation)."""
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    xv = x.v if isinstance(x, CV) else np.asarray(x, dtype=float)
    idx = np.clip(np.searchsorted(xp, xv) - 1, 0, xp.size - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    y0, y1 = fp[idx], fp[idx + 1]
    slope = (y1 - y0) / (x1 - x0)
    val = y0 + slope * (xv - x0)
    if isinstance(x, CV):
        return CV(val, x.d * slope[:, None])
    return val


def interp_slope(xv, xp, fp):
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    idx = np.clip(np.searchsorted(xp, xv) - 1, 0, xp.size - 2)
    return (fp[idx + 1] - fp[idx]) / (xp[idx + 1] - xp[idx])


class FV:
    """Face AD variable depending on its left (L) and right (R) cells."""

    __slots__ = ("v", "dl", "dr")

    def __init__(self, v, dl, dr):
        self.v = np.asarray(v, dtype=float)
        self.dl = dl
        self.dr = dr

    @staticmethod
    def diff(c: CV, L, R):
        """c[L] - c[R]."""
        return FV(c.v[L] - c.v[R], c.d[L], -c.d[R])

    @staticmethod
    def avg(c: CV, L, R):
        return FV(0.5 * (c.v[L] + c.v[R]), 0.5 * c.d[L], 0.5 * c.d[R])

    @staticmethod
    def upwind(c: CV, L, R, up_left):
        """Upstream value: c[L] where ``up_left`` else c[R]."""
        ul = np.asarray(up_left, dtype=bool)[:, None]
        v = np.where(ul[:, 0], c.v[L], c.v[R])
        return FV(v, np.where(ul, c.d[L], 0.0), np.where(ul, 0.0, c.d[R]))

    def __add__(self, o):
        if isinstance(o, FV):
            return FV(self.v + o.v, self.dl + o.dl, self.dr + o.dr)
        return FV(self.v + o, self.dl, self.dr)

    __radd__ = __add__

    def __sub__(self, o):
        if isinstance(o, FV):
            return FV(self.v - o.v, self.dl - o.dl, self.dr - o.dr)
        return FV(self.v - o, self.dl, self.dr)

    def __neg__(self):
        return FV(-self.v, -self.dl, -self.dr)

    def __mul__(self, o):
        if isinstance(o, FV):
            return FV(self.v * o.v,
                      self.dl * o.v[:, None] + o.dl * self.v[:, None],
                      self.dr * o.v[:, None] + o.dr * self.v[:, None])
        o = np.asarray(o, dtype=float)
        s = o[:, None] if o.ndim else o
        return FV(self.v * o, self.dl * s, self.dr * s)

    __rmul__ = __mul__
