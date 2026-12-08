""" geometry of a complete Gaussian grid stored along one point dimension """

from dataclasses import dataclass

import numpy as np
from ducc0 import sht
from scipy.special import roots_legendre

# iterative spherical-harmonic analysis of a reduced Gaussian grid: plain
# quadrature is not exact on reduced rings (about 2e-4), the iterative
# least-squares solve reaches this relative residual
SPECTRUM_TOLERANCE = 1e-8
SPECTRUM_MAX_ITERATIONS = 100


@dataclass
class GaussianRings:
    latitude: np.ndarray
    longitude: np.ndarray
    rings: list
    weights: np.ndarray

    @classmethod
    def from_coords(cls, lat, lon):
        lat = np.asarray(lat, dtype=float)
        lon = np.mod(np.asarray(lon, dtype=float), 360)

        if lat.ndim != 1 or lat.shape != lon.shape or not lat.size:
            raise ValueError("Expected latitude and longitude per point")
        if not (np.isfinite(lat).all() and np.isfinite(lon).all()):
            raise ValueError("Non-finite point coordinates")

        rows, counts = np.unique(lat, return_counts=True)
        if rows.size < 2 or np.any(counts < 3):
            raise ValueError("Incomplete latitude rings")

        nodes, weights = roots_legendre(rows.size)
        if not np.allclose(rows, np.rad2deg(np.arcsin(nodes)),
                           atol=5e-4, rtol=0):
            raise ValueError("Latitudes are not global Gaussian nodes")

        rings = np.split(np.lexsort((lon, lat)), np.cumsum(counts)[:-1])
        for ring in rings:
            x = lon[ring]
            gaps = np.diff(x, append=x[0] + 360)

            if not np.allclose(gaps, 360 / len(x), atol=1e-3, rtol=0):
                raise ValueError("Incomplete or irregular Gaussian longitude ring")

        return cls(np.deg2rad(rows), lon, rings, weights)

    def cell_area(self, radius):
        area = np.empty(self.longitude.size)
        for ring, weight in zip(self.rings, self.weights):
            area[ring] = 2 * np.pi * radius**2 * weight / len(ring)
        return area

    def derivatives(self, phi):
        """Return dPhi/d(latitude, longitude), both per radian, in input order."""
        north = np.empty(phi.shape, dtype=float)
        east = np.empty_like(north)

        for i, ring in enumerate(self.rings):
            vals = phi[ring]
            east[ring] = (np.roll(vals, -1) - np.roll(vals, 1)) / (
                4 * np.pi / len(ring)
            )
            lo = max(0, i - 1)
            hi = min(len(self.rings) - 1, i + 1)

            def on_row(j):
                idx = self.rings[j]
                return np.interp(self.longitude[ring], self.longitude[idx],
                                 phi[idx], period=360)

            north[ring] = (on_row(hi) - on_row(lo)) / (
                self.latitude[hi] - self.latitude[lo]
            )
        
        return north, east

    def spectrum(self, values):
        """Return (l, power) of a scalar field in input order, up to the
        grid's truncation (rings - 1), with the 4-pi normalisation of the
        regular-grid spectra (pyshtools): power(l) sums the squared real
        coefficients of degree l.

        A least-squares fit: for a field band-limited at the truncation
        sum(power) is its mean square; a field with power beyond it (any
        real forecast) keeps a residual, and its top degrees are only
        approximate. The area mean is removed first and restored at l = 0,
        because the solver's tolerance is relative to the whole field, and
        a large mean (geopotential) would swamp the small scales.
        """
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self.longitude.shape:
            raise ValueError(
                f"Expected one value per point, got shape {values.shape}"
            )
        if not np.isfinite(values).all():
            raise ValueError("Non-finite values in a native spectrum")
        lmax = len(self.rings) - 1
        area = self.cell_area(1.0)
        mean = float(np.sum(area * values) / np.sum(area))
        anomaly = values - mean
        power = np.zeros(lmax + 1)
        if anomaly.any():
            power = self._anomaly_spectrum(anomaly, lmax)
        power[0] += mean**2
        return np.arange(lmax + 1), power

    def _anomaly_spectrum(self, values, lmax):
        """Return the 4-pi power per degree of a field with zero mean."""
        order = np.concatenate(self.rings)
        counts = np.array([len(ring) for ring in self.rings])
        # the exact Gauss nodes, not the stored (rounded) latitudes
        nodes, _ = roots_legendre(len(self.rings))
        alm, _, _, residual, _ = sht.pseudo_analysis(
            map=values[order][None, :], lmax=lmax, spin=0, nthreads=1,
            maxiter=SPECTRUM_MAX_ITERATIONS, epsilon=SPECTRUM_TOLERANCE,
            theta=np.arccos(nodes),
            nphi=counts.astype(np.uintp),
            phi0=np.deg2rad([self.longitude[ring[0]] for ring in self.rings]),
            ringstart=np.concatenate(
                [[0], np.cumsum(counts)[:-1]]).astype(np.uintp),
        )
        if not np.isfinite(residual):
            raise ValueError("Spectral analysis gave a non-finite residual")
        # ducc0 stores m >= 0 of orthonormal harmonics, m-major; a real
        # field has |a(l, -m)| = |a(l, m)|, and 4-pi normalised squared
        # coefficients are the orthonormal ones over 4 pi
        power = np.zeros(lmax + 1)
        start = 0
        for m in range(lmax + 1):
            block = np.abs(alm[0, start:start + lmax + 1 - m]) ** 2
            power[m:] += block if m == 0 else 2 * block
            start += lmax + 1 - m
        return power / (4 * np.pi)
