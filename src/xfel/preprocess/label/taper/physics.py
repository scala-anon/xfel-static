"""Undulator-taper physics -- pure, vectorized, no I/O.

Symbols follow Kim, Huang & Lindberg, *Synchrotron Radiation and FELs*, 2017
(gamma = Lorentz factor, K = deflection parameter, dK = K step driving the taper).
Reference relations::

    lambda_r = (lambda_u / 2 gamma^2) (1 + K^2 / 2)                 # resonance
    dgamma   = gamma (sqrt(1 + (K + dK/2) dK / (1 + K^2/2)) - 1)    # to hold it
    taper    = 2 gamma^2 dgamma c / (L_u (1 + K^2/2))               # dgamma / slippage
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .constants import (
    ELECTRON_REST_ENERGY_MEV,
    SPEED_OF_LIGHT_M_PER_S,
    UNDULATOR_LENGTH_M,
)

__all__ = [
    "gamma_from_momentum_gev",
    "dk_to_dgamma",
    "slippage_time_s",
    "taper_mev_per_fs",
    "kact_from_gap_mm",
]

# --- Undulator gap -> K (HXR only) -------------------------------------------
# HXR archives GapAct (mm), not KAct -> reconstruct K via the planar-hybrid Halbach
# peak-field form: B0 = a*exp(-b*r + c*r^2), r = gap/lambda_u, K = 0.09337*B0*lambda_u[mm].
# PROVISIONAL: generic NdFeB-hybrid coefficients -- taper *sign* is right (K monotone-
# decreasing in gap), absolute magnitude (MeV/fs) is NOT trustworthy until replaced.
# TODO(Aaron Reed): drop in measured HXR K(gap), or fit a,b,c where KAct+GapAct both exist.
HXR_UNDULATOR_PERIOD_MM: float = 26.0
_HALBACH_A: float = 3.694
_HALBACH_B: float = 5.068
_HALBACH_C: float = 1.520
# The exponent -B r + C r^2 is an upward parabola (min at r* = B/2C), so it -- and exp --
# blow up for BOTH large positive r (retracted/parked undulators) and large negative r
# (bad/sentinel GapAct values). The Halbach fit is valid only on its monotone-decreasing
# branch [r_min, r*]; anything outside is a non-lasing segment. Map both tails to r* so K
# reads ~parked (small), never a spurious max-field K-step that forges the hockey-stick
# XLEAP verdict, and exp can never overflow. NaN gaps stay NaN (dropped downstream).
_HALBACH_R_STAR: float = _HALBACH_B / (2.0 * _HALBACH_C)
_GAP_MIN_MM: float = 5.0  # below the mechanical min gap -> sub-physical (K would exceed ~3.6)
_HALBACH_R_MIN: float = _GAP_MIN_MM / HXR_UNDULATOR_PERIOD_MM


def kact_from_gap_mm(gap_mm: ArrayLike) -> NDArray[np.float64]:
    """Undulator K reconstructed from gap (mm) via the Halbach peak-field form.

    Monotone-decreasing in gap; constants PROVISIONAL (sign trustworthy, magnitude not).
    Gaps outside the fit's valid branch (parked, or bad/negative sentinels) read as ~parked.
    """
    g = np.asarray(gap_mm, dtype=np.float64)
    r = g / HXR_UNDULATOR_PERIOD_MM
    in_band = (r >= _HALBACH_R_MIN) & (r <= _HALBACH_R_STAR)
    r = np.where(np.isnan(r) | in_band, r, _HALBACH_R_STAR)  # out-of-band -> parked; NaN preserved
    b0 = _HALBACH_A * np.exp(-_HALBACH_B * r + _HALBACH_C * r**2)
    return 0.09337 * b0 * HXR_UNDULATOR_PERIOD_MM


def gamma_from_momentum_gev(momentum_gev_c: ArrayLike) -> NDArray[np.float64]:
    """Lorentz factor from beam momentum in GeV/c (exact form; pc >> m c^2)."""
    # Source: the line's dump-magnet PV (BEND:DMP[HS]:400:BACT), the momentum it bends to.
    pc_mev = np.asarray(momentum_gev_c, dtype=np.float64) * 1.0e3
    return np.sqrt((pc_mev / ELECTRON_REST_ENERGY_MEV) ** 2 + 1.0)


def dk_to_dgamma(dK: ArrayLike, K: ArrayLike, gamma: ArrayLike) -> NDArray[np.float64]:
    """Energy change (in units of gamma) needed to keep resonance across ``dK``."""
    dK = np.asarray(dK, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    return gamma * (np.sqrt(1.0 + ((K + dK / 2.0) * dK) / (1.0 + K**2 / 2.0)) - 1.0)


def slippage_time_s(K: ArrayLike, gamma: ArrayLike) -> NDArray[np.float64]:
    """Time for radiation to slip one undulator's worth ahead of the beam."""
    # = L_u (1 + K^2/2) / (2 gamma^2 c); lambda_u cancels.
    K = np.asarray(K, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    return UNDULATOR_LENGTH_M * (1.0 + K**2 / 2.0) / (2.0 * gamma**2 * SPEED_OF_LIGHT_M_PER_S)


def taper_mev_per_fs(dK: ArrayLike, K: ArrayLike, gamma: ArrayLike) -> NDArray[np.float64]:
    """Undulator taper (resonant-energy gain per slippage length) in MeV/fs."""
    dgamma = dk_to_dgamma(dK, K, gamma)
    slippage_fs = slippage_time_s(K, gamma) * 1.0e15
    return dgamma * ELECTRON_REST_ENERGY_MEV / slippage_fs
