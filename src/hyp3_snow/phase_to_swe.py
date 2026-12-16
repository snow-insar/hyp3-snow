"""Conversion between dry-snow InSAR phase and SWE change, Leinss et al. (2015), Eq. 18.

Adapted from compute_leinss_dswe and compute_leinss_phase of SnowIn (https://github.com/snowin-org/snowin,
Apache-2.0, src/snowin/snow/dswe.py at commit 3cc0bb0), without its metadata checks.
Phase is reference minus secondary, as NISAR GUNWs deliver it, so positive phase is an increase in SWE.
"""
import numpy as np


def phase_to_swe_change(phase, incidence_angle, wavelength, alpha=1.0):
    """SWE change [meters] from phase [radians], local incidence angle [radians] and wavelength [meters]."""
    return phase * wavelength / (2 * np.pi * alpha * (1.59 + incidence_angle**2.5))


def swe_change_to_phase(swe_change, incidence_angle, wavelength, alpha=1.0):
    """Phase [radians] from SWE change [meters], local incidence angle [radians] and wavelength [meters]."""
    return swe_change * 2 * np.pi * alpha * (1.59 + incidence_angle**2.5) / wavelength
