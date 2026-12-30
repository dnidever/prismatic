"""Science analysis of extracted spectra (optional steps after the reduction)."""

from .doppler import fit_stars, barycentric_correction, doppler_available

__all__ = ['fit_stars', 'barycentric_correction', 'doppler_available']
