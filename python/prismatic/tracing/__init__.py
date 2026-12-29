"""Finding apertures (fiber traces, slits) in flat-field images.

::

    from prismatic.tracing import find_apertures
    aps = find_apertures(flat)
"""

from .find import (find_apertures, dispersion_axis, classify_profile, find_traces,
                   find_slits, refine_traces)

__all__ = ['find_apertures', 'dispersion_axis', 'classify_profile', 'find_traces',
           'find_slits', 'refine_traces']
