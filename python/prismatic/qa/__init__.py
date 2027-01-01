"""Quality assessment: a static HTML report for checking a reduction by eye.

::

    R = prismatic.reduce('night/', linelist='thar.txt', outdir='out/')
    prismatic.qa.make_report('out/', reduction=R)     # writes out/qa/index.html

or, from the shell, ``prismatic qa out/`` (or ``prismatic run ... --qa``).

:func:`make_report` reads only the product directory.  The few things it
needs that are not science products (master images, the arc lines behind
the wavelength solutions, Doppler's models) are written by
:func:`write_qa_products` as ``qa_*.fits`` files (see
:mod:`prismatic.qa.products`).
"""

from .products import write_qa_products, bin_image
from .report import make_report

__all__ = ['make_report', 'write_qa_products', 'bin_image']
