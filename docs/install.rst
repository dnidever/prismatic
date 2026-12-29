Installation
============

Prismatic needs Python 3.9 or later::

    pip install git+https://github.com/dnidever/prismatic

On an Intel Mac add ``--prefer-binary``, because recent numba/llvmlite releases
have no Intel-Mac wheels and pip would try to build them from source.

Prismatic depends on numpy, scipy, astropy, numba and ``dlnpyutils``. The current
``dlnpyutils`` release imports pandas and dill without declaring them, so
Prismatic lists both itself.

To run the tests::

    pip install "prismatic[test] @ git+https://github.com/dnidever/prismatic"
    pytest --pyargs tests      # or, from a clone: pytest tests

The tests make their own synthetic data and take a few minutes.
