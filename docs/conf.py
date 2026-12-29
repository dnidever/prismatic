"""Sphinx configuration for the Prismatic documentation."""

import os
import sys

sys.path.insert(0, os.path.abspath('../python'))

project = 'Prismatic'
author = 'David Nidever'
copyright = '2024-2026, David Nidever'
try:
    from importlib.metadata import version as _v
    release = _v('prismatic')
except Exception:
    release = '1.0.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
]
autosummary_generate = False
autodoc_default_options = {'members': True, 'undoc-members': False, 'show-inheritance': True}
autodoc_member_order = 'bysource'
# heavy or optional imports are mocked so the docs build without them
autodoc_mock_imports = ['numba', 'dlnpyutils', 'doppler', 'prometheus', 'matplotlib']
napoleon_numpy_docstring = True
napoleon_google_docstring = False
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'astropy': ('https://docs.astropy.org/en/stable/', None),
}
templates_path = []
exclude_patterns = ['_build']
html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_favicon = '_static/logo/prismatic_icon.png'
