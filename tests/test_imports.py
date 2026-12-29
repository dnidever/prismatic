import importlib
import pytest

MODULES = ['utils', 'gauss', 'specperfect', 'identify', 'psf', 'trace', 'extract']


@pytest.mark.parametrize('name', MODULES)
def test_import(name):
    importlib.import_module('prismatic.'+name)
