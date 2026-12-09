from importlib.metadata import PackageNotFoundError, version

"""Top-level package for xiRESCORE."""

__author__ = """Falk Boudewijn Schimweg"""
__email__ = 'f.schimweg@win.tu-berlin.de'
try:
    __version__ = version('xirescore')
except PackageNotFoundError:
    # package is not installed
    __version__ = '0.0.0'
