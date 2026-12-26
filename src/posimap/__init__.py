"""posimap: a recognition engine for nearshore seagrass canopy in drone mosaics and Sentinel-2."""

from .classes import CLASSES, HIDDEN, LAND, NODATA

__version__ = "0.1.0"
__all__ = ["CLASSES", "HIDDEN", "LAND", "NODATA", "Discs", "Engine", "__version__"]


def __getattr__(name):  # loaded on first use, so that "import posimap" stays light
    if name == "Engine":
        from .engine import Engine

        return Engine
    if name == "Discs":
        from .labels import Discs

        return Discs
    raise AttributeError(name)
