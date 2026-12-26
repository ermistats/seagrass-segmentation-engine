"""Canopy share and seabed visibility per 10 m cell from Sentinel-2.

>>> from posimap.satellite import map_area                                          # doctest: +SKIP
>>> map_area((26.96, 37.75, 27.05, 37.80), "2026-09-15", "2026-12-20", "map.tif")   # doctest: +SKIP
"""

from .cli import register
from .composite import Composite, build_composite
from .features import FEATURE_SETS, feature_stack
from .grid import Grid
from .labels import CellLabels, cell_labels, count_classes
from .mapping import MapResult, map_area, predict_composite
from .model import SatelliteModel, load_model
from .stac import Scene, group_acquisitions, search_scenes

__all__ = [
    "FEATURE_SETS", "CellLabels", "Composite", "Grid", "MapResult", "SatelliteModel", "Scene",
    "build_composite", "cell_labels", "count_classes", "feature_stack", "group_acquisitions", "load_model",
    "map_area", "predict_composite", "register", "search_scenes",
]  # fmt: skip
