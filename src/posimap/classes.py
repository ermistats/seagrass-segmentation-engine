"""Class codes shared by every model, file and figure."""

from __future__ import annotations

NODATA, CANOPY, SAND, ROCK, HIDDEN, THIN, LAND = 0, 1, 2, 3, 4, 5, 6

CLASSES: dict[int, str] = {
    CANOPY: "canopy",
    SAND: "sand",
    ROCK: "rock with algae",
    HIDDEN: "hidden water",
    THIN: "thin cover",
    LAND: "land",
}
#: Classes a model decides between in water, in column order of every probability array.
WATER_CLASSES = (CANOPY, SAND, ROCK, HIDDEN, THIN)
#: Classes whose seabed is visible.
VISIBLE = (CANOPY, SAND, ROCK, THIN)

#: RGB colours of the maps and of the figures.
COLOURS: dict[int, tuple[int, int, int]] = {
    CANOPY: (0, 92, 175),
    SAND: (222, 235, 247),
    ROCK: (146, 142, 133),
    HIDDEN: (8, 29, 62),
    THIN: (120, 182, 222),
    LAND: (245, 245, 243),
}
