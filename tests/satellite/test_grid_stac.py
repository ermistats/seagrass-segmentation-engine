import pytest

from posimap.satellite import stac
from posimap.satellite.grid import Grid, lonlat_to_xy, utm_epsg


@pytest.mark.parametrize(
    ("lon", "lat", "epsg"),
    [(27.0, 37.8, 32635), (23.0, 37.5, 32634), (-0.1, 39.0, 32630), (145.0, -38.0, 32755), (5.0, 60.0, 32632),
     (10.0, 78.0, 32633), (180.0, 0.0, 32660), (-180.0, 0.0, 32601)],
)  # fmt: skip
def test_utm_zone(lon, lat, epsg):
    assert utm_epsg(lon, lat) == epsg


def test_grid_is_snapped_and_holds_the_box():
    bbox = (26.96, 37.75, 27.05, 37.80)
    g = Grid.from_bbox(bbox)
    assert g.epsg == 32635 and g.x0 % 20 == 0 and g.y0 % 20 == 0 and g.width % 2 == 0
    xmin, ymin, xmax, ymax = g.bounds
    for lon in bbox[::2]:
        for lat in bbox[1::2]:
            x, y = lonlat_to_xy(lon, lat, g.epsg)
            assert xmin <= x <= xmax and ymin <= y <= ymax
    w, s, e, n = g.bbox
    assert w <= bbox[0] and s <= bbox[1] and e >= bbox[2] and n >= bbox[3]


def test_rowcol_inverts_centres():
    g = Grid(32635, 500000.0, 4180000.0, 7, 5)
    x, y = g.centres()
    r, c = g.rowcol(x[3], y[4])
    assert (r, c) == (4, 3)
    assert not g.contains(*g.rowcol(x[0] - 10, y[0]))


def test_wrong_boxes_are_refused():
    with pytest.raises(ValueError):
        Grid.from_bbox((27.0, 37.0, 26.0, 38.0))
    with pytest.raises(ValueError):
        utm_epsg(0.0, 89.0)


@pytest.mark.parametrize(
    ("properties", "band", "expected"),
    [
        ({"s2:processing_baseline": "05.13"}, {"scale": 1e-4, "offset": -0.1}, (1e-4, -0.1)),
        # sentinel-2-l2a: offset removed already, although the band entry still lists it
        ({"earthsearch:boa_offset_applied": True}, {"scale": 1e-4, "offset": -0.1}, (1e-4, 0.0)),
        ({"earthsearch:boa_offset_applied": False, "s2:processing_baseline": "02.09"},
         {"scale": 1e-4, "offset": 0}, (1e-4, 0.0)),
        ({"s2:processing_baseline": "05.00"}, {}, (1e-4, -0.1)),
        ({"s2:processing_baseline": "03.01"}, {}, (1e-4, 0.0)),
    ],
)  # fmt: skip
def test_reflectance_offset(properties, band, expected):
    assert stac.resolve_scaling(properties, band) == pytest.approx(expected)


def item(name, day, x0, take="A"):
    band = {"scale": 1e-4, "offset": -0.1, "spatial_resolution": 10}
    a = {"href": f"{name}.tif", "raster:bands": [band], "proj:shape": [10980, 10980],
         "proj:transform": [10, 0, x0, 0, -10, 4200000]}  # fmt: skip
    return {"id": name, "collection": "c", "assets": {"green": a, "scl": a},
            "properties": {"datetime": f"{day}T09:00:00Z", "proj:epsg": 32635, "eo:cloud_cover": 1.0,
                           "s2:datatake_id": take + day}}  # fmt: skip


def test_search_follows_pages_and_filters_months(monkeypatch):
    pages = [
        {"features": [item("a", "2025-10-02", 399960)],
         "links": [{"rel": "next", "href": "next", "body": {"page": 2}}]},
        {"features": [item("b", "2025-07-02", 399960), item("c", "2025-11-02", 399960)], "links": []},
    ]  # fmt: skip
    asked = []

    def fake(url, body, timeout):
        asked.append((url, body))
        return pages[len(asked) - 1]

    monkeypatch.setattr(stac, "_request", fake)
    got = stac.search_scenes((26, 37, 27, 38), "2025-01-01", "2025-12-31", months=[10, 11], max_cloud=5)
    assert [s.id for s in got] == ["a", "c"]
    assert asked[0][1]["query"]["eo:cloud_cover"]["lt"] == 5 and asked[1] == ("next", {"page": 2})
    assert got[0].assets["scl"].scale == 1.0 and got[0].assets["green"].offset == -0.1


def test_overpasses_use_as_few_tiles_as_needed():
    s = [stac.parse_item(item(n, "2025-10-02", x)) for n, x in (("west", 399960), ("east", 499980))]
    inside = Grid(32635, 503000.0, 4180000.0, 100, 100)
    assert [t.id for t in stac.group_acquisitions(s, inside)[0]] in (["west"], ["east"])
    across = Grid(32635, 509000.0, 4180000.0, 200, 100)
    assert [t.id for t in stac.group_acquisitions(s, across)[0]] == ["east"]
    wide = Grid(32635, 490000.0, 4180000.0, 3000, 100)
    assert {t.id for t in stac.group_acquisitions(s, wide)[0]} == {"west", "east"}
    other_day = stac.parse_item(item("later", "2025-10-07", 399960))
    assert len(stac.group_acquisitions([*s, other_day], inside)) == 2
